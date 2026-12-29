#!/usr/bin/env python3
"""Per-class IoU on the locked T8 test/validation split for one trained run.

The worker's official evaluate step stores only ``mean_iou``.  This diagnostic
re-scores the same checkpoint on the same chip grid and keeps the full
confusion matrix, so we can see *which* classes the AEF arms gain or lose on.

It also merges the 24 release classes into the five GID parent classes
(built-up / farmland / forest / meadow / water).  Snow and bareland were
unlabelled in GID-5/GID-15 and only added by FBP, so they map to ignore here.
Merging both the ground truth and the prediction is exact: the grouped
confusion matrix is a block sum of the 25x25 matrix. Ignore *truth* rows are
dropped; predictions mapped to the ignore bucket (snow/bareland) stay in
column 0 so they still count as false negatives. This is the 5-class score of
the *same* 24-class model -- no retraining involved.

Usage (from a deployment directory so ``configs/`` is found):

    PYTHONPATH=src:workers/lim/src workers/lim/.venv/bin/python \
        scripts/t8_per_class_eval.py \
        --run-id lim_mit_huge-T8-lim_t8_r-17-v8 \
        --runs-root /geodata/rs-eval/runs \
        --manifest /geodata/rs-eval/data/manifests/T8/<sha>.jsonl \
        --out /tmp/t8_per_class_r17.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO / "src", REPO / "workers/lim/src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from lim_worker.arms import ArmModel, decode_aef  # noqa: E402
from lim_worker.mit import mit_huge  # noqa: E402
from lim_worker.t8 import (  # noqa: E402
    CHANNELS,
    IGNORE_INDEX,
    T8_ARM_SPECS,
    aef_extraction_fingerprint,
    chips_for,
    forward,
    mean_iou,
    normalise,
    requires_aef_fingerprint,
)

from rs_backbone_eval.data.manifest import manifest_sha256  # noqa: E402
from rs_backbone_eval.evaluation.label_groups import (  # noqa: E402
    GID5_CLASSES,
    GID5_LABEL_LUT,
    merge_confusion,
)

FBP_CLASSES = {
    1: "industrial",
    2: "paddy",
    3: "irrigated",
    4: "dry cropland",
    5: "garden",
    6: "arbor forest",
    7: "shrub forest",
    8: "park",
    9: "natural meadow",
    10: "artificial meadow",
    11: "river",
    12: "urban residential",
    13: "lake",
    14: "pond",
    15: "fish pond",
    16: "snow",
    17: "bareland",
    18: "rural residential",
    19: "stadium",
    20: "square",
    21: "road",
    22: "overpass",
    23: "railway station",
    24: "airport",
}


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def predict_logits(
    encoder: torch.nn.Module,
    model: torch.nn.Module,
    image: torch.Tensor,
    aef_codes: torch.Tensor | None,
    *,
    arm: str,
    device: str,
) -> torch.Tensor:
    """Run the T8 forward path while preserving the embedding validity mask.

    ``decode_aef`` zeroes NoData cells and returns the mask. Global-pooled
    OlmoEarth arms need that mask for a masked mean; dropping it divides by the
    full 16x16 window and changes the pooled channels (review 2026-12-16 P2).
    """
    aef = None
    aef_valid = None
    if arm in ("R", "Decoder"):
        if aef_codes is None:
            raise RuntimeError(f"{arm} arm requires embedding codes")
        aef, aef_valid = decode_aef(aef_codes.to(device))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
        return forward(encoder, model, image, aef, aef_valid=aef_valid)


def _eval_record_reason(
    payload: dict,
    train_run: str,
    *,
    checkpoint_sha256: str,
    manifest_sha256: str,
) -> str | None:
    """Why ``payload`` is not a usable locked-test record, or ``None``.

    Automatic candidate discovery and explicit ``--eval-run`` both go through
    this check so an evaluate record must bind to the exact current scoring
    checkpoint and manifest (review 2026-12-17 P2).
    """
    tags = payload.get("tags") or {}
    if payload.get("status") != "completed":
        return "is not completed"
    if tags.get("smoke", "no") != "no":
        return "is a smoke run"
    if tags.get("superseded"):
        return "is superseded"
    if tags.get("train_run") != train_run:
        return f"is not for {train_run}"
    if tags.get("test_evaluated") != "yes":
        return f"has test_evaluated={tags.get('test_evaluated')!r}, expected 'yes'"
    recorded_checkpoint = payload.get("model_checkpoint_sha256")
    if recorded_checkpoint != checkpoint_sha256:
        return (
            f"checkpoint hash {str(recorded_checkpoint)[:12]} does not match "
            f"current checkpoint {checkpoint_sha256[:12]}"
        )
    recorded_manifest = (payload.get("dataset") or {}).get("manifest_sha256")
    if recorded_manifest != manifest_sha256:
        return (
            f"manifest hash {str(recorded_manifest)[:12]} does not match "
            f"current manifest {manifest_sha256[:12]}"
        )
    return None


def is_usable_eval_record(
    payload: dict,
    *,
    train_run: str,
    checkpoint_sha256: str,
    manifest_sha256: str,
) -> bool:
    """Whether ``payload`` is a usable locked evaluate record for current scoring."""
    return (
        _eval_record_reason(
            payload,
            train_run,
            checkpoint_sha256=checkpoint_sha256,
            manifest_sha256=manifest_sha256,
        )
        is None
    )


def validate_eval_record(
    payload: dict,
    train_run: str,
    eval_run: str,
    *,
    checkpoint_sha256: str,
    manifest_sha256: str,
) -> dict:
    """Reject records that are not bound to the current scoring artifacts."""
    reason = _eval_record_reason(
        payload,
        train_run,
        checkpoint_sha256=checkpoint_sha256,
        manifest_sha256=manifest_sha256,
    )
    if reason is not None:
        raise RuntimeError(f"evaluate record {eval_run} {reason}")
    return payload.get("tags") or {}


def find_eval_runs(
    runs_root: Path,
    train_run: str,
    *,
    checkpoint_sha256: str,
    manifest_sha256: str,
) -> list[str]:
    """Usable formal evaluate records bound to ``train_run`` and current artifacts."""
    candidates = []
    for candidate in runs_root.glob("*/run.json"):
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if is_usable_eval_record(
            payload,
            train_run=train_run,
            checkpoint_sha256=checkpoint_sha256,
            manifest_sha256=manifest_sha256,
        ):
            candidates.append(candidate.parent.name)
    return sorted(candidates)


def needs_locked_test_record(split: str) -> bool:
    """Only the locked test split needs an evaluate record + test fingerprint.

    Validation has no locked evaluate record; the training ledger's
    train/validation fingerprint is enough (review 2026-12-15 P2).
    """
    return split == "test"


def class_scores(matrix: np.ndarray, names: dict[int, str], min_class: int = 0) -> dict:
    """IoU/support per present class and the macro mean used by the worker."""
    rows = matrix.sum(axis=1)
    cols = matrix.sum(axis=0)
    diag = np.diag(matrix)
    per_class = {}
    support = {}
    for index in range(1, matrix.shape[0]):
        union = int(rows[index] + cols[index] - diag[index])
        per_class[str(index)] = {
            "name": names.get(index, f"class_{index}"),
            "iou": round(float(diag[index] / union), 6) if union else None,
            "support": int(rows[index]),
        }
        support[str(index)] = int(rows[index])
    # Match the worker's mean_iou exactly: every class seen in truth *or*
    # prediction counts, including a predicted class 0.
    miou = float(mean_iou(torch.from_numpy(np.asarray(matrix, dtype=np.int64)), min_class))
    return {"miou": round(miou, 6), "per_class": per_class, "support": support}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path(os.environ.get("RS_EVAL_RUNS_ROOT", "/geodata/rs-eval/runs")),
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path(os.environ.get("RS_EVAL_MANIFEST", ""))
    )
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    parser.add_argument(
        "--eval-run", default=None, help="locked evaluate run to check the AEF test fingerprint"
    )
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    run_dir = args.runs_root / args.run_id
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if record.get("status") != "completed":
        raise RuntimeError(f"{args.run_id} is {record.get('status')}, not completed")
    tags = record.get("tags") or {}
    protocol_id = record["protocol_id"]
    protocol = load_yaml(args.repo / "configs/protocols" / f"{protocol_id}.yaml")
    spec = T8_ARM_SPECS.get(protocol_id, {"arm": "B0", "aef": "real"})
    arm = spec["arm"]
    if arm not in ("B0", "R", "Decoder"):
        raise RuntimeError(f"per-class diagnostics do not support {arm} arm")
    use_embedding = arm in ("R", "Decoder")
    aef_mode = spec.get("aef", "real")
    inject = spec.get("inject", "mlp")
    scheme = protocol.get("label_scheme") or "fbp24"
    num_classes = 25 if scheme == "fbp24" else 6
    min_class = 1 if scheme == "gid5" else 0
    embedding_source = protocol.get("embedding_source") or tags.get("embedding_source") or "aef"
    if embedding_source not in ("aef", "olmoearth"):
        raise RuntimeError(f"unknown embedding source {embedding_source!r}")
    embedding_dims = protocol.get("embedding_dims")
    if embedding_dims is None:
        embedding_dims = int(
            tags.get("embedding_dims") or (64 if embedding_source == "aef" else 128)
        )
    embedding_pool = protocol.get("embedding_pool") or tags.get("embedding_pool") or "spatial"
    aef_size = int(protocol.get("aef_size") or tags.get("aef_size") or 16)
    raw_levels = protocol.get("aef_levels")
    if raw_levels is None:
        stored_levels = tags.get("aef_levels")
        raw_levels = (
            [int(part) for part in str(stored_levels).split(",") if part.strip()]
            if stored_levels
            else None
        )
    aef_levels = tuple(int(level) for level in raw_levels) if raw_levels else (2, 3)

    chip_size = int(protocol.get("chip_size") or tags.get("chip_size") or 224)
    input_bands = int(protocol.get("input_bands") or tags.get("input_bands") or 4)
    if int(tags.get("input_bands", "4")) != input_bands:
        raise RuntimeError(
            f"{args.run_id} was trained with input_bands {tags.get('input_bands', '4')!r}, "
            f"protocol declares {str(input_bands)!r}"
        )
    test_stride = int(protocol.get("test_stride") or chip_size)
    stride = test_stride if test_stride < chip_size else None
    scene_root = Path(os.environ.get("RS_EVAL_FBP_ROOT", "/geodata/Five-Billion-Pixels")).resolve()
    aef_root = None
    aef_year = None
    if use_embedding:
        if embedding_source == "aef":
            default_root = "/home/yzhong/rs-eval-cache/t8-aef2017-v2/extract"
            root_value = (
                tags.get("aef_root")
                or tags.get("embedding_root")
                or os.environ.get("RS_EVAL_T8_AEF_ROOT")
                or default_root
            )
        else:
            default_root = "/home/yzhong/rs-eval-cache/t8-olmoearth2017-v1/extract"
            root_value = (
                tags.get("embedding_root")
                or os.environ.get("RS_EVAL_T8_OLMOEARTH_ROOT")
                or default_root
            )
        aef_root = Path(root_value).resolve()
        aef_year = protocol.get("aef_year") or 2017

    manifest_path = args.manifest.expanduser()
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest_digest = manifest_sha256(manifest_path)
    recorded_manifest = (record.get("dataset") or {}).get("manifest_sha256")
    if manifest_digest != recorded_manifest:
        raise RuntimeError(
            f"manifest {manifest_digest[:12]} != training record {recorded_manifest[:12]}"
        )

    checkpoint = run_dir / "t8" / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    digest = sha256(checkpoint)
    if digest != record.get("model_checkpoint_sha256"):
        raise RuntimeError(
            f"best.pt hash {digest[:12]} != recorded {record['model_checkpoint_sha256'][:12]}"
        )

    aef_test_fingerprint = ""
    aef_eval_run = args.eval_run
    aef_test_recorded = ""
    if use_embedding and requires_aef_fingerprint(arm, aef_mode):
        expected_train = tags.get("aef_fingerprint") or ""
        if not expected_train:
            raise RuntimeError(f"{args.run_id} has no recorded AEF training fingerprint")
        current_train = aef_extraction_fingerprint(
            manifest_path,
            aef_root,
            aef_year or 2017,
            splits=("train", "validation"),
            aef_size=aef_size,
            source=embedding_source,
        )
        if current_train != expected_train:
            raise RuntimeError(
                "AEF train/validation fingerprint does not match the training record "
                f"({expected_train[:12]} != {current_train[:12]})"
            )

    if needs_locked_test_record(args.split):
        # Same validation runs for automatic selection and explicit --eval-run.
        if aef_eval_run is None:
            candidates = find_eval_runs(
                args.runs_root,
                args.run_id,
                checkpoint_sha256=digest,
                manifest_sha256=manifest_digest,
            )
            if len(candidates) != 1:
                raise RuntimeError(
                    f"{args.run_id} needs --eval-run: found {len(candidates)} usable "
                    "completed evaluate records"
                )
            aef_eval_run = candidates[0]
        eval_record = json.loads(
            (args.runs_root / aef_eval_run / "run.json").read_text(encoding="utf-8")
        )
        eval_tags = validate_eval_record(
            eval_record,
            args.run_id,
            aef_eval_run,
            checkpoint_sha256=digest,
            manifest_sha256=manifest_digest,
        )
        if use_embedding and requires_aef_fingerprint(arm, aef_mode):
            aef_test_recorded = eval_tags.get("aef_test_fingerprint", "")
            if not aef_test_recorded:
                raise RuntimeError(f"evaluate record {aef_eval_run} has no AEF test fingerprint")
            aef_test_fingerprint = aef_extraction_fingerprint(
                manifest_path,
                aef_root,
                aef_year or 2017,
                splits=("test",),
                aef_size=aef_size,
                source=embedding_source,
            )
            if aef_test_fingerprint != aef_test_recorded:
                raise RuntimeError(
                    "AEF test fingerprint does not match the locked evaluate record "
                    f"({aef_test_fingerprint[:12]} != {aef_test_recorded[:12]})"
                )
        # Validation scoring only needs the training ledger's train/validation
        # fingerprint; there is no locked test evaluate record for it (review
        # 2026-12-15 P2).

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder = mit_huge(in_chans=input_bands)
    encoder.load_state_dict(state["encoder"], strict=True)
    model = ArmModel(
        arm,
        CHANNELS,
        num_classes,
        inject_mode=inject,
        deep_levels=aef_levels,
        embedding_dims=embedding_dims,
        embedding_pool=embedding_pool,
    )
    model.head.load_state_dict(state["head"], strict=True)
    if arm == "R":
        model.injectors.load_state_dict(state["injectors"], strict=True)
    elif arm == "Decoder":
        if state.get("fusion") is None:
            raise RuntimeError(f"{args.run_id} has no decoder fusion state")
        model.fusion.load_state_dict(state["fusion"], strict=True)
    device = args.device
    encoder, model = encoder.to(device).eval(), model.to(device).eval()
    mean = torch.tensor(state["mean"], device=device).view(1, input_bands, 1, 1)
    std = torch.tensor(state["std"], device=device).view(1, input_bands, 1, 1)

    dataset = chips_for(
        manifest_path,
        args.split,
        scene_root,
        aef_root=aef_root,
        aef_mode=aef_mode if use_embedding else "none",
        aef_year=aef_year,
        aef_size=aef_size,
        chip=chip_size,
        stride=stride,
        label_lut=GID5_LABEL_LUT if scheme == "gid5" else None,
        embedding_source=embedding_source,
        embedding_dims=embedding_dims,
        bands=input_bands,
    )
    dataset.set_chips(dataset.full_grid())
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    chips_scored = 0
    with torch.no_grad():
        for batch in loader:
            image = normalise(batch["image"].to(device).float(), mean, std)
            aef_codes = batch["aef"] if use_embedding else None
            logits = predict_logits(encoder, model, image, aef_codes, arm=arm, device=device)
            pred = logits.argmax(dim=1).cpu().numpy()
            target = batch["label"].numpy()
            if "score_box" in batch:
                boxes = batch["score_box"]
                for sample, box in enumerate(boxes.tolist()):
                    x0, y0, x1, y1 = box
                    t = target[sample, y0:y1, x0:x1].ravel()
                    p = pred[sample, y0:y1, x0:x1].ravel()
                    valid = t != IGNORE_INDEX
                    matrix += np.bincount(
                        num_classes * t[valid] + p[valid], minlength=num_classes**2
                    ).reshape(num_classes, num_classes)
            else:
                t = target.ravel()
                p = pred.ravel()
                valid = t != IGNORE_INDEX
                matrix += np.bincount(
                    num_classes * t[valid] + p[valid], minlength=num_classes**2
                ).reshape(num_classes, num_classes)
            chips_scored += int(target.shape[0])

    if matrix.sum() == 0:
        raise RuntimeError("no valid pixels scored")
    result = {
        "run_id": args.run_id,
        "protocol_id": protocol_id,
        "scheme": scheme,
        "split": args.split,
        "chip_size": chip_size,
        "input_bands": input_bands,
        "stride": stride,
        "aef_size": aef_size,
        "aef_levels": list(aef_levels) if arm == "R" else None,
        "embedding_source": embedding_source if use_embedding else None,
        "embedding_dims": embedding_dims if use_embedding else None,
        "embedding_pool": embedding_pool if use_embedding else None,
        "embedding_root": str(aef_root) if use_embedding else None,
        "chips_scored": chips_scored,
        "checkpoint_sha256": digest,
        "manifest_sha256": manifest_digest,
        "miou": mean_iou(torch.from_numpy(matrix), min_class),
        **class_scores(matrix, FBP_CLASSES if num_classes == 25 else GID5_CLASSES, min_class),
        "confusion": matrix.tolist(),
        "aef_eval_run": aef_eval_run,
        "aef_test_fingerprint": aef_test_fingerprint,
        "aef_test_fingerprint_recorded": aef_test_recorded,
    }
    if num_classes == 25:
        grouped = merge_confusion(matrix, GID5_LABEL_LUT, 6)
        gid = class_scores(grouped, GID5_CLASSES, 1)
        result["gid5"] = {
            "miou": gid["miou"],
            "per_class": gid["per_class"],
            "confusion": grouped.tolist(),
        }
        # How much of the 24-class error stays inside one GID group.
        errors = int(matrix.sum() - np.trace(matrix))
        inside = 0
        for truth in range(1, 25):
            for pred in range(1, 25):
                if truth != pred and GID5_LABEL_LUT[truth] == GID5_LABEL_LUT[pred] != 0:
                    inside += int(matrix[truth, pred])
        result["gid5"]["within_group_error_fraction"] = round(inside / errors, 4) if errors else 0.0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"{args.run_id} split={args.split} chips={chips_scored} "
        f"mIoU({num_classes - 1}cls)={result['miou']:.4f}"
        + (f"  gid5={result['gid5']['miou']:.4f}" if num_classes == 25 else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
