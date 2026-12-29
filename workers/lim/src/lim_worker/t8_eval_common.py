"""Shared checkpoint loading and T8 diagnostic evaluation helpers (P0, 2026-12-17).

Used by the OE128 v2 plan's inference-only P0/P1-A scripts.  This module does
not train anything and never modifies the run ledger; it only checks that the
weights it reads are the completed, un-superseded, audited run it was asked for.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from rs_backbone_eval import audit as audit_module
from rs_backbone_eval.data.manifest import manifest_sha256
from rs_backbone_eval.evaluation.label_groups import GID5_LABEL_LUT, merge_confusion
from rs_backbone_eval.gf2_chips import (
    VALIDATION_CHIPS_PER_SCENE,
    VALIDATION_DRAW_SEED,
)
from rs_backbone_eval.registry import ProtocolSpec, load_yaml_spec

from .arms import ArmModel, decode_aef
from .mit import mit_huge
from .t8 import (
    AEF_SIZE,
    CHANNELS,
    T8_ARM_SPECS,
    chips_for,
    confusion,
    embedding_source_dim,
    mean_iou,
    normalise,
)
from .t8_residual import ResidualFusionHead, _forward_residual, _residual_mode


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_protocol(config_root: Path, protocol_id: str) -> dict:
    import yaml

    path = config_root / "protocols" / f"{protocol_id}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"protocol config missing: {path}")
    spec = load_yaml_spec(path, ProtocolSpec)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        "spec": spec,
        "raw": raw,
        "num_classes": int(raw.get("num_classes", 25)),
        "label_scheme": raw.get("label_scheme") or "fbp24",
    }


def _source_dims_pool(protocol_raw: dict, tags: dict, arm: str) -> tuple[str, int, str]:
    source = protocol_raw.get("embedding_source") or tags.get("embedding_source") or "aef"
    source_dim = embedding_source_dim(source)
    dims = protocol_raw.get("embedding_dims")
    if dims is None:
        dims = int(tags.get("embedding_dims") or (64 if source == "aef" else source_dim))
    pool = protocol_raw.get("embedding_pool") or tags.get("embedding_pool") or "spatial"
    return source, int(dims), str(pool)


def embedding_root(source: str, tags: dict | None = None) -> Path:
    import os

    tags = tags or {}
    recorded = tags.get("embedding_root") or (tags.get("aef_root") if source == "aef" else "")
    if recorded:
        return Path(str(recorded)).resolve()
    if source == "olmoearth":
        value = os.environ.get(
            "RS_EVAL_T8_OLMOEARTH_ROOT",
            "/home/yzhong/rs-eval-cache/t8-olmoearth2017-v1/extract",
        )
    else:
        value = os.environ.get(
            "RS_EVAL_T8_AEF_ROOT", "/home/yzhong/rs-eval-cache/t8-aef2017/extract"
        )
    return Path(value).resolve()


def load_t8_run(
    run_id: str,
    runs_root: Path,
    manifest_path: Path,
    config_root: Path,
    *,
    device: str = "cuda",
) -> dict[str, Any]:
    """Load architecture and checkpoint for a completed T8 run after ledger checks."""
    run_dir = runs_root / run_id
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if record.get("status") != "completed":
        raise RuntimeError(f"{run_id} status={record.get('status')}, not completed")
    if record.get("task_id") != "T8":
        raise RuntimeError(f"{run_id} is not a T8 run")
    tags = record.get("tags") or {}
    if tags.get("superseded"):
        raise RuntimeError(f"{run_id} is superseded")
    if tags.get("smoke", "no") != "no":
        raise RuntimeError(f"{run_id} is not a formal run")
    recorded_manifest = (record.get("dataset") or {}).get("manifest_sha256")
    if recorded_manifest != manifest_sha256(manifest_path):
        raise RuntimeError(f"{run_id} manifest mismatch")
    protocol_id = record.get("protocol_id")
    protocol_info = load_protocol(config_root, protocol_id)
    protocol: ProtocolSpec = protocol_info["spec"]
    regime = (record.get("training") or {}).get("regime", "")
    fixes = audit_module.required_fixes(record["task_id"], record["model_id"], regime, protocol_id)
    repo = Path(audit_module.__file__).resolve().parents[2]
    verdict = audit_module.Ancestry(repo).verdict(record.get("git_commit"), fixes)
    if verdict != audit_module.OK:
        raise RuntimeError(f"{run_id} fails audit ancestry: {verdict}")
    checkpoint = run_dir / "t8" / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    blob = checkpoint.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != record.get("model_checkpoint_sha256"):
        raise RuntimeError(f"{run_id} checkpoint SHA-256 mismatch")
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    del blob

    spec = T8_ARM_SPECS.get(protocol_id, {"arm": "B0", "aef": "real"})
    arm = spec["arm"]
    mode = spec.get("aef", "real")
    inject = spec.get("inject", "mlp")
    source, dims, pool = _source_dims_pool(protocol_info["raw"], tags, arm)
    scheme = protocol_info["label_scheme"]
    num_classes, label_lut = (25, None) if scheme == "fbp24" else (6, GID5_LABEL_LUT)
    if arm in ("R", "Decoder", "Residual") and source == "aef":
        # keep the historical AEF semantics explicit
        pass
    aef_year = int(protocol.aef_year or 2017)
    aef_size = int(protocol.aef_size or AEF_SIZE)
    chip_size = int(protocol.chip_size or 224)
    deep_levels = tuple(protocol.aef_levels or (2, 3))
    input_bands = int(protocol.input_bands or 4)
    if int(tags.get("input_bands", "4")) != input_bands:
        raise RuntimeError(
            f"{run_id} was trained with input_bands {tags.get('input_bands', '4')!r}, "
            f"protocol declares {str(input_bands)!r}"
        )

    encoder = mit_huge(in_chans=input_bands)
    encoder.load_state_dict(state["encoder"], strict=True)
    model = None
    residual_head = None
    use_embedding = arm in ("R", "Decoder", "Residual")
    if arm == "Residual":
        base = ArmModel("B0", CHANNELS, num_classes)
        base.head.load_state_dict(state["head"], strict=True)
        model = base
        _, residual_use_embedding, r_dims, r_pool = _residual_mode(protocol)
        residual_head = ResidualFusionHead(
            fused_dim=base.head.classifier.in_channels,
            embedding_dim=r_dims,
            num_classes=num_classes,
            hidden=128,
            pool=r_pool,
            use_embedding=residual_use_embedding,
        )
        residual_head.load_state_dict(state["residual"], strict=True)
        use_embedding = residual_use_embedding
        dims, pool = r_dims, r_pool
        source, dims_r, pool_r = _source_dims_pool(protocol_info["raw"], tags, arm)
        if residual_use_embedding and (dims_r, pool_r) != (r_dims, r_pool):
            raise RuntimeError(f"{run_id} residual source/dims/pool mismatch")
    else:
        model = ArmModel(
            arm,
            CHANNELS,
            num_classes,
            inject_mode=inject,
            deep_levels=deep_levels,
            embedding_dims=dims,
            embedding_pool=pool,
        )
        model.head.load_state_dict(state["head"], strict=True)
        if arm == "R":
            if state.get("injectors") is None:
                raise RuntimeError(f"{run_id} has no injectors state")
            model.injectors.load_state_dict(state["injectors"], strict=True)
        elif arm == "Decoder":
            if state.get("fusion") is None:
                raise RuntimeError(f"{run_id} has no decoder fusion state")
            model.fusion.load_state_dict(state["fusion"], strict=True)

    encoder = encoder.to(device).eval()
    model = model.to(device).eval()
    if residual_head is not None:
        residual_head = residual_head.to(device).eval()
    for parameter in (
        list(encoder.parameters())
        + list(model.parameters())
        + (list(residual_head.parameters()) if residual_head is not None else [])
    ):
        parameter.requires_grad_(False)
    mean = torch.tensor(state["mean"], device=device, dtype=torch.float32).view(
        1, input_bands, 1, 1
    )
    std = torch.tensor(state["std"], device=device, dtype=torch.float32).view(1, input_bands, 1, 1)
    return {
        "run_id": run_id,
        "record": record,
        "protocol": protocol,
        "protocol_id": protocol_id,
        "arm": arm,
        "spec": spec,
        "mode": mode,
        "inject": inject,
        "source": source,
        "dims": dims,
        "pool": pool,
        "aef_year": aef_year,
        "aef_size": aef_size,
        "chip_size": chip_size,
        "input_bands": input_bands,
        "num_classes": num_classes,
        "label_lut": label_lut,
        "use_embedding": use_embedding,
        "embedding_root": embedding_root(source, tags) if use_embedding else None,
        "encoder": encoder,
        "model": model,
        "residual_head": residual_head,
        "mean": mean,
        "std": std,
        "checkpoint_sha256": digest,
        "manifest_sha256": recorded_manifest,
        "git_commit": record.get("git_commit"),
    }


def make_eval_dataset(
    bundle: dict[str, Any],
    manifest_path: Path,
    split: str,
    scene_root: Path,
    *,
    draw: bool = False,
    draw_seed: int = VALIDATION_DRAW_SEED,
    limit_scenes: int = 0,
):
    if bundle["use_embedding"]:
        dataset = chips_for(
            manifest_path,
            split,
            scene_root,
            limit=limit_scenes,
            aef_root=bundle["embedding_root"],
            aef_mode=bundle["mode"],
            aef_year=bundle["aef_year"],
            aef_size=bundle["aef_size"],
            chip=bundle["chip_size"],
            label_lut=bundle["label_lut"],
            embedding_source=bundle["source"],
            embedding_dims=bundle["dims"],
            bands=bundle.get("input_bands", 4),
        )
    else:
        from rs_backbone_eval.gf2_chips import Gf2Chips, load_split

        rows = load_split(manifest_path, split)
        if limit_scenes:
            rows = rows[:limit_scenes]
        dataset = Gf2Chips(
            scene_root,
            rows,
            bands=bundle.get("input_bands", 4),
            chip=bundle["chip_size"],
            label_lut=bundle["label_lut"],
        )
    if draw:
        dataset.set_chips(dataset.draw(VALIDATION_CHIPS_PER_SCENE, draw_seed))
    else:
        dataset.set_chips(dataset.full_grid())
    return dataset


@torch.no_grad()
def forward_bundle(
    bundle: dict[str, Any],
    image: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    aef=None,
    aef_valid=None,
    *,
    bypass_residual: bool = False,
) -> torch.Tensor:
    encoder = bundle["encoder"]
    model = bundle["model"]
    normalized = normalise(image.float(), mean, std)
    feats = encoder(normalized)
    if bundle["arm"] == "Residual":
        if bypass_residual:
            return model.head(feats, output_size=tuple(normalized.shape[-2:]))
        return _forward_residual(
            encoder,
            model.head,
            bundle["residual_head"],
            normalized,
            aef,
            aef_valid,
        )
    if bundle["arm"] in ("R", "Decoder"):
        if bypass_residual and bundle["arm"] == "Decoder":
            fused = model.head.decode_fused(feats)
            logits = model.head.classifier(fused)
            if tuple(logits.shape[-2:]) != tuple(normalized.shape[-2:]):
                logits = F.interpolate(
                    logits,
                    size=tuple(normalized.shape[-2:]),
                    mode="bilinear",
                    align_corners=False,
                )
            return logits
        return model(feats, normalized, aef, aef_valid=aef_valid)["logits"]
    return model.head(feats, output_size=tuple(normalized.shape[-2:]))


@torch.no_grad()
def per_chip_confusions(
    bundle: dict[str, Any],
    dataset,
    *,
    device: str = "cuda",
    batch_size: int = 4,
    workers: int = 6,
    bypass_residual: bool = False,
) -> np.ndarray:
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=False)
    n = len(dataset)
    out = np.zeros((n, bundle["num_classes"], bundle["num_classes"]), dtype=np.int32)
    offset = 0
    for batch in loader:
        image = batch["image"].to(device)
        aef = None
        aef_valid = None
        if bundle["use_embedding"]:
            aef, aef_valid = decode_aef(batch["aef"].to(device))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward_bundle(
                bundle,
                image,
                bundle["mean"],
                bundle["std"],
                aef,
                aef_valid,
                bypass_residual=bypass_residual,
            )
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"non-finite logits in {bundle['run_id']}")
        pred = logits.argmax(dim=1).cpu()
        target = batch["label"]
        bsz = pred.shape[0]
        for j in range(bsz):
            out[offset + j] = confusion(pred[j : j + 1], target[j : j + 1]).numpy().astype(np.int32)
        offset += bsz
    if offset != n:
        raise RuntimeError(f"scored {offset} chips, expected {n}")
    return out


def chip_keys(dataset) -> dict[str, np.ndarray]:
    sample = np.asarray(
        [dataset.rows[chip.scene]["sample_id"] for chip in dataset.chips], dtype="U"
    )
    group = np.asarray(
        [dataset.rows[chip.scene].get("group_id", "") for chip in dataset.chips], dtype="U"
    )
    col = np.asarray([chip.col for chip in dataset.chips], dtype=np.int32)
    row = np.asarray([chip.row for chip in dataset.chips], dtype=np.int32)
    scene = np.asarray([chip.scene for chip in dataset.chips], dtype=np.int32)
    return {"sample_id": sample, "group_id": group, "col": col, "row": row, "scene": scene}


def summarize_confusions(
    matrices: np.ndarray, keys: dict[str, np.ndarray], *, num_classes: int
) -> dict[str, Any]:
    total = torch.from_numpy(matrices.sum(axis=0).astype(np.int64))
    gid = merge_confusion(matrices.sum(axis=0), GID5_LABEL_LUT, 6)
    per_class = {}
    for cls in range(num_classes):
        union = int(total[cls].sum() + total[:, cls].sum() - total[cls, cls])
        support = int(total[cls].sum())
        if support or int(total[:, cls].sum()):
            per_class[str(cls)] = {
                "iou": round(float(total[cls, cls] / union), 6) if union else None,
                "support": support,
                "predicted": int(total[:, cls].sum()),
            }
    groups: dict[str, list[int]] = {}
    for idx, group in enumerate(keys["group_id"].tolist()):
        slot = groups.setdefault(str(group), np.zeros_like(matrices[0], dtype=np.int64))
        slot += matrices[idx]
    group_scores = {}
    for group, matrix in sorted(groups.items()):
        group_scores[group] = round(float(mean_iou(torch.from_numpy(matrix), 0)), 6)
    scene_scores: dict[str, float] = {}
    for sid in sorted(set(keys["sample_id"].tolist())):
        mask = keys["sample_id"] == sid
        matrix = torch.from_numpy(matrices[mask].sum(axis=0).astype(np.int64))
        scene_scores[str(sid)] = round(float(mean_iou(matrix, 0)), 6)
    return {
        "chips": int(matrices.shape[0]),
        "miou": round(float(mean_iou(total, 0)), 6),
        "gid5_merged_miou": round(float(mean_iou(torch.from_numpy(gid), 1)), 6),
        "per_class": per_class,
        "per_group": group_scores,
        "per_scene": scene_scores,
        "confusion": matrices.sum(axis=0).tolist(),
    }
