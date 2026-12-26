"""LIM worker entry point (MiT-Huge / MixMIM, iSAID T9).

``probe`` validates the manifest, the checkpoint hash, torch/GPU and the encoder
weights, then runs one real forward pass on a T9 tile and records the feature
pyramid, the effective stride and the cost. ``train`` runs the T9 protocol.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

from rs_backbone_eval.contracts import WorkerRequest
from rs_backbone_eval.data.manifest import (
    audit_task_manifest,
    manifest_sha256,
    require_no_group_leakage,
)
from rs_backbone_eval.registry import (
    ModelSpec,
    ProtocolSpec,
    TaskSpec,
    load_yaml_spec,
    validate_model_protocol_pairing,
)
from rs_backbone_eval.worker_runtime import RunWriter, emit_event

if __package__ in (None, ""):  # executed as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import lim_worker.t16 as t16_module
    from lim_worker.mit import load_encoder, mit_huge
    from lim_worker.t8 import T8_TRAIN_PROTOCOLS
    from lim_worker.t9 import LimSegmentation, load_rows, tile_geometry, train_t9
    from lim_worker.t10 import train_t10
    from lim_worker.t16 import T16_PROTOCOLS
    from rs_backbone_eval.data.isaid_io import read_rgb
else:
    from rs_backbone_eval.data.isaid_io import read_rgb

    from . import t16 as t16_module
    from .mit import load_encoder, mit_huge
    from .t8 import T8_TRAIN_PROTOCOLS
    from .t9 import LimSegmentation, load_rows, tile_geometry, train_t9
    from .t10 import train_t10
    from .t16 import T16_PROTOCOLS

TASK_IDS = {"T8", "T9", "T10", "T11", "T13", "T14", "T16"}
# T13 protocols routed to lim_worker.t13_fusion_train (kept literal so the runner stays light).
FUSION_PROTOCOL_IDS = frozenset(
    {
        "whu_ft_nir",
        "whu_ft_nir_head",
        "whu_ft_galileo",
        "whu_ft_galileo_head",
        "whu_ft_galileo_f23_head",
        "whu_ft_sar",
        "whu_ft_galileo_rgbnir",
        "whu_ft_galileo_ft",
    }
)
# Protocols with a locked test evaluate: the residual fusion plugins, the four-band stem,
# and the four-band full fine-tune (scored once from its validation-selected checkpoint).
EVALUATE_PROTOCOL_IDS = FUSION_PROTOCOL_IDS | {"whu_ft_nir4", "whu_ft_dofa_head", "whu_ft_b0_4band"}
# Each task has its own protocol family: sharing one would let a segmentation
# run be recorded under a detection protocol id (and vice versa).
TASK_PROTOCOLS = {
    # T8 (Five-Billion-Pixels, GF-2 out of domain): single-sourced from
    # t8.T8_TRAIN_PROTOCOLS. A hardcoded copy here drifted behind the arm specs
    # once (2026-12-09: gate/FiLM/adaLN and the fine-tune pair were refused with
    # "runs under [...], got lim_t8_r_gate"), so every T8 protocol change must
    # land in t8.py only.
    "T8": set(T8_TRAIN_PROTOCOLS),
    "T9": {"upernet_frozen", "upernet_finetune"},
    "T10": {"rotated_frozen", "rotated_finetune"},
    # T11 LIM variants: each protocol is its own temporal-aggregation recipe,
    # implemented in lim_worker.t11 (no head) and lim_worker.t11_ltae (20-bin
    # LTAE2d); they must not be recorded under a shared protocol id.
    "T11": {
        "lim_s2_single",
        "lim_s2_median",
        "lim_s2_20bin",
        "lim_s2_20bin_finetune",
        "lim_s2_20bin_finetune_lr5e5",
        "lim_s2_20bin_finetune_lr1e5",
        "lim_s2_20bin_finetune_20ep_lr5e5",
    },
    # T13 image-only arms (plan v3.4) and the full fine-tune pair (FT-B0 / FT-R);
    # recipes live in lim_worker.t13.PROTOCOLS.
    "T13": {
        "whu_b0",
        "whu_b0_lr1e4",
        "whu_b0_lr3e3",
        "whu_r",
        "whu_r_aef2025",
        "whu_r_null_zero",
        "whu_r_null_shuffle",
        "whu_d",
        "whu_bcap",
        "whu_p",
        "whu_ft_b0",
        "whu_ft_b0_4band",
        "whu_ft_r",
        "whu_ft_nir",
        "whu_ft_nir_head",
        "whu_ft_galileo",
        "whu_ft_galileo_head",
        "whu_ft_galileo_f23_head",
        "whu_ft_sar",
        "whu_ft_galileo_rgbnir",
        "whu_ft_galileo_ft",
        "whu_ft_nir4",
        "whu_ft_dofa_head",
    },
    # T14 SpaceNet 7 change baseline; the recipe lives in lim_worker.t14. t14_b0 is
    # superseded (unweighted CE) and no longer trainable.
    "T14": {"t14_b0_wce"},
    # T16 Hebei forestry (3-class RGB, 1024 tiles): frozen/FT B0 and AEF 2024
    # AdaLN arms live in lim_worker.t16.
    "T16": set(T16_PROTOCOLS),
}


def emit(
    run_id: str, event: str, message: str, level: str = "info", progress: float | None = None
) -> None:
    emit_event(run_id, event, message, level=level, progress=progress)


def _fail(writer: RunWriter, run_id: str, event: str, message: str) -> int:
    emit(run_id, event, message, level="error")
    writer.fail(message)
    return 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def probe_t14(
    request: WorkerRequest, writer: RunWriter, event_log, model, device: str, run_dir: Path
) -> int:
    """Two-date frozen forward on one T14 test pair. Trains nothing."""
    import torch

    from lim_worker.t14 import load_rows as load_t14_rows
    from lim_worker.t14 import probe_pair

    run_id = request.run_id
    dtype = torch.float16 if device == "cuda" else torch.float32
    encoder = model.encoder
    if device == "cuda":
        encoder = encoder.half()  # same dtype as the training path
    try:
        rows = load_t14_rows(Path(request.manifest_path), "test")
        if not rows:
            return _fail(writer, run_id, "probe.manifest", "manifest has no T14 test pairs")
        report = probe_pair(encoder, rows[0], Path(request.data_root), device, dtype)
    except Exception as exc:  # noqa: BLE001 - probed for a readable reason
        return _fail(writer, run_id, "probe.forward", f"{type(exc).__name__}: {exc}")
    (run_dir / "probe_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    writer.add_artifact("report", "probe_report.json", "LIM T14 probe report (two-date forward)")
    shapes = " ".join(f"{lv['channels']}x{lv['height']}x{lv['width']}" for lv in report["levels"])
    strides = [lv["stride"] for lv in report["levels"]]
    summary = (
        f"pyramid {shapes}, strides {strides}, "
        f"{report['latency_s']:.3f}s for both dates, finite={report['finite']}"
    )
    event_log(run_id, "probe.forward", summary, progress=1.0)
    if not report["finite"]:
        return _fail(writer, run_id, "probe.forward", "non-finite values in LIM features")
    if not report["channels_match_protocol"]:
        return _fail(
            writer, run_id, "probe.forward", f"pyramid channels {shapes} differ from protocol"
        )
    writer.complete(f"probe passed: LIM MiT-Huge on T14 pair {report['sample']} -> {summary}")
    return 0


def probe_t16_aef_only(
    request: WorkerRequest,
    writer: RunWriter,
    event_log,
    task_spec: TaskSpec,
    protocol_spec: ProtocolSpec,
) -> int:
    """T16 AEF-only probe: validate the AEF cache and run one direct UPerNet forward.

    This path intentionally does not require ``AEF_T16_CHECKPOINT`` /
    ``LIM_CHECKPOINT``: the AEF-only protocol trains a fresh UPerNet head on
    cached AEF features and never loads LIM weights (review 2026-12-26 P3).
    """
    import torch

    run_id = request.run_id
    run_dir = Path(request.runs_root) / run_id
    manifest = Path(request.manifest_path)
    data_root = Path(request.data_root)
    try:
        require_no_group_leakage(manifest, task_spec.task_id)
        aef_year = int(protocol_spec.aef_year or t16_module.AEF_YEAR)
        aef_grid = str(protocol_spec.aef_grid or t16_module.AEF_GRID_FIXED64)
        if aef_grid != t16_module.AEF_GRID_FIXED64:
            raise ValueError(
                f"{protocol_spec.protocol_id}: AEF-only probe supports fixed64 only, "
                f"got {aef_grid!r}"
            )
        train_rows = t16_module.load_rows(manifest, "train")
        val_rows = t16_module.load_rows(manifest, "validation")
        test_rows = t16_module.load_rows(manifest, "test")
        if not (train_rows and val_rows and test_rows):
            raise ValueError("T16 manifest needs train, validation and test tiles")
        summary_path = (
            data_root / "derived" / t16_module.aef_dir_name(aef_year, aef_grid) / "summary.json"
        )
        if not summary_path.is_file():
            raise FileNotFoundError(f"missing AEF summary {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        declared_source_ids = t16_module.validate_aef_summary(
            summary, summary_path, aef_year, aef_grid
        )
        verified_year = summary.get("source_year_verified")
        source_ids = t16_module.preflight_aef_grids(
            train_rows + val_rows + test_rows,
            data_root,
            aef_year,
            source_ids=declared_source_ids,
            grid_mode=aef_grid,
            source_year_verified=int(verified_year) if verified_year is not None else None,
        )
        identity = t16_module.aef_input_identity(summary, source_ids=source_ids)
    except Exception as exc:  # noqa: BLE001 - probe records AEF/cache failures
        return _fail(writer, run_id, "probe.aef", f"{type(exc).__name__}: {exc}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    writer.update(model_checkpoint_sha256=identity)
    writer.update(
        tags={
            "device": device,
            "torch": torch.__version__,
            "aef_year": str(aef_year),
            "aef_grid": aef_grid,
            "aef_head": "upernet_single_level",
            "checkpoint_identity": "aef2024_input_identity",
            "aef_input_sha256": identity,
        }
    )
    event_log(
        run_id,
        "probe.aef",
        f"AEF cache OK: {len(train_rows) + len(val_rows) + len(test_rows)} tiles, "
        f"year {aef_year}, identity {identity[:12]}",
        progress=0.5,
    )
    try:
        row = test_rows[0]
        codes = t16_module.read_aef(data_root, row, aef_year, aef_grid, source_ids=source_ids)
        model = (
            t16_module.UPerNetHead([t16_module.AEF_DIM], t16_module.NUM_CLASSES).to(device).eval()
        )
        tensor = torch.from_numpy(codes[None]).to(device)
        with torch.inference_mode():
            logits = t16_module.aef_only_logits(model, tensor).float().cpu()
        finite = bool(torch.isfinite(logits).all().item())
        report = {
            "sample_id": row["sample_id"],
            "task": "T16 AEF-only direct UPerNet",
            "aef_year": aef_year,
            "aef_grid": aef_grid,
            "aef_input_sha256": identity,
            "codes_shape": list(codes.shape),
            "logits_shape": list(logits.shape),
            "finite": finite,
            "logits_min": float(logits.min().item()),
            "logits_max": float(logits.max().item()),
        }
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "probe_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        writer.add_artifact("report", "probe_report.json", "T16 AEF-only UPerNet probe report")
    except Exception as exc:  # noqa: BLE001 - probe records forward failures
        return _fail(writer, run_id, "probe.forward", f"{type(exc).__name__}: {exc}")
    if not finite:
        return _fail(
            writer,
            run_id,
            "probe.forward",
            f"non-finite AEF-only logits on {row['sample_id']} (shape {report['logits_shape']})",
        )
    writer.complete(
        f"probe passed: T16 AEF-only UPerNet on {row['sample_id']} -> "
        f"logits {report['logits_shape']}, finite={finite}"
    )
    return 0


def probe(request: WorkerRequest, writer: RunWriter, event_log) -> int:
    import torch

    run_id = request.run_id
    run_dir = Path(request.runs_root) / run_id
    task_spec: TaskSpec = load_yaml_spec(Path(request.task_config_path), TaskSpec)
    model_spec: ModelSpec = load_yaml_spec(Path(request.model_config_path), ModelSpec)
    protocol_spec: ProtocolSpec = load_yaml_spec(Path(request.protocol_config_path), ProtocolSpec)
    try:
        validate_model_protocol_pairing(model_spec, protocol_spec)
    except ValueError as exc:
        return _fail(writer, run_id, "probe.protocol", str(exc))

    event_log(run_id, "probe.start", "validating manifest, checkpoint, environment")
    audit = audit_task_manifest(Path(request.manifest_path), task_spec)
    strict_errors = audit.error_count - len(audit.leakage)
    if strict_errors:
        return _fail(
            writer,
            run_id,
            "probe.manifest",
            f"manifest audit failed with {strict_errors} errors: {audit.all_errors()[:3]}",
        )
    writer.update(tags={"manifest_samples": str(audit.sample_count)})
    event_log(
        run_id,
        "probe.manifest",
        f"manifest OK: {audit.sample_count} samples, splits {dict(audit.split_counts)}",
        progress=0.2,
    )

    if (
        task_spec.task_id == "T16"
        and T16_PROTOCOLS.get(protocol_spec.protocol_id, {}).get("arm") == "AEF"
    ):
        return probe_t16_aef_only(request, writer, event_log, task_spec, protocol_spec)

    checkpoint_value = os.environ.get(model_spec.checkpoint_env)
    if not checkpoint_value or not Path(checkpoint_value).is_file():
        return _fail(
            writer,
            run_id,
            "probe.checkpoint",
            f"checkpoint missing via {model_spec.checkpoint_env}: {checkpoint_value}",
        )
    checkpoint = Path(checkpoint_value)
    writer.update(model_checkpoint_sha256=_sha256(checkpoint))
    event_log(
        run_id,
        "probe.checkpoint",
        f"checkpoint OK: {checkpoint.name} ({checkpoint.stat().st_size / 1e6:.0f} MB)",
        progress=0.35,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    writer.update(tags={"torch_version": torch.__version__, "device": device})
    event_log(run_id, "probe.torch", f"torch {torch.__version__}, device {device}", progress=0.5)

    encoder = mit_huge()
    stats = load_encoder(checkpoint, encoder)
    if stats["missing"] or stats["unexpected"]:
        return _fail(writer, run_id, "probe.checkpoint", f"encoder load mismatch: {stats}")
    model = LimSegmentation(encoder, task_spec.num_outputs).to(device).eval()
    event_log(
        run_id,
        "probe.encoder",
        f"MiT-Huge loaded: {stats['loaded']} keys, {stats['dropped']} decoder keys dropped",
        progress=0.65,
    )

    if task_spec.task_id == "T14":
        # T14 rows are image pairs; the generic path below reads image_paths[0] only.
        return probe_t14(request, writer, event_log, model, device, run_dir)

    rows = load_rows(Path(request.manifest_path), "test")
    if not rows:
        return _fail(writer, run_id, "probe.manifest", "manifest has no test tiles")

    if task_spec.task_id == "T11":
        # T11 sidecars put the AEF grid in image_paths (not a raster); the LIM
        # probe decodes the aux S2 stack instead and reports the T11 pyramid.
        data_root = Path(request.data_root)
        try:
            from types import SimpleNamespace

            from lim_worker.t11 import _decode_row

            first = rows[0]
            sample = SimpleNamespace(
                aux_paths=first.get("aux_paths") or {},
                image_paths=first.get("image_paths") or [],
                label_path=first.get("label_path"),
                sample_id=first.get("sample_id"),
            )
            features, _ = _decode_row(sample, SimpleNamespace(data_root=data_root), 19, "single")
        except Exception as exc:  # noqa: BLE001 - probed for a readable reason
            return _fail(writer, run_id, "probe.decode", f"{type(exc).__name__}: {exc}")
        tensor = torch.from_numpy(features[None]).to(device)
        started = time.time()
        with torch.inference_mode():
            pyramid = model.encoder(tensor)
        latency = time.time() - started
        finite = bool(all(torch.isfinite(level).all() for level in pyramid))
        report = {
            "sample": first.get("sample_id"),
            "task": "T11 variant: lim_s2_single",
            "input_shapes": [list(f.shape[1:]) for f in pyramid],
            "latency_s": round(latency, 3),
            "finite": finite,
        }
        (run_dir / "probe_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        writer.add_artifact(
            "report", "probe_report.json", "LIM T11 probe report (feature decode + forward)"
        )
        writer.complete(
            "probe passed: LIM MiT-Huge on T11 sample "
            f"{rows[0]['sample_id']}; pyramid {[list(f.shape[1:]) for f in pyramid]}"
        )
        return 0

    crop, stride = tile_geometry(rows)
    row = rows[0]
    data_root = Path(request.data_root)
    pixels = read_rgb(data_root / row["image_paths"][0], tuple(row["window"])).astype("float32")
    # Probe normalisation only (/255, mean=std=0.5): the real run computes the
    # training-tile mean/std, which the probe cannot know before it trains.
    pixels = (pixels / 255.0 - 0.5) / 0.5
    tensor = torch.from_numpy(pixels.transpose(2, 0, 1)).to(device)[None]

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    started = time.time()
    try:
        with torch.inference_mode():
            features = model.encoder(tensor)
    except torch.cuda.OutOfMemoryError:
        if device == "cuda":
            torch.cuda.empty_cache()
        return _fail(
            writer,
            run_id,
            "probe.forward",
            f"{pixels.shape[0]}x{pixels.shape[1]} tile does not fit in GPU memory",
        )
    latency = time.time() - started
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    finite = bool(all(torch.isfinite(feat).all() for feat in features))
    shape = "x".join(str(dim) for dim in features[-1].shape)
    event_log(
        run_id,
        "probe.forward",
        f"pyramid {[tuple(f.shape[1:]) for f in features]} ({shape}), "
        f"strides {[crop // f.shape[-1] for f in features]}, {latency:.2f}s, "
        f"peak {peak_mb:.0f} MB, finite={finite}",
        progress=1.0,
    )
    report = {
        "tile": row["sample_id"],
        "crop_px": crop,
        "stride_px": stride,
        "pyramid": [list(feat.shape) for feat in features],
        "encoder_params": sum(p.numel() for p in model.encoder.parameters()),
        "head_params": sum(p.numel() for p in model.head.parameters()),
        "normalisation": "probe-only /255 then mean=std=0.5",
        "latency_s": round(latency, 3),
        "peak_gpu_mb": round(peak_mb, 1),
        "finite": finite,
    }
    (run_dir / "probe_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    writer.add_artifact("report", "probe_report.json", "LIM probe report (pyramid and cost)")
    if not finite:
        return _fail(writer, run_id, "probe.forward", "non-finite values in LIM features")
    writer.update(
        tags={
            "pyramid": shape,
            "crop_px": str(crop),
            "stride_px": str(stride),
            "peak_gpu_mb": f"{peak_mb:.0f}",
        }
    )
    writer.complete(
        f"probe passed: LIM MiT-Huge on {row['sample_id']} ({crop}px tile) -> "
        f"{[tuple(f.shape[1:]) for f in features]}, peak {peak_mb:.0f} MB"
    )
    return 0


def train_action(request: WorkerRequest, writer: RunWriter, event_log) -> int:
    run_id = request.run_id
    from rs_backbone_eval.repro import seed_everything

    seed_everything(request.seed)
    task_spec: TaskSpec = load_yaml_spec(Path(request.task_config_path), TaskSpec)
    model_spec: ModelSpec = load_yaml_spec(Path(request.model_config_path), ModelSpec)
    if task_spec.task_id not in TASK_IDS:
        return _fail(
            writer,
            run_id,
            "train.task",
            f"lim worker only implements {sorted(TASK_IDS)}, got {task_spec.task_id}",
        )
    protocol: ProtocolSpec = load_yaml_spec(Path(request.protocol_config_path), ProtocolSpec)
    if request.resume_from and task_spec.task_id not in {"T9", "T10"}:
        return _fail(
            writer,
            run_id,
            "train.resume",
            f"this worker resumes T9/T10 only, got {task_spec.task_id}",
        )
    allowed = TASK_PROTOCOLS[task_spec.task_id]
    if protocol.protocol_id not in allowed:
        return _fail(
            writer,
            run_id,
            "train.protocol",
            f"{task_spec.task_id} runs under {sorted(allowed)}, got {protocol.protocol_id}",
        )
    try:
        validate_model_protocol_pairing(model_spec, protocol)
    except ValueError as exc:
        return _fail(writer, run_id, "train.protocol", str(exc))
    t16_recipe = T16_PROTOCOLS.get(protocol.protocol_id) if task_spec.task_id == "T16" else None
    checkpoint: Path | None = None
    if not t16_recipe or t16_recipe.get("arm") != "AEF":
        checkpoint_value = os.environ.get(model_spec.checkpoint_env)
        if not checkpoint_value or not Path(checkpoint_value).is_file():
            return _fail(
                writer,
                run_id,
                "train.checkpoint",
                f"checkpoint missing via {model_spec.checkpoint_env}: {checkpoint_value}",
            )
        checkpoint = Path(checkpoint_value)
        writer.attach_checkpoint(checkpoint)
    try:
        if task_spec.task_id == "T13" and protocol.protocol_id == "whu_ft_dofa_head":
            from lim_worker.t13_dofa_train import train_dofa

            return train_dofa(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                model_id=model_spec.model_id,
            )
        if task_spec.task_id == "T13" and protocol.protocol_id == "whu_ft_nir4":
            from lim_worker.t13_stem4_train import train_stem4

            return train_stem4(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                model_id=model_spec.model_id,
            )
        if task_spec.task_id == "T13" and protocol.protocol_id in FUSION_PROTOCOL_IDS:
            from lim_worker.t13_fusion_train import train_fusion

            return train_fusion(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                model_id=model_spec.model_id,
            )
        if task_spec.task_id == "T13":
            from lim_worker.t13 import train_t13

            return train_t13(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                checkpoint=checkpoint,
                model_id=model_spec.model_id,
            )
        if task_spec.task_id == "T14":
            from lim_worker.t14 import train_t14

            return train_t14(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                checkpoint=checkpoint,
            )
        if task_spec.task_id == "T16":
            from lim_worker.t16 import train_t16

            return train_t16(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                checkpoint=checkpoint,
                model_id=model_spec.model_id,
            )
        if task_spec.task_id == "T10":
            return train_t10(
                request,
                writer,
                event_log,
                checkpoint=checkpoint,
                freeze_backbone=not protocol.train_backbone,
                num_classes=task_spec.num_outputs,
                task_id=task_spec.task_id,
                metric_name=task_spec.primary_metric.name,
                normalization=model_spec.normalization,
            )
        if task_spec.task_id == "T11":
            if protocol.protocol_id in {
                "lim_s2_20bin",
                "lim_s2_20bin_finetune",
                "lim_s2_20bin_finetune_lr5e5",
                "lim_s2_20bin_finetune_lr1e5",
                "lim_s2_20bin_finetune_20ep_lr5e5",
            }:
                from lim_worker.t11_ltae import train_t11_ltae

                return train_t11_ltae(
                    request,
                    writer,
                    event_log,
                    protocol=protocol,
                    task_spec=task_spec,
                    checkpoint=checkpoint,
                )
            from lim_worker.t11 import train_t11

            return train_t11(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                checkpoint=checkpoint,
            )
        if task_spec.task_id == "T8":
            from lim_worker.t8 import train_t8_run

            return train_t8_run(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                checkpoint=checkpoint,
                model_id=model_spec.model_id,
            )
        return train_t9(
            request,
            writer,
            event_log,
            checkpoint=checkpoint,
            freeze_backbone=not protocol.train_backbone,
            num_classes=task_spec.num_outputs,
            task_id=task_spec.task_id,
            metric_name=task_spec.primary_metric.name,
            normalization=model_spec.normalization,
        )
    except Exception as exc:  # noqa: BLE001 - the worker must record every failure
        return _fail(writer, run_id, "train.crash", f"{type(exc).__name__}: {exc}")


def supports_locked_evaluate(task_id: str, protocol_id: str) -> bool:
    """Whether this worker can score the task/protocol on the locked test split."""
    if task_id == "T8":
        # Single source of truth with t8.py: the frozen baseline, both fine-tune
        # protocols and the R/AEF arms (and their nulls) may be scored on test.
        from lim_worker.t8 import T8_EVALUATE_PROTOCOLS

        return protocol_id in T8_EVALUATE_PROTOCOLS
    return task_id == "T13" and protocol_id in EVALUATE_PROTOCOL_IDS


def evaluate_action(request: WorkerRequest, writer: RunWriter, event_log) -> int:
    """Locked test score of one trained T8 or T13 run (separate from training)."""
    run_id = request.run_id
    task_spec: TaskSpec = load_yaml_spec(Path(request.task_config_path), TaskSpec)
    model_spec: ModelSpec = load_yaml_spec(Path(request.model_config_path), ModelSpec)
    protocol: ProtocolSpec = load_yaml_spec(Path(request.protocol_config_path), ProtocolSpec)
    if not supports_locked_evaluate(task_spec.task_id, protocol.protocol_id):
        return _fail(
            writer,
            run_id,
            "evaluate.protocol",
            "only T8, T13 fusion and four-band protocols have a locked evaluate step",
        )

    if task_spec.task_id == "T8":
        from lim_worker.t8 import evaluate_t8_run

        try:
            return evaluate_t8_run(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                model_id=model_spec.model_id,
            )
        except Exception as exc:  # noqa: BLE001 - the worker must record every failure
            return _fail(writer, run_id, "evaluate.crash", f"{type(exc).__name__}: {exc}")

    try:
        if protocol.protocol_id == "whu_ft_dofa_head":
            from lim_worker.t13_dofa_eval import evaluate_dofa

            return evaluate_dofa(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                model_id=model_spec.model_id,
            )
        if protocol.protocol_id == "whu_ft_b0_4band":
            from lim_worker.t13_ft4_eval import evaluate_ft4

            return evaluate_ft4(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                model_id=model_spec.model_id,
            )
        if protocol.protocol_id == "whu_ft_nir4":
            from lim_worker.t13_stem4_eval import evaluate_stem4

            return evaluate_stem4(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                model_id=model_spec.model_id,
            )
        from lim_worker.t13_fusion_eval import evaluate_fusion

        return evaluate_fusion(
            request,
            writer,
            event_log,
            protocol=protocol,
            task_spec=task_spec,
            model_id=model_spec.model_id,
        )
    except Exception as exc:  # noqa: BLE001 - the worker must record every failure
        return _fail(writer, run_id, "evaluate.crash", f"{type(exc).__name__}: {exc}")


ACTIONS = {"probe": probe, "train": train_action, "evaluate": evaluate_action}


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: runner.py <request.json>", file=sys.stderr)
        return 2
    request = WorkerRequest.model_validate(
        json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    )
    task_spec = load_yaml_spec(Path(request.task_config_path), TaskSpec)
    protocol_spec = load_yaml_spec(Path(request.protocol_config_path), ProtocolSpec)
    model_spec = load_yaml_spec(Path(request.model_config_path), ModelSpec)

    writer = RunWriter(
        Path(request.runs_root) / request.run_id,
        run_id=request.run_id,
        task_spec=task_spec,
        protocol_spec=protocol_spec,
        model_id=model_spec.model_id,
        seed=request.seed,
        manifest_sha256=manifest_sha256(Path(request.manifest_path)),
        worker="lim_worker",
    )
    writer.persist()

    emit(request.run_id, "worker.start", f"action {request.action}, seed {request.seed}")
    handler = ACTIONS.get(request.action)
    if handler is None:
        return _fail(
            writer,
            request.run_id,
            "worker.action",
            f"action not implemented in lim worker: {request.action}",
        )
    code = handler(request, writer, emit)
    emit(request.run_id, "worker.exit", f"exit code {code}", level="debug")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
