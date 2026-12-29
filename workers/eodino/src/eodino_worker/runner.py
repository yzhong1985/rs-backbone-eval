"""EO-DINO worker entry point (T8 FBP/GF-2 frozen MSI probe first).

The worker is isolated in its own uv environment; it loads the vendored
``EODINOModel.py`` (from the user-provided EO-DINO extraction), reads the
external checkpoint via ``EODINO_CHECKPOINT`` and writes the same run contract
as the other model workers. ``probe`` verifies manifest/checkpoint/torch and a
single forward; ``train`` runs T8 with the protocol declared recipe.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from rs_backbone_eval.contracts import WorkerRequest
from rs_backbone_eval.data.manifest import manifest_sha256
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

TASK_IDS = {"T8", "T13", "T11", "T11P"}
T8_PROTOCOLS = {
    "eodino_t8_msi_frozen": {
        "head": "lite_spatial_head",
        "feature_dim": 4096,
        "head_channels": 4096,
    },
    "eodino_t8_msi_ft": {
        "head": "lite_spatial_head",
        "feature_dim": 4096,
        "head_channels": 4096,
    },
}
T13_PROTOCOLS = {
    "eodino_t13_msi_frozen": {
        "head": "upernet",
        "feature_dim": 4096,
        "head_channels": 4096,
    },
    "eodino_t13_msi_ft": {
        "head": "upernet",
        "feature_dim": 4096,
        "head_channels": 4096,
    },
}
T11P_PROTOCOLS = {
    "eodino_t11p_msi6_frozen": {
        "head": "conv1x1",
        "feature_dim": 4096,
        "head_channels": 4096,
    },
    "eodino_t11p_msi6_ft": {
        "head": "conv1x1",
        "feature_dim": 4096,
        "head_channels": 4096,
    },
}
T11_PROTOCOLS = {
    "eodino_t11_s2_20bin_frozen": {
        "head": "ltae2d_upernet",
        "feature_dim": 4096,
        "head_channels": 256,
    },
    "eodino_t11_s2_20bin_ft": {
        "head": "ltae2d_upernet",
        "feature_dim": 4096,
        "head_channels": 256,
    },
}


def _load_module(name: str):
    if __package__ in (None, ""):
        return __import__(f"eodino_worker.{name}", fromlist=[name])
    return __import__(f"{__package__}.{name}", fromlist=[name])


def _load_t8():
    return _load_module("t8")


def _audit_manifest(path: Path, task_spec: TaskSpec):
    return _load_module("validation").audit_eodino_manifest(path, task_spec)


def emit(
    run_id: str, event: str, message: str, level: str = "info", progress: float | None = None
) -> None:
    emit_event(run_id, event, message, level=level, progress=progress)


def _fail(writer: RunWriter, run_id: str, event: str, message: str) -> int:
    emit(run_id, event, message, level="error")
    writer.fail(message)
    return 1


def probe(request: WorkerRequest, writer: RunWriter, event_log) -> int:
    run_id = request.run_id
    task_spec: TaskSpec = load_yaml_spec(Path(request.task_config_path), TaskSpec)
    model_spec: ModelSpec = load_yaml_spec(Path(request.model_config_path), ModelSpec)
    protocol_spec: ProtocolSpec = load_yaml_spec(Path(request.protocol_config_path), ProtocolSpec)

    if task_spec.task_id != "T8":
        return _fail(
            writer,
            run_id,
            "probe.task",
            f"eodino probe currently validates T8 only, got {task_spec.task_id}",
        )
    try:
        validate_model_protocol_pairing(model_spec, protocol_spec)
    except ValueError as exc:
        return _fail(writer, run_id, "probe.protocol", str(exc))
    if protocol_spec.protocol_id not in T8_PROTOCOLS:
        return _fail(
            writer,
            run_id,
            "probe.protocol",
            f"eodino worker has no T8 recipe for {protocol_spec.protocol_id}",
        )
    try:
        audit = _audit_manifest(Path(request.manifest_path), task_spec)
    except Exception as exc:  # noqa: BLE001 - probe must report manifest failures
        return _fail(writer, run_id, "probe.manifest", str(exc))
    writer.update(
        tags={
            "manifest_samples": str(audit.sample_count),
            "manifest_leakage_groups": str(len(audit.leakage)),
        }
    )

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
    try:
        import torch

        t8 = _load_t8()
    except Exception as exc:  # noqa: BLE001 - probe must report import/torch errors
        return _fail(writer, run_id, "probe.torch", f"{type(exc).__name__}: {exc}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        manifest = Path(request.manifest_path)
        if hasattr(t8, "require_split_chips"):
            split_chips = t8.require_split_chips(manifest)
        elif hasattr(t8, "split_chips"):
            split_chips = {}
            for split in ("train", "validation", "test"):
                dataset = t8.split_chips(manifest, split)
                count = len(dataset.full_grid())
                if not count:
                    raise ValueError(f"T8 {split} split has no 224x224 chip")
                split_chips[split] = count
        else:
            split_chips = {}
        if split_chips:
            writer.update(
                tags={
                    "split_chips": ",".join(
                        f"{split}={count}" for split, count in split_chips.items()
                    )
                }
            )
        backbone = t8.build_backbone(checkpoint, freeze=True)
        model = t8.build_model(backbone, freeze_backbone=True).to(device)
        sample_id, chip = t8.read_probe_chip(Path(request.manifest_path))
        report = t8.run_probe(model, chip, t8.BANDS, t8.WAVELENGTHS_NM, device, sample_id)
    except Exception as exc:  # noqa: BLE001 - worker must record probe failures
        return _fail(writer, run_id, "probe.forward", f"{type(exc).__name__}: {exc}")
    (Path(request.runs_root) / run_id / "probe_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    writer.add_artifact("report", "probe_report.json", "EO-DINO T8 probe report")
    if not report["finite"]:
        return _fail(
            writer,
            run_id,
            "probe.forward",
            f"non-finite EO-DINO logits on {report['sample_id']} (shape {report['logits_shape']})",
        )
    writer.update(
        tags={
            "device": device,
            "torch": torch.__version__,
            "bands": ",".join(t8.BANDS),
            "wavelengths_nm": ",".join(f"{value:g}" for value in t8.WAVELENGTHS_NM),
            "eodino_backbone": "vit_large_patch16",
            "eodino_head": "msi_dynamic_patchify",
        }
    )
    writer.complete(
        f"probe passed: EO-DINO ViT-L/16 MSI on {report['sample_id']} -> "
        f"logits {report['logits_shape']}, finite={report['finite']}"
    )
    return 0


def train_action(request: WorkerRequest, writer: RunWriter, event_log) -> int:
    run_id = request.run_id
    from rs_backbone_eval.repro import seed_everything

    seed_everything(request.seed)
    task_spec: TaskSpec = load_yaml_spec(Path(request.task_config_path), TaskSpec)
    model_spec: ModelSpec = load_yaml_spec(Path(request.model_config_path), ModelSpec)
    protocol: ProtocolSpec = load_yaml_spec(Path(request.protocol_config_path), ProtocolSpec)

    if task_spec.task_id not in TASK_IDS:
        return _fail(
            writer,
            run_id,
            "train.task",
            f"eodino worker only implements {sorted(TASK_IDS)}, got {task_spec.task_id}",
        )
    try:
        validate_model_protocol_pairing(model_spec, protocol)
    except ValueError as exc:
        return _fail(writer, run_id, "train.protocol", str(exc))
    recipes = {
        "T8": T8_PROTOCOLS,
        "T13": T13_PROTOCOLS,
        "T11": T11_PROTOCOLS,
        "T11P": T11P_PROTOCOLS,
    }[task_spec.task_id]
    if protocol.protocol_id not in recipes:
        return _fail(
            writer,
            run_id,
            "train.protocol",
            f"eodino worker has no {task_spec.task_id} recipe for {protocol.protocol_id}",
        )
    checkpoint_value = os.environ.get(model_spec.checkpoint_env)
    if not checkpoint_value or not Path(checkpoint_value).is_file():
        return _fail(
            writer,
            run_id,
            "train.checkpoint",
            f"checkpoint missing via {model_spec.checkpoint_env}: {checkpoint_value}",
        )
    checkpoint = Path(checkpoint_value)
    try:
        audit = _audit_manifest(Path(request.manifest_path), task_spec)
    except Exception as exc:  # noqa: BLE001 - manifest is validated before loading weights
        return _fail(writer, run_id, "train.manifest", str(exc))
    writer.update(
        tags={
            "manifest_samples": str(audit.sample_count),
            "manifest_leakage_groups": str(len(audit.leakage)),
        }
    )
    writer.attach_checkpoint(checkpoint)
    try:
        if task_spec.task_id == "T8":
            t8 = _load_t8()
            return t8.train_t8(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                checkpoint=checkpoint,
                model_id=model_spec.model_id,
            )
        if task_spec.task_id == "T13":
            t13 = _load_module("t13")
            return t13.train_t13(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                checkpoint=checkpoint,
                model_id=model_spec.model_id,
            )
        if task_spec.task_id == "T11":
            t11 = _load_module("t11")
            return t11.train_t11(
                request,
                writer,
                event_log,
                protocol=protocol,
                task_spec=task_spec,
                checkpoint=checkpoint,
                model_id=model_spec.model_id,
            )
        t11p = _load_module("t11p")
        return t11p.train_t11p(
            request,
            writer,
            event_log,
            protocol=protocol,
            task_spec=task_spec,
            checkpoint=checkpoint,
            model_id=model_spec.model_id,
        )
    except Exception as exc:  # noqa: BLE001 - worker must record every failure
        return _fail(writer, run_id, "train.crash", f"{type(exc).__name__}: {exc}")


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


ACTIONS = {"probe": probe, "train": train_action}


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
        worker="eodino_worker",
    )
    writer.persist()
    emit(request.run_id, "worker.start", f"action {request.action}, seed {request.seed}")
    handler = ACTIONS.get(request.action)
    if handler is None:
        return _fail(
            writer,
            request.run_id,
            "worker.action",
            f"action not implemented in eodino worker: {request.action}",
        )
    code = handler(request, writer, emit)
    emit(request.run_id, "worker.exit", f"exit code {code}", level="debug")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
