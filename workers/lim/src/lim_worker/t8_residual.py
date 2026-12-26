"""Post-hoc T8 residual correction from a mature FT-B0 checkpoint.

This is the T8 plan §5 stage-3 arm: load a completed pure-image FT-B0
checkpoint (``RS_EVAL_T8_BASE_RUN``), freeze its encoder and UPerNet head, and
train a small zero-initialised residual head that reads the UPerNet decoder
fused feature plus an external annual embedding. The residual logits start at
exactly zero, so initial predictions are bit-identical to FT-B0.

``RS_EVAL_T8_BASE_RUN`` names a completed T8 FT-B0 run in the same ledger. Its
checkpoint bytes are verified against the recorded hash and copied into the
new run's tags. ``aef_mode`` comes from the arm table: real / zero / shuffle /
none (the last is an image-only residual control with no embedding dataset).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from rs_backbone_eval.data.manifest import manifest_sha256
from rs_backbone_eval.evaluation import to_metric_records
from rs_backbone_eval.gf2_chips import (
    IGNORE_INDEX,
    TRAIN_CHIPS_PER_SCENE,
    VALIDATION_CHIPS_PER_SCENE,
    VALIDATION_DRAW_SEED,
    epoch_seed,
)
from rs_backbone_eval.repro import random_init_requested
from rs_backbone_eval.schedule import build_scheduler

from .arms import AEF_DIM, ArmModel, decode_aef
from .mit import mit_huge
from .t8 import (
    AEF_SIZE,
    CHANNELS,
    T8_ARM_SPECS,
    T8_RESIDUAL_PROTOCOLS,
    _copy_training_budget,
    _int_env,
    _sha256_file,
    aef_extraction_fingerprint,
    chips_for,
    embedding_dims,
    embedding_pool,
    embedding_root,
    embedding_source,
    inherited_provenance,
    normalise,
    requires_aef_fingerprint,
    runtime_provenance,
)


class ResidualFusionHead(nn.Module):
    """Small zero-initialised logit residual from fused decoder + embedding."""

    def __init__(
        self,
        *,
        fused_dim: int = 256,
        embedding_dim: int = AEF_DIM,
        num_classes: int = 25,
        hidden: int = 128,
        pool: str = "spatial",
        use_embedding: bool = True,
    ):
        super().__init__()
        self.use_embedding = bool(use_embedding)
        self.pool = pool
        self.image_proj = nn.Sequential(
            nn.Conv2d(fused_dim, hidden, 1, bias=False),
            nn.GroupNorm(_groups(hidden), hidden),
            nn.GELU(),
        )
        self.emb_proj = (
            nn.Sequential(
                nn.Conv2d(embedding_dim, hidden, 1, bias=False),
                nn.GroupNorm(_groups(hidden), hidden),
                nn.GELU(),
            )
            if self.use_embedding
            else None
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(hidden), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(hidden), hidden),
            nn.GELU(),
        )
        self.out = nn.Conv2d(hidden, num_classes, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        fused: torch.Tensor,
        aef: torch.Tensor | None = None,
        aef_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        image_h = self.image_proj(fused)
        if not self.use_embedding:
            emb_h = torch.zeros_like(image_h)
        else:
            if aef is None:
                raise RuntimeError("residual embedding arm needs an embedding tensor")
            if self.pool == "global":
                if aef_valid is None:
                    pooled = aef.mean(dim=(-2, -1), keepdim=True)
                else:
                    weight = aef_valid.to(aef.dtype)
                    denom = weight.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
                    pooled = (aef * weight).sum(dim=(-2, -1), keepdim=True) / denom
                pooled = pooled.expand(-1, -1, fused.shape[-2], fused.shape[-1])
                emb_h = self.emb_proj(pooled)
            else:
                emb_h = self.emb_proj(aef)
                if emb_h.shape[-2:] != fused.shape[-2:]:
                    emb_h = F.interpolate(
                        emb_h, size=fused.shape[-2:], mode="bilinear", align_corners=False
                    )
        residual = self.out(self.fuse(torch.cat([image_h, emb_h], dim=1)))
        return residual


def _groups(channels: int, preferred: int = 8) -> int:
    for groups in (preferred, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


BASE_PROTOCOL_ID = "lim_t8_finetune_cos"


def _audit_base_record(record: dict) -> None:
    from rs_backbone_eval import audit as audit_module

    repo = Path(audit_module.__file__).resolve().parents[2]
    fixes = audit_module.required_fixes(
        record["task_id"],
        record["model_id"],
        (record.get("training") or {}).get("regime", ""),
        record.get("protocol_id"),
    )
    verdict = audit_module.Ancestry(repo).verdict(record.get("git_commit"), fixes)
    if verdict != audit_module.OK:
        raise RuntimeError(f"base run fails audit ancestry: {verdict}")


def _validate_base_record(
    base_run: str,
    runs_root: Path,
    model_id: str,
    *,
    seed: int,
    manifest_path: Path,
    config_root: Path,
) -> tuple[dict, Path, str]:
    """Validate the FT-B0 provenance and return ``(record, checkpoint, sha256)``.

    Used both when a residual head is trained and when it is evaluated: an old
    or superseded image baseline must never be re-interpreted as the legitimate
    base of a residual run (review 2026-12-17 P1).
    """
    from rs_backbone_eval.data.manifest import manifest_sha256
    from rs_backbone_eval.registry import ProtocolSpec, load_yaml_spec

    record_path = runs_root / base_run / "run.json"
    if not record_path.is_file():
        raise FileNotFoundError(f"base FT-B0 run missing: {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("status") != "completed":
        raise RuntimeError(f"base run {base_run} is {record.get('status')}, not completed")
    if record.get("task_id") != "T8" or record.get("model_id") != model_id:
        raise RuntimeError(f"base run {base_run} is not a T8/{model_id} run")
    tags = record.get("tags") or {}
    if tags.get("superseded"):
        raise RuntimeError(f"base run {base_run} is superseded")
    if tags.get("smoke", "no") != "no":
        raise RuntimeError(f"base run {base_run} is a smoke run")
    if record.get("protocol_id") != BASE_PROTOCOL_ID:
        raise RuntimeError(
            f"base run {base_run} protocol {record.get('protocol_id')!r} is not {BASE_PROTOCOL_ID}"
        )
    if tags.get("arm", "B0") != "B0":
        raise RuntimeError(f"base run {base_run} is not an image-only B0 run")
    if tags.get("aef_mode", "none") != "none" or tags.get("inject_mode", "none") != "none":
        raise RuntimeError(f"base run {base_run} has embedding injection")
    if tags.get("embedding_source", "") not in ("", None):
        raise RuntimeError(f"base run {base_run} used an external embedding source")
    if int(tags.get("chip_size") or 224) != 224:
        raise RuntimeError(f"base run {base_run} is not a 224-chip run")
    if (tags.get("label_scheme") or "fbp24") != "fbp24":
        raise RuntimeError(f"base run {base_run} is not a 24-class FBP run")
    if (tags.get("train_label_filter") or "no") != "no":
        raise RuntimeError(f"base run {base_run} used the 512 label filter")
    if int(record.get("seed", -1)) != int(seed):
        raise RuntimeError(
            f"base run {base_run} seed {record.get('seed')!r} != requested seed {seed}"
        )
    recorded_manifest = (record.get("dataset") or {}).get("manifest_sha256")
    if recorded_manifest != manifest_sha256(manifest_path):
        raise RuntimeError(
            f"base run {base_run} used a different manifest "
            f"({str(recorded_manifest)[:12]} != {manifest_sha256(manifest_path)[:12]})"
        )
    base_protocol_path = Path(config_root) / "protocols" / f"{BASE_PROTOCOL_ID}.yaml"
    if not base_protocol_path.is_file():
        raise FileNotFoundError(f"base protocol config missing: {base_protocol_path}")
    base_protocol = load_yaml_spec(base_protocol_path, ProtocolSpec)
    if base_protocol.epochs is None:
        raise RuntimeError(f"{BASE_PROTOCOL_ID} declares no epochs")
    completed_epochs = (record.get("training") or {}).get("epochs_completed")
    if completed_epochs is None or int(completed_epochs) != int(base_protocol.epochs):
        raise RuntimeError(
            f"base run {base_run} completed {completed_epochs!r} epochs, "
            f"expected {base_protocol.epochs}"
        )
    if (record.get("training") or {}).get("regime") != base_protocol.regime:
        raise RuntimeError(
            f"base run {base_run} regime {(record.get('training') or {}).get('regime')!r} "
            f"!= {base_protocol.regime!r}"
        )
    _audit_base_record(record)
    checkpoint = runs_root / base_run / "t8" / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"base checkpoint missing: {checkpoint}")
    digest = _sha256_file(checkpoint)
    recorded = record.get("model_checkpoint_sha256")
    if not recorded or recorded != digest:
        raise RuntimeError(f"base checkpoint hash mismatch for {base_run}: {digest} != {recorded}")
    return record, checkpoint, digest


def _load_base(
    base_run: str,
    runs_root: Path,
    model_id: str,
    *,
    seed: int,
    manifest_path: Path,
    config_root: Path,
) -> tuple[dict, str, dict]:
    record, checkpoint, digest = _validate_base_record(
        base_run,
        runs_root,
        model_id,
        seed=seed,
        manifest_path=manifest_path,
        config_root=config_root,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return state, digest, record


def _residual_mode(protocol) -> tuple[str, bool, int, str]:
    spec = T8_ARM_SPECS.get(protocol.protocol_id)
    if spec is None or spec.get("arm") != "Residual":
        raise ValueError(f"not a T8 residual protocol: {protocol.protocol_id}")
    mode = str(spec.get("aef", "real"))
    use_embedding = mode != "none"
    embedding_source(protocol)
    dims = embedding_dims(protocol)
    pool = embedding_pool(protocol)
    if not use_embedding and spec.get("aef") != "none":
        raise ValueError(f"invalid residual mode {mode!r}")
    return mode, use_embedding, dims, pool


def _forward_residual(
    encoder: nn.Module,
    base_head: nn.Module,
    residual_head: ResidualFusionHead,
    image: torch.Tensor,
    aef: torch.Tensor | None,
    aef_valid: torch.Tensor | None,
) -> torch.Tensor:
    with torch.no_grad():
        feats = encoder(image)
        base_logits, fused = base_head.forward_features(feats, output_size=image.shape[-2:])
    residual = residual_head(fused, aef, aef_valid)
    if residual.shape[-2:] != base_logits.shape[-2:]:
        residual = F.interpolate(
            residual, size=base_logits.shape[-2:], mode="bilinear", align_corners=False
        )
    return base_logits + residual


def _evaluate_residual(
    encoder: nn.Module,
    base_head: nn.Module,
    residual_head: ResidualFusionHead,
    loader,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    use_embedding: bool,
    num_classes: int,
    min_class: int,
) -> float:
    from .t8 import _matrix_mean_iou, confusion

    encoder.eval()
    base_head.eval()
    residual_head.eval()
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.long)
    with torch.no_grad():
        for batch in loader:
            image = normalise(batch["image"].cuda().float(), mean, std)
            aef = None
            aef_valid = None
            if use_embedding:
                aef, aef_valid = decode_aef(batch["aef"].cuda())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = _forward_residual(encoder, base_head, residual_head, image, aef, aef_valid)
            if not torch.isfinite(logits).all():
                raise RuntimeError("non-finite residual logits; no checkpoint is selected")
            pred = logits.argmax(dim=1).cpu()
            target = batch["label"]
            if "score_box" in batch:
                boxes = batch["score_box"]
                if isinstance(boxes, (list, tuple)):
                    boxes = torch.stack([torch.as_tensor(box) for box in boxes])
                for sample, box in enumerate(boxes.tolist()):
                    x0, y0, x1, y1 = box
                    matrix += confusion(
                        pred[sample : sample + 1, y0:y1, x0:x1],
                        target[sample : sample + 1, y0:y1, x0:x1],
                        num_classes,
                    )
            else:
                matrix += confusion(pred, target, num_classes)
    return _matrix_mean_iou(matrix, min_class)


def _build_base(encoder_state: dict, head_state: dict, num_classes: int):
    encoder = mit_huge(in_chans=4)
    encoder.load_state_dict(encoder_state, strict=True)
    base = ArmModel("B0", CHANNELS, num_classes)
    base.head.load_state_dict(head_state, strict=True)
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    encoder.eval()
    base.eval()
    return encoder, base.head


def train_t8_residual_run(request, writer, emit, *, protocol, task_spec, model_id) -> int:
    if protocol.protocol_id not in T8_RESIDUAL_PROTOCOLS:
        raise ValueError(f"not a T8 residual protocol: {protocol.protocol_id}")
    run_id = request.run_id
    base_run = os.environ.get("RS_EVAL_T8_BASE_RUN", "")
    if not base_run:
        raise ValueError("set RS_EVAL_T8_BASE_RUN to the completed FT-B0 training run")
    runs_root = Path(request.runs_root)
    state, base_sha, base_record = _load_base(
        base_run,
        runs_root,
        model_id,
        seed=request.seed,
        manifest_path=Path(request.manifest_path),
        config_root=Path(request.task_config_path).parents[1],
    )
    if random_init_requested():
        raise ValueError(
            "LIM T8 residual rebuilds its pretrained base; RS_EVAL_INIT=random is not supported"
        )
    base_tags = (base_record or {}).get("tags") or {}
    provenance = runtime_provenance()
    init_sha = str(
        base_tags.get("init_checkpoint_sha256")
        or base_tags.get("pretrained_checkpoint_sha256")
        or ""
    )
    init_tags = {"init": str(base_tags.get("init") or "pretrained")}
    if init_sha:
        init_tags["init_checkpoint_sha256"] = init_sha
    writer.update(tags={**provenance, **init_tags})
    epochs = _int_env("LIM_WORKER_EPOCHS", protocol.epochs or 0)
    micro = _int_env("LIM_WORKER_MICRO_BATCH", 2)
    workers = _int_env("LIM_WORKER_NUM_WORKERS", 6)
    limit_scenes = _int_env("LIM_WORKER_LIMIT_SCENES", 0)
    limit_steps = _int_env("LIM_WORKER_LIMIT_STEPS", 0)
    smoke = bool(os.environ.get("LIM_WORKER_EPOCHS") or limit_scenes or limit_steps)
    scene_root = Path(os.environ.get("RS_EVAL_FBP_ROOT", "/geodata/Five-Billion-Pixels")).resolve()
    mode, use_embedding, dims, pool = _residual_mode(protocol)
    source = embedding_source(protocol)
    aef_year = protocol.aef_year or 2017
    aef_size = protocol.aef_size or AEF_SIZE
    chip_size = protocol.chip_size or 224
    scheme = protocol.label_scheme or "fbp24"
    from .t8 import LABEL_SCHEMES

    num_classes, label_lut = LABEL_SCHEMES[scheme]
    min_class = 1 if scheme == "gid5" else 0
    embedding_root_path = None
    if use_embedding:
        embedding_root_path = embedding_root(source)
        if not embedding_root_path.is_dir():
            raise FileNotFoundError(f"T8 {source} embedding root not found: {embedding_root_path}")
    fingerprint = ""
    if use_embedding and requires_aef_fingerprint("Residual", mode):
        fingerprint = aef_extraction_fingerprint(
            Path(request.manifest_path),
            embedding_root_path,
            aef_year,
            splits=("train", "validation"),
            aef_size=aef_size,
            source=source,
        )
    train_ds = chips_for(
        Path(request.manifest_path),
        "train",
        scene_root,
        limit=limit_scenes,
        aef_root=embedding_root_path,
        aef_mode=mode if use_embedding else "none",
        aef_year=aef_year if use_embedding else None,
        aef_size=aef_size,
        chip=chip_size,
        embedding_source=source,
        embedding_dims=dims,
        label_lut=label_lut,
    )
    val_ds = chips_for(
        Path(request.manifest_path),
        "validation",
        scene_root,
        limit=limit_scenes,
        aef_root=embedding_root_path,
        aef_mode=mode if use_embedding else "none",
        aef_year=aef_year if use_embedding else None,
        aef_size=aef_size,
        chip=chip_size,
        embedding_source=source,
        embedding_dims=dims,
        label_lut=label_lut,
    )
    val_ds.set_chips(val_ds.draw(VALIDATION_CHIPS_PER_SCENE, VALIDATION_DRAW_SEED))
    mean_np = np.asarray(state["mean"], dtype=np.float32)
    std_np = np.asarray(state["std"], dtype=np.float32)
    device = "cuda"
    assert torch.cuda.is_available(), "CUDA is required for T8 residual training"
    torch.manual_seed(request.seed)
    encoder, base_head = _build_base(state["encoder"], state["head"], num_classes)
    encoder, base_head = encoder.to(device), base_head.to(device)
    residual_head = ResidualFusionHead(
        fused_dim=base_head.classifier.in_channels,
        embedding_dim=dims,
        num_classes=num_classes,
        hidden=128,
        pool=pool,
        use_embedding=use_embedding,
    ).to(device)
    mean = torch.tensor(mean_np, device=device).view(1, 4, 1, 1)
    std = torch.tensor(std_np, device=device).view(1, 4, 1, 1)
    optimizer = torch.optim.AdamW(residual_head.parameters(), lr=protocol.learning_rate or 1e-3)
    steps_per_epoch = -(-len(train_ds.draw(TRAIN_CHIPS_PER_SCENE, request.seed)) // micro)
    if limit_steps:
        steps_per_epoch = min(steps_per_epoch, limit_steps)
    scheduler = (
        build_scheduler(optimizer, epochs * steps_per_epoch, steps_per_epoch)
        if protocol.lr_schedule == "warmup1-cosine"
        else None
    )
    out_dir = writer.run_dir / "t8"
    out_dir.mkdir(parents=True, exist_ok=True)
    best = -1.0
    best_epoch = 0
    total_steps = 0
    started = time.time()
    for epoch in range(epochs):
        train_ds.set_chips(train_ds.draw(TRAIN_CHIPS_PER_SCENE, epoch_seed(request.seed, epoch)))
        loader = DataLoader(
            train_ds,
            batch_size=micro,
            shuffle=True,
            num_workers=workers,
            generator=torch.Generator().manual_seed(epoch_seed(request.seed, epoch)),
        )
        residual_head.train()
        total = 0.0
        micro_count = 0
        pending = 0
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        for batch in loader:
            target = batch["label"].cuda()
            if int((target != IGNORE_INDEX).sum()) == 0:
                continue
            image = normalise(batch["image"].cuda().float(), mean, std)
            aef = None
            aef_valid = None
            if use_embedding:
                aef, aef_valid = decode_aef(batch["aef"].cuda())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = _forward_residual(encoder, base_head, residual_head, image, aef, aef_valid)
            loss = F.cross_entropy(logits.float(), target, ignore_index=IGNORE_INDEX)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite residual training loss")
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            total += float(loss.detach())
            micro_count += 1
            pending += 1
            steps += 1
            if limit_steps and steps >= limit_steps:
                break
        total_steps += steps
        val_loader = DataLoader(val_ds, batch_size=micro, num_workers=workers)
        miou = _evaluate_residual(
            encoder,
            base_head,
            residual_head,
            val_loader,
            mean,
            std,
            use_embedding=use_embedding,
            num_classes=num_classes,
            min_class=min_class,
        )
        writer.add_curve("mean_iou", "validation", epoch, miou)
        record = {
            "epoch": epoch + 1,
            "train_loss": total / max(micro_count, 1),
            "optimizer_steps": steps,
            "val_mean_iou": miou,
        }
        with (out_dir / "log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        checkpoint_state = {
            "epoch": epoch + 1,
            "encoder": encoder.state_dict(),
            "head": base_head.state_dict(),
            "residual": residual_head.state_dict(),
            "mean": mean_np.tolist(),
            "std": std_np.tolist(),
            "val_mean_iou": miou,
            "base_run": base_run,
            "base_checkpoint_sha256": base_sha,
        }
        torch.save(checkpoint_state, out_dir / "last.pt")
        if miou > best:
            best, best_epoch = miou, epoch + 1
            torch.save(checkpoint_state, out_dir / "best.pt")
    if use_embedding and requires_aef_fingerprint("Residual", mode):
        after = aef_extraction_fingerprint(
            Path(request.manifest_path),
            embedding_root_path,
            aef_year,
            splits=("train", "validation"),
            aef_size=aef_size,
            source=source,
        )
        if after != fingerprint:
            raise RuntimeError("embedding extraction changed during residual training")
    best_path = out_dir / "best.pt"
    writer.attach_checkpoint(best_path)
    writer.add_artifact("checkpoint", "best.pt", f"validation-selected T8 residual {mode} head")
    writer.add_metrics(
        to_metric_records(
            {"mean_iou": best},
            primary_name="mean_iou",
            direction="maximize",
            split="validation",
        )
    )
    writer.update(
        tags={
            **provenance,
            **init_tags,
            "selection": "best_validation_mean_iou",
            "selected_epoch": str(best_epoch),
            "lr_schedule": protocol.lr_schedule or "constant",
            "test_evaluated": "no",
            "checkpoint_identity": "trained_best_pt",
            "input_bands": "4",
            "arm": "Residual",
            "aef_mode": mode if use_embedding else "none",
            "inject_mode": "residual",
            "chip_size": str(chip_size),
            "label_scheme": scheme,
            "embedding_source": source if use_embedding else "",
            "embedding_dims": str(dims) if use_embedding else "",
            "embedding_pool": pool if use_embedding else "",
            "aef_year": str(aef_year) if use_embedding else "",
            "aef_root": str(embedding_root_path) if use_embedding and source == "aef" else "",
            "embedding_root": str(embedding_root_path) if embedding_root_path else "",
            "aef_size": str(aef_size) if use_embedding else "",
            "aef_levels": "",
            "aef_fingerprint": fingerprint,
            "residual_base_run": base_run,
            "residual_base_checkpoint_sha256": base_sha,
            "residual_base_epoch": str(state.get("epoch")),
            "scene_root": str(scene_root),
            "model_id": model_id,
            "smoke": "yes" if smoke else "no",
        }
    )
    writer.update_training(
        epochs_completed=epochs,
        optimizer_steps=total_steps,
        wall_time_seconds=time.time() - started,
        trainable_parameters=sum(p.numel() for p in residual_head.parameters() if p.requires_grad),
        total_parameters=sum(p.numel() for p in encoder.parameters())
        + sum(p.numel() for p in base_head.parameters())
        + sum(p.numel() for p in residual_head.parameters()),
        peak_gpu_memory_mb=round(torch.cuda.max_memory_allocated() / 1024**2, 1)
        if torch.cuda.is_available()
        else 0.0,
    )
    text = (
        f"val_mean_iou={best:.4f} ({protocol.protocol_id}, {epochs} epochs, "
        f"best epoch {best_epoch}; test not evaluated)"
    )
    if smoke:
        text += " [SMOKE]"
    writer.complete(text)
    emit(run_id, "train.metrics", text)
    return 0


def evaluate_t8_residual_run(request, writer, emit, *, protocol, task_spec, model_id) -> int:
    if protocol.protocol_id not in T8_RESIDUAL_PROTOCOLS:
        raise ValueError(f"not a T8 residual protocol: {protocol.protocol_id}")
    train_run = os.environ.get("LIM_WORKER_TRAIN_RUN", "")
    if not train_run:
        raise ValueError("set LIM_WORKER_TRAIN_RUN to the completed T8 residual training run")
    runs_root = Path(request.runs_root)
    record = json.loads((runs_root / train_run / "run.json").read_text(encoding="utf-8"))
    if record.get("status") != "completed":
        raise RuntimeError(f"{train_run} is {record.get('status')}, not completed")
    if record.get("protocol_id") != protocol.protocol_id:
        raise RuntimeError(
            f"{train_run} trained {record.get('protocol_id')}, not {protocol.protocol_id}"
        )
    tags = record.get("tags") or {}
    if tags.get("smoke") != "no":
        raise RuntimeError(f"{train_run} is not a formal training run")
    if tags.get("superseded"):
        raise RuntimeError(f"{train_run} is superseded")
    if record.get("seed") != request.seed:
        raise RuntimeError(f"{train_run} was trained with seed {record.get('seed')}")
    if (record.get("training") or {}).get("epochs_completed") != protocol.epochs:
        raise RuntimeError(f"{train_run} did not complete {protocol.epochs} epochs")
    if (record.get("dataset") or {}).get("manifest_sha256") != manifest_sha256(
        Path(request.manifest_path)
    ):
        raise RuntimeError(f"{train_run} was trained on a different manifest")
    _audit_base_record(record)
    base_run = tags.get("residual_base_run")
    if not base_run or not (runs_root / str(base_run) / "run.json").is_file():
        raise RuntimeError(f"{train_run} references missing base run {base_run!r}")
    task_config = getattr(request, "task_config_path", None)
    config_root = (
        Path(task_config).parents[1]
        if task_config
        else Path(__file__).resolve().parents[4] / "configs"
    )
    _, base_checkpoint, base_sha = _validate_base_record(
        str(base_run),
        runs_root,
        model_id,
        seed=request.seed,
        manifest_path=Path(request.manifest_path),
        config_root=config_root,
    )
    if base_sha != tags.get("residual_base_checkpoint_sha256"):
        raise RuntimeError(f"{train_run} base checkpoint hash does not match tags")
    if not base_checkpoint.is_file():
        raise RuntimeError(f"{train_run} base checkpoint missing")
    checkpoint = runs_root / train_run / "t8" / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"no best.pt for {train_run}")
    blob = checkpoint.read_bytes()
    blob_sha = hashlib.sha256(blob).hexdigest()
    if blob_sha != record.get("model_checkpoint_sha256"):
        raise RuntimeError(f"best.pt of {train_run} does not match its recorded hash")
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    del blob
    if state.get("base_run") != tags.get("residual_base_run"):
        raise RuntimeError(f"{train_run} base run state/tag mismatch")
    if state.get("base_checkpoint_sha256") != tags.get("residual_base_checkpoint_sha256"):
        raise RuntimeError(f"{train_run} base checkpoint hash state/tag mismatch")
    mode, use_embedding, dims, pool = _residual_mode(protocol)
    source = embedding_source(protocol)
    if tags.get("embedding_source", "") != (source if use_embedding else ""):
        raise RuntimeError(f"{train_run} embedding source mismatch")
    if tags.get("embedding_dims", "") != (str(dims) if use_embedding else ""):
        raise RuntimeError(f"{train_run} embedding dims mismatch")
    if tags.get("embedding_pool", "") != (pool if use_embedding else ""):
        raise RuntimeError(f"{train_run} embedding pool mismatch")
    if tags.get("aef_mode", "none") != (mode if use_embedding else "none"):
        raise RuntimeError(f"{train_run} embedding mode mismatch")
    aef_year = protocol.aef_year or 2017
    aef_size = protocol.aef_size or AEF_SIZE
    chip_size = protocol.chip_size or 224
    scheme = protocol.label_scheme or "fbp24"
    from .t8 import LABEL_SCHEMES

    num_classes, label_lut = LABEL_SCHEMES[scheme]
    min_class = 1 if scheme == "gid5" else 0
    if int(tags.get("chip_size", "224")) != chip_size:
        raise RuntimeError(f"{train_run} chip size mismatch")
    if (tags.get("label_scheme") or "fbp24") != scheme:
        raise RuntimeError(f"{train_run} label scheme mismatch")
    embedding_root_path = None
    fingerprint = ""
    test_fingerprint = ""
    if use_embedding:
        embedding_root_path = embedding_root(source)
        if not embedding_root_path.is_dir():
            raise FileNotFoundError(f"T8 {source} embedding root not found: {embedding_root_path}")
        if requires_aef_fingerprint("Residual", mode):
            expected = tags.get("aef_fingerprint") or ""
            if not expected:
                raise RuntimeError(f"{train_run} has no recorded embedding fingerprint")
            current = aef_extraction_fingerprint(
                Path(request.manifest_path),
                embedding_root_path,
                aef_year,
                splits=("train", "validation"),
                aef_size=aef_size,
                source=source,
            )
            if current != expected:
                raise RuntimeError(f"{train_run} embedding extraction fingerprint changed")
            fingerprint = current
            test_fingerprint = aef_extraction_fingerprint(
                Path(request.manifest_path),
                embedding_root_path,
                aef_year,
                splits=("test",),
                aef_size=aef_size,
                source=source,
            )
    encoder, base_head = _build_base(state["encoder"], state["head"], num_classes)
    encoder, base_head = encoder.to("cuda"), base_head.to("cuda")
    residual_head = ResidualFusionHead(
        fused_dim=base_head.classifier.in_channels,
        embedding_dim=dims,
        num_classes=num_classes,
        hidden=128,
        pool=pool,
        use_embedding=use_embedding,
    ).to("cuda")
    residual_head.load_state_dict(state["residual"], strict=True)
    mean = torch.tensor(state["mean"], device="cuda").view(1, 4, 1, 1)
    std = torch.tensor(state["std"], device="cuda").view(1, 4, 1, 1)
    scene_root = Path(os.environ.get("RS_EVAL_FBP_ROOT", "/geodata/Five-Billion-Pixels")).resolve()
    test_ds = chips_for(
        Path(request.manifest_path),
        "test",
        scene_root,
        limit=_int_env("LIM_WORKER_LIMIT_SCENES", 0),
        aef_root=embedding_root_path,
        aef_mode=mode if use_embedding else "none",
        aef_year=aef_year if use_embedding else None,
        aef_size=aef_size,
        chip=chip_size,
        label_lut=label_lut,
        embedding_source=source,
        embedding_dims=dims,
    )
    test_ds.set_chips(test_ds.full_grid())
    loader = DataLoader(
        test_ds,
        batch_size=_int_env("LIM_WORKER_MICRO_BATCH", 2),
        num_workers=_int_env("LIM_WORKER_NUM_WORKERS", 6),
    )
    import time as _time

    started = _time.time()
    miou = _evaluate_residual(
        encoder,
        base_head,
        residual_head,
        loader,
        mean,
        std,
        use_embedding=use_embedding,
        num_classes=num_classes,
        min_class=min_class,
    )
    if use_embedding and requires_aef_fingerprint("Residual", mode):
        after = aef_extraction_fingerprint(
            Path(request.manifest_path),
            embedding_root_path,
            aef_year,
            splits=("train", "validation"),
            aef_size=aef_size,
            source=source,
        )
        after_test = aef_extraction_fingerprint(
            Path(request.manifest_path),
            embedding_root_path,
            aef_year,
            splits=("test",),
            aef_size=aef_size,
            source=source,
        )
        if after != fingerprint or after_test != test_fingerprint:
            raise RuntimeError("embedding extraction changed during residual evaluation")
    if _sha256_file(checkpoint) != blob_sha:
        raise RuntimeError("checkpoint changed during evaluation")
    writer.attach_checkpoint_digest(blob_sha)
    writer.add_metrics(
        to_metric_records(
            {"mean_iou": miou}, primary_name="mean_iou", direction="maximize", split="test"
        )
    )
    smoke = bool(os.environ.get("LIM_WORKER_LIMIT_SCENES"))
    writer.update(
        tags={
            **inherited_provenance(tags),
            "test_evaluated": "yes",
            "checkpoint_identity": "trained_best_pt",
            "train_run": train_run,
            "selected_epoch": str(state.get("epoch")),
            "test_chips": str(len(test_ds)),
            "evaluate_seconds": f"{_time.time() - started:.1f}",
            "arm": "Residual",
            "aef_mode": mode if use_embedding else "none",
            "inject_mode": "residual",
            "chip_size": str(chip_size),
            "label_scheme": scheme,
            "test_stride": str(chip_size),
            "embedding_source": source if use_embedding else "",
            "embedding_dims": str(dims) if use_embedding else "",
            "embedding_pool": pool if use_embedding else "",
            "aef_year": str(aef_year) if use_embedding else "",
            "aef_root": str(embedding_root_path) if use_embedding and source == "aef" else "",
            "embedding_root": str(embedding_root_path) if embedding_root_path else "",
            "aef_size": str(aef_size) if use_embedding else "",
            "aef_levels": "",
            "aef_fingerprint": fingerprint,
            "aef_test_fingerprint": test_fingerprint,
            "residual_base_run": tags.get("residual_base_run", ""),
            "residual_base_checkpoint_sha256": tags.get("residual_base_checkpoint_sha256", ""),
            "smoke": "yes" if smoke else "no",
        }
    )
    summary = f"test mean_iou={miou:.4f} ({protocol.protocol_id}, training {train_run})"
    if smoke:
        summary += " [SMOKE]"
    _copy_training_budget(writer, record)
    writer.complete(summary)
    emit(request.run_id, "evaluate.metrics", summary)
    return 0
