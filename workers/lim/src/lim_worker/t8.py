"""T8 (Five-Billion-Pixels, GF-2 out-of-domain) with LIM MiT-Huge and a UPerNet head.

Full fine-tune from the pretrained LIM encoder. By default the pretrained patch embedding
takes three RGB channels and is expanded to four bands with a zero-initialised NIR input
(the same step as whu_ft_b0_4band); a protocol declaring ``input_bands: 3`` keeps the
three-band RGB stem instead. The GF-2 band order is BLUE, GREEN, RED, NIR, so the release
bands are reordered to RED, GREEN, BLUE (and NIR when present) before the encoder sees
them.

Chips come from ``rs_backbone_eval.gf2_chips`` (224 px, the same chips the other T8 arms
use). Label 0 is unlabeled and ignored; classes 1..24 are kept as they are, so the head
has 25 outputs.

The R protocols (``lim_t8_r`` / ``_null_zero`` / ``_null_shuffle``) add the R1 AEF 2017
window of each chip through zero-initialised MLP injectors at the stride-16/32 levels
(stage 3/4). The encoder stays frozen; only the UPerNet head and the injectors train.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from rs_backbone_eval.data.manifest import manifest_sha256
from rs_backbone_eval.evaluation import to_metric_records
from rs_backbone_eval.evaluation.confusion import ConfusionMatrix
from rs_backbone_eval.evaluation.label_groups import GID5_LABEL_LUT
from rs_backbone_eval.gf2_chips import (
    AEF_CHIP_CACHE_VERSION,
    AEF_LABEL_FILTER_VERSION,
    AEF_WINDOW_CONVENTION,
    IGNORE_INDEX,
    TRAIN_CHIPS_PER_SCENE,
    VALIDATION_CHIPS_PER_SCENE,
    VALIDATION_DRAW_SEED,
    Chip,
    Gf2Chips,
    aef_cache_names,
    aef_window_bounds,
    channel_statistics,
    embedding_cache_names,
    epoch_seed,
    grid,
    load_split,
    sample_oriented,
)
from rs_backbone_eval.repro import random_init_requested
from rs_backbone_eval.schedule import build_scheduler

from .arms import AEF_DIM, ArmModel, decode_aef
from .mit import load_encoder, mit_huge
from .t13 import CHANNELS, expand_patch_embed

NUM_CLASSES = 25  # 0 (unused, ignored) and 1..24 land-cover classes
# GID-5 label space: the five GID parent classes. Snow (16) and bareland (17)
# were unlabelled in GID-5/GID-15 and only annotated by FBP, so they become
# ignore, like class 0. The LUT lives in rs_backbone_eval.evaluation.label_groups
# so training, evaluation and the diagnostics share one table.
# scheme -> (output classes including the ignore channel, label look-up table)
LABEL_SCHEMES = {"fbp24": (NUM_CLASSES, None), "gid5": (6, GID5_LABEL_LUT)}
# Protocols that train T8: the formal recipes, the learning-rate screen points,
# and the AEF R arms (real / zero / shuffled).
T8_ARM_SPECS = {
    "lim_t8_r": {"arm": "R", "aef": "real", "inject": "mlp"},
    # Same levels (stage 3/4, stride 16/32) and the same AEF decoder; only the
    # conditioning module changes (gate / FiLM / adaLN-Zero).
    "lim_t8_r_gate": {"arm": "R", "aef": "real", "inject": "gate"},
    "lim_t8_r_film": {"arm": "R", "aef": "real", "inject": "film"},
    "lim_t8_r_adaln": {"arm": "R", "aef": "real", "inject": "adaln"},
    "lim_t8_r_null_zero": {"arm": "R", "aef": "zero", "inject": "mlp"},
    "lim_t8_r_null_shuffle": {"arm": "R", "aef": "shuffle", "inject": "mlp"},
    # Double-budget variants: same recipes, epochs 100. Separate cells; the
    # pre-declared cross-budget statistic is the mean of the last 10 epochs.
    "lim_t8_r_e100": {"arm": "R", "aef": "real", "inject": "mlp"},
    "lim_t8_r_null_zero_e100": {"arm": "R", "aef": "zero", "inject": "mlp"},
    # Full fine-tune pair: same recipe as lim_t8_finetune_cos, AEF on vs zero.
    "lim_t8_finetune_r": {"arm": "R", "aef": "real", "inject": "mlp"},
    "lim_t8_finetune_film": {"arm": "R", "aef": "real", "inject": "film"},
    "lim_t8_finetune_zero": {"arm": "R", "aef": "zero", "inject": "mlp"},
    # FT conditioning screen (2026-12-11): the frozen-tier winners under the
    # full fine-tune recipe, plus the FiLM structural control (AEF=0).
    "lim_t8_finetune_adaln": {"arm": "R", "aef": "real", "inject": "adaln"},
    "lim_t8_finetune_gate": {"arm": "R", "aef": "real", "inject": "gate"},
    "lim_t8_finetune_film_zero": {"arm": "R", "aef": "zero", "inject": "film"},
    # GID-5 label-space pair (diagnostic): the same full fine-tune with the 24
    # FBP classes merged into the five GID parents. B0 is image-only, R adds
    # real AEF 2017; both use the same label look-up.
    "lim_t8_gid5_ftb0": {"arm": "B0", "aef": "real"},
    "lim_t8_gid5_ftr": {"arm": "R", "aef": "real", "inject": "mlp"},
    # GID-5 conditioning screen (2026-12-11): same five-class retrain, only
    # the AEF conditioning module changes.
    "lim_t8_gid5_adaln": {"arm": "R", "aef": "real", "inject": "adaln"},
    "lim_t8_gid5_film": {"arm": "R", "aef": "real", "inject": "film"},
    "lim_t8_gid5_gate": {"arm": "R", "aef": "real", "inject": "gate"},
    # GID-5 label-space frozen AEF pair (2026-12-24): frozen LIM + UPerNet on
    # the five GID parent classes, image-only vs real AEF 2017 MLP injection
    # and the zero-content control. The B0 arm is the separate
    # ``lim_t8_gid5_frozen`` protocol (not in this R-arm table).
    "lim_t8_gid5_r": {"arm": "R", "aef": "real", "inject": "mlp"},
    "lim_t8_gid5_r_null_zero": {"arm": "R", "aef": "zero", "inject": "mlp"},
    # AEF high-resolution x shallow-injection 2x2 screen (2026-12-15):
    # the same GID-5 adaLN recipe with the two declared fields varied.
    "lim_t8_gid5_adaln_a56": {"arm": "R", "aef": "real", "inject": "adaln"},
    "lim_t8_gid5_adaln_l01": {"arm": "R", "aef": "real", "inject": "adaln"},
    "lim_t8_gid5_adaln_a56_l01": {"arm": "R", "aef": "real", "inject": "adaln"},
    "lim_t8_gid5_adaln_a56_l12": {"arm": "R", "aef": "real", "inject": "adaln"},
    # Resolution probe (RTX 5090): the same recipes as lim_t8_finetune_cos / _r at
    # chip_size 512. The chip size itself is the protocol field (single source);
    # these entries only carry the arm identity. The R arm reads a 512 re-chip
    # extraction tree (scripts/t8_aef_rechip.py), so the runs are a diagnostic
    # panel, never comparable to the 224 cells.
    "lim_t8_finetune_cos_512": {"arm": "B0", "aef": "real"},
    "lim_t8_finetune_r_512": {"arm": "R", "aef": "real", "inject": "mlp"},
    # External annual embeddings (OlmoEarth v1.3 2017): source, channel width
    # and pooling mode live in the protocol, not in this arm table. All use
    # the same full fine-tune recipe and AdaLN injection as lim_t8_finetune_adaln.
    "lim_t8_finetune_olmo64_adaln": {"arm": "R", "aef": "real", "inject": "adaln"},
    "lim_t8_finetune_olmo64_adaln_zero": {"arm": "R", "aef": "zero", "inject": "adaln"},
    "lim_t8_finetune_olmo64_adaln_shuffle": {"arm": "R", "aef": "shuffle", "inject": "adaln"},
    "lim_t8_finetune_olmo128_adaln": {"arm": "R", "aef": "real", "inject": "adaln"},
    "lim_t8_finetune_olmo128_adaln_zero": {"arm": "R", "aef": "zero", "inject": "adaln"},
    "lim_t8_finetune_olmo128_adaln_shuffle": {"arm": "R", "aef": "shuffle", "inject": "adaln"},
    "lim_t8_finetune_olmo128_adaln_global": {"arm": "R", "aef": "real", "inject": "adaln"},
    "lim_t8_finetune_olmo128_adaln_global_zero": {
        "arm": "R",
        "aef": "zero",
        "inject": "adaln",
    },
    # OlmoEarth v1.3 128-d decoder-feature concat fusion (2026-12-16 plan 4.2):
    # the aligned embedding is concatenated with the 256-d UPerNet fused decoder
    # feature and a zero-initialised conv predicts a 256-d residual; LIM and
    # UPerNet are fully fine-tuned with the same 50-epoch recipe as FT-B0.
    # RGB-only (three-band) same-input control for T8: same recipe as
    # lim_t8_finetune_cos, but the encoder sees BLUE/GREEN/RED without NIR.
    "lim_t8_finetune_cos_rgb": {"arm": "B0", "aef": "real"},
    "lim_t8_decoder_olmo128": {"arm": "Decoder", "aef": "real", "inject": "concat"},
    "lim_t8_decoder_olmo128_zero": {"arm": "Decoder", "aef": "zero", "inject": "concat"},
    "lim_t8_decoder_olmo128_shuffle": {
        "arm": "Decoder",
        "aef": "shuffle",
        "inject": "concat",
    },
    # Post-hoc residual correction from the mature FT-B0 checkpoint (plan §5
    # stage 3). The base encoder/head are frozen; a zero-initialised residual
    # head reads UPerNet decoder features plus the external embedding.
    "lim_t8_residual_aef64": {"arm": "Residual", "aef": "real", "inject": "residual"},
    "lim_t8_residual_aef64_zero": {"arm": "Residual", "aef": "zero", "inject": "residual"},
    "lim_t8_residual_aef64_shuffle": {
        "arm": "Residual",
        "aef": "shuffle",
        "inject": "residual",
    },
    "lim_t8_residual_aef64_global": {
        "arm": "Residual",
        "aef": "real",
        "inject": "residual",
    },
    "lim_t8_residual_aef64_global_zero": {
        "arm": "Residual",
        "aef": "zero",
        "inject": "residual",
    },
    "lim_t8_residual_image": {"arm": "Residual", "aef": "none", "inject": "residual"},
    # P1-B fixed 10% labelled-chip budget pair (2026-12-17 follow-up plan).
    # Both protocols declare the same train_label_fraction/sha256; the worker
    # reads the pinned whitelist via RS_EVAL_T8_LABEL_LIST and refuses any chip
    # outside it. L0 is image-only FT-B0; L1 is the existing OE128 Decoder Concat.
    "lim_t8_l010_b0": {"arm": "B0", "aef": "real"},
    "lim_t8_l010_decoder_olmo128": {"arm": "Decoder", "aef": "real", "inject": "concat"},
}
T8_RESIDUAL_PROTOCOLS = frozenset(
    protocol_id for protocol_id, spec in T8_ARM_SPECS.items() if spec.get("arm") == "Residual"
)
T8_TRAIN_PROTOCOLS = frozenset(
    {
        "lim_t8_finetune",
        "lim_t8_finetune_cos",
        "lim_t8_frozen",
        "lim_t8_frozen_e100",
        "lim_t8_gid5_frozen",
        "lim_t8_ab224_ft",
        "lim_t8_ab512_ft",
        "lim_t8_ab512_ft_e80",
        "lim_t8_sweep_bb1e5_e20",
        "lim_t8_sweep_bb5e5_e20",
        "lim_t8_sweep_bb1e4_e20",
        *T8_ARM_SPECS,
    }
)
# Protocols whose validation-selected checkpoint may be scored on the locked test split.
T8_EVALUATE_PROTOCOLS = frozenset(
    {
        "lim_t8_finetune",
        "lim_t8_finetune_cos",
        "lim_t8_frozen",
        "lim_t8_frozen_e100",
        "lim_t8_gid5_frozen",
        "lim_t8_ab224_ft",
        "lim_t8_ab512_ft",
        "lim_t8_ab512_ft_e80",
        *T8_ARM_SPECS,
    }
)
# The R1 AEF window is ~18x18 cells for a 224 px GF-2 chip. Resize every window
# to this fixed grid so chips from different scenes batch together; the
# injector then interpolates it to the stride-16/32 feature maps.
AEF_SIZE = 16
AEF_FILL = -128
# ``embedding_source`` protocol values and the physical cache/grid each one
# reads. AEF keeps its historical 64-d files; OlmoEarth v1.3 stores 128 channels
# and a 64-d protocol slices the leading Matryoshka prefix from the same cache.
EMBEDDING_SOURCES: dict[str, dict[str, object]] = {
    "aef": {
        "source_dim": AEF_DIM,
        "grid_name": "aef10.tif",
        "root_env": "RS_EVAL_T8_AEF_ROOT",
        "default_root": "/home/yzhong/rs-eval-cache/t8-aef2017/extract",
    },
    "olmoearth": {
        "source_dim": 128,
        "grid_name": "olmo10.tif",
        "root_env": "RS_EVAL_T8_OLMOEARTH_ROOT",
        "default_root": "/home/yzhong/rs-eval-cache/t8-olmoearth2017-v1/extract",
    },
}
# Column order of the BLUE, GREEN, RED, NIR_BROAD release bands fed to the RGB-trained stem.
RGBN_ORDER = (2, 1, 0, 3)
# Three-band RGB-only control: BLUE, GREEN, RED release bands -> RED, GREEN, BLUE.
RGB_ORDER = (2, 1, 0)


def band_order(in_chans: int) -> tuple[int, ...]:
    """Release-band permutation for a 3-band RGB or 4-band RGBN T8 encoder."""
    if int(in_chans) == 4:
        return RGBN_ORDER
    if int(in_chans) == 3:
        return RGB_ORDER
    raise ValueError(f"T8 supports 3- or 4-band input, got {in_chans}")


def embedding_source(protocol) -> str:
    source = getattr(protocol, "embedding_source", None) or "aef"
    if source not in EMBEDDING_SOURCES:
        raise ValueError(f"unknown embedding source {source!r}")
    return str(source)


def embedding_source_dim(source: str) -> int:
    return int(EMBEDDING_SOURCES[source]["source_dim"])


def embedding_dims(protocol) -> int:
    source = embedding_source(protocol)
    source_dim = embedding_source_dim(source)
    dims = getattr(protocol, "embedding_dims", None) or (64 if source == "aef" else source_dim)
    if source == "aef" and dims != AEF_DIM:
        raise ValueError(f"AEF has {AEF_DIM} channels; protocol asks for {dims}")
    if dims not in (64, 128) or dims > source_dim:
        raise ValueError(f"source {source} has {source_dim} channels; protocol asks for {dims}")
    return int(dims)


def embedding_pool(protocol) -> str:
    return str(getattr(protocol, "embedding_pool", None) or "spatial")


def embedding_root(source: str) -> Path:
    spec = EMBEDDING_SOURCES[source]
    value = os.environ.get(str(spec["root_env"]), str(spec["default_root"]))
    return Path(value).resolve()


def build_encoder(checkpoint: Path, in_chans: int = 4) -> torch.nn.Module:
    """MiT-Huge with the pretrained RGB weights, expanded to ``in_chans`` bands (NIR zeroed)."""
    rgb = mit_huge(in_chans=3)
    counts = load_encoder(checkpoint, rgb)
    # load_encoder loads with strict=False, so the counts are the only evidence of a full load.
    if counts["missing"] or counts["unexpected"] or counts["loaded"] == 0:
        raise RuntimeError(f"{checkpoint}: encoder weights did not load cleanly: {counts}")
    if in_chans == 3:
        return rgb
    encoder = mit_huge(in_chans=in_chans)
    encoder.load_state_dict(expand_patch_embed(rgb.state_dict()), strict=True)
    return encoder


def build_model(
    checkpoint: Path,
    arm: str = "B0",
    inject: str = "mlp",
    num_classes: int = NUM_CLASSES,
    deep_levels: tuple[int, ...] = (2, 3),
    embedding_dims: int = AEF_DIM,
    embedding_pool: str = "spatial",
    in_chans: int = 4,
) -> tuple[torch.nn.Module, ArmModel]:
    """Three- or four-band encoder and a UPerNet head with ``num_classes`` outputs."""
    if int(in_chans) not in (3, 4):
        raise ValueError(f"T8 supports 3- or 4-band input, got {in_chans}")
    if int(in_chans) == 3 and arm != "B0":
        raise ValueError("three-band T8 input is supported only for the image-only B0 arm")
    return (
        build_encoder(checkpoint, int(in_chans)),
        ArmModel(
            arm,
            CHANNELS,
            num_classes,
            inject_mode=inject,
            deep_levels=deep_levels,
            embedding_dims=embedding_dims,
            embedding_pool=embedding_pool,
        ),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_provenance() -> dict[str, str]:
    """Training/evaluation host + device tags (review 2026-12-26 P2)."""
    if torch.cuda.is_available():
        host = torch.cuda.get_device_name(0).lower().replace(" ", "-")
        device = "cuda"
    else:
        host, device = "cpu", "cpu"
    return {
        "device": device,
        "host": host,
        "hostname": socket.gethostname(),
        "torch": torch.__version__,
    }


def initial_checkpoint_sha(writer, checkpoint: Path) -> str:
    """The loaded upstream LIM checkpoint identity, before ``best.pt`` replaces it."""
    record = getattr(writer, "record", None)
    digest = getattr(record, "model_checkpoint_sha256", None)
    return str(digest) if digest else _sha256_file(checkpoint)


def inherited_provenance(tags: dict) -> dict[str, str]:
    """Carry the training condition tags onto a locked-evaluate record.

    Missing legacy tags stay missing (instead of being filled with the current
    evaluation host), so an old training record and its evaluate record keep
    sharing the same variant key while new records separate machines.
    """
    provenance: dict[str, str] = {"init": str(tags.get("init") or "pretrained")}
    for key in ("host", "hostname", "device", "torch"):
        value = tags.get(key)
        if value:
            provenance[key] = str(value)
    init_sha = tags.get("init_checkpoint_sha256") or tags.get("pretrained_checkpoint_sha256")
    if init_sha:
        provenance["init_checkpoint_sha256"] = str(init_sha)
    return provenance


LABEL_LIST_ENV = "RS_EVAL_T8_LABEL_LIST"


def load_label_budget_list(
    path: Path,
    expected_sha256: str,
    manifest_path: Path,
) -> tuple[dict[int, set[tuple[int, int]]], dict]:
    """Load and verify the fixed P1-B training-chip whitelist.

    Each JSONL row has ``sample_id``, ``col``, ``row`` (and optionally
    ``split="train"``); origins are mapped to the train-split scene indices the
    dataset uses.  The file SHA-256 must equal the protocol's declared value.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"T8 label list not found: {path}")
    if not expected_sha256:
        raise RuntimeError("protocol declares no train_label_list_sha256")
    actual = _sha256_file(path)
    if actual != expected_sha256:
        raise RuntimeError(f"T8 label list sha256 {actual[:12]} != protocol {expected_sha256[:12]}")
    train_rows = load_split(manifest_path, "train")
    scene_index = {row["sample_id"]: i for i, row in enumerate(train_rows)}
    if len(scene_index) != len(train_rows):
        raise RuntimeError("duplicate sample_id in train manifest")
    allowed: dict[int, set[tuple[int, int]]] = {}
    seen: set[tuple[int, int, int]] = set()
    total = 0
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{line_no}: expected a JSON object")
        sample_id = item.get("sample_id")
        if sample_id not in scene_index:
            raise ValueError(f"{path}:{line_no}: unknown train sample_id {sample_id!r}")
        if item.get("split", "train") != "train":
            raise ValueError(f"{path}:{line_no}: label list must only contain train chips")
        col, row = item.get("col"), item.get("row")
        if (
            not isinstance(col, int)
            or isinstance(col, bool)
            or not isinstance(row, int)
            or isinstance(row, bool)
            or col < 0
            or row < 0
        ):
            raise ValueError(f"{path}:{line_no}: col/row must be non-negative integers")
        scene = scene_index[sample_id]
        key = (scene, col, row)
        if key in seen:
            raise ValueError(f"{path}:{line_no}: duplicate chip {key}")
        seen.add(key)
        allowed.setdefault(scene, set()).add((col, row))
        total += 1
    if total == 0:
        raise ValueError(f"{path}: empty label list")
    return allowed, {
        "selected_chips": total,
        "scenes": len(allowed),
        "sha256": actual,
        "path": str(path),
    }


def _cache_sidecar_name(source: str, source_dim: int, aef_size: int) -> tuple[str, str]:
    cache_name, sidecar_name = embedding_cache_names(source, aef_size)
    return cache_name, sidecar_name


def open_chip_cache(
    directory: Path,
    chips_path: Path,
    grid_path: Path | None,
    count: int,
    aef_size: int = AEF_SIZE,
    *,
    source: str = "aef",
    source_dim: int = AEF_DIM,
) -> np.ndarray | None:
    """Memory-map a per-chip embedding cache only when its sidecar pins the sources.

    AEF keeps its historical ``aef_chips.npy`` sidecar contract (``aef10.tif``
    bytes/mtime/sha256, ``chips.npz`` sha256, shape ``[count, 64, size, size]``).
    OlmoEarth stores 128 channels in ``olmoearth_chips.npy`` and its sidecar
    pins the source (year/zarr URL), ``chips.npz`` hash, cache bytes/mtime/sha256
    and shape ``[count, 128, size, size]``; it has no per-scene grid TIFF, so a
    missing or mismatched cache remains a hard error. A 64-d protocol slices the
    leading 64 channels from the 128-d cache instead of reading a second cache.
    """
    cache_name, sidecar_name = _cache_sidecar_name(source, source_dim, aef_size)
    cache_path = directory / cache_name
    sidecar_path = directory / sidecar_name
    if not cache_path.is_file() or not sidecar_path.is_file():
        return None
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if sidecar.get("cache_version") != AEF_CHIP_CACHE_VERSION:
        return None
    if sidecar.get("convention") != AEF_WINDOW_CONVENTION:
        return None
    if sidecar.get("aef_size") != aef_size:
        return None
    if (sidecar.get("embedding_source") or "aef") != source:
        return None
    recorded_dim = sidecar.get("embedding_dim", sidecar.get("aef_dim"))
    if recorded_dim != source_dim:
        return None
    shape = sidecar.get("shape")
    if shape != [count, source_dim, aef_size, aef_size]:
        return None
    sources = sidecar.get("source") or {}
    chips_meta = sources.get("chips") or {}
    try:
        if chips_meta.get("sha256") != _sha256_file(chips_path):
            return None
        cache_stat = cache_path.stat()
        if source == "aef":
            if grid_path is None or not grid_path.is_file():
                return None
            aef_meta = sources.get("aef10") or {}
            stat = grid_path.stat()
            if (
                aef_meta.get("bytes") != stat.st_size
                or aef_meta.get("mtime_ns") != stat.st_mtime_ns
            ):
                return None
        else:
            if not (sources.get("olmoearth") or {}).get("zarr_uri"):
                return None
    except OSError:
        return None
    # mtime_ns alone is not trustworthy: on tmpfs an equal-length rewrite can
    # keep the same size AND mtime (review 2026-12-09 P2: 27/30 overwrites
    # unchanged). Pin the bytes as well.
    if sidecar.get("cache_bytes") != cache_stat.st_size:
        return None
    if sidecar.get("cache_mtime_ns") != cache_stat.st_mtime_ns:
        return None
    if sidecar.get("cache_sha256") != _sha256_file(cache_path):
        return None
    loaded = np.load(cache_path, mmap_mode="r")
    if loaded.shape != (count, source_dim, aef_size, aef_size):
        return None
    return loaded


def _scene_identity(
    directory: Path,
    *,
    verify_cache: bool,
    aef_size: int = AEF_SIZE,
    source: str = "aef",
    source_dim: int = AEF_DIM,
) -> str:
    """Identity of one scene from the embedding bytes actually on disk.

    AEF hashes its R1 ``chips.npz`` and ``aef10.tif`` bytes (old behavior kept
    bit-for-bit for existing runs). OlmoEarth has no per-scene grid TIFF in the
    compact cache tree: it hashes ``chips.npz`` and the pinned
    ``olmoearth_chips.npy`` cache, and verifies the sidecar's source/dimension
    metadata when ``verify_cache`` is on.
    """
    chips_path = directory / "chips.npz"
    chips_sha = _sha256_file(chips_path)
    if source == "aef":
        grid_path = directory / "aef10.tif"
        grid_sha = _sha256_file(grid_path)
        if verify_cache:
            cache_name, sidecar_name = aef_cache_names(aef_size)
            sidecar_path = directory / sidecar_name
            if sidecar_path.is_file():
                try:
                    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise RuntimeError(f"{directory.name}: unreadable chip-cache sidecar") from exc
                sources = sidecar.get("source") or {}
                if (sources.get("chips") or {}).get("sha256") != chips_sha or (
                    sources.get("aef10") or {}
                ).get("sha256") != grid_sha:
                    raise RuntimeError(
                        f"{directory.name}: chip cache was built from other sources; "
                        "rebuild it before running"
                    )
                if sidecar.get("aef_size") != aef_size:
                    raise RuntimeError(f"{directory.name}: chip cache is not {aef_size}x{aef_size}")
                cache_path = directory / cache_name
                if sidecar.get("cache_version") != AEF_CHIP_CACHE_VERSION:
                    raise RuntimeError(f"{directory.name}: chip cache version is stale; rebuild it")
                if not cache_path.is_file() or sidecar.get("cache_sha256") != _sha256_file(
                    cache_path
                ):
                    raise RuntimeError(f"{directory.name}: chip cache bytes changed; rebuild it")
        return f"{chips_sha}:{grid_sha}"

    cache_name, sidecar_name = embedding_cache_names(source, aef_size)
    cache_path = directory / cache_name
    sidecar_path = directory / sidecar_name
    if not cache_path.is_file() or not sidecar_path.is_file():
        raise RuntimeError(
            f"{directory.name}: missing {cache_name}/{sidecar_name}; build the {source} "
            "chip cache before training/evaluation"
        )
    if verify_cache:
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"{directory.name}: unreadable chip-cache sidecar") from exc
        if sidecar.get("cache_version") != AEF_CHIP_CACHE_VERSION:
            raise RuntimeError(f"{directory.name}: chip cache version is stale; rebuild it")
        if (sidecar.get("embedding_source") or "") != source:
            raise RuntimeError(
                f"{directory.name}: chip cache source {sidecar.get('embedding_source')!r} "
                f"is not {source!r}"
            )
        recorded_dim = sidecar.get("embedding_dim", sidecar.get("aef_dim"))
        if recorded_dim != source_dim:
            raise RuntimeError(
                f"{directory.name}: chip cache dim {recorded_dim!r} is not {source_dim}"
            )
        sources = sidecar.get("source") or {}
        if (sources.get("chips") or {}).get("sha256") != chips_sha:
            raise RuntimeError(
                f"{directory.name}: chip cache was built from other chips.windows; rebuild it"
            )
        if not (sources.get("olmoearth") or {}).get("zarr_uri"):
            raise RuntimeError(f"{directory.name}: chip cache is missing source metadata")
    cache_sha = _sha256_file(cache_path)
    return f"{chips_sha}:{cache_sha}"


def aef_extraction_fingerprint(
    manifest: Path,
    aef_root: Path,
    year: int,
    *,
    splits: tuple[str, ...] | None = None,
    verify_cache: bool = True,
    aef_size: int = AEF_SIZE,
    source: str = "aef",
) -> str:
    """Identity of the embedding extraction a run reads, from the current files.

    ``source`` selects AEF (historical default) or OlmoEarth; the year check in
    each scene's ``summary.json`` applies to both. Training passes
    train/validation only so it never touches test imagery; the locked evaluate
    re-checks those and fingerprints the test split separately. With
    ``verify_cache`` a stale cache is a hard error rather than a silent fallback.
    """
    rows: list[dict] = []
    with Path(manifest).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if splits is not None:
        wanted = {split.lower() for split in splits}
        rows = [row for row in rows if str(row.get("split", "")).lower() in wanted]
        if not rows:
            raise ValueError(f"manifest has no {sorted(wanted)} scenes")
    rows.sort(key=lambda row: row["sample_id"])
    source_dim = embedding_source_dim(source)

    def one(row: dict) -> str:
        directory = Path(aef_root) / row["sample_id"]
        summary_path = directory / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        recorded = summary.get("aef_year")
        if recorded is None or int(recorded) != int(year):
            raise ValueError(f"{row['sample_id']}: extraction year {recorded!r}, expected {year}")
        if source != "aef" and (summary.get("embedding_source") or "") != source:
            raise ValueError(
                f"{row['sample_id']}: extraction source {summary.get('embedding_source')!r}, "
                f"expected {source!r}"
            )
        identity = _scene_identity(
            directory,
            verify_cache=verify_cache,
            aef_size=aef_size,
            source=source,
            source_dim=source_dim,
        )
        return f"{row['sample_id']}:{identity}"

    # Hashing ~400 MB per AEF scene releases the GIL, so a thread pool turns a minute
    # of serial I/O into a few seconds on NVMe.
    workers = min(8, max(1, len(rows)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        entries = list(pool.map(one, rows))
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


def requires_aef_fingerprint(arm: str, aef_mode: str) -> bool:
    """Whether evaluate must check the R1 extraction identity.

    The zero-AEF arm never reads AEF pixels (its input is constant zeros), so an
    older run of it stays re-evaluable; real and shuffled AEF runs may not.
    """
    return arm in ("R", "Residual", "Decoder") and aef_mode != "zero"


class T8AefChips(Gf2Chips):
    """Gf2Chips plus an external annual embedding window for each chip.

    The default source is AEF (historical behavior): ``chips.npz`` stores the
    chip origins and ``windows_raw`` corner windows on the 10 m grid, and the
    per-scene ``aef10.tif`` / ``aef_chips.npy`` supply the 64-d codes. The
    ``source="olmoearth"`` mode reads a compact per-scene ``olmoearth_chips.npy``
    cache (128-d, same corner windows) and no grid TIFF; a 64-d protocol slices
    the leading Matryoshka prefix from that cache.

    ``mode``:
    * ``real``    - the scene's own embedding window;
    * ``zero``    - all-zero codes (structural control; decode gives zero features);
    * ``shuffle`` - embedding of the scene half the split away at the same chip
      grid position (wrong-content control; never the same scene).
    """

    def __init__(
        self,
        root: Path,
        rows: list[dict],
        *,
        aef_root: Path,
        mode: str = "real",
        aef_year: int | None = None,
        aef_size: int = AEF_SIZE,
        source: str = "aef",
        dims: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(root, rows, **kwargs)
        if mode not in ("real", "zero", "shuffle"):
            raise ValueError(f"unknown embedding mode {mode!r}")
        if source not in EMBEDDING_SOURCES:
            raise ValueError(f"unknown embedding source {source!r}")
        self.aef_root = Path(aef_root)
        self.mode = mode
        self.source = source
        self.source_dim = embedding_source_dim(source)
        self.embedding_dims = int(dims if dims is not None else self.source_dim)
        if self.embedding_dims <= 0 or self.embedding_dims > self.source_dim:
            raise ValueError(
                f"embedding dims {self.embedding_dims} invalid for source {source} "
                f"({self.source_dim} channels)"
            )
        self.grid_name = str(EMBEDDING_SOURCES[source]["grid_name"])
        self.aef_size = int(aef_size)
        # The protocol declares aef_year 2017; the directory comes from an env var,
        # so every scene summary must confirm the year before its windows are used
        # (review 2026-12-08 P2).
        self.aef_year = aef_year
        self._validate_chip_grid()
        self._aef_cache: dict[
            int, tuple[dict[tuple[int, int], int], np.ndarray, np.ndarray, Path, np.ndarray | None]
        ] = {}
        self._aef_handles: dict[int, object] = {}

    def _validate_chip_grid(self) -> None:
        """Fail fast when the extraction tree is not a re-chip at ``self.chip``.

        The origins in ``chips.npz`` must cover every corner of the chip grid the
        dataset draws from (``Gf2Chips.grid(self.chip)``). A 224 tree behind a
        512 protocol would otherwise surface as a per-chip KeyError deep inside
        the first epoch; a 512 tree behind a 224 protocol would drop most chips
        the same way. Both are configuration errors, so they are raised here,
        before any model or optimiser state exists.
        """
        for scene, (width, height) in enumerate(self.sizes):
            row = self.rows[scene]
            directory = self.aef_root / row["sample_id"]
            with np.load(directory / "chips.npz") as payload:
                origins = {(int(col), int(row_)) for col, row_ in payload["origins"]}
            expected = set(grid(width, height, self.chip, self.stride))
            if not expected <= origins:
                raise ValueError(
                    f"{row['sample_id']}: the embedding extraction does not cover the "
                    f"{self.chip}-chip grid (stride {self.stride}; "
                    f"{len(expected - origins)} of {len(expected)} origins missing from "
                    "chips.npz); point the embedding root at the matching tree"
                )

    def _scene_aef(
        self, scene: int
    ) -> tuple[dict[tuple[int, int], int], np.ndarray, np.ndarray, Path, np.ndarray | None]:
        if scene not in self._aef_cache:
            row = self.rows[scene]
            directory = self.aef_root / row["sample_id"]
            chips_path = directory / "chips.npz"
            with np.load(chips_path) as payload:
                origins = payload["origins"].astype(np.int64)
                windows = payload["windows_raw"].astype(np.int64)
                if "corners" not in payload:
                    raise ValueError(
                        f"{row['sample_id']}: chips.npz has no corner coordinates; "
                        "rebuild the tree with scripts/t8_aef_rechip.py (the old "
                        "bbox-only windows cannot preserve the chip orientation)"
                    )
                corners = payload["corners"].astype(np.float64)
            if corners.shape != (len(windows), 4, 2):
                raise ValueError(
                    f"{row['sample_id']}: corners {corners.shape} do not match "
                    f"{len(windows)} chip windows"
                )
            index = {(int(col), int(row_)): i for i, (col, row_) in enumerate(origins)}
            grid_path = directory / self.grid_name
            if self.source == "aef" and not grid_path.is_file():
                raise FileNotFoundError(f"{row['sample_id']}: missing {grid_path}")
            if self.aef_year is not None:
                summary_path = directory / "summary.json"
                try:
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise ValueError(
                        f"{row['sample_id']}: cannot confirm aef_year ({exc})"
                    ) from exc
                recorded = summary.get("aef_year")
                if recorded is None or int(recorded) != int(self.aef_year):
                    raise ValueError(
                        f"{row['sample_id']}: extraction is {recorded!r}, protocol declares "
                        f"{self.aef_year}"
                    )
                if self.source != "aef":
                    if (summary.get("embedding_source") or "") != self.source:
                        raise ValueError(
                            f"{row['sample_id']}: extraction source "
                            f"{summary.get('embedding_source')!r}, protocol declares "
                            f"{self.source!r}"
                        )
                    recorded_dim = summary.get("embedding_dim")
                    if recorded_dim is not None and int(recorded_dim) != self.source_dim:
                        raise ValueError(
                            f"{row['sample_id']}: extraction dim {recorded_dim!r}, expected "
                            f"{self.source_dim}"
                        )
            cache = open_chip_cache(
                directory,
                chips_path,
                grid_path if self.source == "aef" else None,
                len(windows),
                aef_size=self.aef_size,
                source=self.source,
                source_dim=self.source_dim,
            )
            if cache is None and self.source != "aef":
                cache_name, _ = embedding_cache_names(self.source, self.aef_size)
                raise FileNotFoundError(
                    f"{row['sample_id']}: missing verified {cache_name}; build the "
                    f"{self.source} cache (scripts/t8_olmoearth_extract.py)"
                )
            self._aef_cache[scene] = (index, windows, corners, grid_path, cache)
        return self._aef_cache[scene]

    def _aef_handle(self, scene: int):
        """Fallback raster handle (AEF only; OlmoEarth uses the compact cache)."""
        if self.source != "aef":
            raise RuntimeError("OlmoEarth has no per-scene grid TIFF; build its chip cache")
        if scene not in self._aef_handles:
            import rasterio

            _, _, _, path, _ = self._scene_aef(scene)
            self._aef_handles[scene] = rasterio.open(path)
        return self._aef_handles[scene]

    def _read_window(
        self, scene: int, index: int, windows: np.ndarray, corners: np.ndarray
    ) -> np.ndarray:
        col_off, row_off, width, height = aef_window_bounds(windows[index])
        if width <= 0 or height <= 0:
            return np.full((self.source_dim, self.aef_size, self.aef_size), AEF_FILL, dtype=np.int8)
        from rasterio.windows import Window

        source = self._aef_handle(scene)
        if source.count != self.source_dim:
            raise ValueError(
                f"{source.name}: expected {self.source_dim} embedding bands, got {source.count}"
            )
        codes = source.read(window=Window(col_off, row_off, width, height))
        return sample_oriented(
            codes.astype(np.int8, copy=False),
            corners[index],
            source.transform,
            col_off,
            row_off,
            self.aef_size,
            AEF_FILL,
        )

    def _window(
        self,
        scene: int,
        index: int,
        windows: np.ndarray,
        corners: np.ndarray,
        cache: np.ndarray | None,
    ) -> np.ndarray:
        if cache is not None:
            codes = np.asarray(cache[index], dtype=np.int8)
        else:
            codes = self._read_window(scene, index, windows, corners)
        return codes[: self.embedding_dims]

    def _donor(
        self, chip: Chip, index: int
    ) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray | None]:
        count = len(self.rows)
        if count < 2:
            raise ValueError("the shuffled-embedding control needs at least two scenes")
        donor = (chip.scene + max(count // 2, 1)) % count
        donor_index, donor_windows, donor_corners, _, donor_cache = self._scene_aef(donor)
        position = donor_index.get((chip.col, chip.row))
        if position is None:
            # The donor scene can be smaller; keep a deterministic window from
            # the different scene rather than falling back to the same one.
            position = index % len(donor_windows)
        return donor, position, donor_windows, donor_corners, donor_cache

    def __getitem__(self, index: int) -> dict:
        item = super().__getitem__(index)
        if self.mode == "zero":
            # The zero arm never reads embedding pixels, so it also does not need
            # the corner coordinates (old extraction trees stay re-evaluable).
            item["aef"] = np.zeros(
                (self.embedding_dims, self.aef_size, self.aef_size), dtype=np.int8
            )
            return item
        chip = self.chips[index]
        index_map, windows, corners, _, cache = self._scene_aef(chip.scene)
        if self.mode == "shuffle":
            donor, position, donor_windows, donor_corners, donor_cache = self._donor(chip, index)
            item["aef"] = self._window(donor, position, donor_windows, donor_corners, donor_cache)
        else:
            position = index_map.get((chip.col, chip.row))
            if position is None:
                raise KeyError(
                    f"{self.rows[chip.scene]['sample_id']}: no embedding window for {chip}"
                )
            item["aef"] = self._window(chip.scene, position, windows, corners, cache)
        return item


def _filter_tag_matches(tags: dict, expected: bool) -> bool:
    """Whether a training record used the filter the protocol now declares.

    The tag was added with the filter itself; runs before it default to "no".
    A 512 protocol that enabled the filter must refuse old unfiltered weights
    instead of silently scoring a different training distribution (review
    2026-12-10 round 3 P2).
    """
    recorded = (tags or {}).get("train_label_filter") or "no"
    return recorded == ("yes" if expected else "no")


def label_chip_filter(
    extract_root: Path,
    rows: list[dict],
    chip: int,
    *,
    sizes: list[tuple[int, int]] | None = None,
    min_fraction: float = 0.5,
    min_classes: int = 2,
) -> dict[int, set[tuple[int, int]]]:
    """Origins passing the paper's training-tile filter.

    Tong et al. keep only 512-px tiles that are more than 50% annotated and
    contain at least two classes. The per-chip statistics are computed by
    ``scripts/t8_aef_rechip.py`` and stored in ``chips.npz``; this helper turns
    them into the ``valid_origins`` map ``Gf2Chips.draw`` understands. Every
    scene must carry the arrays and the ``chip_size`` marker; a 224 tree behind
    a 512 protocol is refused before the thresholds are applied, and when
    ``sizes`` is given every non-overlap training origin must exist (a partial
    tree must not silently reduce B0's sample set; review 2026-12-10 round 5 P2).
    """
    valid: dict[int, set[tuple[int, int]]] = {}
    for scene, row in enumerate(rows):
        path = Path(extract_root) / row["sample_id"] / "chips.npz"
        with np.load(path) as payload:
            if "label_fraction" not in payload or "label_classes" not in payload:
                raise ValueError(
                    f"{row['sample_id']}: chips.npz has no label statistics; rebuild the "
                    "re-chip tree with scripts/t8_aef_rechip.py --force"
                )
            recorded_chip = int(payload["chip_size"]) if "chip_size" in payload else 0
            if recorded_chip != chip:
                raise ValueError(
                    f"{row['sample_id']}: filter root is a "
                    f"{recorded_chip or 'unknown'}-chip tree, protocol expects {chip}; "
                    "point RS_EVAL_T8_AEF_ROOT at the matching re-chip tree"
                )
            recorded_version = (
                int(payload["label_filter_version"]) if "label_filter_version" in payload else 0
            )
            if recorded_version < AEF_LABEL_FILTER_VERSION:
                raise ValueError(
                    f"{row['sample_id']}: label statistics were built with the old "
                    f"bbox convention (version {recorded_version}); rebuild the re-chip "
                    "tree with scripts/t8_aef_rechip.py so the filter sees the raw label "
                    "window training reads"
                )
            origins = payload["origins"].astype(np.int64)
            fraction = payload["label_fraction"].astype(np.float32)
            classes = payload["label_classes"].astype(np.int32)
        if not (len(origins) == len(fraction) == len(classes)):
            # A malformed product must not silently drop its trailing origins
            # (review 2026-12-10 P3): zip(strict=False) used to keep the
            # shortest array.
            raise ValueError(
                f"{row['sample_id']}: chips.npz statistics are misaligned "
                f"(origins {len(origins)}, fraction {len(fraction)}, classes {len(classes)})"
            )
        if sizes is not None:
            width, height = sizes[scene]
            expected = set(grid(width, height, chip))
            missing = expected - {(int(col), int(row_)) for col, row_ in origins}
            if missing:
                raise ValueError(
                    f"{row['sample_id']}: filter root misses {len(missing)} of "
                    f"{len(expected)} {chip}-chip training origins; rebuild it"
                )
        valid[scene] = {
            (int(col), int(row_))
            for (col, row_), frac, count in zip(origins, fraction, classes, strict=True)
            if frac > min_fraction and count >= min_classes
        }
    return valid


def chips_for(
    manifest: Path,
    split: str,
    scene_root: Path,
    *,
    limit: int = 0,
    aef_root: Path | None = None,
    aef_mode: str = "real",
    aef_year: int | None = None,
    aef_size: int = AEF_SIZE,
    chip: int = 224,
    stride: int | None = None,
    filter_root: Path | None = None,
    label_lut: np.ndarray | None = None,
    embedding_source: str = "aef",
    embedding_dims: int = AEF_DIM,
    label_budget_origins: dict[int, set[tuple[int, int]]] | None = None,
    bands: int = 4,
) -> Gf2Chips:
    """Chip dataset for one split. ``limit`` caps the scene count for smoke runs.

    ``stride`` builds the overlapping test grid (None keeps non-overlap).
    ``filter_root`` applies the paper's annotated/class filter to training
    draws; validation and test pass None. ``label_lut`` remaps release label
    codes to another label space (for example the five GID classes); None keeps
    the 24-class release labels. ``label_budget_origins`` pins a fixed training
    whitelist (P1-B); validation and test pass None.
    """
    rows = load_split(manifest, split)
    if limit:
        rows = rows[:limit]
    if aef_root is None:
        dataset: Gf2Chips = Gf2Chips(
            scene_root, rows, bands=bands, chip=chip, stride=stride, label_lut=label_lut
        )
    else:
        dataset = T8AefChips(
            scene_root,
            rows,
            bands=bands,
            aef_root=aef_root,
            mode=aef_mode,
            aef_year=aef_year,
            aef_size=aef_size,
            chip=chip,
            stride=stride,
            label_lut=label_lut,
            source=embedding_source,
            dims=embedding_dims,
        )
    if filter_root is not None:
        dataset.set_valid_origins(label_chip_filter(filter_root, rows, chip, sizes=dataset.sizes))
    if label_budget_origins is not None:
        dataset.set_label_budget(label_budget_origins)
    return dataset


def normalise(image: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """``[B, 3 or 4, H, W]`` chips in release band order: standardise with the
    release-order statistics, then reorder to RED, GREEN, BLUE (and NIR when present)."""
    return ((image - mean) / std)[:, list(band_order(int(image.shape[1])))]


def confusion(
    pred: torch.Tensor, target: torch.Tensor, num_classes: int = NUM_CLASSES
) -> torch.Tensor:
    """``[C, C]`` counts (rows true, columns predicted), ignored pixels skipped."""
    valid = target != IGNORE_INDEX
    index = target[valid] * num_classes + pred[valid]
    counts = torch.bincount(index.flatten(), minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)


def mean_iou(matrix: torch.Tensor, min_class: int = 0) -> float:
    """Mean IoU with the public ConfusionMatrix rules.

    Every class seen in the truth or the prediction counts by default (a
    predicted class 0 scores 0 and lowers the mean). ``min_class`` excludes the
    ignore/error bucket from the macro average while keeping its column in the
    matrix: GID-5 scores only the five foreground classes, but a snow/bareland
    prediction still counts as a false negative for the true class (review
    2026-12-11 P1).
    """
    scorer = ConfusionMatrix.from_counts(matrix.cpu().numpy().astype("int64"))
    scores = [
        scorer.iou(c) for c in scorer.present_classes(ground_truth_only=False) if c >= min_class
    ]
    return float(sum(scores) / len(scores)) if scores else 0.0


def forward(
    encoder: torch.nn.Module,
    model: ArmModel,
    image: torch.Tensor,
    aef: torch.Tensor | None = None,
    aef_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    feats = encoder(image)
    if model.arm in ("R", "Decoder"):
        if aef is None:
            raise RuntimeError(f"arm {model.arm} needs a decoded embedding tensor")
        return model(feats, image, aef, aef_valid=aef_valid)["logits"]
    return model.head(feats, output_size=tuple(image.shape[-2:]))


def _train_epoch(
    encoder,
    model,
    loader,
    optimizer,
    mean,
    std,
    accumulation,
    limit_steps,
    scheduler=None,
    train_backbone=True,
    use_aef=False,
):
    """One pass over the train loader. Micro-batches are summed into one optimizer step.
    ``scheduler`` (if given) steps once per optimizer step. A frozen backbone stays in eval mode."""
    encoder.train(train_backbone)
    model.head.train()
    if model.injectors is not None:
        model.injectors.train()
    if getattr(model, "fusion", None) is not None:
        model.fusion.train()
    total, micro, pending, steps = 0.0, 0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    for batch in loader:
        target = batch["label"].cuda()
        if int((target != IGNORE_INDEX).sum()) == 0:
            # No optimizer step happens, so the scheduler must not advance either
            # (review 2026-12-10: the skip branch used to step it, which desynced
            # the declared step horizon).
            continue
        image = normalise(batch["image"].cuda().float(), mean, std)
        aef = None
        aef_valid = None
        if use_aef:
            aef, aef_valid = decode_aef(batch["aef"].cuda())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward(encoder, model, image, aef, aef_valid=aef_valid)
        loss = F.cross_entropy(logits.float(), target, ignore_index=IGNORE_INDEX)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite training loss; the run is stopped")
        (loss / accumulation).backward()
        total += float(loss.detach())
        micro += 1
        pending += 1
        if pending == accumulation:
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
            pending = 0
            if limit_steps and steps >= limit_steps:
                break
    if pending:
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        steps += 1
    return total / max(micro, 1), steps


def _matrix_mean_iou(matrix: torch.Tensor, min_class: int = 0) -> float:
    """mIoU of a confusion matrix, refusing an empty fold.

    A fold with no valid pixels used to return 0.0, which looked like a real
    (terrible) score and could select or reject a checkpoint for the wrong
    reason (review 2026-12-10 §7).
    """
    if int(matrix.sum()) == 0:
        raise RuntimeError("evaluation fold has no valid pixels; refusing to score 0.0")
    return mean_iou(matrix, min_class)


@torch.no_grad()
def _evaluate(
    encoder,
    model,
    loader,
    mean,
    std,
    use_aef=False,
    num_classes: int = NUM_CLASSES,
    min_class: int = 0,
) -> float:
    """Mean IoU on a validation loader. The test split never reaches this function."""
    encoder.eval()
    model.head.eval()
    if model.injectors is not None:
        model.injectors.eval()
    if getattr(model, "fusion", None) is not None:
        model.fusion.eval()
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for batch in loader:
        image = normalise(batch["image"].cuda().float(), mean, std)
        aef = None
        aef_valid = None
        if use_aef:
            aef, aef_valid = decode_aef(batch["aef"].cuda())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward(encoder, model, image, aef, aef_valid=aef_valid)
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite validation logits; no checkpoint is selected")
        pred = logits.argmax(dim=1).cpu()
        target = batch["label"]
        if "score_box" in batch:
            # Overlapping test grid: each tile is scored only on the rectangle it
            # owns, so the stitched rectangles cover every pixel exactly once.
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


def train_t8(
    manifest: Path,
    scene_root: Path,
    checkpoint: Path,
    out: Path,
    *,
    epochs: int = 50,
    micro_batch: int = 2,
    accumulation: int = 1,
    head_lr: float = 1e-3,
    backbone_lr: float = 5e-5,
    weight_decay: float = 1e-4,
    seed: int = 17,
    workers: int = 6,
    limit_scenes: int = 0,
    limit_steps: int = 0,
    lr_schedule: str | None = None,
    train_backbone: bool = True,
    arm: str = "B0",
    aef_root: Path | None = None,
    aef_mode: str = "real",
    aef_year: int | None = None,
    aef_size: int = AEF_SIZE,
    aef_levels: tuple[int, ...] = (2, 3),
    inject: str = "mlp",
    embedding_source: str = "aef",
    embedding_dims: int = AEF_DIM,
    embedding_pool: str = "spatial",
    chip_size: int = 224,
    chip_filter_root: Path | None = None,
    label_budget_origins: dict[int, set[tuple[int, int]]] | None = None,
    num_classes: int = NUM_CLASSES,
    label_lut: np.ndarray | None = None,
    min_class: int = 0,
    in_chans: int = 4,
    on_epoch=None,
) -> dict:
    """Train the three- or four-band LIM encoder and UPerNet head on T8.

    ``arm="B0"`` is the image-only baseline; ``arm="R"`` adds the zero-initialised
    AEF injectors at the deep levels. Validation mean IoU picks ``best.pt``;
    ``last.pt`` is written every epoch. The test split is not read here.
    ``chip_size`` is the protocol's chip edge (224 historical, 512 for the
    resolution probe); for the R arm the AEF root must be the matching re-chip
    tree, which :class:`T8AefChips` verifies at construction. ``chip_filter_root``
    applies the paper's >50%-annotated / >=2-class filter to training draws only.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for T8 training")
    if accumulation != 1:
        # Per-micro-batch means do not match a valid-pixel mean over an accumulated group.
        raise ValueError("accumulation > 1 is not implemented for T8; use micro_batch 2")
    use_aef = arm in ("R", "Decoder")
    if use_aef and aef_root is None:
        raise ValueError("arm R/Decoder needs --aef-root (the extraction directory)")
    if int(in_chans) not in (3, 4):
        raise ValueError(f"T8 supports 3- or 4-band input, got {in_chans}")
    if int(in_chans) == 3 and arm != "B0":
        raise ValueError("three-band T8 input is supported only for the image-only B0 arm")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already holds a run; pick a new directory")
    torch.manual_seed(seed)
    device = "cuda"
    torch.cuda.reset_peak_memory_stats()
    aef_fingerprint = ""
    if use_aef:
        aef_fingerprint = aef_extraction_fingerprint(
            Path(manifest),
            Path(aef_root),
            aef_year or 2017,
            splits=("train", "validation"),
            aef_size=aef_size,
            source=embedding_source,
        )
    train_ds = chips_for(
        manifest,
        "train",
        scene_root,
        limit=limit_scenes,
        aef_root=aef_root if use_aef else None,
        aef_mode=aef_mode,
        aef_year=aef_year if use_aef else None,
        aef_size=aef_size,
        chip=chip_size,
        filter_root=chip_filter_root,
        label_lut=label_lut,
        embedding_source=embedding_source,
        embedding_dims=embedding_dims,
        label_budget_origins=label_budget_origins,
        bands=in_chans,
    )
    val_ds = chips_for(
        manifest,
        "validation",
        scene_root,
        limit=limit_scenes,
        aef_root=aef_root if use_aef else None,
        aef_mode=aef_mode,
        aef_year=aef_year if use_aef else None,
        aef_size=aef_size,
        chip=chip_size,
        label_lut=label_lut,
        embedding_source=embedding_source,
        embedding_dims=embedding_dims,
        bands=in_chans,
    )
    val_ds.set_chips(val_ds.draw(VALIDATION_CHIPS_PER_SCENE, VALIDATION_DRAW_SEED))
    if label_budget_origins is not None:
        for scene, (width, height) in enumerate(train_ds.sizes):
            allowed = label_budget_origins.get(scene, set())
            if not allowed:
                raise RuntimeError(f"train scene {scene} has no chips in the fixed label list")
            full = set(grid(width, height, chip_size))
            unknown = allowed - full
            if unknown:
                raise RuntimeError(
                    f"train scene {scene} label list has {len(unknown)} chips outside its "
                    f"{chip_size}-chip grid"
                )
    # Statistics from one fixed draw of training chips, in release band order.
    first_draw = train_ds.draw(TRAIN_CHIPS_PER_SCENE, seed)
    mean_np, std_np = channel_statistics(train_ds, first_draw)
    mean = torch.tensor(mean_np, device=device).view(1, int(in_chans), 1, 1)
    std = torch.tensor(std_np, device=device).view(1, int(in_chans), 1, 1)

    encoder, model = build_model(
        checkpoint,
        arm,
        inject,
        num_classes,
        deep_levels=aef_levels,
        embedding_dims=embedding_dims,
        embedding_pool=embedding_pool,
        in_chans=in_chans,
    )
    encoder, model = encoder.to(device), model.to(device)
    # A frozen backbone gets no gradients and no optimizer state; only the head
    # (and, for R, the zero-initialised AEF injectors) is trained.
    encoder.requires_grad_(train_backbone)
    model_params = list(model.head.parameters())
    if model.injectors is not None:
        model_params += list(model.injectors.parameters())
    if getattr(model, "fusion", None) is not None:
        model_params += list(model.fusion.parameters())
    groups = [{"params": model_params, "lr": head_lr}]
    if train_backbone:
        groups.append({"params": encoder.parameters(), "lr": backbone_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=weight_decay)
    if lr_schedule not in (None, "warmup1-cosine"):
        raise ValueError(f"unknown lr_schedule {lr_schedule!r}")
    # One epoch of linear warm-up, then cosine decay to zero over the whole declared budget.
    # Steps per epoch come from the micro-batch count; a micro-batch without labels is skipped,
    # so the last few steps can end slightly above zero.
    # Each epoch trains on one draw of TRAIN_CHIPS_PER_SCENE chips per scene, the same size as
    # first_draw. len(train_ds) before set_chips is the whole split, not one epoch.
    steps_per_epoch = -(-len(first_draw) // micro_batch)
    if limit_steps:
        # A step limit ends each epoch early, so the schedule must span the steps that run.
        steps_per_epoch = min(steps_per_epoch, limit_steps)
    scheduler = (
        build_scheduler(optimizer, epochs * steps_per_epoch, steps_per_epoch)
        if lr_schedule == "warmup1-cosine"
        else None
    )
    out.mkdir(parents=True, exist_ok=True)
    best, best_epoch, total_steps = -1.0, 0, 0
    for epoch in range(epochs):
        train_ds.set_chips(train_ds.draw(TRAIN_CHIPS_PER_SCENE, epoch_seed(seed, epoch)))
        # The shuffle must not depend on how much RNG the arm's modules consumed
        # during init (review 2026-12-09 P2: seed 17 gave MLP a first batch of
        # [1, 4] and the gate/FiLM/adaLN arms [17, 16], so mechanism comparisons
        # would also compare optimisation order). A dedicated generator makes the
        # batch sequence a function of (seed, epoch) only, identical for B0, R
        # and every injector mode.
        loader = DataLoader(
            train_ds,
            batch_size=micro_batch,
            shuffle=True,
            num_workers=workers,
            generator=torch.Generator().manual_seed(epoch_seed(seed, epoch)),
        )
        val_loader = DataLoader(val_ds, batch_size=micro_batch, num_workers=workers)
        loss, steps = _train_epoch(
            encoder,
            model,
            loader,
            optimizer,
            mean,
            std,
            accumulation,
            limit_steps,
            scheduler,
            train_backbone,
            use_aef,
        )
        miou = _evaluate(
            encoder,
            model,
            val_loader,
            mean,
            std,
            use_aef=use_aef,
            num_classes=num_classes,
            min_class=min_class,
        )
        total_steps += steps
        if on_epoch is not None:
            on_epoch(epoch, miou)
        record = {
            "epoch": epoch + 1,
            "train_loss": loss,
            "optimizer_steps": steps,
            "val_mean_iou": miou,
        }
        with (out / "log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        state = {
            "epoch": epoch + 1,
            "encoder": encoder.state_dict(),
            "head": model.head.state_dict(),
            "injectors": model.injectors.state_dict() if model.injectors is not None else None,
            "fusion": model.fusion.state_dict()
            if getattr(model, "fusion", None) is not None
            else None,
            "mean": mean_np.tolist(),
            "std": std_np.tolist(),
            "val_mean_iou": miou,
        }
        torch.save(state, out / "last.pt")
        if miou > best:
            best, best_epoch = miou, epoch + 1
            torch.save(state, out / "best.pt")
    if use_aef:
        # The start fingerprint is recorded, but the directory is not immutable:
        # a mid-run cache rebuild would be read by later DataLoader workers while
        # the ledger keeps the old identity. Fail the run instead of letting it
        # complete on mixed data (review 2026-12-09 round 6).
        after = aef_extraction_fingerprint(
            Path(manifest),
            Path(aef_root),
            aef_year or 2017,
            splits=("train", "validation"),
            aef_size=aef_size,
            source=embedding_source,
        )
        if after != aef_fingerprint:
            raise RuntimeError("the R1 extraction changed during training; results are invalid")
    return {
        "best_mean_iou": best,
        "best_epoch": best_epoch,
        "aef_extraction_fingerprint": aef_fingerprint,
        "epochs": epochs,
        "steps": total_steps,
        "trainable_parameters": sum(p.numel() for p in encoder.parameters() if p.requires_grad)
        + sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in encoder.parameters())
        + sum(p.numel() for p in model.parameters()),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    }


def _int_env(name: str, default: int) -> int:
    value = os.environ.get(name, "")
    return int(value) if value else default


def train_t8_run(request, writer, emit, *, protocol, task_spec, checkpoint, model_id) -> int:
    """Dispatch entry for T8. Validation only: the locked test split is scored by a separate
    evaluate step, so ``test_evaluated`` is recorded as ``no``.

    Budget comes from the protocol. ``LIM_WORKER_EPOCHS``, ``LIM_WORKER_LIMIT_SCENES`` and
    ``LIM_WORKER_LIMIT_STEPS`` are smoke-only overrides; a run that sets any of them is
    tagged SMOKE and is not a formal result.
    """
    if protocol.protocol_id not in T8_TRAIN_PROTOCOLS:
        raise ValueError(f"no T8 training for protocol {protocol.protocol_id}")
    if protocol.protocol_id in T8_RESIDUAL_PROTOCOLS:
        from .t8_residual import train_t8_residual_run

        return train_t8_residual_run(
            request,
            writer,
            emit,
            protocol=protocol,
            task_spec=task_spec,
            model_id=model_id,
        )
    run_id = request.run_id
    if random_init_requested():
        raise ValueError(
            "LIM T8 loads the pretrained LIM encoder; RS_EVAL_INIT=random is not supported"
        )
    provenance = runtime_provenance()
    init_sha = initial_checkpoint_sha(writer, checkpoint)
    writer.update(
        tags={
            **provenance,
            "init": "pretrained",
            "init_checkpoint_sha256": init_sha,
        }
    )
    smoke_epochs = os.environ.get("LIM_WORKER_EPOCHS", "")
    epochs = _int_env("LIM_WORKER_EPOCHS", protocol.epochs or 0)
    micro = _int_env("LIM_WORKER_MICRO_BATCH", 2)
    workers = _int_env("LIM_WORKER_NUM_WORKERS", 6)
    limit_scenes = _int_env("LIM_WORKER_LIMIT_SCENES", 0)
    limit_steps = _int_env("LIM_WORKER_LIMIT_STEPS", 0)
    smoke = bool(smoke_epochs or limit_scenes or limit_steps)
    scene_root = Path(os.environ.get("RS_EVAL_FBP_ROOT", "/geodata/Five-Billion-Pixels")).resolve()
    spec = T8_ARM_SPECS.get(protocol.protocol_id, {"arm": "B0", "aef": "real"})
    arm = spec["arm"]
    aef_mode = spec.get("aef", "real")
    inject = spec.get("inject", "mlp")
    embed_source = embedding_source(protocol)
    embed_dims = embedding_dims(protocol)
    embed_pool = embedding_pool(protocol)
    aef_root = None
    aef_year = None
    aef_size = protocol.aef_size or AEF_SIZE
    aef_levels = tuple(protocol.aef_levels or (2, 3))
    use_embedding = arm in ("R", "Decoder")
    if use_embedding:
        aef_root = embedding_root(embed_source)
        if not aef_root.is_dir():
            raise FileNotFoundError(f"T8 {embed_source} extraction root not found: {aef_root}")
        aef_year = protocol.aef_year or 2017
    # The chip size comes from the protocol (single source); the ARM spec never
    # carries it, so the two cannot drift.
    chip_size = protocol.chip_size or 224
    scheme = protocol.label_scheme or "fbp24"
    num_classes, label_lut = LABEL_SCHEMES[scheme]
    min_class = 1 if scheme == "gid5" else 0
    in_chans = int(protocol.input_bands or 4)
    if in_chans not in (3, 4):
        raise ValueError(f"T8 supports 3- or 4-band input, got {in_chans}")
    if in_chans == 3 and arm != "B0":
        raise ValueError("three-band T8 input is supported only for the image-only B0 arm")
    # The paper's training-tile filter reads the re-chip tree's label statistics;
    # the B0 arm needs the tree too even though it never reads AEF pixels.
    chip_filter_root = None
    if protocol.train_label_filter:
        chip_filter_root = Path(
            os.environ.get("RS_EVAL_T8_AEF_ROOT", "/home/yzhong/rs-eval-cache/t8-aef2017/extract")
        ).resolve()
        if not chip_filter_root.is_dir():
            raise FileNotFoundError(f"T8 AEF extraction root not found: {chip_filter_root}")
    label_budget_origins = None
    label_budget_stats = None
    if protocol.train_label_fraction is not None:
        label_list_value = os.environ.get(LABEL_LIST_ENV, "")
        if not label_list_value:
            raise ValueError(f"protocol {protocol.protocol_id} needs {LABEL_LIST_ENV}")
        label_budget_origins, label_budget_stats = load_label_budget_list(
            Path(label_list_value),
            str(protocol.train_label_list_sha256 or ""),
            Path(request.manifest_path),
        )
    started = time.time()
    summary = train_t8(
        Path(request.manifest_path),
        scene_root,
        checkpoint,
        writer.run_dir / "t8",
        epochs=epochs,
        micro_batch=micro,
        accumulation=1,
        head_lr=protocol.learning_rate or 1e-3,
        backbone_lr=protocol.backbone_learning_rate or 5e-5,
        seed=request.seed,
        workers=workers,
        limit_scenes=limit_scenes,
        limit_steps=limit_steps,
        lr_schedule=protocol.lr_schedule,
        train_backbone=protocol.train_backbone,
        arm=arm,
        aef_root=aef_root,
        aef_mode=aef_mode,
        aef_year=aef_year,
        aef_size=aef_size,
        aef_levels=aef_levels,
        inject=inject,
        embedding_source=embed_source,
        embedding_dims=embed_dims,
        embedding_pool=embed_pool,
        chip_size=chip_size,
        chip_filter_root=chip_filter_root,
        label_budget_origins=label_budget_origins,
        num_classes=num_classes,
        label_lut=label_lut,
        min_class=min_class,
        in_chans=in_chans,
        on_epoch=lambda epoch, miou: writer.add_curve("mean_iou", "validation", epoch, miou),
    )
    best_path = writer.run_dir / "t8" / "best.pt"
    writer.attach_checkpoint(best_path)
    writer.add_artifact("checkpoint", "best.pt", f"validation-selected LIM T8 {arm} checkpoint")
    writer.add_metrics(
        to_metric_records(
            {"mean_iou": summary["best_mean_iou"]},
            primary_name="mean_iou",
            direction="maximize",
            split="validation",
        )
    )
    writer.update(
        tags={
            **provenance,
            "init": "pretrained",
            "init_checkpoint_sha256": init_sha,
            "selection": "best_validation_mean_iou",
            "selected_epoch": str(summary["best_epoch"]),
            "lr_schedule": protocol.lr_schedule or "constant",
            "test_evaluated": "no",
            "checkpoint_identity": "trained_best_pt",
            "input_bands": str(in_chans),
            "arm": arm,
            "aef_mode": aef_mode if use_embedding else "none",
            "inject_mode": inject if use_embedding else "none",
            "chip_size": str(protocol.chip_size or 224),
            "label_scheme": scheme,
            "train_label_filter": "yes" if protocol.train_label_filter else "no",
            "train_label_fraction": str(protocol.train_label_fraction)
            if protocol.train_label_fraction is not None
            else "",
            "train_label_list_sha256": str(protocol.train_label_list_sha256 or ""),
            "train_label_list_chips": str(label_budget_stats["selected_chips"])
            if label_budget_stats is not None
            else "",
            "aef_year": str(protocol.aef_year or 2017) if use_embedding else "",
            "aef_root": str(aef_root) if aef_root is not None and embed_source == "aef" else "",
            "embedding_root": str(aef_root) if aef_root is not None else "",
            "embedding_source": embed_source if use_embedding else "",
            "embedding_dims": str(embed_dims) if use_embedding else "",
            "embedding_pool": embed_pool if use_embedding else "",
            "aef_size": str(aef_size) if use_embedding else "",
            "aef_levels": ",".join(str(level) for level in aef_levels) if arm == "R" else "",
            "aef_fingerprint": summary["aef_extraction_fingerprint"],
            "scene_root": str(scene_root),
            "model_id": model_id,
            "smoke": "yes" if smoke else "no",
        }
    )
    writer.update_training(
        epochs_completed=summary["epochs"],
        optimizer_steps=summary["steps"],
        wall_time_seconds=time.time() - started,
        trainable_parameters=summary["trainable_parameters"],
        total_parameters=summary["total_parameters"],
        peak_gpu_memory_mb=summary["peak_gpu_memory_mb"],
    )
    text = (
        f"val_mean_iou={summary['best_mean_iou']:.4f} ({protocol.protocol_id}, {epochs} epochs, "
        f"best epoch {summary['best_epoch']}; test not evaluated)"
    )
    if smoke:
        text += " [SMOKE]"
    writer.complete(text)
    emit(run_id, "train.metrics", text)
    return 0


def evaluate_t8_run(request, writer, emit, *, protocol, task_spec, model_id) -> int:
    """Locked test evaluate for lim_t8_finetune: scores the validation-selected ``best.pt`` of
    one completed training run (``LIM_WORKER_TRAIN_RUN``) on the test split, once."""
    if protocol.protocol_id not in T8_EVALUATE_PROTOCOLS:
        raise ValueError(f"no T8 evaluate for protocol {protocol.protocol_id}")
    if protocol.protocol_id in T8_RESIDUAL_PROTOCOLS:
        from .t8_residual import evaluate_t8_residual_run

        return evaluate_t8_residual_run(
            request,
            writer,
            emit,
            protocol=protocol,
            task_spec=task_spec,
            model_id=model_id,
        )
    train_run = os.environ.get("LIM_WORKER_TRAIN_RUN", "")
    if not train_run:
        raise ValueError("set LIM_WORKER_TRAIN_RUN to the completed T8 training run")
    runs_root = Path(request.runs_root)
    record = json.loads((runs_root / train_run / "run.json").read_text(encoding="utf-8"))
    if record.get("status") != "completed":
        raise RuntimeError(f"{train_run} is {record.get('status')}, not completed")
    if (record.get("tags") or {}).get("superseded"):
        raise RuntimeError(f"{train_run} is superseded")
    # The evaluate step must not launder a pre-fix training run: the recorded
    # commit has to be a descendant of every fix that changed the stored metric
    # (review 2026-12-10 P1: an old frozen run could otherwise get a new test
    # score and pass the ledger audit, which only saw the evaluate commit).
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
        raise RuntimeError(
            f"{train_run} predates a required fix ({verdict}); retrain it before evaluating"
        )
    checkpoint = runs_root / train_run / "t8" / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"no best.pt for {train_run}")
    # The test score must come from the same recipe that the protocol declares. A run of
    # another protocol (for example the constant-rate one), a smoke run, a run with another
    # budget or manifest, or a checkpoint whose bytes differ from the recorded hash is refused.
    if record.get("protocol_id") != protocol.protocol_id:
        raise RuntimeError(
            f"{train_run} trained {record.get('protocol_id')}, not {protocol.protocol_id}"
        )
    if (record.get("tags") or {}).get("smoke") != "no":
        raise RuntimeError(f"{train_run} is not a formal training run (smoke or unknown)")
    if record.get("seed") != request.seed:
        raise RuntimeError(
            f"{train_run} was trained with seed {record.get('seed')}, not {request.seed}"
        )
    if (record.get("training") or {}).get("epochs_completed") != protocol.epochs:
        raise RuntimeError(f"{train_run} did not complete the {protocol.epochs} declared epochs")
    if (record.get("dataset") or {}).get("manifest_sha256") != manifest_sha256(
        Path(request.manifest_path)
    ):
        raise RuntimeError(f"{train_run} was trained on a different manifest")
    # Read the bytes once: the hash and the load use the same bytes, so the file cannot be
    # swapped between the check and the load.
    blob = checkpoint.read_bytes()
    blob_sha = hashlib.sha256(blob).hexdigest()
    if blob_sha != record.get("model_checkpoint_sha256"):
        raise RuntimeError(f"best.pt of {train_run} does not match its recorded checkpoint hash")
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    del blob
    spec = T8_ARM_SPECS.get(protocol.protocol_id, {"arm": "B0", "aef": "real"})
    arm = spec["arm"]
    aef_mode = spec.get("aef", "real")
    inject = spec.get("inject", "mlp")
    embed_source = embedding_source(protocol)
    embed_dims = embedding_dims(protocol)
    embed_pool = embedding_pool(protocol)
    use_embedding = arm in ("R", "Decoder")
    tags = record.get("tags") or {}
    if use_embedding and tags.get("arm") != arm:
        raise RuntimeError(f"{train_run} was not trained as the {arm} arm")
    if use_embedding and tags.get("inject_mode", "mlp") != inject:
        raise RuntimeError(
            f"{train_run} trained inject_mode {tags.get('inject_mode', 'mlp')!r}, "
            f"protocol asks for {inject!r}"
        )
    # The test grid must be scored at the chip edge the training run used. Old runs
    # predate the tag and were all 224, which matches every protocol without
    # chip_size, so the default keeps them re-evaluable.
    chip_size = protocol.chip_size or 224
    scheme = protocol.label_scheme or "fbp24"
    num_classes, label_lut = LABEL_SCHEMES[scheme]
    min_class = 1 if scheme == "gid5" else 0
    in_chans = int(protocol.input_bands or 4)
    if int(tags.get("input_bands", "4")) != in_chans:
        raise RuntimeError(
            f"{train_run} was trained with input_bands {tags.get('input_bands', '4')!r}, "
            f"protocol declares {str(in_chans)!r}"
        )
    if int(tags.get("chip_size", "224")) != chip_size:
        raise RuntimeError(
            f"{train_run} was trained at chip {tags.get('chip_size', '224')}, "
            f"protocol declares {chip_size}"
        )
    if (tags.get("label_scheme") or "fbp24") != scheme:
        raise RuntimeError(
            f"{train_run} trained label_scheme {tags.get('label_scheme', 'fbp24')!r}, "
            f"protocol declares {scheme!r}"
        )
    if not _filter_tag_matches(tags, protocol.train_label_filter):
        raise RuntimeError(
            f"{train_run} trained with train_label_filter="
            f"{tags.get('train_label_filter', 'no')!r}, protocol declares "
            f"{'yes' if protocol.train_label_filter else 'no'!r}"
        )
    if protocol.train_label_fraction is not None:
        if tags.get("train_label_fraction") != str(protocol.train_label_fraction):
            raise RuntimeError(
                f"{train_run} trained with train_label_fraction="
                f"{tags.get('train_label_fraction')!r}, protocol declares "
                f"{str(protocol.train_label_fraction)!r}"
            )
        if tags.get("train_label_list_sha256") != str(protocol.train_label_list_sha256 or ""):
            raise RuntimeError(
                f"{train_run} trained with train_label_list_sha256="
                f"{tags.get('train_label_list_sha256')!r}, protocol declares "
                f"{protocol.train_label_list_sha256!r}"
            )
    aef_size = protocol.aef_size or AEF_SIZE
    aef_levels = tuple(protocol.aef_levels or (2, 3))
    recorded_aef_size = int(tags.get("aef_size") or AEF_SIZE)
    recorded_levels = tags.get("aef_levels") or "2,3"
    recorded_aef_levels = tuple(
        int(part) for part in str(recorded_levels).split(",") if part.strip()
    )
    if use_embedding and recorded_aef_size != aef_size:
        raise RuntimeError(
            f"{train_run} trained with AEF size {recorded_aef_size}, protocol declares {aef_size}"
        )
    if arm == "R" and recorded_aef_levels != aef_levels:
        raise RuntimeError(
            f"{train_run} trained with AEF levels {recorded_aef_levels}, "
            f"protocol declares {aef_levels}"
        )
    recorded_source = tags.get("embedding_source") or "aef"
    recorded_dims = int(tags.get("embedding_dims") or AEF_DIM)
    recorded_pool = tags.get("embedding_pool") or "spatial"
    if use_embedding and recorded_source != embed_source:
        raise RuntimeError(
            f"{train_run} trained with embedding source {recorded_source!r}, "
            f"protocol declares {embed_source!r}"
        )
    if use_embedding and recorded_dims != embed_dims:
        raise RuntimeError(
            f"{train_run} trained with embedding dims {recorded_dims}, "
            f"protocol declares {embed_dims}"
        )
    if use_embedding and recorded_pool != embed_pool:
        raise RuntimeError(
            f"{train_run} trained with embedding pool {recorded_pool!r}, "
            f"protocol declares {embed_pool!r}"
        )
    encoder = mit_huge(in_chans=in_chans)
    encoder.load_state_dict(state["encoder"], strict=True)
    model = ArmModel(
        arm,
        CHANNELS,
        num_classes,
        inject_mode=inject,
        deep_levels=aef_levels,
        embedding_dims=embed_dims,
        embedding_pool=embed_pool,
    )
    model.head.load_state_dict(state["head"], strict=True)
    if arm == "R":
        if state.get("injectors") is None:
            raise RuntimeError(f"{train_run} has no AEF injector state")
        model.injectors.load_state_dict(state["injectors"], strict=True)
    elif arm == "Decoder":
        if state.get("fusion") is None:
            raise RuntimeError(f"{train_run} has no decoder fusion state")
        model.fusion.load_state_dict(state["fusion"], strict=True)
    device = "cuda"
    encoder, model = encoder.to(device), model.to(device)
    mean = torch.tensor(state["mean"], device=device).view(1, in_chans, 1, 1)
    std = torch.tensor(state["std"], device=device).view(1, in_chans, 1, 1)
    scene_root = Path(os.environ.get("RS_EVAL_FBP_ROOT", "/geodata/Five-Billion-Pixels")).resolve()
    aef_root = None
    aef_year = None
    aef_fingerprint = ""
    aef_test_fingerprint = ""
    if use_embedding:
        aef_root = embedding_root(embed_source)
        if not aef_root.is_dir():
            raise FileNotFoundError(f"T8 {embed_source} extraction root not found: {aef_root}")
        aef_year = protocol.aef_year or 2017
        if requires_aef_fingerprint(arm, aef_mode):
            expected = tags.get("aef_fingerprint") or ""
            if not expected:
                raise RuntimeError(f"{train_run} has no recorded embedding fingerprint")
            current = aef_extraction_fingerprint(
                Path(request.manifest_path),
                aef_root,
                aef_year,
                splits=("train", "validation"),
                aef_size=aef_size,
                source=embed_source,
            )
            if current != expected:
                raise RuntimeError(
                    f"{train_run} was trained on a different R1 extraction "
                    f"(fingerprint {expected[:12]} != {current[:12]})"
                )
            aef_fingerprint = current
            # The test scenes were never opened during training; fingerprint them
            # here so the evaluation record pins the pixels it actually scored.
            aef_test_fingerprint = aef_extraction_fingerprint(
                Path(request.manifest_path),
                aef_root,
                aef_year,
                splits=("test",),
                aef_size=aef_size,
                source=embed_source,
            )
    test_stride = protocol.test_stride or chip_size
    test_ds = chips_for(
        Path(request.manifest_path),
        "test",
        scene_root,
        limit=_int_env("LIM_WORKER_LIMIT_SCENES", 0),
        aef_root=aef_root,
        aef_mode=aef_mode,
        aef_year=aef_year,
        aef_size=aef_size,
        chip=chip_size,
        stride=test_stride if test_stride < chip_size else None,
        label_lut=label_lut,
        embedding_source=embed_source,
        embedding_dims=embed_dims,
        bands=in_chans,
    )
    # The whole test split, every scene covered by its full chip grid, each chip scored once.
    test_ds.set_chips(test_ds.full_grid())
    if len(test_ds) == 0:
        raise RuntimeError("the test split has no chips; nothing would be scored")
    loader = DataLoader(
        test_ds,
        batch_size=_int_env("LIM_WORKER_MICRO_BATCH", 2),
        num_workers=_int_env("LIM_WORKER_NUM_WORKERS", 6),
    )
    started = time.time()
    miou = _evaluate(
        encoder,
        model,
        loader,
        mean,
        std,
        use_aef=use_embedding,
        num_classes=num_classes,
        min_class=min_class,
    )
    if requires_aef_fingerprint(arm, aef_mode):
        after = aef_extraction_fingerprint(
            Path(request.manifest_path),
            aef_root,
            aef_year,
            splits=("train", "validation"),
            aef_size=aef_size,
            source=embed_source,
        )
        after_test = aef_extraction_fingerprint(
            Path(request.manifest_path),
            aef_root,
            aef_year,
            splits=("test",),
            aef_size=aef_size,
            source=embed_source,
        )
        if after != aef_fingerprint or after_test != aef_test_fingerprint:
            raise RuntimeError("the R1 extraction changed during evaluation; results are invalid")
    # The bytes scored are the bytes recorded: verify the file still hashes to
    # the blob that was loaded, then record that digest without re-reading.
    if _sha256_file(checkpoint) != blob_sha:
        raise RuntimeError("the checkpoint changed during evaluation; results are invalid")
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
            "selected_epoch": str(state["epoch"]),
            "test_chips": str(len(test_ds)),
            "evaluate_seconds": f"{time.time() - started:.1f}",
            "arm": arm,
            "aef_mode": aef_mode if use_embedding else "none",
            "inject_mode": inject if use_embedding else "none",
            "chip_size": str(chip_size),
            "label_scheme": scheme,
            "input_bands": str(in_chans),
            "test_stride": str(test_stride),
            "aef_year": str(protocol.aef_year or 2017) if use_embedding else "",
            "aef_root": str(aef_root) if aef_root is not None and embed_source == "aef" else "",
            "embedding_root": str(aef_root) if aef_root is not None else "",
            "embedding_source": embed_source if use_embedding else "",
            "embedding_dims": str(embed_dims) if use_embedding else "",
            "embedding_pool": embed_pool if use_embedding else "",
            "aef_size": str(aef_size) if use_embedding else "",
            "aef_levels": ",".join(str(level) for level in aef_levels) if arm == "R" else "",
            "aef_fingerprint": aef_fingerprint,
            "aef_test_fingerprint": aef_test_fingerprint,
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


def _copy_training_budget(writer, record: dict) -> None:
    """Carry the source training budget onto a locked evaluate record.

    The evaluate record is the locked-test score of ``record``; it must not
    look like a zero-epoch short run, otherwise budget admission drops the
    test readout from the results table (review 2026-12-24 P2).
    """
    train_training = record.get("training") or {}
    writer.update_training(
        epochs_completed=int(train_training.get("epochs_completed") or 0),
        optimizer_steps=int(train_training.get("optimizer_steps") or 0),
        trainable_parameters=int(train_training.get("trainable_parameters") or 0),
        total_parameters=int(train_training.get("total_parameters") or 0),
    )
