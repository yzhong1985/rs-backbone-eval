"""Load and validate task, model, and protocol registry files."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class RegistryModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MetricSpec(RegistryModel):
    name: str
    direction: Literal["maximize", "minimize"]


DEFAULT_ALLOWED_SPLITS = (
    "train",
    "validation",
    "test",
    "official_validation",
    "geographic_holdout",
    "temporal_holdout",
)
DEFAULT_REQUIRED_SPLITS = ("train",)


def load_yaml_spec(path: Path, model_type: type[RegistryModel]) -> RegistryModel:
    """Load and validate a single registry spec from its YAML file."""
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"registry file must contain a mapping: {path}")
    return model_type.model_validate(payload)


class TaskNotes(RegistryModel):
    """Human-written conclusion shown on the task's portal page.

    Kept next to the task definition so the prose and the configuration move in
    the same review, and so `updated` travels with the claim it dates.
    """

    updated: date
    summary: str
    findings: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


class TaskSpec(RegistryModel):
    task_id: str
    application: str
    dataset_id: str
    # "detection" carries rotated boxes instead of a raster label; the
    # discriminator is ManifestSample.annotation_path (FAIR1M review 2026-10-29).
    family: Literal["segmentation", "classification", "regression", "detection", "change"]
    sensor: str
    time_steps: int = Field(ge=1)
    bands: list[str] = Field(min_length=2)
    num_outputs: int = Field(ge=1)
    ignore_index: int | None = None
    # Declared per task, never inferred from the index: T5's class 0 is a real
    # crop class and T8's class 0 is the ignore class, so "exclude class 0"
    # would be wrong there (review 2026-10-27). None = no background class.
    background_class: int | None = None
    # What image_paths[0] holds. "raster" (default) is a sensor raster that the
    # workers band-map themselves; "aef_features" is a precomputed annual
    # embedding grid (.npz with features/valid, raw int8 as float16, NODATA
    # -128) on a declared grid - workers must apply the declared value
    # encoding, not treat it as a plain GeoTIFF (T11 registration,
    # review 2026-11-03). "embedding_features" is the same contract for a
    # different annual-embedding product (OlmoEarth v1.3 int8, T11O): the
    # declared encoding string, not the dtype, selects the dequantization.
    input_kind: Literal["raster", "aef_features", "embedding_features"] = "raster"
    primary_metric: MetricSpec
    official_config_url: str
    allowed_splits: list[str] = Field(default_factory=lambda: list(DEFAULT_ALLOWED_SPLITS))
    required_splits: list[str] = Field(default_factory=lambda: list(DEFAULT_REQUIRED_SPLITS))
    notes: TaskNotes | None = None


class ModelSpec(RegistryModel):
    model_id: str
    display_name: str
    worker_id: str
    checkpoint_env: str
    upstream_url: str
    enabled: bool = True
    worker_command: list[str] | None = None
    # Protocols whose semantics this model actually implements.  A model that
    # exists only for a specific direct-input probe must not be dispatched
    # under an unrelated protocol just because they share a worker (review
    # 2026-12-25 P2).
    protocols: list[str] | None = None
    # Declared input normalization for the RGB tracks. "imagenet" means the
    # pretraining statistics (LIM/MixMIM); None keeps dataset statistics, which
    # are sampled once with a fixed seed rather than per run seed
    # (decision 2026-11-03, docs/evaluation/输入归一化口径_2026-11-03.md).
    normalization: Literal["imagenet"] | None = None


class ProtocolSpec(RegistryModel):
    protocol_id: str
    regime: Literal["reference", "full_finetune", "frozen_probe", "native_input"]
    train_backbone: bool
    train_head: bool
    train_input_adapter: bool
    seeds: list[int]
    # Optional declared optimisation settings. A learning-rate change is an
    # experimental condition, not a run-time override: put it in the protocol
    # (and therefore the variant key), never in an environment variable
    # (review 2026-11-05 round 13).
    learning_rate: float | None = Field(default=None, gt=0)
    backbone_learning_rate: float | None = Field(default=None, gt=0)
    # Declared training budget. T11's official minimum is 8 epochs; a longer
    # budget is a separate experimental condition and must be tagged, never
    # mixed into the same matrix cell (review 2026-11-05 round 14).
    epochs: int | None = Field(default=None, ge=1)
    # Explicit optimisation recipe for the budget-sensitivity controls. None
    # keeps the historical constant learning rate; "warmup1-cosine" means one
    # epoch of linear warmup followed by cosine decay to zero over the declared
    # number of optimizer steps. The recipe is part of the variant identity.
    lr_schedule: Literal["warmup1-cosine"] | None = None
    # Annual AEF year the T13 teacher reads. None keeps the historical 2019 grid, so existing
    # protocols are unchanged; a different year is a different experimental condition.
    aef_year: int | None = Field(default=None, ge=2017, le=2025)
    # T8 chip (crop) edge in pixels. None keeps the historical 224 grid. A different
    # chip size is a different experimental condition: the chip grid, the AEF window
    # set (a 512 re-chip tree from scripts/t8_aef_rechip.py) and the effective
    # context per sample all change, so it must be its own protocol, never a run-time
    # override. The worker takes it from here (single source, review: the runner
    # allowlist lesson) and records it in the run tags.
    chip_size: Literal[224, 512] | None = None
    # T8 test-time tiling step. None keeps the historical non-overlapping grid; a
    # smaller stride builds the paper's 50%-overlap test grid (512 -> 256). The
    # worker stitches each tile's owned rectangle so every pixel is scored once.
    test_stride: Literal[112, 256, 384] | None = None
    # T8 AEF input side (native grid cells per chip). None keeps the historical
    # 16x16 (~56 m at 224 px/4 m); 28/56 preserve more of the 10 m window so the
    # injection can match the shallow s1/s2 feature levels. A different size is
    # a different experimental condition and its cache is stored separately.
    aef_size: Literal[16, 28, 56] | None = None
    # T8/T16 feature levels that receive the AEF injectors (0=s1 stride4, 1=s2
    # stride8, 2=s3 stride16, 3=s4 stride32). None keeps the historical (2, 3).
    aef_levels: list[Literal[0, 1, 2, 3]] | None = None
    # T16 AEF cache spatial grid. None/"fixed64" keeps the historical 64x64 grid
    # over each 1024 tile; "native10m" reads a per-tile ~10m native grid cache
    # (derived from tile ground extent). A different grid is a different
    # experimental condition, never a runtime override.
    aef_grid: Literal["fixed64", "native10m"] | None = None
    # T8 external annual-embedding source and channel count. None/"aef" keeps
    # the historical AEF 64-d input; "olmoearth" reads OlmoEarth v1.3 (128-d
    # cache, optionally sliced to its 64-d Matryoshka prefix). The source,
    # dimensions and pooling mode are part of the protocol identity tags.
    embedding_source: Literal["aef", "olmoearth"] | None = None
    embedding_dims: Literal[64, 128] | None = None
    embedding_pool: Literal["spatial", "global"] | None = None
    # T8 training-tile filter from the FBP paper: keep only tiles that are more
    # than 50% annotated and contain >=2 classes. The per-chip statistics come
    # from the 512 re-chip tree; old 224 protocols leave this off.
    train_label_filter: bool = False
    # P1-B fixed label-budget experiments: fraction of the training candidate
    # chip pool and the SHA-256 of the fixed whitelist file (read from
    # RS_EVAL_T8_LABEL_LIST by the worker).  Both fields must be declared
    # together; old protocols leave both unset.
    train_label_fraction: float | None = Field(default=None, gt=0, le=1)
    train_label_list_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    # T8 label space. None/"fbp24" is the release's 24 classes; "gid5" merges
    # them into the five GID parent classes (built-up, farmland, forest, meadow,
    # water) and maps the FBP-only snow/bareland annotations to ignore. A
    # different label space is a different experimental condition, so it is a
    # protocol field, never a run-time override.
    label_scheme: Literal["fbp24", "gid5"] | None = None
    # T8 input bands. None/4 keeps the historical B/G/R/NIR four-band encoder;
    # 3 trains the RGB-only control (B/G/R release bands, no NIR), needed for
    # same-input comparisons with RGB-only models such as SAM 3. A different
    # input channel count is a different experimental condition and is
    # recorded in the run tags.
    input_bands: Literal[3, 4] | None = None
    # Workers that actually implement this protocol. A protocol with stage or
    # cache semantics must name them: otherwise a worker that ignores the
    # semantics still records the run under this protocol id and the cell is
    # mislabelled (review P1: two-stage accepted by every model).
    workers: list[str] | None = None
    # Tasks whose worker code implements this protocol. The two-stage
    # implementation lives in the AnySat T5 worker only: AnySat itself ignores
    # the stage semantics on T1-T4, so the worker allowlist alone still lets a
    # T3 run be recorded as B2S (review P1, second round).
    tasks: list[str] | None = None
    # Models whose worker implements this protocol.  A protocol with
    # model-specific semantics (e.g. T16 AEF-only UPerNet skips the LIM
    # checkpoint) must name them, otherwise another model on the same worker
    # would record the run under this protocol id with its own model name
    # (review 2026-12-25 P2).
    models: list[str] | None = None
    # Admission panel. Budget-sensitivity probes (e.g. a single-seed 20-epoch
    # run) are diagnostics: they stay in the ledger and the report's run list,
    # but build_matrix excludes them so they never replace or sit beside a
    # formal cell in the matrix, scorecard or Portal (review 2026-11-07, P2).
    panel: Literal["primary", "diagnostic"] = "primary"

    @model_validator(mode="after")
    def _label_budget_pair(self) -> ProtocolSpec:
        if (self.train_label_fraction is None) != (self.train_label_list_sha256 is None):
            raise ValueError(
                "train_label_fraction and train_label_list_sha256 must be declared together"
            )
        return self


def validate_model_protocol_pairing(model: ModelSpec, protocol: ProtocolSpec) -> None:
    """Raise ``ValueError`` when model/protocol pairing is explicitly excluded."""
    if protocol.models is not None and model.model_id not in protocol.models:
        raise ValueError(
            f"protocol {protocol.protocol_id} is implemented only for models "
            f"{protocol.models}; {model.model_id} runs the {model.worker_id} worker, "
            "which would record the run under this protocol without its semantics"
        )
    if model.protocols is not None and protocol.protocol_id not in model.protocols:
        raise ValueError(
            f"model {model.model_id} is configured only for protocols "
            f"{model.protocols}; got {protocol.protocol_id}, which its worker would "
            "record without the model's declared semantics"
        )


class Registry:
    def __init__(self, config_root: Path) -> None:
        self.config_root = config_root

    @staticmethod
    def _read_yaml(path: Path) -> dict:
        with path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
        if not isinstance(payload, dict):
            raise ValueError(f"registry file must contain a mapping: {path}")
        return payload

    def _load_group(self, group: str, model_type: type[RegistryModel]) -> list[RegistryModel]:
        directory = self.config_root / group
        if not directory.is_dir():
            raise FileNotFoundError(f"registry directory not found: {directory}")
        return [
            model_type.model_validate(self._read_yaml(path))
            for path in sorted(directory.glob("*.yaml"))
        ]

    def _file_map(
        self, group: str, model_type: type[RegistryModel], id_field: str
    ) -> dict[str, Path]:
        directory = self.config_root / group
        if not directory.is_dir():
            raise FileNotFoundError(f"registry directory not found: {directory}")
        mapping: dict[str, Path] = {}
        for path in sorted(directory.glob("*.yaml")):
            spec = model_type.model_validate(self._read_yaml(path))
            mapping[getattr(spec, id_field)] = path
        return mapping

    def tasks(self) -> list[TaskSpec]:
        return list(self._load_group("tasks", TaskSpec))

    def models(self) -> list[ModelSpec]:
        return list(self._load_group("models", ModelSpec))

    def protocols(self) -> list[ProtocolSpec]:
        return list(self._load_group("protocols", ProtocolSpec))

    def task_paths(self) -> dict[str, Path]:
        return self._file_map("tasks", TaskSpec, "task_id")

    def model_paths(self) -> dict[str, Path]:
        return self._file_map("models", ModelSpec, "model_id")

    def protocol_paths(self) -> dict[str, Path]:
        return self._file_map("protocols", ProtocolSpec, "protocol_id")
