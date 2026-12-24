"""Markdown experiment report built from run records, manifests and the download catalog.

The report is a snapshot: it reads the external run repository and never writes to it.
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .audit import excluded_run_ids, stale_run_ids
from .contracts import RunRecord
from .data.manifest import is_manifest_candidate
from .evaluation.bootstrap import bootstrap_confusion, bootstrap_confusion_paired
from .evaluation.confusion import ConfusionMatrix
from .evaluation.segmentation import multiclass_metrics
from .matrix import (
    PROTOCOL_TRACKS as TRACKS,
)
from .matrix import (
    TIMING_EXCLUDED,
    TRACK_NAMES,
    build_matrix,
    canonical_runs,
    compatibility_matrix,
    decode_variant_tail,
    formal_candidates,
    holdout_summary,
    is_primary_panel,
    is_reduced_run,
    is_superseded,
    mean_validation,
    model_names,
    scorecard,
    variant_key,
)
from .registry import Registry
from .results import RunRepository
from .worker_runtime import load_confusion

TASK_NAMES = {
    "T1": "洪水水体分割（Sen1Floods11）",
    "T2": "烧毁区分割（HLS Burn Scars）",
    "T3": "烧毁强度分类（Burn Intensity）",
    "T4": "滑坡检测（Landslide4Sense）",
    "T5": "多时相作物分类（US Multi-temporal Crop）",
}
TASK_DATASET_IDS = {
    "T1": "data_sen1floods11",
    "T2": "data_hls_burn_scars",
    "T3": "data_burn_intensity",
    "T4": "data_landslide4sense",
    "T5": "data_us_multicrop",
}
MODEL_NAMES = {
    "prithvi_eo_v2_300_tl": "Prithvi-EO-2.0 300M-TL",
    "clay_v1_5": "Clay v1.5",
    "anysat_base": "AnySat (base)",
    "olmoearth_v1_2_tiny": "OlmoEarth v1.2 Tiny",
    "olmoearth_v1_2_base": "OlmoEarth v1.2 Base",
}


def _git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _manifest_summary(data_root: Path) -> dict[str, list[dict[str, Any]]]:
    """Per task: manifest file name plus sample counts per split."""
    result: dict[str, list[dict[str, Any]]] = {}
    root = data_root / "manifests"
    if not root.exists():
        return result
    for path in sorted(path for path in root.glob("*/*.jsonl") if is_manifest_candidate(path)):
        counts: dict[str, int] = defaultdict(int)
        task_id = path.parent.name
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    counts[json.loads(line)["split"]] += 1
        result.setdefault(task_id, []).append(
            {"file": path.name, "sha256_prefix": path.stem[:16], "counts": dict(counts)}
        )
    return result


def manifest_summary(data_root: Path) -> dict[str, list[dict[str, Any]]]:
    """Public wrapper: the portal's task pages show the same manifest facts."""
    return _manifest_summary(data_root)


EVAL_SPLITS = {
    "T1": "test",
    "T2": "official_validation",
    "T3": "test",
    "T4": "test",
    "T5": "official_validation",
}


def _split_overlap(data_root: Path, task_id: str) -> dict[str, int] | None:
    """How many evaluation groups also occur in the training split.

    A shared group id means the same scene/tile/event contributes to training
    and evaluation, so the score cannot support an "unseen geography" claim.
    """
    root = data_root / "manifests" / task_id
    if not root.is_dir():
        return None
    paths = sorted(path for path in root.glob("*.jsonl") if is_manifest_candidate(path))
    if not paths:
        return None
    eval_split = EVAL_SPLITS.get(task_id)
    if eval_split is None:
        return None
    train_groups: set[str] = set()
    eval_groups: set[str] = set()
    train_images: set[str] = set()
    eval_images: set[str] = set()
    with paths[0].open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") == "train":
                train_groups.add(row.get("group_id", ""))
                train_images.update(row.get("image_paths") or [])
            elif row.get("split") == eval_split:
                eval_groups.add(row.get("group_id", ""))
                eval_images.update(row.get("image_paths") or [])
    return {
        "train_groups": len(train_groups),
        "eval_groups": len(eval_groups),
        "shared_groups": len(eval_groups & train_groups),
        "shared_images": len(eval_images & train_images),
    }


def _catalog(config_root: Path) -> list[dict[str, Any]]:
    path = config_root / "downloads" / "catalog.yaml"
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return list(data.get("resources", []))


def _track(record: RunRecord) -> str:
    return TRACKS.get(record.protocol_id, "?")


def _variant_key(record: RunRecord) -> tuple[str, ...]:
    return variant_key(record)


def _is_reduced(record: RunRecord) -> bool:
    return is_reduced_run(record)


def _fmt(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _confusion_metric(num_classes: int, metric_name: str = "foreground_iou"):
    """Metric callable for a confusion matrix, matching the task's headline.

    A two-class matrix carries two different headline metrics: T1/T2 report the
    foreground IoU, T4 reports the class-averaged mean IoU. Pick by the record's
    primary metric name instead of the class count, so the interval is on the
    same quantity as the main table.
    """
    if num_classes == 2 and metric_name != "mean_iou":
        return lambda cm: cm.iou(1)
    return lambda cm: multiclass_metrics(cm)["mean_iou"]


def _run_confusion(
    runs_root: Path, record: RunRecord
) -> tuple[int, list[tuple[str, list[list[int]]]]] | None:
    """Load the per-group confusion artifact a run wrote, if any."""
    for artifact in record.artifacts:
        if artifact.kind == "confusion_matrix":
            path = runs_root / record.run_id / artifact.path
            if path.is_file():
                return load_confusion(path)
    return None


def split_overlap(data_root: Path, task_id: str) -> dict[str, int] | None:
    """Public wrapper around :func:`_split_overlap` for the portal task pages."""
    return _split_overlap(data_root, task_id)


def _all_background_iou(
    runs_root: Path, records: list[RunRecord]
) -> tuple[float, float, int] | None:
    """mIoU of the constant-background predictor, from a run's confusion matrix.

    Predicting background everywhere gives class 0 IoU = background prevalence
    (TP is every background pixel, FP every foreground pixel) and IoU = 0 for
    the other classes, so the mean is prevalence / number of present classes.
    """
    for record in records:
        loaded = _run_confusion(runs_root, record)
        if loaded is None:
            continue
        num_classes, groups = loaded
        total = np.zeros((num_classes, num_classes), dtype=np.int64)
        for _, counts in groups:
            total += np.asarray(counts, dtype=np.int64)
        support = total.sum(axis=1)
        pixels = int(total.sum())
        present = int((support > 0).sum())
        if pixels == 0 or present == 0:
            continue
        prevalence = float(support[0]) / pixels
        return prevalence / present, prevalence, num_classes
    return None


def _band_position(value: float, band: list[float]) -> str:
    """Where a value sits relative to the B2 band, with the numeric range."""
    if not band:
        return "（无冻结轻量头可比）"
    low, high = min(band), max(band)
    if low <= value <= high:
        return f"落在冻结轻量头的 {low:.4f}–{high:.4f} 区间内"
    if value > high:
        return f"高于冻结轻量头区间 {low:.4f}–{high:.4f}（{value - high:+.4f}）"
    return f"低于冻结轻量头区间 {low:.4f}–{high:.4f}（{value - low:+.4f}）"


def _band_relation(value: float, band: list[float]) -> str:
    """Short, score-derived relation used by the outstanding-work section."""
    if not band:
        return "暂无可比的冻结轻量头"
    low, high = min(band), max(band)
    if low <= value <= high:
        return f"结果与轻量头同档（{low:.4f}–{high:.4f}）"
    if value > high:
        return f"结果高于轻量头区间（{low:.4f}–{high:.4f}，{value - high:+.4f}）"
    return f"结果低于轻量头区间（{low:.4f}–{high:.4f}，{value - low:+.4f}）"


def _t3_b0_note(b0_mean: float, b0_sd: float | None, b0_n: int, b2_means: list[float]) -> str:
    """Describe the T3 B0 anchor without attributing the difference to the head.

    B0 and B2 change the backbone training mode, the temporal input and the
    training recipe at the same time, so the only defensible statement is
    where B0 lands relative to the frozen-head band, not why.
    """
    spread = f"{b0_mean:.4f} ± {b0_sd:.4f}" if b0_sd is not None else f"{b0_mean:.4f}（单次）"
    position = _band_position(b0_mean, b2_means)
    return (
        "论文配置的 Prithvi B0（UPerNet 512、官方类权重、全骨干微调、"
        f"3 帧 + location 坐标）为 {spread}（n={b0_n}），{position}。"
        "但 B0 相对 B2 同时改变了骨干是否训练、时序输入（3 帧 + location vs "
        "逐日期统计）和训练配方（UPerNet、类权重、lr），多变量同时变化，"
        "不能把分差归因于任务头；它只说明该论文配方在本划分上的表现。"
    )


def _confusion_section(
    records: list[RunRecord],
    runs_root: Path,
    matrix: dict[str, Any],
    add,
    background_classes: dict[str, int | None] | None = None,
) -> None:
    """Grouped and paired bootstrap intervals from the workers' per-group matrices."""
    by_id = {record.run_id: record for record in records}
    cells = [cell for cell in matrix["cells"] if is_primary_panel(cell)]

    pooled: dict[tuple[str, str, str], tuple[int, list[np.ndarray], list[np.ndarray], str]] = {}
    cell_metric: dict[tuple[str, str], str] = {}
    representative: dict[tuple[str, str], dict[str, tuple[int, dict[str, list[list[int]]]]]] = (
        defaultdict(dict)
    )
    for cell in cells:
        key = (cell["track"], cell["model"], cell["task"])
        counts: list[np.ndarray] = []
        group_sums: dict[str, np.ndarray] = {}
        num_classes: int | None = None
        runs = sorted(
            (by_id[run_id] for run_id in cell["runs"] if run_id in by_id), key=lambda r: r.seed
        )
        metric_name: str | None = None
        for record in runs:
            primary = record.primary_metric()
            if primary is not None:
                metric_name = primary.name
            loaded = _run_confusion(runs_root, record)
            if loaded is None:
                continue
            num_classes, groups = loaded
            counts.extend(np.asarray(group_counts, dtype=np.int64) for _, group_counts in groups)
            for group_id, group_counts in groups:
                matrix = np.asarray(group_counts, dtype=np.int64)
                group_sums[group_id] = (
                    group_sums[group_id] + matrix if group_id in group_sums else matrix
                )
            representative[(cell["track"], cell["task"])].setdefault(
                cell["model"], (num_classes, dict(groups))
            )
        if counts and num_classes is not None:
            name = metric_name or ("mean_iou" if num_classes > 2 else "foreground_iou")
            pooled[key] = (num_classes, counts, list(group_sums.values()), name)
            cell_metric[(cell["track"], cell["task"])] = name

    if not pooled:
        add("（尚无 worker 写出逐组混淆矩阵；接入 T1/T5 后会在此自动出现区间。）")
        add("")
        return

    add(
        "同一地理组在多个种子下都会出现，把“组×种子”当成独立单元会低估不确定性。"
        "下表同时给出两种区间：左列沿用组×种子（把种子间差异也纳入），"
        "右列先把同一种子下相同 group 的混淆矩阵相加、再按地理组重采样（种子不作为独立样本）。"
        "两者都只覆盖评测集抽样，不包含训练种子本身的不确定性；后者见各单元的标准差。"
    )
    add("")
    add(
        "| 任务 | 轨道 | 模型 | 指标 | 点估计 | 95% 区间（组×种子） "
        "| 95% 区间（地理组，种子合并） | 单元数（组×种子 / 组） |"
    )
    add("|---|---|---|---|---|---|---|---|")
    for (track, model, task), (num_classes, counts, grouped, name) in sorted(pooled.items()):
        metric = _confusion_metric(num_classes, name)
        interval = bootstrap_confusion(counts, metric)
        grouped_interval = bootstrap_confusion(grouped, metric)
        add(
            f"| {task} | {track} | {MODEL_NAMES.get(model, model)} | {name} | "
            f"{interval.point:.4f} | [{interval.low:.4f}, {interval.high:.4f}] "
            f"| [{grouped_interval.low:.4f}, {grouped_interval.high:.4f}] "
            f"| {len(counts)} / {len(grouped)} |"
        )
    add("")

    add("#### 2.3.1 配对区间（同任务同轨道，按 group 对齐）")
    add("")
    add(
        "取每个模型该单元最小种子的那次运行，按相同 group 对齐做配对重采样，"
        "区间是“模型差”的区间，group 难度被抵消；group 集合不一致的模型对不列。"
    )
    add("")
    add("| 任务 | 轨道 | 模型差 | 差值点估计 | 95% 区间 | 共同组数 |")
    add("|---|---|---|---|---|---|")
    any_paired = False
    for (track, task), models in sorted(representative.items()):
        names = sorted(models)
        for left_index in range(len(names)):
            for right_index in range(left_index + 1, len(names)):
                left, right = names[left_index], names[right_index]
                left_classes, left_groups = models[left]
                right_classes, right_groups = models[right]
                if left_classes != right_classes:
                    continue
                shared = sorted(set(left_groups) & set(right_groups))
                if not shared:
                    continue
                counts_left = [np.asarray(left_groups[g], dtype=np.int64) for g in shared]
                counts_right = [np.asarray(right_groups[g], dtype=np.int64) for g in shared]
                interval = bootstrap_confusion_paired(
                    counts_left,
                    counts_right,
                    _confusion_metric(left_classes, cell_metric.get((track, task), "mean_iou")),
                )
                any_paired = True
                add(
                    f"| {task} | {track} | "
                    f"{MODEL_NAMES.get(left, left)} − {MODEL_NAMES.get(right, right)} | "
                    f"{interval.point:+.4f} | [{interval.low:+.4f}, {interval.high:+.4f}] | "
                    f"{len(shared)} |"
                )
    if not any_paired:
        add("| — | — | 暂无可配对的模型对 | — | — | — |")
    add("")

    add("#### 2.3.2 去掉背景类的 mIoU（同一批混淆矩阵）")
    add("")
    add(
        "主任务的 mIoU 会被背景类放大：T4 的背景占 98%，全猜背景就有 0.49。"
        "下表按各任务在 `configs/tasks` 中**声明的**背景类剔除后，给出其余类的平均 IoU。"
        "只有声明了 `background_class` 才计算——T5 的 class 0 是有效作物类别、"
        "T8 的 class 0 是忽略类，都不能当背景删除（review 2026-10-27）。"
    )
    add("")
    add("| 任务 | 轨道 | 模型 | 类别数 | 背景类 | 背景占比 | mIoU | 去背景 mIoU |")
    add("|---|---|---|---|---|---|---|---|")
    for key in sorted(pooled):
        track, model, task = key
        num_classes, counts, _grouped, _name = pooled[key]
        total = sum(
            (np.asarray(item, dtype=np.int64) for item in counts),
            start=np.zeros((num_classes, num_classes), dtype=np.int64),
        )
        matrix = ConfusionMatrix.from_counts(total)
        support = total.sum(axis=1)
        pixels = int(total.sum())
        per_class = [matrix.iou(index) for index in range(num_classes)]
        present = [index for index in range(num_classes) if not math.isnan(per_class[index])]
        miou = float(np.mean([per_class[index] for index in present])) if present else math.nan
        background = (background_classes or {}).get(task)
        if background is None or background not in present:
            label = "—" if background is None else str(background)
            add(
                f"| {task} | {track} | {MODEL_NAMES.get(model, model)} | {num_classes} | "
                f"{label} | — | {miou:.4f} | — |"
            )
            continue
        background_share = float(support[background]) / pixels if pixels else math.nan
        foreground = [per_class[index] for index in present if index != background]
        miou_no_background = float(np.mean(foreground)) if foreground else math.nan
        add(
            f"| {task} | {track} | {MODEL_NAMES.get(model, model)} | {num_classes} | "
            f"{background} | {background_share:.3f} | {miou:.4f} | {miou_no_background:.4f} |"
        )
    add("")


def _common_seed_note(matrix: dict[str, Any], add, names: dict[str, str]) -> None:
    """Flag cells whose seed counts differ inside the same (task, track).

    A six-seed mean is not directly comparable with a three-seed mean. When the
    seed sets differ, show each model's mean over the shared seeds so the
    comparison is like-for-like (review 2026-10-21).

    The numbers come from the *matrix cells*, i.e. the same variant the headline
    table shows. Reading the raw variant groups instead let the last learning
    rate win, so the table could compare a configuration that was not selected
    anywhere else (review 2026-10-22).
    """
    by_cell: dict[tuple[str, str], dict[str, dict[int, float]]] = defaultdict(dict)
    for cell in matrix["cells"]:
        if not is_primary_panel(cell):
            continue
        by_cell[(cell["task"], cell["track"])][cell["model"]] = {
            int(seed): value for seed, value in cell["values"].items()
        }

    rows: list[str] = []
    for (task_id, track), models in sorted(by_cell.items()):
        if len(models) < 2:
            continue
        seed_sets = [set(scores) for scores in models.values()]
        if len({frozenset(seeds) for seeds in seed_sets}) == 1:
            continue
        shared = sorted(set.intersection(*seed_sets))
        if len(shared) < 2:
            continue
        cells = []
        for model_id, scores in sorted(models.items()):
            values = [scores[seed] for seed in shared]
            cells.append(
                f"{names.get(model_id, model_id)} {statistics.mean(values):.4f}"
                f"（{len(scores)} 个种子中取 {len(shared)} 个）"
            )
        rows.append(
            f"| {task_id} | {track} | {','.join(map(str, shared))} | " + "；".join(cells) + " |"
        )

    if not rows:
        return
    add("#### 2.0.1 共同种子对照（种子数不一致的单元）")
    add("")
    add(
        "同任务同轨道内若各模型的种子数不同，直接比较均值会混入样本数差异。"
        "下表按共同种子重算均值，供对照；完整种子结果仍以上表为准。"
    )
    add("")
    add("| 任务 | 轨道 | 共同种子 | 各模型共同种子均值 |")
    add("|---|---|---|---|")
    for row in rows:
        add(row)
    add("")


def _t11_track_note(records: list[RunRecord], add) -> None:
    """State what differs besides the backbone in the T11 BB tracks.

    The BB table puts LIM / AnySat / Clay / OlmoEarth next to each other, but the
    runs do not hold the input constant: LIM decodes three RGB bands, AnySat
    uses its own temporal attention, and OlmoEarth-Tiny is upscaled to 224 px.
    Without this note the table reads like a pure backbone ranking (review
    2026-11-05 round 13).
    """
    tracks = {"BB1", "BBT", "BBF", "BBFL", "BBF20", "BBF50"}
    t11 = [r for r in records if r.task_id == "T11" and _track(r) in tracks]
    if not t11:
        return
    notes: list[str] = []
    lim = [r for r in t11 if r.model_id == "lim_mit_huge"]
    if any("RGB" in (r.tags.get("true_input") or "") for r in lim):
        notes.append(
            "LIM 只解码 B04/B03/B02 三个波段（其余模型为 10 波段），single 轨中 LIM "
            "偏低主要反映输入受限，不能单独归因于骨干。"
        )
    if any(r.model_id == "anysat_base" and _track(r) == "BBT" for r in t11):
        notes.append(
            "20-bin 轨中 AnySat 使用其原生时序注意力，LIM/Clay/OlmoEarth 使用统一的 "
            "LTAE2d 时序头；两者的时序融合结构不同。"
        )
    olmo = [r for r in t11 if r.model_id == "olmoearth_v1_2_tiny"]
    if olmo:
        pixels = sorted(
            {r.tags.get("encoder_input_px") for r in olmo if r.tags.get("encoder_input_px")}
        )
        size = "、".join(pixels) if pixels else "224"
        notes.append(
            f"OlmoEarth 使用 Tiny 版本，并把 128×128 输入上采样到 {size} px，"
            "与其他模型不是同一容量档。"
        )
    if any(_track(r) == "BBF" for r in t11):
        notes.append(
            "BBF 是 20-bin + LTAE2d 的全量微调（B1）轨，与冻结头（B2）的 BBT 表分开阅读，"
            "两者不能直接比较。"
        )
    if any(_track(r) == "BBFL" for r in t11):
        notes.append(
            "BBFL 是 8-epoch 全量微调的 LR 探索轨，headline BBF 仍只保留基线配方；"
            "不要把 BBFL 的验证集选模结果当成 BBF 主结果。"
        )
    if any(_track(r) == "BBF20" for r in t11):
        notes.append(
            "BBF20 是同一全量微调配方延长到 20 epoch 的预算扩展轨，必须与 8-epoch BBF "
            "分开比较；它经过 LR 筛选且 20 epoch，而 BBT 是 8 epoch、未调 LR，"
            "预算/调参投入不对等，差值不能直接归因于全量微调优于冻结。"
        )
    if not notes:
        return
    add("**T11 BB 轨的读法：** 下列单元格不是“同一输入下的骨干排名”。")
    add("")
    for note in notes:
        add(f"- {note}")
    add("")


def _t11o_embedding_note(records: list[RunRecord], add) -> None:
    """State the read-out rules for the T11O (OlmoEarth v1.3) AEF comparison."""
    tracks = {
        "BOE",
        "BOEM",
        "BOE20",
        "BOEM20",
        "BOE128",
        "BOEM128",
        "BOE12820",
        "BOEM12820",
    }
    budget_tracks = {"BA20", "BAM20", "BOE20", "BOEM20", "BOE12820", "BOEM12820"}
    t11o = [
        r
        for r in records
        if not is_superseded(r) and r.task_id in {"T11O", "T11O128"} and _track(r) in tracks
    ]
    budget = [r for r in records if not is_superseded(r) and _track(r) in budget_tracks]
    if not t11o and not budget:
        return
    add("**T11O 年度 embedding 产品对照的读法：**")
    add("")
    add(
        "- T11O 与 T11 使用同一批 PASTIS-HD patch、标签和 Fold 划分（test 496 / "
        "validation 482），sample_id 一一对应；比较的是**年度 embedding 产品**"
        "（AEF 2019 vs OlmoEarth v1.3 2019），不是骨干排名。"
    )
    add(
        "- OlmoEarth 的 64 维是 128 维 Matryoshka 的前 64 维；128 维已单独成 cell"
        "（BOE128/BOEM128），不与 64 维混排。"
    )
    add(
        "- 两个产品都用固定第 8 轮、不做 validation 选模；UPerNet/MLP 头、学习率和"
        "预处理（sign(x)*(x/127.5)^2，NODATA 置零、标签全范围参与）一致。"
    )
    add(
        "- OlmoEarth 对齐使用最近像元中心（Zarr 角点原点 + floor 索引）；2026-11-07 "
        "修复了旧提取器在 1,087/2,433 个 patch 上的 1 列系统性偏移，旧结果已作废并重跑。"
    )
    add("- T11O 不并入 Prithvi-suite D1，也不与 T11 的 BBF/BBT 全量微调混排。")
    if any(_track(r) in {"BOE20", "BOEM20"} for r in budget):
        add(
            "- BOE20/BOEM20 是 **20 epoch** 的预算敏感性诊断（种子见运行表），"
            "只与同产品 8 epoch 的同 seed 数字比较；不是 headline，也不改变 AEF "
            "对照的 8-epoch 口径。"
        )
    if any(_track(r) in {"BA20", "BAM20"} for r in budget):
        add(
            "- BA20/BAM20 是 AEF 的同款 **20 epoch** 诊断（种子见运行表），与 "
            "BOE20/BOEM20 配对；用来把“产品差距”和“预算差距”分开，不进矩阵，"
            "也不替换 8-epoch 的 BA/BAM。"
        )
    if any(_track(r) in {"BOE128", "BOEM128"} for r in t11o):
        add(
            "- T11O128 是同一产品的完整 128 维输入（64 维是其 Matryoshka 前缀），"
            "单独成 cell，与 64 维并列；两者差异只表示输入维度不同，不是模型差异。"
        )
    if any(_track(r) in {"BOE12820", "BOEM12820"} for r in budget):
        add(
            "- BOE12820/BOEM12820 是 128 维上的 20 epoch 诊断（种子见运行表），"
            "用于看维度与预算两条轴的相对幅度；同样不进矩阵。"
        )
    add("")


# Tags are written once; a wording fix must not rewrite a run.json by hand, so
# runs started before the fix keep the old text and the report states the
# correction next to them (review 2026-10-29: the first iSAID Prithvi run still
# says "zero-filled" for the unobserved NIR/SWIR bands).
LEGACY_TAG_NOTES = {
    "prithvi_eo_v2_300_tl-T9-upernet_frozen-train-17": (
        '`tags.missing_bands` 仍写 "zero-filled"。正确读法是：桥接进 6 波段后，未观测的 '
        "NIR/SWIR 在**标准化空间**里为 0，即该波段的训练均值，不是反射率为 0；"
        "措辞自 `8f5df4f` 起更正，本 run 21:43 启动，早于该提交。"
    ),
}


def legacy_tag_notes(records) -> list[tuple[str, str]]:
    """Static corrections for tags that cannot be rewritten in a run record."""
    return [(r.run_id, LEGACY_TAG_NOTES[r.run_id]) for r in records if r.run_id in LEGACY_TAG_NOTES]


DETECTION_METRICS = (
    ("map", "AP"),
    ("map_50", "AP50"),
    ("map_75", "AP75"),
    ("recall_small", "召回 S"),
    ("recall_medium", "召回 M"),
    ("recall_large", "召回 L"),
)


def _metric_value(record: RunRecord, name: str) -> float | None:
    for metric in record.metrics:
        if metric.name == name and metric.class_name is None:
            return metric.value
    return None


def _detection_section(formal: list[RunRecord], add, model_names: dict[str, str]) -> None:
    """T10 mAP cannot share a table with IoU, and must not be averaged into D1.

    The segmentation table reports one IoU per run, so a detection cell would
    silently look like a segmentation cell. This section keeps the detection
    numbers separate, reports AP/AP50/AP75 and the size-binned recall that the
    protocol declares, and states which classes the evaluator could score.
    """
    detection = sorted(
        (record for record in formal if record.task_id == "T10"),
        key=lambda record: (record.protocol_id, record.model_id, record.seed),
    )
    add("### 2.5 检测结果（T10，旋转框）")
    add("")
    if not detection:
        add(
            "T10 目前没有达到正式预算（25,000 optimizer steps）的运行，因此没有可报告的检测指标；"
            "smoke 与小预算运行只留在 2.2 明细里。"
        )
        add("")
        return
    add(
        "AP 口径为 COCO 101 点、IoU 0.5:0.95、37 类旋转框；测试端按整景推理后合并重叠 tile，"
        "可见面积 <0.7 的目标记 ignore。与分割的 IoU **不可直接比较**，也不并入 D1 平均；"
        "冻结与微调（B2D/B1D）分轨比较。"
    )
    add("")
    add(
        "| 轨道 | 模型 | 协议 | 种子数 | "
        + " | ".join(label for _, label in DETECTION_METRICS)
        + " | 有 GT 类数 |"
    )
    add("|---|---|---|---:|" + "---|" * len(DETECTION_METRICS) + "---|")
    cells: dict[tuple[str, str, str], list[RunRecord]] = defaultdict(list)
    for record in detection:
        cells[(_track(record), record.model_id, record.protocol_id)].append(record)
    for (track, model_id, protocol_id), runs in sorted(cells.items()):
        chosen = sorted(canonical_runs(runs), key=lambda record: record.seed)
        columns = []
        for name, _ in DETECTION_METRICS:
            values = [
                v for v in (_metric_value(record, name) for record in chosen) if v is not None
            ]
            if not values:
                columns.append("—")
            elif len(values) == 1:
                columns.append(f"{values[0]:.4f}")
            else:
                columns.append(f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}")
        classes = sorted(
            {
                str(record.tags.get("classes_with_targets", ""))
                for record in chosen
                if record.tags.get("classes_with_targets")
            }
        )
        add(
            f"| {track} {TRACK_NAMES.get(track, '')} | {model_names.get(model_id, model_id)} | "
            f"`{protocol_id}` | {len(chosen)} | "
            + " | ".join(columns)
            + f" | {'，'.join(classes) or '—'} |"
        )
    add("")
    add(
        "缺失类别必须按锁定评价器的规则报告，不能静默更换 mAP 分母：每类 AP50 以 "
        "`ap50/<类别>` 记在 `run.json` 的 `metrics` 里，GT 为零的类别不出现在其中。"
        "尺寸分档按原图 GT 多边形像素面积，边界由评价器锁定。"
    )
    add("")


def _isaid_section(formal: list[RunRecord], add, model_names: dict[str, str]) -> None:
    """Per-class iSAID IoU, with the background/foreground split stated.

    ``mean_iou`` averages every class present in the ground truth, background
    included (background scores ~0.99 because it is 97% of the pixels). Papers
    usually average the 15 foreground classes, and a report that does not say
    which one it shows invites a 20-point "our model is broken" conversation.
    """
    from .data.isaid_io import ISAID_CLASS_NAMES

    isaid = [record for record in formal if record.task_id == "T9"]
    add("### 2.6 iSAID 每类 IoU（T9，前景/背景口径）")
    add("")
    if not isaid:
        add("T9 目前没有达到正式预算的运行。")
        add("")
        return
    add(
        "T9 的 `test` split 是 **iSAID 官方 val（458 张原图）**；iSAID 官方 test 没有公开标注。"
        "主表里的 `mean_iou` 是**在 GT 中出现过的全部类别**上的宏平均，**包含背景（class 0）**；"
        "iSAID 背景占约 97% 像素、IoU≈0.99，因此含背景的数比文献常见口径高约 2–4 个点。"
        "下表同时给出前景 15 类平均，便于和公开结果对照。"
    )
    add("")
    cells: dict[tuple[str, str, str], list[RunRecord]] = defaultdict(list)
    for record in isaid:
        cells[(_track(record), record.model_id, record.protocol_id)].append(record)
    for (track, model_id, protocol_id), runs in sorted(cells.items()):
        chosen = sorted(canonical_runs(runs), key=lambda record: record.seed)
        per_class: dict[int, list[float]] = defaultdict(list)
        for record in chosen:
            for metric in record.metrics:
                if metric.name != "iou" or not metric.class_name:
                    continue
                index = int(metric.class_name.removeprefix("class_"))
                per_class[index].append(metric.value)
        if not per_class:
            continue
        means = {index: statistics.mean(values) for index, values in per_class.items()}
        foreground = [value for index, value in means.items() if index != 0]
        add(
            f"**{track} {TRACK_NAMES.get(track, '')} · {model_names.get(model_id, model_id)} · "
            f"`{protocol_id}`**（{len(chosen)} 个种子）"
        )
        add("")
        add(
            f"- 含背景宏平均：**{statistics.mean(means.values()):.4f}**；"
            f"前景 {len(foreground)} 类宏平均：**{statistics.mean(foreground):.4f}**"
        )
        add("")
        add("| 类别 | IoU | 类别 | IoU |")
        add("|---|---:|---|---:|")
        indices = sorted(means)

        def name_of(index: int) -> str:
            return ISAID_CLASS_NAMES[index] if index < len(ISAID_CLASS_NAMES) else f"class_{index}"

        half = (len(indices) + 1) // 2
        for row in range(half):
            left = indices[row]
            right = indices[row + half] if row + half < len(indices) else None
            right_cell = f"{name_of(right)} | {means[right]:.4f}" if right is not None else " | "
            add(f"| {name_of(left)} | {means[left]:.4f} | {right_cell} |")
        add("")
    add(
        "两类读数需要附注：(1) `Ground_Track_Field` 在 iSAID 掩码里有第二种颜色（占该类 GT 像素 "
        "36.7%），与 `Soccer_ball_field` 的颜色相同，因此这两类的上限被标注本身压低；"
        "(2) 冻结轨（B2U）只训练头部，与文献中**微调**主干的 mIoU 不属同一实验条件。"
    )
    add("")
    add(
        # Plain path, not a markdown link: the report is written to
        # runs_root/../reports, so a relative link would not resolve from there.
        "> 外部对照（2026-10-30 核查，详见仓库内 "
        "`docs/evaluation/iSAID与外部结果对照_2026-10-30.md`）："
        "外部 0.71 量级的数字来自 SPNet + mit-huge-mona **全量微调 200 epoch、batch 12、"
        "d4 TTA + 多尺度**；经代码核对，那份配置里的 SPNet 解码器就是 UPerNet"
        "（SPM 与可变形分支关闭、flow 对齐被注释），所以差距不在解码器，而在解冻、预算与测试增强。"
        "按本机吞吐换算，200 epoch 约 12.5 天/种子，属于需预声明的独立系列。"
    )
    add("")


def build_markdown(
    runs_root: Path,
    data_root: Path,
    config_root: Path,
    repo_root: Path,
) -> str:
    repository = RunRepository(runs_root)
    records, errors = repository.list_records()
    quarantine = runs_root.parent / "runs_quarantine"
    quarantined = (
        sorted(p.parent.name for p in quarantine.glob("*/run.json")) if quarantine.exists() else []
    )

    scored = [
        r
        for r in records
        if r.status == "completed" and r.primary_metric() is not None and not is_superseded(r)
    ]
    unscored = [r for r in records if r.primary_metric() is None and not is_superseded(r)]
    # Review 2026-10-21: a run that predates a value-changing fix must not appear
    # in the main table, the scorecard or the Pareto front as a finished result.
    stale = stale_run_ids(records, repo_root)
    excluded = excluded_run_ids(records, repo_root)
    live_scored = [r for r in scored if r.run_id not in excluded]
    # The single formal entry: everything below (headline table, scorecard,
    # few-shot curve) reads this list, so no reduced-budget run can leak into a
    # result section (review 2026-10-23).
    formal_records = formal_candidates(live_scored)
    stale_scored = [r for r in scored if r.run_id in stale]
    unknown_scored = [r for r in scored if r.run_id in excluded and r.run_id not in stale]

    groups: dict[tuple, list[RunRecord]] = defaultdict(list)
    for record in formal_records:
        metric = record.primary_metric()
        # Validation and locked test records share the metric name but not the
        # split; grouping by name alone mixed them, and hid T8's test score
        # behind the training run's validation score (review 2026-12-24 P2).
        metric_label = f"{metric.name}（{metric.split}）"
        key = (
            record.task_id,
            _track(record),
            record.model_id,
            record.protocol_id,
            metric_label,
        )
        groups[key + _variant_key(record)].append(record)
    # A stale run only costs a cell its value when the cell would have selected
    # it. Rebuild the matrix as if stale runs were allowed and keep the ones it
    # picks: an older duplicate already replaced by a live run is harmless.
    by_id = {record.run_id: record for record in records}
    matrix_all = build_matrix(
        [r for r in records if not is_superseded(r)], model_names(config_root)
    )
    canonical_stale = [
        by_id[run_id]
        for cell in matrix_all["cells"]
        for run_id in cell["runs"]
        if run_id in stale and run_id in by_id
    ]
    canonical_unknown = [
        by_id[run_id]
        for cell in matrix_all["cells"]
        for run_id in cell["runs"]
        if run_id in excluded and run_id not in stale and run_id in by_id
    ]

    lines: list[str] = []
    add = lines.append
    add("# 多光谱骨干模型评测：当前实验报告")
    add("")
    add(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}")
    add(f"- 代码版本：`{_git_commit(repo_root)}`")
    superseded = sum(1 for r in records if is_superseded(r))
    completed_live = sum(1 for r in records if r.status == "completed" and not is_superseded(r))
    failed_live = sum(1 for r in records if r.status == "failed" and not is_superseded(r))
    running_live = sum(1 for r in records if r.status == "running" and not is_superseded(r))
    add(
        f"- 账本：{len(records)} 条可解析（{len(errors)} 条解析失败），其中 "
        f"**{completed_live} 条未取代的已完成运行**可用于比较；"
        f"{superseded} 条已取代、{failed_live} 条失败、{running_live} 条运行中；"
        f"{len(quarantined)} 条已隔离"
    )
    add(
        "  “可解析记录数”不等于“可用于正式比较的实验数”：失败的探测/中断、"
        "被取代的旧版和修复前的记录都不参与结论。"
    )
    add("")

    add("## 1. 实验设置")
    add("")
    add("### 1.1 轨道")
    add("")
    add("| 轨道 | 含义 | 主干 | 头 | 训练方式 |")
    add("|---|---|---|---|---|")
    add(
        "| B0 | Prithvi 参考复现：论文协议或官方仓库配置 | Prithvi-EO-2.0 "
        "300M-TL | UPerNet（TerraTorch） | 微调 |"
    )
    add(
        "| B1 | 全量下游适配（主结果） | Prithvi / Clay / AnySat（OlmoEarth 未接入） | "
        "各自任务头（分割为轻量解码器，分类为 MLP） | 主干和头一起训练 |"
    )
    add("| B2 | 冻结表征（辅助） | 四种模型 | 统一轻量头（LiteSpatialHead 或时序头） | 只训练头 |")
    add("| B3 | 原生输入（能力上限） | 三种模型 | - | 仅完成前向探针，未训练 |")
    add("")
    add("### 1.2 任务与数据")
    add("")
    manifests = _manifest_summary(data_root)
    catalog = {entry.get("resource_id", ""): entry for entry in _catalog(config_root)}
    add("| 任务 | 数据集 | 许可 | 来源 | 样本数（按划分） |")
    add("|---|---|---|---|---|")
    for task_id in ("T1", "T2", "T3", "T4", "T5"):
        dataset_id = TASK_DATASET_IDS[task_id]
        entry = catalog.get(dataset_id, {})
        source = entry.get("source_page", "未记录")
        license_ = entry.get("license", "未记录")
        counts = manifests.get(task_id, [{}])[0].get("counts", {})
        count_text = "，".join(f"{k} {v}" for k, v in sorted(counts.items())) or "未建 manifest"
        add(
            f"| {task_id} {TASK_NAMES[task_id]} | {entry.get('display_name', dataset_id)} | "
            f"{license_} | {source} | {count_text} |"
        )
    add("")
    add(
        "T3、T4 已有 OlmoEarth Tiny/Base、Clay、Prithvi 的冻结头结果（各 3 个种子）；"
        "AnySat 因 20 GB 卡显存不足待补；全量微调（B1）尚未开始。"
        "T7 未建 manifest；T6（Sen4Map）等待新硬盘。"
    )
    add("")
    add("manifest 文件：")
    add("")
    for task_id in ("T1", "T2", "T3", "T4", "T5"):
        for item in manifests.get(task_id, []):
            add(f"- {task_id}：`{item['file']}`（前 16 位 sha256：`{item['sha256_prefix']}`）")
    add("")
    add("### 1.3 划分边界与可主张的泛化范围")
    add("")
    add("| 任务 | 训练组 | 评测组 | 评测组同时出现在训练 | 相同影像路径 |")
    add("|---|---:|---:|---:|---:|")
    for task_id in ("T1", "T2", "T3", "T4", "T5"):
        overlap = _split_overlap(data_root, task_id)
        if overlap is None:
            continue
        add(
            f"| {task_id} | {overlap['train_groups']} | {overlap['eval_groups']} "
            f"| {overlap['shared_groups']} | {overlap['shared_images']} |"
        )
    add("")
    add(
        "评测集没有与训练集共享同一影像路径，但**分组（场景/事件/瓦片）大量重合**，"
        "因此这些分数**不能用来主张“未见地理区域/事件”的泛化**；它们是同分布留出集的成绩。"
        "T1 的 Bolivia holdout 与训练集不共享分组，应作为独立的跨域证据单独评价；"
        "T2/T5 若要验证域外能力，需要另建地理或时间独立的协议。"
    )
    add("")
    add("### 1.4 模型与权重")
    add("")
    add("| 模型 | 权重来源 | 许可 | 备注 |")
    add("|---|---|---|---|")
    model_notes = {
        "prithvi_eo_v2_300_tl": "Prithvi_EO_V2_300M_TL.pt，ViT-L 300M，TL 版本",
        "clay_v1_5": "clay-v1.5.ckpt",
        "anysat_base": "AnySat.pth，base 版本",
        "olmoearth_v1_2_tiny": "v1.2 Tiny，冻结主干（encoder 约 12.5M）",
        "olmoearth_v1_2_base": "v1.2 Base，冻结主干（encoder 约 114M）",
    }
    for model_id, note in model_notes.items():
        entry = catalog.get(f"model_{model_id}", {})
        source = entry.get("source_page", "未记录")
        license_ = entry.get("license", "未记录")
        add(f"| {MODEL_NAMES[model_id]} | {source} | {license_} | {note} |")
    add("")
    add("### 1.5 训练与评测约定")
    add("")
    live_records = [record for record in records if not is_superseded(record)]
    seeds = sorted({record.seed for record in live_records})
    add(f"- 种子：{', '.join(str(seed) for seed in seeds) or '—'}（主结果）。")
    tasks_present = sorted({record.task_id for record in live_records})
    add(f"- 已跑任务：{', '.join(tasks_present) or '—'}；各任务的轨道覆盖见 2.0 矩阵。")
    reduced = sorted({record.task_id for record in live_records if _is_reduced(record)})
    if reduced:
        add(f"- 账本中存在短跑/缩减预算记录（仅诊断，不计入主表）：{', '.join(reduced)}。")
    compat = compatibility_matrix(records, model_names(config_root))
    adapted = sorted({entry["name"] for entry in compat if entry["support"] == "adapter"})
    if adapted:
        add(f"- 使用显式输入适配器的模型：{', '.join(adapted)}（适配方式见各 run 的 tags）。")
    native = sorted({entry["name"] for entry in compat if entry["support"] == "native"})
    if native:
        add(f"- 原生输入（未训练适配器）：{', '.join(native)}。")
    native_time = sorted(
        {
            record.model_id
            for record in records
            if record.tags.get("temporal_fusion", "").startswith("native")
        }
    )
    if native_time:
        add(
            f"- 原生时序融合：{', '.join(native_time)}；其余为逐日期编码 + 统一时序头，"
            "结构不同需分别说明。"
        )
    crops = {
        record.model_id: record.tags["train_crop_px"]
        for record in records
        if record.tags.get("train_crop_px")
    }
    if crops:
        add("- 训练裁剪：" + "，".join(f"{m} {c}px" for m, c in sorted(crops.items())) + "。")
    add("- 选模与评测划分逐 run 记录在 `select_split`/`eval_split`，不在此汇总。")
    add("")

    add("## 2. 结果")
    add("")
    task_metric = {
        record.task_id: record.primary_metric().name
        for record in live_records
        if record.primary_metric() is not None
    }
    if task_metric:
        # `map` is the COCO AP@[.5:.95] the detection worker writes; readers know
        # it as mAP, so the display uses that name (the stored id is unchanged).
        display = {"map": "mAP（COCO AP@[.5:.95]）"}
        add(
            "指标说明："
            + "，".join(f"{tid} 为 {display.get(m, m)}" for tid, m in sorted(task_metric.items()))
            + "。"
        )
    add(
        "均值 ± 标准差基于不同种子的运行（同一 seed 只取一次；smoke/缩减预算的短跑"
        "不会替换正式预算的结果）；只有 1 个种子时不报告标准差。"
    )
    add(
        "指标名后括号是评测 split：`test` 为锁定测试集（T8 由独立 evaluate 记录给出），"
        "`validation` 为选模验证集；不同 split 不混算，不同 host / AEF 年份也分开列行。"
    )
    add("")
    if canonical_stale or canonical_unknown:
        affected = sorted(
            {
                f"{r.task_id} {_track(r)} {MODEL_NAMES.get(r.model_id, r.model_id)}"
                f"（seed {r.seed}）"
                for r in canonical_stale
            }
        )
        unverified = sorted(
            {
                f"{r.task_id} {_track(r)} {MODEL_NAMES.get(r.model_id, r.model_id)}"
                f"（seed {r.seed}）"
                for r in canonical_unknown
            }
        )
        parts = []
        if affected:
            parts.append(
                "下列单元的当前最新记录早于改变结果的修复，已从主表、评分卡与 Pareto "
                "中剔除（明细见 3.4）：" + "；".join(affected)
            )
        if unverified:
            parts.append(
                "下列单元的当前最新记录没有记录 `git_commit`，无法验证口径，同样已剔除"
                "（明细见 3.4b）：" + "；".join(unverified)
            )
        add("> ⚠️ **本轮不能作为最终排名。** " + "。".join(parts) + "。")
        add("")
    add("")
    add(
        "| 任务 | 轨道 | 模型 | 协议 | 指标 | 头 / 预处理 "
        "| 种子数 | 均值 ± 标准差 | 各种子结果 | 备注 |"
    )
    add("|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], k[3], k[4], k[5:])):
        runs = sorted(canonical_runs(groups[key]), key=lambda r: r.seed)
        task_id, track, model_id, protocol_id, metric_name = key[:5]
        v = decode_variant_tail(key, protocol_id)
        head_id = v["head"]
        preprocessing_id = v["preprocessing"]
        lr = v["learning_rate"]
        input_px = v["input_px"]
        init = v["init"]
        label_fraction = v["label_fraction"]
        _manifest = v["manifest"]
        _checkpoint = v["checkpoint"]
        _crop = v["train_crop_px"]
        values = [r.primary_metric().value for r in runs]
        seeds = sorted({r.seed for r in runs})
        if len(values) > 1:
            spread = f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}"
        else:
            spread = f"{values[0]:.4f}（单次）"
        detail = "，".join(f"s{r.seed}={r.primary_metric().value:.4f}" for r in runs)
        notes = []
        if any(_is_reduced(r) for r in runs):
            notes.append("非官方预算")
        if lr != "-":
            notes.append(f"lr={lr}")
        if v.get("host") not in (None, "", "-"):
            notes.append(f"host={v['host']}")
        if v.get("aef_year") not in (None, "", "-"):
            notes.append(f"AEF {v['aef_year']}")
        if input_px != "-":
            notes.append(f"编码输入 {input_px}px")
        if init != "pretrained":
            notes.append(f"init={init}")
        if label_fraction != "1.0":
            notes.append(f"标注={label_fraction}")
        if any(is_superseded(r) for r in runs):
            notes.append("含已取代的旧版")
        if any(r.tags.get("panel", "primary") == "diagnostic" for r in runs):
            notes.append("诊断（不进矩阵）")
        if any(r.run_id in excluded for r in runs):
            notes.append("⚠️ 含被剔除的记录（修复前/未验证）")
        raw_runs = groups[key]
        selected_seeds = {r.seed for r in runs}
        dropped = sorted({r.seed for r in raw_runs if is_reduced_run(r)} - selected_seeds)
        if dropped:
            notes.append("已剔除短跑：" + "，".join(f"s{seed}" for seed in dropped))
        add(
            f"| {task_id} | {track} {TRACK_NAMES.get(track, '')} | "
            f"{MODEL_NAMES.get(model_id, model_id)} | "
            f"`{protocol_id}` | {metric_name} | {head_id} / {preprocessing_id} | {len(seeds)} | "
            f"{spread} | {detail} | {'；'.join(notes) or '-'} |"
        )
    add("")
    _t11_track_note(records, add)
    _t11o_embedding_note(records, add)
    live_records = [r for r in records if r.run_id not in excluded]
    matrix = build_matrix(live_records, model_names(config_root))
    if matrix.get("invalid_cells"):
        add("> ⚠️ **登记异常，以下单元已隔离（未进入矩阵、评分卡与 Pareto）：**")
        add(">")
        for cell in matrix["invalid_cells"]:
            add(
                f"> - `{cell['track']}` / `{cell['model']}` / {cell['task']}："
                f"{cell['reason']}（协议：{', '.join(cell['protocols'])}）。"
            )
        add("")
    _common_seed_note(matrix, add, model_names(config_root))
    card = scorecard(matrix, live_records, model_names(config_root))
    add("### 2.1 Backbone 评分卡（四个维度）")
    add("")
    add("分数是相对值：只在本报告内比较，加入新模型后会变化。覆盖任务数不全时，该维度只能参考。")
    add("")
    add(
        "| 模型 | D1 表征/迁移 B1（覆盖） | D1 表征/迁移 B2（覆盖） | D2 泛化/鲁棒性 "
        "| D3 使用效率（B1 耗时/显存/参数量） | D4 稳定性（sd/运行事故率） | Pareto |"
    )
    add("|---|---|---|---|---|---|---|")
    for row in card["models"]:
        d1b1 = (
            "—"
            if row["d1_b1"]["score"] is None
            else f"{row['d1_b1']['score']:.3f}（{row['d1_b1']['coverage']}）"
        )
        d1b2 = (
            "—"
            if row["d1_b2"]["score"] is None
            else f"{row['d1_b2']['score']:.3f}（{row['d1_b2']['coverage']}）"
        )
        d2 = row["d2"]
        if d2["results"]:

            def _d2_label(item: dict) -> str:
                bits = [str(item.get("track", "?")), str(item.get("task", "?"))]
                if item.get("init", "pretrained") != "pretrained":
                    bits.append(f"init={item['init']}")
                if item.get("label_fraction", "1.0") != "1.0":
                    bits.append(f"标注={item['label_fraction']}")
                return "/".join(bits)

            d2_text = "；".join(
                f"[{_d2_label(item)}] "
                + (
                    f"{item['perturbation']}：{item['perturbed']:.3f}（降 {item['drop']:.3f}，"
                    f"保持 {item['retention']:.2f}）"
                    if item["retention"] is not None
                    else f"{item['perturbation']}：{item['perturbed']:.3f}（降 {item['drop']:.3f}）"
                )
                for item in d2["results"]
            )
        else:
            d2_text = d2["note"] or "—"
        d3 = row["d3"]
        d3_text = (
            f"{d3['b1_wall_min_mean'] or '—'} 分钟，{d3['b1_peak_mem_mb'] or '—'} MB，"
            f"B1 可训练 {d3['b1_trainable_params'] or '—'} / 总 {d3['b1_total_params'] or '—'}"
            f"（B2 可训练 {d3['b2_trainable_params'] or '—'}）"
        )
        d4 = row["d4"]
        failure = f"{d4['failure_rate']:.1%}" if d4["failure_rate"] is not None else "—"
        incidents = d4.get("incident_classes") or {}
        incident_text = "，".join(
            f"{name} {count}" for name, count in sorted(incidents.items(), key=lambda kv: -kv[1])
        )
        d4_text = (
            f"sd {d4['mean_sd_b1'] if d4['mean_sd_b1'] is not None else '—'}，"
            f"运行事故率 {failure}（{d4['failed_runs']}/{d4['training_runs']}）"
            + (f"，其中 {incident_text}" if incident_text else "")
            + f"，排除 running {d4['excluded_running']} / probe {d4['excluded_probes']}"
        )
        pareto = "—" if row.get("pareto") is None else ("是" if row["pareto"] else "否")
        add(f"| {row['name']} | {d1b1} | {d1b2} | {d2_text} | {d3_text} | {d4_text} | {pareto} |")
    add("")
    add("各维度的计算方式：")
    add("")
    for dim in card["dimensions"]:
        add(f"- **{dim['id']} {dim['name']}**：{dim['measure']}")
    add("")
    add(
        "D3/D4 只列原始值，不做“最差归零”的换算；`Pareto` 表示在（D1 B1 精度，B1 训练耗时）"
        "上不被任何模型同时更准且更省。综合总分暂不提供，避免参照系随参赛模型变化。"
    )
    add(
        "D3 的耗时/显存/参数量与 D4 的标准差都取 **B1** 单元；尚无 B1 的模型"
        "（当前为 OlmoEarth）在这些列留空，不用冻结头（B2）的数值代替——"
        "两者可训练参数相差两个数量级，混用会把“只训头”读成“全量微调很便宜”。"
    )
    add("")
    add(
        "D4 的“运行事故率”是**运行层面**的统计，包含配置拦截（协议不支持）、显存探针、"
        "缓存读取故障和人工中断，不等于模型本身的训练稳定性；按类别拆分见括号。"
    )
    add("")
    compat = compatibility_matrix(records, model_names(config_root))
    if compat:
        add("### 2.1.1 输入兼容性矩阵")
        add("")
        add(
            "| 模型 | 声明传感器 | 声明波段数 | 时相 | 接收方式 | 验证状态 | 适配器参数 "
            "| 已跑轨道 | 任务 | 真实输入（`tags.true_input`） |"
        )
        add("|---|---|---|---|---|---|---|---|---|---|")
        for entry in compat:
            true_input = entry.get("true_input") or "—"
            add(
                f"| {entry['name']} | {entry['sensor']} | {len(entry['bands'])} | "
                f"{entry['time_steps']} | {entry['received']} | {entry['validated']} | "
                f"{entry['adapter_parameters'] or '—'} | {', '.join(entry['tracks']) or '—'} | "
                f"{', '.join(entry['tasks']) or '—'} | {true_input} |"
            )
        add("")
        add(
            "`传感器`/`波段数` 是任务级声明；T11 的 BB/BBF 协议在 `aef` 任务上实际解码 "
            "`aux_paths.s2_path`，以最后一列 `tags.true_input` 为准。"
            "OlmoEarth v1.3 以 64 维和 128 维两个输入预算各占一行，按“声明波段数”"
            "区分：两行模型名相同，但不是同一个实验条件。"
        )
        add("")
    fractions = sorted(
        {
            record.tags["label_fraction"]
            for record in formal_records
            if record.tags.get("label_fraction")
        }
    )
    if fractions:
        add("### 2.1.2 少标注曲线（标注量—精度）")
        add("")
        add("固定验证/测试集，按标注预算（`label_fraction`）重训；单位是切片或地块。")
        add("")
        add("| 任务 | 轨道 | 模型 | " + " | ".join(f"标注={f}" for f in fractions) + " |")
        add("|---|---|---|" + "---|" * len(fractions))
        budget_groups: dict[tuple, list[RunRecord]] = defaultdict(list)
        for record in formal_records:
            if not record.tags.get("label_fraction"):
                continue
            budget_groups[
                (
                    record.task_id,
                    _track(record),
                    record.model_id,
                    record.tags["label_fraction"],
                )
                + _variant_key(record)
            ].append(record)
        budget: dict[tuple, dict] = {}
        for key, runs in budget_groups.items():
            canonical = canonical_runs(runs)
            if not canonical:
                continue  # every run in the group was a diagnostic short run
            values = [record.primary_metric().value for record in canonical]
            candidate = {
                "mean": statistics.mean(values),
                "n": len({record.seed for record in canonical}),
                "validation": mean_validation(canonical),
            }
            panel = key[:4]
            current = budget.get(panel)
            if current is None or (candidate["validation"], candidate["n"]) > (
                current["validation"],
                current["n"],
            ):
                budget[panel] = candidate
        budget_rows = sorted({key[:3] for key in budget})
        for task, track, model in budget_rows:
            cells = []
            for fraction in fractions:
                entry = budget.get((task, track, model, fraction))
                cells.append(f"{entry['mean']:.4f}（n={entry['n']}）" if entry else "—")
            add(f"| {task} | {track} | {model} | " + " | ".join(cells) + " |")
        add("")
    holdouts = holdout_summary(formal_records)
    if holdouts:
        names = model_names(config_root)
        add("### 2.1.3 独立 holdout（同一批模型的跨地区成绩）")
        add("")
        add(
            "holdout 与主表成绩来自同一批训练好的模型（各种子共用），"
            "只统计每个种子都带有该 holdout 的单元。holdout 未参与训练和选模；"
            "样本量通常很小（例如 Bolivia 只有 15 个切片、1 个事件），区间宽，只作方向性证据。"
        )
        add("")
        add(
            "| 任务 | 轨道 | 模型 | holdout | 指标 | 种子数 | 主表均值 "
            "| holdout 均值 ± 标准差 | 差值 |"
        )
        add("|---|---|---|---|---|---|---|---|---|")
        for row in sorted(holdouts, key=lambda r: (r["task"], r["track"], r["model"], r["split"])):
            spread = f" ± {row['holdout_sd']:.4f}" if row["holdout_sd"] is not None else ""
            delta = row["holdout_mean"] - row["headline_mean"]
            add(
                f"| {row['task']} | {TRACK_NAMES.get(row['track'], row['track'])} | "
                f"{names.get(row['model'], row['model'])} | {row['split']} | {row['metric']} | "
                f"{row['n']} | {row['headline_mean']:.4f} | {row['holdout_mean']:.4f}{spread} | "
                f"{delta:+.4f} |"
            )
        add("")
    add("### 2.2 单次运行明细")
    add("")
    add(
        "短跑（smoke/缩减预算）记录保留在此表用于诊断，不参与主表、评分卡与 Pareto；"
        "只有短跑、没有正式运行的单元不会出现在主表。"
    )
    add("")
    add(
        "| run_id | 任务 | 轨道 | 模型 | 种子 | 状态 | 指标值 "
        "| 训练时长（分钟） | 峰值显存（MB） | 代码版本 | 权重哈希 |"
    )
    add("|---|---|---|---|---|---|---|---|---|---|---|")
    detail = [r for r in records if not is_superseded(r) and r.run_id not in excluded]
    for record in sorted(detail, key=lambda r: (r.task_id, _track(r), r.model_id, r.seed)):
        metric = record.primary_metric()
        wall = record.training.wall_time_seconds
        if record.run_id in TIMING_EXCLUDED:
            # The metrics stand; the timer does not (another job shared the GPU)
            wall_text = "计时排除"
        else:
            wall_text = "-" if wall is None else f"{wall / 60:.1f}"
        mem = record.training.peak_gpu_memory_mb
        mem_text = "-" if mem is None else f"{mem:.0f}"
        diagnostic_mark = (
            "（短跑/诊断）" if record.status == "completed" and is_reduced_run(record) else ""
        )
        add(
            f"| `{record.run_id}` | {record.task_id} | {_track(record)} | "
            f"{MODEL_NAMES.get(record.model_id, record.model_id)} | "
            f"{record.seed} | {record.status}{diagnostic_mark} | "
            f"{_fmt(metric.value) if metric else '无指标'} | "
            f"{wall_text} | {mem_text} | "
            f"`{record.git_commit or '未记录'}` | "
            f"`{(record.model_checkpoint_sha256 or '未记录')[:16]}` |"
        )
    add("")
    if any(record.run_id in TIMING_EXCLUDED for record in detail):
        reasons = "; ".join(
            f"`{run_id}`（{reason}）" for run_id, reason in sorted(TIMING_EXCLUDED.items())
        )
        add(
            f"> 计时排除：{reasons}。这些 run 的指标正常参与，"
            "但 `wall_time_seconds` 与同 cell 其他种子不可比，D3 与本表不使用其耗时。"
        )
        add("")

    add("### 2.2.1 分阶段成本与缓存（有记录时）")
    add("")
    phase_rows = [
        r
        for r in records
        if (r.training.phases or r.training.cache_bytes) and r.run_id not in excluded
    ]
    if phase_rows:
        add(
            "| run_id | 任务 | 轨道 | 模型 | 种子 | optimizer steps "
            "| 分阶段耗时（秒） | 缓存（GB） |"
        )
        add("|---|---|---|---|---|---|---|---|")
        for record in sorted(phase_rows, key=lambda r: (r.task_id, _track(r), r.model_id, r.seed)):
            phases = record.training.phases
            phase_text = (
                "，".join(f"{name}={value:.1f}" for name, value in sorted(phases.items())) or "—"
            )
            cache = record.training.cache_bytes
            cache_text = f"{cache / 1e9:.2f}" if cache else "—"
            add(
                f"| `{record.run_id}` | {record.task_id} | {_track(record)} | "
                f"{MODEL_NAMES.get(record.model_id, record.model_id)} | {record.seed} | "
                f"{record.training.optimizer_steps} | {phase_text} | {cache_text} |"
            )
    else:
        add("（尚无运行记录分阶段成本或缓存大小。）")
    add("")

    add("### 2.3 分组置信区间")
    add("")
    background_classes: dict[str, int | None] = {}
    try:
        background_classes = {
            spec.task_id: spec.background_class for spec in Registry(config_root).tasks()
        }
    except (FileNotFoundError, ValueError):
        background_classes = {}
    _confusion_section(records, runs_root, matrix, add, background_classes)

    _detection_section(formal_records, add, model_names(config_root))

    _isaid_section(formal_records, add, model_names(config_root))

    add("### 2.4 解释边界")
    add("")
    t3_runs = [r for r in live_scored if r.task_id == "T3"]
    trivial = _all_background_iou(runs_root, t3_runs)
    if trivial is not None:
        baseline, prevalence, classes = trivial
        t3_cells = [
            (MODEL_NAMES.get(cell["model"], cell["model"]), cell["mean"])
            for cell in matrix["cells"]
            if cell["task"] == "T3" and cell["track"] == "B2" and is_primary_panel(cell)
        ]
        cells_text = "，".join(
            f"{name} {value:.4f}（{value - baseline:+.4f}）" for name, value in t3_cells
        )
        b0_cells = [
            (cell["mean"], cell["sd"], cell["n"])
            for cell in matrix["cells"]
            if cell["task"] == "T3" and cell["track"] == "B0" and is_primary_panel(cell)
        ]
        if b0_cells:
            b0_mean, b0_sd, b0_n = b0_cells[0]
            b0_note = _t3_b0_note(b0_mean, b0_sd, b0_n, [value for _, value in t3_cells])
        else:
            b0_note = ""
        add(
            f"- **T3 的平凡解。** 全预测背景类的 mIoU = 背景占比 {prevalence:.4f} / "
            f"{classes} 类 = **{baseline:.4f}**；当前冻结结果 {cells_text}。"
            "这些模型只比平凡解高一点点，不能据此主张 T3 上的表征能力。"
            + (f" {b0_note}" if b0_note else "")
        )
    add(
        "- **轨道不同不可直接归因。** T5 的 AnySat 是 B2S（先学适配器再冻结），"
        "Clay/Prithvi 是 B2（冻结骨干只训头）；任务头结构、时序融合方式和更新次数都不同"
        "（T5 两阶段 125 轮约 17.4 万次更新，冻结头路径约 4.3 万次），"
        "分差是**方案差**，不能写成“同协议骨干领先”。"
    )
    add(
        "- **成本字段口径不全。** 部分旧运行的 `phases` 为空、`cache_bytes` 未记录；"
        "冻结头路径的计时从特征就绪开始，不含首次提取。跨模型的端到端成本倍数需要"
        "按原始日志重建，不能用 `wall_time_seconds` 直接相除。"
    )
    add(
        "- **置信区间只覆盖评测集抽样。** 两种区间都不包含训练种子本身的不确定性；"
        "跨模型比较应同时看种子标准差与共同种子对照（2.0.1）。"
    )
    add("")

    add("## 3. 异常、隔离与待办")
    add("")
    add("### 3.1 已隔离的运行（不计入结果）")
    add("")
    if quarantined:
        for name in quarantined:
            reason_file = quarantine / name / "reason.txt"
            if reason_file.is_file():
                why = reason_file.read_text(encoding="utf-8").strip()
            else:
                why = "早于全忽略 batch 修复，loss 出现 NaN，代码版本缺失"
            add(f"- `{name}`：{why}，已移入 `runs_quarantine/`。")
    else:
        add("- 无")
    add("")
    add("### 3.1b 已取代的运行（保留记录，不计入最终结论）")
    add("")
    superseded = [r for r in records if is_superseded(r)]
    for record in sorted(superseded, key=lambda r: r.run_id):
        add(f"- `{record.run_id}`：{record.tags['superseded']}")
    if not superseded:
        add("- 无")
    add("")
    add("### 3.2 无法解析的 run 记录")
    add("")
    if errors:
        for item in errors:
            add(f"- `{item['path']}`：{item['error'].splitlines()[0]}")
    else:
        add("- 无")
    add("")
    add("### 3.3 无指标的运行")
    add("")
    if unscored:
        for record in unscored:
            add(f"- `{record.run_id}`（{record.status}）：{(record.notes or '无说明')[:120]}")
    else:
        add("- 无")
    add("")
    add("### 3.4 修复前的记录（已从主表剔除，待重跑）")
    add("")
    if stale_scored:
        add(
            f"这些运行早于某个改变指标语义的修复（按代码祖先判定），数值只代表旧语义。"
            f"其中 **{len(canonical_stale)} 条仍是该单元当前最新的记录**（这些单元当前缺值），"
            f"其余 {len(stale_scored) - len(canonical_stale)} 条已被更新的有效记录取代。"
            "缺失的单元由后续 B1 队列补跑。"
        )
        add("")
        add("| run_id | 任务 | 轨道 | 模型 | 种子 | 主指标 | 代码版本 |")
        add("|---|---|---|---|---:|---|---|")
        for record in sorted(stale_scored, key=lambda r: r.run_id):
            metric = record.primary_metric()
            add(
                f"| `{record.run_id}` | {record.task_id} | {_track(record)} | "
                f"{MODEL_NAMES.get(record.model_id, record.model_id)} | {record.seed} | "
                f"{metric.name}={metric.value:.4f} | `{(record.git_commit or '-')[:8]}` |"
            )
    else:
        add("- 无")
    add("")
    add("### 3.4b 无法验证代码版本的记录（已从主表剔除）")
    add("")
    if unknown_scored:
        add(
            "这些运行没有记录 `git_commit`，无法证明它们与当前口径可比；"
            "即使主指标完整也不进入主表、评分卡与 Pareto。"
            f"共 **{len(unknown_scored)} 条**，其中 **{len(canonical_unknown)} 条**"
            "仍是该单元当前最新的记录（这些单元当前缺值）。"
        )
        add("")
        add("| run_id | 任务 | 轨道 | 模型 | 种子 | 主指标 | 状态 |")
        add("|---|---|---|---|---:|---|---|")
        for record in sorted(unknown_scored, key=lambda r: r.run_id):
            metric = record.primary_metric()
            value = f"{metric.name}={metric.value:.4f}" if metric is not None else "—"
            add(
                f"| `{record.run_id}` | {record.task_id} | {_track(record)} | "
                f"{MODEL_NAMES.get(record.model_id, record.model_id)} | {record.seed} | "
                f"{value} | {record.status} |"
            )
    else:
        add("- 无")
    add("")
    add("### 3.4c 标签措辞已更正的旧运行（数值不受影响）")
    add("")
    noted = legacy_tag_notes(records)
    if noted:
        add(
            "`run.json` 的 tag 是一次性写入的，措辞更正不回改已完成或正在跑的记录；"
            "这里给出当前的正确读法，指标与准入不受影响。"
        )
        add("")
        for run_id, note in noted:
            add(f"- `{run_id}`：{note}")
    else:
        add("- 无")
    add("")
    add("### 3.5 记录缺失")
    add("")
    no_hash = [r.run_id for r in records if not r.model_checkpoint_sha256]
    no_commit = [r.run_id for r in records if not r.git_commit]
    add(f"- 未记录权重哈希的运行：{len(no_hash)} 条（需在 worker 中补充写入）")
    add(f"- 未记录代码版本的运行：{len(no_commit)} 条（需修复 dispatch 的版本记录）")
    add("")
    add("### 3.6 尚未完成")
    add("")
    # Coverage is derived from the matrix so this section cannot drift from 2.2.
    # The hand-written version still claimed T2/T5 B1 had never run long after
    # both had finished (fixed 2026-10-28).
    b1_by_task: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for cell in matrix["cells"]:
        if cell["track"] == "B1" and is_primary_panel(cell):
            b1_by_task[cell["task"]].append((cell["model"], cell["n"]))
    if b1_by_task:
        chunks = []
        for task in sorted(b1_by_task):
            items = sorted(b1_by_task[task], key=lambda item: (-item[1], item[0]))
            chunks.append(
                f"{task} "
                + "、".join(f"{MODEL_NAMES.get(model, model)} {n}/3" for model, n in items)
            )
        add("- B1（全量微调）覆盖（声明种子 17/42/73）：" + "；".join(chunks) + "。")
    try:
        declared_tasks = {spec.task_id for spec in Registry(config_root).tasks()}
    except (FileNotFoundError, ValueError):
        declared_tasks = set()
    missing_tasks = sorted(declared_tasks - {cell["task"] for cell in matrix["cells"]})
    if missing_tasks:
        add("- 未跑的任务：" + "、".join(missing_tasks) + "（数据状态见 §1.2）。")
    native_probes = [r for r in live_records if r.protocol_id == "native_input"]
    if native_probes:
        add(f"- B3 只有前向探针（{len(native_probes)} 条），无训练结果。")
    b2s = [r for r in live_records if r.protocol_id == "frozen_adapter_two_stage"]
    b2s_done = sorted({r.seed for r in b2s if r.status == "completed"})
    b2s_running = [r for r in b2s if r.status == "running"]
    if b2s:
        note = f"- T5 两阶段（B2S）已完成 {len(b2s_done)} 个种子（{b2s_done}）"
        if b2s_running:
            note += "；进行中：" + "，".join(
                f"`{r.run_id}`（seed {r.seed}，epoch {r.training.epochs_completed}）"
                for r in b2s_running
            )
        add(note + "。")
    other_running = [r for r in live_records if r.status == "running" and r not in b2s_running]
    for record in other_running:
        add(
            f"- 进行中的运行：`{record.run_id}`（{record.task_id} "
            f"{MODEL_NAMES.get(record.model_id, record.model_id)}，"
            f"epoch {record.training.epochs_completed}）。"
        )
    t3_b0_means = [
        cell["mean"]
        for cell in matrix["cells"]
        if cell["task"] == "T3" and cell["track"] == "B0" and is_primary_panel(cell)
    ]
    t3_b2_means = [
        cell["mean"]
        for cell in matrix["cells"]
        if cell["task"] == "T3" and cell["track"] == "B2" and is_primary_panel(cell)
    ]
    t34: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for cell in matrix["cells"]:
        if cell["task"] in {"T3", "T4"} and is_primary_panel(cell):
            t34[(cell["task"], cell["track"])].append((cell["model"], cell["n"]))
    t34_text = ""
    if t34:
        chunks = []
        for task, track in sorted(t34):
            items = sorted(t34[(task, track)], key=lambda item: -item[1])
            chunks.append(
                f"{task} {track} "
                + "、".join(f"{MODEL_NAMES.get(model, model)} {n}/3" for model, n in items)
            )
        t34_text = "- T3/T4 现有单元（模型 已跑种子/声明种子）：" + "；".join(chunks) + "。"
    b0_clause = (
        "T3 另有 Prithvi B0（UPerNet 512、官方配方）参照，"
        f"{_band_relation(t3_b0_means[0], t3_b2_means)}，见 2.4。"
        if t3_b0_means
        else ""
    )
    add(
        t34_text
        + b0_clause
        + (
            f"T3 的全预测背景平凡解 mIoU 为 {trivial[0]:.4f}，"
            "两个模型仅略高于它（见 2.4），暂不能作为能力结论。"
            if trivial is not None
            else "T3 的平凡解尚未计算（缺少逐组混淆矩阵），暂不能作为能力结论。"
        )
    )
    t1_b1_stale = [
        record for record in canonical_stale if record.task_id == "T1" and _track(record) == "B1"
    ]
    if t1_b1_stale:
        add(
            f"- T1 B1 有 {len(t1_b1_stale)} 条当前记录来自修复前（stale），其单元按缺值处理："
            + "、".join(
                f"`{record.run_id}`" for record in sorted(t1_b1_stale, key=lambda r: r.run_id)
            )
            + "。"
        )
    t1_b0 = [
        cell["mean"]
        for cell in matrix["cells"]
        if cell["task"] == "T1" and cell["track"] == "B0" and is_primary_panel(cell)
    ]
    if t1_b0:
        add(
            f"- 论文对照：T1 的 B0 复现 {t1_b0[0]:.3f}，比论文 300M-TL 的 0.826 低约 "
            f"{(0.826 - t1_b0[0]) * 100:.1f} 个点；原因未确认"
            "（论文用了超参搜索和 10 个种子）。"
        )
    add("")
    return "\n".join(lines)
