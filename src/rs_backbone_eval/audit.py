"""Version-ancestry audit for run records.

A fix that changed stored metric values makes every run that predates it
incomparable with a run that includes it. Commit *time* is not enough (two
commits can share a timestamp), so the check asks git whether the fix is an
ancestor of the run's recorded commit. Records with no recorded commit are
"unknown" and never folded into a passing group.

Used by ``scripts/audit_runs.py`` (CLI) and by the report, which must not
present a cell built from pre-fix runs as a finished result.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

# Fixes that changed stored metric values, in landing order.
P0 = "ffdc6db"  # seed_everything + metric selection/aggregation
P0_TRAIN = "7377fb6"  # adapter gradient, Clay B1 unfreeze
B0_RESTORE = "ea9e8a4"  # B0 best-checkpoint restore + day-of-year
T5_GRID = "3b4460a"  # T5 head trained on the full label grid
R6_GRID = "35a972e"  # frozen-path loss on the full label grid
T4_METRIC = "ca27c4c"  # T4 primary metric: fg IoU was renamed to mean_iou
T2_ACCUM = "12844c3"  # AnySat T2: declared gradient accumulation was ignored
T1S_INPUT = "f69e703"  # T1S: Clay S1 metadata, NaN backscatter, AnySat dates
T10_GRAD = "d6f3da8"  # T10: gradient cap on the epoch-tail step (training numerics)
T10_ROI_ORDER = "4b8b197"  # T10: RoI features were permuted by FPN level (mAP 0)
T10_DETECTOR = "0a9993a"  # T10: anchor row order, NMS score indexing, RoI levels
T9_PADDING = "0e88549"  # T9: padding counted as background instead of ignore
T10_RPN_NMS = "e6de76c"  # T10: RPN batch cap and rotated final NMS
T8_AEF_WINDOW = "69c5922"  # T8 R: AEF corner windows were read as x/y/w/h
T8_AEF_ORIENT = "27971b3"  # T8 R: AEF was resized from the bbox, losing chip orientation
T8_512_FILTER = "bf4d9e7"  # T8 512: filter statistics switched to the raw label window
T8_TRAIN_ORDER = "b14b06e"  # T8: arm-independent training shuffle (sample order)
T8_RESIDUAL_BASE = (
    "c8435fea1fe2d605de1d90cf1f3a04e9041f9266"  # T8 residual: strict FT-B0 base provenance
)
T8_GID5_SCORE = "f8b603c"  # T8 GID-5: five-class macro without the ignore bucket
NORM_DECISION = "a808302"  # T9/T10: declared (LIM: ImageNet) normalization, seed-independent
T11_TIME = "a948b6c"  # T11: day-offset time positions, AnySat UPerNet decoder, step counts
T11_GPU = "e115ca0"  # T11: numpy standardisation (CPU/CUDA mix), OlmoEarth decoder/input_res
T11O_SAMPLING = "2483162"  # T11O: OlmoEarth pixel-corner vs centre (1,087 patches off by 1 col)
T11P_ORDER = "1fe8a7c"  # Prithvi T11P: cold vs warm token cache changed the training order
ANYSAT_T11P_FIX = "4c117e8"  # AnySat T11P: paired head init/order, accumulation, eval autocast
ANYSAT_T11P_CACHE_FIX = (
    "7ea6209"  # AnySat T11P: budget-scoped artifacts, subset normalisation, probe heads
)
CLAY_T11P_WIDE_ACCUM = "d02ee35"  # Clay T11P: wide-head B stage stepped every four patches, not two
PRITHVI_T11P_WIDE_NORM = (
    "645a476"  # Prithvi T11P: wide-head B stage trained on raw DN, evaluated normalised
)
T11P_NCE_SELECT = "8419828"  # Prithvi/AnySat T11P: InfoNCE epoch selection maximised the loss
T11D_FUSION = "18b6ab3"  # Clay T11D fusion: teacher-support stage A, valid-sample windows
# T13 locked evaluate: Boundary IoU follows plan v3 (two-pixel band).
# Test records written before this commit used the old band definition.
T13_BOUNDARY = "74f6e77073d2016d1103f23a7cd612aaee46123b"
PRITHVI_ANYSAT_T11P_BUDGET = (
    "e4394cd"  # Prithvi/AnySat T11P: _e20 probes and raw_zscore ran 8 epochs, not the declared 20
)
# T13 full fine-tune and T11 (frozen + FT) accumulated per-micro-batch means
# before cf7dfa2; the window-scaled gradient changes their training objective.
EODINO_ACCUM = "cf7dfa2"
# f09e13f counted all-background micro-batches in the original accumulation
# window; runs before it could drop valid gradients from a partly empty window.
EODINO_ACCUM_WINDOW = "f09e13f"

UNKNOWN = "unknown"
OK = "ok"
STALE = "stale"

# Models whose worker had the T4 foreground-IoU/mean_iou rename bug. The bug
# was in the OlmoEarth task wrapper; the other workers never overwrote the
# two-class mIoU (review 2026-10-23, seventh round).
OLMOEARTH_MODELS = {"olmoearth_v1_2_tiny", "olmoearth_v1_2_base"}


T13_FUSION_PROTOCOLS = frozenset({"whu_ft_nir", "whu_ft_nir4", "whu_ft_nir_head"})


def _record_fixes(record) -> list[str]:
    """Fixes for one record. Locked test evaluates also need the Boundary IoU band fix.

    Only records that carry a test score store boundary_iou, so training records keep
    their ordinary fixes and are not flagged for a metric they never wrote.
    """
    fixes = required_fixes(
        record.task_id,
        record.model_id,
        record.training.regime,
        getattr(record, "protocol_id", None),
    )
    if (
        record.task_id == "T13"
        and getattr(record, "protocol_id", None) in T13_FUSION_PROTOCOLS
        and (getattr(record, "tags", None) or {}).get("test_evaluated") == "yes"
    ):
        fixes.append(T13_BOUNDARY)
    return fixes


def required_fixes(task: str, model: str, regime: str, protocol: str | None = None) -> list[str]:
    """Fixes whose absence makes a run's stored metrics incomparable.

    ``protocol`` narrows a fix to one variant when the shared task/model/regime
    cell also contains runs that never had the bug.
    """
    fixes = [P0, P0_TRAIN]
    if regime == "reference":
        # B0 is the Prithvi reference reproduction; it needs the checkpoint
        # restore fix on top of the training fixes.
        fixes.append(B0_RESTORE)
    if task == "T5":
        # day-of-year encoding (ea9e8a4) plus the full-label grid for the
        # per-date encoders (Prithvi/Clay).
        fixes.append(B0_RESTORE)
        if model in {"prithvi_eo_v2_300_tl", "clay_v1_5"}:
            fixes.append(T5_GRID)
    if task == "T10":
        # The epoch-tail flush used to step without the gradient cap, so a T10 run
        # from before this fix trained slightly differently. Detection only; the
        # T9/T8/baseline records are untouched by it.
        fixes.append(T10_GRAD)
        # RoI features came back grouped by FPN level, so every box was trained
        # against another box's label and every pre-fix run reported mAP ~0.
        fixes.append(T10_ROI_ORDER)
        # Anchors were generated anchor-major while the RPN flattens cell-major,
        # the class-wise NMS mixed local and global score indices, and small boxes
        # were pooled from the wrong FPN level (review 2026-11-02).
        fixes.append(T10_DETECTOR)
        # The RPN oversampled positives past the declared batch (656 of 256 in
        # the review's example) and the final NMS suppressed rotated boxes by
        # their hulls (review 2026-11-02).
        fixes.append(T10_RPN_NMS)
    if task == "T9":
        # Boundless label reads turned tile padding into background class 0, so
        # pre-fix T9 training saw ~32% of tiles with a false background band.
        fixes.append(T9_PADDING)
    if task == "T8" and protocol in {"lim_t8_r", "lim_t8_r_null_shuffle"}:
        # R1 stores windows as [row0, col0, row1, col1] but the reader treated them
        # as [x, y, w, h], so real-AEF and shuffled-AEF runs trained and were
        # scored on a transposed ground area. Zero-AEF runs feed constant zeros
        # and the image-only arms never read a window, hence the protocol scope.
        fixes.append(T8_AEF_WINDOW)
    if task == "T8" and protocol in {
        "lim_t8_finetune_cos_512",
        "lim_t8_finetune_r_512",
    }:
        # The 512 protocols originally trained on every grid chip; 27971b3
        # enabled the filter but still counted on the label10 bbox, and
        # bf4d9e7 moved the statistics to the raw label window training reads.
        # Only runs from bf4d9e7 on match the declared filter (review
        # 2026-12-10 round 4 P2).
        fixes.append(T8_512_FILTER)
    if task == "T8" and protocol in {
        "lim_t8_r",
        "lim_t8_r_gate",
        "lim_t8_r_film",
        "lim_t8_r_adaln",
        "lim_t8_r_null_shuffle",
        "lim_t8_r_e100",
        "lim_t8_finetune_r",
        "lim_t8_finetune_film",
        "lim_t8_finetune_adaln",
        "lim_t8_finetune_gate",
        "lim_t8_finetune_r_512",
        "lim_t8_gid5_ftr",
        "lim_t8_gid5_adaln",
        "lim_t8_gid5_film",
        "lim_t8_gid5_gate",
        "lim_t8_gid5_adaln_a56",
        "lim_t8_gid5_adaln_l01",
        "lim_t8_gid5_adaln_a56_l01",
        "lim_t8_gid5_adaln_a56_l12",
    }:
        # 27971b3 replaced the bbox resize with oriented corner sampling, so every
        # real/shuffled AEF run before it injected the bounding-box content (the
        # chip's row/column orientation was lost). Zero-AEF and image-only arms
        # never read an AEF pixel and stay valid.
        fixes.append(T8_AEF_ORIENT)
    if task == "T8" and protocol in {
        "lim_t8_gid5_ftb0",
        "lim_t8_gid5_ftr",
        "lim_t8_gid5_adaln",
        "lim_t8_gid5_film",
        "lim_t8_gid5_gate",
        "lim_t8_gid5_adaln_a56",
        "lim_t8_gid5_adaln_l01",
        "lim_t8_gid5_adaln_a56_l01",
        "lim_t8_gid5_adaln_a56_l12",
    }:
        # f8b603c made the GID-5 macro average score only the five foreground
        # classes. Before it the predicted-ignore bucket (snow/bareland) was a
        # sixth class with IoU 0, so every pre-fix GID-5 metric is understated
        # (for example 0.7749 vs 0.9299 on the merged 24-class baseline).
        fixes.append(T8_GID5_SCORE)
    if task == "T8" and protocol in {
        "lim_t8_frozen",
        "lim_t8_r",
        "lim_t8_r_null_zero",
        "lim_t8_r_null_shuffle",
        "lim_t8_finetune_cos",
    }:
        # b14b06e moved the training shuffle to a dedicated generator keyed by
        # (seed, epoch), so every T8 run trained before it saw a different sample
        # order than any run trained after it. Scoped to the protocols that hold
        # pre-fix runs; a post-fix seed rerun of these cells must not be averaged
        # with the pre-fix seeds (review 2026-12-09 round 6). New protocol ids
        # (variants, FT pair, e100) have no pre-fix runs and stay out of scope.
        fixes.append(T8_TRAIN_ORDER)
    if task == "T8" and protocol and str(protocol).startswith("lim_t8_residual"):
        # Residual protocols load a frozen FT-B0 checkpoint. c8435fe added the
        # base protocol/seed/manifest/audit/hash validation, so residual training
        # records from before it (including the dirty AEF64 pilot) are stale and
        # may not be presented as comparable residual results (review 2026-12-17 P1).
        fixes.append(T8_RESIDUAL_BASE)
    if task in {"T9", "T10"}:
        # Before a808302 the T9/T10 workers normalised with statistics sampled
        # per run seed (so the seeds of one cell saw different inputs) and LIM
        # did not use its ImageNet pretraining statistics. preprocessing_id
        # separates the variants, but build_matrix ranks variants rather than
        # following the declared normalization, so the old runs must be
        # excluded here (review 1b3ceae, 2026-11-03).
        fixes.append(NORM_DECISION)
    if task == "T11":
        # a948b6c replaced day-of-year with days-since-2018-09-01 in the 20-bin
        # encoders (LIM + AnySat) and moved AnySat from LiteSpatialHead to
        # UPerNetHead, so pre-fix T11 metrics are not comparable. e115ca0 fixed
        # the CPU/CUDA statistics mix and the OlmoEarth decoder/input_res.
        if model in {"lim_mit_huge", "anysat_base"}:
            fixes.append(T11_TIME)
        if model in {"anysat_base", "clay_v1_5", "olmoearth_v1_2_tiny"}:
            fixes.append(T11_GPU)
    if task in {"T11O", "T11O128"}:
        # 2483162 changed the OlmoEarth sample indexing from round() on the
        # pixel-corner affine to floor() (nearest pixel centre); 1,087/2,433
        # patches shifted one column, so every earlier metric is stale. The
        # 128-dim task uses the same extraction rule.
        fixes.append(T11O_SAMPLING)
    if task == "T11P" and model == "anysat_base":
        # The first AnySat T11P implementation initialised the head after an
        # arm-dependent teacher projector, shuffled with the global RNG and
        # evaluated without the training autocast. Every stored metric from
        # before this fix is incomparable, in both probe and B-stage regimes.
        fixes.append(ANYSAT_T11P_FIX)
        # The first implementation also keyed adapters/projectors by epoch only
        # (diagnostic runs could overwrite formal artifacts) and keyed the
        # normalisation cache by manifest only (a TRAIN_LIMIT run could supply
        # statistics to a full run). Both change the stored input path.
        fixes.append(ANYSAT_T11P_CACHE_FIX)
    if (
        task == "T11P"
        and model == "clay_v1_5"
        and protocol
        in {
            "clay_s2six_ft_last4_raw1024",
            "clay_s2six_ft_last4_raw1024_distill",
        }
    ):
        # The wide-head arms nested a two-patch chunk inside a two-chunk
        # accumulation counter, so every update used four patches (364 steps
        # per epoch instead of 728) while the run declared effective batch 2.
        # The admitted 128-d B6F/B6D pair used a different trainer and is
        # unaffected, hence the protocol scope.
        fixes.append(CLAY_T11P_WIDE_ACCUM)
    if (
        task == "T11P"
        and model == "prithvi_eo_v2_300_tl"
        and protocol
        in {
            "prithvi_t11p_ft_last4_raw1024",
            "prithvi_t11p_ft_last4_raw1024_distill",
        }
    ):
        # The wide-head trainer built its own micro-batches and skipped the
        # per-band normalisation used at evaluation time, so the head collapsed
        # to class 0 (mIoU 0.001-0.014). The admitted 128-d B6F/B6D pair feeds
        # the encoder through the shared normalised loader and is unaffected.
        fixes.append(PRITHVI_T11P_WIDE_NORM)
    if task == "T11P" and model == "prithvi_eo_v2_300_tl" and regime == "frozen_probe":
        # Prithvi probe/distill feature extraction used a shuffled DataLoader:
        # the same seed saw a different order depending on whether the token
        # cache was cold or warm. Clay's T11P probes use a different path and
        # the B-stage (full_finetune) trains from a shuffled loader by design.
        fixes.append(T11P_ORDER)
    if (
        task == "T11P"
        and model in {"prithvi_eo_v2_300_tl", "anysat_base"}
        and protocol
        and protocol.endswith("_o128_nce")
    ):
        # _loss_improved treated InfoNCE as a maximised score, so best_epoch
        # stayed 0 (NaN tags) and the published projector came from the last
        # epoch instead of the val-InfoNCE optimum. Clay's path already
        # minimised, so the protocol scope keeps its runs comparable.
        fixes.append(T11P_NCE_SELECT)
    if (
        task == "T11P"
        and model in {"prithvi_eo_v2_300_tl", "anysat_base"}
        and protocol
        and (protocol.endswith("_e20") or protocol == "prithvi_t11p_probe_raw_zscore")
    ):
        # The resolve_budget change (e4394cd) made these probes run their declared
        # 20 epochs with warmup-cosine. Earlier runs of the same protocol ran 8
        # epochs with a constant schedule, so they are not comparable.
        fixes.append(PRITHVI_ANYSAT_T11P_BUDGET)
    if model == "eodino_vitl16" and (
        (task == "T13" and regime == "full_finetune") or task == "T11"
    ):
        # cf7dfa2 replaced per-micro-batch mean CE + equal weighting with a
        # window sum scaled once by the window's valid-pixel count. T13 full
        # fine-tune (default micro 2 x accum 4) and T11 (default micro 2 x
        # accum 4, both frozen and FT) trained a different effective objective
        # before it; T8/T11P defaults had accum 1 and stay unaffected.
        fixes.append(EODINO_ACCUM)
        fixes.append(EODINO_ACCUM_WINDOW)
    if task == "T11D" and model == "clay_v1_5" and protocol and "fusion" in protocol:
        # 18b6ab3 made stage A filter on teacher support instead of task labels
        # and split accumulation over valid samples; both change the projector
        # and the head metrics, so pre-fix fusion runs are not comparable.
        fixes.append(T11D_FUSION)
    if task == "T3":
        fixes.append(B0_RESTORE)
    if task == "T4" and model in OLMOEARTH_MODELS:
        # Only the OlmoEarth worker stored the foreground IoU under the name
        # mean_iou before ca27c4c; Clay/Prithvi/AnySat always recorded the
        # two-class mIoU, so their pre-fix records remain comparable.
        fixes.append(T4_METRIC)
    if task == "T2" and model == "anysat_base":
        # Before 12844c3 a 1x2 launch stepped on every micro-batch (effective
        # batch 1); runs that did not record their launch batch cannot be told
        # apart from those, so every pre-fix AnySat T2 run is incomparable.
        fixes.append(T2_ACCUM)
    if task == "T1S":
        # No T1S run completed before f69e703; any older record fed NaN and
        # (Clay) an out-of-distribution radar wavelength into the backbone.
        fixes.append(T1S_INPUT)
    if task in {"T1", "T2", "T3"} and model == "prithvi_eo_v2_300_tl" and regime == "frozen_probe":
        fixes.append(R6_GRID)
    if task == "T3" and model == "clay_v1_5" and regime == "frozen_probe":
        fixes.append(R6_GRID)
    # De-duplicate while keeping order.
    seen: list[str] = []
    for fix in fixes:
        if fix not in seen:
            seen.append(fix)
    return seen


class Ancestry:
    """Cached ``git merge-base --is-ancestor`` lookups."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self._cache: dict[tuple[str, str], bool] = {}

    def has(self, fix: str, commit: str) -> bool:
        key = (fix, commit)
        if key not in self._cache:
            result = subprocess.run(
                ["git", "merge-base", "--is-ancestor", fix, commit],
                cwd=self.repo,
                capture_output=True,
                check=False,
            )
            if result.returncode not in (0, 1):
                raise RuntimeError(
                    f"git merge-base failed for {fix} -> {commit}: "
                    f"{result.stderr.decode(errors='replace').strip()}"
                )
            self._cache[key] = result.returncode == 0
        return self._cache[key]

    def verdict(self, commit: str | None, fixes: list[str]) -> str:
        if not commit:
            return UNKNOWN
        # ``_code_version`` appends ``-dirty`` when the tree had uncommitted
        # changes; ancestry is checked against the base commit.
        base = commit.split("-dirty", 1)[0]
        return OK if all(self.has(fix, base) for fix in fixes) else STALE


def _evaluate_train_run(record) -> str | None:
    """Source training run of a locked evaluate record, if this is one."""
    tags = getattr(record, "tags", None) or {}
    if tags.get("test_evaluated") == "yes":
        return tags.get("train_run")
    return None


def _verdict_with_source(record, by_id: dict[str, object], ancestry: Ancestry) -> str:
    """Verdict that also checks the training run behind an evaluate record.

    The two records are judged with their OWN fixes, never a merged list: the
    T13 Boundary-IoU fix only changes an evaluate record, so applying it to the
    source training commit would wrongly exclude valid old weights re-scored
    with the new metric (review 2026-12-10 P2). A missing source record is
    UNKNOWN and therefore excluded.
    """
    verdicts = [ancestry.verdict(record.git_commit, _record_fixes(record))]
    source_id = _evaluate_train_run(record)
    if source_id:
        source = by_id.get(source_id)
        if source is None:
            return UNKNOWN
        verdicts.append(ancestry.verdict(source.git_commit, _record_fixes(source)))
    if STALE in verdicts:
        return STALE
    if UNKNOWN in verdicts:
        return UNKNOWN
    return OK


def verdicts_by_run(records, repo: Path) -> dict[str, str]:
    """Per-record verdicts, including the evaluate source check.

    The report and the CLI both need the same answer; keeping the source
    resolution here stops ``scripts/audit_runs.py`` from judging only the
    evaluate record's own commit (review 2026-12-10 P2).
    """
    ancestry = Ancestry(repo)
    by_id = {record.run_id: record for record in records}
    return {record.run_id: _verdict_with_source(record, by_id, ancestry) for record in records}


def stale_run_ids(records, repo: Path) -> set[str]:
    """Run ids whose recorded commit predates a fix that changed their metric."""
    ancestry = Ancestry(repo)
    by_id = {record.run_id: record for record in records}
    stale: set[str] = set()
    for record in records:
        if _verdict_with_source(record, by_id, ancestry) == STALE:
            stale.add(record.run_id)
    return stale


def excluded_run_ids(records, repo: Path) -> set[str]:
    """Run ids that must not enter the formal results.

    Two classes are excluded: ``STALE`` (the commit predates a fix that changed
    the stored metric) and ``UNKNOWN`` (no recorded ``git_commit``, so
    comparability cannot be established). The report and the portal both use
    this set; before this, a completed record without a commit silently became
    a result (review 2026-10-22, second round). Evaluate records also inherit the
    verdict of their ``tags.train_run`` source (review 2026-12-10 P1).
    """
    ancestry = Ancestry(repo)
    by_id = {record.run_id: record for record in records}
    excluded: set[str] = set()
    for record in records:
        if _verdict_with_source(record, by_id, ancestry) != OK:
            excluded.add(record.run_id)
    return excluded
