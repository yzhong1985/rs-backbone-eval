"""Tests for scripts/audit_runs.py (protocol audit).

The audit must judge each run record individually and by Git ancestry, not by
commit time, and it must never fold an unknown code version into a passing
group.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from rs_backbone_eval import audit as policy

ROOT = Path(__file__).resolve().parents[1]


def load_audit():
    spec = importlib.util.spec_from_file_location("audit_runs", ROOT / "scripts" / "audit_runs.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


audit = load_audit()


def test_required_fixes_cover_b0_restore_and_temporal_paths() -> None:
    # B0 needs the checkpoint-restore fix on top of the training fixes.
    assert audit.B0_RESTORE in audit.required_fixes("T1", "prithvi_eo_v2_300_tl", "reference")
    # AnySat T5 needs the day-of-year fix (shipped with the B0 restore commit).
    assert audit.B0_RESTORE in audit.required_fixes("T5", "anysat_base", "frozen_probe")
    # Prithvi/Clay T5 additionally need the full-label grid.
    assert audit.T5_GRID in audit.required_fixes("T5", "clay_v1_5", "frozen_probe")
    # Prithvi frozen T1 needs the R6 frozen-grid fix.
    assert audit.R6_GRID in audit.required_fixes("T1", "prithvi_eo_v2_300_tl", "frozen_probe")
    # A plain finetune path needs only the training fixes.
    assert audit.required_fixes("T1", "clay_v1_5", "full_finetune") == [audit.P0, audit.P0_TRAIN]
    assert audit.T2_ACCUM in audit.required_fixes("T2", "anysat_base", "frozen_adapter")
    assert audit.T2_ACCUM in audit.required_fixes("T2", "anysat_base", "full_finetune")
    assert audit.T2_ACCUM not in audit.required_fixes("T2", "clay_v1_5", "full_finetune")
    assert audit.T1S_INPUT in audit.required_fixes("T1S", "clay_v1_5", "frozen_probe")
    # The T10 gradient-cap fix must not mark the segmentation cells stale.
    assert audit.T10_GRAD in audit.required_fixes("T10", "lim_mit_huge", "frozen_probe")
    assert audit.T10_GRAD not in audit.required_fixes("T9", "lim_mit_huge", "frozen_probe")
    assert audit.T10_GRAD not in audit.required_fixes("T1", "clay_v1_5", "full_finetune")

    # The RoI row-order fix (mAP 0.0000) is detection-only as well.
    assert audit.T10_ROI_ORDER in audit.required_fixes("T10", "lim_mit_huge", "frozen_probe")
    assert audit.T10_ROI_ORDER not in audit.required_fixes("T9", "lim_mit_huge", "frozen_probe")
    # The normalization decision covers both RGB tasks and every model on them
    # (LIM: ImageNet; Prithvi/Clay: fixed-seed statistics), and nothing else.
    for task in ("T9", "T10"):
        assert audit.NORM_DECISION in audit.required_fixes(task, "lim_mit_huge", "frozen_probe")
    assert audit.NORM_DECISION in audit.required_fixes("T9", "prithvi_eo_v2_300_tl", "frozen_probe")
    assert audit.NORM_DECISION in audit.required_fixes("T9", "clay_v1_5", "frozen_probe")
    assert audit.NORM_DECISION not in audit.required_fixes("T8", "lim_mit_huge", "frozen_probe")
    assert audit.NORM_DECISION not in audit.required_fixes("T1", "clay_v1_5", "full_finetune")
    assert audit.T1S_INPUT not in audit.required_fixes("T1", "clay_v1_5", "frozen_probe")
    # The InfoNCE epoch-selection fix is scoped to the Prithvi/AnySat oe128 NCE
    # pair; Clay's InfoNCE path already minimised the loss.
    for model in ("prithvi_eo_v2_300_tl", "anysat_base"):
        assert policy.T11P_NCE_SELECT in audit.required_fixes(
            "T11P", model, "frozen_probe", f"{model.split('_')[0]}_t11p_probe_o128_nce"
        )
    assert policy.T11P_NCE_SELECT not in audit.required_fixes(
        "T11P", "clay_v1_5", "frozen_probe", "clay_s2six_probe_o128_nce"
    )
    assert policy.T11P_NCE_SELECT not in audit.required_fixes(
        "T11P", "prithvi_eo_v2_300_tl", "frozen_probe", "prithvi_t11p_probe_o128"
    )
    # b14b06e changed the training sample order for every T8 protocol. The
    # pre-fix cells (frozen / r / zero / shuffle / finetune_cos) must not mix
    # with a post-fix seed rerun; new protocol ids hold no pre-fix runs.
    for pre_fix_protocol in ("lim_t8_frozen", "lim_t8_r", "lim_t8_r_null_zero"):
        assert audit.T8_TRAIN_ORDER in audit.required_fixes(
            "T8", "lim_mit_huge", "frozen_probe", pre_fix_protocol
        )
    assert audit.T8_TRAIN_ORDER in audit.required_fixes(
        "T8", "lim_mit_huge", "full_finetune", "lim_t8_finetune_cos"
    )
    for new_protocol in ("lim_t8_r_gate", "lim_t8_finetune_r", "lim_t8_r_e100"):
        assert audit.T8_TRAIN_ORDER not in audit.required_fixes(
            "T8", "lim_mit_huge", "frozen_probe", new_protocol
        )

    # T8 AEF arms: the AEF window convention was fixed in 69c5922. Only the real
    # and shuffled AEF arms read a window; zero-AEF and image-only runs never do.
    for aef_protocol in ("lim_t8_r", "lim_t8_r_null_shuffle"):
        assert audit.T8_AEF_WINDOW in audit.required_fixes(
            "T8", "lim_mit_huge", "frozen_probe", aef_protocol
        )
    for plain_protocol in ("lim_t8_r_null_zero", "lim_t8_frozen", "lim_t8_finetune_cos"):
        assert audit.T8_AEF_WINDOW not in audit.required_fixes(
            "T8", "lim_mit_huge", "frozen_probe", plain_protocol
        )
    assert audit.T8_AEF_WINDOW not in audit.required_fixes("T8", "lim_mit_huge", "frozen_probe")
    assert audit.T4_METRIC in audit.required_fixes("T4", "olmoearth_v1_2_tiny", "frozen_adapter")
    assert audit.T4_METRIC in audit.required_fixes("T4", "olmoearth_v1_2_base", "frozen_probe")
    # The rename bug lived only in the OlmoEarth worker; the other T4 paths
    # recorded the two-class mIoU correctly and must not be excluded.
    for model in ("clay_v1_5", "prithvi_eo_v2_300_tl", "anysat_base"):
        assert audit.T4_METRIC not in audit.required_fixes("T4", model, "frozen_probe")


def test_verdict_is_unknown_without_a_commit() -> None:
    ancestry = audit.Ancestry(ROOT)
    assert ancestry.verdict(None, [audit.P0]) == audit.UNKNOWN
    assert ancestry.verdict("", [audit.P0]) == audit.UNKNOWN


def test_verdict_strips_dirty_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    ancestry = audit.Ancestry(ROOT)
    seen: list[str] = []

    def fake_has(fix: str, commit: str) -> bool:
        seen.append(commit)
        return True

    monkeypatch.setattr(ancestry, "has", fake_has)
    assert ancestry.verdict("abc123-def-dirty", [audit.P0]) == audit.OK
    assert seen == ["abc123-def"]


def test_verdict_is_stale_when_any_fix_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    ancestry = audit.Ancestry(ROOT)

    def fake_has(fix: str, commit: str) -> bool:
        return fix != audit.R6_GRID  # the R6 fix is not an ancestor

    monkeypatch.setattr(ancestry, "has", fake_has)
    assert ancestry.verdict("deadbeef", [audit.P0, audit.R6_GRID]) == audit.STALE


def test_ancestry_uses_git_ancestry_not_time() -> None:
    # 1445a0b and the later fixes share a commit timestamp, so a time-based
    # check would wrongly pass; ancestry must say the fixes are not ancestors.
    ancestry = audit.Ancestry(ROOT)
    assert ancestry.has(audit.P0, audit.P0) is True
    assert ancestry.has(audit.P0, "1445a0b") is False


def test_unverifiable_commit_is_excluded_from_the_formal_results(monkeypatch) -> None:
    from types import SimpleNamespace

    def fake_verdict(self, commit, fixes):
        return audit.UNKNOWN if not commit else audit.OK

    monkeypatch.setattr(audit.Ancestry, "verdict", fake_verdict)
    training = SimpleNamespace(regime="frozen_probe")
    verified = SimpleNamespace(
        run_id="with-commit",
        task_id="T1",
        model_id="clay_v1_5",
        git_commit="deadbeef",
        training=training,
    )
    unknown = SimpleNamespace(
        run_id="no-commit",
        task_id="T1",
        model_id="clay_v1_5",
        git_commit=None,
        training=training,
    )
    assert audit.excluded_run_ids([verified, unknown], ROOT) == {"no-commit"}
    # stale_run_ids stays the pre-fix list; unknown is handled separately.
    assert audit.stale_run_ids([verified, unknown], ROOT) == set()


def test_smoke_only_cell_is_not_reported_as_satisfied(tmp_path, monkeypatch, capsys) -> None:
    """A one-epoch diagnostic must not count as coverage of the formal budget.

    Review 2026-11-05 round 13: the coverage table printed "✅ 满足" for
    ``lim_mit_huge full_finetune`` although only seed-17 smoke runs existed.
    """
    import json

    run = {
        "run_id": "clay-T1-full_finetune-train-17-smoke",
        "task_id": "T1",
        "model_id": "clay_v1_5",
        "status": "completed",
        "git_commit": "deadbeef",
        "seed": 17,
        "tags": {},
        "notes": "SMOKE diagnostic",
        "training": {
            "regime": "full_finetune",
            "epochs_completed": 1,
            "optimizer_steps": 12,
            "trainable_parameters": 1000,
            "total_parameters": 2000,
        },
    }
    directory = tmp_path / run["run_id"]
    directory.mkdir()
    (directory / "run.json").write_text(json.dumps(run), encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        ["audit_runs.py", str(tmp_path), str(ROOT)],
    )
    monkeypatch.setattr(audit.Ancestry, "verdict", lambda self, commit, fixes: audit.OK)
    assert audit.main() == 0
    output = capsys.readouterr().out
    assert "仅诊断短跑" in output
    assert "✅ 满足" not in output


def test_t11o128_requires_the_sampling_fix() -> None:
    from rs_backbone_eval import audit as core_audit

    assert core_audit.T11O_SAMPLING in core_audit.required_fixes(
        "T11O128", "olmoearth_v13_embedding", "frozen_probe"
    )


def test_t11p_order_fix_only_applies_to_prithvi_frozen_probes() -> None:
    assert audit.T11P_ORDER in audit.required_fixes("T11P", "prithvi_eo_v2_300_tl", "frozen_probe")
    assert audit.T11P_ORDER not in audit.required_fixes(
        "T11P", "prithvi_eo_v2_300_tl", "full_finetune"
    )
    assert audit.T11P_ORDER not in audit.required_fixes("T11P", "clay_v1_5", "frozen_probe")


def test_anysat_t11p_fix_applies_to_both_regimes() -> None:
    for regime in ("frozen_probe", "full_finetune"):
        assert audit.ANYSAT_T11P_FIX in audit.required_fixes("T11P", "anysat_base", regime)
    assert audit.ANYSAT_T11P_CACHE_FIX in audit.required_fixes(
        "T11P", "anysat_base", "frozen_probe"
    )
    assert audit.ANYSAT_T11P_FIX not in audit.required_fixes("T11P", "clay_v1_5", "full_finetune")


def test_clay_t11p_wide_accum_fix_is_scoped_to_the_wide_protocols() -> None:
    wide = {
        "clay_s2six_ft_last4_raw1024",
        "clay_s2six_ft_last4_raw1024_distill",
    }
    for protocol in wide:
        assert audit.CLAY_T11P_WIDE_ACCUM in audit.required_fixes(
            "T11P", "clay_v1_5", "full_finetune", protocol
        )
    for protocol in ("clay_s2six_ft_last4", "clay_s2six_ft_last4_distill", None):
        assert audit.CLAY_T11P_WIDE_ACCUM not in audit.required_fixes(
            "T11P", "clay_v1_5", "full_finetune", protocol
        )
    assert audit.CLAY_T11P_WIDE_ACCUM not in audit.required_fixes(
        "T11P", "prithvi_eo_v2_300_tl", "full_finetune", "prithvi_t11p_ft_last4_raw1024"
    )


def test_excluded_run_ids_passes_the_protocol_to_required_fixes(monkeypatch) -> None:
    from types import SimpleNamespace

    seen: dict[str, list[str]] = {}

    def fake_verdict(self, commit, fixes):
        seen["fixes"] = fixes
        return audit.OK

    monkeypatch.setattr(audit.Ancestry, "verdict", fake_verdict)
    record = SimpleNamespace(
        run_id="clay-wide",
        task_id="T11P",
        model_id="clay_v1_5",
        protocol_id="clay_s2six_ft_last4_raw1024",
        git_commit="deadbeef",
        training=SimpleNamespace(regime="full_finetune"),
    )

    assert audit.excluded_run_ids([record], ROOT) == set()
    assert audit.CLAY_T11P_WIDE_ACCUM in seen["fixes"]


def test_prithvi_t11p_wide_norm_fix_is_scoped_to_the_wide_protocols() -> None:
    wide = {
        "prithvi_t11p_ft_last4_raw1024",
        "prithvi_t11p_ft_last4_raw1024_distill",
    }
    for protocol in wide:
        assert audit.PRITHVI_T11P_WIDE_NORM in audit.required_fixes(
            "T11P", "prithvi_eo_v2_300_tl", "full_finetune", protocol
        )
    for protocol in ("prithvi_t11p_ft_last4", "prithvi_t11p_ft_last4_distill", None):
        assert audit.PRITHVI_T11P_WIDE_NORM not in audit.required_fixes(
            "T11P", "prithvi_eo_v2_300_tl", "full_finetune", protocol
        )
    assert audit.PRITHVI_T11P_WIDE_NORM not in audit.required_fixes(
        "T11P", "clay_v1_5", "full_finetune", "clay_s2six_ft_last4_raw1024"
    )


def test_e20_probes_require_the_budget_fix() -> None:
    from rs_backbone_eval.audit import PRITHVI_ANYSAT_T11P_BUDGET, required_fixes

    for model in ("prithvi_eo_v2_300_tl", "anysat_base"):
        fixes = required_fixes("T11P", model, "frozen_probe", f"{model}_t11p_probe_s128_e20")
        assert PRITHVI_ANYSAT_T11P_BUDGET in fixes
    raw = required_fixes(
        "T11P", "prithvi_eo_v2_300_tl", "frozen_probe", "prithvi_t11p_probe_raw_zscore"
    )
    assert PRITHVI_ANYSAT_T11P_BUDGET in raw
    # 8-epoch protocols keep their declared budget and are not affected
    plain = required_fixes("T11P", "anysat_base", "frozen_probe", "anysat_t11p_probe_s128")
    assert PRITHVI_ANYSAT_T11P_BUDGET not in plain


def test_evaluate_record_inherits_the_training_run_verdict(monkeypatch) -> None:
    """Review 2026-12-10 P1: a current evaluate run must not launder weights
    trained before a required fix."""
    from types import SimpleNamespace

    def fake_verdict(self, commit, fixes):
        return audit.STALE if commit == "old" else audit.OK

    monkeypatch.setattr(audit.Ancestry, "verdict", fake_verdict)
    training = SimpleNamespace(regime="frozen_probe")
    old_train = SimpleNamespace(
        run_id="train-old",
        task_id="T8",
        model_id="lim_mit_huge",
        protocol_id="lim_t8_frozen",
        git_commit="old",
        training=training,
        tags={},
    )
    new_eval = SimpleNamespace(
        run_id="eval-new",
        task_id="T8",
        model_id="lim_mit_huge",
        protocol_id="lim_t8_frozen",
        git_commit="new",
        training=training,
        tags={"test_evaluated": "yes", "train_run": "train-old"},
    )
    assert audit.excluded_run_ids([old_train, new_eval], ROOT) == {"train-old", "eval-new"}
    assert audit.stale_run_ids([old_train, new_eval], ROOT) == {"train-old", "eval-new"}


def test_evaluate_record_with_a_missing_source_is_excluded(monkeypatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(audit.Ancestry, "verdict", lambda self, commit, fixes: audit.OK)
    training = SimpleNamespace(regime="frozen_probe")
    orphan = SimpleNamespace(
        run_id="eval-orphan",
        task_id="T8",
        model_id="lim_mit_huge",
        protocol_id="lim_t8_frozen",
        git_commit="new",
        training=training,
        tags={"test_evaluated": "yes", "train_run": "missing"},
    )
    assert audit.excluded_run_ids([orphan], ROOT) == {"eval-orphan"}


def test_t8_aef_orient_fix_is_scoped_to_real_and_shuffled_aef() -> None:
    real = {
        "lim_t8_r",
        "lim_t8_r_film",
        "lim_t8_r_gate",
        "lim_t8_r_adaln",
        "lim_t8_r_null_shuffle",
        "lim_t8_r_e100",
        "lim_t8_finetune_r",
        "lim_t8_finetune_film",
        "lim_t8_finetune_r_512",
    }
    for protocol in real:
        assert audit.T8_AEF_ORIENT in audit.required_fixes(
            "T8", "lim_mit_huge", "frozen_probe", protocol
        )
    for protocol in (
        "lim_t8_frozen",
        "lim_t8_finetune_cos",
        "lim_t8_r_null_zero",
        "lim_t8_finetune_zero",
    ):
        assert audit.T8_AEF_ORIENT not in audit.required_fixes(
            "T8", "lim_mit_huge", "frozen_probe", protocol
        )


def test_t8_gid5_score_fix_is_scoped_to_the_five_gid5_protocols() -> None:
    for protocol in (
        "lim_t8_gid5_ftb0",
        "lim_t8_gid5_ftr",
        "lim_t8_gid5_adaln",
        "lim_t8_gid5_film",
        "lim_t8_gid5_gate",
    ):
        assert audit.T8_GID5_SCORE in audit.required_fixes(
            "T8", "lim_mit_huge", "full_finetune", protocol
        )
    for protocol in ("lim_t8_finetune_cos", "lim_t8_r", "lim_t8_frozen"):
        assert audit.T8_GID5_SCORE not in audit.required_fixes(
            "T8", "lim_mit_huge", "full_finetune", protocol
        )


def test_evaluate_only_fix_is_not_applied_to_the_source_training_run(monkeypatch) -> None:
    """T13 Boundary IoU changes only the evaluate metric; the source training
    commit must not be judged against it (review 2026-12-10 P2)."""
    from types import SimpleNamespace

    seen: dict[str, tuple[str, ...]] = {}

    def fake_verdict(self, commit, fixes):
        seen[commit] = tuple(fixes)
        return audit.OK

    monkeypatch.setattr(audit.Ancestry, "verdict", fake_verdict)
    training = SimpleNamespace(regime="full_finetune")
    train = SimpleNamespace(
        run_id="train-old",
        task_id="T13",
        model_id="lim_mit_huge",
        protocol_id="whu_ft_nir",
        git_commit="old",
        training=training,
        tags={},
    )
    evaluate = SimpleNamespace(
        run_id="eval-new",
        task_id="T13",
        model_id="lim_mit_huge",
        protocol_id="whu_ft_nir",
        git_commit="new",
        training=training,
        tags={"test_evaluated": "yes", "train_run": "train-old"},
    )
    audit.verdicts_by_run([train, evaluate], ROOT)
    assert audit.T13_BOUNDARY not in seen["old"]
    assert audit.T13_BOUNDARY in seen["new"]


def test_t8_512_filter_fix_is_scoped_to_the_512_protocols() -> None:
    for protocol in ("lim_t8_finetune_cos_512", "lim_t8_finetune_r_512"):
        assert audit.T8_512_FILTER in audit.required_fixes(
            "T8", "lim_mit_huge", "full_finetune", protocol
        )
    # Protocols outside both the filter and orientation scopes prove the
    # branch itself.
    for protocol in ("lim_t8_frozen", "lim_t8_finetune_cos"):
        assert audit.T8_512_FILTER not in audit.required_fixes(
            "T8", "lim_mit_huge", "frozen_probe", protocol
        )


def test_512_filter_boundary_is_bf4d9e7() -> None:
    """27971b3 enabled the filter with bbox statistics; only bf4d9e7 uses the
    raw label window, so a 27971b3 512 run must be stale (round 4 P2)."""
    fixes = audit.required_fixes("T8", "lim_mit_huge", "full_finetune", "lim_t8_finetune_cos_512")
    ancestry = audit.Ancestry(ROOT)
    assert ancestry.verdict("27971b3", fixes) == audit.STALE
    assert ancestry.verdict("bf4d9e7", fixes) == audit.OK


def test_eodino_accumulation_fix_scope() -> None:
    from rs_backbone_eval import audit as core_audit

    assert core_audit.EODINO_ACCUM in core_audit.required_fixes(
        "T13", "eodino_vitl16", "full_finetune", "eodino_t13_msi_ft"
    )
    assert core_audit.EODINO_ACCUM_WINDOW in core_audit.required_fixes(
        "T13", "eodino_vitl16", "full_finetune", "eodino_t13_msi_ft"
    )
    assert core_audit.EODINO_ACCUM_WINDOW in core_audit.required_fixes(
        "T11", "eodino_vitl16", "frozen_probe", "eodino_t11_s2_20bin_frozen"
    )
    assert core_audit.EODINO_ACCUM_WINDOW not in core_audit.required_fixes(
        "T13", "eodino_vitl16", "frozen_probe", "eodino_t13_msi_frozen"
    )
    assert core_audit.EODINO_ACCUM not in core_audit.required_fixes(
        "T13", "eodino_vitl16", "frozen_probe", "eodino_t13_msi_frozen"
    )
    for protocol in ("eodino_t11_s2_20bin_frozen", "eodino_t11_s2_20bin_ft"):
        assert core_audit.EODINO_ACCUM in core_audit.required_fixes(
            "T11", "eodino_vitl16", "frozen_probe", protocol
        )
    assert core_audit.EODINO_ACCUM not in core_audit.required_fixes(
        "T11P", "eodino_vitl16", "full_finetune", "eodino_t11p_msi6_ft"
    )
    assert core_audit.EODINO_ACCUM not in core_audit.required_fixes(
        "T8", "eodino_vitl16", "full_finetune", "eodino_t8_msi_ft"
    )
