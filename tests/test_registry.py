from pathlib import Path

from rs_backbone_eval.registry import Registry

ROOT = Path(__file__).resolve().parents[1]


def test_registry_contains_expected_matrix() -> None:
    registry = Registry(ROOT / "configs")
    tasks = registry.tasks()
    models = registry.models()
    protocols = registry.protocols()

    # sorted by the registry file names (T10/T11 before the "T1_"-prefixed
    # files because '_' sorts after '0'/'1')
    assert [task.task_id for task in tasks] == [
        "T10",
        "T11D",
        "T11O128",
        "T11O",
        "T11P",
        "T11",
        "T13",
        "T14",
        "T15",
        "T16",
        "T1",
        "T1S",
        "T2",
        "T3",
        "T4",
        "T5",
        "T6a",
        "T6b",
        "T7",
        "T8",
        "T9",
    ]
    assert {model.model_id for model in models} == {
        "aef_annual_2019",
        "aef_annual_2024",
        "anysat_base",
        "clay_v1_5",
        "eodino_vitl16",
        "olmoearth_v1_2_tiny",
        "olmoearth_v1_2_base",
        "olmoearth_v13_embedding",
        "prithvi_eo_v2_300_tl",
        "lim_mit_huge",
    }
    assert {protocol.protocol_id for protocol in protocols} == {
        "whu_b0",
        "whu_b0_lr1e4",
        "whu_b0_lr3e3",
        "whu_r",
        "whu_r_null_zero",
        "whu_r_null_shuffle",
        "whu_r_aef2025",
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
        "whu_ft_dofa_head",
        "whu_ft_nir4",
        "lim_t8_ab224_ft",
        "lim_t8_ab512_ft",
        "lim_t8_ab512_ft_e80",
        "lim_t8_finetune",
        "lim_t8_finetune_cos",
        "lim_t8_finetune_cos_rgb",
        "lim_t8_l010_b0",
        "lim_t8_l010_decoder_olmo128",
        "lim_t8_finetune_r",
        "lim_t8_finetune_film",
        "lim_t8_finetune_zero",
        "lim_t8_finetune_adaln",
        "lim_t8_finetune_gate",
        "lim_t8_finetune_film_zero",
        "lim_t8_finetune_olmo64_adaln",
        "lim_t8_finetune_olmo64_adaln_zero",
        "lim_t8_finetune_olmo64_adaln_shuffle",
        "lim_t8_finetune_olmo128_adaln",
        "lim_t8_finetune_olmo128_adaln_zero",
        "lim_t8_finetune_olmo128_adaln_shuffle",
        "lim_t8_finetune_olmo128_adaln_global",
        "lim_t8_finetune_olmo128_adaln_global_zero",
        "lim_t8_decoder_olmo128",
        "lim_t8_decoder_olmo128_zero",
        "lim_t8_decoder_olmo128_shuffle",
        "lim_t8_residual_aef64",
        "lim_t8_residual_aef64_zero",
        "lim_t8_residual_aef64_shuffle",
        "lim_t8_residual_aef64_global",
        "lim_t8_residual_aef64_global_zero",
        "lim_t8_residual_image",
        "lim_t8_finetune_cos_512",
        "lim_t8_finetune_r_512",
        "lim_t8_gid5_ftb0",
        "lim_t8_gid5_ftr",
        "lim_t8_gid5_adaln",
        "lim_t8_gid5_film",
        "lim_t8_gid5_gate",
        "lim_t8_gid5_adaln_a56",
        "lim_t8_gid5_adaln_l01",
        "lim_t8_gid5_adaln_a56_l01",
        "lim_t8_gid5_adaln_a56_l12",
        "lim_t8_gid5_frozen",
        "lim_t8_gid5_r",
        "lim_t8_gid5_r_null_zero",
        "lim_t8_frozen",
        "lim_t8_frozen_e100",
        "lim_t8_r",
        "lim_t8_r_e100",
        "lim_t8_r_null_zero_e100",
        "lim_t8_r_gate",
        "lim_t8_r_film",
        "lim_t8_r_adaln",
        "lim_t8_r_null_zero",
        "lim_t8_r_null_shuffle",
        "lim_t8_sweep_bb1e5_e20",
        "lim_t8_sweep_bb5e5_e20",
        "lim_t8_sweep_bb1e4_e20",
        "t14_b0",
        "t14_b0_wce",
        "lim_t16_frozen",
        "lim_t16_frozen_e40",
        "lim_t16_frozen_aef",
        "lim_t16_frozen_aef_zero",
        "lim_t16_frozen_aef_mlp",
        "lim_t16_frozen_aef_mlp_zero",
        "lim_t16_frozen_aef_s3",
        "lim_t16_frozen_aef_gate",
        "lim_t16_frozen_aef_residual",
        "lim_t16_frozen_aef_concat",
        "lim_t16_frozen_aef10m",
        "lim_t16_finetune",
        "lim_t16_finetune_aef",
        "lim_t16_finetune_aef_gate",
        "lim_t16_finetune_aef_residual",
        "lim_t16_finetune_aef_concat",
        "lim_t16_finetune_aef10m",
        "lim_t16_frozen_lr1e4",
        "lim_t16_frozen_lr3e3",
        "lim_t16_finetune_lr1e5",
        "lim_t16_finetune_lr1e4",
        "lim_t16_finetune_lr2e4",
        "aef_t16_only_upernet",
        "aef_t16_only_upernet_e40",
        "aef_probe_mlp",
        "aef_probe_mlp_20ep",
        "aef_probe_upernet",
        "aef_probe_upernet_20ep",
        "anysat_s2_20bin",
        "anysat_s2_single",
        "anysat_t11p_distill_o128",
        "anysat_t11p_distill_o128_mse",
        "anysat_t11p_distill_o128_nce",
        "anysat_t11p_ft_last3",
        "anysat_t11p_ft_last3_distill",
        "anysat_t11p_ft_last3_wide",
        "anysat_t11p_ft_last3_wide_distill",
        "anysat_t11p_probe_o128",
        "anysat_t11p_probe_o128_mse",
        "anysat_t11p_probe_o128_nce",
        "anysat_t11p_probe_o128_nce_e20",
        "anysat_t11p_probe_pca128",
        "anysat_t11p_probe_raw",
        "anysat_t11p_probe_s128",
        "anysat_t11p_probe_s128_e20",
        "clay_rgbn_distill_a64",
        "clay_rgbn_distill_a64_mse",
        "clay_rgbn_distill_a64_nce",
        "clay_rgbn_distill_o64_nce",
        "clay_rgbn_distill_rand64_nce",
        "clay_rgbn_distill_o64_mse",
        "clay_rgbn_distill_o128",
        "clay_rgbn_distill_o64",
        "clay_rgbn_ft_last4",
        "clay_rgbn_ft_last4_distill",
        "clay_rgbn_ft_last4_distill_e80",
        "clay_rgbn_ft_last4_distill_v1",
        "clay_rgbn_ft_last4_raw1024",
        "clay_rgbn_ft_last4_e80",
        "clay_rgbn_ft_last4_v1",
        "clay_rgbn_ft_last8",
        "clay_rgbn_ft_last8_distill",
        "clay_rgbn_fusion_o128_fit",
        "clay_rgbn_fusion_rand_o128",
        "clay_rgbn_fusion_raw",
        "clay_rgbn_fusion_teacher_o128",
        "clay_rgbn_probe_a64",
        "clay_rgbn_probe_a64_mse",
        "clay_rgbn_probe_a64_nce",
        "clay_rgbn_probe_o64_nce",
        "clay_rgbn_probe_o64_nce_e20",
        "clay_rgbn_probe_o64_nce_e80",
        "clay_rgbn_probe_a64_nce_e20",
        "clay_rgbn_probe_rand64_nce",
        "clay_rgbn_probe_o64_mse",
        "clay_rgbn_probe_o128",
        "clay_rgbn_probe_o64",
        "clay_rgbn_probe_o64_e20",
        "clay_rgbn_probe_pca64",
        "clay_rgbn_probe_pca64_e20",
        "clay_rgbn_probe_raw_e20",
        "clay_rgbn_probe_raw",
        "clay_rgbn_probe_raw_zscore",
        "clay_rgbn_probe_raw_zscore_e20",
        "clay_rgbn_probe_raw_zscore_e80",
        "clay_rgbn_probe_s128",
        "clay_rgbn_probe_s64",
        "clay_rgbn_probe_s64_e20",
        "clay_rgbn_probe_s64_e80",
        "clay_rgbn_t8_a64",
        "clay_rgbn_t8_oe128",
        "clay_rgbn_t8_raw",
        "eodino_t8_msi_frozen",
        "eodino_t13_msi_frozen",
        "eodino_t11p_msi6_frozen",
        "eodino_t8_msi_ft",
        "eodino_t13_msi_ft",
        "eodino_t11p_msi6_ft",
        "eodino_t11_s2_20bin_frozen",
        "eodino_t11_s2_20bin_ft",
        "clay_s2_20bin",
        "clay_s2_single",
        "clay_s2six_distill_o128",
        "clay_s2six_distill_o128_mse",
        "clay_s2six_distill_o128_nce",
        "clay_s2six_ft_last4",
        "clay_s2six_ft_last4_distill",
        "clay_s2six_ft_last4_raw1024",
        "clay_s2six_ft_last4_raw1024_distill",
        "clay_s2six_probe_o128",
        "clay_s2six_probe_o128_mse",
        "clay_s2six_probe_o128_nce",
        "clay_s2six_probe_o128_nce_e20",
        "clay_s2six_probe_pca128",
        "clay_s2six_probe_raw",
        "clay_s2six_probe_raw_zscore",
        "clay_s2six_probe_s128",
        "clay_s2six_probe_s128_e20",
        "frozen_adapter",
        "frozen_adapter_two_stage",
        "frozen_probe",
        "full_finetune",
        "lim_s2_20bin",
        "lim_s2_20bin_finetune",
        "lim_s2_20bin_finetune_20ep_lr5e5",
        "lim_s2_20bin_finetune_lr1e5",
        "lim_s2_20bin_finetune_lr5e5",
        "lim_s2_median",
        "lim_s2_single",
        "native_input",
        "olmoearth_s2_20bin",
        "olmoearth_s2_single",
        "olmoearth_v13_probe_mlp",
        "olmoearth_v13_probe_mlp_128",
        "olmoearth_v13_probe_mlp_128_20ep",
        "olmoearth_v13_probe_mlp_20ep",
        "olmoearth_v13_probe_upernet",
        "olmoearth_v13_probe_upernet_128",
        "olmoearth_v13_probe_upernet_128_20ep",
        "olmoearth_v13_probe_upernet_20ep",
        "prithvi_paper_protocol",
        "prithvi_repo_config",
        "prithvi_t11p_distill_o128",
        "prithvi_t11p_distill_o128_mse",
        "prithvi_t11p_distill_o128_nce",
        "prithvi_t11p_ft_last4",
        "prithvi_t11p_ft_last4_distill",
        "prithvi_t11p_ft_last4_raw1024",
        "prithvi_t11p_ft_last4_raw1024_distill",
        "prithvi_t11p_probe_o128",
        "prithvi_t11p_probe_o128_mse",
        "prithvi_t11p_probe_o128_nce",
        "prithvi_t11p_probe_o128_nce_e20",
        "prithvi_t11p_probe_pca128",
        "prithvi_t11p_probe_raw",
        "prithvi_t11p_probe_raw_zscore",
        "prithvi_t11p_probe_s128",
        "prithvi_t11p_probe_s128_e20",
        "rotated_finetune",
        "rotated_frozen",
        "upernet_finetune",
        "upernet_frozen",
    }


# T9 (iSAID) is deliberately RGB-only: it is LIM's home-turf benchmark, where
# the other backbones are the away side. Every other task must carry a non-RGB
# band, so a task that quietly drops one still fails this guard.
# T10 (FAIR1M) is high-resolution aerial RGB for the same reason, so it joins
# the allow-list explicitly rather than by accident.
# T14 (SpaceNet 7) uses Planet monthly basemaps, which are visual RGB only, so
# it is RGB-only by its source data, not by omission.
RGB_ONLY_TASKS = {"T9", "T10", "T14", "T15", "T16"}


def test_all_other_tasks_use_non_rgb_bands() -> None:
    tasks = Registry(ROOT / "configs").tasks()
    rgb = {"RED", "GREEN", "BLUE"}
    offenders = [
        task.task_id
        for task in tasks
        if task.task_id not in RGB_ONLY_TASKS and not (set(task.bands) - rgb)
    ]
    assert offenders == []


def test_lr_exploration_protocols_declare_their_learning_rates() -> None:
    registry = Registry(ROOT / "configs")
    protocols = {protocol.protocol_id: protocol for protocol in registry.protocols()}
    baseline = protocols["lim_s2_20bin_finetune"]
    five = protocols["lim_s2_20bin_finetune_lr5e5"]
    one = protocols["lim_s2_20bin_finetune_lr1e5"]
    assert baseline.backbone_learning_rate is None
    assert five.learning_rate == 0.001
    assert five.backbone_learning_rate == 0.00005
    assert one.learning_rate == 0.001
    assert one.backbone_learning_rate == 0.00001
    protocol = protocols["lim_s2_20bin_finetune_20ep_lr5e5"]
    assert protocol.epochs == 20
    assert protocol.learning_rate == 0.001
    assert protocol.backbone_learning_rate == 0.00005


def test_budget_diagnostic_protocols_declare_their_panel() -> None:
    """20-epoch probes must be marked diagnostic, not primary."""
    protocols = {p.protocol_id: p for p in Registry(ROOT / "configs").protocols()}
    for name in (
        "olmoearth_v13_probe_mlp_20ep",
        "olmoearth_v13_probe_upernet_20ep",
        "olmoearth_v13_probe_mlp_128_20ep",
        "olmoearth_v13_probe_upernet_128_20ep",
        "aef_probe_mlp_20ep",
        "aef_probe_upernet_20ep",
    ):
        assert protocols[name].panel == "diagnostic"
        assert protocols[name].epochs == 20
        assert protocols[name].seeds == [17, 42, 73]
    assert protocols["olmoearth_v13_probe_upernet"].panel == "primary"


def test_every_aef_protocol_is_mapped_to_a_head() -> None:
    """Every protocol with workers: [aef] needs a PROTOCOL_HEADS entry.

    The 20ep and 128 protocols were registered without the mapping twice; the
    worker then fails at ``aef worker has no head`` and a STOP_ON_FAIL lane
    stops at its first run (review 2026-11-08).
    """
    import ast

    registry = Registry(ROOT / "configs")
    aef = {
        protocol.protocol_id
        for protocol in registry.protocols()
        if protocol.workers and "aef" in protocol.workers
    }
    source = (ROOT / "workers" / "aef" / "src" / "aef_worker" / "runner.py").read_text(
        encoding="utf-8"
    )
    mapping = None
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            getattr(target, "id", None) == "PROTOCOL_HEADS" for target in node.targets
        ):
            mapping = ast.literal_eval(node.value)
    assert mapping is not None, "PROTOCOL_HEADS assignment not found"
    assert aef == set(mapping), f"unmapped protocols: {sorted(aef - set(mapping))}"


def test_chip_size_is_constrained_to_the_declared_grids() -> None:
    """chip_size must be a declared grid edge (224 historical, 512 probe); any
    other value is a registry typo, not an experimental condition."""
    import pytest
    from pydantic import ValidationError

    from rs_backbone_eval.registry import ProtocolSpec

    def spec(**overrides):
        base = {
            "protocol_id": "probe",
            "regime": "full_finetune",
            "train_backbone": True,
            "train_head": True,
            "train_input_adapter": False,
            "seeds": [17],
        }
        return ProtocolSpec(**{**base, **overrides})

    assert spec().chip_size is None
    assert spec(chip_size=224).chip_size == 224
    assert spec(chip_size=512).chip_size == 512
    with pytest.raises(ValidationError):
        spec(chip_size=333)


def test_t8_input_bands_are_limited_to_three_or_four() -> None:
    import pytest
    from pydantic import ValidationError

    from rs_backbone_eval.registry import ProtocolSpec

    def spec(**overrides):
        base = {
            "protocol_id": "probe",
            "regime": "full_finetune",
            "train_backbone": True,
            "train_head": True,
            "train_input_adapter": False,
            "seeds": [17],
        }
        return ProtocolSpec(**{**base, **overrides})

    assert spec().input_bands is None
    assert spec(input_bands=3).input_bands == 3
    assert spec(input_bands=4).input_bands == 4
    with pytest.raises(ValidationError):
        spec(input_bands=5)


def test_t8_aef_screen_protocols_declare_size_and_levels():
    from rs_backbone_eval.registry import Registry

    registry = Registry(Path("configs"))
    by_id = {p.protocol_id: p for p in registry.protocols()}
    assert by_id["lim_t8_gid5_adaln_a56"].aef_size == 56
    assert by_id["lim_t8_gid5_adaln_a56"].aef_levels is None
    assert by_id["lim_t8_gid5_adaln_l01"].aef_size is None
    assert by_id["lim_t8_gid5_adaln_l01"].aef_levels == [0, 1]
    assert by_id["lim_t8_gid5_adaln_a56_l01"].aef_size == 56
    assert by_id["lim_t8_gid5_adaln_a56_l01"].aef_levels == [0, 1]
    assert by_id["lim_t8_gid5_adaln"].aef_size is None


def test_t8_gid5_frozen_aef_protocols() -> None:
    import pytest

    from rs_backbone_eval.registry import Registry

    by_id = {p.protocol_id: p for p in Registry(Path("configs")).protocols()}
    for name in ("lim_t8_gid5_frozen", "lim_t8_gid5_r", "lim_t8_gid5_r_null_zero"):
        p = by_id[name]
        assert p.regime == "frozen_probe"
        assert p.train_backbone is False
        assert p.train_head is True
        assert p.label_scheme == "gid5"
        assert p.epochs == 50
        assert p.learning_rate == pytest.approx(0.001)
        assert p.seeds == [17, 42, 73]
        assert p.panel == "diagnostic"
    assert by_id["lim_t8_gid5_frozen"].aef_year is None
    assert by_id["lim_t8_gid5_r"].aef_year == 2017
    assert by_id["lim_t8_gid5_r_null_zero"].aef_year == 2017


def test_t8_olmoearth_protocols_declare_source_dims_and_pool():
    from rs_backbone_eval.registry import Registry

    registry = Registry(Path("configs"))
    by_id = {p.protocol_id: p for p in registry.protocols()}
    for protocol_id, dims, pool in (
        ("lim_t8_finetune_olmo64_adaln", 64, "spatial"),
        ("lim_t8_finetune_olmo64_adaln_zero", 64, "spatial"),
        ("lim_t8_finetune_olmo64_adaln_shuffle", 64, "spatial"),
        ("lim_t8_finetune_olmo128_adaln", 128, "spatial"),
        ("lim_t8_finetune_olmo128_adaln_zero", 128, "spatial"),
        ("lim_t8_finetune_olmo128_adaln_shuffle", 128, "spatial"),
        ("lim_t8_finetune_olmo128_adaln_global", 128, "global"),
        ("lim_t8_finetune_olmo128_adaln_global_zero", 128, "global"),
    ):
        p = by_id[protocol_id]
        assert p.embedding_source == "olmoearth"
        assert p.embedding_dims == dims
        assert p.embedding_pool == pool
        assert p.aef_year == 2017
        assert p.panel == "diagnostic"
        assert p.seeds == [17, 42, 73]
    # Existing historical protocols keep their implicit AEF/64/spatial identity.
    assert by_id["lim_t8_finetune_adaln"].embedding_source is None
    assert by_id["lim_t8_finetune_adaln"].embedding_dims is None


def test_t8_decoder_protocols():
    from rs_backbone_eval.registry import Registry

    by_id = {p.protocol_id: p for p in Registry(Path("configs")).protocols()}
    for pid in (
        "lim_t8_decoder_olmo128",
        "lim_t8_decoder_olmo128_zero",
        "lim_t8_decoder_olmo128_shuffle",
    ):
        p = by_id[pid]
        assert p.regime == "full_finetune"
        assert p.train_backbone is True
        assert p.train_head is True
        assert p.embedding_source == "olmoearth"
        assert p.embedding_dims == 128
        assert p.embedding_pool == "spatial"
        assert p.aef_year == 2017
        assert p.epochs == 50
        assert p.seeds == [17, 42, 73]
        assert p.panel == "diagnostic"


def test_t8_residual_protocols():
    from rs_backbone_eval.registry import Registry

    by_id = {p.protocol_id: p for p in Registry(Path("configs")).protocols()}
    for pid in (
        "lim_t8_residual_aef64",
        "lim_t8_residual_aef64_zero",
        "lim_t8_residual_aef64_shuffle",
        "lim_t8_residual_aef64_global",
        "lim_t8_residual_aef64_global_zero",
        "lim_t8_residual_image",
    ):
        p = by_id[pid]
        assert p.regime == "frozen_probe"
        assert p.train_backbone is False
        assert p.epochs == 20
        assert p.seeds == [17]
        assert p.panel == "diagnostic"
    assert by_id["lim_t8_residual_aef64"].embedding_pool == "spatial"
    assert by_id["lim_t8_residual_aef64_global"].embedding_pool == "global"
    assert by_id["lim_t8_residual_image"].embedding_source is None


def test_t8_aef_e_group_protocol():
    from rs_backbone_eval.registry import Registry

    registry = Registry(Path("configs"))
    by_id = {p.protocol_id: p for p in registry.protocols()}
    p = by_id["lim_t8_gid5_adaln_a56_l12"]
    assert p.aef_size == 56
    assert p.aef_levels == [1, 2]


def test_eodino_t8_protocol_and_model_pairing() -> None:
    import pytest

    from rs_backbone_eval.registry import validate_model_protocol_pairing

    registry = Registry(ROOT / "configs")
    models = {spec.model_id: spec for spec in registry.models()}
    protocols = {spec.protocol_id: spec for spec in registry.protocols()}
    model = models["eodino_vitl16"]
    protocol = protocols["eodino_t8_msi_frozen"]
    assert model.worker_id == "eodino"
    assert model.checkpoint_env == "EODINO_CHECKPOINT"
    assert model.worker_command[:3] == ["uv", "run", "--project"]
    assert "workers/eodino" in model.worker_command
    assert model.protocols == [
        "eodino_t8_msi_frozen",
        "eodino_t13_msi_frozen",
        "eodino_t11p_msi6_frozen",
        "eodino_t8_msi_ft",
        "eodino_t13_msi_ft",
        "eodino_t11p_msi6_ft",
        "eodino_t11_s2_20bin_frozen",
        "eodino_t11_s2_20bin_ft",
    ]
    assert protocol.regime == "frozen_probe"
    assert protocol.train_backbone is False
    assert protocol.train_head is True
    assert protocol.panel == "diagnostic"
    assert protocol.seeds == [17]
    assert protocol.epochs == 50
    assert protocol.learning_rate == pytest.approx(0.001)
    assert protocol.workers == ["eodino"]
    assert protocol.models == ["eodino_vitl16"]
    assert protocol.tasks == ["T8"]
    validate_model_protocol_pairing(model, protocol)
    with pytest.raises(ValueError, match="configured only for protocols"):
        validate_model_protocol_pairing(model, protocols["lim_t8_gid5_frozen"])
    with pytest.raises(ValueError, match="implemented only for models"):
        validate_model_protocol_pairing(models["lim_mit_huge"], protocol)


def test_eodino_t13_protocol_contract() -> None:
    import pytest

    from rs_backbone_eval.registry import validate_model_protocol_pairing

    registry = Registry(ROOT / "configs")
    models = {spec.model_id: spec for spec in registry.models()}
    protocols = {spec.protocol_id: spec for spec in registry.protocols()}
    model = models["eodino_vitl16"]
    protocol = protocols["eodino_t13_msi_frozen"]
    assert model.protocols == [
        "eodino_t8_msi_frozen",
        "eodino_t13_msi_frozen",
        "eodino_t11p_msi6_frozen",
        "eodino_t8_msi_ft",
        "eodino_t13_msi_ft",
        "eodino_t11p_msi6_ft",
        "eodino_t11_s2_20bin_frozen",
        "eodino_t11_s2_20bin_ft",
    ]
    assert protocol.regime == "frozen_probe"
    assert protocol.train_backbone is False
    assert protocol.train_head is True
    assert protocol.panel == "diagnostic"
    assert protocol.seeds == [17]
    assert protocol.epochs == 20
    assert protocol.learning_rate == pytest.approx(0.001)
    assert protocol.lr_schedule == "warmup1-cosine"
    assert protocol.workers == ["eodino"]
    assert protocol.models == ["eodino_vitl16"]
    assert protocol.tasks == ["T13"]
    validate_model_protocol_pairing(model, protocol)
    with pytest.raises(ValueError, match="configured only for protocols"):
        validate_model_protocol_pairing(model, protocols["whu_b0"])


def test_eodino_t11p_protocol_contract() -> None:
    import pytest

    from rs_backbone_eval.registry import validate_model_protocol_pairing

    registry = Registry(ROOT / "configs")
    models = {spec.model_id: spec for spec in registry.models()}
    protocols = {spec.protocol_id: spec for spec in registry.protocols()}
    model = models["eodino_vitl16"]
    protocol = protocols["eodino_t11p_msi6_frozen"]
    assert model.protocols == [
        "eodino_t8_msi_frozen",
        "eodino_t13_msi_frozen",
        "eodino_t11p_msi6_frozen",
        "eodino_t8_msi_ft",
        "eodino_t13_msi_ft",
        "eodino_t11p_msi6_ft",
        "eodino_t11_s2_20bin_frozen",
        "eodino_t11_s2_20bin_ft",
    ]
    assert protocol.regime == "frozen_probe"
    assert protocol.train_backbone is False
    assert protocol.train_head is True
    assert protocol.panel == "diagnostic"
    assert protocol.seeds == [17]
    assert protocol.epochs == 8
    assert protocol.learning_rate == pytest.approx(0.003)
    assert protocol.lr_schedule is None
    assert protocol.workers == ["eodino"]
    assert protocol.models == ["eodino_vitl16"]
    assert protocol.tasks == ["T11P"]
    validate_model_protocol_pairing(model, protocol)
    with pytest.raises(ValueError, match="configured only for protocols"):
        validate_model_protocol_pairing(model, protocols["clay_s2six_probe_raw"])


def test_eodino_ft_protocol_contracts() -> None:
    import pytest

    from rs_backbone_eval.matrix import DIAGNOSTIC_TRACKS, PROTOCOL_TRACKS
    from rs_backbone_eval.registry import validate_model_protocol_pairing

    registry = Registry(ROOT / "configs")
    models = {spec.model_id: spec for spec in registry.models()}
    protocols = {spec.protocol_id: spec for spec in registry.protocols()}
    model = models["eodino_vitl16"]
    cases = {
        "eodino_t8_msi_ft": ("T8", 50, "warmup1-cosine", 0.001, 0.00005, "EODT8F"),
        "eodino_t13_msi_ft": ("T13", 20, "warmup1-cosine", 0.001, 0.00005, "EODW0F"),
        "eodino_t11p_msi6_ft": ("T11P", 8, None, 0.003, 0.0001, "EODB6F"),
        "eodino_t11_s2_20bin_ft": ("T11", 8, None, 0.001, 0.0001, "EODT11F"),
    }
    for protocol_id, (task, epochs, schedule, lr, backbone_lr, track) in cases.items():
        protocol = protocols[protocol_id]
        assert protocol.regime == "full_finetune"
        assert protocol.train_backbone is True
        assert protocol.train_head is True
        assert protocol.train_input_adapter is False
        assert protocol.panel == "diagnostic"
        assert protocol.seeds == [17]
        assert protocol.epochs == epochs
        assert protocol.lr_schedule == schedule
        assert protocol.learning_rate == pytest.approx(lr)
        assert protocol.backbone_learning_rate == pytest.approx(backbone_lr)
        assert protocol.workers == ["eodino"]
        assert protocol.models == ["eodino_vitl16"]
        assert protocol.tasks == [task]
        validate_model_protocol_pairing(model, protocol)
        assert PROTOCOL_TRACKS[protocol_id] == track
        assert track in DIAGNOSTIC_TRACKS


def test_eodino_t11_s2_20bin_protocol_contracts() -> None:
    from rs_backbone_eval.matrix import DIAGNOSTIC_TRACKS, PROTOCOL_TRACKS
    from rs_backbone_eval.registry import validate_model_protocol_pairing

    registry = Registry(ROOT / "configs")
    models = {spec.model_id: spec for spec in registry.models()}
    protocols = {spec.protocol_id: spec for spec in registry.protocols()}
    model = models["eodino_vitl16"]
    frozen = protocols["eodino_t11_s2_20bin_frozen"]
    assert frozen.regime == "frozen_probe"
    assert frozen.train_backbone is False
    assert frozen.train_head is True
    assert frozen.train_input_adapter is False
    assert frozen.panel == "diagnostic"
    assert frozen.seeds == [17]
    assert frozen.epochs == 8
    assert frozen.learning_rate == 0.001
    assert frozen.lr_schedule is None
    assert frozen.workers == ["eodino"]
    assert frozen.models == ["eodino_vitl16"]
    assert frozen.tasks == ["T11"]
    validate_model_protocol_pairing(model, frozen)
    assert PROTOCOL_TRACKS["eodino_t11_s2_20bin_frozen"] == "EODT11S"
    assert "EODT11S" in DIAGNOSTIC_TRACKS
    ft = protocols["eodino_t11_s2_20bin_ft"]
    assert ft.regime == "full_finetune"
    assert ft.train_backbone is True
    assert ft.epochs == 8
    assert ft.learning_rate == 0.001
    assert ft.backbone_learning_rate == 0.0001
    assert PROTOCOL_TRACKS["eodino_t11_s2_20bin_ft"] == "EODT11F"
    assert "EODT11F" in DIAGNOSTIC_TRACKS
