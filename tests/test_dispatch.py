import json
import sys
from pathlib import Path

import pytest

from rs_backbone_eval.contracts import WorkerRequest
from rs_backbone_eval.data.manifest import staging_manifest_path, write_manifest
from rs_backbone_eval.dispatch import (
    DispatchError,
    dispatch,
    latest_manifest,
    plan_dispatch,
    write_request,
)
from rs_backbone_eval.paths import RuntimePaths

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def paths(tmp_path: Path, make_row) -> RuntimePaths:
    """External roots plus a real T3 manifest and the repo config root."""
    (tmp_path / "runs").mkdir()
    write_manifest(
        tmp_path / "manifests" / "T3" / "abc.jsonl", [make_row("one", "fire-a", "train")]
    )
    write_manifest(
        tmp_path / "manifests" / "T1" / "def.jsonl",
        [make_row("one", "fire-a", "train", task_id="T1")],
    )
    write_manifest(
        tmp_path / "manifests" / "T5" / "ghi.jsonl",
        [make_row("one", "fire-a", "train", task_id="T5")],
    )
    write_manifest(
        tmp_path / "manifests" / "T9" / "jkl.jsonl",
        [make_row("one", "scene-a", "train", task_id="T9")],
    )
    write_manifest(
        tmp_path / "manifests" / "T10" / "mno.jsonl",
        [make_row("one", "scene-a", "train", task_id="T10")],
    )
    return RuntimePaths(
        data_root=tmp_path,
        weights_root=tmp_path / "weights",
        runs_root=tmp_path / "runs",
        cache_root=tmp_path / "cache",
        config_root=ROOT / "configs",
    )


def test_latest_manifest_ignores_a_staging_file(tmp_path: Path, make_row) -> None:
    directory = tmp_path / "manifests" / "T3"
    staging = staging_manifest_path(directory)
    write_manifest(staging, [make_row("one", "fire-a", "train")])
    with pytest.raises(DispatchError, match="no manifest found"):
        latest_manifest(tmp_path, "T3")
    published = directory / "abc.jsonl"
    write_manifest(published, [make_row("one", "fire-a", "train")])
    assert latest_manifest(tmp_path, "T3") == published


def test_latest_manifest_ignores_legacy_staging_names(tmp_path: Path, make_row) -> None:
    directory = tmp_path / "manifests" / "T3"
    real = directory / "abc.jsonl"
    write_manifest(real, [make_row("one", "fire-a", "train")])
    for name in ("_build.jsonl", ".building.jsonl"):
        # Written after the real manifest so legacy mtime would otherwise win.
        write_manifest(directory / name, [make_row("one", "fire-a", "train")])
    assert latest_manifest(tmp_path, "T3") == real


def bare_paths(tmp_path: Path) -> RuntimePaths:
    return RuntimePaths(
        data_root=tmp_path / "empty-data",
        weights_root=tmp_path / "weights",
        runs_root=tmp_path / "runs",
        cache_root=tmp_path / "cache",
        config_root=ROOT / "configs",
    )


def test_plan_dispatch_rejects_unknown_ids(paths: RuntimePaths) -> None:
    with pytest.raises(DispatchError, match="unknown task"):
        plan_dispatch(
            action="probe",
            task_id="T99",
            model_id="prithvi_eo_v2_300_tl",
            protocol_id="prithvi_repo_config",
            seed=42,
            paths=paths,
        )
    with pytest.raises(DispatchError, match="unknown action"):
        plan_dispatch(
            action="explode",
            task_id="T3",
            model_id="prithvi_eo_v2_300_tl",
            protocol_id="prithvi_repo_config",
            seed=42,
            paths=paths,
        )


def test_plan_dispatch_requires_manifest(tmp_path: Path) -> None:
    with pytest.raises(DispatchError, match="build-manifest"):
        plan_dispatch(
            action="probe",
            task_id="T3",
            model_id="prithvi_eo_v2_300_tl",
            protocol_id="prithvi_repo_config",
            seed=42,
            paths=bare_paths(tmp_path),
        )


def test_plan_dispatch_train_seed_guard(paths: RuntimePaths) -> None:
    with pytest.raises(DispatchError, match="seed 99"):
        plan_dispatch(
            action="train",
            task_id="T3",
            model_id="prithvi_eo_v2_300_tl",
            protocol_id="prithvi_repo_config",
            seed=99,
            paths=paths,
        )


def test_write_request_uses_real_config_filenames(paths: RuntimePaths) -> None:
    plan = plan_dispatch(
        action="probe",
        task_id="T1",
        model_id="prithvi_eo_v2_300_tl",
        protocol_id="prithvi_repo_config",
        seed=42,
        paths=paths,
    )

    request = write_request(plan, paths)

    assert plan.request_path.is_file()
    loaded = WorkerRequest.model_validate(json.loads(plan.request_path.read_text(encoding="utf-8")))
    assert loaded == request
    assert Path(loaded.task_config_path).name == "T1_flood.yaml"
    assert Path(loaded.model_config_path).name == "prithvi.yaml"
    assert Path(loaded.protocol_config_path).name == "prithvi_repo_config.yaml"
    assert loaded.manifest_path.endswith(".jsonl")
    assert loaded.action == "probe"


def test_dispatch_runs_stub_worker_and_forwards_events(
    paths: RuntimePaths, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    stub = tmp_path / "stub_worker.py"
    stub.write_text(
        "import json, sys\n"
        "request = json.load(open(sys.argv[1]))\n"
        'print(json.dumps({"run_id": request["run_id"], "level": "info",\n'
        '                  "event": "stub.done", "message": "stub executed"}))\n'
        "run_dir = request['runs_root'] + '/' + request['run_id']\n"
        "open(run_dir + '/marker.txt', 'w').write('ok')\n",
        encoding="utf-8",
    )

    code = dispatch(
        action="probe",
        task_id="T3",
        model_id="prithvi_eo_v2_300_tl",
        protocol_id="prithvi_repo_config",
        seed=42,
        paths=paths,
        worker_command=[sys.executable, str(stub)],
    )

    assert code == 0
    captured = capsys.readouterr()
    assert "[INFO] stub.done: stub executed" in captured.out
    marker = paths.runs_root / "prithvi_eo_v2_300_tl-T3-prithvi_repo_config-probe-42" / "marker.txt"
    assert marker.is_file()


def test_dispatch_rejects_duplicate_run_dir(paths: RuntimePaths) -> None:
    run_dir = paths.runs_root / "prithvi_eo_v2_300_tl-T3-prithvi_repo_config-probe-42"
    run_dir.mkdir(parents=True)
    with pytest.raises(DispatchError, match="already exists"):
        plan_dispatch(
            action="probe",
            task_id="T3",
            model_id="prithvi_eo_v2_300_tl",
            protocol_id="prithvi_repo_config",
            seed=42,
            paths=paths,
        )


def test_repo_model_configs_declare_worker_commands() -> None:
    from rs_backbone_eval.registry import Registry

    models = {spec.model_id: spec for spec in Registry(ROOT / "configs").models()}
    assert models["prithvi_eo_v2_300_tl"].worker_command is not None
    assert models["prithvi_eo_v2_300_tl"].worker_command[0] == "uv"


def test_resume_request_keeps_source_and_requires_a_new_run_id(paths, tmp_path):
    checkpoint = tmp_path / "latest.pt"
    checkpoint.write_bytes(b"checkpoint validated by worker")
    plan = plan_dispatch(
        action="train",
        task_id="T3",
        model_id="anysat_base",
        protocol_id="full_finetune",
        seed=42,
        paths=paths,
        run_id="resume-attempt",
        resume_from=checkpoint,
    )
    request = write_request(plan, paths)
    assert request.resume_from == str(checkpoint.resolve())
    with pytest.raises(DispatchError, match="already exists"):
        plan_dispatch(
            action="train",
            task_id="T3",
            model_id="anysat_base",
            protocol_id="full_finetune",
            seed=42,
            paths=paths,
            run_id="resume-attempt",
            resume_from=checkpoint,
        )


@pytest.mark.parametrize(
    "model,action",
    [
        ("clay_v1_5", "train"),
        ("anysat_base", "probe"),
        ("lim_mit_huge", "probe"),
        ("prithvi_eo_v2_300_tl", "probe"),
    ],
)
def test_resume_rejects_unsupported_workers_and_actions(paths, tmp_path, model, action):
    checkpoint = tmp_path / "latest.pt"
    checkpoint.write_bytes(b"fixture")
    with pytest.raises(DispatchError, match="resume is supported only for train"):
        plan_dispatch(
            action=action,
            task_id="T3",
            model_id=model,
            protocol_id="full_finetune",
            seed=42,
            paths=paths,
            resume_from=checkpoint,
        )


@pytest.mark.parametrize(
    "task,model,protocol",
    [
        ("T9", "lim_mit_huge", "upernet_frozen"),
        ("T10", "lim_mit_huge", "rotated_frozen"),
        ("T9", "prithvi_eo_v2_300_tl", "upernet_frozen"),
    ],
)
def test_resume_accepts_the_wired_segmentation_and_detection_loops(
    paths, tmp_path, task, model, protocol
):
    checkpoint = tmp_path / "latest.pt"
    checkpoint.write_bytes(b"fixture")
    plan = plan_dispatch(
        action="train",
        task_id=task,
        model_id=model,
        protocol_id=protocol,
        seed=17,
        paths=paths,
        resume_from=checkpoint,
    )
    assert plan.resume_from == checkpoint.resolve()


def test_resume_rejects_missing_checkpoint(paths, tmp_path):
    with pytest.raises(DispatchError, match="does not exist"):
        plan_dispatch(
            action="train",
            task_id="T3",
            model_id="anysat_base",
            protocol_id="full_finetune",
            seed=42,
            paths=paths,
            resume_from=tmp_path / "missing.pt",
        )


def test_plan_dispatch_rejects_a_protocol_the_worker_does_not_implement(
    paths: RuntimePaths,
) -> None:
    """Review P1: a model without stage-B semantics must not record a B2S run."""
    with pytest.raises(DispatchError, match="implemented by workers"):
        plan_dispatch(
            action="train",
            task_id="T5",
            model_id="clay_v1_5",
            protocol_id="frozen_adapter_two_stage",
            seed=17,
            paths=paths,
        )


def test_plan_dispatch_accepts_two_stage_for_the_worker_that_implements_it(
    paths: RuntimePaths,
) -> None:
    plan = plan_dispatch(
        action="train",
        task_id="T5",
        model_id="anysat_base",
        protocol_id="frozen_adapter_two_stage",
        seed=17,
        paths=paths,
    )
    assert plan.protocol.protocol_id == "frozen_adapter_two_stage"


def test_plan_dispatch_rejects_two_stage_for_tasks_without_the_implementation(
    paths: RuntimePaths,
) -> None:
    """Review P1: AnySat T1-T4 must not record the T5-only two-stage protocol."""
    with pytest.raises(DispatchError, match="implemented only for tasks"):
        plan_dispatch(
            action="train",
            task_id="T3",
            model_id="anysat_base",
            protocol_id="frozen_adapter_two_stage",
            seed=17,
            paths=paths,
        )

    # T5 is the task that implements it, so the same model is accepted there.
    plan = plan_dispatch(
        action="train",
        task_id="T5",
        model_id="anysat_base",
        protocol_id="frozen_adapter_two_stage",
        seed=17,
        paths=paths,
    )
    assert plan.protocol.protocol_id == "frozen_adapter_two_stage"


def test_require_idle_gpu_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bare dispatch must not touch nvidia-smi unless the guard is requested."""
    import rs_backbone_eval.dispatch as dispatch_module

    def explode() -> int:
        raise AssertionError("nvidia-smi should not be queried")

    monkeypatch.delenv("RS_EVAL_REQUIRE_IDLE_GPU", raising=False)
    monkeypatch.setattr(dispatch_module, "_gpu_used_mib", explode)
    dispatch_module._require_idle_gpu()


def test_require_idle_gpu_rejects_a_busy_card(monkeypatch: pytest.MonkeyPatch) -> None:
    import rs_backbone_eval.dispatch as dispatch_module

    monkeypatch.setenv("RS_EVAL_REQUIRE_IDLE_GPU", "1")
    monkeypatch.setenv("RS_EVAL_GPU_IDLE_MIB", "2000")
    monkeypatch.setattr(dispatch_module, "_gpu_used_mib", lambda: 6855)
    with pytest.raises(DispatchError, match="GPU is busy \\(6855 MiB"):
        dispatch_module._require_idle_gpu()


def test_require_idle_gpu_accepts_an_idle_card(monkeypatch: pytest.MonkeyPatch) -> None:
    import rs_backbone_eval.dispatch as dispatch_module

    monkeypatch.setenv("RS_EVAL_REQUIRE_IDLE_GPU", "1")
    monkeypatch.setenv("RS_EVAL_GPU_IDLE_MIB", "2000")
    monkeypatch.setattr(dispatch_module, "_gpu_used_mib", lambda: 15)
    dispatch_module._require_idle_gpu()


def test_require_idle_gpu_refuses_when_no_gpu_is_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    import rs_backbone_eval.dispatch as dispatch_module

    monkeypatch.setenv("RS_EVAL_REQUIRE_IDLE_GPU", "1")
    monkeypatch.setattr(dispatch_module, "_gpu_used_mib", lambda: None)
    with pytest.raises(DispatchError, match="no GPU"):
        dispatch_module._require_idle_gpu()
