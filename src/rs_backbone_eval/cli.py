"""Control-plane commands. Model execution is delegated to isolated workers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from .contracts import RunRecord
from .data.datasets import builder_for
from .data.manifest import (
    audit_manifest,
    audit_task_manifest,
    staging_manifest_path,
    write_manifest,
)
from .downloads import DownloadManager
from .paths import RuntimePaths
from .registry import Registry

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)
console = Console()


def _format_bytes(value: int) -> str:
    amount = float(value)
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    for unit in units:
        if amount < 1024 or unit == units[-1]:
            return f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{amount:.1f} TiB"


@app.command("doctor")
def doctor() -> None:
    """Show resolved external paths and whether they exist."""
    paths = RuntimePaths.from_environment()
    table = Table("Purpose", "Path", "Exists")
    for name in ("data_root", "weights_root", "runs_root", "cache_root", "config_root"):
        path = getattr(paths, name)
        table.add_row(name, str(path), "yes" if path.exists() else "no")
    console.print(table)


@app.command("list-tasks")
def list_tasks(
    config_root: Annotated[Path | None, typer.Option(help="Registry root")] = None,
) -> None:
    """List every executable task configuration in the registry."""
    root = (config_root or RuntimePaths.from_environment().config_root).resolve()
    table = Table("ID", "Application", "Dataset", "Family", "T", "Bands", "Primary metric")
    for task in Registry(root).tasks():
        table.add_row(
            task.task_id,
            task.application,
            task.dataset_id,
            task.family,
            str(task.time_steps),
            str(len(task.bands)),
            task.primary_metric.name,
        )
    console.print(table)


@app.command("list-downloads")
def list_downloads() -> None:
    """Show the local state of cataloged datasets and model weights."""
    paths = RuntimePaths.from_environment()
    manager = DownloadManager(
        paths.config_root / "downloads" / "catalog.yaml",
        paths.data_root,
        paths.weights_root,
        paths.cache_root,
    )
    table = Table("ID", "Kind", "Tasks", "State", "Local / Total", "Engine")
    for item in manager.summary()["items"]:
        total = _format_bytes(item["bytes_total"]) if item["bytes_total"] else "unknown"
        table.add_row(
            item["resource_id"],
            item["kind"],
            ",".join(item["task_ids"]),
            item["state"],
            f"{_format_bytes(item['bytes_downloaded'])} / {total}",
            item["engine"] or "missing",
        )
    console.print(table)


@app.command("plan")
def plan(
    protocol_id: Annotated[str, typer.Option(help="Protocol registry ID")] = "full_finetune",
    config_root: Annotated[Path | None, typer.Option(help="Registry root")] = None,
) -> None:
    """Print the model × task × seed execution matrix without starting workers."""
    root = (config_root or RuntimePaths.from_environment().config_root).resolve()
    registry = Registry(root)
    protocols = {protocol.protocol_id: protocol for protocol in registry.protocols()}
    if protocol_id not in protocols:
        raise typer.BadParameter(f"unknown protocol: {protocol_id}")
    protocol = protocols[protocol_id]
    tasks = registry.tasks()
    models = [model for model in registry.models() if model.enabled]
    table = Table("Task", "Model", "Protocol", "Seeds", "Runs")
    for task in tasks:
        for model in models:
            table.add_row(
                task.task_id,
                model.model_id,
                protocol.protocol_id,
                ",".join(str(seed) for seed in protocol.seeds),
                str(len(protocol.seeds)),
            )
    console.print(table)
    console.print(
        f"[bold]{len(tasks) * len(models) * len(protocol.seeds)} runs[/bold] "
        f"({len(tasks)} configs × {len(models)} models × {len(protocol.seeds)} seeds)"
    )


@app.command("validate-run")
def validate_run(path: Path) -> None:
    """Validate a run.json before publishing it to the result directory."""
    with path.open("r", encoding="utf-8") as handle:
        record = RunRecord.model_validate(json.load(handle))
    console.print(f"[green]valid[/green] {record.run_id}")


@app.command("audit-manifest")
def audit_manifest_command(path: Path) -> None:
    """Validate a JSONL data manifest and reject group leakage across splits."""
    audit = audit_manifest(path.resolve())
    table = Table("Item", "Value")
    table.add_row("samples", str(audit.sample_count))
    table.add_row("splits", json.dumps(audit.split_counts, ensure_ascii=False, sort_keys=True))
    table.add_row("tasks", json.dumps(audit.task_counts, ensure_ascii=False, sort_keys=True))
    table.add_row("schema errors", str(len(audit.errors)))
    table.add_row("leaking groups", str(len(audit.leakage)))
    console.print(table)
    for error in audit.errors[:10]:
        console.print(f"[red]- {error}[/red]")
    for group, splits in list(audit.leakage.items())[:10]:
        console.print(f"[red]- leakage {group}: {', '.join(splits)}[/red]")
    if not audit.valid:
        raise typer.Exit(code=1)


@app.command("audit-data")
def audit_data(
    manifest: Annotated[Path, typer.Argument(help="External JSONL manifest to audit")],
    task: Annotated[str | None, typer.Option(help="Task registry ID for contract checks")] = None,
    config_root: Annotated[Path | None, typer.Option(help="Registry root")] = None,
) -> None:
    """Audit a manifest against its TaskSpec: bands, sensor, time steps, and splits."""
    path = manifest.resolve()
    if task is None:
        audit_manifest_command(path)
        return

    root = (config_root or RuntimePaths.from_environment().config_root).resolve()
    tasks = {spec.task_id: spec for spec in Registry(root).tasks()}
    if task not in tasks:
        raise typer.BadParameter(f"unknown task: {task}; known: {', '.join(sorted(tasks))}")
    audit = audit_task_manifest(path, tasks[task])

    table = Table("Item", "Value")
    table.add_row("task", task)
    table.add_row("samples", str(audit.sample_count))
    table.add_row("splits", json.dumps(audit.split_counts, ensure_ascii=False, sort_keys=True))
    table.add_row("schema errors", str(len(audit.schema_errors)))
    table.add_row("duplicate samples", str(len(audit.duplicate_samples)))
    table.add_row("band mismatches", str(len(audit.band_mismatches)))
    table.add_row("sensor mismatches", str(len(audit.sensor_mismatches)))
    table.add_row("time-step mismatches", str(len(audit.time_step_mismatches)))
    table.add_row("unknown splits", str(len(audit.unknown_splits)))
    table.add_row("missing splits", str(len(audit.missing_splits)))
    table.add_row("leaking groups", str(len(audit.leakage)))
    console.print(table)
    for error in audit.all_errors()[:15]:
        console.print(f"[red]- {error}[/red]")
    if not audit.valid:
        raise typer.Exit(code=1)


@app.command("build-manifest")
def build_manifest(
    task: Annotated[str, typer.Option(help="Task registry ID")],
    config_root: Annotated[Path | None, typer.Option(help="Registry root")] = None,
    data_root: Annotated[Path | None, typer.Option(help="External data root")] = None,
) -> None:
    """Build, write, and audit the external JSONL manifest for one task."""
    root = (config_root or RuntimePaths.from_environment().config_root).resolve()
    tasks = {spec.task_id: spec for spec in Registry(root).tasks()}
    if task not in tasks:
        raise typer.BadParameter(f"unknown task: {task}; known: {', '.join(sorted(tasks))}")
    task_spec = tasks[task]
    data = (data_root or RuntimePaths.from_environment().data_root).resolve()

    try:
        samples = builder_for(task_spec.dataset_id)(data, task_spec)
    except ValueError as exc:
        console.print(f"[red]build failed: {exc}[/red]")
        raise typer.Exit(code=1) from exc

    out_dir = data / "manifests" / task_spec.task_id
    # Audit the staging file before it can be selected by the dispatcher. The
    # staging name must not end in .jsonl (latest_manifest globs *.jsonl).
    staging = staging_manifest_path(out_dir)
    digest = write_manifest(staging, samples)
    final = out_dir / f"{digest}.jsonl"

    audit = audit_task_manifest(staging, task_spec)
    strict_errors = audit.error_count - len(audit.leakage)
    table = Table("Item", "Value")
    table.add_row("task", task)
    table.add_row("samples", str(audit.sample_count))
    table.add_row("splits", json.dumps(audit.split_counts, ensure_ascii=False, sort_keys=True))
    table.add_row("manifest", str(final))
    table.add_row("manifest_sha256", digest)
    table.add_row("errors", str(strict_errors))
    console.print(table)
    for group, splits in audit.leakage.items():
        console.print(
            f"[yellow]- warning: group {group} spans {', '.join(splits)} "
            f"(official splits may mix locations by design)[/yellow]"
        )
    for error in audit.all_errors()[:15]:
        if not any(error.startswith(prefix) for prefix in ("leakage",)):
            console.print(f"[red]- {error}[/red]")
    if strict_errors:
        staging.unlink(missing_ok=True)
        raise typer.Exit(code=1)
    if final.exists():
        staging.unlink(missing_ok=True)
    else:
        staging.replace(final)


@app.command("subset-manifest")
def subset_manifest_command(
    manifest: Annotated[Path, typer.Option(help="Source manifest JSONL")],
    out: Annotated[Path, typer.Option(help="Destination manifest JSONL")],
    fraction: Annotated[float, typer.Option(help="Fraction of source-split groups to keep")],
    seed: Annotated[int, typer.Option(help="Sampling seed")] = 17,
    split: Annotated[str, typer.Option(help="Source split to subsample")] = "train",
    unit: Annotated[str, typer.Option(help="Sampling unit: sample (chip) or group")] = "sample",
) -> None:
    """Write a label-budget (few-shot) subset of a manifest."""
    from .data.subset import few_shot_subset, read_manifest, write_derived

    samples = read_manifest(manifest)
    derived = few_shot_subset(samples, fraction, seed, source_split=split, unit=unit)
    digest = write_derived(out, derived)
    table = Table("Item", "Value")
    table.add_row("manifest", str(out))
    table.add_row("manifest_sha256", digest)
    table.add_row("fraction", str(fraction))
    table.add_row("unit", unit)
    table.add_row("samples", f"{len(derived)} (from {len(samples)})")
    table.add_row("kept in split", str(sum(1 for s in derived if s.split == split)))
    console.print(table)


@app.command("holdout-manifest")
def holdout_manifest_command(
    manifest: Annotated[Path, typer.Option(help="Source manifest JSONL")],
    out: Annotated[Path, typer.Option(help="Destination manifest JSONL")],
    fraction: Annotated[float, typer.Option(help="Geographic holdout: fraction of groups")] = 0.2,
    seed: Annotated[int, typer.Option(help="Geographic holdout: sampling seed")] = 17,
    split: Annotated[str, typer.Option(help="Holdout split name (default by kind)")] = "",
    source: Annotated[str, typer.Option(help="Source split to move groups from")] = "train",
    cutoff: Annotated[
        str | None, typer.Option(help="Temporal holdout: cutoff year or ISO date")
    ] = None,
    isolate: Annotated[
        bool,
        typer.Option(
            "--isolate/--no-isolate",
            help="Move every row of the selected groups, even across splits",
        ),
    ] = False,
) -> None:
    """Write a manifest with a geographic or temporal holdout split.

    With ``--cutoff`` the holdout is temporal: every source group with an
    observation on or after the cutoff moves to the holdout split. Otherwise it
    is geographic: a fraction of the source groups. A selected group that
    already appears in another split is rejected unless ``--isolate`` moves all
    of its rows, so the held-out region never stays in training or evaluation.
    """
    from .data.subset import (
        GEOGRAPHIC_HOLDOUT,
        TEMPORAL_HOLDOUT,
        geographic_holdout,
        read_manifest,
        temporal_holdout,
        write_derived,
    )

    samples = read_manifest(manifest)
    if cutoff is not None:
        holdout_split = split or TEMPORAL_HOLDOUT
        try:
            derived = temporal_holdout(
                samples, cutoff, source_split=source, holdout_split=holdout_split, isolate=isolate
            )
        except ValueError as error:
            console.print(f"[red]{error}[/red]")
            raise typer.Exit(code=1) from error
        kind = f"temporal (cutoff {cutoff})"
    else:
        holdout_split = split or GEOGRAPHIC_HOLDOUT
        try:
            derived = geographic_holdout(
                samples,
                fraction,
                seed,
                source_split=source,
                holdout_split=holdout_split,
                isolate=isolate,
            )
        except ValueError as error:
            console.print(f"[red]{error}[/red]")
            raise typer.Exit(code=1) from error
        kind = f"geographic (fraction {fraction}, seed {seed})"
    digest = write_derived(out, derived)
    table = Table("Item", "Value")
    table.add_row("manifest", str(out))
    table.add_row("manifest_sha256", digest)
    table.add_row("holdout split", holdout_split)
    table.add_row("holdout kind", kind)
    table.add_row("isolated", str(isolate))
    table.add_row("samples", f"{len(derived)} (from {len(samples)})")
    table.add_row("held out", str(sum(1 for s in derived if s.split == holdout_split)))
    console.print(table)


@app.command("dispatch")
def dispatch_command(
    action: Annotated[str, typer.Option(help="probe / train / evaluate / ...")],
    task: Annotated[str, typer.Option(help="Task registry ID")],
    model: Annotated[str, typer.Option(help="Model registry ID")],
    protocol: Annotated[str, typer.Option(help="Protocol registry ID")],
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
    run_id: Annotated[str | None, typer.Option(help="Override the generated run ID")] = None,
    resume_from: Annotated[
        Path | None, typer.Option(help="Resume AnySat T1/T3/T4/T5 training from latest.pt")
    ] = None,
) -> None:
    """Validate a run, write its WorkerRequest, and execute the model worker."""
    from .dispatch import DispatchError, dispatch

    try:
        code = dispatch(
            action=action,
            task_id=task,
            model_id=model,
            protocol_id=protocol,
            seed=seed,
            run_id=run_id,
            resume_from=resume_from,
        )
    except DispatchError as exc:
        console.print(f"[red]dispatch rejected: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    if code != 0:
        raise typer.Exit(code=code)


queue_app = typer.Typer(no_args_is_help=True)
app.add_typer(queue_app, name="queue", help="Filesystem job queue in front of dispatch.")


def _queue_paths() -> RuntimePaths:
    return RuntimePaths.from_environment()


def _queue_dir(paths: RuntimePaths, queue_dir: Path | None) -> Path:
    from .queue import default_queue_root

    return queue_dir or default_queue_root(paths)


@queue_app.command("add")
def queue_add(
    task: Annotated[str, typer.Option(help="Task registry ID")],
    model: Annotated[str, typer.Option(help="Model registry ID")],
    protocol: Annotated[str, typer.Option(help="Protocol registry ID")],
    seed: Annotated[int, typer.Option(help="Random seed")],
    action: Annotated[str, typer.Option(help="probe / train / evaluate")] = "train",
    run_id: Annotated[str | None, typer.Option(help="Override the run ID")] = None,
    env: Annotated[
        list[str] | None, typer.Option(help="Extra env for the worker, KEY=VALUE (repeatable)")
    ] = None,
    note: Annotated[str, typer.Option(help="Free-text note kept in the job file")] = "",
    queue_dir: Annotated[Path | None, typer.Option(help="Queue root override")] = None,
) -> None:
    """Validate a job now and park it in pending/; run it with `rs-eval queue run`."""
    from .dispatch import DispatchError
    from .queue import QueueError, QueueJob, enqueue

    pairs: dict[str, str] = {}
    for item in env or []:
        key, separator, value = item.partition("=")
        if not separator or not key:
            console.print(f"[red]--env expects KEY=VALUE, got {item!r}[/red]")
            raise typer.Exit(code=2)
        pairs[key] = value
    paths = _queue_paths()
    job = QueueJob(
        run_id=run_id or f"{model}-{task}-{protocol}-{action}-{seed}",
        task=task,
        model=model,
        protocol=protocol,
        seed=seed,
        action=action,
        env=pairs,
        note=note,
    )
    try:
        target = enqueue(paths, job, queue_dir=_queue_dir(paths, queue_dir))
    except (DispatchError, QueueError) as exc:
        console.print(f"[red]queue rejected: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"queued {job.run_id} -> {target}")


@queue_app.command("list")
def queue_list(
    queue_dir: Annotated[Path | None, typer.Option(help="Queue root override")] = None,
    failed: Annotated[bool, typer.Option(help="Also list failed/ jobs")] = False,
) -> None:
    """Show pending, running and done jobs. ``--failed`` also reads failed/."""
    from .queue import ACTIVE_STATES, STATES, QueueError, iter_jobs

    paths = _queue_paths()
    table = Table("state", "run_id", "task", "model", "protocol", "seed", "note")
    try:
        states = STATES if failed else ACTIVE_STATES
        rows = list(iter_jobs(_queue_dir(paths, queue_dir), states=states))
    except QueueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    for state, _path, job in rows:
        table.add_row(state, job.run_id, job.task, job.model, job.protocol, str(job.seed), job.note)
    console.print(table)


@queue_app.command("run")
def queue_run(
    once: Annotated[bool, typer.Option(help="Handle at most one job")] = False,
    dry_run: Annotated[bool, typer.Option(help="Show the next job without running it")] = False,
    poll: Annotated[float, typer.Option(help="Seconds between empty-queue polls")] = 60.0,
    idle_mib: Annotated[
        int | None, typer.Option(help="GPU idle threshold (default RS_EVAL_GPU_IDLE_MIB/2000)")
    ] = None,
    queue_dir: Annotated[Path | None, typer.Option(help="Queue root override")] = None,
) -> None:
    """Drain the queue, one job at a time, holding the GPU lock the lanes use."""
    from .queue import run_queue

    paths = _queue_paths()
    failures = run_queue(
        _queue_dir(paths, queue_dir),
        paths,
        once=once,
        dry_run=dry_run,
        poll_seconds=poll,
        idle_limit=idle_mib,
    )
    if failures:
        raise typer.Exit(code=1)


@queue_app.command("cancel")
def queue_cancel(
    run_id: Annotated[str, typer.Argument(help="run_id of a pending job")],
    reason: Annotated[
        str, typer.Option(help="Reason recorded in the result sidecar")
    ] = "cancelled",
    queue_dir: Annotated[Path | None, typer.Option(help="Queue root override")] = None,
) -> None:
    """Move a pending job to failed/ (it is never deleted)."""
    from .queue import QueueError, cancel

    paths = _queue_paths()
    try:
        target = cancel(_queue_dir(paths, queue_dir), run_id, reason=reason)
    except QueueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"cancelled {run_id} -> {target}")


@app.command("portal")
def portal(
    runs_root: Annotated[Path | None, typer.Option(help="External run directory")] = None,
    host: Annotated[str | None, typer.Option(help="Bind address")] = None,
    port: Annotated[int | None, typer.Option(min=1, max=65535)] = None,
) -> None:
    """Serve result browsing and catalog-controlled external downloads."""
    try:
        import uvicorn
    except ImportError as exc:
        raise typer.BadParameter("install the portal extra: uv sync --extra portal") from exc

    from .portal.app import create_app

    root = (runs_root or RuntimePaths.from_environment().runs_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    bind = host or os.getenv("RS_EVAL_PORTAL_HOST", "127.0.0.1")
    listen_port = port or int(os.getenv("RS_EVAL_PORTAL_PORT", "8080"))
    uvicorn.run(create_app(root), host=bind, port=listen_port)


if __name__ == "__main__":
    app()
