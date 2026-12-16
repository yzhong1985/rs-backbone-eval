#!/usr/bin/env python3
"""Extract OlmoEarth v1.3 2017 chip windows for T8 (FBP) into the compact 128-d cache.

The T8 AEF tree stores a per-scene 10 m grid plus ``chips.npz`` windows with
UTM corners. OlmoEarth is a global Zarr array; this tool reuses the exact
``chips.npz`` / ``corners`` from an existing T8 extraction tree, samples the
16x16 model grid directly from OlmoEarth at the same geographic points, and
writes only the compact ``olmoearth_chips.npy`` cache:

    <out>/<scene>/chips.npz             (copied from the AEF tree; same windows)
    <out>/<scene>/olmoearth_chips.npy   [chips, 128, 16, 16] int8
    <out>/<scene>/olmoearth_chips.json  sidecar pinned to source + chips + cache
    <out>/<scene>/summary.json          grid/source/year record

The 16x16 sample coordinates match ``rs_backbone_eval.gf2_chips.sample_oriented``:
they are the centres of the 16x16 subdivisions of each chip's four UTM corners.
No intermediate 10 m scene TIFF is written, which keeps the T8 cache around
5 GB instead of ~120 GB while preserving the exact model input sampling.

Run with Zarr/obstore extras, for example::

    uv run --python 3.12 --with 'zarr>=3' --with obstore --with numpy \
      python scripts/t8_olmoearth_extract.py \
      --aef-root /home/yzhong/rs-eval-cache/t8-aef2017-v2/extract \
      --manifest /geodata/rs-eval/data/manifests/T8/56bf...jsonl \
      --out /home/yzhong/rs-eval-cache/t8-olmoearth2017-v1/extract \
      --year 2017 --workers 2

The remote Source Cooperative store is slow; pass ``--zarr-root`` when a local
mirror has the needed UTM zones. Existing output scenes are skipped only when
their sidecar/summary pin the same source, year, channel count and chips hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

STORE_URL = "s3://olmoearth/olmoearth-v1-3-embeddings/embeddings.zarr"
ENDPOINT = "https://data.source.coop"
YEAR = 2017
DIMS = 128
SIZE = 16
AEF_FILL = -128
EXTRACT_VERSION = "t8-olmoearth-extract-2026-12-16a"
SAMPLING_VERSION = "corner_bilinear_floor_v1"
CACHE_VERSION = 5
WINDOW_CONVENTION = "row0,col0,row1,col1"

_ROOT = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _retry(action, attempts: int = 5, delay: float = 5.0):
    last = None
    for attempt in range(attempts):
        try:
            return action()
        except Exception as error:  # noqa: BLE001 - network errors are opaque
            last = error
            if attempt + 1 == attempts:
                break
            time.sleep(delay * (attempt + 1))
    assert last is not None
    raise last


def _open_root(zarr_root: str | None):
    global _ROOT
    if _ROOT is not None:
        return _ROOT
    import zarr
    from obstore.store import S3Store

    if zarr_root:
        _ROOT = zarr.open_group(str(zarr_root), mode="r")
        return _ROOT
    from datetime import timedelta

    store = zarr.storage.ObjectStore(
        S3Store.from_url(
            STORE_URL,
            endpoint=ENDPOINT,
            skip_signature=True,
            client_options={
                "timeout": timedelta(seconds=300),
                "connect_timeout": timedelta(seconds=60),
            },
            retry_config={"max_retries": 20, "retry_timeout": timedelta(seconds=900)},
        ),
        read_only=True,
    )
    zarr.config.set({"array.sharding_coalesce_max_gap_bytes": 0})
    _ROOT = _retry(lambda: zarr.open_group(store, mode="r"), attempts=5, delay=10)
    return _ROOT


def sample_points(corners: np.ndarray, size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    """UTM x/y of the ``size x size`` chip-subdivision centres, matching sample_oriented.

    ``corners`` is ``[n, 4, 2]`` in TL, TR, BL, BR order (the order written by
    ``scripts/t8_aef_extract.py``). Returns ``(x, y)`` of shape ``[n, size, size]``.
    """
    corners = np.asarray(corners, dtype=np.float64)
    if corners.ndim != 3 or corners.shape[1:] != (4, 2):
        raise ValueError(f"corners must be [n, 4, 2], got {corners.shape}")
    coords = (np.arange(size, dtype=np.float64) + 0.5) / size
    u = coords[None, :]  # horizontal x, shape [1, size]
    v = coords[:, None]  # vertical y, shape [size, 1]
    w_tl = (1 - u) * (1 - v)
    w_tr = u * (1 - v)
    w_bl = (1 - u) * v
    w_br = u * v
    tl = corners[:, 0, :][:, :, None, None]
    tr = corners[:, 1, :][:, :, None, None]
    bl = corners[:, 2, :][:, :, None, None]
    br = corners[:, 3, :][:, :, None, None]
    xy = (
        w_tl[None, None, :, :] * tl
        + w_tr[None, None, :, :] * tr
        + w_bl[None, None, :, :] * bl
        + w_br[None, None, :, :] * br
    )
    return xy[:, 0, :, :], xy[:, 1, :, :]


def _cache_is_current(
    scene_dir: Path,
    source_chips_sha: str,
    year: int,
    size: int,
    source: dict,
) -> bool:
    cache_path = scene_dir / "olmoearth_chips.npy"
    sidecar_path = scene_dir / "olmoearth_chips.json"
    summary_path = scene_dir / "summary.json"
    chips_path = scene_dir / "chips.npz"
    if not (
        cache_path.is_file()
        and sidecar_path.is_file()
        and summary_path.is_file()
        and chips_path.is_file()
    ):
        return False
    try:
        if _sha256(chips_path) != source_chips_sha:
            return False
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if sidecar.get("cache_version") != CACHE_VERSION:
        return False
    if sidecar.get("convention") != WINDOW_CONVENTION:
        return False
    if sidecar.get("embedding_source") != "olmoearth":
        return False
    if sidecar.get("embedding_dim") != DIMS or sidecar.get("aef_size") != size:
        return False
    if (sidecar.get("source") or {}).get("chips", {}).get("sha256") != source_chips_sha:
        return False
    if (sidecar.get("source") or {}).get("olmoearth", {}).get("zarr_uri") != source["zarr_uri"]:
        return False
    if (
        summary.get("embedding_source") != "olmoearth"
        or int(summary.get("embedding_dim", 0)) != DIMS
    ):
        return False
    if (
        int(summary.get("aef_year", -1)) != year
        or summary.get("extract_version") != EXTRACT_VERSION
        or summary.get("source_chips_sha256") != source_chips_sha
        or summary.get("zarr_uri") != source["zarr_uri"]
    ):
        return False
    # Size and mtime alone can be preserved across a corrupting rewrite; pin
    # the actual cache bytes (review 2026-12-16 P2).
    if sidecar.get("cache_bytes") != cache_path.stat().st_size:
        return False
    if sidecar.get("cache_mtime_ns") != cache_path.stat().st_mtime_ns:
        return False
    if not sidecar.get("cache_sha256") or _sha256(cache_path) != sidecar.get("cache_sha256"):
        return False
    try:
        arr = np.load(cache_path, mmap_mode="r")
    except (OSError, ValueError):
        return False
    shape = sidecar.get("shape")
    return bool(
        shape
        and arr.dtype == np.int8
        and arr.shape == tuple(shape)
        and arr.shape[1:] == (DIMS, size, size)
    )


def extract_scene(
    row: dict,
    *,
    aef_root: Path,
    out_root: Path,
    zarr_root: str | None,
    year: int,
    size: int,
    force: bool,
) -> dict:
    scene = row["sample_id"]
    src_dir = aef_root / scene
    src_chips = src_dir / "chips.npz"
    src_summary = json.loads((src_dir / "summary.json").read_text(encoding="utf-8"))
    if not src_chips.is_file():
        raise FileNotFoundError(f"{scene}: missing source chips {src_chips}")
    chips_sha = _sha256(src_chips)
    zone_no = int(str(src_summary["grid"]["srs"]).split("EPSG:326")[1])
    zone_name = f"utm{zone_no:02d}"
    zarr_uri = str(zarr_root) if zarr_root else STORE_URL
    source_meta = {
        "zarr_uri": zarr_uri,
        "zone": zone_name,
        "year": year,
        "dims": DIMS,
        "size": size,
        "sampling": SAMPLING_VERSION,
    }
    out_dir = out_root / scene
    if not force and _cache_is_current(out_dir, chips_sha, year, size, source_meta):
        return {"scene": scene, "status": "cached", "chips": 0}
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(src_chips) as payload:
        if "corners" not in payload:
            raise ValueError(f"{scene}: source chips.npz has no corners")
        corners = payload["corners"].astype(np.float64)
    if corners.shape[0] == 0:
        raise ValueError(f"{scene}: no chips")

    started = time.time()
    root = _open_root(zarr_root)
    zone = root[zone_name]
    transform = zone.attrs.get("spatial:transform")
    if transform is None:
        transform = zone.attrs["spatial:transform"]
    a, _, c, _, e, f = [float(x) for x in transform]
    times = np.asarray(zone["time"][:])
    matches = np.where(times == int(year))[0]
    if len(matches) == 0:
        raise ValueError(f"{zone_name}: year {year} not in time axis {times.tolist()}")
    t = int(matches[0])
    xs, ys = sample_points(corners, size)
    cols = np.floor((xs - c) / a).astype(np.int64)
    rows = np.floor((ys - f) / e).astype(np.int64)
    embeddings = zone["embeddings"]
    shape = embeddings.shape
    h, w = int(shape[2]), int(shape[3])
    in_bounds = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    if not in_bounds.all():
        # Clamp only for the storage read; values outside remain NoData.
        rows_read = np.clip(rows, 0, h - 1)
        cols_read = np.clip(cols, 0, w - 1)
    else:
        rows_read, cols_read = rows, cols

    r0, r1 = int(rows_read.min()), int(rows_read.max()) + 1
    c0, c1 = int(cols_read.min()), int(cols_read.max()) + 1
    n = corners.shape[0]
    # Most of the network volume is this single scene-bbox read; zarr fetches
    # every inner chunk intersecting it once instead of re-reading per chip.
    region = _retry(
        lambda: np.asarray(
            embeddings[t, 0:DIMS, r0:r1, c0:c1],
            dtype=np.int8,
        ),
        attempts=4,
        delay=5.0,
    )
    if region.shape != (DIMS, r1 - r0, c1 - c0):
        raise RuntimeError(f"{scene}: unexpected zarr region shape {region.shape}")
    out = np.full((n, DIMS, size, size), AEF_FILL, dtype=np.int8)
    for index in range(n):
        rr = rows_read[index] - r0
        cc = cols_read[index] - c0
        block = region[:, rr, cc]
        if in_bounds[index].all():
            out[index] = block
        else:
            good = in_bounds[index][None, :, :]
            out[index] = np.where(good, block, AEF_FILL)

    tmp = out_dir / f"olmoearth_chips.tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}.npy"
    np.save(tmp, out, allow_pickle=False)
    os.replace(tmp, out_dir / "olmoearth_chips.npy")
    cache_path = out_dir / "olmoearth_chips.npy"
    cache_stat = cache_path.stat()
    valid_share = float((out != AEF_FILL).any(axis=1).mean())
    sidecar = {
        "cache_version": CACHE_VERSION,
        "convention": WINDOW_CONVENTION,
        "aef_size": size,
        "shape": list(out.shape),
        "dtype": str(out.dtype),
        "embedding_source": "olmoearth",
        "embedding_dim": DIMS,
        "cache_bytes": cache_stat.st_size,
        "cache_mtime_ns": cache_stat.st_mtime_ns,
        "cache_sha256": _sha256(cache_path),
        "source": {
            "chips": {"name": "chips.npz", "sha256": chips_sha},
            "olmoearth": {
                **source_meta,
                "time_index": t,
                "zarr_shape": list(shape),
                "valid_sample_share": valid_share,
            },
        },
    }
    (out_dir / "olmoearth_chips.json").write_text(
        json.dumps(sidecar, indent=1) + "\n", encoding="utf-8"
    )
    # Copy the exact chips contract (small file) so the worker validates the
    # same origins/windows/corners as the source extraction tree.
    chips_dst = out_dir / "chips.npz"
    if not chips_dst.is_file() or _sha256(chips_dst) != chips_sha:
        tmp_chips = out_dir / f".chips.tmp-{os.getpid()}"
        tmp_chips.write_bytes(src_chips.read_bytes())
        os.replace(tmp_chips, chips_dst)
    summary = {
        "scene": scene,
        "split": row.get("split"),
        "embedding_source": "olmoearth",
        "embedding_dim": DIMS,
        "aef_year": year,
        "aef_size": size,
        "extract_version": EXTRACT_VERSION,
        "source_extract": str(aef_root),
        "source_chips_sha256": chips_sha,
        "grid": src_summary["grid"],
        "zarr_uri": zarr_uri,
        "zone": zone_name,
        "time_index": t,
        "chips": n,
        "valid_sample_share": valid_share,
        "sampling": SAMPLING_VERSION,
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return {
        "scene": scene,
        "status": "written",
        "chips": n,
        "seconds": summary["seconds"],
        "valid_sample_share": round(valid_share, 4),
    }


def _worker(task: dict) -> dict:
    try:
        return extract_scene(
            task["row"],
            aef_root=task["aef_root"],
            out_root=task["out_root"],
            zarr_root=task["zarr_root"],
            year=task["year"],
            size=task["size"],
            force=task["force"],
        )
    except Exception as error:  # noqa: BLE001 - report and let caller exit nonzero
        return {"scene": task["row"].get("sample_id"), "status": "failed", "error": repr(error)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--aef-root",
        type=Path,
        default=Path("/home/yzhong/rs-eval-cache/t8-aef2017-v2/extract"),
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "/geodata/rs-eval/data/manifests/T8/"
            "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85.jsonl"
        ),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/home/yzhong/rs-eval-cache/t8-olmoearth2017-v1/extract"),
    )
    ap.add_argument("--zarr-root", type=str, default=None)
    ap.add_argument("--year", type=int, default=YEAR)
    ap.add_argument("--size", type=int, default=SIZE, choices=[16])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--scenes", type=str, default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.year < 2017 or args.year > 2025:
        ap.error("OlmoEarth v1.3 years are 2017..2025")
    rows = []
    with args.manifest.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    wanted = {s for s in args.scenes.split(",") if s}
    if wanted:
        rows = [r for r in rows if r["sample_id"] in wanted]
    if args.limit:
        rows = rows[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    print(
        f"{len(rows)} scenes, year {args.year}, size {args.size}, "
        f"{args.workers} workers -> {args.out}",
        flush=True,
    )
    tasks = [
        {
            "row": row,
            "aef_root": args.aef_root,
            "out_root": args.out,
            "zarr_root": args.zarr_root,
            "year": args.year,
            "size": args.size,
            "force": args.force,
        }
        for row in rows
    ]
    done = cached = failed = 0
    started = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(_worker, task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if result["status"] == "failed":
                failed += 1
                print(
                    f"[{index}/{len(tasks)}] FAILED {result['scene']}: {result['error']}",
                    flush=True,
                )
            elif result["status"] == "cached":
                cached += 1
                print(f"[{index}/{len(tasks)}] cached {result['scene']}", flush=True)
            else:
                done += 1
                print(
                    f"[{index}/{len(tasks)}] {result['scene']}: {result['chips']} chips "
                    f"{result['seconds']}s valid {result['valid_sample_share']}",
                    flush=True,
                )
    print(
        f"done written={done} cached={cached} failed={failed} elapsed={time.time() - started:.0f}s",
        flush=True,
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
