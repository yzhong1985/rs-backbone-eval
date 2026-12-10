#!/usr/bin/env python3
"""T8 (FBP) x AEF re-chip: rebuild ``chips.npz`` at another chip edge, reuse the rest.

The 224 px extraction tree (scripts/t8_aef_extract.py) is immutable and actively
used by running experiments, so a 512 px protocol cannot rewrite it in place.
This tool writes a *separate* tree that keeps the per-scene ``aef10.tif``,
``label10.tif`` and ``coverage.tif`` (hardlinked, same bytes) and replaces only
the chip products:

* ``chips.npz``  - ``origins``/``windows_raw``/``windows_corr`` on the new grid;
* ``summary.json`` - the source record plus a ``rechip`` block (chip edge, source
  tree, source ``chips.npz`` hash, tool fingerprint) with the chip-count fields
  and the ``chips.npz`` size/hash updated.

The window math is not reimplemented: corner enumeration, RPC corner transform
inputs, DEM tile selection, window construction and offset shifting all come
from ``t8_aef_extract`` (module level, shared with the original pipeline), so a
convention fix lands in both trees. The recorded per-scene geolocation offset is
chip-size independent and is reused verbatim for ``windows_corr`` (which stays
diagnostic-only; the arms read ``windows_raw``).

Run with the runtime extras (CPU only, GDAL CLI required)::

    uv run --with rasterio python scripts/t8_aef_rechip.py \
        --source /home/yzhong/rs-eval-cache/t8-aef2017/extract \
        --dest /home/yzhong/rs-eval-cache/t8-aef2017-512/extract \
        --fbp-root "$RS_EVAL_FBP_ROOT" --manifest <T8 manifest jsonl> --chip 512

Afterwards build the chip cache in the new tree with
``scripts/t8_aef_chip_cache.py --extract-root <dest>`` (chip-size agnostic) and
point ``RS_EVAL_T8_AEF_ROOT`` at it for the 512 runs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # noqa: E402 - rs_backbone_eval.gf2_chips
from fbp_rpc_vrt import build_vrt, parse_rpb, rpc_metadata  # noqa: E402
from t8_aef_extract import (  # noqa: E402
    apply_offset,
    chip_corner_lines,
    dem_vrt_for,
    windows_from_corners,
)

from rs_backbone_eval.gf2_chips import AEF_LABEL_FILTER_VERSION, grid  # noqa: E402

RECHIP_VERSION = "t8-aef-rechip-2026-12-10f"
CARRIED_PRODUCTS = ("aef10.tif", "label10.tif", "coverage.tif")
LABEL_FILTER_FRACTION = 0.5
LABEL_FILTER_CLASSES = 2


def _run(cmd: list[str], stdin: str | None = None) -> str:
    proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True, check=True)
    return proc.stdout


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink (cheap, same bytes); copy only across filesystems."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def rechip_scene(
    scene: str,
    *,
    source: Path,
    dest: Path,
    fbp_root: Path,
    dem_dir: Path | None,
    chip: int,
    stride: int | None,
    manifest_row: dict,
    work_root: Path,
    force: bool,
) -> tuple[str, int, str]:
    """Return ``(scene, chips, action)``; action is written/cached/failed."""
    import rasterio

    src_dir = source / scene
    summary_path = src_dir / "summary.json"
    src_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    dst_dir = dest / scene
    dst_chips = dst_dir / "chips.npz"
    dst_summary = dst_dir / "summary.json"

    def done_record() -> dict:
        return {
            "chip_size": chip,
            "stride": stride,
            "source_extract": str(source.resolve()),
            "source_chips_sha256": _sha256(src_dir / "chips.npz"),
            "source_label_sha256": _sha256(fbp_root / manifest_row["label_path"]),
            "label_filter_version": AEF_LABEL_FILTER_VERSION,
            "rechip_version": RECHIP_VERSION,
        }

    def products_match(directory: Path, summary: dict) -> bool:
        products = summary.get("products_sha256") or {}
        for name in (*CARRIED_PRODUCTS, "chips.npz"):
            path = directory / name
            if name not in products or not path.is_file() or _sha256(path) != products[name]:
                return False
        return True

    # Verify the source against its summary BEFORE any cached return: a source
    # TIFF replaced without updating the summary must not keep serving an old
    # target, and a missing/half-written source must fail closed (review
    # 2026-12-10 round 3 P2).
    if not products_match(src_dir, src_summary):
        raise RuntimeError(f"{scene}: source products do not match summary.json")
    source_chips_sha = _sha256(src_dir / "chips.npz")
    label_path = fbp_root / manifest_row["label_path"]
    source_label_sha = _sha256(label_path)
    if dst_chips.is_file() and dst_summary.is_file() and not force:
        cache_ok = True
        for name in CARRIED_PRODUCTS:
            if not (dst_dir / name).is_file():
                cache_ok = False
                break
        if cache_ok:
            try:
                dst_record = json.loads(dst_summary.read_text(encoding="utf-8"))
                recorded = dst_record["rechip"]
            except (OSError, ValueError, KeyError):
                cache_ok = False
            else:
                cache_ok = (
                    recorded.get("chip_size") == chip
                    and recorded.get("stride") == stride
                    and recorded.get("rechip_version") == RECHIP_VERSION
                    and recorded.get("source_extract") == str(source.resolve())
                    and recorded.get("source_chips_sha256") == source_chips_sha
                    and recorded.get("source_label_sha256") == source_label_sha
                    and products_match(dst_dir, dst_record)
                )
                if cache_ok:
                    # The inherited TIFFs must be the CURRENT source products, not
                    # merely consistent with the target's own old summary. A source
                    # aef10.tif replaced together with its summary used to pass the
                    # old check (review 2026-12-10 P1).
                    src_products = src_summary.get("products_sha256") or {}
                    dst_products = dst_record.get("products_sha256") or {}
                    cache_ok = all(
                        dst_products.get(name) == src_products.get(name)
                        for name in CARRIED_PRODUCTS
                    )
        if cache_ok:
            with np.load(dst_chips) as payload:
                return scene, len(payload["origins"]), "cached"

    if force:
        for name in (*CARRIED_PRODUCTS, "chips.npz"):
            (dst_dir / name).unlink(missing_ok=True)
        dst_summary.unlink(missing_ok=True)

    work = work_root / f".work-{scene}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    work.mkdir(parents=True, exist_ok=True)
    try:
        grid_info = src_summary["grid"]
        width, height = int(grid_info["width"]), int(grid_info["height"])
        res = float(grid_info["res_m"])
        x0, y0 = (float(v) for v in grid_info["origin"])
        srs = str(grid_info["srs"])
        zone = int(srs.split("EPSG:326")[1])
        offset = src_summary.get("offset") or {}
        dc, dr = int(offset.get("dc", 0)), int(offset.get("dr", 0))
        dem = dem_dir if dem_dir is not None else Path(src_summary["inputs"]["dem_dir"])

        image = fbp_root / manifest_row["image_paths"][0]
        rpb = fbp_root / "Coordinate_files" / f"{scene}.rpb"
        values = parse_rpb(rpb.read_text(encoding="utf-8", errors="ignore"))
        meta = rpc_metadata(values)
        with rasterio.open(image) as ds:
            img_w, img_h, img_bands, img_dtype = ds.width, ds.height, ds.count, ds.dtypes[0]
        scene_vrt = work / "scene.vrt"
        scene_vrt.write_text(
            build_vrt(meta, image.resolve(), img_w, img_h, img_bands, img_dtype),
            encoding="utf-8",
        )

        # The DEM must cover the RPC footprints of the chip corners, which sit on
        # the recorded grid extent (same selection math as the original warp).
        te = (x0, y0 - height * res, x0 + width * res, y0)
        dem_vrt, _ = dem_vrt_for(te, zone=zone, dem_dir=dem, work=work)

        chips = grid(img_w, img_h, chip, stride)
        out_xy = _run(
            ["gdaltransform", "-rpc", "-to", f"RPC_DEM={dem_vrt}", "-t_srs", srs, str(scene_vrt)],
            stdin="\n".join(chip_corner_lines(chips, chip)),
        )
        corners = np.array(
            [[float(v) for v in line.split()[:2]] for line in out_xy.strip().splitlines()]
        ).reshape(len(chips), 4, 2)
        transform6 = (res, 0.0, x0, 0.0, -res, y0)
        windows = windows_from_corners(corners, transform6, width, height)
        windows_corr = apply_offset(windows, dc, dr, width, height)

        dst_dir.mkdir(parents=True, exist_ok=True)
        for name in CARRIED_PRODUCTS:
            (dst_dir / name).unlink(missing_ok=True)
            _link_or_copy(src_dir / name, dst_dir / name)
        # Per-chip label statistics for the paper's training-tile filter
        # (>50% annotated and >=2 classes), computed on the RAW label window
        # (col, row, chip, chip) that training actually reads. The old version
        # used the axis-aligned AEF bbox on label10.tif, so a class outside a
        # rotated chip could pass the ">=2 classes" test and change the sample
        # set (review 2026-12-10 P2).
        label_path = fbp_root / manifest_row["label_path"]
        with rasterio.open(label_path) as labels:
            label_image = labels.read(1)
        label_fraction = np.zeros(len(chips), dtype=np.float32)
        label_classes = np.zeros(len(chips), dtype=np.uint8)
        for index, (col, row) in enumerate(chips):
            patch = label_image[row : row + chip, col : col + chip]
            labeled = patch[patch > 0]
            if labeled.size:
                label_fraction[index] = labeled.size / patch.size
                label_classes[index] = len(np.unique(labeled))
        keep = (label_fraction > LABEL_FILTER_FRACTION) & (label_classes >= LABEL_FILTER_CLASSES)
        np.savez_compressed(
            dst_chips,
            origins=np.array(chips, dtype=np.int32),
            windows_raw=windows.astype(np.int32),
            windows_corr=windows_corr.astype(np.int32),
            corners=corners.astype(np.float64),
            label_fraction=label_fraction,
            label_classes=label_classes,
            label_filter_version=np.array(AEF_LABEL_FILTER_VERSION, dtype=np.int16),
            chip_size=np.array(chip, dtype=np.int16),
        )
        empty_windows = int(
            ((windows[:, 2] <= windows[:, 0]) | (windows[:, 3] <= windows[:, 1])).sum()
        )

        summary = dict(src_summary)
        summary["windows"] = len(chips)
        summary["empty_windows"] = empty_windows
        summary["products_bytes"]["chips.npz"] = dst_chips.stat().st_size
        summary["products_sha256"]["chips.npz"] = _sha256(dst_chips)
        summary["rechip"] = {
            **done_record(),
            "label_filter": {
                "fraction_gt": LABEL_FILTER_FRACTION,
                "classes_ge": LABEL_FILTER_CLASSES,
                "stats": "raw_label_window",
                "version": AEF_LABEL_FILTER_VERSION,
                "kept": int(keep.sum()),
                "total": int(len(keep)),
            },
        }
        tmp = dst_dir / "summary.json.tmp"
        tmp.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        os.replace(tmp, dst_summary)
        return scene, len(chips), "written"
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--source", type=Path, default=Path("/home/yzhong/rs-eval-cache/t8-aef2017/extract")
    )
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--fbp-root", type=Path, default=Path(os.environ.get("RS_EVAL_FBP_ROOT", "")))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--chip", type=int, default=512)
    ap.add_argument(
        "--stride",
        type=int,
        default=None,
        help="test-grid stride; e.g. 256 for 50%% overlap. Includes the non-overlap starts.",
    )
    ap.add_argument("--dem-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--scenes", type=str, default="", help="comma-separated sample_id filter")
    ap.add_argument("--work", type=Path, default=Path("/tmp/opencode/t8-rechip-work"))
    args = ap.parse_args()
    if not args.fbp_root:
        ap.error("--fbp-root is required (or set RS_EVAL_FBP_ROOT)")
    if args.chip not in (224, 512):
        ap.error("--chip must be 224 or 512 (the registry only declares these)")
    if args.stride is not None and not 0 < args.stride <= args.chip:
        ap.error("--stride must be in (0, --chip]")
    source = args.source.resolve()
    dest = args.dest.resolve()
    if dest == source or source in dest.parents or dest in source.parents:
        ap.error(
            f"--dest {dest} overlaps --source {source}; re-chip must write a separate tree "
            "(symlink aliases are resolved before this check)"
        )

    rows = {}
    with args.manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[row["sample_id"]] = row
    scenes = sorted(rows) if not args.scenes else sorted(s for s in args.scenes.split(",") if s)
    missing = [s for s in scenes if s not in rows]
    if missing:
        ap.error(f"scenes not in the manifest: {missing}")

    args.work.mkdir(parents=True, exist_ok=True)
    print(
        f"{len(scenes)} scenes, chip {args.chip}, stride {args.stride}, {source} -> {dest}",
        flush=True,
    )
    written = cached = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                rechip_scene,
                scene,
                source=source,
                dest=dest,
                fbp_root=args.fbp_root,
                dem_dir=args.dem_dir,
                chip=args.chip,
                stride=args.stride,
                manifest_row=rows[scene],
                work_root=args.work,
                force=args.force,
            )
            for scene in scenes
        ]
        for i, future in enumerate(futures, 1):
            scene, count, action = future.result()
            written += int(action == "written")
            cached += int(action == "cached")
            if action != "cached":
                print(f"[{i}/{len(scenes)}] {scene}: {count} chips {action}", flush=True)
    print(f"done: {written} written, {cached} cached, {len(scenes)} scenes", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
