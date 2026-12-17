#!/usr/bin/env python3
"""P0.2 numerical, NoData and geometric audit of the OE128 T8 cache.

Checks the int8 quadratic AEF dequantization, NoData handling and once-only
decode path; verifies every scene sidecar/cache hash; audits oriented chip
corners against the cached 16x16 sample grid; and writes a few RGB+OE PCA
overlay PNGs (train/validation scenes only).  CPU-only, read-only on the cache.

    PYTHONPATH=src:workers/lim/src workers/lim/.venv/bin/python \
        scripts/t8_oe128_audit.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO / "src", REPO / "workers/lim/src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from lim_worker.arms import AEF_NODATA, decode_aef  # noqa: E402
from lim_worker.t8 import T8AefChips  # noqa: E402

from rs_backbone_eval.gf2_chips import grid  # noqa: E402

DEFAULT_MANIFEST = (
    "/geodata/rs-eval/data/manifests/T8/"
    "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85.jsonl"
)
DEFAULT_CACHE = "/home/yzhong/rs-eval-cache/t8-olmoearth2017-v1/extract"
DEFAULT_SCENE_ROOT = "/geodata/Five-Billion-Pixels"
OUT_DIR = Path("/home/yzhong/rs-eval/audits/t8_oe128_v2_2026-12-17")
OVERLAY_DIR = OUT_DIR / "p0_2_overlays"
CHIP = 224
SIZE = 16
DIMS = 128
TEST_CODES = (-128, -127, -64, 0, 64, 127)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _reference_decode(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = q != AEF_NODATA
    values = np.where(valid, q, np.nan).astype(np.float32)
    values = np.sign(values) * (np.abs(values) / 127.5) ** 2
    return values, valid


def numerical_audit() -> dict:
    import torch

    # Per-code table: 128 identical bands so a cell is valid/invalid uniformly.
    per_code = {}
    for code in TEST_CODES:
        codes = np.full((1, DIMS, SIZE, SIZE), code, dtype=np.int8)
        with torch.no_grad():
            features, valid = decode_aef(torch.from_numpy(codes))
        ref_values, ref_valid = _reference_decode(codes)
        features_np = features.numpy()
        valid_np = valid.numpy()
        finite = np.isfinite(ref_values)
        worker_valid_cells = valid_np[:, 0] > 0.5
        ref_valid_cells = ref_valid.all(axis=1)
        valid_mask = np.broadcast_to(worker_valid_cells[:, None], features_np.shape)
        ref_clean = np.nan_to_num(ref_values, nan=0.0)
        matches_reference = bool(
            np.array_equal(worker_valid_cells, ref_valid_cells)
            and np.allclose(features_np[valid_mask], ref_clean[valid_mask], atol=1e-6)
            and np.all(features_np[~valid_mask] == 0)
        )
        per_code[str(code)] = {
            "reference_valid_fraction": float(ref_valid_cells.mean()),
            "reference_value": float(ref_values[finite][0]) if finite.any() else None,
            "worker_valid_fraction": float(worker_valid_cells.mean()),
            "worker_value": float(features_np[0, 0, 0, 0]),
            "worker_zero_where_invalid": bool(np.all(features_np[~valid_mask] == 0)),
            "matches_reference": matches_reference,
        }

    rng = np.random.default_rng(20261217)
    codes = rng.choice(np.array(TEST_CODES, dtype=np.int8), size=(2, DIMS, SIZE, SIZE))
    with torch.no_grad():
        features, valid = decode_aef(torch.from_numpy(codes))
    ref_values, ref_valid = _reference_decode(codes)
    features_np = features.numpy()
    valid_bool = valid.numpy()[:, 0].astype(bool)
    all_valid_cells = ref_valid.all(axis=1)
    partial_nodata_cells = (~ref_valid).any(axis=1) & (~(~ref_valid).all(axis=1))
    worker_valid = valid_bool
    all_mask = np.broadcast_to(all_valid_cells[:, None], features_np.shape)
    invalid_mask = np.broadcast_to(~valid_bool[:, None], features_np.shape)
    full_valid_match = bool(
        np.allclose(
            features_np[all_mask],
            np.nan_to_num(ref_values, nan=0.0)[all_mask],
            atol=1e-6,
        )
    )
    invalid_match = bool(np.all(features_np[invalid_mask] == 0))
    float_rejected = False
    try:
        decode_aef(torch.zeros(1, DIMS, SIZE, SIZE, dtype=torch.float32))
    except TypeError:
        float_rejected = True
    return {
        "formula": "valid = q != -128 (cell valid iff all bands valid); "
        "values = sign(q) * (|q| / 127.5) ** 2; invalid cells zeroed",
        "test_codes": list(TEST_CODES),
        "per_code": per_code,
        "random_mixed": {
            "all_valid_cells": int(all_valid_cells.sum()),
            "partial_nodata_cells": int(partial_nodata_cells.sum()),
            "worker_valid_cells": int(worker_valid.sum()),
            "full_valid_values_match_reference": full_valid_match,
            "invalid_cells_zero": invalid_match,
            "worker_marks_partial_nodata_cells_invalid": bool(
                np.array_equal(worker_valid, all_valid_cells)
            ),
        },
        "float_input_rejected_to_prevent_double_decode": float_rejected,
    }


def cache_audit(cache_root: Path, manifest: Path) -> tuple[dict, list[dict]]:
    rows = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    scene_reports = []
    total_chips = 0
    total_nodata_cells = 0
    total_partial_cells = 0
    total_valid_cells = 0
    valid_fractions = []
    bad = []
    for row in sorted(rows, key=lambda r: r["sample_id"]):
        scene = row["sample_id"]
        directory = cache_root / scene
        summary_path = directory / "summary.json"
        sidecar_path = directory / "olmoearth_chips.json"
        cache_path = directory / "olmoearth_chips.npy"
        chips_path = directory / "chips.npz"
        if not all(p.is_file() for p in (summary_path, sidecar_path, cache_path, chips_path)):
            bad.append({"scene": scene, "error": "missing cache files"})
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        checks = {
            "year_2017": int(summary.get("aef_year", -1)) == 2017,
            "source_olmoearth": summary.get("embedding_source") == "olmoearth",
            "dim_128": int(summary.get("embedding_dim", 0)) == DIMS,
            "cache_version": sidecar.get("cache_version") == 5,
            "convention": sidecar.get("convention") == "row0,col0,row1,col1",
            "cache_sha": sidecar.get("cache_sha256") == _sha256(cache_path),
            "chips_sha": (sidecar.get("source") or {}).get("chips", {}).get("sha256")
            == _sha256(chips_path),
        }
        arr = np.load(cache_path, mmap_mode="r")
        checks["shape"] = tuple(arr.shape[1:]) == (DIMS, SIZE, SIZE)
        checks["dtype"] = arr.dtype == np.int8
        checks["shape_matches_summary"] = len(arr) == int(summary.get("chips", -1))
        if not all(checks.values()):
            bad.append({"scene": scene, "checks": checks})
            continue
        # Scan the cache for NoData and value-range integrity.
        nodata_any = 0
        nodata_partial = 0
        valid_count = 0
        chip_valid = np.empty(len(arr), dtype=np.float32)
        for start in range(0, len(arr), 64):
            block = np.asarray(arr[start : start + 64])
            nodata = block == AEF_NODATA
            any_cell = nodata.any(axis=1)
            all_cell = nodata.all(axis=1)
            nodata_any += int(any_cell.sum())
            nodata_partial += int((any_cell & ~all_cell).sum())
            cell_valid = ~any_cell
            valid_count += int(cell_valid.sum())
            chip_valid[start : start + len(block)] = cell_valid.mean(axis=(1, 2))
            if int(block.min()) < -128 or int(block.max()) > 127:
                bad.append({"scene": scene, "error": "int8 value out of range"})
        total_chips += len(arr)
        total_nodata_cells += nodata_any
        total_partial_cells += nodata_partial
        total_valid_cells += valid_count
        valid_fractions.append(
            {
                "scene": scene,
                "chips": int(len(arr)),
                "min_chip_valid_fraction": round(float(chip_valid.min()), 6),
                "mean_chip_valid_fraction": round(float(chip_valid.mean()), 6),
                "max_chip_valid_fraction": round(float(chip_valid.max()), 6),
                "nodata_cells": nodata_any,
                "partial_nodata_cells": nodata_partial,
            }
        )
        scene_reports.append(
            {
                "scene": scene,
                "split": row.get("split"),
                "checks": checks,
                "summary_valid_sample_share": summary.get("valid_sample_share"),
            }
        )
    total_cells = max(total_chips * SIZE * SIZE, 1)
    report = {
        "manifest": str(manifest),
        "manifest_sha256": _sha256(manifest),
        "cache_root": str(cache_root),
        "n_manifest_scenes": len(rows),
        "n_scenes_checked": len(scene_reports),
        "n_bad_scenes": len(bad),
        "bad_scenes": bad,
        "total_chips": total_chips,
        "total_cells": total_chips * SIZE * SIZE,
        "nodata_cells": total_nodata_cells,
        "partial_nodata_cells": total_partial_cells,
        "valid_cell_fraction": round(float(total_valid_cells / total_cells), 6),
        "scenes_with_valid_below_one": [
            item for item in valid_fractions if item["min_chip_valid_fraction"] < 1.0
        ],
        "sample_decode_values": _sample_decode_stats(rows, cache_root),
    }
    return report, rows


def _sample_decode_stats(rows: list[dict], cache_root: Path) -> dict:
    """Decode a few real cache chips via worker and compare with reference."""
    import torch

    mismatches = 0
    checked_chips = 0
    finite_norms = []
    near_zero = 0
    total = 0
    no_valid_chips = 0
    for row in rows:
        if row.get("split") not in ("train", "validation"):
            continue
        path = cache_root / row["sample_id"] / "olmoearth_chips.npy"
        arr = np.load(path, mmap_mode="r")
        # first, middle and last chips give a deterministic spread
        for index in (0, len(arr) // 2, len(arr) - 1):
            raw = np.array(arr[index], dtype=np.int8)
            with torch.no_grad():
                features, valid = decode_aef(torch.from_numpy(raw[None]))
            ref_values, ref_valid = _reference_decode(raw[None])
            cell_valid = ref_valid[0].all(axis=0)
            if not np.array_equal(valid.numpy()[0, 0] > 0.5, cell_valid):
                mismatches += 1
            if cell_valid.any():
                f = features.numpy()[0][:, cell_valid]
                r = ref_values[0][:, cell_valid]
                if not np.allclose(f, r, atol=1e-6):
                    mismatches += 1
                norms = np.linalg.norm(f, axis=0)
                finite_norms.append(float(np.mean(norms)))
                near_zero += int((np.abs(f) < 1e-6).sum())
                total += int(f.size)
            else:
                no_valid_chips += 1
            checked_chips += 1
        if checked_chips >= 36:
            break
    return {
        "checked_chips": checked_chips,
        "mismatch_count": mismatches,
        "no_valid_chips": no_valid_chips,
        "mean_valid_l2_norm": round(float(np.mean(finite_norms)), 6) if finite_norms else None,
        "near_zero_fraction": round(near_zero / max(total, 1), 6),
    }


def sample_points(corners: np.ndarray, size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    coords = (np.arange(size, dtype=np.float64) + 0.5) / size
    u = coords[None, :]
    v = coords[:, None]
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


def _stretch(rgb: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rgb, dtype=np.float32)
    for channel in range(rgb.shape[-1]):
        lo, hi = np.percentile(rgb[..., channel], [2, 98])
        out[..., channel] = np.clip((rgb[..., channel] - lo) / max(hi - lo, 1e-6), 0, 1)
    return out


def _pca_rgb(features: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Top-3 PCA over valid spatial cells -> 0..1 RGB at the native 16x16 grid."""
    bands, h, w = features.shape
    flat = features.reshape(bands, -1).astype(np.float32)
    keep = valid.reshape(-1).astype(bool)
    if keep.sum() < 3:
        return np.zeros((h, w, 3), dtype=np.float32)
    x = flat[:, keep]
    x = x - x.mean(axis=1, keepdims=True)
    u, _, _ = np.linalg.svd(x, full_matrices=False)
    basis = u[:, : min(3, u.shape[1])]
    if basis.shape[1] < 3:
        basis = np.pad(basis, ((0, 0), (0, 3 - basis.shape[1])))
    comps = (basis.T @ (flat - flat[:, keep].mean(axis=1, keepdims=True))).reshape(3, h, w)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for k in range(3):
        vals = comps[k][valid.astype(bool)]
        lo, hi = np.percentile(vals, [2, 98]) if len(vals) else (0.0, 1.0)
        rgb[..., k] = np.clip((comps[k] - lo) / max(float(hi - lo), 1e-6), 0, 1)
    rgb[~valid.astype(bool)] = 0
    return rgb


def geometry_audit(
    rows: list[dict],
    cache_root: Path,
    scene_root: Path,
    overlay_dir: Path,
) -> dict:
    validation = [r for r in rows if r.get("split") == "validation"]
    # Pick five validation scenes by label composition in the centre chip;
    # only train/validation scenes are ever used for this survey.
    selected_rows = []
    scored = []
    for row in validation:
        scene = row["sample_id"]
        with np.load(cache_root / scene / "chips.npz") as payload:
            origins = payload["origins"]
            corners = payload["corners"].astype(np.float64)
        index = len(origins) // 2
        origin = origins[index].astype(int)
        try:
            import rasterio
            from rasterio.windows import Window

            with rasterio.open(scene_root / row["label_path"]) as source:
                label = source.read(1, window=Window(int(origin[0]), int(origin[1]), CHIP, CHIP))
            scored.append((row, index, int(origin[0]), int(origin[1]), label, corners))
        except Exception:  # noqa: BLE001 - missing scene should be reported below
            scored.append((row, index, int(origin[0]), int(origin[1]), None, corners))
    # Prefer scenes with contrasting class mixes: water/built-up/bareland/edge.
    priority = [
        lambda label: np.isin(label, [11, 13, 14, 15]).mean(),
        lambda label: np.isin(label, [1, 12, 18, 19, 20, 21, 22, 23, 24]).mean(),
        lambda label: np.isin(label, [16, 17]).mean(),
        lambda label: len(np.unique(label)),
    ]
    used: set[str] = set()
    for scorer in priority:
        best = None
        for item in scored:
            row, index, col, row0, label, corners = item
            if row["sample_id"] in used:
                continue
            score = -1.0 if label is None else float(scorer(label))
            if best is None or score > best[0]:
                best = (score, item)
        if best is not None:
            used.add(best[1][0]["sample_id"])
            selected_rows.append(best[1])
    for item in scored:
        if len(selected_rows) >= 5:
            break
        if item[0]["sample_id"] not in used:
            used.add(item[0]["sample_id"])
            selected_rows.append(item)

    overlay_dir.mkdir(parents=True, exist_ok=True)
    scene_reports = []
    overall = {
        "chips_checked": 0,
        "origins_unique_violations": 0,
        "corners_shape_violations": 0,
        "orientation_violations": 0,
        "sample_points_outside_window": 0,
        "out_of_bounds_not_nodata": 0,
        "grid_missing_origins": 0,
        "cache_vs_worker_item_mismatches": 0,
    }
    for row, index, col, row0, _label, _corners in selected_rows:
        scene = row["sample_id"]
        with np.load(cache_root / scene / "chips.npz") as payload:
            origins = payload["origins"].astype(np.int64)
            windows_raw = payload["windows_raw"].astype(np.int64)
            corners_all = payload["corners"].astype(np.float64)
        summary = json.loads((cache_root / scene / "summary.json").read_text(encoding="utf-8"))
        grid_info = summary.get("grid") or {}
        width, height = int(grid_info.get("width", 0)), int(grid_info.get("height", 0))
        x0, y0 = [float(v) for v in (grid_info.get("origin") or [0.0, 0.0])]
        res = float(grid_info.get("res_m", 10.0))
        expected = set(grid(width, height, CHIP))
        origins_set = {(int(c), int(r)) for c, r in origins}
        overall["grid_missing_origins"] += max(0, len(expected - origins_set))
        unique_violations = len(origins) - len(origins_set)
        overall["origins_unique_violations"] += unique_violations
        if corners_all.shape != (len(origins), 4, 2):
            overall["corners_shape_violations"] += 1
        xs, ys = sample_points(corners_all)
        cols = np.floor((xs - x0) / res).astype(np.int64)
        rows_px = np.floor((y0 - ys) / res).astype(np.int64)
        in_grid = (cols >= 0) & (cols < width) & (rows_px >= 0) & (rows_px < height)
        # All sample points for each chip must lie inside its raw window.
        c0 = windows_raw[:, 1][:, None, None]
        c1 = windows_raw[:, 3][:, None, None]
        r0 = windows_raw[:, 0][:, None, None]
        r1 = windows_raw[:, 2][:, None, None]
        inside_window = (cols >= c0) & (cols < c1) & (rows_px >= r0) & (rows_px < r1)
        sample_outside = int((in_grid & ~inside_window).sum())
        overall["sample_points_outside_window"] += sample_outside
        # Orientation: TL/TR/BL/BR should form a positive-area quad, top above bottom.
        v_top = corners_all[:, 1] - corners_all[:, 0]
        v_left = corners_all[:, 2] - corners_all[:, 0]
        area = v_top[:, 0] * v_left[:, 1] - v_top[:, 1] * v_left[:, 0]
        top_y = 0.5 * (corners_all[:, 0, 1] + corners_all[:, 1, 1])
        bottom_y = 0.5 * (corners_all[:, 2, 1] + corners_all[:, 3, 1])
        # Corners are TL, TR, BL, BR in UTM (y up): the left edge points south,
        # so a valid quad has negative signed area and top above bottom.
        orientation_bad = int(((area >= 0) | (top_y <= bottom_y)).sum())
        overall["orientation_violations"] += orientation_bad
        overall["chips_checked"] += len(origins)
        # Check out-of-grid samples are stored as NoData in the cache.
        cache = np.load(cache_root / scene / "olmoearth_chips.npy", mmap_mode="r")
        out_of_bounds = ~in_grid
        if out_of_bounds.any():
            for chip_i in np.where(out_of_bounds.any(axis=(1, 2)))[0]:
                block = np.asarray(cache[chip_i])
                cell = block[:, out_of_bounds[chip_i]]
                if not np.all(cell == AEF_NODATA):
                    overall["out_of_bounds_not_nodata"] += 1
        dataset = T8AefChips(
            Path(scene_root),
            [row],
            aef_root=cache_root,
            mode="real",
            aef_year=2017,
            aef_size=SIZE,
            source="olmoearth",
            dims=DIMS,
            bands=4,
            chip=CHIP,
        )
        dataset.set_chips(dataset.full_grid())
        # Verify one central and one edge chip go through the real dataset API.
        central_index = None
        edge_index = None
        for pos, chip in enumerate(dataset.chips):
            if chip.col == int(origins[index][0]) and chip.row == int(origins[index][1]):
                central_index = pos
            if (chip.col == 0 or chip.row == 0) and edge_index is None:
                edge_index = pos
        check_indices = [i for i in (central_index, edge_index) if i is not None]
        for pos in check_indices:
            item = dataset[pos]
            chip = dataset.chips[pos]
            mapping = {(int(c), int(r)): k for k, (c, r) in enumerate(origins)}
            k = mapping[(chip.col, chip.row)]
            if item["aef"].dtype != np.int8 or not np.array_equal(
                item["aef"], np.asarray(cache[k])
            ):
                overall["cache_vs_worker_item_mismatches"] += 1
        # Central chip cache 16x16 PCA + GF2 RGB overlay.
        import torch

        raw_center = np.asarray(cache[index])
        features, valid = decode_aef(torch.from_numpy(raw_center[None]))
        features_np = features.numpy()[0]
        valid_np = valid.numpy()[0, 0] > 0.5
        pca = _pca_rgb(features_np, valid_np)
        overlap = valid_np.mean()
        overlay_path = overlay_dir / f"{scene}__chip{index}.png"
        try:
            import rasterio
            from rasterio.windows import Window

            with rasterio.open(scene_root / row["image_paths"][0]) as source:
                image = source.read(window=Window(col, row0, CHIP, CHIP)).astype(np.float32)
            rgb = _stretch(np.moveaxis(image[[2, 1, 0]], 0, -1))
            rgb_img = Image.fromarray((rgb * 255).astype(np.uint8))
            pca_img = Image.fromarray((pca * 255).astype(np.uint8)).resize(
                (CHIP, CHIP), Image.BICUBIC
            )
            blend = Image.blend(rgb_img, pca_img, 0.5)
            canvas = Image.new("RGB", (CHIP * 3, CHIP))
            canvas.paste(rgb_img, (0, 0))
            canvas.paste(pca_img, (CHIP, 0))
            canvas.paste(blend, (CHIP * 2, 0))
            canvas.save(overlay_path)
            overlay_written = True
        except Exception:  # noqa: BLE001 - overlay is best-effort visual QC
            overlay_written = False
        scene_reports.append(
            {
                "scene": scene,
                "split": row.get("split"),
                "chips": int(len(origins)),
                "unique_origins": unique_violations == 0,
                "grid_missing_origins": max(0, len(expected - origins_set)),
                "orientation_violations": orientation_bad,
                "sample_points_outside_window": sample_outside,
                "central_chip": {
                    "index": int(index),
                    "col": col,
                    "row": row0,
                    "rotation_deg": round(
                        float(
                            abs(
                                np.degrees(
                                    np.arctan2(
                                        (corners_all[index, 1, 1] - corners_all[index, 0, 1]),
                                        (corners_all[index, 1, 0] - corners_all[index, 0, 0]),
                                    )
                                )
                            )
                        ),
                        3,
                    ),
                    "valid_cell_fraction": round(float(overlap), 6),
                    "nodata_cells": int((~valid_np).sum()),
                },
                "edge_chip_checked": edge_index is not None,
                "overlay_png": str(overlay_path) if overlay_written else None,
                "overlay_panels": ["GF2 RGB", "OE128 PCA (16x16 -> 224)", "50/50 blend"],
            }
        )
    return {"overall": overall, "scenes": scene_reports}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=Path(DEFAULT_MANIFEST))
    ap.add_argument("--cache-root", type=Path, default=Path(DEFAULT_CACHE))
    ap.add_argument("--scene-root", type=Path, default=Path(DEFAULT_SCENE_ROOT))
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    numerical = numerical_audit()
    cache_report, rows = cache_audit(args.cache_root, args.manifest)
    geometry = geometry_audit(rows, args.cache_root, args.scene_root, OVERLAY_DIR)
    try:
        git_commit = os.popen("git -C . rev-parse HEAD").read().strip()
    except Exception:  # noqa: BLE001
        git_commit = ""
    report = {
        "format": "t8-p0.2-oe128-audit-v1",
        "manifest": str(args.manifest),
        "manifest_sha256": _sha256(args.manifest),
        "cache_root": str(args.cache_root),
        "git_commit": git_commit,
        "decode_aef_source_sha256": _sha256_text(
            (REPO / "workers/lim/src/lim_worker/arms.py").read_text(encoding="utf-8")
        ),
        "numerical": numerical,
        "cache": cache_report,
        "geometry": geometry,
    }
    path = out_dir / "p0_2_oe128_audit.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"numerical all_ok={all(v['matches_reference'] for v in numerical['per_code'].values())} "
        f"float_rejected={numerical['float_input_rejected_to_prevent_double_decode']}"
    )
    print(
        f"cache scenes={cache_report['n_scenes_checked']}/{cache_report['n_manifest_scenes']} "
        f"bad={cache_report['n_bad_scenes']} chips={cache_report['total_chips']} "
        f"valid_cell_fraction={cache_report['valid_cell_fraction']} "
        f"partial_nodata_cells={cache_report['partial_nodata_cells']} "
        f"decode_checked={cache_report['sample_decode_values']}"
    )
    print("geometry overall=", json.dumps(geometry["overall"], ensure_ascii=False))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
