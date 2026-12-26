"""Shared T16 AEF grid identity checks (extractor and training read path).

The T16 extractor stores the tile affine (``transform``) and pixel
``window`` together with the AEF code grid; both are the cache's geometric
identity.  The training worker validates the same fields before using an
``.npz``: a cached grid whose source tile moved (e.g. the longitude origin
changed by 0.05 degrees) must be re-extracted, never accepted silently under
the same ``sample_id`` (review P1 2026-12-23).

Two grid modes are supported:
* ``fixed64`` - the original 64x64 grid over every 1024 tile;
* ``native10m`` - a variable ``H x W`` grid aligned to the tile axes at ~10 m
  ground spacing (derived from the tile transform/window), preserving the
  source AEF 10 m sampling for both regions.

Pure Python on purpose: the control-plane manifest builder and the extractor
script must not import torch/rasterio for metadata checks.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

AEF_DIM = 64
AEF_SIZE = 64
AEF_GRID_FIXED64 = "fixed64"
AEF_GRID_NATIVE10M = "native10m"
AEF_GRIDS = (AEF_GRID_FIXED64, AEF_GRID_NATIVE10M)
NATIVE10M_RESOLUTION_M = 10.0
METERS_PER_DEG_LAT = 111_320.0
NODATA = -128
TRANSFORM_ATOL = 1e-9
_SOURCE_YEAR_RE = re.compile(r"t16-aef(20\d{2})")


def _files(payload: Any) -> set[str]:
    files = getattr(payload, "files", None)
    if files is not None:
        return set(files)
    if isinstance(payload, Mapping):
        return set(payload)
    raise TypeError(f"unsupported AEF payload type {type(payload).__name__}")


def source_path_years(source: str, *, identity: bool = False) -> set[int]:
    """AEF year markers in a source COG path or ``path:size:mtime`` identity.

    Both the logical path (the tiles directory / summary ``source_cogs``) and
    the resolved identity (tile ``cog_ids`` / summary ``source_cog_ids``) are
    provenance.  A symlink inside a 2024 directory pointing at a 2017 COG
    passes the logical-path check but must be rejected from its resolved
    identity (review 2026-12-25 P2).
    """
    text = str(source)
    if identity:
        parts = text.rsplit(":", 2)
        if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
            text = parts[0]
    years: set[int] = set()
    for part in Path(text).parts:
        match = _SOURCE_YEAR_RE.fullmatch(part)
        if match:
            years.add(int(match.group(1)))
    return years


def expected_transform(row: Mapping[str, Any]) -> list[float]:
    return [float(value) for value in row["transform"]]


def expected_window(row: Mapping[str, Any]) -> list[int]:
    return [int(value) for value in row["window"]]


def native10m_grid_shape(row: Mapping[str, Any]) -> tuple[int, int]:
    """Native ~10 m grid ``(height, width)`` covering the tile at row's affine.

    The grid axes follow the tile pixel axes (EPSG:4326 north-up for T16);
    the cell counts come from the tile's ground width/height at its centre
    latitude divided by 10 m, so the stored AEF codes are sampled at the
    source's native 10 m density instead of a fixed 64x64 resampling.
    """
    a, b, _, d, e, f = expected_transform(row)
    x, y, w, h = expected_window(row)
    col_c = x + w / 2.0
    row_c = y + h / 2.0
    lat = f + d * col_c + e * row_c
    lon_m_per_deg = max(1e-6, METERS_PER_DEG_LAT * math.cos(math.radians(lat)))
    width_m = math.hypot(a * w * lon_m_per_deg, d * w * METERS_PER_DEG_LAT)
    height_m = math.hypot(b * h * lon_m_per_deg, e * h * METERS_PER_DEG_LAT)
    width = max(1, int(math.floor(width_m / NATIVE10M_RESOLUTION_M + 0.5)))
    height = max(1, int(math.floor(height_m / NATIVE10M_RESOLUTION_M + 0.5)))
    return height, width


def codes_match_shape(payload: Any, shape: tuple[int, int, int]) -> bool:
    """True only when ``codes`` is int8 and has exactly ``shape``."""
    try:
        if "codes" not in _files(payload):
            return False
        codes = payload["codes"]
        got_shape = tuple(getattr(codes, "shape", ()))
        dtype = getattr(codes, "dtype", None)
    except (KeyError, TypeError, ValueError, OSError):
        return False
    return got_shape == tuple(shape) and str(dtype) == "int8"


def codes_match(payload: Any, aef_size: int = AEF_SIZE) -> bool:
    """True only when the cache carries the int8 ``codes`` array of the declared shape.

    ``grid_identity_matches`` / ``validate_t16_aef_grid`` used to accept a
    cache with only the metadata fields: the extractor reused it and the
    training preflight passed, then the first tile read failed. The codes
    array is part of the cache identity.
    """
    return codes_match_shape(payload, (AEF_DIM, int(aef_size), int(aef_size)))


def source_ids_of(payload: Any) -> tuple[str, ...]:
    """Sorted source COG identities recorded by the extractor in one ``.npz``."""
    files = _files(payload)
    if "cog_ids" not in files:
        raise ValueError("AEF cache lacks source cog_ids")
    raw = payload["cog_ids"]
    values = raw.tolist() if hasattr(raw, "tolist") else list(raw)
    if not values or any(not isinstance(value, str) or not value for value in values):
        raise ValueError("AEF cache has malformed cog_ids")
    return tuple(sorted(values))


def source_ids_match(payload: Any, expected_ids: list[str] | tuple[str, ...]) -> bool:
    """True only when the cache was extracted from exactly this source COG set."""
    try:
        return source_ids_of(payload) == tuple(sorted(str(value) for value in expected_ids))
    except (KeyError, TypeError, ValueError, OSError):
        return False


def grid_identity_matches(
    payload: Any,
    row: Mapping[str, Any],
    year: int,
    aef_size: int = AEF_SIZE,
    *,
    source_ids: list[str] | tuple[str, ...] | None = None,
    grid_mode: str = AEF_GRID_FIXED64,
) -> bool:
    """True only when ``payload`` carries the grid identity of ``row``."""
    grid_mode = str(grid_mode)
    try:
        files = _files(payload)
        required = {"year", "transform", "window"}
        if grid_mode == AEF_GRID_FIXED64:
            required.add("aef_size")
        elif grid_mode == AEF_GRID_NATIVE10M:
            required.update({"grid_mode", "grid_h", "grid_w"})
        else:
            return False
        if not required <= files:
            return False
        if int(payload["year"]) != int(year):
            return False
        if grid_mode == AEF_GRID_FIXED64:
            if int(payload["aef_size"]) != int(aef_size):
                return False
            shape = (AEF_DIM, int(aef_size), int(aef_size))
        else:
            if str(payload["grid_mode"]) != grid_mode:
                return False
            height, width = native10m_grid_shape(row)
            if int(payload["grid_h"]) != height or int(payload["grid_w"]) != width:
                return False
            shape = (AEF_DIM, height, width)
        got_transform = [float(value) for value in payload["transform"]]
        got_window = [int(value) for value in payload["window"]]
    except (KeyError, TypeError, ValueError):
        return False
    want_transform = expected_transform(row)
    if len(got_transform) != len(want_transform):
        return False
    if any(
        abs(got - want) > TRANSFORM_ATOL * max(1.0, abs(want))
        for got, want in zip(got_transform, want_transform, strict=True)
    ):
        return False
    if got_window != expected_window(row) or not codes_match_shape(payload, shape):
        return False
    return source_ids is None or source_ids_match(payload, source_ids)


def validate_t16_aef_grid(
    payload: Any,
    row: Mapping[str, Any],
    year: int,
    aef_size: int = AEF_SIZE,
    *,
    source_ids: list[str] | tuple[str, ...] | None = None,
    grid_mode: str = AEF_GRID_FIXED64,
    allow_unmarked_sources: bool = False,
) -> tuple[str, ...]:
    """Raise a descriptive ``ValueError`` when cached grid identity is stale.

    Returns the tile's sorted source COG ids so a preflight can also require a
    single consistent source set across all tiles when the summary has no
    explicit source IDs (review 2026-12-24 P1).
    """
    grid_mode = str(grid_mode)
    if grid_mode not in AEF_GRIDS:
        raise ValueError(f"unknown AEF grid mode {grid_mode!r}")
    sample_id = row.get("sample_id", "<unknown>")
    files = _files(payload)
    if grid_mode == AEF_GRID_FIXED64:
        required = {"year", "aef_size", "transform", "window"}
        shape = (AEF_DIM, int(aef_size), int(aef_size))
    else:
        required = {"year", "grid_mode", "grid_h", "grid_w", "transform", "window"}
        height, width = native10m_grid_shape(row)
        shape = (AEF_DIM, height, width)
    missing = sorted(required - files)
    if missing:
        raise ValueError(
            f"{sample_id}: AEF cache lacks identity metadata {missing}; "
            "re-extract with scripts/t16_aef_extract.py"
        )
    if int(payload["year"]) != int(year):
        raise ValueError(
            f"{sample_id}: AEF cache year {int(payload['year'])} != requested {int(year)}; "
            "re-extract with scripts/t16_aef_extract.py"
        )
    if grid_mode == AEF_GRID_FIXED64:
        if int(payload["aef_size"]) != int(aef_size):
            raise ValueError(
                f"{sample_id}: AEF cache grid size {int(payload['aef_size'])} != "
                f"{int(aef_size)}; re-extract with scripts/t16_aef_extract.py"
            )
    else:
        if str(payload["grid_mode"]) != grid_mode:
            raise ValueError(
                f"{sample_id}: AEF cache grid mode {str(payload['grid_mode'])!r} != "
                f"{grid_mode!r}; re-extract with scripts/t16_aef_extract.py"
            )
        if int(payload["grid_h"]) != shape[1] or int(payload["grid_w"]) != shape[2]:
            raise ValueError(
                f"{sample_id}: AEF cache native grid "
                f"{(int(payload['grid_h']), int(payload['grid_w']))} != expected "
                f"{(shape[1], shape[2])}; re-extract with scripts/t16_aef_extract.py"
            )
    got_transform = [float(value) for value in payload["transform"]]
    want_transform = expected_transform(row)
    same_transform = len(got_transform) == len(want_transform) and all(
        abs(got - want) <= TRANSFORM_ATOL * max(1.0, abs(want))
        for got, want in zip(got_transform, want_transform, strict=True)
    )
    if not same_transform:
        raise ValueError(
            f"{sample_id}: AEF cache affine mismatch (cache lon0={got_transform[2]}, "
            f"manifest lon0={want_transform[2]}); re-extract with scripts/t16_aef_extract.py"
        )
    got_window = [int(value) for value in payload["window"]]
    want_window = expected_window(row)
    if got_window != want_window:
        raise ValueError(
            f"{sample_id}: AEF cache window {got_window} != manifest window {want_window}; "
            "re-extract with scripts/t16_aef_extract.py"
        )
    if not codes_match_shape(payload, shape):
        raise ValueError(
            f"{sample_id}: AEF cache lacks a valid int8 codes array of shape "
            f"{shape}; re-extract with scripts/t16_aef_extract.py"
        )
    try:
        got_ids = source_ids_of(payload)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(
            f"{sample_id}: AEF cache has no valid source cog_ids ({exc}); "
            "re-extract with scripts/t16_aef_extract.py"
        ) from exc
    for source_id in got_ids:
        years = source_path_years(source_id, identity=True)
        if years and years != {int(year)}:
            raise ValueError(
                f"{sample_id}: AEF cache source COG {source_id} is from AEF "
                f"year(s) {sorted(years)}, not requested AEF {int(year)}; "
                "re-extract with scripts/t16_aef_extract.py"
            )
        if not years and source_ids is None and not allow_unmarked_sources:
            raise ValueError(
                f"{sample_id}: AEF cache source COG {source_id} has no "
                "t16-aef<year> marker and no validated source-year evidence; "
                "re-extract with scripts/t16_aef_extract.py"
            )
    if source_ids is not None and got_ids != tuple(sorted(str(value) for value in source_ids)):
        raise ValueError(
            f"{sample_id}: AEF cache source COG ids do not match this batch's source "
            f"({len(got_ids)} cached vs {len(source_ids)} expected); "
            "re-extract with scripts/t16_aef_extract.py"
        )
    return got_ids


def aef_input_identity(
    summary: Mapping[str, Any],
    source_ids: Iterable[str] | None = None,
) -> str:
    """Stable SHA-256 identity of the AEF cache *input* (review 2026-12-26 P2).

    ``summary.json`` also records extraction bookkeeping (``seconds``,
    ``new_tiles``, ...). Hashing the whole file made the experimental-condition
    key change when two extractions of identical inputs merely took a different
    amount of time. The grouping identity is instead built from the declared
    source year/grid/size, the resolved source COG identities and the tile
    count; timing and derived statistics never enter it.
    """
    raw_ids = source_ids if source_ids is not None else summary.get("source_cog_ids")
    if raw_ids is None:
        raw_ids = summary.get("source_cogs") or []
    ids = sorted(str(value) for value in raw_ids)
    if not ids:
        raise ValueError("AEF input identity requires at least one source COG identity")
    tiles = summary.get("tiles")
    if isinstance(tiles, bool) or not isinstance(tiles, int):
        tiles = None
    payload = {
        "task_id": str(summary.get("task_id") or "T16"),
        "year": int(summary["year"]),
        "source_year_verified": summary.get("source_year_verified"),
        "grid_mode": str(summary.get("grid_mode") or AEF_GRID_FIXED64),
        "aef_size": summary.get("aef_size"),
        "source_cog_ids": ids,
        "tiles": tiles,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
