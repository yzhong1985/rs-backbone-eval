"""Shared T16 AEF grid identity checks (extractor and training read path).

The T16 extractor stores the tile affine (``transform``) and pixel
``window`` together with the 64x64 AEF code grid; both are the cache's
geometric identity.  The training worker validates the same fields before
using an ``.npz``: a cached grid whose source tile moved (e.g. the longitude
origin changed by 0.05 degrees) must be re-extracted, never accepted silently
under the same ``sample_id`` (review P1 2026-12-23).

Pure Python on purpose: the control-plane manifest builder and the extractor
script must not import torch/rasterio for metadata checks.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

AEF_DIM = 64
AEF_SIZE = 64
NODATA = -128
TRANSFORM_ATOL = 1e-9


def _files(payload: Any) -> set[str]:
    files = getattr(payload, "files", None)
    if files is not None:
        return set(files)
    if isinstance(payload, Mapping):
        return set(payload)
    raise TypeError(f"unsupported AEF payload type {type(payload).__name__}")


def expected_transform(row: Mapping[str, Any]) -> list[float]:
    return [float(value) for value in row["transform"]]


def expected_window(row: Mapping[str, Any]) -> list[int]:
    return [int(value) for value in row["window"]]


def codes_match(payload: Any, aef_size: int = AEF_SIZE) -> bool:
    """True only when the cache carries the int8 ``codes`` array of the declared shape.

    ``grid_identity_matches`` / ``validate_t16_aef_grid`` used to accept a
    cache with only the metadata fields: the extractor reused it and the
    training preflight passed, then the first tile read failed. The codes
    array is part of the cache identity.
    """
    try:
        if "codes" not in _files(payload):
            return False
        codes = payload["codes"]
        shape = tuple(getattr(codes, "shape", ()))
        dtype = getattr(codes, "dtype", None)
    except (KeyError, TypeError, ValueError, OSError):
        return False
    return shape == (AEF_DIM, int(aef_size), int(aef_size)) and str(dtype) == "int8"


def grid_identity_matches(
    payload: Any, row: Mapping[str, Any], year: int, aef_size: int = AEF_SIZE
) -> bool:
    """True only when ``payload`` carries the grid identity of ``row``."""
    try:
        files = _files(payload)
        if not {"year", "aef_size", "transform", "window"} <= files:
            return False
        if int(payload["year"]) != int(year) or int(payload["aef_size"]) != int(aef_size):
            return False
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
    return got_window == expected_window(row) and codes_match(payload, aef_size)


def validate_t16_aef_grid(
    payload: Any, row: Mapping[str, Any], year: int, aef_size: int = AEF_SIZE
) -> None:
    """Raise a descriptive ``ValueError`` when cached grid identity is stale."""
    sample_id = row.get("sample_id", "<unknown>")
    files = _files(payload)
    missing = sorted({"year", "aef_size", "transform", "window"} - files)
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
    if int(payload["aef_size"]) != int(aef_size):
        raise ValueError(
            f"{sample_id}: AEF cache grid size {int(payload['aef_size'])} != {int(aef_size)}; "
            "re-extract with scripts/t16_aef_extract.py"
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
    if not codes_match(payload, aef_size):
        raise ValueError(
            f"{sample_id}: AEF cache lacks a valid int8 codes array of shape "
            f"({AEF_DIM}, {int(aef_size)}, {int(aef_size)}); "
            "re-extract with scripts/t16_aef_extract.py"
        )
