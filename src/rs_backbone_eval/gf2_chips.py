"""Chip sampling for the T8 Five-Billion-Pixels scenes, shared by the workers.

The GF-2 scenes are ~6900x7300 px, so a run cannot feed whole scenes. The
first T8 implementation read *one* window per scene: training saw the same 108
chips every epoch and the test score came from one centre chip per test scene
(~0.03% of the test pixels). This module defines the protocol instead:

* **train** - every epoch draws ``TRAIN_CHIPS_PER_SCENE`` chips per scene
  without replacement from the scene's chip grid, seeded by (run seed, epoch),
  so training covers the scenes over the epochs and stays reproducible;
* **validation** - a fixed draw of ``VALIDATION_CHIPS_PER_SCENE`` chips per
  scene (same draw for every epoch and model) keeps checkpoint selection cheap;
* **test** - the full non-overlapping chip grid of every test scene. The edge
  strip narrower than one chip (< 224 px) is not scored.

The grid, draws and reads are numpy-only; rasterio is imported when a chip is
read, so the control layer and its tests do not need it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHIP = 224
TRAIN_CHIPS_PER_SCENE = 32
VALIDATION_CHIPS_PER_SCENE = 64
VALIDATION_DRAW_SEED = 20261026
IGNORE_INDEX = -1


def map_label(label: np.ndarray, label_lut: np.ndarray | None = None) -> np.ndarray:
    """Map raw FBP codes (0..24) to the training label space.

    The LUT must run before the 0 -> IGNORE_INDEX mapping: IGNORE_INDEX is -1,
    and indexing a LUT with -1 silently reads its last entry (review P1: an
    unlabeled pixel became built-up). A LUT entry of 0 means "ignore" and is
    mapped afterwards, so snow/bareland also become IGNORE_INDEX.
    """
    if label_lut is not None:
        label = label_lut[label]
    return np.where(label <= 0, IGNORE_INDEX, label)


# ``chips.npz`` stores each AEF window as a half-open corner window in rasterio
# order, ``[row0, col0, row1, col1]``. ``rasterio.windows.Window`` takes
# ``(col_off, row_off, width, height)``, so every reader must convert. Reading the
# stored values as x/y/w/h transposes the axes and reads the wrong ground area
# (review 2026-12-08 P1); the convention is pinned here so the worker, the cache
# builder and their sidecars cannot drift apart again.
AEF_WINDOW_CONVENTION = "row0,col0,row1,col1"

# Precomputed per-chip AEF windows (scripts/t8_aef_chip_cache.py). The sidecar
# pins the convention and both R1 sources; the constants live here so the
# builder and the training reader cannot drift apart.
AEF_CHIP_CACHE = "aef_chips.npy"
AEF_CHIP_CACHE_SIDECAR = "aef_chips.json"
AEF_CHIP_CACHE_VERSION = 5


def aef_cache_names(aef_size: int = 16) -> tuple[str, str]:
    """Cache file names for one AEF input size; 16 keeps the historical names."""
    if int(aef_size) == 16:
        return AEF_CHIP_CACHE, AEF_CHIP_CACHE_SIDECAR
    return f"aef_chips_{int(aef_size)}.npy", f"aef_chips_{int(aef_size)}.json"


def embedding_cache_names(source: str = "aef", size: int = 16) -> tuple[str, str]:
    """Cache names for a T8 external embedding source.

    AEF keeps its historical filenames so old caches remain byte-compatible.
    OlmoEarth has its own cache stem and stores all 128 channels even when a
    protocol asks for the 64-channel Matryoshka prefix (the reader slices the
    prefix; it never silently retrains a second projector).
    """
    if source == "aef":
        return aef_cache_names(size)
    if source == "olmoearth":
        stem = "olmoearth_chips" if int(size) == 16 else f"olmoearth_chips_{int(size)}"
        return f"{stem}.npy", f"{stem}.json"
    raise ValueError(f"unknown embedding source {source!r}")


# Version of the per-chip label statistics in chips.npz. 1 = axis-aligned AEF
# bbox on label10.tif (27971b3); 2 = raw label window (col,row,chip,chip) that
# training actually reads (bf4d9e7). The worker refuses anything older than 2.
AEF_LABEL_FILTER_VERSION = 2


def aef_window_bounds(window) -> tuple[int, int, int, int]:
    """Convert a stored AEF corner window to ``(col_off, row_off, width, height)``."""
    row0, col0, row1, col1 = (int(v) for v in window)
    return col0, row0, col1 - col0, row1 - row0


@dataclass(frozen=True)
class Chip:
    scene: int
    col: int
    row: int


def grid(
    width: int, height: int, chip: int = CHIP, stride: int | None = None
) -> list[tuple[int, int]]:
    """Top-left corners of the chips that fit in a scene.

    ``stride=None`` keeps the historical non-overlapping grid (step = ``chip``);
    the edge strip narrower than one chip is not covered. A smaller ``stride``
    produces the overlapping test grid: starts every ``stride`` pixels plus a
    final start anchored at ``size - chip`` so the last strip is covered too.
    """
    xs = _axis_starts(width, chip, stride)
    ys = _axis_starts(height, chip, stride)
    return [(x, y) for y in ys for x in xs]


def _axis_starts(size: int, chip: int, stride: int | None) -> list[int]:
    if stride is None:
        return [i * chip for i in range(size // chip)]
    if stride <= 0 or stride > chip:
        raise ValueError(f"stride {stride} must be in (0, {chip}]")
    if size <= chip:
        return [0]
    starts = list(range(0, size - chip + 1, stride))
    if starts[-1] != size - chip:
        starts.append(size - chip)
    return starts


def _axis_owner(size: int, chip: int, stride: int | None, start: int) -> tuple[int, int]:
    """Pixel range ``[0, chip)`` a tile owns when predictions are stitched.

    With ``stride=None`` the whole tile is scored (non-overlap). Otherwise the
    tiles are cut at the midpoints between neighbouring tile centres, so every
    pixel is scored exactly once and interior pixels keep the full chip context.
    """
    if stride is None:
        return 0, chip
    if size <= chip:
        return 0, size
    starts = _axis_starts(size, chip, stride)
    index = starts.index(start)
    centres = [value + chip / 2 for value in starts]
    bounds = (
        [0.0] + [(centres[i] + centres[i + 1]) / 2 for i in range(len(centres) - 1)] + [float(size)]
    )
    # Integer global boundaries shared by neighbouring tiles, so stitching can
    # never leave a one-pixel gap or double-count a column.
    edges = [0] + [int(round(value)) for value in bounds[1:-1]] + [size]
    for i in range(1, len(edges)):
        edges[i] = max(edges[i], edges[i - 1])
    return edges[index] - start, edges[index + 1] - start


def epoch_seed(seed: int, epoch: int) -> int:
    return seed * 1000 + epoch


def load_split(manifest_path: Path, split: str) -> list[dict]:
    rows: list[dict] = []
    with Path(manifest_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row["split"] == split:
                    rows.append(row)
    return rows


class Gf2Chips:
    """Map-style dataset over chips of one split (usable directly by a DataLoader).

    ``sizes`` (width, height per scene) can be passed in tests; otherwise the
    raster headers are read once. ``set_chips`` swaps the active chip list, which
    is how training re-draws chips each epoch.
    """

    def __init__(
        self,
        root: Path,
        rows: list[dict],
        *,
        chip: int = CHIP,
        stride: int | None = None,
        sizes: list[tuple[int, int]] | None = None,
        bands: int = 4,
        label_lut: np.ndarray | None = None,
    ) -> None:
        self.root = Path(root)
        self.rows = rows
        self.chip = chip
        # ``stride`` is the test-time tiling step. None keeps the historical
        # non-overlapping grid; a smaller value (e.g. chip // 2) builds the
        # paper's 50%-overlap test grid. Training always draws from the
        # non-overlapping grid, whatever this is set to.
        self.stride = stride
        self.bands = bands
        # Optional release-label -> target-label look-up (for example the five
        # GID parent classes). It is applied after the 0 -> ignore mapping, so
        # a LUT entry of 0 also means ignore.
        self.label_lut = None if label_lut is None else np.asarray(label_lut, dtype=np.int64)
        self.sizes = sizes if sizes is not None else [self._size(row) for row in rows]
        self.chips: list[Chip] = []
        # Optional per-scene set of (col, row) origins allowed in ``draw``.
        # The T8 label filter (paper: >50% annotated and >=2 classes) sets this
        # for training; validation and test never use it.
        self.valid_origins: dict[int, set[tuple[int, int]]] | None = None
        # Optional fixed label-budget whitelist (P1-B).  When set, ``draw`` only
        # samples these origins and any attempt to read a chip outside the list
        # is refused before opening its label or image.
        self.label_budget_origins: dict[int, set[tuple[int, int]]] | None = None

    def _size(self, row: dict) -> tuple[int, int]:
        import rasterio

        with rasterio.open(self.root / row["image_paths"][0]) as source:
            return source.width, source.height

    def full_grid(self) -> list[Chip]:
        return [
            Chip(scene, col, row)
            for scene, (width, height) in enumerate(self.sizes)
            for col, row in grid(width, height, self.chip, self.stride)
        ]

    def draw(self, per_scene: int, seed: int) -> list[Chip]:
        """``per_scene`` chips per scene without replacement (all if fewer exist)."""
        rng = np.random.default_rng(seed)
        chips: list[Chip] = []
        for scene, (width, height) in enumerate(self.sizes):
            corners = grid(width, height, self.chip)
            if self.valid_origins is not None:
                allowed = self.valid_origins.get(scene, set())
                corners = [corner for corner in corners if corner in allowed]
            if self.label_budget_origins is not None:
                allowed = self.label_budget_origins.get(scene, set())
                corners = [corner for corner in corners if corner in allowed]
            take = min(per_scene, len(corners))
            if take == 0:
                continue
            for index in sorted(rng.choice(len(corners), size=take, replace=False).tolist()):
                col, row = corners[index]
                chips.append(Chip(scene, col, row))
        return chips

    def set_valid_origins(self, valid: dict[int, set[tuple[int, int]]] | None) -> Gf2Chips:
        self.valid_origins = valid
        return self

    def set_label_budget(self, allowed: dict[int, set[tuple[int, int]]] | None) -> Gf2Chips:
        if allowed is None:
            self.label_budget_origins = None
        else:
            self.label_budget_origins = {
                int(scene): {(int(col), int(row)) for col, row in origins}
                for scene, origins in allowed.items()
            }
        return self

    def _check_label_budget(self, chip: Chip) -> None:
        if self.label_budget_origins is None:
            return
        allowed = self.label_budget_origins.get(int(chip.scene), set())
        if (int(chip.col), int(chip.row)) not in allowed:
            raise PermissionError(
                f"chip {(chip.scene, chip.col, chip.row)} is outside the fixed label budget"
            )

    def set_chips(self, chips: list[Chip]) -> Gf2Chips:
        self.chips = list(chips)
        return self

    def group_of(self, chip: Chip) -> str:
        return self.rows[chip.scene]["group_id"]

    def __len__(self) -> int:
        return len(self.chips)

    def image_at(self, index: int) -> np.ndarray:
        """Read only the image chip (no label/AEF); used by channel statistics."""
        chip = self.chips[index]
        self._check_label_budget(chip)
        import rasterio
        from rasterio.windows import Window

        row = self.rows[chip.scene]
        window = Window(chip.col, chip.row, self.chip, self.chip)
        with rasterio.open(self.root / row["image_paths"][0]) as source:
            return source.read(window=window).astype(np.float32)[: self.bands]

    def __getitem__(self, index: int) -> dict:
        chip = self.chips[index]
        self._check_label_budget(chip)
        import rasterio
        from rasterio.windows import Window

        row = self.rows[chip.scene]
        image = self.image_at(index)
        window = Window(chip.col, chip.row, self.chip, self.chip)
        with rasterio.open(self.root / row["label_path"]) as source:
            label = source.read(1, window=window).astype(np.int64)
        # 0 is "unlabeled" in the release; 1..24 are the land-cover classes.
        label = map_label(label, self.label_lut)
        item = {"image": image, "label": label, "group": self.group_of(chip)}
        if self.stride is not None and self.stride < self.chip:
            width, height = self.sizes[chip.scene]
            x0, x1 = _axis_owner(width, self.chip, self.stride, chip.col)
            y0, y1 = _axis_owner(height, self.chip, self.stride, chip.row)
            # Only this sub-rectangle of the tile is scored; stitching the
            # owned rectangles covers every pixel exactly once.
            # A 1-D numpy array (not a tuple): default_collate turns it into a
            # [B, 4] tensor, while a tuple would become a list of four tensors
            # (review 2026-12-10 P1).
            item["score_box"] = np.asarray(
                (max(0, x0), max(0, y0), min(self.chip, x1), min(self.chip, y1)),
                dtype=np.int64,
            )
        return item


def sample_oriented(
    codes: np.ndarray,
    corners_xy: np.ndarray,
    transform,
    col_off: int,
    row_off: int,
    size: int,
    fill: int = -128,
) -> np.ndarray:
    """Nearest-neighbour sampling of a rotated chip footprint.

    ``codes`` is the AEF block read from the axis-aligned bounding window whose
    raster origin is ``(col_off, row_off)``; ``corners_xy`` are the four UTM
    corners of the chip in TL, TR, BL, BR order (the order produced by
    ``scripts/t8_aef_extract.py``). Each output cell centre is mapped into the
    quad by bilinear interpolation of the corners, converted to a raster cell
    and sampled nearest. This keeps the chip's row/column orientation, which
    the old bbox-resize path lost for rotated footprints (review 2026-12-10 P1).

    ``transform`` is the north-up affine of the AEF raster (``a>0``, ``e<0``,
    no rotation); the extraction grid is built that way.
    """
    bands = codes.shape[0]
    out = np.full((bands, size, size), fill, dtype=np.int8)
    if corners_xy is None or codes.size == 0:
        return out
    a = float(transform.a if hasattr(transform, "a") else transform[0])
    b = float(transform.b if hasattr(transform, "b") else transform[1])
    c = float(transform.c if hasattr(transform, "c") else transform[2])
    e = float(transform.e if hasattr(transform, "e") else transform[4])
    f = float(transform.f if hasattr(transform, "f") else transform[5])
    if abs(b) > 1e-9 or e >= 0 or a <= 0:
        raise ValueError("sample_oriented expects a north-up AEF grid (a>0, e<0, no rotation)")
    corners = np.asarray(corners_xy, dtype=np.float64).reshape(4, 2)
    top_left, top_right, bottom_left, bottom_right = corners
    coords = (np.arange(size) + 0.5) / size
    u = coords[None, :]
    v = coords[:, None]
    x = (
        (1 - u) * (1 - v) * top_left[0]
        + u * (1 - v) * top_right[0]
        + (1 - u) * v * bottom_left[0]
        + u * v * bottom_right[0]
    )
    y = (
        (1 - u) * (1 - v) * top_left[1]
        + u * (1 - v) * top_right[1]
        + (1 - u) * v * bottom_left[1]
        + u * v * bottom_right[1]
    )
    cols = np.floor((x - c) / a).astype(np.int64) - col_off
    rows = np.floor((y - f) / e).astype(np.int64) - row_off
    valid = (cols >= 0) & (cols < codes.shape[2]) & (rows >= 0) & (rows < codes.shape[1])
    cols = np.clip(cols, 0, codes.shape[2] - 1)
    rows = np.clip(rows, 0, codes.shape[1] - 1)
    out[:, valid] = codes[:, rows[valid], cols[valid]]
    return out


def channel_statistics(dataset: Gf2Chips, chips: list[Chip]) -> tuple[np.ndarray, np.ndarray]:
    """Per-band mean/std over the given (training) chips."""
    total = np.zeros(dataset.bands, dtype=np.float64)
    total_sq = np.zeros(dataset.bands, dtype=np.float64)
    count = 0
    previous = dataset.chips
    dataset.set_chips(chips)
    try:
        for index in range(len(dataset)):
            image = dataset.image_at(index).reshape(dataset.bands, -1).astype(np.float64)
            total += image.sum(axis=1)
            total_sq += (image**2).sum(axis=1)
            count += image.shape[1]
    finally:
        dataset.set_chips(previous)
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 0.0))
    return mean.astype(np.float32), np.maximum(std, 1e-3).astype(np.float32)
