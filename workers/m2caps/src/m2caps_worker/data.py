"""T13 WHU-OPT-SAR data for M2Caps: RGB tiles, SAR planes and training targets.

The readers are a copy of the T13 ones in ``lim_worker.t13_data``. They are copied so
this worker does not import another worker's environment. The window readers, the SAR
shift, the pinned index and the statistics follow that module. If they change there,
change this file and the pinned-digest test together. ``sar_index.py`` is a verbatim copy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from torch.utils.data import Dataset

from .sar_index import SarEntry, load_sar_index

IGNORE_INDEX = 0  # T13 label value for background; ignored by the loss
NUM_CLASSES = 8  # label values 0..7; M2Caps predicts 7 classes, labels 1..7 -> 0..6
CE_IGNORE = -100  # torch cross-entropy ignore value in the training target
SAR_SHIFT = (2, -1)  # (row, col) in pixels, from lim_worker.t13_data (weak evidence)
SAR_INDEX_SHA256 = "d7201e8399ff43919140ef3d4fa60c8ff3f81e1912110b7b35cf4edf6e34f8f8"


def load_rows(manifest: Path, split: str) -> list[dict]:
    """T13 rows of ``split``. Filters on ``task_id`` too, as the T13 reader does."""
    rows = []
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("task_id") == "T13" and row.get("split") == split:
                rows.append(row)
    return rows


def _window(row: dict) -> Window:
    x, y, w, h = (int(v) for v in row["window"])
    return Window(x, y, w, h)


def read_rgb(data_root: Path, row: dict) -> np.ndarray:
    """``[3, H, W]`` uint8 (R, G, B). The NIR band of the optical image is not read here."""
    with rasterio.open(data_root / row["image_paths"][0]) as src:
        return src.read(indexes=(1, 2, 3), window=_window(row))


def read_label(data_root: Path, row: dict) -> np.ndarray:
    """``[H, W]`` int64 label values 0..7 (raw values are 0, 10, ..., 70)."""
    with rasterio.open(data_root / row["label_path"]) as src:
        raw = src.read(1, window=_window(row))
    label = (raw // 10).astype(np.int64)
    if label.max(initial=0) >= NUM_CLASSES or np.any(raw % 10):
        raise ValueError(f"{row['sample_id']}: label values outside {{0, 10, ..., 70}}")
    return label


def to_target(label: np.ndarray) -> torch.Tensor:
    """Training target for the 7-class head: labels 1..7 -> 0..6, background -> CE_IGNORE."""
    target = np.where(label == IGNORE_INDEX, CE_IGNORE, label - 1)
    return torch.from_numpy(target.astype(np.int64))


def _sar_window(row: dict) -> Window:
    """The optical window moved by SAR_SHIFT, so SAR[i, j] sits on the label grid at (i, j)."""
    base = _window(row)
    return Window(base.col_off + SAR_SHIFT[1], base.row_off + SAR_SHIFT[0], base.width, base.height)


def read_sar(data_root: Path, row: dict, entry: SarEntry) -> np.ndarray:
    """``[1, H, W]`` uint8 SAR window for ``row``. Pixels outside the sheet read as 0."""
    if row["group_id"] != entry.group_id:
        raise ValueError(f"{row['sample_id']}: SAR entry is for {entry.group_id}")
    with rasterio.open(data_root / entry.path) as src:
        if src.count != 1:
            raise ValueError(f"{src.name}: expected one SAR band, got {src.count}")
        return src.read(window=_sar_window(row), boundless=True, fill_value=0)


def load_sar_entries(data_root: Path, rows: list[dict], *, formal: bool) -> dict[str, SarEntry]:
    """Pinned SAR sheets for every group in ``rows``.

    ``formal`` turns on full-file SHA-256 checks.
    """
    groups = {row["group_id"] for row in rows}
    return load_sar_index(data_root, SAR_INDEX_SHA256, groups, verify_files=formal)


def sar_statistics(
    rows: list[dict], data_root: Path, entries: dict[str, SarEntry], samples: int, seed: int
) -> tuple[np.float32, np.float32]:
    """Mean and std of SAR over labelled pixels of a fixed sample of *train* tiles."""
    if not rows:
        raise ValueError("no rows to compute SAR statistics")
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(rows), size=min(samples, len(rows)), replace=False)
    total = total_sq = 0.0
    count = 0
    for index in sorted(int(i) for i in picks):
        row = rows[index]
        sar = read_sar(data_root, row, entries[row["group_id"]]).astype(np.float64)[0]
        values = sar[read_label(data_root, row) != IGNORE_INDEX]
        total += float(values.sum())
        total_sq += float((values**2).sum())
        count += int(values.size)
    if not count:
        raise ValueError("sampled train tiles have no labelled pixels")
    mean = total / count
    std = max(total_sq / count - mean**2, 1e-6) ** 0.5
    return np.float32(mean), np.float32(std)


class M2CapsTiles(Dataset):
    """One item per tile: RGB ``[3, H, W]`` uint8, SAR ``[3, H, W]`` uint8 (one band copied
    three times, so the ImageNet stem loads), and the training target ``[H, W]`` int64.
    Normalisation is left to the training loop, which owns the train-split statistics."""

    def __init__(self, rows: list[dict], data_root: Path, entries: dict[str, SarEntry]):
        self.rows = rows
        self.data_root = Path(data_root)
        self.entries = entries

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        sar = read_sar(self.data_root, row, self.entries[row["group_id"]])
        return {
            "rgb": torch.from_numpy(np.ascontiguousarray(read_rgb(self.data_root, row))),
            "sar": torch.from_numpy(np.repeat(sar, 3, axis=0)),
            "target": to_target(read_label(self.data_root, row)),
            "sample_id": row["sample_id"],
            # Window and sheet let the evaluation paste tiles onto their sheet.
            "window": torch.tensor(row["window"], dtype=torch.long),
            "group": row["group_id"],
        }
