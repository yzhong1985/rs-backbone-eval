"""Label-group helpers shared by the T8 worker and its diagnostics.

FBP's 24 classes are an expansion of GID / GID-15.  The five GID parent
classes are a useful coarse label space, and the mapping must be the single
source for training, evaluation and the offline diagnostics.  Snow (16) and
bareland (17) were unlabelled in GID-5/GID-15 and only annotated by FBP, so
they map to the ignore bucket.
"""

from __future__ import annotations

import numpy as np

# Raw FBP code -> GID-5 class. 0 means ignore (also 16/17). The table runs on
# the raw 0..24 codes; do not index it with the -1 ignore sentinel.
GID5_LABEL_LUT = np.array(
    [
        0,  # 0 unlabeled / ignore
        1,  # 1 industrial -> built-up
        2,  # 2 paddy -> farmland
        2,  # 3 irrigated -> farmland
        2,  # 4 dry cropland -> farmland
        2,  # 5 garden -> farmland
        3,  # 6 arbor forest -> forest
        3,  # 7 shrub forest -> forest
        4,  # 8 park -> meadow
        4,  # 9 natural meadow -> meadow
        4,  # 10 artificial meadow -> meadow
        5,  # 11 river -> water
        1,  # 12 urban residential -> built-up
        5,  # 13 lake -> water
        5,  # 14 pond -> water
        5,  # 15 fish pond -> water
        0,  # 16 snow -> ignore (not in GID-5/GID-15)
        0,  # 17 bareland -> ignore (not in GID-5/GID-15)
        1,  # 18 rural residential -> built-up
        1,  # 19 stadium -> built-up
        1,  # 20 square -> built-up
        1,  # 21 road -> built-up
        1,  # 22 overpass -> built-up
        1,  # 23 railway station -> built-up
        1,  # 24 airport -> built-up
    ],
    dtype=np.int64,
)

GID5_CLASSES = {
    1: "built-up",
    2: "farmland",
    3: "forest",
    4: "meadow",
    5: "water",
}


def merge_confusion(matrix: np.ndarray, lut: np.ndarray, groups: int) -> np.ndarray:
    """Block-sum a [K,K] class matrix into ``groups`` classes (rows true, cols pred).

    Ignore *truth* rows are dropped. Predictions that map to the ignore bucket
    (for example snow/bareland when evaluating a 24-class model in GID-5 space)
    stay in column 0: they are false negatives for the true class, not a free
    pass. Dropping them used to turn 40 correct industrial pixels + 60
    industrial->snow pixels into IoU 1.00 instead of 0.40 (review P1).
    """
    matrix = np.asarray(matrix)
    lut = np.asarray(lut)
    out = np.zeros((groups, groups), dtype=np.int64)
    for truth in range(matrix.shape[0]):
        gt = int(lut[truth]) if truth < len(lut) else 0
        if gt == 0:
            continue
        for pred in range(matrix.shape[1]):
            pp = int(lut[pred]) if pred < len(lut) else 0
            out[gt, pp] += int(matrix[truth, pred])
    return out
