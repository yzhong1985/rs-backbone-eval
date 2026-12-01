"""Training loss and validation metric for the 7-class M2Caps head (plan section 4).

Loss = cross-entropy + 1.4 * soft Dice, both on the same valid-pixel mask (target != CE_IGNORE).
Metric = mean IoU over the seven classes, from a confusion matrix that skips ignored pixels.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .data import CE_IGNORE

NUM_CLASSES = 7
DICE_WEIGHT = 1.4


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Soft Dice over the seven class probabilities, restricted to valid pixels.

    choice: the Dice term is the mean over classes of (1 - Dice). A class absent from the
    batch contributes 0 because both its intersection and its sums are 0 (eps keeps it finite).
    """
    valid = (target != CE_IGNORE).unsqueeze(1).float()  # B, 1, H, W
    probs = logits.float().softmax(dim=1) * valid
    onehot = F.one_hot(target.clamp_min(0), NUM_CLASSES).permute(0, 3, 1, 2).float() * valid
    inter = (probs * onehot).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3))
    return 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()


def group_dice_loss(logits_list, targets, eps: float = 1.0) -> torch.Tensor:
    """Dice over the labelled pixels of several micro-batches at once. The sums run over the
    whole group, so the value equals one Dice over the concatenated batch."""
    inter = torch.zeros(NUM_CLASSES, device=logits_list[0].device)
    denom = torch.zeros_like(inter)
    for logits, target in zip(logits_list, targets, strict=True):
        valid = (target != CE_IGNORE).unsqueeze(1).float()
        probs = logits.float().softmax(dim=1) * valid
        onehot = F.one_hot(target.clamp_min(0), NUM_CLASSES).permute(0, 3, 1, 2).float() * valid
        inter = inter + (probs * onehot).sum(dim=(0, 2, 3))
        denom = denom + probs.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3))
    return 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()


def total_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """CE + DICE_WEIGHT * Dice. A batch with no labelled pixel gives a zero loss, not NaN."""
    if not (target != CE_IGNORE).any():
        return logits.sum() * 0.0
    ce = F.cross_entropy(logits.float(), target, ignore_index=CE_IGNORE)
    return ce + DICE_WEIGHT * dice_loss(logits, target)


def confusion(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``[C, C]`` counts, rows = true class, columns = predicted class, ignored pixels skipped."""
    valid = target != CE_IGNORE
    index = target[valid] * NUM_CLASSES + pred[valid]
    counts = torch.bincount(index.flatten(), minlength=NUM_CLASSES * NUM_CLASSES)
    return counts.reshape(NUM_CLASSES, NUM_CLASSES)


def mean_iou(matrix: torch.Tensor) -> float:
    """Mean IoU over the classes that appear in the truth or the prediction."""
    matrix = matrix.double()
    inter = matrix.diagonal()
    union = matrix.sum(dim=0) + matrix.sum(dim=1) - inter
    present = union > 0
    if not present.any():
        return 0.0
    return float((inter[present] / union[present]).mean())
