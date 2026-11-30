"""CPU tests for the M2Caps loss and metric. Synthetic tensors only."""

import torch
from m2caps_worker.data import CE_IGNORE
from m2caps_worker.objective import NUM_CLASSES, confusion, mean_iou, total_loss


def _one_hot_logits(target: torch.Tensor, scale: float = 30.0) -> torch.Tensor:
    safe = target.clamp_min(0)
    onehot = torch.nn.functional.one_hot(safe, NUM_CLASSES).permute(0, 3, 1, 2).float()
    return onehot * scale


def test_perfect_prediction_has_near_zero_loss_and_full_miou():
    target = torch.tensor([[[0, 1, 2], [3, 4, 5]]]).clone()
    target[0, 0, 0] = CE_IGNORE
    target = torch.where(target == 0, target, target)  # keep class 0 as a real class here
    logits = _one_hot_logits(target)
    assert float(total_loss(logits, target)) < 0.05
    matrix = confusion(logits.argmax(dim=1), target)
    assert mean_iou(matrix) == 1.0


def test_ignored_pixels_do_not_count_in_the_confusion_matrix():
    target = torch.tensor([[CE_IGNORE, 1], [2, CE_IGNORE]])
    pred = torch.tensor([[5, 1], [2, 6]])
    matrix = confusion(pred, target)
    assert int(matrix.sum()) == 2
    assert int(matrix[1, 1]) == 1 and int(matrix[2, 2]) == 1


def test_all_ignored_batch_gives_zero_loss_not_nan():
    target = torch.full((1, 4, 4), CE_IGNORE, dtype=torch.long)
    logits = torch.randn(1, NUM_CLASSES, 4, 4, requires_grad=True)
    loss = total_loss(logits, target)
    loss.backward()
    assert float(loss) == 0.0
    assert torch.isfinite(logits.grad).all()


def test_mean_iou_skips_classes_absent_from_truth_and_prediction():
    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    matrix[0, 0] = 10
    matrix[1, 1] = 10
    assert mean_iou(matrix) == 1.0
