"""Scoring. All masks are boolean arrays at native resolution."""
from __future__ import annotations

import numpy as np

FALSE_ALARM_PX = 50
SEVERE_DICE = 0.5


def scores(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """Dice, IoU, precision and recall for a target image (ref not empty)."""
    p, g = int(pred.sum()), int(ref.sum())
    if g == 0:
        raise ValueError("scores() is for target images; use false_alarm() on normal images")
    inter = int(np.logical_and(pred, ref).sum())
    return {
        "dice": 2 * inter / (p + g),
        "iou": inter / (p + g - inter),
        "precision": inter / p if p else 0.0,
        "recall": inter / g,
    }


def false_alarm(pred: np.ndarray) -> bool:
    """Normal image (empty reference): alarm if the prediction exceeds 50 native pixels."""
    return int(pred.sum()) > FALSE_ALARM_PX
