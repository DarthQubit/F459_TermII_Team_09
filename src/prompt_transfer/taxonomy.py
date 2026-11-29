"""Failure taxonomy: one class per failed prediction.

A prediction is a failure if Dice < 0.8 on a target image, or if it is a false
alarm on a normal image. The rules are tried in the order below and the first
that matches gives the class; a failure that matches none is "Unclassified".

  1 False alarm     reference empty and prediction > 50 px
  2 Miss            prediction smaller than 5 % of the reference
  3 Wrong target    recall < 0.1
  4 Hollow filled   hollow reference, prediction covers > 50 % of the cavity
  5 Leakage         prediction > 1.5 x reference and recall >= 0.7
  6 Under-segment.  precision >= 0.7 and recall < 0.5
  7 Fragmentation   prediction has at least 2 more regions than the reference
  8 Boundary error  0.5 <= Dice < 0.8

Cavity = convex hull of the reference minus the reference; the reference is hollow
if the cavity is at least 5 % of its area (checked for myocardium only). Regions
smaller than 1 % of the reference are not counted in rule 7.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.morphology import convex_hull_image

from . import metrics

FAILURE_DICE = 0.8
CLASSES = ("False alarm", "Miss", "Wrong target", "Hollow filled", "Leakage",
           "Under-segmentation", "Fragmentation", "Boundary error", "Unclassified")
EIGHT = np.ones((3, 3), dtype=bool)


def n_regions(mask: np.ndarray, min_px: float) -> int:
    """Number of connected regions with at least min_px pixels."""
    lab, n = ndimage.label(mask, structure=EIGHT)
    return int((np.bincount(lab.ravel())[1:] >= min_px).sum()) if n else 0


def classify(pred: np.ndarray, ref: np.ndarray, hollow_target: bool = False) -> str | None:
    """Failure class of one prediction, or None if it is not a failure."""
    g, p = int(ref.sum()), int(pred.sum())
    if g == 0:
        return "False alarm" if metrics.false_alarm(pred) else None
    s = metrics.scores(pred, ref)
    if s["dice"] >= FAILURE_DICE:
        return None
    if p < 0.05 * g:
        return "Miss"
    if s["recall"] < 0.1:
        return "Wrong target"
    if hollow_target:
        cavity = convex_hull_image(ref) & ~ref
        if cavity.sum() >= 0.05 * g and (pred & cavity).sum() > 0.5 * cavity.sum():
            return "Hollow filled"
    if p > 1.5 * g and s["recall"] >= 0.7:
        return "Leakage"
    if s["precision"] >= 0.7 and s["recall"] < 0.5:
        return "Under-segmentation"
    if n_regions(pred, 0.01 * g) >= n_regions(ref, 0.01 * g) + 2:
        return "Fragmentation"
    if s["dice"] >= metrics.SEVERE_DICE:
        return "Boundary error"
    return "Unclassified"
