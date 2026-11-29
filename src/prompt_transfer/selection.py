"""Prompt-selection rule and its paired bootstrap.

Prompt types are ordered by user effort: text < point < box. On the calibration
part, the rule recommends the lowest-effort prompt whose mean Dice is not worse
than the best prompt's by more than a margin delta, judged by a one-sided 95 %
lower bound:

    recommend = first p in (text, point, box) with  LB95[ Dice_p - Dice_best ] >= -delta

Tiny example with delta = 0.02: calibration means text 0.20, point 0.61, box 0.78.
Box is best. Point minus box is about -0.17, far below -0.02, so point is rejected,
and so is text. The rule recommends box.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .prompts import SEED

ORDER = ("text", "point", "box")  # increasing user effort
DELTA = 0.02
N_BOOT = 10_000


def per_image(grid: pd.DataFrame, quality: str = "perturbed") -> pd.DataFrame:
    """One row per target image with a Dice column per prompt type.

    Text Dice is the mean over the phrasings; point and box use the given quality
    ("perturbed" or "ideal"). Normal images (no target) are left out.
    """
    g = grid[grid.target == 1]
    text = g[g.prompt == "text"].groupby("image_id").dice.mean().rename("text")
    geo = g[(g.prompt != "text") & (g.variant == quality)].pivot(index="image_id", columns="prompt", values="dice")
    meta = g.groupby("image_id")[["source", "group"]].first()
    return meta.join(text).join(geo)[["source", "group", *ORDER]]


def boot_means(values: pd.DataFrame, groups: pd.Series, strata: pd.Series, n_boot: int = N_BOOT) -> np.ndarray:
    """Bootstrap means of each column, shape (n_boot, n_columns).

    Whole groups (patients, or images where no patient is known) are resampled with
    replacement, separately inside each stratum (dataset), so every replicate keeps
    the dataset sizes. The same resampled groups are used for all columns, which
    makes column differences paired.
    """
    rng = np.random.default_rng(SEED)
    total, count = np.zeros((n_boot, values.shape[1])), np.zeros(n_boot)
    for _, idx in strata.groupby(strata).groups.items():
        sums = values.loc[idx].groupby(groups.loc[idx]).sum().to_numpy()   # per group
        sizes = groups.loc[idx].value_counts().sort_index().to_numpy()
        pick = rng.integers(0, len(sizes), size=(n_boot, len(sizes)))
        total += sums[pick].sum(axis=1)
        count += sizes[pick].sum(axis=1)
    return total / count[:, None]


def recommend(cal: pd.DataFrame, delta: float = DELTA) -> dict:
    """Apply the rule to calibration images (output of per_image). Returns the choice and its evidence."""
    means = cal[list(ORDER)].mean()
    best = means.idxmax()
    boot = boot_means(cal[list(ORDER)], cal.group, cal.source)
    lower = {p: float(np.percentile(boot[:, i] - boot[:, ORDER.index(best)], 5)) for i, p in enumerate(ORDER)}
    choice = next(p for p in ORDER if p == best or lower[p] >= -delta)
    return {"choice": choice, "best": best, "means": means.to_dict(), "lower_bound": lower, "delta": delta}


def interval(values: pd.Series, groups: pd.Series, strata: pd.Series) -> tuple[float, float]:
    """Two-sided 95 % bootstrap interval of the mean."""
    lo, hi = np.percentile(boot_means(values.to_frame(), groups, strata)[:, 0], [2.5, 97.5])
    return float(lo), float(hi)
