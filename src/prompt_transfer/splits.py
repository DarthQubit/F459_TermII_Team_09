"""Calibration / test split: 30 % calibration, 70 % test.

The unit that is split is the `group`: the patient for CMMD and SPECT, the image
for DMID (it has no patient identifier). All images of one group land in the same
part, so no patient is in both parts.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from .prompts import SEED

CALIBRATION = 0.3


def assign(table: pd.DataFrame, name: str, by: str | None = None) -> pd.DataFrame:
    """Add a `part` column ("calibration" or "test") to a table with a `group` column.

    name : dataset name; it is mixed into the seed so each dataset has its own shuffle.
    by   : optional column to stratify on (DMID: mass and normal images are split separately).
    Example: 10 groups -> 3 calibration, 7 test (the count is rounded to the nearest integer).
    """
    table = table.copy()
    table["part"] = "test"
    strata = [table] if by is None else [g for _, g in sorted(table.groupby(by), key=lambda kv: kv[0])]
    for k, stratum in enumerate(strata):
        groups = sorted(stratum["group"].unique())
        rng = np.random.default_rng([SEED, zlib.crc32(name.encode()), k])
        rng.shuffle(groups)
        cal = set(groups[: round(CALIBRATION * len(groups))])
        table.loc[stratum.index[stratum["group"].isin(cal)], "part"] = "calibration"
    return table
