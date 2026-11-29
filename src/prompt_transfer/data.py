"""One entry point for all five datasets: items(name) yields datasets.Item objects.

Paths are relative to the repository root (data/raw, data/splits).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from PIL import Image

from . import cmmd, datasets, spect

RAW, SPLITS = Path("data/raw"), Path("data/splits")
NAMES = ("cmmd", "dmid", "spect", "ph2", "hc18")
HOLLOW = ("spect",)  # datasets whose target is a hollow wall (taxonomy rule 4)


def items(name: str, keep: set[str] | None = None) -> Iterator[datasets.Item]:
    """All study images of a dataset. hc18 = the 200 images sampled for the prompt runs.

    keep: optional set of image ids; other images are skipped without being read.
    """
    if name == "cmmd":
        sel = cmmd.select(RAW / "cmmd")
        return cmmd.cmmd(RAW / "cmmd", sel if keep is None else sel[sel.image_id.isin(keep)])
    if name == "dmid":
        return datasets.dmid(RAW / "dmid", keep=keep)
    if name == "spect":
        slices, _ = spect.load_slices(RAW / "spect")
        return (datasets.Item(s.image_id, s.image, s.mask, group=s.patient_id, source="spect")
                for s in slices if keep is None or s.image_id in keep)
    if name == "ph2":
        loader, root = datasets.ph2, RAW / "ph2" / "PH2 Dataset images"
    else:
        loader, root = datasets.hc18, RAW / "hc18" / "training_set"
        grid = set(pd.read_csv(SPLITS / "hc18_subset.csv").image_id)
        keep = grid if keep is None else grid & keep
    return (datasets.Item(i.image_id, i.image, i.mask, group=i.image_id, source=name) for i in loader(root, keep))


def test_ids(name: str) -> set[str] | None:
    """Image ids of the test part of a dataset, or None if the dataset is not split (PH2, HC18)."""
    split = SPLITS / f"{name}.csv"
    if not split.exists():
        return None
    return set(pd.read_csv(split, dtype={"image_id": str}).query("part == 'test'").image_id)


def kind(table: pd.DataFrame) -> np.ndarray:
    """Prompt kind of each row of a score table: "text", "point ideal", "point perturbed", "box ideal", "box perturbed"."""
    return np.where(table.prompt == "text", "text", table.prompt + " " + table.variant)


def mask_file(mask_dir: Path, image_id: str, prompt: str, variant: str) -> Path:
    """Where run_prompts.py stores the predicted mask of one (image, prompt, variant)."""
    return mask_dir / f"{image_id}__{prompt}__{variant.replace(' ', '_')}.png"


def load_mask(results: Path, name: str, model: str, image_id: str, prompt: str, variant: str) -> np.ndarray:
    """A predicted mask saved by run_prompts.py, as a bool array."""
    return np.array(Image.open(mask_file(results / f"{name}_{model}_masks", image_id, prompt, variant))) > 0
