"""Dataset loaders. Every loader yields Item objects.

Reproduction sets : ph2, hc18
Mammography       : dmid (CMMD is added in cmmd.py)
SPECT             : see spect.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterator

import numpy as np
import pandas as pd
import tifffile
from PIL import Image
from scipy import ndimage
from skimage.morphology import convex_hull_image


@dataclass
class Item:
    image_id: str
    image: np.ndarray  # uint8, (H, W, 3); SPECT slices are grey, (H, W)
    mask: np.ndarray   # bool, (H, W); all False for a normal image
    group: str = ""    # unit used for the calibration/test split (patient if known, else image)
    source: str = ""   # dataset name, used to stratify the bootstrap


def _rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def hc18(root: str | Path, keep: set[str] | None = None) -> Iterator[Item]:
    """HC18 training set (999 images). root contains NNN_HC.png and NNN_HC_Annotation.png.

    The annotation is a one-pixel ellipse outline, not a filled region. The fetal
    head is the convex hull of that outline (also correct for the four ellipses
    cut by the image border, which hole-filling cannot close).
    keep: optional set of image ids; other images are skipped without being read.
    """
    root = Path(root)
    for ann in sorted(root.glob("*_Annotation.png")):
        image_id = ann.name[: -len("_Annotation.png")]
        if keep is not None and image_id not in keep:
            continue
        outline = np.array(Image.open(ann).convert("L")) > 127
        yield Item(image_id, _rgb(root / f"{image_id}.png"), convex_hull_image(outline))


def ph2(root: str | Path, keep: set[str] | None = None) -> Iterator[Item]:
    """PH2 (200 images). root contains IMDxxx/IMDxxx_Dermoscopic_Image/IMDxxx.bmp
    and IMDxxx/IMDxxx_lesion/IMDxxx_lesion.bmp.
    keep: optional set of image ids; other images are skipped without being read."""
    for case in sorted(Path(root).glob("IMD*")):
        i = case.name
        if keep is not None and i not in keep:
            continue
        mask = np.array(Image.open(case / f"{i}_lesion" / f"{i}_lesion.bmp").convert("L")) > 127
        yield Item(i, _rgb(case / f"{i}_Dermoscopic_Image" / f"{i}.bmp"), mask)


DMID_MASS = re.compile("CIRC|SPIC|MISC")  # the three mass types in DMID's Metadata.xlsx


def dmid_table(root: str | Path) -> pd.DataFrame:
    """One row per DMID image used in the study: 241 mass images with a mask + 200 normals.

    root contains Metadata.xlsx, "tiff/TIFF Images" and "roi_masks/ROI Masks".
    Metadata.xlsx has one row per abnormality, so an image can have several rows.
      mass   = at least one row is CIRC, SPIC or MISC, and a mask file exists (241)
      normal = the only row is NORM (200)
    Everything else is left out (69 images: 28 masses without a mask, 41 non-mass findings).
    `mixed` marks the 19 mass images that also have a non-mass row (e.g. a
    calcification); the loader removes that finding's mask region (see mass_only).
    `findings` lists (is a mass, x, y) for every metadata row of the image.
    """
    root = Path(root)
    meta = pd.read_excel(root / "Metadata.xlsx", header=None)
    meta[0] = meta[0].astype(str).str.strip()
    meta = meta[meta[0].str.match(r"IMG\d+$")]
    has_mask = {f.stem for f in (root / "roi_masks" / "ROI Masks").glob("*.tif")}
    rows = []
    for image_id, g in meta.groupby(0):
        labels = [str(x).upper().replace(" ", "") for x in g[3]]
        n_mass = sum(bool(DMID_MASS.search(x)) for x in labels)
        if labels == ["NORM"]:
            kind = "normal"
        elif n_mass and image_id in has_mask:
            kind = "mass"
        else:
            continue
        findings = [(bool(DMID_MASS.search(l)), float(x), float(y)) for l, x, y in zip(labels, g[5], g[6])
                    if pd.notna(x) and pd.notna(y)]
        rows.append({"image_id": image_id, "kind": kind, "view": str(g[1].iloc[0]).strip(),
                     "n_mass_rows": n_mass, "mixed": kind == "mass" and n_mass < len(labels),
                     "findings": findings})
    return pd.DataFrame(rows)


def mass_only(mask: np.ndarray, findings: list[tuple[bool, float, float]]) -> np.ndarray:
    """Remove the mask regions that belong to non-mass findings.

    findings: (is a mass, x, y) per metadata row, (x, y) = centre of the finding in pixels.
    Each connected mask region is matched to findings in two steps:
      1. a region owns every finding whose centre lies inside it;
      2. a region that owns none takes the nearest finding still unowned (else the nearest one).
    A region is kept if at least one of its findings is a mass. So a region drawn
    around a calcification alone is removed, while a region that covers a mass and a
    calcification together is kept.
    """
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    h, w = mask.shape
    owned = {k: [] for k in range(1, n + 1)}
    free = []
    for j, (_, x, y) in enumerate(findings):
        k = lab[int(y), int(x)] if 0 <= int(y) < h and 0 <= int(x) < w else 0
        if k:
            owned[k].append(j)
        else:
            free.append(j)
    centres = ndimage.center_of_mass(mask, lab, list(owned))
    for k, (cy, cx) in zip(owned, centres):
        if not owned[k]:
            pool = free or range(len(findings))
            j = min(pool, key=lambda j: np.hypot(findings[j][1] - cx, findings[j][2] - cy))
            owned[k].append(j)
            if j in free:
                free.remove(j)
    keep = [k for k, js in owned.items() if any(findings[j][0] for j in js)]
    return np.isin(lab, keep)


def drop_specks(mask: np.ndarray, share: float = 0.01) -> np.ndarray:
    """Remove regions smaller than `share` of the whole mask.

    Three DMID masks contain stray dots of 1 to 12 pixels next to the mass (33 in
    IMG068). Without this, each dot would count as a target and get its own click and box.
    """
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    area = np.bincount(lab.ravel())
    keep = [k for k in range(1, n + 1) if area[k] >= share * mask.sum()]
    return np.isin(lab, keep)


def dmid(root: str | Path, kinds: tuple[str, ...] = ("mass", "normal"), keep: set[str] | None = None) -> Iterator[Item]:
    """DMID mammograms at full resolution (about 6000 x 4750). Normals get an empty mask.

    DMID has no patient identifier, so `group` is the image itself. Image and mask files are
    RGBA or grey TIFFs; the first channel holds the data and the mask is white (255) on black.
    keep: optional set of image ids; other images are skipped without being read.
    """
    root = Path(root)
    for r in dmid_table(root).itertuples():
        if r.kind not in kinds or (keep is not None and r.image_id not in keep):
            continue
        img = tifffile.imread(root / "tiff" / "TIFF Images" / f"{r.image_id}.tif")
        grey = img if img.ndim == 2 else img[..., 0]
        if r.kind == "mass":
            m = tifffile.imread(root / "roi_masks" / "ROI Masks" / f"{r.image_id}.tif")
            mask = (m if m.ndim == 2 else m[..., 0]) > 127
            if r.mixed:
                mask = mass_only(mask, r.findings)
            mask = drop_specks(mask)
        else:
            mask = np.zeros(grey.shape, dtype=bool)
        yield Item(r.image_id, np.repeat(grey[..., None], 3, axis=2), mask, group=r.image_id, source="dmid")


LOADERS = {"hc18": hc18, "ph2": ph2}   # the two reproduction datasets (run_reproduction.py)
