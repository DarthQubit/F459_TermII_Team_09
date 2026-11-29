"""Rule-based prompt simulator.

Points are (x, y) pixel coordinates. Boxes are (x0, y0, x1, y1) on pixel
edges, so a box covering columns 3..7 has x0=3, x1=8.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

SEED = 459
POINT_SIGMA = 0.1   # x sqrt(|Gc|), per axis
BOX_JITTER = 0.1    # x box width / height, per edge
EIGHT = np.ones((3, 3), dtype=bool)

TEXT = {
    "mammography": ["breast mass", "mass", "tumor"],
    "spect": ["left ventricle myocardium", "myocardium", "heart wall"],
    "ph2": ["Skin Lesion"],
    "hc18": ["fetal head"],
}


def phrases(dataset: str) -> list[str]:
    """Text phrasings of a dataset (the two mammography datasets share theirs)."""
    return TEXT["mammography" if dataset in ("cmmd", "dmid") else dataset]


@dataclass
class ComponentPrompts:
    component: int
    area: int
    point_ideal: tuple[float, float]
    point_pert: tuple[float, float]
    point_pert_inside: bool   # perturbed point still on the reference mask G
    box_ideal: tuple[float, float, float, float]
    box_pert: tuple[float, float, float, float]


def components(mask: np.ndarray) -> list[np.ndarray]:
    """Connected components of G (8-connectivity), largest first."""
    lab, n = ndimage.label(mask, structure=EIGHT)
    comps = [lab == i for i in range(1, n + 1)]
    return sorted(comps, key=lambda c: -int(c.sum()))


def ideal_point(comp: np.ndarray) -> tuple[float, float]:
    """Pixel of the component farthest from its boundary."""
    # Pad so the image border counts as boundary.
    dist = ndimage.distance_transform_edt(np.pad(comp, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return float(x), float(y)


def ideal_box(comp: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(comp)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def _rng(image_id: str, c: int) -> np.random.Generator:
    # Seeded per image and component, so results do not depend on run order.
    return np.random.default_rng([SEED, zlib.crc32(image_id.encode()), c])


def simulate(image_id: str, mask: np.ndarray) -> list[ComponentPrompts]:
    """Ideal and perturbed point and box for every connected region of the reference mask.

    The perturbed point is the ideal one moved by Gaussian noise (sigma = 0.1 x sqrt(area)
    per axis); each edge of the perturbed box is moved by up to 10 % of the box width or
    height. Both are clipped to the image.
    """
    h, w = mask.shape
    out = []
    for c, comp in enumerate(components(mask)):
        rng = _rng(image_id, c)
        area = int(comp.sum())
        px, py = ideal_point(comp)
        dx, dy = rng.normal(0.0, POINT_SIGMA * np.sqrt(area), size=2)
        qx = float(np.clip(px + dx, 0, w - 1))
        qy = float(np.clip(py + dy, 0, h - 1))
        inside = bool(mask[int(round(qy)), int(round(qx))])
        x0, y0, x1, y1 = ideal_box(comp)
        bw, bh = x1 - x0, y1 - y0
        j = rng.uniform(-BOX_JITTER, BOX_JITTER, size=4)
        box = (
            float(np.clip(x0 + j[0] * bw, 0, w)), float(np.clip(y0 + j[1] * bh, 0, h)),
            float(np.clip(x1 + j[2] * bw, 0, w)), float(np.clip(y1 + j[3] * bh, 0, h)),
        )
        out.append(ComponentPrompts(c, area, (px, py), (qx, qy), inside, (x0, y0, x1, y1), box))
    return out
