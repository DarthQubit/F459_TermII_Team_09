"""PhysioNet myocardial perfusion SPECT loader.

Each study is a 50x70x70 DICOM volume with a left-ventricular wall mask.
Five 2D slices containing myocardium are taken along the 50-slice axis.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom

VOLUME_SHAPE = (50, 70, 70)
N_SLICES = 5


@dataclass
class Slice:
    image_id: str      # "<study uid>_z<index>"
    patient_id: str
    study_uid: str
    z: int
    image: np.ndarray  # uint8, (70, 70)
    mask: np.ndarray   # bool, (70, 70)


def _mask_paths(root: Path) -> dict[str, Path]:
    # One mask in v1.0.0 is misnamed "<uid>_mask.gz" instead of "<uid>_mask.nii.gz".
    out = {}
    for p in (root / "NIfTI").iterdir():
        for suffix in ("_mask.nii.gz", "_mask.gz"):
            if p.name.endswith(suffix):
                out[p.name[: -len(suffix)]] = p
    return out


def _load_mask(path: Path) -> np.ndarray:
    img = nib.Nifti1Image.from_bytes(_gunzip(path)) if path.name.endswith("_mask.gz") else nib.load(path)
    # Masks are stored (x, y, z) = (70, 70, 50); DICOM arrays are (z, y, x).
    return (np.asanyarray(img.dataobj) > 0).transpose(2, 1, 0)


def _gunzip(path: Path) -> bytes:
    import gzip
    return gzip.decompress(path.read_bytes())


def pick_slices(mask: np.ndarray, n: int = N_SLICES) -> list[int]:
    """n evenly spaced slice indices among those containing myocardium.

    Uses the midpoints of n equal bins (10%, 30%, ... for n=5), so the first
    and last slivers of the wall are not forced into the sample.
    """
    zs = np.flatnonzero(mask.any(axis=(1, 2)))
    pos = ((np.arange(n) + 0.5) / n * len(zs)).astype(int)
    return zs[pos].tolist()


def to_uint8(volume: np.ndarray) -> np.ndarray:
    """Scale a count volume to 0..255 by its own maximum."""
    v = volume.astype(np.float32)
    return np.round(255 * v / max(float(v.max()), 1.0)).astype(np.uint8)


def load_slices(root: str | Path) -> tuple[list[Slice], list[dict]]:
    """Return all usable 2D slices and a list of excluded studies with reasons."""
    root = Path(root)
    if not (root / "DICOM").is_dir():   # the PhysioNet archive unpacks into one subfolder
        root = next(p.parent for p in sorted(root.glob("*/DICOM")))
    masks = _mask_paths(root)
    slices, excluded = [], []
    for dcm in sorted((root / "DICOM").glob("*.dcm")):
        uid = dcm.stem
        if uid not in masks:
            excluded.append({"study_uid": uid, "reason": "no mask"})
            continue
        mask = _load_mask(masks[uid])
        if mask.shape != VOLUME_SHAPE:
            excluded.append({"study_uid": uid, "reason": f"cropped mask {mask.shape}"})
            continue
        ds = pydicom.dcmread(dcm)
        vol = to_uint8(ds.pixel_array)
        for z in pick_slices(mask):
            slices.append(Slice(f"{uid}_z{z:02d}", str(ds.PatientID), uid, z, vol[z], mask[z]))
    return slices, excluded
