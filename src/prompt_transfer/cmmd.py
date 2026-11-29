"""TOMPEI-CMMD mammography: selection, download and loader.

CMMD holds the mammograms (DICOM, on TCIA). TOMPEI-CMMD adds lesion outlines for
the oblique (MLO) views: one JSON file per patient and breast side, named
"<patient>_MLO_<L|R>_AnnotationFile.json". Each outline is a polygon with a label;
only the label "mass" is used (1 075 outlines on 1 013 images).

Files expected in <root>/meta (downloaded from the two TCIA pages):
  TOMPEI-CMMD_v01_20250123.zip                      the outlines
  TOMPEI-CMMD_SourceImages_v01-nbia-digest-2.xlsx   patient -> DICOM series
Images are stored by download() as <root>/images/<patient>_MLO_<L|R>.dcm.
"""
from __future__ import annotations

import io
import json
import re
import ssl
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterator

import certifi
import numpy as np
import pandas as pd
import pydicom
from skimage.draw import polygon

from .datasets import Item
from .prompts import SEED

ZIP = "TOMPEI-CMMD_v01_20250123.zip"
DIGEST = "TOMPEI-CMMD_SourceImages_v01-nbia-digest-2.xlsx"
N_IMAGES = 300
API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID="
TLS = ssl.create_default_context(cafile=certifi.where())  # python.org builds ship no root certificates
NAME = re.compile(r"(D\d-\d+)_MLO_([LR])_AnnotationFile\.json$")


def mass_outlines(root: str | Path) -> dict[tuple[str, str], list[np.ndarray]]:
    """{(patient, side): [polygon, ...]} for every image with at least one mass.

    A polygon is an (n, 2) array of (x, y) pixel coordinates in the DICOM image.
    """
    out = {}
    with zipfile.ZipFile(Path(root) / "meta" / ZIP) as z:
        for name in sorted(z.namelist()):
            m = NAME.search(name)
            if not m or name.startswith("__MACOSX"):
                continue
            polys = [np.array([(p["x"], p["y"]) for p in o["cgPoints"]], dtype=float)
                     for o in json.loads(z.read(name)) if o["label"].strip() == "mass"]
            if polys:
                out[m.group(1), m.group(2)] = polys
    return out


def select(root: str | Path, n: int = N_IMAGES, seed: int = SEED) -> pd.DataFrame:
    """The study's CMMD subset: patients drawn at random until n mass images are reached.

    Patients are shuffled once with a fixed seed. Each drawn patient contributes all
    of their mass images (one or two breasts). A patient who would push the total
    past n is skipped, so the result has exactly n images.
    """
    outlines = mass_outlines(root)
    by_patient: dict[str, list[str]] = {}
    for patient, side in sorted(outlines):
        by_patient.setdefault(patient, []).append(side)
    patients = sorted(by_patient)
    np.random.default_rng(seed).shuffle(patients)
    rows = []
    for patient in patients:
        if len(rows) + len(by_patient[patient]) > n:
            continue
        rows += [{"image_id": f"{patient}_MLO_{side}", "patient_id": patient, "side": side,
                  "n_masses": len(outlines[patient, side])} for side in by_patient[patient]]
        if len(rows) == n:
            break
    return pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)


def series_of(root: str | Path) -> dict[str, list[str]]:
    """{patient: [series UID, ...]} from the TCIA digest table."""
    d = pd.read_excel(Path(root) / "meta" / DIGEST)
    return d.groupby("Patient ID")["Series Instance UID"].apply(list).to_dict()


def download(root: str | Path, selection: pd.DataFrame, log=print) -> None:
    """Fetch the selected images from TCIA; images already on disk are skipped.

    TCIA serves a whole series (one patient's 2 or 4 views) as a zip. Only the
    oblique view (ViewPosition "MLO") of each selected side is kept.
    """
    root = Path(root)
    out = root / "images"
    out.mkdir(parents=True, exist_ok=True)
    series = series_of(root)
    for patient, g in selection.groupby("patient_id"):
        want = {s: out / f"{patient}_MLO_{s}.dcm" for s in g["side"]}
        if all(p.exists() for p in want.values()):
            continue
        for uid in series[patient]:
            req = urllib.request.Request(API + uid, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=300, context=TLS) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            for name in z.namelist():
                if not name.endswith(".dcm"):
                    continue
                raw = z.read(name)
                ds = pydicom.dcmread(io.BytesIO(raw), stop_before_pixels=True)
                side = str(ds.get("ImageLaterality", ""))
                if view_of(ds) == "MLO" and side in want and not want[side].exists():
                    tmp = want[side].with_suffix(".part")
                    tmp.write_bytes(raw)
                    tmp.rename(want[side])
        missing = [p.name for p in want.values() if not p.exists()]
        log(f"{patient}: {'MISSING ' + ', '.join(missing) if missing else 'ok'}")


def view_of(ds: pydicom.Dataset) -> str:
    """"CC" or "MLO". CMMD stores the view in the ViewCodeSequence meaning, not in ViewPosition."""
    view = str(ds.get("ViewPosition", "")).upper()
    if view in ("CC", "MLO"):
        return view
    meaning = " ".join(str(c.get("CodeMeaning", "")) for c in ds.get("ViewCodeSequence", [])).lower()
    if "oblique" in meaning:
        return "MLO"
    return "CC" if "cranio" in meaning else ""


def to_uint8(ds: pydicom.Dataset) -> np.ndarray:
    """DICOM pixels as 8-bit grey with black background (MONOCHROME1 is inverted)."""
    a = ds.pixel_array.astype(np.float32)
    if ds.PhotometricInterpretation == "MONOCHROME1":
        a = a.max() - a
    lo, hi = float(a.min()), float(a.max())
    return ((a - lo) / max(hi - lo, 1e-6) * 255).round().astype(np.uint8)


def fill(polys: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Union of the filled polygons as a bool mask."""
    mask = np.zeros(shape, dtype=bool)
    for p in polys:
        rr, cc = polygon(p[:, 1], p[:, 0], shape)
        mask[rr, cc] = True
    return mask


def cmmd(root: str | Path, selection: pd.DataFrame | None = None) -> Iterator[Item]:
    """The selected CMMD mass images with filled mass masks. `group` is the patient."""
    root = Path(root)
    outlines = mass_outlines(root)
    selection = select(root) if selection is None else selection
    for r in selection.itertuples():
        ds = pydicom.dcmread(root / "images" / f"{r.image_id}.dcm")
        grey = to_uint8(ds)
        mask = fill(outlines[r.patient_id, r.side], grey.shape)
        yield Item(r.image_id, np.repeat(grey[..., None], 3, axis=2), mask, group=r.patient_id, source="cmmd")
