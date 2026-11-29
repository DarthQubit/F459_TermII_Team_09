"""Final data check: count every dataset and save one picture per dataset.

usage: check_data.py <data/raw> <data/splits> <out dir> [images per dataset, default 2]
Prints the image counts next to the expected counts and saves
overlays (image with the reference mask outlined in red) so a person can see that
image and mask line up. Exits with an error if a count differs.
"""
import itertools, sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.segmentation import find_boundaries

from prompt_transfer import cmmd, datasets, spect

raw, split_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
k = int(sys.argv[4]) if len(sys.argv) > 4 else 2
out.mkdir(parents=True, exist_ok=True)


def overlay(name, image_id, image, mask, side=700):
    """Save the image, shrunk or enlarged to about `side` pixels, with the mask edge in red."""
    rgb = image if image.ndim == 3 else np.repeat(image[..., None], 3, axis=2)
    f = side / max(mask.shape)
    size = (round(mask.shape[1] * f), round(mask.shape[0] * f))
    small = np.array(Image.fromarray(rgb).resize(size, Image.BILINEAR))
    m = np.array(Image.fromarray(mask).resize(size, Image.NEAREST))
    edge = find_boundaries(m, mode="thick")
    small[edge] = (255, 0, 0)
    Image.fromarray(small).save(out / f"{name}_{image_id[-24:]}.png")


expected = {"ph2": 200, "hc18": 999, "cmmd mass": 300, "dmid mass": 241, "dmid normal": 200, "spect slices": 500}
found = {}

found["ph2"] = len(list((raw / "ph2" / "PH2 Dataset images").glob("IMD*")))
found["hc18"] = len(list((raw / "hc18" / "training_set").glob("*_Annotation.png")))
for name, root in [("ph2", raw / "ph2" / "PH2 Dataset images"), ("hc18", raw / "hc18" / "training_set")]:
    for it in itertools.islice(datasets.LOADERS[name](root), k):
        overlay(name, it.image_id, it.image, it.mask)

sel = pd.read_csv(split_dir / "cmmd.csv")
assert sel.image_id.tolist() == cmmd.select(raw / "cmmd").image_id.tolist(), "cmmd.csv differs from the seeded selection"
found["cmmd mass"] = sum((raw / "cmmd" / "images" / f"{i}.dcm").exists() for i in sel.image_id)
picks = pd.concat([sel[sel.n_masses == 1].head(k - 1), sel[sel.n_masses > 1].head(1)]).rename(columns={"group": "patient_id"})
for it in cmmd.cmmd(raw / "cmmd", picks):
    overlay("cmmd", it.image_id, it.image, it.mask)

d = datasets.dmid_table(raw / "dmid")
found["dmid mass"], found["dmid normal"] = int((d.kind == "mass").sum()), int((d.kind == "normal").sum())
missing = [i for i in d.image_id if not (raw / "dmid" / "tiff" / "TIFF Images" / f"{i}.tif").exists()]
assert not missing, f"DMID image files missing: {missing[:5]}"
for it in itertools.islice(datasets.dmid(raw / "dmid", kinds=("mass",)), k):
    overlay("dmid", it.image_id, it.image, it.mask)

slices, excluded = spect.load_slices(raw / "spect")
found["spect slices"] = len(slices)
for s in slices[: k * 5 : 5]:
    overlay("spect", s.image_id, s.image, s.mask, side=420)

t = pd.DataFrame({"expected": expected, "found": found})
t["ok"] = t.expected == t.found
print(t.to_string())
print(f"SPECT: {len({s.study_uid for s in slices})} studies, {len({s.patient_id for s in slices})} patients, excluded {excluded}")
for name in ("cmmd", "dmid", "spect"):
    s = pd.read_csv(split_dir / f"{name}.csv")
    print(f"split {name}: " + ", ".join(f"{p} {n}" for p, n in s.part.value_counts().sort_index().items()))
print(f"overlays saved in {out}")
sys.exit(0 if t.ok.all() else 1)
