"""Write the image lists and calibration/test splits to data/splits/.

usage: make_splits.py <data/raw> <data/splits>
Writes one table per transfer dataset (cmmd.csv, dmid.csv, spect.csv) with the columns
image_id, group, kind (mass / normal / myocardium) and part (calibration / test), and
hc18_subset.csv, the 200 HC18 images drawn at random for the prompt runs (run_prompts.py).
These files are small and go into git, so every machine uses the same images and split.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from prompt_transfer import cmmd, datasets, spect, splits
from prompt_transfer.prompts import SEED

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

c = cmmd.select(raw / "cmmd").rename(columns={"patient_id": "group"})
c["kind"] = "mass"
d = datasets.dmid_table(raw / "dmid")
d["group"] = d["image_id"]
slices, _ = spect.load_slices(raw / "spect")
s = pd.DataFrame({"image_id": [x.image_id for x in slices], "group": [x.patient_id for x in slices], "kind": "myocardium"})

tables = {"cmmd": splits.assign(c, "cmmd"), "dmid": splits.assign(d, "dmid", by="kind"), "spect": splits.assign(s, "spect")}
for name, t in tables.items():
    t.to_csv(out / f"{name}.csv", index=False)
    n = t.groupby(["kind", "part"]).agg(images=("image_id", "size"), groups=("group", "nunique"))
    print(f"== {name}: {len(t)} images, {t['group'].nunique()} groups\n{n.to_string()}")

ids = sorted(p.name[: -len("_Annotation.png")] for p in (raw / "hc18" / "training_set").glob("*_Annotation.png"))
grid = sorted(np.random.default_rng(SEED).choice(ids, size=200, replace=False))
pd.DataFrame({"image_id": grid}).to_csv(out / "hc18_subset.csv", index=False)
print(f"== hc18 sample: {len(grid)} of {len(ids)} images")
