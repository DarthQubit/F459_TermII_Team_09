"""Point-decoder check: does SAM 3's click decoder work on Medical SAM3 features?

usage: check_point_decoder.py <medical sam3 weights> <sam3 weights> <out.csv> [images per dataset, about; default 50]

Medical SAM3 has no click decoder, so points borrow SAM 3's. That
decoder was trained on the original SAM 3 image encoder, not on the fine-tuned one.
This check runs the same ideal click (one per image, on the first target region) through
  sam3     : SAM 3 encoder          + SAM 3 click decoder   (matched pair)
  medsam3  : Medical SAM3 encoder   + SAM 3 click decoder   (the pair used in the study)
on evenly spaced PH2 and HC18 images. If the two give similar Dice, the mismatch is harmless.
Columns: dice_top = the mask the decoder scores highest (what the study uses),
dice_best3 = the best of its three proposals (upper limit of the decoder).
"""
import csv, itertools, sys
from pathlib import Path

import pandas as pd

from prompt_transfer import datasets, metrics, prompts
from prompt_transfer.model import Model

medsam, sam3, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
n = int(sys.argv[4]) if len(sys.argv) > 4 else 50
SETS = {"ph2": ("data/raw/ph2/PH2 Dataset images", 200), "hc18": ("data/raw/hc18/training_set", 999)}

out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["model", "dataset", "image_id", "score", "dice_top", "dice_best3"])
    w.writeheader()
    for name, weights in (("sam3", sam3), ("medsam3", medsam)):
        model = Model(weights, point_decoder=sam3)
        print(f"{name}: missing keys {len(model.load_report['missing'])}, borrowed from SAM 3 {len(model.borrowed)}", flush=True)
        for ds, (root, total) in SETS.items():
            for item in itertools.islice(datasets.LOADERS[ds](root), 0, None, max(total // n, 1)):
                xy = prompts.ideal_point(prompts.components(item.mask)[0])
                det = model.point(model.encode(item.image), xy)
                dice = [metrics.scores(m, item.mask)["dice"] for m in det.masks]
                w.writerow({"model": name, "dataset": ds, "image_id": item.image_id,
                            "score": float(det.scores[0]), "dice_top": dice[0], "dice_best3": max(dice)})
                f.flush()
            print(f"{name} {ds} done", flush=True)
        del model

r = pd.read_csv(out)
print(r.groupby(["dataset", "model"])[["dice_top", "dice_best3"]].agg(["mean", "median"]).round(4).to_string())
print(r.assign(severe=r.dice_top < metrics.SEVERE_DICE).groupby(["dataset", "model"]).agg(images=("image_id", "size"), severe=("severe", "sum")).to_string())
