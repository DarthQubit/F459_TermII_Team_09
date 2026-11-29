"""Text-prompt reproduction run: one prompt per image, highest-scoring mask.

usage: run_reproduction.py <dataset: ph2 | hc18> <data root> <checkpoint> <out.csv> [max images]
Rows are appended as they are computed; rerunning continues where the file stops.
"""
import csv, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

from prompt_transfer import datasets, metrics, prompts
from prompt_transfer.model import Model

FIELDS = ["image_id", "n_det", "score", "dice", "iou", "precision", "recall"]
name, root, checkpoint, out = sys.argv[1:5]
limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
out = Path(out)
out.parent.mkdir(parents=True, exist_ok=True)
fresh = not out.exists() or out.stat().st_size == 0
done = set() if fresh else set(pd.read_csv(out, dtype={"image_id": str})["image_id"])
prompt = prompts.TEXT[name][0]
model = Model(checkpoint)
print(f"device {model.device} | prompt '{prompt}' | missing keys {len(model.load_report['missing'])}"
      f" | unexpected keys {len(model.load_report['unexpected'])} | already done {len(done)}", flush=True)
t0, new = time.time(), 0
with open(out, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if fresh:
        w.writeheader()
    for n, item in enumerate(datasets.LOADERS[name](root)):
        if limit and n >= limit:
            break
        if item.image_id in done:
            continue
        det = model.text(model.encode(item.image), prompt)
        pred = det.best()
        if pred is None:
            pred = np.zeros_like(item.mask)
        w.writerow({"image_id": item.image_id, "n_det": len(det.scores),
                    "score": float(det.scores[0]) if len(det.scores) else "", **metrics.scores(pred, item.mask)})
        f.flush()
        new += 1
        if new % 50 == 0:
            print(f"{len(done) + new} images | {(time.time() - t0) / new:.2f} s/image", flush=True)
r = pd.read_csv(out)
print(f"{name}: n={len(r)} | Dice {r.dice.mean():.4f} | IoU {r.iou.mean():.4f} | no detection {int((r.n_det == 0).sum())}"
      f" | Dice<0.5 {int((r.dice < metrics.SEVERE_DICE).sum())}")
