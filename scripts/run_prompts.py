"""Runs every prompt type on every image of one dataset, for one model.

usage: run_prompts.py <dataset> <model> <out.csv> [rules] [max images]
  dataset : cmmd | dmid | spect | ph2 | hc18 (hc18 = the 200 sampled images)
  model   : medsam3 (Medical SAM3 encoder, clicks through SAM 3's click decoder)
            sam3    (the original SAM 3, used as the reference)
  rules   : authors (default; all main results, results/main)
                    the rules of the Medical SAM3 evaluation code: the image is stretched to the
                    1008 x 1008 input; text and box keep the highest-scoring detection
            padded  a variant tested for Medical SAM3 only (results/variants/padded): the image is
                    padded to a square, so its shape is kept, and a box keeps the detection that
                    overlaps the given box most; text keeps the highest-scoring detection
            merged  the padded rules plus extra "text_merged" rows. Only for the test of merged
                    text, which was tried and dropped (results/variants/merged_text).

For each image the picture is encoded once, then these prompts are tried:
  text         3 phrasings for mammography and SPECT, 1 for PH2 and HC18   (variant = the phrase)
  text_merged  rules "merged" only: the same phrasings, with all detections above 0.1 joined
               into one mask
  point        one click per target region, ideal and perturbed            (variant = ideal | perturbed)
  box          one box per target region, ideal and perturbed              (variant = ideal | perturbed)
With several target regions, the masks from the separate clicks or boxes are merged.
Normal images (empty reference) get text only; `false_alarm` says whether more than
50 pixels were predicted.

One row per (image, prompt, variant) is appended to <out.csv>. Each predicted mask is
saved as a 1-bit PNG in <out>_masks/ for the failure taxonomy. Rerunning continues
after the last finished image.
"""
import csv, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from prompt_transfer import data, metrics, prompts
from prompt_transfer.model import Model

WEIGHTS = Path("data/weights")
SAM3 = WEIGHTS / "sam3" / "sam3.pt"
MEDSAM3 = WEIGHTS / "medical-sam3" / "checkpoint_2D.pt"
if MEDSAM3.with_name("model_only.pt").exists():   # optional weights-only copy of the same checkpoint, quicker to load
    MEDSAM3 = MEDSAM3.with_name("model_only.pt")
CHECKPOINT = {"medsam3": MEDSAM3, "sam3": SAM3}
RULES = {"padded": {"pad": True, "merged_text": False, "pick": "overlap"},
         "merged": {"pad": True, "merged_text": True, "pick": "overlap"},
         "authors": {"pad": False, "merged_text": False, "pick": "score"}}
FIELDS = ["image_id", "source", "group", "target", "n_regions", "prompt", "variant", "n_det", "score",
          "dice", "iou", "precision", "recall", "pred_px", "false_alarm", "seconds"]


def union(dets, shape):
    """Merge the top mask of each per-region prediction.

    Returns the merged mask, the lowest of the regions' scores, and the number of regions answered
    (stored in the `n_det` column, which for text is the number of detections)."""
    out, scores = np.zeros(shape, dtype=bool), []
    for d in dets:
        if d.best() is not None:
            out |= d.best()
            scores.append(float(d.scores[0]))
    return out, (min(scores) if scores else ""), len(scores)


name, model_name, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
rules_name = sys.argv[4] if len(sys.argv) > 4 else "authors"
rules = RULES[rules_name]
limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
mask_dir = out.with_name(out.stem + "_masks")
mask_dir.mkdir(parents=True, exist_ok=True)
fresh = not out.exists() or out.stat().st_size == 0
done = set() if fresh else set(pd.read_csv(out, dtype={"image_id": str})["image_id"])
model = Model(CHECKPOINT[model_name], point_decoder=SAM3)
print(f"{name} | {model_name} on {model.device} | rules {rules_name} | missing keys {len(model.load_report['missing'])}"
      f" | borrowed from SAM 3 {len(model.borrowed)} | already done {len(done)}", flush=True)

t0, new = time.time(), 0
with open(out, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if fresh:
        w.writeheader()
    for n, item in enumerate(data.items(name)):
        if limit and n >= limit:
            break
        if item.image_id in done:
            continue
        t_img = time.time()
        target = bool(item.mask.any())
        regions = prompts.simulate(item.image_id, item.mask) if target else []
        state = model.encode(item.image, pad=rules["pad"])
        preds = []  # (prompt, variant, mask, score, number of detections)
        empty = np.zeros(item.mask.shape, dtype=bool)
        for phrase in prompts.phrases(name):
            d = model.text(state, phrase)
            score, n_det = (float(d.scores[0]) if len(d.scores) else ""), len(d.scores)
            preds.append(("text", phrase, d.best() if n_det else empty, score, n_det))
            if rules["merged_text"]:
                preds.append(("text_merged", phrase, model.merged(state).best() if n_det else empty, score, n_det))
        for variant, point, box in (("ideal", "point_ideal", "box_ideal"), ("perturbed", "point_pert", "box_pert")):
            if not target:
                break
            preds.append(("point", variant, *union([model.point(state, getattr(r, point)) for r in regions], item.mask.shape)))
            preds.append(("box", variant, *union([model.box(state, getattr(r, box), pick=rules["pick"]) for r in regions], item.mask.shape)))
        seconds = time.time() - t_img
        for prompt, variant, pred, score, n_det in preds:
            row = {"image_id": item.image_id, "source": item.source, "group": item.group, "target": int(target),
                   "n_regions": len(regions), "prompt": prompt, "variant": variant, "n_det": n_det, "score": score,
                   "pred_px": int(pred.sum()), "seconds": round(seconds, 2)}
            if target:
                row.update(metrics.scores(pred, item.mask))
            else:
                row["false_alarm"] = int(metrics.false_alarm(pred))
            w.writerow(row)
            Image.fromarray(pred).save(data.mask_file(mask_dir, item.image_id, prompt, variant), bits=1, optimize=True)
        f.flush()
        new += 1
        if new % 10 == 0:
            print(f"{len(done) + new} images | {(time.time() - t0) / new:.1f} s/image", flush=True)

r = pd.read_csv(out)
print(f"\n{name} | {model_name} | {r.image_id.nunique()} images | {r.groupby('image_id').seconds.first().mean():.1f} s/image")
tg = r[r.target == 1]
if len(tg):
    s = tg.groupby(["prompt", "variant"]).agg(images=("dice", "size"), dice=("dice", "mean"), iou=("iou", "mean"),
                                              severe=("dice", lambda d: int((d < metrics.SEVERE_DICE).sum())))
    print(s.round(4).to_string())
if (r.target == 0).any():
    print("false-alarm rate on normal images, per phrase:")
    print(r[r.target == 0].groupby("variant").false_alarm.mean().round(3).to_string())
