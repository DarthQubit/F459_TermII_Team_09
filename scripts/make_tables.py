"""All result tables, built from the saved score tables. No model is run.

usage: make_tables.py [out dir, default results/tables]

Reads
  results/main/             Medical SAM3 and SAM 3 with the Medical SAM3 authors' inference rules
  results/variants/padded/   Medical SAM3 with the padded variant (image padded, box answer by overlap)
  results/variants/merged_text/ CMMD with merged text (tried and dropped)
  results/reproduction/     text reproduction on PH2 and HC18
and writes one CSV per table:
  main.csv           MAIN RESULTS TABLE: Medical SAM3; Dice with 95 % interval, IoU,
                     severe-failure rate per dataset and prompt
  phrases.csv        text Dice per phrase (the spread over phrasings) and false alarms on normals
  rule.csv           selection rule on the calibration part (all margins, perturbed and ideal)
  policies.csv       test comparison: always text / point / box, recommended, oracle
  models.csv         Medical SAM3 against SAM 3 (both with the authors' rules), paired difference
  rules.csv          Medical SAM3: padded variant against the authors' rules, paired difference
  merged_text.csv    CMMD: top detection against all detections merged
  taxonomy.csv       failure share and class counts per dataset, prompt and model
  reproduction.csv   PH2 and HC18 text reproduction against the published numbers

Transfer datasets (CMMD, DMID, SPECT) are reported on their test part, PH2 and HC18 on all
images used. Text Dice is the mean over the phrasings of each image. Intervals are 95 %
bootstrap intervals over patients (images for DMID, PH2 and HC18), stratified by dataset.
"""
import subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd

from prompt_transfer import data, metrics, prompts, selection, taxonomy

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/tables")
MAIN, PADDED, MERGED = Path("results/main"), Path("results/variants/padded"), Path("results/variants/merged_text")
GROUPS = {"Mammography": ["cmmd", "dmid"], "CMMD": ["cmmd"], "DMID": ["dmid"], "SPECT": ["spect"], "PH2": ["ph2"], "HC18": ["hc18"]}
KINDS = ["text", "point ideal", "point perturbed", "box ideal", "box perturbed"]
PUBLISHED = {"ph2": (0.927, 0.875), "hc18": (0.926, 0.869)}     # Medical SAM3 paper, Dice and IoU


def load(res: Path, sets: list[str], model: str) -> pd.DataFrame:
    """Score rows of the given datasets: the test part where a split exists, else all images."""
    parts = []
    for s in sets:
        g = pd.read_csv(res / f"{s}_{model}.csv", dtype={"image_id": str, "group": str})
        keep = data.test_ids(s)
        parts.append(g if keep is None else g[g.image_id.isin(keep)])
    g = pd.concat(parts)
    g["kind"] = data.kind(g)
    return g


def per_image(g: pd.DataFrame, kind: str) -> pd.DataFrame:   # selection.per_image is the wide form used by the rule
    """One row per target image for one prompt kind (text: mean over the phrasings)."""
    g = g[(g.target == 1) & (g.kind == kind)]
    return g.groupby("image_id").agg(dice=("dice", "mean"), iou=("iou", "mean"), precision=("precision", "mean"),
                                     recall=("recall", "mean"), source=("source", "first"), group=("group", "first"))


def summary(t: pd.DataFrame) -> dict:
    lo, hi = selection.interval(t.dice, t.group, t.source)
    return {"images": len(t), "dice": t.dice.mean(), "ci_low": lo, "ci_high": hi, "iou": t.iou.mean(),
            "precision": t.precision.mean(), "recall": t.recall.mean(), "severe_rate": (t.dice < metrics.SEVERE_DICE).mean()}


def paired(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Mean Dice of a and b on the same images and the paired difference a - b with its interval."""
    assert a.index.equals(b.index), "not the same images"
    lo, hi = selection.interval(a.dice - b.dice, a.group, a.source)
    return {"images": len(a), "dice_a": a.dice.mean(), "dice_b": b.dice.mean(), "diff": (a.dice - b.dice).mean(),
            "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0)}


def save(name: str, rows) -> pd.DataFrame:
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n== {name}\n{t.round(3).to_string(index=False)}")
    return t


OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250)
# analyze.py rewrites <results dir>/analysis_<model>_*.csv; its output is deterministic
run = lambda *a: subprocess.run([sys.executable, *a], check=True, stdout=subprocess.DEVNULL)
run("scripts/analyze.py", "medsam3")                       # selection rule and policies
run("scripts/analyze.py", "sam3")
run("scripts/analyze.py", "medsam3", str(PADDED))

# --- main results: Medical SAM3 -----------------------------------------------------------------
rows = []
for name, sets in GROUPS.items():
    g = load(MAIN, sets, "medsam3")
    rows += [{"data": name, "prompt": k, **summary(per_image(g, k))} for k in KINDS]
main = save("main", rows)

# --- text per phrase, and false alarms on normal images ----------------------------------------
rows = []
SOURCES = ((MAIN, "medsam3", "authors"), (MAIN, "sam3", "authors"), (PADDED, "medsam3", "padded"))
for res, model, rules in SOURCES:
    for name in data.NAMES:
        g = load(res, [name], model)
        g = g[g.prompt == "text"]
        for phrase, p in g.groupby("variant", sort=False):
            t, normal = p[p.target == 1], p[p.target == 0]
            rows.append({"model": model, "rules": rules, "data": name, "phrase": phrase, "images": len(t), "dice": t.dice.mean(),
                         "iou": t.iou.mean(), "precision": t.precision.mean(), "recall": t.recall.mean(),
                         "no_detection": (t.n_det == 0).mean(), "detections_median": t.n_det.median(),
                         "normal_images": len(normal), "false_alarm_rate": normal.false_alarm.mean() if len(normal) else np.nan})
save("phrases", rows)

# --- selection rule and policies ----------------------------------------------------------------
tag = lambda res, model, rules, kind: pd.read_csv(res / f"analysis_{model}_{kind}.csv").assign(model=model, rules=rules)
save("rule", pd.concat(tag(*s, "rule") for s in SOURCES))
save("policies", pd.concat(tag(*s, "test") for s in SOURCES))

# --- Medical SAM3 against SAM 3 ----------------------------------------------------------------
rows = []
for name, sets in GROUPS.items():
    med, ref = load(MAIN, sets, "medsam3"), load(MAIN, sets, "sam3")
    for k in KINDS:
        a, b = per_image(med, k), per_image(ref, k)
        p, ref_summary = paired(a, b), summary(b)
        rows.append({"data": name, "prompt": k, "images": p["images"], "dice_medsam3": p["dice_a"], "dice_sam3": p["dice_b"],
                     "sam3_ci_low": ref_summary["ci_low"], "sam3_ci_high": ref_summary["ci_high"],
                     "severe_medsam3": (a.dice < metrics.SEVERE_DICE).mean(), "severe_sam3": (b.dice < metrics.SEVERE_DICE).mean(),
                     "diff": p["diff"], "ci_low": p["ci_low"], "ci_high": p["ci_high"], "excludes_zero": p["excludes_zero"]})
models = save("models", rows)

# --- Medical SAM3: padded variant against authors' rules----------------------------------------
rows = []
for name, sets in GROUPS.items():
    new, old = load(PADDED, sets, "medsam3"), load(MAIN, sets, "medsam3")
    for k in KINDS:
        p = paired(per_image(new, k), per_image(old, k))
        rows.append({"data": name, "prompt": k, "images": p["images"], "dice_padded": p["dice_a"], "dice_authors": p["dice_b"],
                     "diff": p["diff"], "ci_low": p["ci_low"], "ci_high": p["ci_high"], "excludes_zero": p["excludes_zero"]})
save("rules", rows)

# --- merged text on CMMD (all 300 images; both with the padded image) ---------------------------
top = pd.read_csv(PADDED / "cmmd_medsam3.csv", dtype={"image_id": str, "group": str}).query("prompt == 'text'")
mer = pd.read_csv(MERGED / "cmmd_medsam3.csv", dtype={"image_id": str, "group": str}).query("prompt == 'text'")
ref_px = (top.pred_px * top.precision / top.recall.where(top.recall > 0)).groupby(top.image_id).first()   # |G| = |M ∩ G| / recall
rows = []
for phrase in prompts.TEXT["mammography"]:
    a, b = (t[t.variant == phrase].set_index("image_id") for t in (top, mer))
    p = paired(b, a)
    rows.append({"phrase": phrase, "images": len(a), "dice_top": a.dice.mean(), "dice_merged": b.dice.mean(), "diff": p["diff"],
                 "ci_low": p["ci_low"], "ci_high": p["ci_high"], "precision_top": a.precision.mean(), "precision_merged": b.precision.mean(),
                 "recall_top": a.recall.mean(), "recall_merged": b.recall.mean(), "detections_median": a.n_det.median(),
                 "pred_px_top_median": a.pred_px.median(), "pred_px_merged_median": b.pred_px.median()})
save("merged_text", rows)
print(f"median reference size on CMMD (images where it can be recovered): {ref_px.median():.0f} px")

# --- failure taxonomy ----------------------------------------------------------------------------
rows = []
for res, model, rules in SOURCES:
    f = res / f"taxonomy_{model}.csv"
    if not f.exists():
        print(f"{f} missing: run scripts/run_taxonomy.py {model} {res}")
        continue
    t = pd.read_csv(f, dtype={"image_id": str}, keep_default_na=False)
    t["kind"] = data.kind(t)
    for (name, kind), g in t.groupby(["dataset", "kind"], sort=False):
        fails = g[g.failure_class != ""]
        rows.append({"model": model, "rules": rules, "data": name, "prompt": kind, "predictions": len(g), "failures": len(fails),
                     "failure_share": len(fails) / len(g), **{c: int((fails.failure_class == c).sum()) for c in taxonomy.CLASSES}})
tax = save("taxonomy", rows)
for (model, rules), g in tax.groupby(["model", "rules"]):
    print(f"{model} ({rules} rules): {g.failures.sum()} failures of {g.predictions.sum()} predictions, "
          f"unclassified {g.Unclassified.sum() / g.failures.sum():.3f}")

# --- reproduction -------------------------------------------------------------------------------
rows = []
for name, (dice, iou) in PUBLISHED.items():
    r = pd.read_csv(f"results/reproduction/{name}.csv", dtype={"image_id": str})
    ones = pd.Series("all", index=r.index)
    lo, hi = selection.interval(r.dice, r.image_id, ones)
    ilo, ihi = selection.interval(r.iou, r.image_id, ones)
    rows.append({"data": name, "images": len(r), "dice": r.dice.mean(), "dice_ci_low": lo, "dice_ci_high": hi, "dice_published": dice,
                 "iou": r.iou.mean(), "iou_ci_low": ilo, "iou_ci_high": ihi, "iou_published": iou,
                 "no_detection": int((r.n_det == 0).sum()), "severe": int((r.dice < metrics.SEVERE_DICE).sum())})
save("reproduction", rows)

print(f"\nwrote tables to {OUT}/")
