"""Selection rule on the calibration part, comparison on the test part.

usage: analyze.py <model: medsam3 | sam3> [results dir, default results/main]
Reads the score tables of run_prompts.py and the splits (make_splits.py) and prints, per
modality (mammography = CMMD + DMID pooled, SPECT):
  1. calibration means, lower bounds and the recommended prompt (delta 0.02; also 0.01, 0.05;
     also with ideal points and boxes)
  2. test Dice with 95 % bootstrap interval and severe-failure rate (Dice < 0.5) for
     always-text, always-point, always-box, the recommended prompt and the hindsight oracle
  3. false-alarm rate of text on normal test images
The tables are also written to <results dir>/analysis_<model>_*.csv.
"""
import sys
from pathlib import Path

import pandas as pd

from prompt_transfer import data, metrics, selection

model = sys.argv[1]
res = Path(sys.argv[2] if len(sys.argv) > 2 else "results/main")
MODALITIES = {"mammography": ["cmmd", "dmid"], "spect": ["spect"]}

rule_rows, test_rows, alarm_rows = [], [], []
for modality, sets in MODALITIES.items():
    files = [res / f"{s}_{model}.csv" for s in sets]
    if not all(f.exists() for f in files):
        print(f"{modality}: score tables missing, skipped")
        continue
    grid = pd.concat(pd.read_csv(f, dtype={"image_id": str, "group": str}) for f in files)
    part = pd.concat(pd.read_csv(data.SPLITS / f"{s}.csv", dtype={"image_id": str}) for s in sets).set_index("image_id").part
    grid = grid[grid.image_id.isin(part.index)]

    for quality in ("perturbed", "ideal"):
        table = selection.per_image(grid, quality)
        cal, test = table[part.loc[table.index] == "calibration"], table[part.loc[table.index] == "test"]
        for delta in (0.01, 0.02, 0.05):
            r = selection.recommend(cal, delta)
            rule_rows.append({"modality": modality, "quality": quality, "delta": delta, "calibration_images": len(cal),
                              "calibration_groups": cal.group.nunique(), "best": r["best"], "recommended": r["choice"],
                              **{f"mean_{p}": r["means"][p] for p in selection.ORDER},
                              **{f"lb_{p}": r["lower_bound"][p] for p in selection.ORDER}})
            if quality == "perturbed" and delta == selection.DELTA:
                policies = {f"always {p}": test[p] for p in selection.ORDER}
                policies["recommended (" + r["choice"] + ")"] = test[r["choice"]]
                policies["oracle"] = test[list(selection.ORDER)].max(axis=1)
                for name, dice in policies.items():
                    lo, hi = selection.interval(dice, test.group, test.source)
                    test_rows.append({"modality": modality, "policy": name, "test_images": len(test), "dice": dice.mean(),
                                      "ci_low": lo, "ci_high": hi, "severe_rate": (dice < metrics.SEVERE_DICE).mean()})

    normal = grid[(grid.target == 0) & (part.loc[grid.image_id].values == "test")]
    for phrase, g in normal.groupby("variant"):
        alarm_rows.append({"modality": modality, "phrase": phrase, "normal_test_images": len(g), "false_alarm_rate": g.false_alarm.mean()})

pd.set_option("display.width", 220)
for name, rows in (("rule", rule_rows), ("test", test_rows), ("false_alarm", alarm_rows)):
    if rows:
        t = pd.DataFrame(rows)
        t.to_csv(res / f"analysis_{model}_{name}.csv", index=False)
        print(f"\n== {name} ({model})\n{t.round(4).to_string(index=False)}")
