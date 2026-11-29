"""Failure taxonomy: give every failed prediction of one model a class.

usage: run_taxonomy.py <model: medsam3 | sam3> [results dir, default results/main]
Reads the score tables and the saved masks of run_prompts.py. A prediction is a failure if
Dice < 0.8 on a target image or if it is a false alarm on a normal image. The transfer
datasets are judged on their test part only; PH2 and HC18 on all images used.
Writes <results dir>/taxonomy_<model>.csv (one row per prediction, class empty = no failure)
and prints the class counts per dataset and prompt.
"""
import sys
from pathlib import Path

import pandas as pd

from prompt_transfer import data, taxonomy

model = sys.argv[1]
res = Path(sys.argv[2] if len(sys.argv) > 2 else "results/main")
rows = []
for name in data.NAMES:
    table = res / f"{name}_{model}.csv"
    if not table.exists():
        print(f"{name}: no score table, skipped")
        continue
    grid = pd.read_csv(table, dtype={"image_id": str}).set_index("image_id")
    test = data.test_ids(name)
    wanted = set(grid.index) if test is None else set(grid.index) & test
    for item in data.items(name, keep=wanted):
        for r in grid.loc[[item.image_id]].itertuples():
            pred = data.load_mask(res, name, model, item.image_id, r.prompt, r.variant)
            rows.append({"dataset": name, "image_id": item.image_id, "prompt": r.prompt, "variant": r.variant, "dice": r.dice,
                         "failure_class": taxonomy.classify(pred, item.mask, hollow_target=name in data.HOLLOW) or ""})
    print(f"{name}: done", flush=True)

out = pd.DataFrame(rows)
out.to_csv(res / f"taxonomy_{model}.csv", index=False)
out["kind"] = data.kind(out)
fails = out[out.failure_class != ""]
pd.set_option("display.width", 220)
print("\nfailures / predictions:")
print((fails.groupby(["dataset", "kind"]).size() / out.groupby(["dataset", "kind"]).size()).fillna(0).round(3).unstack().to_string())
print("\nfailure classes (counts):")
print(fails.groupby(["dataset", "kind", "failure_class"]).size().unstack(fill_value=0)
      .reindex(columns=[c for c in taxonomy.CLASSES if c in set(fails.failure_class)]).to_string())
print(f"\nunclassified share of failures: {(fails.failure_class == 'Unclassified').mean():.3f}")
