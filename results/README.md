# Results

Stored results of every model run. `python scripts/make_tables.py` rebuilds `tables/` from them.

| Folder or file | Content |
|---|---|
| `main/` | **main results**: Medical SAM3 and SAM 3, every prompt on every image, with the inference rules of the Medical SAM3 evaluation code |
| `variants/padded/` | Medical SAM3 only, with a variant of the rules: image padded instead of stretched, box answered by the region that overlaps it most |
| `variants/merged_text/` | the merged-text test on CMMD |
| `reproduction/` | rerun of the published Medical SAM3 text results: `ph2.csv` and `hc18.csv`, one row per image |
| `point_check.csv` | check of the borrowed click decoder |
| `tables/` | the result tables built by `make_tables.py` |

In file names, `medsam3` is Medical SAM3 and `sam3` is SAM 3.

## Files in `main/` and `variants/padded/`

| File | Example | Content |
|---|---|---|
| `DATASET_MODEL.csv` | `cmmd_medsam3.csv`, `spect_sam3.csv` | one row per image and prompt, with Dice, IoU, precision and recall |
| `analysis_MODEL_*.csv` | `analysis_medsam3_rule.csv` | selection rule, test comparison, false alarms |
| `taxonomy_MODEL.csv` | `taxonomy_medsam3.csv` | failure class of every prediction |

## Files in `tables/`

| File | Content |
|---|---|
| `main.csv` | **main results table**: mean Dice with 95 % confidence interval, IoU, precision, recall, and the share of images with Dice below 0.5, per dataset and prompt |
| `models.csv` | Medical SAM3 against SAM 3, with the paired difference |
| `rule.csv` | the selection rule applied on the calibration part |
| `policies.csv` | the recommended prompt on the test part, against always text, always point, always box, and the best prompt per image chosen in hindsight |
| `taxonomy.csv` | number of failures in each class, per dataset, prompt and model |
| `phrases.csv` | Dice of each text phrase; false alarms on normal mammograms |
| `rules.csv` | Medical SAM3 with the padded variant against the main rules |
| `merged_text.csv` | a third text rule that was tested and dropped |
| `reproduction.csv` | our rerun of the published Medical SAM3 results on PH2 and HC18 |

`main.csv` also has a pooled mammography row: the 380 test images of CMMD and DMID
in one list, which is the group the selection rule uses.
