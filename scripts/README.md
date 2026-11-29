# Scripts

Run from the repository root. The docstring at the top of each script gives its usage.

| Stage | Script | What it does |
|---|---|---|
| Data | `get_cmmd.py` | downloads the 300 CMMD images used |
| | `make_splits.py` | writes the image lists and the calibration/test splits |
| | `check_data.py` | counts images and draws mask overlays as a data check |
| Model runs | `run_prompts.py` | runs every prompt on every image of one dataset with one model |
| | `run_reproduction.py` | reruns the published Medical SAM3 text results on PH2 and HC18 |
| | `check_point_decoder.py` | checks SAM 3's click decoder on Medical SAM3's image features |
| Analysis | `run_taxonomy.py` | assigns a failure class to every prediction |
| | `analyze.py` | applies the prompt-selection protocol (called by `make_tables.py`) |
| | `make_tables.py` | builds the main results table and the other result tables |
