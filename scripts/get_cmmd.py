"""Download the 300 selected CMMD mass images from TCIA (about 1.3 GB on disk).

usage: get_cmmd.py <cmmd root>
The selection is fixed by a seed (prompt_transfer.cmmd.select), so every machine gets the same
images. Images already on disk are skipped, so the script can be rerun after a failure.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from prompt_transfer import cmmd

root = Path(sys.argv[1])
selection = cmmd.select(root)
patients = sorted(selection.patient_id.unique())
chunks = [selection[selection.patient_id.isin(c)] for c in np.array_split(patients, 4)]
with ThreadPoolExecutor(4) as pool:  # four patients at a time
    list(pool.map(lambda c: cmmd.download(root, c, log=lambda m: print(m, flush=True)), chunks))
have = sum((root / "images" / f"{i}.dcm").exists() for i in selection.image_id)
print(f"CMMD images on disk: {have} of {len(selection)}")
