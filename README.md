# Does Promptable Medical Segmentation Transfer Across Modalities?

This repository contains the code and results of a study that asks whether
**Medical SAM3** transfers to imaging modalities it was not trained on. Medical SAM3 is
evaluated, without any further training, on mammograms and cardiac SPECT scans with
text, point and box prompts. It is compared with **SAM 3**, the model it was fine-tuned
from, which serves as the reference. Two datasets from modalities it was trained on, PH2
and HC18, are included for comparison.

The study contributes three things:

1. **A prompt evaluation** of text, point and box prompts on five datasets, with points and boxes placed both exactly and imprecisely.
2. **A prompt-selection protocol** that tells a user which prompt to use for a new kind of image: the one needing the least effort that is not clearly worse than the best.
3. **A failure taxonomy** that sorts every failed prediction into one of eight rule-based classes, showing how each prompt fails.

## 1. Install

Python 3.10 or newer. `requirements.txt` lists the exact package versions the study was run with.

```bash
git clone https://github.com/DarthQubit/F459_TermII_Team_09
cd F459_TermII_Team_09
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

## 2. Data

No images are stored in this repository. Each dataset comes from its public source
and goes into the folder shown. How the images and masks are read, which images are
used and how they are split is documented in [`data/README.md`](data/README.md).

| Dataset | Kind of image | Source | Licence | Folder |
|---|---|---|---|---|
| CMMD images with TOMPEI-CMMD masks | mammography (unseen) | TCIA: [TOMPEI-CMMD](https://www.cancerimagingarchive.net/analysis-result/tompei-cmmd/), [CMMD](https://www.cancerimagingarchive.net/collection/cmmd/) | CC BY 4.0 | `data/raw/cmmd` |
| DMID | mammography (unseen) | [figshare](https://doi.org/10.6084/m9.figshare.24522883) | CC BY 4.0, research and education | `data/raw/dmid` |
| Myocardial perfusion SPECT | SPECT (unseen) | [PhysioNet](https://physionet.org/content/myocardial-perfusion-spect/1.0.0/) | ODbL 1.0 | `data/raw/spect` |
| PH2 | skin photos (seen) | [Kaggle mirror](https://www.kaggle.com/datasets/spacesurfer/ph2-dataset) of the PH2 database | research and education | `data/raw/ph2` |
| HC18 | fetal ultrasound (seen) | [Zenodo](https://zenodo.org/records/1327317) | CC BY 4.0 | `data/raw/hc18` |

## 3. Model weights

Both models are used with the pretrained weights released by their authors, and no
model is trained in this study. The weights are downloaded from Hugging Face (10 GB and
3.4 GB), because they are too large to store in this repository.

First install the model code and the `hf` download tool:

```bash
pip install -e ".[model]"
git clone https://github.com/AIM-Research-Lab/Medical-SAM3 external/Medical-SAM3
git -C external/Medical-SAM3 checkout b610242
```

Then download the weights:

| Model | Weights | Download command |
|---|---|---|
| Medical SAM3 | [ChongCong/Medical-SAM3](https://huggingface.co/ChongCong/Medical-SAM3) | `hf download ChongCong/Medical-SAM3 checkpoint_2D.pt --local-dir data/weights/medical-sam3` |
| SAM 3 | [facebook/sam3](https://huggingface.co/facebook/sam3) (request access on the page, then `hf auth login`) | `hf download facebook/sam3 sam3.pt --local-dir data/weights/sam3` |

## 4. Run the models

Each image is given to each model with every prompt, and the score of every
predicted mask is saved as one row in `results/main/`. This needs the data (step 2)
and the weights (step 3). A run saves after every image and continues from there if
it is started again.

```bash
python scripts/get_cmmd.py data/raw/cmmd                      # download the CMMD images used (first place the two TCIA files listed in data/README.md)

for d in cmmd dmid spect ph2 hc18; do                         # every prompt on every image
  python scripts/run_prompts.py $d medsam3 results/main/${d}_medsam3.csv
  python scripts/run_prompts.py $d sam3    results/main/${d}_sam3.csv
done

python scripts/run_taxonomy.py medsam3                        # failure class of every prediction
python scripts/run_taxonomy.py sam3
```

**The output of this step is already in the repository** (`results/`), so step 5
can be run directly after step 1, without the datasets or the weights.

The smaller runs (text reproduction, click-decoder check, the padded variant and the
merged-text test) are described in the docstring at the top of each script.

## 5. Reproduce the main results table

```bash
python scripts/make_tables.py
```

This is the exact command. It computes the result tables from the saved rows
of step 4, in under a minute. It prints the main results table first and writes it
to `results/tables/main.csv`, with the other tables next to it ([list](results/README.md)).

In the Results table below, the Medical SAM3 rows are column `dice` of `main.csv`
and the SAM 3 rows are column `dice_sam3` of `models.csv`.

## Results

Mean Dice (overlap with the expert's mask, 0 to 1).

<table>
  <tr><th rowspan="2">Dataset</th><th rowspan="2">Images</th><th rowspan="2">Model</th><th rowspan="2">Text</th><th colspan="2">Point</th><th colspan="2">Box</th></tr>
  <tr><th>ideal</th><th>perturbed</th><th>ideal</th><th>perturbed</th></tr>
  <tr><td rowspan="2"><b>CMMD</b><br>mammography</td><td rowspan="2" align="center">211</td><td>Medical SAM3</td><td align="center">0.192</td><td align="center">0.578</td><td align="center">0.567</td><td align="center">0.849</td><td align="center">0.816</td></tr>
  <tr><td>SAM 3</td><td align="center">0.008</td><td align="center">0.397</td><td align="center">0.385</td><td align="center">0.869</td><td align="center">0.843</td></tr>
  <tr><td rowspan="2"><b>DMID</b><br>mammography</td><td rowspan="2" align="center">169</td><td>Medical SAM3</td><td align="center">0.213</td><td align="center">0.576</td><td align="center">0.586</td><td align="center">0.855</td><td align="center">0.800</td></tr>
  <tr><td>SAM 3</td><td align="center">0.029</td><td align="center">0.479</td><td align="center">0.462</td><td align="center">0.888</td><td align="center">0.856</td></tr>
  <tr><td rowspan="2"><b>SPECT</b><br>heart</td><td rowspan="2" align="center">365</td><td>Medical SAM3</td><td align="center">0.248</td><td align="center">0.709</td><td align="center">0.706</td><td align="center">0.878</td><td align="center">0.821</td></tr>
  <tr><td>SAM 3</td><td align="center">0.060</td><td align="center">0.816</td><td align="center">0.813</td><td align="center">0.902</td><td align="center">0.858</td></tr>
  <tr><td rowspan="2"><b>PH2</b><br>skin</td><td rowspan="2" align="center">200</td><td>Medical SAM3</td><td align="center">0.927</td><td align="center">0.898</td><td align="center">0.898</td><td align="center">0.937</td><td align="center">0.702</td></tr>
  <tr><td>SAM 3</td><td align="center">0.186</td><td align="center">0.850</td><td align="center">0.874</td><td align="center">0.939</td><td align="center">0.824</td></tr>
  <tr><td rowspan="2"><b>HC18</b><br>fetal ultrasound</td><td rowspan="2" align="center">200</td><td>Medical SAM3</td><td align="center">0.933</td><td align="center">0.947</td><td align="center">0.951</td><td align="center">0.588</td><td align="center">0.253</td></tr>
  <tr><td>SAM 3</td><td align="center">0.241</td><td align="center">0.781</td><td align="center">0.808</td><td align="center">0.833</td><td align="center">0.755</td></tr>
</table>

- **Text:** the mean over the text phrases of the dataset (three for mammography and SPECT, one for PH2 and HC18).
- **Ideal / perturbed:** a point or box placed exactly, or moved slightly at random to imitate an imprecise user.
- **Unseen data:** CMMD, DMID and SPECT (test part). PH2 and HC18 are kinds of image Medical SAM3 was trained on.
- **Same protocol for both models:** the inference rules of the Medical SAM3 authors' evaluation code, so each model is tested as released.
- **Points:** the public Medical SAM3 weights have no click decoder, so its points use SAM 3's click decoder.
- **Selection protocol:** on unseen images text fails, points are moderate and boxes work, so the protocol recommends the box for mammography and for SPECT.
- **Failure taxonomy:** text most often marks the wrong place, clicks on mammograms leak or miss the boundary, clicks on SPECT fill the hollow of the heart wall, and 97 % of Medical SAM3's failures fit one of the eight classes.

## Method

- **Prompts:** three fixed text phrases per kind of image; the ideal point is the target pixel farthest from its edge; the ideal box is the tightest box.
- **Inference rules:** those of the Medical SAM3 evaluation code, for both models: the image is stretched to the square input, and the highest-scoring region above 0.1 confidence is the answer. A variant (image padded instead of stretched; box answered by the region that overlaps it most) was also run for Medical SAM3 and changes Dice by at most 0.044 (`results/tables/rules.csv`).
- **Selection protocol:** recommend the lowest-effort prompt (text, then point, then box) whose calibration Dice is within 0.02 of the best one, judged by a one-sided 95 % bootstrap lower bound on the difference.
- **Failure taxonomy:** every prediction with Dice below 0.8, and every false alarm on a normal image, gets the first class it matches: False alarm, Miss, Wrong target, Hollow filled, Leakage, Under-segmentation, Fragmentation, Boundary error.

## Repository layout

```
src/prompt_transfer/   the package: model wrapper, prompt simulator, metrics, selection protocol,
                       failure taxonomy, dataset loaders
scripts/               one script per step; make_tables.py builds the result tables
tests/                 unit tests (pip install pytest==8.3.5 && pytest -q tests)
data/                  image lists, calibration/test splits, data handling notes
results/               stored results of every run; results/tables/ holds the result tables
```

## Acknowledgements

Built on [Medical SAM3](https://github.com/AIM-Research-Lab/Medical-SAM3) and
[SAM 3](https://github.com/facebookresearch/sam3), and on the datasets listed above.
