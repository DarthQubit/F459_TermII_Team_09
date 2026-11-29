# Data handling

No images are stored in this repository. Download each dataset from its source
(see the main README) into `data/raw/<name>/`. The CSV files in `data/splits/`
list the images used and their calibration or test part.

## From dataset to (image, mask) pairs

- **PH2**: image and mask are read as they are.
- **HC18**: the annotation is a one-pixel ellipse line. The mask is the convex
  hull of that line (hole filling fails on four ellipses cut by the image border).
- **CMMD**: 1 013 images have at least one outline labelled "mass". Patients are
  shuffled with seed 459 and drawn until exactly 300 images are reached. Only the
  oblique view of the selected breast is downloaded. Each polygon is filled; an
  image with several masses gets the union.
- **DMID**: an image is a *mass* image if `Metadata.xlsx` lists a CIRC, SPIC or
  MISC finding and a mask file exists (241). It is *normal* if its only row is
  NORM (200). The other 69 images are left out. 19 mass images also have a
  non-mass finding (column `mixed`); its mask region is removed using the finding
  centres in the metadata (`prompt_transfer.datasets.mass_only`, 13 images change). Stray dots
  below 1 % of the mask are dropped (3 images).
- **SPECT**: each study is a 50×70×70 volume. Five slices that contain
  myocardium are taken per study. Two studies without a mask
  file and one with a cropped mask are left out, which leaves 100 studies.

## Calibration / test split

The three transfer datasets are split 30 % calibration / 70 % test with seed 459
(`src/prompt_transfer/splits.py`). The unit is the patient, so no patient is in both parts.
DMID has no patient identifiers and is split by image, mass and normal images
separately. PH2 and HC18 are not split.

| Dataset | Calibration | Test |
|---|---|---|
| CMMD | 89 images (89 patients) | 211 images (209 patients) |
| DMID mass | 72 | 169 |
| DMID normal | 60 | 140 |
| SPECT | 135 slices (24 patients) | 365 slices (55 patients) |

## Expected files and folders

```
data/raw/cmmd/meta/      two files downloaded by hand from the TCIA pages:
                           TOMPEI-CMMD_v01_20250123.zip                       the outlines
                           TOMPEI-CMMD_SourceImages_v01-nbia-digest-2.xlsx    patient -> DICOM series
data/raw/cmmd/images/    filled by `python scripts/get_cmmd.py data/raw/cmmd`, which downloads
                         only the 300 images used (not the full 18 GB collection)
data/raw/dmid/Metadata.xlsx
data/raw/dmid/tiff/TIFF Images/
data/raw/dmid/roi_masks/ROI Masks/
data/raw/spect/          the PhysioNet archive, unpacked: DICOM/ and NIfTI/, directly here or
                         inside the archive's own top folder
data/raw/ph2/PH2 Dataset images/        one IMD* folder per image
data/raw/hc18/training_set/
```
