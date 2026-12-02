# First Affiliated Hospital cohort subset

This repository contains paired IVUS images and expert lipid-plaque masks from ten First Affiliated Hospital (FAH) cases. A separate NRRD archive contains the complete pullbacks of three of these cases.

## Paired frames in the repository

Sampling used the existing FAH case assignments. A NumPy generator seeded with 42 selected cases within each split without replacement. Two positive frames per selected case were taken near one-third and two-thirds of that case's ordered positive-frame list.

| Original split | Full FAH imaging cases | Full positive frames | Released cases | Released positive frames |
| --- | ---: | ---: | ---: | ---: |
| Training | 25 | 2,556 | 4 | 8 |
| Validation | 5 | 584 | 2 | 4 |
| Test | 7 | 884 | 4 | 8 |

The original FAH split manifest has SHA-256 `7d4e31d5e7bef70e239e0800bfc6db33e3973ce89397b5025cfc859149e94579`. Each case belongs to one split. Case numbers and frame numbers are specific to this subset. The frame numbers 1 and 2 denote sample order. The pair may be separated by many frames in the original pullback. The unit of aggregation is an imaging case.

Each image and its co-registered mask are 512 × 512, single-channel uint8 NumPy arrays. Mask values are 0 (background) and 1 (lipid plaque). The original processed image orientation and intensity scale are preserved. A fixed corner rectangle covering the scanner's frame-number overlay was zeroed in each image (rows 364–511, columns 0–51, zero-based). The masks have no foreground in this rectangle and were preserved. The files contain pixel arrays and array dimensions, with no DICOM or NRRD headers.

The files under `FAH/{train,val,test}/case_NNN/` are indexed by `data_splits.json`. Paths in the index are relative to the repository root. From that root, run `python prepare_data.py` to validate every pair and rebuild the index at `data_processed/data_splits.json`. The checked-in index is ready for immediate use.

## Complete NRRD pullbacks

The archive `fah-nrrd-subset.zip` (379,822,030 bytes) has not been published in this repository's GitHub Releases. The smallest compressed source image within each of the three splits was selected. Each case directory contains the original `image.nrrd` and its aligned `plaque.seg.nrrd`. The image files are byte-identical to their source volumes, including the scanner frame counter. The segmentation headers use a generic segment identifier and label name. The label values, frame order and spatial geometry are preserved.

| Split | Case | Frames | Frames with a plaque label |
| --- | --- | ---: | ---: |
| Training | case_002 | 1,186 | 150 |
| Validation | case_006 | 1,079 | 186 |
| Test | case_009 | 1,143 | 103 |
| Total | | 3,408 | 439 |

Each NRRD includes every frame in its source pullback. A zero mask indicates that the frame contains no foreground label in the supplied annotation. Clinical plaque absence on those frames has not been established.

If you have authorized access to the archive, place it in the repository root and run:

```bash
unzip fah-nrrd-subset.zip -d data
python scripts/prepare_fah_nrrd.py
```

The script checks both NRRD file hashes, extracts every frame with a plaque label, applies the frame normalization and corner masking described above, and writes `data_processed/fah_nrrd/data_splits.json`. To train on these 439 frames, set `data.data_splits_file` to this path in a copy of the training configuration. The 20-frame index under `data/` serves the published subset evaluations. The [NRRD manifest](nrrd_subset.json) records SHA-256 checksums and the zero-based source frame indices of the six matching repository frames, in sample order.
