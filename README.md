# TEB-Net for IVUS lipid-plaque segmentation

PyTorch implementation of TEB-Net, a four-stage network for lipid-plaque segmentation in intravascular ultrasound (IVUS) images. The model combines difference-based feature processing in the TBM with uncertainty-guided refinement in the URM.

The included First Affiliated Hospital (FAH) subset contains **20 paired IVUS frames and plaque masks from 10 de-identified cases**, with fixed case-level training, validation, and test splits. See the [data documentation](data/README.md) for sampling, preprocessing, and file formats.

## Repository layout

```text
.
├── configs/             # CUDA and CPU training configurations
├── data/                # FAH sample frames, masks, and case-level splits
├── evaluation_records/  # Saved evaluation records
├── scripts/             # Training, evaluation, and figure commands
├── src/models/TEB_Net/  # TEB-Net implementations
└── third_party/         # Upstream license notices
```

## Installation and CPU quick start

Clone the repository and run the following commands in a Bash shell. The CPU workflow was tested with Python 3.13 and PyTorch 2.11 on macOS.

```bash
git clone https://github.com/liuchao521/TEB-Net.git
cd TEB-Net
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/run_cpu.sh
```

The CPU workflow trains all 58,609,462 parameters for one epoch on the eight training frames, validates on four frames, reloads the checkpoint and evaluates the eight held-out frames. It uses a 64 × 64 internal input for CPU speed and resizes logits to the 512 × 512 annotation grid. Each run writes a checkpoint under `checkpoints/` and evaluation plots and their source tables under `outputs/cpu_*/figures/`. The CUDA training configuration uses a 512 × 512 internal input.

## Plot saved evaluation results

The included inference record was computed on the eight released test frames at **512 × 512** with the FAH B0 epoch-24 weights. The saved record can be used to generate evaluation plots on CPU without training or downloading weights. Use a new output directory for each run.

```bash
python scripts/process_teb_figure_data.py --evaluation evaluation_records/fah_epoch24_test.json \
  --split test --output-dir outputs/epoch24_figures
```

| Evaluation split | Cases | Frames | Case-macro Dice | Sampled pixel AP |
| --- | ---: | ---: | ---: | ---: |
| Included FAH test subset | 4 | 8 | 0.5745 | 0.5328 |

Dice is computed per positive frame at a threshold of 0.5, averaged within each case, and then averaged with equal weight across cases. The precision–recall curve and average precision use continuous scores from 512 pixels sampled uniformly without replacement per frame with NumPy seed 42.

Outputs include PNG and SVG figures, full-frame confusion counts, case-level scores, summary metrics, PR coordinates and provenance hashes. To start from your own probability maps, pass `--maps frames.csv` in place of `--evaluation`. Supply columns `split,site_id,subject_id,frame_idx,mask,prob_TEB-Net`, adding one `prob_<model>` column per model. Use CSV-relative paths to aligned 2-D binary masks and floating-point sigmoid probabilities and keep frames in split order.

## Weights and inference

The epoch-24 checkpoint is required for the command below. It has not been published in this repository's [GitHub Releases](https://github.com/liuchao521/TEB-Net/releases). If you have access to the FP32 B0 segmentation state dictionary, place it at `weights/teb-net-b0-fah-epoch24.pth`.

- State dictionary size is 234,738,654 bytes. SHA-256 is `8699274084d319d4f5d69cda859f637e35b46031a79034d164aef6a66bfe445e`.
- Source Lightning checkpoint SHA-256 is `a18ceec444712220a7b3926be7e1ec684dadf008e91d3c37d74208e92cfb7dd1`.

```bash
python scripts/teb_revision.py evaluate --config configs/base_config.yaml \
  --checkpoint weights/teb-net-b0-fah-epoch24.pth --device cpu --split test \
  --threshold 0.5 --output outputs/epoch24_test.json
```

## CUDA training

`configs/base_config.yaml` configures 512 × 512 FP32 training, with one GPU, batch size 8, AdamW, a cosine schedule and up to 100 epochs. The split path points to the FAH subset by default. For an authorized larger cohort, provide a case-disjoint split file with the same row schema. The underlying three-site cohort preparation script, `scripts/prepare_teb_data.py`, takes source NRRD pairs from all three sites and the existing FAH positive-frame index. The published FAH frames are already preprocessed.

For CUDA 12.4 training on Linux, use Python 3.11, PyTorch 2.6 and a matching CUDA toolkit/compiler. The GPU scan uses the mamba-ssm extension. Run the installation in a separate environment.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-cuda124.txt
python -m pip install --no-build-isolation causal-conv1d==1.5.0.post5 mamba-ssm==2.2.3.post2
python scripts/train_teb.py --config configs/base_config.yaml --check-only
python scripts/train_teb.py --config configs/base_config.yaml --run-tag fah_run
```

## Data availability

The paired 2-D NumPy images and masks are in [data/FAH](data/FAH), and the case-level split is in [data/data_splits.json](data/data_splits.json). The complete NRRD pullbacks and segmentation volumes for three FAH cases require a separate archive, `fah-nrrd-subset.zip`, which has not been published in this repository's GitHub Releases. If you have authorized access to the archive, follow the [extraction instructions](data/README.md#complete-nrrd-pullbacks).

## Third-party code and license

The authors' code is available for academic, noncommercial research under the [project terms](LICENSE.txt). Third-party components retain their upstream licenses, listed in the [third-party notices](third_party/README.md). Consult the applicable permissions for reuse or redistribution of the FAH data and model weights.

## Reporting issues

For a reproducibility issue, include the command, configuration, Python and PyTorch versions, device, and relevant error output. Omit patient data and identifying information. [GitHub Issues](https://github.com/liuchao521/TEB-Net/issues)
