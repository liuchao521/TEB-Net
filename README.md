# TEB-Net for IVUS lipid-plaque segmentation

PyTorch implementation of TEB-Net, a four-stage network for lipid-plaque segmentation in intravascular ultrasound (IVUS) images. The reconstructed model combines difference-based feature processing in the TBM with uncertainty-guided refinement in the URM.

The included First Affiliated Hospital (FAH) subset contains **20 paired IVUS frames and plaque masks from 10 de-identified cases**, with fixed case-level training, validation, and test splits. See the [data documentation](data/README.md) for sampling, preprocessing, and file formats.

## Repository layout

```text
.
├── configs/             # Study and CPU example configurations
├── data/                # FAH sample frames, masks, and case-level splits
├── evaluation_records/  # Saved evaluation and gate-analysis inputs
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

The CPU workflow trains all 58,609,462 parameters for one epoch on the eight training frames, validates on four frames, reloads the checkpoint and evaluates the eight held-out frames. It uses a 64 × 64 internal input for CPU speed and resizes logits to the 512 × 512 annotation grid. Each run writes a checkpoint under `checkpoints/` and Figure 6, Figure 7 and their source tables under `outputs/cpu_*/figures/`. The manuscript configuration uses a 512 × 512 internal input.

## Reproduce Figures 6 and 7

The included inference record was computed on the eight released test frames at **512 × 512** with the FAH B0 epoch-24 weights. These figures can be redrawn on CPU without downloading weights or training. Use a new output directory for each run.

```bash
python scripts/process_teb_figure_data.py --evaluation evaluation_records/fah_epoch24_test.json \
  --split test --output-dir outputs/epoch24_figures
```

| Evaluation split | Cases | Frames | Case-macro Dice | Sampled pixel AP |
| --- | ---: | ---: | ---: | ---: |
| Included FAH test subset | 4 | 8 | 0.5745 | 0.5328 |

Figure 6 shows the distribution of case means. At a threshold of 0.5, Dice is computed per positive frame, averaged within each case, and then averaged with equal weight across cases. Figure 7A applies the same aggregation to Dice, IoU, precision, recall, and specificity. Figure 7B uses continuous scores from 512 pixels sampled uniformly without replacement per frame with NumPy seed 42.

Outputs include PNG and SVG figures, full-frame confusion counts, case-level scores, summary metrics, PR coordinates and provenance hashes. To start from your own probability maps, pass `--maps frames.csv` in place of `--evaluation`. Supply columns `split,site_id,subject_id,frame_idx,mask,prob_TEB-Net`, adding one `prob_<model>` column per model. Use CSV-relative paths to aligned 2-D binary masks and floating-point sigmoid probabilities and keep frames in split order. The optional `--verify-manuscript` checks the original FAH split, checkpoint and full training-set score when the full historical inputs are available.

## Weights and inference

The epoch-24 checkpoint is required for the command below. It has not been published in this repository's [GitHub Releases](https://github.com/liuchao521/TEB-Net/releases). If you have access to the FP32 B0 segmentation state dictionary, place it at `weights/teb-net-b0-fah-epoch24.pth`.

- State dictionary size is 234,738,654 bytes. SHA-256 is `8699274084d319d4f5d69cda859f637e35b46031a79034d164aef6a66bfe445e`.
- Source Lightning checkpoint SHA-256 is `a18ceec444712220a7b3926be7e1ec684dadf008e91d3c37d74208e92cfb7dd1`.

```bash
python scripts/teb_revision.py evaluate --config configs/base_config.yaml \
  --checkpoint weights/teb-net-b0-fah-epoch24.pth --device cpu --split test \
  --threshold 0.5 --output outputs/epoch24_test.json
```

The epoch-24 archive gives **0.7594** training case-macro Dice (25 cases, 2,556 positive frames) and **0.5739** independent test case-macro Dice (7 cases, 884 positive frames). The reviewer response quotes **0.7568**. This repository identifies the available checkpoint by hash and reports its measured values. The figures in this release use the four held-out cases listed in the public split.

## CUDA training

`configs/base_config.yaml` carries the manuscript settings for 512 × 512 FP32 training, with one GPU, batch size 8, AdamW, a cosine schedule and up to 100 epochs. The split path points to the FAH subset by default. For an authorized larger cohort, provide a case-disjoint split file with the same row schema. The underlying three-site cohort preparation script, `scripts/prepare_teb_data.py`, takes source NRRD pairs from all three sites and the existing FAH positive-frame index. The published FAH frames are already preprocessed.

For a Linux environment following the study’s CUDA 12.4 configuration, use Python 3.11, PyTorch 2.6 and a matching CUDA toolkit/compiler. The GPU scan uses the mamba-ssm extension. Run the installation in a separate environment.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-cuda124.txt
python -m pip install --no-build-isolation causal-conv1d==1.5.0.post5 mamba-ssm==2.2.3.post2
python scripts/train_teb.py --config configs/base_config.yaml --check-only
python scripts/train_teb.py --config configs/base_config.yaml --run-tag fah_run
```

## Reproduce the reviewer analyses

| Reviewer topic | Implementation and command |
| --- | --- |
| TBM and the encoder | `python scripts/check_tbm_shapes.py` reproduces the Tensor/LayerNorm, central and radial difference, product and residual steps at all four manuscript sizes. `python scripts/teb_revision.py architecture` exports the stage depths, shapes, attention settings and parameter counts. |
| Feature diversity | `scripts/teb_revision.py diagnostics` computes pairwise linear CKA on matched spatial positions before fusion and reports case-level gate summaries. Select the first block in each stage using `--block stages.0.0` through `stages.3.0`. |
| Gate behavior | `scripts/teb_gate_regions.py` measures boundary contrast and speckle effects. `scripts/teb_gate_perturbations.py` measures responses to noise, blur and sector shadow. |
| Branch contributions | `scripts/evaluate_teb_single_routes.py` and `scripts/teb_fixed_checkpoint_ablation.py` intervene on one frozen checkpoint. The architecture variants in `src/models/TEB_Net/teb_net_reconstructed.py` support separately retrained comparisons. |
| Loss and parameter sensitivity | `scripts/run_teb_revision_matrix.py` specifies the branch, fusion, TBM and URM controls and the BCE/Dice, boundary, distance and Focal Tversky parameter comparisons. `src/utils/metrics.py` defines the loss functions. |
| Efficiency and resolution | `scripts/teb_revision.py benchmark` measures forward latency, FPS and peak CUDA memory. `--flops` reports supported operators and omissions. For a resolution comparison, use `evaluate --internal-size 256`, `384` or `512` on the same checkpoint and annotation grid. |
| Optional pretraining | `scripts/pretrain_teb.py` supports masked reconstruction using training images only. The separate epoch-24 asset is a supervised segmentation checkpoint. |

The commands below compute stage-four CKA for the epoch-24 checkpoint and prepare the 24 experimental configurations. Use `--internal-only` when running the matrix on the public FAH cohort.

```bash
python scripts/teb_revision.py diagnostics --config configs/base_config.yaml \
  --checkpoint weights/teb-net-b0-fah-epoch24.pth --device cpu --split test \
  --block stages.3.0 --frames-per-patient 8 --positions-per-frame 64 --output-dir outputs/cka_stage4
python scripts/run_teb_revision_matrix.py --base configs/base_config.yaml \
  --output outputs/matrix --prepare-only
```

The frozen gate-region and branch-intervention scripts use CUDA. The file `evaluation_records/fah_gate_samples.json` selects all eight public test frames and binds them to their split and weights. Supply this file to commands requiring `--samples`. For a `--reference` comparison, use an evaluation generated with the same source, device, checkpoint and config.

## Data availability

The paired 2-D NumPy images and masks are in [data/FAH](data/FAH), and the case-level split is in [data/data_splits.json](data/data_splits.json). The complete NRRD pullbacks and segmentation volumes for three FAH cases require a separate archive, `fah-nrrd-subset.zip`, which has not been published in this repository's GitHub Releases. If you have authorized access to the archive, follow the [extraction instructions](data/README.md#complete-nrrd-pullbacks).

## Third-party code and license

The authors' code is available for academic, noncommercial research under the [project terms](LICENSE.txt). Third-party components retain their upstream licenses, listed in the [third-party notices](third_party/README.md). Consult the applicable permissions for reuse or redistribution of the FAH data and model weights.

## Reporting issues

For a reproducibility issue, include the command, configuration, Python and PyTorch versions, device, and relevant error output. Omit patient data and identifying information. [GitHub Issues](https://github.com/liuchao521/TEB-Net/issues)
