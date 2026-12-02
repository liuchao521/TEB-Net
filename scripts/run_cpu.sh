#!/usr/bin/env bash
# One CPU epoch, validation, held-out inference and Figures 6/7.
set -eu
cd "$(dirname "$0")/.."
export NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-3}"
tag="cpu_$(date +%Y%m%d_%H%M%S)_$$"
out="outputs/$tag"
python scripts/train_teb.py --config configs/train_cpu.yaml --run-tag "$tag"
python scripts/teb_revision.py evaluate --config configs/train_cpu.yaml --split test \
    --threshold 0.5 --device cpu --internal-size 64 --result-name "TEB-Net (one CPU epoch)" \
    --checkpoint "checkpoints/teb_net_$tag/last.ckpt" --output "$out/evaluation.json"
python scripts/process_teb_figure_data.py --evaluation "$out/evaluation.json" \
    --split test --output-dir "$out/figures"
echo "Saved evaluation and figures in $out"
