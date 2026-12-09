#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH -c 80
#SBATCH --mem=150G
#SBATCH -t 23:00:00
#SBATCH -J lmx_pythia_valg2
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/logs/lmx_pythia_valg2_%j.out
# lmx_pythia app/: the G = 2 reproduction of the copied chain on the released MIX17 inputs, all 2000 points and draws:
# rate_shape_g.py (on the published nodes) and envelope_g.py (full box, NREF 1000) against the published files
# (compare_g2.py), and review_g.py against the published review numbers (0.79, 2.19, 0.0013, 0.298).
set -eo pipefail
R=/mnt/beegfs/bassi/reweighting; A=$R/lmx_runs/pythia/app; PY=$R/env/torch/bin/python; I=$A/val_g2/inputs; O=$A/val_g2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
REF=$I/reference_MIX17.npz
cd $A
echo "=== val_g2 on $(hostname) $(date)"
$PY -B review_g.py --export $I/MIX17_head.npz --reference $REF --targets $I/targets_thrust_rate_shape.npz \
  --factors $I/convention_factors.json --variants inputs/variants.pkl --out $O/review_MIX17.json --tex $O/review_MIX17.tex
$PY -B envelope_g.py --export $I/MIX17_head.npz --reference $REF --wifi $I/MIX17_wifi.npz \
  --targets $I/targets_thrust_rate_shape.npz --box full --ndraw 2000 --nref 1000 --seed 11 --workers 40 \
  --out $O/envelope_test_MIX17_full_lin &
$PY -B rate_shape_g.py --export $I/MIX17_head.npz --reference $REF --wifi $I/MIX17_wifi.npz \
  --targets $I/targets_thrust_rate_shape.npz --factors $I/convention_factors.json \
  --nodes $I/envelope_test_MIXGEOV3S9_full_lin.npz --output $O/rate_shape --workers 36
wait
$PY -B compare_g2.py rate $O/rate_shape $I/rate_shape $I/three_bands_MIXGEOV3S9_lin.npz
$PY -B compare_g2.py env $O/envelope_test_MIX17_full_lin $I/envelope_test_MIXGEOV3S9_full_lin
echo "VALG2 DONE $(date)"
