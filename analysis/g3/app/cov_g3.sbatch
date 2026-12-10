#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=60G
#SBATCH -t 0-06:00:00
#SBATCH -J lmx_pythia_cov
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/logs/%x_%A_%a.out
# lmx_pythia: the learning-band coverage of Sec. 3.5 (wifi_coverage_g3.py) for the three-generator mixture, on the
# fresh-only held-out runs (data_g3_f320_nb, all 320,000 events of each of the 72 points). Elements 0-2: G3X9s0,
# G3X9s1, G3X9s2 -> app/output/wifi_coverage_<TAG>.json. Element 3: the G = 2 check, the released MIX17 inputs on
# oos/data/v3_f320_nb against the published maxent_code/output/oos/wifi_coverage_MIXGEOV3S9.json.
#   sbatch --array=0-3 app/cov_g3.sbatch
set -uo pipefail
R=/mnt/beegfs/bassi/reweighting; P=$R/lmx_runs/pythia; A=$P/app; PY=$R/env/torch/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
cd $A || exit 2
i=${SLURM_ARRAY_TASK_ID:?}
echo "=== coverage element $i on $(hostname) $(date)"
if [ "$i" -lt 3 ]; then
  TAG=G3X9s$i
  $PY -B -u wifi_coverage_g3.py --export $P/run/output/models/MIX${TAG}_cond.npz --reference inputs/reference_$TAG.npz \
    --wifi output/wifi_${TAG}_fit.npz --data $P/run/data_g3_f320_nb --out output/wifi_coverage_$TAG.json \
    || { echo "COVERAGE FAILED $TAG"; exit 3; }
else
  I=$A/val_g2/inputs
  $PY -B -u wifi_coverage_g3.py --export $I/MIX17_head.npz --reference $I/reference_MIX17.npz --wifi $I/MIX17_wifi.npz \
    --data $R/lmx_runs/oos/data/v3_f320_nb --out val_g2/wifi_coverage_MIX17.json \
    --check $R/lmx_runs/maxent_code/output/oos/wifi_coverage_MIXGEOV3S9.json || { echo "COVERAGE FAILED G2"; exit 3; }
fi
echo "COVERAGE DONE $i $(date)"
