#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH -t 12:00:00
#SBATCH -J lmx_oos_cov
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/oos/logs/%x_%A_%a.out
# The coverage of the learning band (\Cov*, \CovEight*: wifi_coverage.py, step 4 of symmetry/rerun/wifi_cov_lmx.sbatch)
# again on the fresh-only held-out runs: the production fit, export and reference, read only; only the held-out data
# differ (production read data_stagePURE17_v3_h400, all 400k events of each run). All four mixtures have T = 1.
# Array element i takes TAG i of MIXGEOV3S9 MIXGEOV3S9s1 MIXGEOV3S9s2 MIXGEOV3M8S9. -> output/oos/wifi_coverage_<TAG>.json
set -uo pipefail
L=/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code
OOS=/mnt/beegfs/bassi/reweighting/lmx_runs/oos
export MAXENT_DIR=$L
source "$L/symmetry/rerun/common_lmx.sh" || exit 2
TAGS=(MIXGEOV3S9 MIXGEOV3S9s1 MIXGEOV3S9s2 MIXGEOV3M8S9); TAG=${TAGS[${SLURM_ARRAY_TASK_ID:?}]}
D=$OOS/data/v3_f320_nb
need_nb "$D" || exit 2
M=output/models/$TAG; REF=${M}_ref_v2_slim.npz
need_file ${M}_cond.npz $REF output/wifi_${TAG}_fit.npz output/thrust_targets_nlo_point.npz \
          output/published/models/${TAG}_ref.npz output/published/models/${TAG}_ref_v2_slim.npz output/temperature/$TAG.json || exit 2
need_rule $REF || exit 2
export OMP_NUM_THREADS=16 TORCH_THREADS=16 REF_PARTICLES=output/published/models/${TAG}_ref.npz REF_ORIG=output/published/models/${TAG}_ref_v2_slim.npz
mkdir -p output/oos
echo "=== $TAG coverage on $D $(date) $(hostname)"
COVERAGE_OUT=output/oos/wifi_coverage_${TAG}.json "$PY" -B -u wifi_coverage.py MIX ${M}_cond.npz $REF output/wifi_${TAG}_fit.npz \
  "$D" output/thrust_targets_nlo_point.npz || { echo "COVERAGE FAILED"; exit 3; }
echo "COVERAGE DONE $TAG $(date)"
