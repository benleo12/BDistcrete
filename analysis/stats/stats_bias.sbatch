#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH -t 6:00:00
#SBATCH -J lmx_stats
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/stats/logs/%x_%A_%a.out
# STATS workstream (Jesse comment [37]): stats_bias.py on 8 array tasks, read-only on RUN.
set -uo pipefail
ST=/mnt/beegfs/bassi/reweighting/lmx_runs/stats
RUN=/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code
cd "$RUN" || exit 2
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export PYTHONDONTWRITEBYTECODE=1 BEAM_PHOTONS=remove T_DIR=output/temperature OMP_NUM_THREADS=16
export DM_DATA=data_stagePURE17_v3_h400 STATS_OUT=$ST/out STATS_TASK=${SLURM_ARRAY_TASK_ID:-0} STATS_NTASK=${NTASK:-8}
export REF_PARTICLES=output/published/models/MIXGEOV3S9_ref.npz REF_ORIG=output/published/models/MIXGEOV3S9_ref_v2_slim.npz
export POBS_DIR=$ST/pobs
mkdir -p "$ST/out"
"$PY" -B -u "$ST/stats_bias.py" || { echo "STATS BIAS FAILED"; exit 3; }
echo "STATS BIAS DONE $(date)"
