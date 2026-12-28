#!/bin/bash
#SBATCH -J lmx_mvs
#SBATCH -p preq,amdpreq
#SBATCH -N 1
#SBATCH -c 40
#SBATCH --mem=100G
#SBATCH -t 0:40:00
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/figs_new/plan/mixture_vs_single/%x_%A_%a.log
# The data of Fig. 4 (mixture_vs_single.py), a few minutes on nine nodes:
#   mkdir -p $L/figs_new/plan/mixture_vs_single
#   a=$(sbatch --parsable --array=0-8 mixture_vs_single.sbatch); sbatch --dependency=afterok:$a --export=ALL,STEP=merge mixture_vs_single.sbatch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python; S=${SCRIPT:-/mnt/beegfs/bassi/reweighting/lmx_runs/figs_new/plan/mixture_vs_single/mixture_vs_single.py}
i=${SLURM_ARRAY_TASK_ID:-0}; GEN=(sherpa herwig pythia)
if [ "$STEP" = merge ]; then $PY -B -u $S merge
elif [ $i -lt 3 ]; then OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 $PY -B -u $S single ${GEN[$i]}
else $PY -B -u $S mixture $((i - 3)) 6; fi
