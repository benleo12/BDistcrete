#!/bin/bash
#SBATCH -p preq,amdpreq
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --mem=170G
#SBATCH -t 4:00:00
#SBATCH -J lmx_own
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepcat/logs/%x_%A_%a.out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 BEAM_PHOTONS=remove
export SLURM_CPUS_PER_TASK=32
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -u /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepcat/scripts/own_sample.py $SLURM_ARRAY_TASK_ID
