#!/bin/bash
#SBATCH -p h200preq,preq,amdpreq
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=110G
#SBATCH -t 6:00:00
#SBATCH -J lmx_s5_eval
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/sec5_checks/logs/%x_%j.out
#SBATCH --open-mode=append
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd /mnt/beegfs/bassi/reweighting/lmx_runs/sec5_checks
echo "start $(hostname) $(date)"
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -u eval_sets.py 32
