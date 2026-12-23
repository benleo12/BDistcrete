#!/bin/bash
#SBATCH -p h200preq,preq,amdpreq
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH -t 2:00:00
#SBATCH -J lmx_s5_win
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/sec5_checks/logs/%x_%j.out
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/mnt/beegfs/bassi/reweighting/lmx_runs/pylib
cd /mnt/beegfs/bassi/reweighting/lmx_runs/sec5_checks
echo "start $(hostname) $(date)"
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -u windows.py
echo "END $(date)"
