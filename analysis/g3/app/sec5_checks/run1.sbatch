#!/bin/bash
#SBATCH -p h200preq,preq,amdpreq
#SBATCH -N 1
#SBATCH -c 2
#SBATCH --mem=12G
#SBATCH -t 1:00:00
#SBATCH -J lmx_s5_small
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/sec5_checks/logs/%x_%j.out
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd /mnt/beegfs/bassi/reweighting/lmx_runs/sec5_checks
echo "start $(hostname) $(date) $S"
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -u $S
echo "END $(date)"
