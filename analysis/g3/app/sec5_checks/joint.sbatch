#!/bin/bash
#SBATCH -p h200preq,preq,amdpreq
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 6:00:00
#SBATCH -J lmx_s5_joint
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/sec5_checks/logs/%x_%j.out
#SBATCH --open-mode=append
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
cd /mnt/beegfs/bassi/reweighting/lmx_runs/sec5_checks
echo "start $(hostname) $(date)"
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -u q5b.py 14
echo "END $(date)"
