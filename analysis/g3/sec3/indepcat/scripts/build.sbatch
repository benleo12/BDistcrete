#!/bin/bash
#SBATCH -p preq,amdpreq
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --mem=160G
#SBATCH -t 2:00:00
#SBATCH -J lmx_indcat_build
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepcat/logs/%x_%j.out
IC=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepcat
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -u $IC/scripts/build_f320.py 24 all
