#!/bin/bash
#SBATCH -p gpupreq
#SBATCH -c 16
#SBATCH --mem=75G
#SBATCH -t 0-08:00:00
#SBATCH -J lmx_g3_ncvc
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3/logs/%x_%j.out
# g3sec3/nconv3: a CPU-only Python step (CMD), cwd pythia/run (read only), photon-free observables.
set -uo pipefail
cd /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run || exit 2
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} BEAM_PHOTONS=remove CUDA_VISIBLE_DEVICES=
echo "=== $CMD on $(hostname) $(date)"
eval /mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -u $CMD
echo "=== done rc=$? $(date)"
