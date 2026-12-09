#!/bin/bash
#SBATCH -p h200preq
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH -t 0-04:00:00
#SBATCH -J lmx_ref_mix26
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run/release_g3/ref_%j.out
# reference_MIX26.npz, the deposit of the MIX26 reference sample (tools_build_reference_g3.py)
set -uo pipefail
cd /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run || exit 2
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= BEAM_PHOTONS=remove
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -u release_g3/tools_build_reference_g3.py --gentune release_g3 \
  --models release_g3/models --tag G3X9s0 --data data_g3_nb --out release_g3/deposit
