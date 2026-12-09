#!/bin/bash
#SBATCH -p h200preq
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=300G
#SBATCH -t 0-06:00:00
#SBATCH -J lmx_table_mix26
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run/release_g3/table_%j.out
# The closure table of the released MIX26 (stage_table_g3.py) and its float16 gap, CPU only.
set -uo pipefail
cd /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run || exit 2
unset $(compgen -e | grep -E "^(LADDER_|DM_|ARCH_|STAGE[A-Z]_)|^STAGED_OUT$")
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= BEAM_PHOTONS=remove
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -u release_g3/stage_table_g3.py release_g3 data_g3_f320_nb release_g3/table --gap G3X9s0 || { echo "TABLE FAILED"; exit 3; }
echo "TABLE DONE $(date)"
