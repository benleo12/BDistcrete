#!/bin/bash
#SBATCH -p h200preq
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 0-04:00:00
#SBATCH -J lmx_pkg_mix26
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run/release_g3/pkg_%j.out
# Package the three-generator export MIXG3X9s0 as the public MIX26 (package_release_g3.py: the packager with
# head kinds from gentune.head.MIXTURE_KINDS and G = 3 self-test probes inside the triangle).
set -uo pipefail
cd /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run || exit 2
unset $(compgen -e | grep -E "^(LADDER_|DM_|ARCH_)|^STAGE._(DATA|CSV)$|^STAGED_OUT$")
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=
DM_DATA=data_g3_nb RELEASE_DIR=release_g3 /mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -u package_release_g3.py MIXG3X9s0=MIX26
