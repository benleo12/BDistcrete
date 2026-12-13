#!/bin/bash
#SBATCH -J lmx_g3_costfig
#SBATCH -p preq,amdpreq
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 0:20:00
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/build/logs/%x_%j.out
# Fig. cost at three generators: figs_r8.py cost on the G3 benchmark files of g3sec3/dctr (CPU only, GPUs hidden).
set -eo pipefail
export CUDA_VISIBLE_DEVICES=
L=/mnt/beegfs/bassi/reweighting/lmx_runs; G=$L/g3sec3/build; AN=${AN:-$G/BDistcrete/analysis}
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export PYTHONPATH=$L/pylib MPLCONFIGDIR=$L/mplconfig TEXMFVAR=$L/texmf-var TEXMFCONFIG=$L/texmf-config \
  XDG_CACHE_HOME=$L/xdg-cache PYTHONDONTWRITEBYTECODE=1
OUT=${OUT:-$G/out}; mkdir -p $OUT; cd $AN
BENCH_DIR=$AN/output_g3_G3X9s0N6000/G3X9s0N6000/inputs/g3sec3/dctr/bench COST_SUFFIX=_lin R8_OUT=$OUT \
  $PY -B -u figs_r8.py cost
echo costfig done
