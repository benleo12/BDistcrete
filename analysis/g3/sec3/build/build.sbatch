#!/bin/bash
#SBATCH -J lmx_g3_build
#SBATCH -p preq,amdpreq
#SBATCH -c 2
#SBATCH --mem=12G
#SBATCH -t 0:40:00
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/build/logs/%x_%j.out
# The paper's three-generator numbers and figures, built on Symmetry from the mirror of ~/BDistcrete/analysis
# (no Python on the laptop): make_numbers_g3.py -> OUT/numbers_g3.tex, figs_g3.py FIGS (default coverage) -> OUT.
set -eo pipefail
L=/mnt/beegfs/bassi/reweighting/lmx_runs; G=$L/g3sec3/build; AN=${AN:-$G/BDistcrete/analysis}
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export PYTHONPATH=$L/pylib MPLCONFIGDIR=$L/mplconfig TEXMFVAR=$L/texmf-var TEXMFCONFIG=$L/texmf-config \
  XDG_CACHE_HOME=$L/xdg-cache PYTHONDONTWRITEBYTECODE=1
TAG=${TAG:-G3X9s0}; OTAG=${OTAG:-G3X9s0N6000}; OUT=${OUT:-$G/out}; T=$AN/output_g3_$OTAG/$OTAG
mkdir -p $OUT; cd $AN
INDIR=$T/rate_shape ENV_DIR=$T OUTDIR=$OUT THREE_TAG=$TAG ENV_TAG=$TAG \
  REVIEW_TEX=$AN/g3/app/inputs/review_numbers_published.tex $PY -B phase2tools/make_numbers_g3.py
I=$T/inputs
G3DIR=$T/rate_shape TAG=$TAG ENV_DIR=$T R8_OUT=$OUT \
  COV_IN="$I/wifi_coverage_${TAG%?}0.json $I/wifi_coverage_${TAG%?}1.json $I/wifi_coverage_${TAG%?}2.json" \
  $PY -B -u figs_g3.py ${FIGS:-coverage}
echo build done
