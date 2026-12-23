#!/bin/bash
# The laptop end of the G = 3 chain for TAG (default G3X9s0, the paper's): fetch the cluster results of the chain
# (app/chain_rate.sbatch, app/chain_env.sbatch, app/wifi.sbatch) into OUT/<OTAG>, write the result files of Sec. 5
# (rate_shape_outputs_g.py), the numbers (phase2tools/make_numbers_g3.py -> OUT/numbers_g3.tex) and the figures
# (figs_g3.py -> OUT).
#   bash analysis/g3/app/finish_g3.sh [TAG [OTAG [OUT]]]
# OTAG (default TAG): the cluster output folder (chain_*.sbatch OTAG, the paper's G3X9s0N6000); OUT (default
# analysis/output_g3_<OTAG>): where the numbers and figures go. SYM (default symmetry-direct): the ssh host of the
# cluster; SRC (default the folder OTAG there): another folder with the chain's results. The paper's run:
#   SRC=symmetry-direct:/mnt/beegfs/bassi/reweighting/lmx_runs/cap119/run bash analysis/g3/app/finish_g3.sh G3X9s0 G3X9s0N6000
set -eo pipefail
TAG=${1:-G3X9s0}; OTAG=${2:-$TAG}
APP=$(cd "$(dirname "$0")" && pwd)
AN=$(cd "$APP/../.." && pwd); OUT=${3:-$AN/output_g3_$OTAG}; T=$OUT/$OTAG
C=${SYM:-symmetry-direct}:/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app
mkdir -p $T/rate_shape $T/inputs
rsync -aL --exclude inputs "${SRC:-$C/output/$OTAG}/" $T/
rsync -a $C/output/wifi_${TAG}_fit.npz $C/output/wifi_${TAG}_fit.json $C/inputs/factors_g3.json $C/inputs/g3_closure.json $T/inputs/
rsync -a $C/output/wifi_coverage_${TAG%?}0.json $C/output/wifi_coverage_${TAG%?}1.json $C/output/wifi_coverage_${TAG%?}2.json \
  $C/val_g2/wifi_coverage_MIX17.json $T/inputs/
cp $T/review_$TAG.tex $T/review_$TAG.json $T/rate_shape/
cd $APP
python3 -B rate_shape_outputs_g.py --input $T/rate_shape --tag $TAG --data $AN/output/three_bands_MIXGEOV3S9_lin.npz \
  --published-vars $AN/output/rate_shape/theory_variations_MIX_lin.json --targets $AN/../deposit/targets_thrust_rate_shape.npz \
  --factors $T/inputs/factors_g3.json --wifi $T/inputs/wifi_${TAG}_fit.npz
cd $AN
INDIR=$T/rate_shape ENV_DIR=$T OUTDIR=$OUT THREE_TAG=$TAG ENV_TAG=$TAG REVIEW_TEX=$APP/inputs/review_numbers_published.tex \
  python3 phase2tools/make_numbers_g3.py
G3DIR=$T/rate_shape TAG=$TAG ENV_DIR=$T R8_OUT=$OUT python3 figs_g3.py
echo "finish_g3 $TAG done: $OUT/numbers_g3.tex and the figures in $OUT"
