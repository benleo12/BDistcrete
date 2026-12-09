#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=150G
#SBATCH -t 0-06:00:00
#SBATCH -J lmx_pythia_g3prep
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/logs/%x_%j.out
# lmx_pythia thrust application at G = 3, step 1 (app/REPORT section in pythia/REPORT.md): for each TAG the reference
# bundle of the export with nch, and the replay checks (build_inputs.py); then the convention factors with Pythia,
# after recomputing Sherpa's and Herwig's from their samples (make_factors_g3.py --check).
#   sbatch --export=ALL,TAGS="G3S9s0 G3S9s1 G3S9s2" app/prep.sbatch
set -uo pipefail
P=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia; A=$P/app
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=32 BEAM_PHOTONS=remove
unset $(compgen -e | grep -E '^(LADDER_|DM_|ARCH_)|^STAGE._(DATA|CSV)$|^STAGED_OUT$')
echo "=== prep ${TAGS:?} on $(hostname) $(date)"
cd $P/run || exit 2
for T in $TAGS; do
  [ -f $A/inputs/replay_$T.json ] && [ -f $A/inputs/reference_$T.npz ] && { echo "$T done before"; continue; }
  "$PY" -B -u $A/build_inputs.py $T || { echo "BUILD FAILED $T"; exit 3; }
done
if [ "${FACTORS:-1}" = 1 ] && [ ! -f $A/inputs/factors_g3.json ]; then
  cd $A && "$PY" -B -u make_factors_g3.py --pythia-a $P/val/pa --pythia-c val/pch \
      --published /mnt/beegfs/bassi/reweighting/lmx_runs/conventions/factors.json --out inputs/factors_g3.json --check \
      || { echo "FACTORS FAILED"; exit 3; }
fi
echo "PREP DONE $(date)"
