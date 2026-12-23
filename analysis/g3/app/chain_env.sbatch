#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH -c 80
#SBATCH --mem=150G
#SBATCH -t 23:00:00
#SBATCH -J lmx_pythia_env
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/logs/lmx_pythia_env_%j.out
# lmx_pythia app/: one envelope box of App. C at G = 3 (envelope_g.py) for TAG and BOX; NREF further draws on full (NREF_FULL, default 1000).
set -eo pipefail
R=/mnt/beegfs/bassi/reweighting; A=$R/lmx_runs/pythia/app; PY=$R/env/torch/bin/python
M=$R/lmx_runs/pythia/run/output/models/MIX$TAG
# REFTAG (default TAG): the reference bundle inputs/reference_$REFTAG.npz, with its event vectors in
# inputs/ae_$REFTAG.npz when it is not the export's own (export_ref_g3.py); OTAG (default TAG): the output folder
REFTAG=${REFTAG:-$TAG}; AE=${M}_cond.npz; [ "$REFTAG" != "$TAG" ] && AE=$A/inputs/ae_$REFTAG.npz
O=$A/output/${OTAG:-$TAG}; mkdir -p $O
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# prior ranges narrower than the trained box (g3lib.PRIOR), here Herwig's AlphaIn; submit with G3_PRIOR= (empty) for the trained box
[ -n "${G3_PRIOR+x}" ] || G3_PRIOR='{"8": [0.1005, 0.119]}'; export G3_PRIOR
CEN=0.118,0.68,3.9,0.48,0.46,0.17,0.97,0.18,0.102337,0.654714,3.528693,1.849375,0.914156,0.374094,0.33107,0.78,0.1365,0.5,0.68,0.98,0.335,0.217,0.081,0.5,0.3333333333333333,0.3333333333333333
NREF=0; [ "$BOX" = full ] && NREF=${NREF_FULL:-1000}
echo "=== envelope $TAG $BOX (reference $REFTAG, output $O) on $(hostname) $(date)"
cd $A
$PY -B envelope_g.py --export ${M}_cond.npz --reference inputs/reference_$REFTAG.npz --ae $AE \
  --wifi output/wifi_${TAG}_fit.npz --targets inputs/targets_thrust_rate_shape.npz --box $BOX --central $CEN \
  --ndraw ${NDRAW:-2000} --nref $NREF --seed 11 --workers ${WORKERS:-56} --out $O/envelope_test_${TAG}_${BOX}_lin
echo "ENV DONE $(date)"
