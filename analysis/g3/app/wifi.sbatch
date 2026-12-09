#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH -c 40
#SBATCH --mem=150G
#SBATCH -t 0-16:00:00
#SBATCH -J lmx_pythia_wifi
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/logs/%x_%j.out
# lmx_pythia thrust application at G = 3, step 2: the WiFi basis, weights and covariance of one three-generator
# export, as symmetry/rerun/wifi_cov_lmx.sbatch steps 1-3 (here the basis is embedded fresh, there being no published
# one): wifi_embed_g3.py (fit-set events of every training run embedded with the trunk, the held-out runs with their
# photon-free observables), wifi_fit_g3.py (MLC Newton fit, sandwich covariance, closure published vs wifi),
# wifi_diag_g3.py. Outputs app/output/wifi_<TAG>_{basis.npz,fit.npz,fit.json,diag.json}.
#   sbatch --export=ALL,TAG=G3S9s0 app/wifi.sbatch
set -uo pipefail
P=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia; A=$P/app
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
unset $(compgen -e | grep -E '^(LADDER_|DM_|ARCH_)|^STAGE._(DATA|CSV)$|^STAGED_OUT$')
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=40 TORCH_THREADS=40 MKL_NUM_THREADS=40 BEAM_PHOTONS=remove
: "${TAG:?}"
cd $P/run || exit 2
M=output/models/MIX$TAG; BAS=$A/output/wifi_${TAG}_basis.npz; REF=$A/inputs/reference_$TAG.npz
echo "=== wifi $TAG on $(hostname) $(date)"
if [ ! -f $BAS ]; then
  DM_DATA=data_g3_nb WIFI_OUT=$BAS.part.npz "$PY" -B -u $A/wifi_embed_g3.py MIX ${M}_cond.npz ${M}_trunk.pt \
    || { echo "WIFI BASIS FAILED"; exit 3; }
  mv $BAS.part.npz $BAS
fi
[ -f $REF ] || { echo "no $REF (prep job)"; exit 2; }
WIFI_FIT_OUT=$A/output/wifi_${TAG}_fit "$PY" -B -u $A/wifi_fit_g3.py $BAS ${M}_cond.npz $REF || { echo "WIFI FIT FAILED"; exit 3; }
WIFI_FIT=$A/output/wifi_${TAG}_fit.npz WIFI_DIAG_OUT=$A/output/wifi_${TAG}_diag.json "$PY" -B -u $A/wifi_diag_g3.py $BAS ${M}_cond.npz $REF \
  || { echo "WIFI DIAG FAILED"; exit 3; }
echo "WIFI $TAG DONE $(date)"
