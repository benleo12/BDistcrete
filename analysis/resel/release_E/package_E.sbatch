#!/bin/bash
#SBATCH -p h200preq
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=150G
#SBATCH -t 0-06:00:00
#SBATCH -J lmx_pkg_E
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/resel/work/release_E/pkg_%j.out
# Release E (Stage D, Sherpa) re-exported at its photon-free checkpoint (resel, step 306000), as package_lmx.sbatch
# and table_lmx.sbatch did for the old checkpoint: package_release.py into release_E, make_stage_table.py into
# release_E_table (closure_E.csv, STAGES.md section), precision_gap.py. The reference bundle is the same events
# (output/models/E_P2v3fullfac0_ref.npz links the maxent_code bundle); the packager checks its trunk against it.
set -uo pipefail
W=/mnt/beegfs/bassi/reweighting/lmx_runs/resel/work; cd $W || exit 2
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
unset $(compgen -e | grep -E "^(LADDER_|DM_|ARCH_|STAGE[A-Z]_)|^STAGED_OUT$|^BEAM_PHOTONS$")
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= BEAM_PHOTONS=remove
export STAGEE_CSV=stageE_design_v3all.csv STAGEF_CSV=stageF_design_v3all.csv DM_DATA=data_stagePURE17_v3
RELEASE_DIR=release_E "$PY" -B -u package_release.py E_P2v3fullfac0=E || { echo "PACKAGING FAILED"; exit 3; }
cp release_E/models/MANIFEST.json release_E_table/models/MANIFEST.json
export STAGEE_DATA=data_stagePURE17_v3_h400 STAGEF_DATA=data_stagePURE17_v3_h400 DM_DATA=data_stagePURE17_v3_h400 \
       REF_ORIG_DIR=/mnt/beegfs/bassi/reweighting/maxent_code/output/models
RELEASE_DIR=release_E_table "$PY" -B -u make_stage_table.py E_P2v3fullfac0=E || { echo "TABLE FAILED"; exit 4; }
RELEASE_DIR=release_E "$PY" -B -u precision_gap.py E_P2v3fullfac0=E || { echo "GAP FAILED"; exit 5; }
echo "E DONE $(date)"
