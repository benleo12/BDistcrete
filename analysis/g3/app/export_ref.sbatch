#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH -c 80
#SBATCH --mem=150G
#SBATCH -t 12:00:00
#SBATCH -J lmx_pythia_exref
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/logs/lmx_pythia_exref_%j.out
# lmx_pythia app/: a larger reference bundle for TAG (export_ref_g3.py): first the export's own draw (NCHECK per run)
# recomputed and compared with the export (inputs/export_check_$TAG.json), then NPER per run (default 1597, the G = 2
# count per generator) -> inputs/reference_${TAG}R$NPER.npz and inputs/ae_${TAG}R$NPER.npz.
set -eo pipefail
R=/mnt/beegfs/bassi/reweighting; A=$R/lmx_runs/pythia/app; PY=$R/env/torch/bin/python
export PYTHONDONTWRITEBYTECODE=1 BEAM_PHOTONS=remove OMP_NUM_THREADS=4 NTHREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
NPER=${NPER:-1597}; NCHECK=${NCHECK:-1064}
echo "=== export reference $TAG at $NPER per run on $(hostname) $(date)"
cd $R/lmx_runs/pythia/run
[ -f $A/inputs/export_check_$TAG.json ] || $PY -B $A/export_ref_g3.py $TAG $NCHECK --check --workers 20
[ -f $A/inputs/ae_${TAG}R$NPER.npz ] || $PY -B $A/export_ref_g3.py $TAG $NPER --workers 20
echo "EXREF DONE $(date)"
