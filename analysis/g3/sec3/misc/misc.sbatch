#!/bin/bash
#SBATCH -p amdpreq,preq,h200preq
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=60G
#SBATCH -t 6:00:00
#SBATCH -J lmx_g3_misc
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/misc/logs/lmx_g3_misc_%j.out
# g3sec3/misc (fork D): Pythia run-level responses and truncation (resp_p.py), then the 100-particle cap at the
# central point of the two- and three-generator mixtures (central_nch.py). CPU only.
set -eo pipefail
M=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/misc; PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd $M
echo "=== $(hostname) $(date)"
[ -s resp_p.json ] || $PY -B resp_p.py resp_p.json
$PY -B central_nch.py central_nch.json
echo "MISC DONE $(date)"
