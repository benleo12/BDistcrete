#!/bin/bash
#SBATCH -t 06:00:00
#SBATCH -J lmx_g3_indbuild
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indep/logs/build_%j.out
# build_indep.py WHAT (merge_new, merge_held, sets, all) as a CPU job; NWORK workers (default 6).
#   sbatch -p h200preq -c 8 --mem=96G --export=ALL,WHAT=merge_held,NWORK=6 scripts/build.sbatch
set -euo pipefail
G=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indep; cd $G
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 NWORK=${NWORK:-6}
echo "$(date) $(hostname) build_indep.py ${WHAT:?} NWORK=$NWORK RM_RAW=${RM_RAW:-0}"
for w in $WHAT; do /mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -u scripts/build_indep.py $w; done
du -sh $G/merged $G/merged_held $G/gen $G/gen_nb 2>/dev/null || true
echo "$(date) BUILD DONE"
