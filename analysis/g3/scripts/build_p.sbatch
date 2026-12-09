#!/bin/bash
#SBATCH -p h200preq
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 03:00:00
#SBATCH -J lmx_pythia_build
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/logs/build_%j.out
# PYTHIA workstream: the data folders of make_dataset_g3.py.
# CPU-only job on the H200 nodes (no GPU; preq is blocked). Idempotent: a merged run already verified is skipped,
# links are remade to the same targets, meta.json is written last and atomically.
#   WHAT=std     data/data_p_nb (design added, every run checked) and run/data_g3_nb   (afterok the generation)
#   WHAT=pf320   data/data_p_f320_nb (k1..k4 merged and checked)                        (afterok the generation)
#   WHAT=g3f320  run/data_g3_f320_nb (needs lmx_runs/oos/data/v3_f320_nb, lmx_oos_build) (afterok pf320 and 616548)
set -uo pipefail
P=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia; cd $P/scripts || exit 2
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export PYTHONDONTWRITEBYTECODE=1 NWORK=${NWORK:-${SLURM_CPUS_PER_TASK:-4}} OMP_NUM_THREADS=1
echo "=== build ${WHAT:?} on $(hostname) $(date)"
case "$WHAT" in
  std)    STEPS="p g3" ;;
  pf320)  STEPS="p_f320" ;;
  g3f320) STEPS="g3_f320" ;;
  *)    echo "unknown WHAT $WHAT"; exit 2 ;;
esac
for s in $STEPS; do "$PY" -B make_dataset_g3.py $s || { echo "BUILD FAILED $s"; exit 3; }; done
du -sh $P/data $P/run 2>/dev/null
echo "BUILD $WHAT DONE $(date)"
