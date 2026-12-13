#!/bin/bash
#SBATCH -p h200preq
#SBATCH --gres=gpu:h200:1
#SBATCH -c 12
#SBATCH --mem=400G
#SBATCH -t 4:00:00
#SBATCH -J lmx_g3_dctr_cost
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr/logs/%x_%j.out
# g3sec3/dctr cost at three generators on one H200 (REPORT.md):
#  1. bench_cost_g3.py on the GPU (12 threads), after a test on the first 20000 reference events: the weights at a new
#     point and the network part of a fit step for the factorized, labelled DCTR, separate DCTR and late designs, with
#     the gradient check; writes bench/bench_final_cuda_12_lin.json (figs_r8.py cost() with BENCH_DIR=bench).
#  2. the factorized head (geometric3, as G3X9) trained 12000 steps with ARCH_TIME=1 (NAME G3FACT, no scoring): the
#     time per member step and per closure check, for the step times next to the DCTR trainings (G3CAT9s*).
# PART=bench or PART=fact runs one of the two.
set -uo pipefail
D=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr; W=$D/work; cd $W || exit 2
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH=$W/cuda-cache RIVET_REF=/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code/rivet_ref
export TARGETS_GRID=/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code/output/thrust_targets_nlo_point.npz
unset BEAM_PHOTONS                         # the bundles are read directly; reference_G3X9s0.npz records beam_photons=remove
mkdir -p $D/bench
echo "=== g3cost on $(hostname) job ${SLURM_JOB_ID:-x} $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv
rc=0
# a benchmark file is complete when it holds the gradient check (the last section on the GPU); a requeued job (h200preq
# preempts with requeue) skips what an earlier run completed
complete() { [ -s "$1" ] && "$PY" -B -c "import json, sys; d = json.load(open(sys.argv[1])); sys.exit(0 if 'gradcheck' in d and 'n_network_step_seconds' in d else 1)" "$1"; }
if [ "${PART:-all}" != fact ]; then
  export OMP_NUM_THREADS=12 BENCH_DEVICE=cuda BENCH_THREADS=12
  if complete $D/bench/test_cuda_12.json; then echo "=== bench test done before"; else
    echo "=== bench test (20000 events) $(date)"
    BENCH_NEV=20000 BENCH_REPS=2 BENCH_OUT=$D/bench/test_cuda_12.json "$PY" -B -u bench_cost_g3.py || { echo "BENCH TEST FAILED"; exit 3; }
  fi
  if complete $D/bench/bench_final_cuda_12_lin.json; then echo "=== bench done before"; else
    echo "=== bench $(date)"
    BENCH_OUT=$D/bench/bench_final_cuda_12_lin.json "$PY" -B -u bench_cost_g3.py || { echo "BENCH FAILED"; rc=3; }
  fi
  unset OMP_NUM_THREADS BENCH_DEVICE BENCH_THREADS
fi
if [ "${PART:-all}" != bench ]; then
  echo "=== factorized timing run G3FACT $(date)"
  NAME=G3FACT MODE=g3fac SEED=0 STEPS=12000 ONLY_TESTS=skip NO_SMOKE=1 bash $D/jobs/train_g3dctr.sbatch || rc=4
  rm -f output/models/MIXG3FACT_* output/models/G3FACT*      # timing only: the networks are not kept
fi
echo "G3COST DONE rc=$rc $(date)"; exit $rc
