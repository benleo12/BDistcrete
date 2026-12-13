#!/bin/bash
#SBATCH -p preq
#SBATCH --exclusive
#SBATCH -t 1-00:00:00
#SBATCH -J lmx_g3_dctr_bcpu
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr/logs/%x_%j.out
# g3sec3/dctr: bench_cost_g3.py on one CPU process with four threads, on a node of its own (as
# maxent_code/symmetry/bench_final_cpu.sbatch for two generators): writes bench/bench_final_cpu_4_lin.json. The DCTR
# designs are timed once without warm-up and their full fit step is left out (network step plus the design-independent
# part, both measured). The two-generator run (bench_final_cpu_4_lin.json of the paper) was on an Intel Xeon Gold 6148;
# on another CPU (CONTROL=auto) the two-generator benchmark of the paper (maxent_code/bench_cost_final.py, unchanged,
# read-only in its folder) runs again on this node into bench/control_g2_cpu_4_lin.json, so the ratio G3/G2 is taken
# on one machine. CONTROL=1 always, CONTROL=0 never.
set -uo pipefail
# CPU only: no GPU may be visible (a GPU node of a CPU partition can hand one over); checked before any other python
export CUDA_VISIBLE_DEVICES=
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -c "import torch, sys; sys.exit(0 if torch.cuda.device_count() == 0 else 1)" \
  || { echo "a GPU is visible to this CPU-only job: stop"; exit 3; }
D=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr; W=$D/work; RUN=/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 RIVET_REF=$RUN/rivet_ref
export TARGETS_GRID=$RUN/output/thrust_targets_nlo_point.npz
CPU=$(lscpu | grep -i "model name" | sed "s/.*: *//"); echo "=== bench cpu g3 on $(hostname): $CPU $(date)"
mkdir -p $D/bench; cd $W || exit 2
export BENCH_DEVICE=cpu BENCH_THREADS=4
(unset BEAM_PHOTONS; BENCH_NEV=5000 BENCH_REPS=1 BENCH_OUT=$D/bench/test_cpu_4.json "$PY" -B -u bench_cost_g3.py) || { echo "BENCH TEST FAILED"; exit 3; }
(unset BEAM_PHOTONS; BENCH_EARLY_REPS=1 BENCH_EARLY_WARMUP=0 BENCH_OUT=$D/bench/bench_final_cpu_4_lin.json "$PY" -B -u bench_cost_g3.py) || { echo "BENCH FAILED"; exit 3; }
echo "=== g3 done $(date)"
C=${CONTROL:-auto}; [ "$C" = auto ] && { echo "$CPU" | grep -q "Gold 6148" && C=0 || C=1; }
if [ "$C" = 1 ]; then
  echo "=== control: the two-generator benchmark on this node $(date)"
  cd $RUN || exit 2
  ( export BEAM_PHOTONS=remove T_DIR=$RUN/output/temperature BENCH_MIX=linear BENCH_EARLY_REPS=1 BENCH_EARLY_WARMUP=0 BENCH_SKIP=b_early
    export BENCH_OUT=$D/bench/control_g2_cpu_4_lin.json; unset TARGETS_GRID
    "$PY" -B -u bench_cost_final.py ) || echo "CONTROL FAILED"
fi
echo "BENCH CPU G3 DONE $(date)"
