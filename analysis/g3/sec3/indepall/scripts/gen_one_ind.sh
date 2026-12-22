#!/bin/bash
# One run of an independent point of Stages A to C inside the EL9 container with CVMFS mounted (called by
# gen_batch_ind.sbatch). A copy of lmx_runs/fresh/scripts/gen_one_fresh.sh for gen_stageABC.sh:
#   gen_one_ind.sh <k> gen_stageABC.sh <rid> <alphas> <baryon_fraction|-> <strange_fraction|-> <kt_0|-> <events>
# seed = rid + k*10^6 (k = 0: the run id, the published recipe; k = 1..4: the held-out extension convention of
# gen/data_abc_ext/k<k>), output IND_GEN/k<k>/{particles_full,shapes_run}_<rid>.*
# The generator script is the pinned original in gen/ (read only). Skips a finished run.
R=/mnt/beegfs/bassi/reweighting
IA=$R/lmx_runs/g3sec3/indepall
k=$1; script=$2; rid=$3
seed=$(( rid + k*1000000 ))
OUT=${IND_GEN:-$IA/gen}/k$k; LOCAL=${GEN_LOCAL:?}; LOGD=${IND_LOGS:-$IA/logs/gen}
mkdir -p "$OUT" "$LOGD"
[ -f "$OUT/particles_full_${rid}.npz" ] && [ -f "$OUT/shapes_run_${rid}.csv" ] && { echo "skip ${rid}_k$k"; exit 0; }
t0=$(date +%s)
B=$LOCAL/s$seed
if GEN_SEED=$seed STAGEABC_BASE=$B STAGEABC_DATA=$OUT \
     bash "$R/gen/$script" "${@:3}" > "$LOGD/run_${rid}_k$k.log" 2>&1; then
  echo "ok ${rid}_k$k seed $seed $(( $(date +%s) - t0 ))s"; rm -rf "$B"
else
  echo "FAIL ${rid}_k$k seed $seed (logs kept in $LOGD/run_${rid}_k${k}_*)"
  for f in "$B"/runs/run_$rid/*.log; do [ -f "$f" ] && cp "$f" "$LOGD/run_${rid}_k${k}_$(basename $f)"; done
  rm -f "$OUT/particles_full_${rid}.npz" "$OUT/shapes_run_${rid}.csv"
  rm -rf "$B"; exit 1
fi
