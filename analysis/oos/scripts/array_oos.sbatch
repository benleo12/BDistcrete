#!/bin/bash
#SBATCH -N 1
#SBATCH -t 1-00:00:00
#SBATCH -J lmx_oos
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/oos/logs/%x_%A_%a.out
# NPAR lines of LINES (lines_fac.txt or lines_cat.txt) per array element, side by side, each scored by
# score_oos.sh with NTHREADS threads (production packs two scorings per 80-thread preq node). A line whose
# result output/oos/<name>.json is already complete is skipped, so a preempted element can simply be requeued.
set -uo pipefail
OOS=/mnt/beegfs/bassi/reweighting/lmx_runs/oos
RUN=/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
I=${SLURM_ARRAY_TASK_ID:?}; NPAR=${NPAR:-1}
mapfile -t LS < <(grep -v '^[[:space:]]*#' "${LINES:?}" | grep -v '^[[:space:]]*$')
pids=(); rc=0
for j in $(seq 0 $((NPAR - 1))); do
  n=$((I * NPAR + j)); [ "$n" -lt "${#LS[@]}" ] || continue
  line=${LS[$n]}
  name=$(sed -E 's/.*OUT=output\/([^ ]*)\.json.*/\1/' <<< "$line")
  if "$PY" -c 'import json, sys; d = json.load(open(sys.argv[1])); d = d if "master" in d else list(d.values())[0]; assert "master" in d' \
       "$RUN/output/oos/$name.json" 2>/dev/null; then echo "skip $name (done)"; continue; fi
  echo "=== element $I, line $n: $line"
  env -u OUT -u STAGE -u NET -u SEED -u K -u ENS -u STEPS -u MODEL -u DATA -u TMODE -u TRAINED -u ABC -u E_CSV -u F_CSV \
      -u STAGEW_CSV -u REF_RUNS -u NREF_TOTAL -u SUFFIX -u DUMP -u TRUNCATE -u LOGIT_CACHE \
      $line NTHREADS=${NTHREADS:-40} bash $OOS/scripts/score_oos.sh > "$OOS/logs/score_${name}_${SLURM_ARRAY_JOB_ID:-x}_${I}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "element $I done, rc $rc, $(date)"
exit $rc
