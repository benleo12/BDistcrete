#!/bin/bash
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 1-00:00:00
#SBATCH -J lmx_ind_score
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepall/logs/%x_%A_%a.out
# Array element I scores lines NPAR*I .. NPAR*I+NPAR-1 of LINES side by side (NTHREADS threads each), each with
# SCRIPT (score_ind.sh; score_p_ind.sh with NPAR=1, on a GPU node or, since Dec 22, a whole CPU node). A finished line (its result
# exists) is skipped, so a requeued element continues.
#   sbatch -p preq,amdpreq --array=0-N --export=ALL,LINES=$IA/tasks/lines_cpu.txt,NPAR=2,NTHREADS=40 score_array.sbatch
#   sbatch -p h200preq --gres=gpu:h200:1 -c 12 --mem=300G --no-requeue ... (score_p_ind.sh: SCRIPT=score_p_ind.sh)
set -uo pipefail
IA=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepall
I=${SLURM_ARRAY_TASK_ID:?}; NPAR=${NPAR:-2}; SCRIPT=${SCRIPT:-score_ind.sh}
mapfile -t LS < <(grep -v '^[[:space:]]*#' "${LINES:?}" | grep -v '^[[:space:]]*$')
pids=()
for ((j = NPAR*I; j < NPAR*I + NPAR; j++)); do
  line=${LS[$j]:-}; [ -n "$line" ] || continue
  echo "=== element $I, line $j: $line"
  env -u OUT -u STAGE -u NET -u SEED -u K -u ENS -u STEPS -u MODEL -u DATA -u TMODE -u TRAINED -u ABC -u E_CSV -u F_CSV \
      -u HELD_CSV -u P_HELD_CSV -u TEMP $line NTHREADS=${NTHREADS:-40} bash $IA/scripts/$SCRIPT > $IA/logs/line_${j}_$(basename ${LINES} .txt).log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
for ((j = NPAR*I; j < NPAR*I + NPAR; j++)); do f=$IA/logs/line_${j}_$(basename ${LINES} .txt).log; [ -f $f ] && tail -n 2 $f; done
exit $rc
