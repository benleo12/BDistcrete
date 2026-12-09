#!/bin/bash
#SBATCH -N 1
#SBATCH -t 1-00:00:00
#SBATCH -J lmx_resel_score
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/resel/rescore/logs/%x_%A_%a.out
# Array element I scores every line of group I of LINES (lines_fac.txt or lines_cat.txt of make_lines.py): the
# tests of one retrained network, in the order std, strict, fresh, each with score_resel.sh. A DCTR network's later
# tests read the logit cache its first test wrote (the key does not depend on the held-out events); the cache of
# the network is removed at the end. A requeued element skips lines whose result is complete.
#   LINES=lines_fac.txt sbatch -p preq --array=0-N array_rescore.sbatch
#   LINES=lines_cat.txt sbatch -p h200preq --gres=gpu:h200:1 -c 12 --mem=160G --array=0-N array_rescore.sbatch
set -uo pipefail
SC=/mnt/beegfs/bassi/reweighting/lmx_runs/resel/rescore
I=${SLURM_ARRAY_TASK_ID:?}
mapfile -t LS < <(awk -v g="$I" '$1 == g' "$SC/${LINES:?}" | cut -d' ' -f2-)
[ ${#LS[@]} -gt 0 ] || { echo "no lines in group $I of $LINES"; exit 2; }
rc=0; M=
for e in "${LS[@]}"; do
  kind=${e%% *}; line=${e#* }
  name=$(sed -E 's/.*OUT=([^ ]+).*/\1/' <<< "$line"); name=$(basename "$name" .json)
  M=$(sed -E 's/.*MODEL=([^ ]+).*/\1/' <<< "$line")
  if [ -s "$SC/results/$name.json" ] && grep -q "SCORE DONE $SC/results/$name.json" "$SC"/logs/*.out 2>/dev/null; then
    echo "=== $name done before, skipped"; continue
  fi
  echo "=== group $I, $kind: $line"
  env -u OUT -u STAGE -u NET -u SEED -u K -u ENS -u STEPS -u MODEL -u DATA -u TMODE -u TRAINED -u ABC -u E_CSV -u F_CSV \
      -u STAGEW_CSV -u REF_RUNS -u NREF_TOTAL -u SUFFIX -u DUMP -u TRUNCATE -u LOGIT_CACHE -u DUMP_W \
      $line NTHREADS=${NTHREADS:-40} bash $SC/score_resel.sh || rc=1
done
if [ $rc = 0 ] && grep -q "NET=cat" <<< "${LS[0]}"; then
  b=$(basename "$(realpath "$M")" .pt); rm -f $SC/logitcache/${b}_m*_*.npy && echo "logit cache of $b removed"
fi
exit $rc
