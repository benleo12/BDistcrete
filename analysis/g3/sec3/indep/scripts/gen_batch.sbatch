#!/bin/bash
#SBATCH -p amdpreq
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 04:00:00
#SBATCH -J lmx_g3_indgen
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indep/logs/gen_%A_%a.out
# Generate the Pythia runs of a task file (lines: rid k p1..p8 events) on the AMD preemptible nodes (amdpreq,
# exclusive, 64 cores), Nov 29. As gen_batch_h.sbatch, with two changes after 131 of the 480 runs of 617030 failed
# when the CVMFS mount dropped ("Transport endpoint is not connected"; each time right after another of our jobs
# ended on the same H200 node):
#  - exclusive nodes, so no other job of ours ends on the node;
#  - up to PASSES passes, each with a fresh cvmfsexec mount and a precheck (scripts/gen_pass_p.sh: LCG view and
#    pythia8 import, PRE_TRIES tries 60 s apart); gen_one_p.sh skips complete runs, so a failed run is retried
#    with a new mount.
# Fails unless every run of the shard ends complete.
#   sbatch --array=0-2 --export=ALL,TASKS=tasks/redo_1129.txt,NSHARD=3,PAR=48 gen_batch_amd.sbatch
# With amdpreq full (Nov 29), one job per idle gpupreq node, CPU only, pinned so no two shards share a node:
#   sbatch -p gpupreq -w cn077 -c 16 --mem=70G -o logs/gena_%j.out --export=ALL,TASKS=tasks/redo_1129.txt,NSHARD=2,SHARD=0,PAR=16 gen_batch_amd.sbatch
set -o pipefail
P=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indep; R=/mnt/beegfs/bassi/reweighting
S=/cm/shared/apps/slurm/current/bin
TASKS=$P/${TASKS:?}; PAR=${PAR:-$(nproc)}; PASSES=${PASSES:-3}; PRE_TRIES=${PRE_TRIES:-5}
N=${NSHARD:?}; I=${SHARD:-${SLURM_ARRAY_TASK_ID:-0}}; JOB=${SLURM_JOB_ID:?}
LB=/local1; { [ -d $LB ] && [ -w $LB ]; } || LB=/tmp
GEN_LOCAL=$LB/${USER}_lmxg3ind_$JOB
trap 'rm -rf "$GEN_LOCAL"' EXIT
mkdir -p "$GEN_LOCAL" $P/logs
grep -v '^#' "$TASKS" | awk -v n=$N -v i=$I 'NF && (NR-1) % n == i' > "$GEN_LOCAL/tasks"
NT=$(wc -l < "$GEN_LOCAL/tasks")
echo "$(date) $(hostname) job $JOB shard $I/$N: $NT runs, $PAR at a time, up to $PASSES passes; local disk $(df -h $LB | tail -1)"
rsync -a --exclude mnt $R/tools/cvmfsexec/ $GEN_LOCAL/cvmfsexec/
source /etc/profile.d/modules.sh; module load apptainer
for pass in $(seq 1 $PASSES); do
  LIVE=$($S/squeue -h -u $USER -o %A 2>/dev/null | tr '\n' ' ')
  : > $GEN_LOCAL/res
  $GEN_LOCAL/cvmfsexec/cvmfsexec sft.cern.ch -- apptainer exec --cleanenv -B /cvmfs -B $R -B $LB \
    --env GEN_LOCAL=$GEN_LOCAL --env PAR=$PAR --env PRE_TRIES=$PRE_TRIES --env LMX_JOB=$JOB --env "LMX_LIVE=$LIVE" \
    $R/containers/almalinux9.sif bash /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indep/scripts/gen_pass_p.sh 2>&1 | grep --line-buffered -v '^CernVM-FS' | tee $GEN_LOCAL/res
  NOK=$(grep -cE '^(ok|skip) ' $GEN_LOCAL/res || true); NF=$(grep -c '^FAIL' $GEN_LOCAL/res || true)
  echo "$(date) shard $I pass $pass: $NOK of $NT runs complete, $NF failures"
  [ "$NOK" = "$NT" ] && exit 0
  sleep 60
done
exit 1
