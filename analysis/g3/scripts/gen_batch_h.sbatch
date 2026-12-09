#!/bin/bash
#SBATCH -p h200preq
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -J lmx_pythia_gen
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/logs/genh_%A_%a.out
# Generate the Pythia runs of a task file (lines: rid k p1..p8 events) as CPU-only jobs on the H200 nodes (no GPU;
# preq is blocked): array element i of NSHARD takes lines i, i+NSHARD, ..., PAR at a time (default its CPUs), in the
# cvmfsexec + EL9 container, HepMC on node-local disk (/local1, else /tmp). Run by run idempotent (gen_one_p.sh
# skips a run whose files are complete and verified, and a lock keeps two jobs off the same run). Fails unless
# every run of the shard ends complete.
#   sbatch --array=0-23%3 --export=ALL,TASKS=tasks/prod.txt,NSHARD=24 gen_batch_h.sbatch
set -o pipefail
P=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia; R=/mnt/beegfs/bassi/reweighting
S=/cm/shared/apps/slurm/current/bin
TASKS=$P/${TASKS:?}; PAR=${PAR:-${SLURM_CPUS_PER_TASK:-4}}
N=${NSHARD:?}; I=${SLURM_ARRAY_TASK_ID:-0}; JOB=${SLURM_JOB_ID:?}
LB=/local1; { [ -d $LB ] && [ -w $LB ]; } || LB=/tmp
GEN_LOCAL=$LB/${USER}_lmxpythia_$JOB
trap 'rm -rf "$GEN_LOCAL"' EXIT
mkdir -p "$GEN_LOCAL" $P/logs
grep -v '^#' "$TASKS" | awk -v n=$N -v i=$I 'NF && (NR-1) % n == i' > "$GEN_LOCAL/tasks"
NT=$(wc -l < "$GEN_LOCAL/tasks")
LIVE=$($S/squeue -h -u $USER -o %A 2>/dev/null | tr '\n' ' ')
echo "$(date) $(hostname) job $JOB shard $I/$N: $NT runs, $PAR at a time; local disk $(df -h $LB | tail -1)"
rsync -a --exclude mnt $R/tools/cvmfsexec/ $GEN_LOCAL/cvmfsexec/
source /etc/profile.d/modules.sh; module load apptainer
$GEN_LOCAL/cvmfsexec/cvmfsexec sft.cern.ch -- apptainer exec --cleanenv -B /cvmfs -B $R -B $LB \
  --env GEN_LOCAL=$GEN_LOCAL --env LMX_JOB=$JOB --env "LMX_LIVE=$LIVE" $R/containers/almalinux9.sif \
  bash -c "cd $GEN_LOCAL && xargs -P $PAR -L 1 bash $P/scripts/gen_one_p.sh < tasks" 2>&1 | grep --line-buffered -v '^CernVM-FS' | tee $GEN_LOCAL/res
NOK=$(grep -cE '^(ok|skip) ' $GEN_LOCAL/res || true); NF=$(grep -c '^FAIL' $GEN_LOCAL/res || true)
echo "$(date) shard $I: $NOK of $NT runs complete, $NF failures"
[ "$NOK" = "$NT" ]
