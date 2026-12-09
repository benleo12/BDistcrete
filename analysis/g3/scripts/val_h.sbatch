#!/bin/bash
#SBATCH -p h200preq
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -J lmx_pythia_val
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/logs/valh_%j.out
# lmx_pythia validation (as val.sbatch) as a CPU-only job on the H200 nodes, 4 chunks at a time; chunks already done
# are skipped (val_one.sh). When it ends it raises the concurrency of the generation array GEN to 4 elements, so
# that our CPU-only jobs on h200preq never hold more than 16 CPUs together.
set -o pipefail
R=/mnt/beegfs/bassi/reweighting; P=$R/lmx_runs/pythia; S=/cm/shared/apps/slurm/current/bin; JOB=${SLURM_JOB_ID:?}
LB=/local1; { [ -d $LB ] && [ -w $LB ]; } || LB=/tmp
VAL_LOCAL=$LB/${USER}_lmxpythiaval_$JOB
trap 'rm -rf "$VAL_LOCAL"' EXIT
mkdir -p $VAL_LOCAL $P/val
echo "$(date) $(hostname) job $JOB, local $LB"
rsync -a --exclude mnt $R/tools/cvmfsexec/ $VAL_LOCAL/cvmfsexec/
source /etc/profile.d/modules.sh; module load apptainer
$VAL_LOCAL/cvmfsexec/cvmfsexec sft.cern.ch -- apptainer exec --cleanenv -B /cvmfs -B $R -B $LB \
  --env VAL_LOCAL=$VAL_LOCAL $R/containers/almalinux9.sif \
  bash -c "cd $VAL_LOCAL && xargs -P ${SLURM_CPUS_PER_TASK:-4} -L 1 bash $P/scripts/val_one.sh < $P/tasks/val.txt; source $P/scripts/pythia_env.sh; python3 $P/scripts/val_summary.py > $P/val/SUMMARY.md 2> $P/val/summary.err; cat $P/val/SUMMARY.md" | grep --line-buffered -v '^CernVM-FS'
[ -n "${GEN:-}" ] && $S/scontrol update JobId=$GEN ArrayTaskThrottle=4 && echo "generation array $GEN throttle raised to 4"
echo "$(date) finished"
