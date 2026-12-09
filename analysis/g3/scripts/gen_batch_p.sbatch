#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 12:00:00
#SBATCH -J lmx_pythia_gen
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/logs/gen_%A_%a.out
# Generate the Pythia runs of a task file (lines: rid k p1..p8 events), one array element per node,
# PAR runs at a time, as gen/gen_batch.sbatch (cvmfsexec + EL9 container, HepMC on node-local disk).
#   sbatch --array=0-5 --export=ALL,TASKS=tasks/prod.txt gen_batch_p.sbatch
set -eo pipefail
P=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia; R=/mnt/beegfs/bassi/reweighting
TASKS=$P/${TASKS:?}; PAR=${PAR:-64}
N=${NSHARD:-${SLURM_ARRAY_TASK_COUNT:-1}}; I=${SLURM_ARRAY_TASK_ID:-0}
export GEN_LOCAL=/local1/${USER}_lmxpythia_${SLURM_JOB_ID}
mkdir -p "$GEN_LOCAL" $P/logs
grep -v '^#' "$TASKS" | awk -v n=$N -v i=$I 'NF && (NR-1) % n == i' > "$GEN_LOCAL/tasks"
echo "$(date) $(hostname): $(wc -l < $GEN_LOCAL/tasks) runs, $PAR at a time; local disk $(df -h /local1 | tail -1)"
rsync -a --exclude mnt $R/tools/cvmfsexec/ $GEN_LOCAL/cvmfsexec/
source /etc/profile.d/modules.sh; module load apptainer
$GEN_LOCAL/cvmfsexec/cvmfsexec sft.cern.ch -- apptainer exec --cleanenv -B /cvmfs -B $R -B /local1 \
  --env GEN_LOCAL=$GEN_LOCAL $R/containers/almalinux9.sif \
  bash -c "cd $GEN_LOCAL && xargs -P $PAR -L 1 bash $P/scripts/gen_one_p.sh < tasks" | grep --line-buffered -v '^CernVM-FS' || true
rm -rf "$GEN_LOCAL"
NF=$(grep -c '^FAIL' $P/logs/gen_${SLURM_ARRAY_JOB_ID}_${I}.out || true)
echo "$(date) done, $NF failures"
[ "${NF:-0}" = 0 ]
