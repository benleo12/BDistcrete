#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 8:00:00
#SBATCH -J lmx_ind_gen
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepall/logs/gen_%A_%a.out
# The independent runs of Stages A to C (copy of lmx_runs/fresh/scripts/gen_batch_fresh.sbatch): one array
# element per node, PAR runs at a time; each node mounts CVMFS once (cvmfsexec), enters the EL9 container once
# and keeps the HepMC on its local disk; only the particle and shape files go to beegfs.
#   sbatch --array=0-2 --export=ALL,NSHARD=3 gen_batch_ind.sbatch
# preq requeues a preempted element from its start; finished runs are skipped.
set -eo pipefail
R=/mnt/beegfs/bassi/reweighting
IA=$R/lmx_runs/g3sec3/indepall
TASKS=${TASKS:-$IA/tasks/gen.txt}; PAR=${PAR:-40}
N=${NSHARD:-${SLURM_ARRAY_TASK_COUNT:-1}}; I=${SLURM_ARRAY_TASK_ID:-0}
export GEN_LOCAL=/local1/bassi_indgen_${SLURM_JOB_ID}
mkdir -p "$GEN_LOCAL" $IA/logs/gen
grep -v '^#' "$TASKS" | awk -v n=$N -v i=$I 'NF && (NR-1) % n == i' > "$GEN_LOCAL/tasks"
echo "$(date) $(hostname): $(wc -l < $GEN_LOCAL/tasks) runs, $PAR at a time; local disk: $(df -h /local1 | tail -1)"
rsync -a --exclude mnt $R/tools/cvmfsexec/ $GEN_LOCAL/cvmfsexec/
source /etc/profile.d/modules.sh; module load apptainer
$GEN_LOCAL/cvmfsexec/cvmfsexec sft.cern.ch -- apptainer exec --cleanenv -B /cvmfs -B $R -B /local1 \
  --env GEN_LOCAL=$GEN_LOCAL,IND_GEN=${IND_GEN:-$IA/gen} $R/containers/almalinux9.sif \
  bash -c "cd $GEN_LOCAL && xargs -P $PAR -L 1 bash $IA/scripts/gen_one_ind.sh < tasks" | grep -v '^CernVM-FS' || true
rm -rf "$GEN_LOCAL"
nok=$(grep -c '^ok ' $IA/logs/gen_${SLURM_ARRAY_JOB_ID}_${I}.out || true); nfail=$(grep -c '^FAIL ' $IA/logs/gen_${SLURM_ARRAY_JOB_ID}_${I}.out || true)
echo "$(date) done: $nok ok, $nfail failed"
[ "$nfail" = 0 ] || exit 1
