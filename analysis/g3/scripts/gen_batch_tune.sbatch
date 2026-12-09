#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH -t 04:00:00
#SBATCH -J lmx_pythia_tunes
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/logs/tunes_%j.out
# The check of the Pythia box against the built-in e+e- tunes (tunes/README): the values each tune sets, read from
# the installed build (tune_settings.py), then 39 runs of 8e4 events (tasks/tunes.txt), as gen_batch_p.sbatch.
set -eo pipefail
P=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia; R=/mnt/beegfs/bassi/reweighting
export GEN_LOCAL=/local1/${USER}_lmxpythiatunes_${SLURM_JOB_ID}
mkdir -p "$GEN_LOCAL" $P/logs $P/tunes
grep -v '^#' $P/tasks/tunes.txt > "$GEN_LOCAL/tasks"
echo "$(date) $(hostname): $(wc -l < $GEN_LOCAL/tasks) runs"
rsync -a --exclude mnt $R/tools/cvmfsexec/ $GEN_LOCAL/cvmfsexec/
source /etc/profile.d/modules.sh; module load apptainer
$GEN_LOCAL/cvmfsexec/cvmfsexec sft.cern.ch -- apptainer exec --cleanenv -B /cvmfs -B $R -B /local1 \
  --env GEN_LOCAL=$GEN_LOCAL $R/containers/almalinux9.sif \
  bash -c "source $P/scripts/pythia_env.sh >/dev/null && python3 $P/scripts/tune_settings.py > $P/tunes/tune_settings.json; cd $GEN_LOCAL && xargs -P ${PAR:-48} -L 1 bash $P/scripts/gen_tune_one.sh < tasks" | grep --line-buffered -v '^CernVM-FS' || true
rm -rf "$GEN_LOCAL"
NF=$(grep -c '^FAIL' $P/logs/tunes_${SLURM_JOB_ID}.out || true)
echo "$(date) done, $NF failures"
[ "${NF:-0}" = 0 ]
