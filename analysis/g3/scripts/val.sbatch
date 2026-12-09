#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 03:00:00
#SBATCH -J lmx_pythia_val
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/logs/val_%j.out
# lmx_pythia: Pythia 8 (Monash) at the Z pole against DELPHI (Rivet) and against Sherpa and Herwig at their
# default tunes (the convention tables of lmx_phaseA, same per-event code), then the summary.
set -o pipefail
R=/mnt/beegfs/bassi/reweighting; P=$R/lmx_runs/pythia
export VAL_LOCAL=/local1/${USER}_lmxpythiaval_${SLURM_JOB_ID}
mkdir -p $VAL_LOCAL $P/val
echo "$(date) $(hostname) $(nproc) cores"
rsync -a --exclude mnt $R/tools/cvmfsexec/ $VAL_LOCAL/cvmfsexec/
source /etc/profile.d/modules.sh; module load apptainer
$VAL_LOCAL/cvmfsexec/cvmfsexec sft.cern.ch -- apptainer exec --cleanenv -B /cvmfs -B $R -B /local1 \
  --env VAL_LOCAL=$VAL_LOCAL $R/containers/almalinux9.sif \
  bash -c "cd $VAL_LOCAL && xargs -P 76 -L 1 bash $P/scripts/val_one.sh < $P/tasks/val.txt; source $P/scripts/pythia_env.sh; python3 $P/scripts/val_summary.py > $P/val/SUMMARY.md 2> $P/val/summary.err; cat $P/val/SUMMARY.md" | grep --line-buffered -v '^CernVM-FS'
rm -rf $VAL_LOCAL
echo "$(date) finished"
