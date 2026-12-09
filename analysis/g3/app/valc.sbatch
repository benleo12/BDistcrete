#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH -c 76
#SBATCH --mem=120G
#SBATCH -t 04:00:00
#SBATCH -J lmx_pythia_valc
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/logs/lmx_pythia_valc_%j.out
# lmx_pythia app/: the Pythia DELPHI-convention sample with the long-lived decays in the record, 1e6 events (100 chunks
# of 1e4, seeds 1001-1100; the size of the Sherpa and Herwig c samples), then the factors again (make_factors_g3.py).
set -o pipefail
R=/mnt/beegfs/bassi/reweighting; P=$R/lmx_runs/pythia
export VAL_LOCAL=/local1/${USER}_lmxpythiavalc_${SLURM_JOB_ID}
mkdir -p $VAL_LOCAL $P/app/val/pch
echo "$(date) $(hostname) $(nproc) cores"
seq 1001 1100 | awk '{print $1, 10000}' > $P/app/val/pch_tasks.txt
rsync -a --exclude mnt $R/tools/cvmfsexec/ $VAL_LOCAL/cvmfsexec/
source /etc/profile.d/modules.sh; module load apptainer
$VAL_LOCAL/cvmfsexec/cvmfsexec sft.cern.ch -- apptainer exec --cleanenv -B /cvmfs -B $R -B /local1 \
  --env VAL_LOCAL=$VAL_LOCAL $R/containers/almalinux9.sif \
  bash -c "cd $VAL_LOCAL && xargs -P 74 -L 1 bash $P/app/valc_one.sh < $P/app/val/pch_tasks.txt" | grep --line-buffered -v '^CernVM-FS'
rm -rf $VAL_LOCAL
n=$(ls $P/app/val/pch/done_* | wc -l); echo "$(date) $n/100 chunks"
[ "$n" = 100 ] || exit 1
cd $P/app && $R/env/torch/bin/python -B make_factors_g3.py --pythia-a ../val/pa --pythia-c val/pch \
  --published ../../conventions/factors.json --out inputs/factors_g3.json --check
echo "$(date) finished"
