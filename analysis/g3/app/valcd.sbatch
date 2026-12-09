#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH -c 76
#SBATCH --mem=120G
#SBATCH -t 04:00:00
#SBATCH -J lmx_pythia_valcd
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/logs/lmx_pythia_valcd_%j.out
# lmx_pythia app/: the Pythia ISR-OFF sample (convention d: PDF:lepton = off) with the long-lived decays in the record, 1e6 events (100 chunks
# of 1e4, seeds 2001-2100; the size of the Sherpa and Herwig d samples), then the ISR check (isr_check_g3.py).
set -o pipefail
R=/mnt/beegfs/bassi/reweighting; P=$R/lmx_runs/pythia
LB=/local1; { [ -d $LB ] && [ -w $LB ]; } || LB=/tmp
export VAL_LOCAL=$LB/${USER}_lmxpythiavalcd_${SLURM_JOB_ID}
mkdir -p $VAL_LOCAL $P/app/val/pdh
echo "$(date) $(hostname) $(nproc) cores"
seq 2001 2100 | awk '{print $1, 10000}' > $P/app/val/pdh_tasks.txt
rsync -a --exclude mnt $R/tools/cvmfsexec/ $VAL_LOCAL/cvmfsexec/
source /etc/profile.d/modules.sh; module load apptainer
$VAL_LOCAL/cvmfsexec/cvmfsexec sft.cern.ch -- apptainer exec --cleanenv -B /cvmfs -B $R -B $LB \
  --env VAL_LOCAL=$VAL_LOCAL $R/containers/almalinux9.sif \
  bash -c "cd $VAL_LOCAL && xargs -P ${SLURM_CPUS_PER_TASK:-74} -L 1 bash $P/app/valcd_one.sh < $P/app/val/pdh_tasks.txt" | grep --line-buffered -v '^CernVM-FS'
rm -rf $VAL_LOCAL
n=$(ls $P/app/val/pdh/done_* | wc -l); echo "$(date) $n/100 chunks"
[ "$n" = 100 ] || exit 1
cd $P/app && $R/env/torch/bin/python -B isr_check_g3.py --pythia-a ../val/pa --pythia-c val/pch --pythia-d val/pdh --out inputs/isr_check_g3.json
echo "$(date) finished"
