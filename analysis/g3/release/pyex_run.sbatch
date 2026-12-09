#!/bin/bash
#SBATCH -p h200preq
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0-01:00:00
#SBATCH -J lmx_pyex
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run/release_g3/pyex/run_%j.out
# The Pythia example file of the release: generators/gen_stageP.sh with the HepMC kept, at the Monash defaults, seed
# 9750, 100 events, twice in two folders (the recipe must reproduce the file byte for byte).
set -eo pipefail
R=/mnt/beegfs/bassi/reweighting; X=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run/release_g3
L=/local1/${USER}_lmxpyex_${SLURM_JOB_ID}; mkdir -p $L
rsync -a --exclude mnt $R/tools/cvmfsexec/ $L/cvmfsexec/
source /etc/profile.d/modules.sh; module load apptainer
for k in a b; do
  $L/cvmfsexec/cvmfsexec sft.cern.ch -- apptainer exec --cleanenv -B /cvmfs -B $R -B /local1 $R/containers/almalinux9.sif \
    bash -c "cd $X/generators && STAGEP_BASE=$X/pyex/$k ./gen_stageP_keep.sh 9750 0.1365 0.5 0.68 0.98 0.335 0.217 0.081 0.5 100" | grep -v "^CernVM-FS" || true
  md5sum $X/pyex/$k/runs/run_9750_s9750/events.hepmc
done
rm -rf $L
