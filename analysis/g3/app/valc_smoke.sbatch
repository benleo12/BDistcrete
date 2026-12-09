#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -J lmx_pythia_valc_smoke
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/logs/lmx_pythia_valc_smoke_%j.out
# lmx_pythia app/: smoke test of pythia_ee_hist.py + conv_process.py (one chunk of 500 events into app/val/pch_smoke)
R=/mnt/beegfs/bassi/reweighting; P=$R/lmx_runs/pythia
export VAL_LOCAL=/local1/${USER}_lmxpythiavalcs_${SLURM_JOB_ID}; mkdir -p $VAL_LOCAL
rsync -a --exclude mnt $R/tools/cvmfsexec/ $VAL_LOCAL/cvmfsexec/
source /etc/profile.d/modules.sh; module load apptainer
$VAL_LOCAL/cvmfsexec/cvmfsexec sft.cern.ch -- apptainer exec --cleanenv -B /cvmfs -B $R -B /local1 \
  --env VAL_LOCAL=$VAL_LOCAL,PCH_OUT=$P/app/val/pch_smoke $R/containers/almalinux9.sif \
  bash -c "cd $VAL_LOCAL && bash $P/app/valc_one.sh 1001 500; cat $P/app/val/pch_smoke/pythia_1001.txt" | grep -v '^CernVM-FS'
rm -rf $VAL_LOCAL
$R/env/torch/bin/python - <<PY
import numpy as np
z = np.load("$P/app/val/pch_smoke/chunk_1001.npz")
for k in ("ncol", "nch", "nch_col", "tau", "tau_col", "tau_nu", "tau_colnu"):
    print(k, float(z[k].mean()))
print("events with ncol > 0:", int((z["ncol"] > 0).sum()), "of", len(z["ncol"]))
PY
