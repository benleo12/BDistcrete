#!/bin/bash
#SBATCH -p gpupreq
#SBATCH --gres=gpu:2080:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 12:00:00
#SBATCH -J lmx_indcatg
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepcat/logs/%x_%A_%a.out
# Array element I of N scores lines I, I+N, ... of LINES in turn; a finished line is skipped, so a preempted element continues.
IC=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepcat; N=${NEL:?}; I=${SLURM_ARRAY_TASK_ID:?}; rc=0
mapfile -t LS < <(grep -v '^#' "${LINES_FILE:?}" | grep -v '^ *$')
for ((j=I; j<${#LS[@]}; j+=N)); do echo "### ${LS[$j]}"
  env -u OUT -u STAGE -u SEED -u MODEL -u DATA -u ABC -u E_CSV -u F_CSV -u HELD_CSV -u P_HELD_CSV -u TRUNCATE -u KIND ${LS[$j]} bash $IC/scripts/score_cat_2080.sh || rc=1; done
echo "element $I done rc $rc $(date)"; exit $rc
