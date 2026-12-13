#!/bin/bash
#SBATCH -p h200preq
#SBATCH --gres=gpu:h200:1
#SBATCH -c 12
#SBATCH --mem=400G
#SBATCH -t 1-00:00:00
#SBATCH -J lmx_g3_dctr
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@900
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr/logs/%x_%j.out
# g3sec3/dctr: everything is in jobs/g3dctr_body.sh (read at every start, so a requeued job runs its current version;
# Slurm keeps this file as it was at submission). exec keeps the PID, so USR1 and TERM reach the body's traps.
#   sbatch --export=ALL,NAME=G3CAT9s0,MODE=g3cat,SEED=0,STEPS=648000 train_g3dctr.sbatch
exec bash /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr/jobs/g3dctr_body.sh
