#!/bin/bash
#SBATCH -p preq,amdpreq
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -J lmx_g3_dctr_sum
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr/logs/%x_%j.out
# g3sec3/dctr: code/summarize.py -> results.json, on a CPU node with no GPU visible
set -uo pipefail
# CPU only: no GPU may be visible (a GPU node of a CPU partition can hand one over); checked before any other python
export CUDA_VISIBLE_DEVICES=
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -c "import torch, sys; sys.exit(0 if torch.cuda.device_count() == 0 else 1)" \
  || { echo "a GPU is visible to this CPU-only job: stop"; exit 3; }
cd /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr/code && /mnt/beegfs/bassi/reweighting/env/torch/bin/python -B summarize.py
