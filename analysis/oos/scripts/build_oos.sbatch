#!/bin/bash
#SBATCH -p preq
#SBATCH -N 1
#SBATCH -t 8:00:00
#SBATCH -J lmx_oos_build
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/oos/logs/%x_%j.out
# Builds the two fresh-only data folders (make_fresh.py, every held-out run checked against k1..k4).
set -euo pipefail
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
cd /mnt/beegfs/bassi/reweighting/lmx_runs/oos/scripts
echo "$(date) $(hostname)"
NWORK=${NWORK:-12} "$PY" -B make_fresh.py abc
NWORK=${NWORK:-12} "$PY" -B make_fresh.py v3
du -sh ../data/*_f320_nb
echo "BUILD DONE $(date)"
