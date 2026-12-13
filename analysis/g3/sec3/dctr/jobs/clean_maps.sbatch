#!/bin/bash
#SBATCH -p h200preq
#SBATCH --gres=gpu:h200:1
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 00:05:00
#SBATCH -J lmx_g3_dctr_clean
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr/logs/%x_%j.out
# Deletes the campaign map cache on this node (MAPCACHE.md flock loop). Touches only /local1/bassi/lmx_g3_maps. No python.
set -u
R=/local1/bassi/lmx_g3_maps
echo "node $(hostname) job $SLURM_JOB_ID $(date)"
echo "free before:"; df -h /local1
if [ -d "$R" ]; then
  cd "$R" || exit 1
  echo "contents before:"; ls -la; du -sh -- * 2>/dev/null
  for l in *.lock; do
    [ -e "$l" ] || continue
    k=${l%.lock}
    sz=$(du -sh -- "$k" 2>/dev/null | cut -f1)
    if flock -xn "$l" -c "rm -rf -- '$k' '$k'.tmp.*"; then rm -f -- "$l"; echo "DELETED $k (${sz:-absent}) and its lock"; else echo "BUSY $k: lock held, left alone"; fi
  done
  echo "contents left:"; ls -la
  cd / && rmdir "$R" && echo "REMOVED $R"
else
  echo "no $R on this node"
fi
echo "free after:"; df -h /local1
echo "CLEAN DONE $(date)"
