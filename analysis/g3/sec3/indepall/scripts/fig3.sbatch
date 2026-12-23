#!/bin/bash
#SBATCH -J lmx_ind_fig3
#SBATCH -p preq,amdpreq
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 0:20:00
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepall/logs/%x_%j.out
# Fig. 3 (the map of Stage C) in Table 2's convention: figs_r8.py map on post_map.py's average over the three Stage C
# networks (map/valid_map_C_f320.json) with the dotted tick at the mean of map/xp_null_f320.json. Writes fig/r8_map.pdf.
# AN holds this repository's analysis/figs_r8.py (the one-panel layout). CPU only.
set -eo pipefail
export CUDA_VISIBLE_DEVICES=
L=/mnt/beegfs/bassi/reweighting/lmx_runs; IA=$L/g3sec3/indepall; AN=${AN:-$IA/fig_src}
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export PYTHONPATH=$L/pylib MPLCONFIGDIR=$L/mplconfig TEXMFVAR=$L/texmf-var TEXMFCONFIG=$L/texmf-config \
  XDG_CACHE_HOME=$L/xdg-cache PYTHONDONTWRITEBYTECODE=1
OUT=${OUT:-$IA/fig}; mkdir -p $OUT; cd $AN
XP=$($PY -c "import json; print(json.load(open('$IA/map/xp_null_f320.json'))['mean'])")
echo "XP_NULL=$XP"
MAP_IN=$IA/map/valid_map_C_f320.json XP_NULL=$XP R8_OUT=$OUT $PY -B -u figs_r8.py map
echo fig3 done
