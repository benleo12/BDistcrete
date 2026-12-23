#!/bin/bash
# indepall/run_g3: the working folder of the mixture scorings (score_g3.sbatch), as g3sec3/indep/run with its own
# output: links to every file of g3sec3/indep/run (code with the INDEP_DUMP_CTRL addition of its r2_ladder.py, the
# links to the published networks and data) except its output, cuda-cache and its two test sets. Idempotent.
set -euo pipefail
GI=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indep/run; W=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepall/run_g3
mkdir -p $W/output $W/cuda-cache
for f in $GI/* ; do
  b=$(basename $f)
  case $b in output|cuda-cache|data_g3held_h400_nb|data_g3indep_h400_nb) continue ;; esac
  [ -e $W/$b ] || ln -s $(readlink -f $f) $W/$b
done
ls $W | wc -l
