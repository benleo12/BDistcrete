#!/bin/bash
# indepall/work_p: the folder score_p_ind.sh runs Stage P's scorer in. Links to every entry of lmx_runs/pythia/run
# except output/, logs/ and cuda-cache/ (its own here), and copies of r2_ladder.py and stage_mixture.py (Python puts
# the folder of the real script on its path, so the modules it imports are the links here). Nothing is written in
# lmx_runs/pythia. Checks the copies against the originals.
set -euo pipefail
P=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run; W=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepall/work_p
mkdir -p $W/output/models $W/logs
for f in $P/*; do
  b=$(basename $f)
  case $b in output|logs|cuda-cache|r2_ladder.py|stage_mixture.py) continue ;; esac
  ln -sfn $f $W/$b
done
cp $P/r2_ladder.py $P/stage_mixture.py $W/
cmp $P/r2_ladder.py $W/r2_ladder.py && cmp $P/stage_mixture.py $W/stage_mixture.py
md5sum $W/r2_ladder.py $W/stage_mixture.py
echo "work_p ready: $(ls $W | wc -l) entries"
