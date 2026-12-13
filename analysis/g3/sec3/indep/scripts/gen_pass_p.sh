#!/bin/bash
# One pass of gen_batch_amd.sbatch, run inside the cvmfsexec + EL9 container: first check that CVMFS serves the
# LCG view and that pythia8 and pyHepMC3 import (PRE_TRIES tries, 60 s apart; exit 9 if never), then run the
# shard's task list ($GEN_LOCAL/tasks) PAR at a time through gen_one_p.sh (which skips complete runs).
P=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia
for t in $(seq 1 ${PRE_TRIES:-5}); do
  if ( source $P/scripts/pythia_env.sh >/dev/null 2>&1 && python3 -c "import pythia8, pyHepMC3" ) >/dev/null 2>&1; then
    echo "PRECHECK ok (try $t)"
    cd "${GEN_LOCAL:?}" && exec xargs -P "${PAR:?}" -L 1 bash /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indep/scripts/gen_one_p.sh < tasks
  fi
  echo "PRECHECK fail (try $t)"; sleep 60
done
exit 9
