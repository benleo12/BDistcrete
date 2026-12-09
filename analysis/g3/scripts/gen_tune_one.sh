#!/bin/bash
# One run of the tune check (inside the container): gen_tune_one.sh <rid> full <tune> <events>
#                                                 or gen_tune_one.sh <rid> par  <tune> <8 parameters> <events>
# full: the built-in tune itself (gen_tune_p.sh); par: Monash with only the tune's eight box parameters
# (the production script gen_stageP.sh). Outputs in data/data_tunes (+ _nb), seed = rid.
P=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia
rid=$1; mode=$2; tune=$3; shift 3
D=$P/data/data_tunes; DN=$P/data/data_tunes_nb
[ -f "$DN/shapes_run_${rid}.csv" ] && [ -L "$DN/particles_full_${rid}.npz" ] && { echo "skip $rid"; exit 0; }
B=${GEN_LOCAL:?}/s$rid; mkdir -p "$B"; t0=$(date +%s)
if [ $mode = full ]; then
  GEN_SEED=$rid STAGEP_BASE=$B STAGEP_DATA=$D STAGEP_DATA_NB=$DN bash $P/scripts/gen_tune_p.sh $rid $tune "$1" > $P/logs/tune_${rid}.log 2>&1
else
  GEN_SEED=$rid STAGEP_BASE=$B STAGEP_DATA=$D STAGEP_DATA_NB=$DN bash $P/scripts/gen_stageP.sh $rid "$@" > $P/logs/tune_${rid}.log 2>&1
fi
rc=$?; rm -rf "$B"
[ $rc = 0 ] && echo "ok $rid $mode tune $tune $(( $(date +%s) - t0 ))s" || echo "FAIL $rid $mode tune $tune (log logs/tune_${rid}.log)"
