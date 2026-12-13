#!/bin/bash
# COPY for lmx_runs/g3sec3/indep (outputs in gen/k<k>, gen_nb/k<k>, logs, locks there). One Pythia run inside the EL9 container with CVMFS mounted (called by gen_batch_p.sbatch).
#   gen_one_p.sh <rid> <k> <8 parameters> <events>
# k = 0: the run itself (seed rid) into data_p; k = 1..4: the held-out extension k (seed rid + k*10^6,
# the convention of gen/data_ext) into data_p_ext/k<k>. Skips a run whose files already exist.
P=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia; G=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indep
rid=$1; k=$2; shift 2
seed=$(( rid + k*1000000 ))
if [ "$k" = 0 ]; then D=$G/gen/k$k; DN=$G/gen_nb/k$k; else D=$G/gen/k$k; DN=$G/gen_nb/k$k; fi
ev=${9:?events}
# complete and verified: npz, photon-free shapes with one row per event, and the link, which is written last
done_ok() { [ -s "$D/particles_full_${rid}.npz" ] && [ -f "$DN/shapes_run_${rid}.csv" ] && [ -L "$DN/particles_full_${rid}.npz" ] \
            && [ "$(wc -l < "$DN/shapes_run_${rid}.csv")" = "$((ev + 1))" ]; }
done_ok && { echo "skip $rid k$k"; exit 0; }
# one writer per run across jobs (a preq and an h200preq copy of the same task list): a lock directory owned by
# a job that is still in the queue (LMX_LIVE, from squeue when the batch job started) means busy; otherwise stale
L=$G/locks/${rid}_k$k; mkdir -p $G/locks
if ! mkdir "$L" 2>/dev/null; then
  o=$(cat "$L/owner" 2>/dev/null)
  case " ${LMX_LIVE:-} " in *" $o "*) [ "$o" != "${LMX_JOB:-}" ] && { echo "busy $rid k$k (job $o)"; exit 0; } ;; esac
  rm -rf "$L"; mkdir "$L" 2>/dev/null || { echo "busy $rid k$k (lock taken)"; exit 0; }
fi
echo "${LMX_JOB:-x}" > "$L/owner"; trap 'rm -rf "$L"' EXIT
done_ok && { echo "skip $rid k$k"; exit 0; }
t0=$(date +%s); B=${GEN_LOCAL:?}/s$seed; mkdir -p "$B"
if GEN_SEED=$seed STAGEP_BASE=$B STAGEP_DATA=$D STAGEP_DATA_NB=$DN bash "$P/scripts/gen_stageP.sh" $rid "$@" > "$G/logs/run_${rid}_k$k.log" 2>&1; then
  echo "ok $rid k$k $(( $(date +%s) - t0 ))s"; rm -rf "$B"
else
  echo "FAIL $rid k$k (log $G/logs/run_${rid}_k$k.log)"
  for f in "$B"/runs/*/*.log; do [ -f "$f" ] && cp "$f" "$G/logs/run_${rid}_k${k}_$(basename $f)"; done
  rm -f "$D/particles_full_${rid}.npz" "$DN/shapes_run_${rid}.csv" "$DN/particles_full_${rid}.npz"
  rm -rf "$B"; exit 1
fi
