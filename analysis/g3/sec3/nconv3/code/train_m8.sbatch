#!/bin/bash
#SBATCH -p h200preq
#SBATCH --gres=gpu:h200:1
#SBATCH -c 12
#SBATCH --mem=500G
#SBATCH -t 1-00:00:00
#SBATCH -J lmx_g3_ncv
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@900
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3/logs/train_%x_%j.out
# g3sec3/nconv3 (REPORT.md): an eight-member three-generator network with the G3X9 recipe (pythia/scripts/train_p.sbatch
# MODE=g3: geometric3 head, 648k steps, REF_TOTAL 1725000, four -> EIGHT bootstrap members, fit fraction 0.2, K 48, SiLU,
# emb scale auto, lr 1e-3 cosine, checkpoints every 6000, photon-free observables), seed offset SEEDOFF (members are
# seeds SEEDOFF..SEEDOFF+7; SEEDOFF=0 makes members 0-3 the seeds of G3X9s0). Code: nconv3/train/r2_ladder.py and
# stage_mixture.py, byte copies of pythia/run's (md5 ca443d29, 8418cf0e); data and other modules linked read only.
# Memory map on /local1/$USER/$SLURM_JOB_ID (fallback /dev/shm, own dirs only). Then scores the fresh-only strict test.
#   sbatch --export=ALL,NAME=NCV3M8,SEEDOFF=0 train_m8.sbatch
set -uo pipefail
N=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3; W=$N/train; cd $W || exit 2
S=/cm/shared/apps/slurm/current/bin
: "${NAME:?}" "${SEEDOFF:?}"
ENSN=${ENSN:-8}; STEPS=${STEPS:-648000}
clean_env() { unset $(compgen -e | grep -E '^(LADDER_|DM_|ARCH_)|^STAGE._(DATA|CSV)$|^STAGED_OUT$'); }
clean_env
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12} BEAM_PHOTONS=remove LADDER_FAST_HIST=1
export CUDA_CACHE_PATH=$W/cuda-cache
JOB=${SLURM_JOB_ID:-x}; PID=; MYDIRS=()
cleanup() { local d; for d in "${MYDIRS[@]}"; do rm -rf "$d"; done; }
# as g3sec3/dctr/jobs/train_g3dctr.sbatch: SIGTERM to the training writes its resume file at the next step and exits
# (r2_ladder, LADDER_RESUME); wait for it, within Slurm's 30 s grace time on preemption, before removing the memory map
stop_py() { local i; [ -n "$PID" ] || return 0; kill -TERM "$PID" 2>/dev/null
  for i in $(seq 1 ${1:-24}); do kill -0 "$PID" 2>/dev/null || return 0; sleep 1; done; }
on_usr1() { echo "=== $(date): 15 min to the limit, requeue"; stop_py 60; cleanup; $S/scontrol requeue "$JOB"; exit 0; }
trap on_usr1 USR1
trap 'echo "=== $(date): SIGTERM"; stop_py 24; cleanup; exit 143' TERM
trap cleanup EXIT
run_py() { "$PY" -B -u "$@" & PID=$!; wait $PID; local rc=$?; PID=; return $rc; }
mapdir() {
  local L=/local1/${SLURM_JOB_USER:-$USER}/${SLURM_JOB_ID:-x} FREE
  FREE=$(df -P -BG "$L" 2>/dev/null | awk 'NR==2{gsub("G","",$4); print $4}')
  if [ -d "$L" ] && [ -w "$L" ] && [ "${FREE:-0}" -ge 150 ]; then echo "$L/mmap_$1"; return; fi
  echo "/dev/shm/bassi_mmap_g3ncv_$1_${SLURM_JOB_ID:-x}"
}
$PY -B -c 'import torch, sys; ok = torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name(0) if ok else "none"); sys.exit(0 if ok else 3)' \
  || { echo "GPU CHECK FAILED on $(hostname -s)"; exit 3; }
common() {
  export LADDER_ENS=$ENSN LADDER_K=48 LADDER_STEPS=$STEPS LADDER_SEED_OFFSET=$SEEDOFF LADDER_CKPT_EVERY=6000
  export LADDER_ACT=silu LADDER_EMB_SCALE=auto LADDER_LR=1e-3 LADDER_LOWMEM=1 LADDER_MMAP=1 LADDER_GPU_FETCH=1
  export LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1 LADDER_DEAD=report LADDER_REVIVE=1
  export DM_REF_TOTAL=1725000 LADDER_HEAD_KIND=geometric3 LADDER_TARGET_PURE=1 LADDER_EMB_STORE=a
  # preemption (h200preq), the g3sec3/dctr patch of r2_ladder.py: resume written every 2000 steps of a member and on
  # SIGTERM, each member continuing from its own step; staging 8 runs at a time (same result as serial)
  export LADDER_RESUME_EVERY=2000 LADDER_STAGE_THREADS=8
  # SNAPSHOT_STEPS=<steps,...>: the member weights at those checkpoints also go to output/models/MIX${NAME}_step<n>.pt
  [ -n "${SNAPSHOT_STEPS:-}" ] && export LADDER_SNAPSHOT_STEPS=$SNAPSHOT_STEPS
  # the map cache of g3sec3/MAPCACHE.md (r2_ladder MapCache): the staged training runs on /local1/$USER/lmx_g3_maps/<key>,
  # the key of G3CAT/G3LATE (162cafd9... for data_g3_nb, checked with code/mapkey.py), so the map is shared; 150 GB, the
  # root at most 300 GB, else the per-job map as before (cn113's /local1 is too small). Never on /dev/shm. Scorings
  # (LADDER_SCORE_LIGHT) do not use it. MAP_CACHE_ROOT= (empty) turns it off.
  [ -n "$MAP_CACHE_ROOT" ] && export LADDER_MAP_CACHE=$MAP_CACHE_ROOT LADDER_MAP_CACHE_NEED_GB=150 LADDER_MAP_CACHE_CAP_GB=300
  return 0
}
MAP_CACHE_ROOT=${MAP_CACHE_ROOT-/local1/${SLURM_JOB_USER:-$USER}/lmx_g3_maps}
# our per-job maps in /dev/shm (bassi_mmap_g3ncv_<name>_<job>) whose job is no longer in squeue: a job killed before its
# cleanup leaves them. Nothing else in /dev/shm is touched, and nothing at all unless squeue answers and lists this job.
_all=$($S/squeue -h -u "${SLURM_JOB_USER:-$USER}" -o %A 2>/dev/null) && echo "$_all" | grep -qx "$JOB" && {
  for x in /dev/shm/bassi_mmap_g3ncv_*; do
    [ -e "$x" ] && [ -O "$x" ] || continue
    j=${x##*_}
    echo "$_all" | grep -qx "$j" || { echo "=== removing $x (job $j is no longer in squeue)"; rm -rf "$x"; }
  done
}
MODEL=output/models/MIX${NAME}_trunk.pt
echo "=== NCONV3 $NAME ens $ENSN seedoff $SEEDOFF steps $STEPS on $(hostname) job $JOB restart ${SLURM_RESTART_COUNT:-0} $(date)"
if [ -f output/models/$NAME.trained ] && [ -f "$MODEL" ]; then
  echo "=== $NAME already trained"
else
  clean_env; common
  export LADDER_RESUME=output/models/${NAME}_resume.pt LADDER_MMAP_DIR=$(mapdir $NAME)
  MYDIRS+=("$LADDER_MMAP_DIR"); rm -rf "$LADDER_MMAP_DIR"; echo "=== map $LADDER_MMAP_DIR"
  export DM_DATA=data_g3_nb DM_TAG=MIX$NAME STAGED_OUT=output/train_$NAME.json
  DM_DRYRUN=1 "$PY" -B -u stage_mixture.py || { echo "DRYRUN FAILED $NAME"; exit 2; }
  run_py stage_mixture.py || { echo "TRAIN FAILED $NAME"; exit 3; }
  rm -rf "$LADDER_MMAP_DIR"
  [ -f "$MODEL" ] || { echo "TRAIN FAILED $NAME: no $MODEL"; exit 3; }
  touch output/models/$NAME.trained; rm -f "$LADDER_RESUME"
  echo "=== $NAME trained $(date)"
fi
for TEST in ${ONLY_TESTS-strict}; do
  OUT=output/score_${NAME}_$TEST.json
  [ -s "$OUT" ] && { echo "=== $OUT exists"; continue; }
  DATA=data_g3_nb; [ $TEST = strict ] && DATA=data_g3_f320_nb
  clean_env; common
  export LADDER_SCORE_FROM=$MODEL LADDER_SCORE_T=1.0 LADDER_SCORE_LIGHT=1 LADDER_TRAINED_RESULT=
  export LADDER_MMAP_DIR=$(mapdir sc$NAME$TEST); MYDIRS+=("$LADDER_MMAP_DIR"); rm -rf "$LADDER_MMAP_DIR"
  export DM_DATA=$DATA DM_TAG=MIXsc${NAME}$TEST STAGED_OUT=$OUT.tmp
  echo "=== score $NAME $TEST on $DATA $(date)"
  run_py stage_mixture.py || { echo "SCORE FAILED $NAME $TEST"; exit 3; }
  mv "$OUT.tmp" "$OUT"; rm -rf "$LADDER_MMAP_DIR"
done
echo "NCONV3 $NAME DONE $(date)"
