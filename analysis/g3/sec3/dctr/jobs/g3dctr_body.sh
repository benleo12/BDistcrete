#!/bin/bash
# g3sec3/dctr: the body of jobs/train_g3dctr.sbatch, which only execs this file, so that a requeued job runs the
# current version (Slurm keeps the batch script of a job as it was at submission).
# Conventional DCTR and late fusion on the three-generator mixture, and conventional DCTR for Stage P, on the recipes
# of the factorized networks they are compared with, then scored at kappa = 1 on the standard test and the
# fresh-only strict test (1.6e5 comparison events per point), with the per-run controls.
#   MODE=g3cat   concat_geometric3 (labelled DCTR, three generators): data_g3_nb, REF_TOTAL 1725000, as G3X9
#   MODE=g3late  concat_late_geometric3 (late fusion, three generators): same
#   MODE=g3fac   geometric3 (the factorized head of G3X9): for the timing of a training step and of a closure check
#   MODE=pcat    concat on stage P (Pythia alone): data_p_nb, as PS9 (train_p.sbatch MODE=p)
#   sbatch --export=ALL,NAME=G3CAT9s0,MODE=g3cat,SEED=0,STEPS=648000 train_g3dctr.sbatch
# Recipe (train_p.sbatch common()): 4 bootstrap members, fit fraction 0.2, K 48, SiLU, emb scale auto, lr 1e-3 cosine,
# checkpoints every 6000 steps, selection |stop width - 1|, photon-free observables, seed offset 1000 x SEED; ARCH_TIME=1
# logs the time per member step and per closure check; ARCH_NO_REF=1 (the reference bundle of these draws exists as
# pythia/run/output/models/MIXG3X9s*_ref.npz). Requeue (preemption, or 15 min before the 1-day limit) continues from
# the resume file (written every 2000 member steps and on SIGTERM).
# Memory map: the map cache /local1/$USER/lmx_g3_maps/<key> (MAPCACHE.md), else node-local disk
# (/local1/$USER/$SLURM_JOB_ID, removed by the node epilog when the job ends) when it has
# MAPGB free, else /dev/shm (memory; the epilog does not touch it). A map lost under a running python (a full disk, or
# its files gone: SIGBUS, ENOSPC, a missing map file) requeues the job instead of failing it, at most 6 times per NAME
# (output/models/NAME.maplost). Maps of our own jobs left in /dev/shm by a job killed before its cleanup (and no
# longer in squeue) are removed at
# the start of the next job on the node.
# A fresh training first runs jobs/smoke_one.sh for its head on the job's GPU (300 steps, export, reload, score; the
# report width at T = 1 must equal the scoring) and stops with exit 4 if it fails; NO_SMOKE=1 skips it.
set -uo pipefail
D=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr; W=$D/work; cd $W || exit 2
S=/cm/shared/apps/slurm/current/bin
: "${NAME:?}" "${MODE:?}" "${SEED:?}" "${STEPS:?}"
clean_env() { unset $(compgen -e | grep -E "^(LADDER_|DM_|ARCH_)|^STAGE._(DATA|CSV)$|^STAGED_OUT$"); }
clean_env
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export PYTHONPATH=$W PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12} BEAM_PHOTONS=remove LADDER_FAST_HIST=1
# PYTHONPATH: python resolves the linked scripts (work/*.py -> code/) and puts code/ first on its path, so the modules
# of work/ (score_obs.py and the other links to maxent_code) are found only through PYTHONPATH
export CUDA_CACHE_PATH=$W/cuda-cache; mkdir -p $CUDA_CACHE_PATH output/models logs
JOB=${SLURM_JOB_ID:-x}; PID=; MYDIRS=()
LOG=$D/logs/${SLURM_JOB_NAME:-lmx_g3_dctr}_$JOB.out; L0=$(wc -l < "$LOG" 2>/dev/null || echo 0)
cleanup() { local d; for d in "${MYDIRS[@]}"; do rm -rf "$d"; done; }
# SIGTERM to the training writes its resume file at the next step and exits (r2_ladder, LADDER_RESUME); wait for it,
# within Slurm's 30 s grace time on preemption, before removing the memory map
stop_py() { local i; [ -n "$PID" ] || return 0; kill -TERM "$PID" 2>/dev/null
  for i in $(seq 1 ${1:-24}); do kill -0 "$PID" 2>/dev/null || return 0; sleep 1; done; }
on_usr1() { echo "=== $(date): 15 min to the time limit, requeue"; stop_py 60; cleanup; $S/scontrol requeue "$JOB"; exit 0; }
trap on_usr1 USR1
trap "echo \"=== \$(date): SIGTERM\"; stop_py 24; cleanup; exit 143" TERM
trap cleanup EXIT
run_py() { "$PY" -B -u "$@" & PID=$!; wait $PID; local rc=$?; PID=; return $rc; }

# ---- memory maps ------------------------------------------------------------------------------------------------
# MAPGB: 150 GB for the mixture map of about 130 GB, 60 for stage P (about 45 GB)
MAPGB=150; [ "${MODE:-}" = pcat ] && MAPGB=60
LOC=/local1/${SLURM_JOB_USER:-$USER}/$JOB
free_gb() { df -P -BG "$1" 2>/dev/null | awk 'NR==2{gsub("G","",$4); print $4}'; }
mapdir() {
  local F; F=$(free_gb "$LOC")
  if [ -d "$LOC" ] && [ -w "$LOC" ] && [ "${F:-0}" -ge $MAPGB ]; then echo "$LOC/mmap_$1"
  else echo "/dev/shm/bassi_mmap_g3dctr_$1_$JOB"; fi
}
mapnote() { echo "=== memory map $1 (/local1 free $(free_gb "$LOC")G, /dev/shm free $(free_gb /dev/shm)G, need ${MAPGB}G)"; }
# our per-job maps in /dev/shm (bassi_mmap_g3dctr_<name>_<job>[_train|_score], ours by owner and name) whose job is
# no longer in squeue at all: a job killed before its cleanup leaves them, and /dev/shm is the node's memory. Nothing
# else in /dev/shm is touched (the user's other jobs on these nodes use it), and nothing at all unless squeue answers
# and lists this job.
_all=$($S/squeue -h -u "${SLURM_JOB_USER:-$USER}" -o %A 2>/dev/null) && echo "$_all" | grep -qx "$JOB" && {
  for x in /dev/shm/bassi_mmap_g3dctr_*; do
    [ -e "$x" ] && [ -O "$x" ] || continue
    j=$(echo "$x" | sed -nE 's/^\/dev\/shm\/bassi_mmap_g3dctr_.+_([0-9]+)(_train|_score)?$/\1/p'); [ -n "$j" ] || continue
    echo "$_all" | grep -qx "$j" || { echo "=== removing $x (job $j is no longer in squeue)"; rm -rf "$x"; }
  done; }
# the map cache (r2_ladder.py MapCache, lmx_runs/g3sec3/MAPCACHE.md): the staged training runs, kept per node under
# /local1/$USER/lmx_g3_maps/<key> across jobs and restarts; MAP_CACHE_ROOT= (empty) turns it off. Needs MAPGB + 20 GB
# free and at most MAP_CACHE_CAP_GB in the root, else the per-job map as before.
MAP_CACHE_ROOT=${MAP_CACHE_ROOT-/local1/${SLURM_JOB_USER:-$USER}/lmx_g3_maps}
# a map lost under a running python is not a fault of the run: requeue (the job continues from its resume file, on
# whatever disk is free then). step_mark before each python step; map_lost EXITCODE MAPDIR [written]: the log lines
# of the step show a full disk, a bus error or a missing file of MAPDIR, or (written: a training, whose staging
# writes the map) the map is gone after the step logged its staging
step_mark() { L1=$(wc -l < "$LOG" 2>/dev/null || echo 0); }; L1=$L0
since_step() { tail -n +$((L1 + 1)) "$LOG" 2>/dev/null; }
map_lost() {
  local rc=$1 d=$2 w=${3:-} m
  [ "$rc" -eq 135 ] && return 0                                       # SIGBUS: a mapped page whose file is gone
  since_step | grep -qE "No space left on device|Disk quota exceeded|Bus error" && return 0
  # where the step's map is: the last "memory map in DIR" python logged (the cache, its build, or LADDER_MMAP_DIR)
  m=$(since_step | sed -nE 's/^\[[^]]*\] memory map in (.*)$/\1/p' | tail -1); [ -n "$m" ] && d=$m
  since_step | grep -F "$d" | grep -qE "No such file or directory|FileNotFoundError" && return 0
  [ "$w" = written ] && since_step | grep -qE "staged [0-9]+ runs" && [ ! -d "$d" ] && return 0
  return 1
}
requeue_lost() {
  local f=output/models/${NAME}.maplost n
  n=$(( $(cat "$f" 2>/dev/null || echo 0) + 1 ))
  [ $n -gt 6 ] && { echo "=== memory map lost 6 times already: not requeued"; return 1; }
  echo $n > "$f"
  echo "=== $(date): memory map lost under the $2 (exit $1) on $(hostname -s): requeue, $n of 6"
  cleanup; $S/scontrol requeue "$JOB"; exit 0
}

$PY -B -c "import torch, sys; ok = torch.cuda.is_available(); print(\"GPU:\", torch.cuda.get_device_name(0) if ok else \"none\"); sys.exit(0 if ok else 3)" \
  || { echo "GPU CHECK FAILED on $(hostname -s)"; exit 3; }
common() {
  export LADDER_ENS=${ENS:-4} LADDER_K=48 LADDER_STEPS=$STEPS LADDER_SEED_OFFSET=$((SEED*1000)) LADDER_CKPT_EVERY=6000
  export LADDER_ACT=silu LADDER_EMB_SCALE=auto LADDER_LR=1e-3 LADDER_LOWMEM=1 LADDER_MMAP=1 LADDER_GPU_FETCH=1
  export LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1 LADDER_DEAD=report LADDER_REVIVE=1 ARCH_TIME=1 ARCH_NO_REF=1
  # preemption (h200preq): resume written every 2000 steps of a member and on SIGTERM; staging 8 runs at a time
  export LADDER_RESUME_EVERY=${RESUME_EVERY:-2000} LADDER_STAGE_THREADS=${STAGE_THREADS:-8}
  # the map cache of the training runs: a training reuses or builds it; a scoring (std or strict) reads the reference
  # rows from it when its training-run files are those of the training's data directory $STD, never building it
  [ -n "$MAP_CACHE_ROOT" ] && export LADDER_MAP_CACHE=$MAP_CACHE_ROOT LADDER_MAP_CACHE_NEED_GB=$MAPGB \
    LADDER_MAP_CACHE_CAP_GB=${MAP_CACHE_CAP_GB:-300} LADDER_MAP_CACHE_DATA=$(readlink -f "$STD")
  case "$MODE" in
    g3cat)  export LADDER_HEAD_KIND=concat_geometric3 ;;
    g3late) export LADDER_HEAD_KIND=concat_late_geometric3 ;;
    g3fac)  export LADDER_HEAD_KIND=geometric3 ;;
    pcat)   export LADDER_HEAD_KIND=concat LADDER_STAGES=P STAGEP_CSV=stageP_design.csv ;;
  esac
  [ "$MODE" != pcat ] && export DM_REF_TOTAL=${REF_TOTAL:-1725000} LADDER_TARGET_PURE=1 LADDER_EMB_STORE=a
  # stage P only: NREF_TOTAL reference events over the 360 training runs, in training and scoring (the reference-size
  # test: 574920 = 1597 per run, as in the mixture, against 12000 per run in PS9)
  [ "$MODE" = pcat ] && [ -n "${NREF_TOTAL:-}" ] && export LADDER_NREF_TOTAL=$NREF_TOTAL
  return 0
}
case "$MODE" in
  g3cat|g3late|g3fac) STD=${STD_DATA:-data_g3_nb}; STRICT=${STRICT_DATA:-data_g3_f320_nb}
                      MODEL=output/models/MIX${NAME}_$([ $MODE = g3fac ] && echo trunk || echo concat).pt ;;
  pcat) STD=${STD_DATA:-data_p_nb}; STRICT=${STRICT_DATA:-data_p_f320_nb}; MODEL=output/models/P_${NAME}_concat.pt ;;
  *) echo "unknown MODE $MODE"; exit 2 ;;
esac
TESTS=${ONLY_TESTS:-std strict}; [ "$TESTS" = skip ] && TESTS=      # skip: training only (the timing run G3FACT)
echo "=== G3DCTR $NAME mode $MODE seed $SEED steps $STEPS on $(hostname) job $JOB restart ${SLURM_RESTART_COUNT:-0} $(date)"
if [ -f output/models/$NAME.trained ] && [ -f "$MODEL" ]; then
  echo "=== $NAME already trained"
elif [ "${SCORE_ONLY:-}" = 1 ]; then
  echo "SCORE_ONLY: $NAME is not trained"; exit 3
else
  if [ ! -f output/models/${NAME}_resume.pt ] && [ "${NO_SMOKE:-}" != 1 ]; then
    SM=$(mapdir smoke$NAME); MYDIRS+=("${SM}_train" "${SM}_score"); echo "=== smoke test of $MODE (smoke_one.sh) $(date)"; mapnote "$SM"
    step_mark; bash $D/jobs/smoke_one.sh $MODE _$NAME "$SM"; rc=$?
    if [ $rc -ne 0 ]; then map_lost $rc "$SM" && requeue_lost $rc "smoke test"; echo "SMOKE FAILED $NAME"; exit 4; fi
  fi
  clean_env; common
  export LADDER_RESUME=output/models/${NAME}_resume.pt LADDER_MMAP_DIR=$(mapdir $NAME)
  MYDIRS+=("$LADDER_MMAP_DIR"); rm -rf "$LADDER_MMAP_DIR"; mapnote "$LADDER_MMAP_DIR"
  nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 120 \
    >> logs/gpu_${NAME}_$JOB.csv 2>/dev/null & GPUMON=$!
  if [ "$MODE" != pcat ]; then
    export DM_DATA=$STD DM_TAG=MIX$NAME STAGED_OUT=output/train_$NAME.json
    DM_DRYRUN=1 "$PY" -B -u stage_mixture.py || { echo "DRYRUN FAILED $NAME"; exit 2; }
    step_mark; run_py stage_mixture.py; rc=$?
  else
    export STAGEP_DATA=$STD LADDER_SUFFIX=_$NAME LADDER_OUT=output/train_$NAME.json
    step_mark; run_py r2_ladder.py; rc=$?
  fi
  if [ $rc -ne 0 ]; then
    kill $GPUMON 2>/dev/null; map_lost $rc "$LADDER_MMAP_DIR" written && requeue_lost $rc training
    echo "TRAIN FAILED $NAME (exit $rc)"; exit 3
  fi
  kill $GPUMON 2>/dev/null; rm -rf "$LADDER_MMAP_DIR"
  [ -f "$MODEL" ] || { echo "TRAIN FAILED $NAME: no $MODEL"; exit 3; }
  touch output/models/$NAME.trained; rm -f output/models/${NAME}_resume.pt
  echo "=== $NAME trained $(date)"
fi
for TEST in $TESTS; do
  OUT=output/score_${NAME}_$TEST.json
  [ -s "$OUT" ] && { echo "=== $OUT exists"; continue; }
  DATA=$STD; [ $TEST = strict ] && DATA=$STRICT; [ $TEST = indep ] && DATA=${INDEP_DATA:?}
  clean_env; common
  export LADDER_SCORE_FROM=$MODEL LADDER_SCORE_T=1.0 LADDER_SCORE_LIGHT=1 LADDER_TRAINED_RESULT= ARCH_DUMP_CTRL=output/ctrl_${NAME}_$TEST.json
  export LADDER_MMAP_DIR=$(mapdir sc${NAME}$TEST); MYDIRS+=("$LADDER_MMAP_DIR"); rm -rf "$LADDER_MMAP_DIR"
  echo "=== score $NAME $TEST on $DATA ($(readlink -f $DATA)) $(date)"
  if [ "$MODE" != pcat ]; then
    export DM_DATA=$DATA DM_TAG=MIXsc${NAME}$TEST STAGED_OUT=$OUT.tmp
    step_mark; run_py stage_mixture.py; rc=$?
  else
    export STAGEP_DATA=$DATA LADDER_SUFFIX=_sc${NAME}$TEST LADDER_OUT=$OUT.tmp
    step_mark; run_py r2_ladder.py; rc=$?
  fi
  if [ $rc -ne 0 ]; then map_lost $rc "$LADDER_MMAP_DIR" && requeue_lost $rc "scoring ($TEST)"; echo "SCORE FAILED $NAME $TEST (exit $rc)"; exit 3; fi
  mv "$OUT.tmp" "$OUT"; rm -rf "$LADDER_MMAP_DIR"
done
echo "G3DCTR $NAME DONE $(date)"
