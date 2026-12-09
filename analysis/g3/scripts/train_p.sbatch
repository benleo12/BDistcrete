#!/bin/bash
#SBATCH -p h200preq
#SBATCH --gres=gpu:h200:1
#SBATCH -c 12
#SBATCH --mem=400G
#SBATCH -t 1-00:00:00
#SBATCH -J lmx_pythia
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/logs/train_%x_%j.out
# PYTHIA workstream (lmx_runs/pythia/REPORT.md): train one network with the recipe of Table 1 (train_p2.sbatch:
# four bootstrap members, a fifth of each run held out, K 48, SiLU, emb scale auto, lr 1e-3 cosine, checkpoints
# every 6000 steps, selection on the stop split, photon-free observables BEAM_PHOTONS=remove as in lmx_runs/arch),
# then score it at kappa = 1 on the standard test (report halves of the original held-out runs) and the
# fresh-only strict test (held-out runs of k1..k4 only, 320k events, the scorer reports on a random half).
#   MODE=g3  three-generator mixture (Sherpa, Herwig, Pythia; 26 parameters; head geometric3; run/data_g3_nb)
#   MODE=p   Pythia alone (stage P, 8 parameters, factorized head; data/data_p_nb)
#   MODE=g2  two-generator control (Sherpa, Herwig; 17 parameters; head geometric; the 720 + 48 runs of
#            maxent_code/data_stagePURE17_v3_nb), the configuration of lmx_runs/arch FAC324s0; also scored on the
#            pooled 400k strict set (h400) that arch FAC324s0 reports on
#   sbatch --export=ALL,NAME=G3S9s0,MODE=g3,SEED=0,STEPS=324000 train_p.sbatch
# SCORE_ONLY=1 (submitted afterok the training and the fresh-only build) scores what the training job could not.
# MODEL_FROM=<trunk.pt> with SCORE_ONLY=1 scores a model trained elsewhere (read only), e.g. arch FAC324s0.
# ONLY_TESTS restricts the tests scored (std, strict, h400).
# Code: run/r2_ladder.py and run/stage_mixture.py are copies of lmx_runs/maxent_code's (geometric3 head and stage P
# added); every other module is a link. Requeue: preemption requeues the job (--requeue); 15 min before the
# 1-day limit the job requeues itself; either way it continues from its last checkpoint (LADDER_RESUME) and
# skips finished steps (a trained model, a written score). /dev/shm cleanup touches only this job's own directories.
set -uo pipefail
P=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia; W=$P/run; cd $W || exit 2
S=/cm/shared/apps/slurm/current/bin
: "${NAME:?}" "${MODE:?}" "${SEED:?}" "${STEPS:?}"
clean_env() { unset $(compgen -e | grep -E '^(LADDER_|DM_|ARCH_)|^STAGE._(DATA|CSV)$|^STAGED_OUT$'); }
clean_env
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12} BEAM_PHOTONS=remove LADDER_FAST_HIST=1
export CUDA_CACHE_PATH=$W/cuda-cache; mkdir -p $CUDA_CACHE_PATH output/models
JOB=${SLURM_JOB_ID:-x}
PID=
# memory maps in /dev/shm: only the directories this job made (their names end in its job id) are ever removed
MYDIRS=()
cleanup() { local d; for d in "${MYDIRS[@]}"; do rm -rf "$d"; done; }
on_usr1() {
  echo "=== $(date): 15 min to the time limit, requeue to continue from the last checkpoint"
  [ -n "$PID" ] && kill "$PID" 2>/dev/null; sleep 10
  cleanup; $S/scontrol requeue "$JOB"; exit 0
}
trap on_usr1 USR1
trap 'echo "=== $(date): SIGTERM (preemption or cancel)"; [ -n "$PID" ] && kill "$PID" 2>/dev/null; sleep 5; cleanup; exit 143' TERM
trap cleanup EXIT
run_py() { "$PY" -B -u "$@" & PID=$!; wait $PID; local rc=$?; PID=; return $rc; }
$PY -B -c 'import torch, sys; ok = torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name(0) if ok else "none"); sys.exit(0 if ok else 3)' \
  || { echo "GPU CHECK FAILED on $(hostname -s)"; exit 3; }
common() {
  export LADDER_ENS=4 LADDER_K=48 LADDER_STEPS=$STEPS LADDER_SEED_OFFSET=$((SEED*1000)) LADDER_CKPT_EVERY=6000
  export LADDER_ACT=silu LADDER_EMB_SCALE=auto LADDER_LR=1e-3 LADDER_LOWMEM=1 LADDER_MMAP=1 LADDER_GPU_FETCH=1
  export LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1 LADDER_DEAD=report LADDER_REVIVE=1
  # REF_TOTAL (default 1150000, the recipe): reference events over all training runs (stage_mixture DM_REF_TOTAL),
  # used in training and scoring; 1725000 gives each of three generators the 575k reference events it has at G = 2
  [ "$MODE" != p ] && export DM_REF_TOTAL=${REF_TOTAL:-1150000}
  if [ "$MODE" = g3 ]; then
    export LADDER_HEAD_KIND=geometric3 LADDER_TARGET_PURE=1 LADDER_EMB_STORE=a
  elif [ "$MODE" = g2 ]; then
    export LADDER_HEAD_KIND=geometric LADDER_TARGET_PURE=1 LADDER_EMB_STORE=a
  else
    export LADDER_HEAD_KIND=cond LADDER_STAGES=P STAGEP_CSV=stageP_design.csv
  fi
}
TESTS="std strict"
case "$MODE" in
  g3) MODEL=output/models/MIX${NAME}_trunk.pt; STD=data_g3_nb; STRICT=data_g3_f320_nb; READY=$STRICT/meta.json ;;
  g2) MODEL=output/models/MIX${NAME}_trunk.pt; STD=data_v3_nb; STRICT=data_v3_f320_nb; READY=$STRICT/BUILD_CHECK.json
      TESTS="std strict h400" ;;
  p)  MODEL=output/models/P_${NAME}_trunk.pt; STD=data_p_nb; STRICT=data_p_f320_nb; READY=$STRICT/BUILD_CHECK.json ;;
  *)  echo "unknown MODE $MODE"; exit 2 ;;
esac
TESTS=${ONLY_TESTS:-$TESTS}      # e.g. ONLY_TESTS=strict
if [ -n "${MODEL_FROM:-}" ]; then
  [ "${SCORE_ONLY:-}" = 1 ] && [ -f "$MODEL_FROM" ] || { echo "MODEL_FROM needs SCORE_ONLY=1 and an existing model ($MODEL_FROM)"; exit 2; }
  MODEL=$MODEL_FROM; touch output/models/$NAME.trained
fi
echo "=== PYTHIA $NAME mode $MODE seed $SEED steps $STEPS on $(hostname) job $JOB restart ${SLURM_RESTART_COUNT:-0} $(date)"
if [ -f output/models/$NAME.trained ] && [ -f "$MODEL" ]; then
  echo "=== $NAME already trained"
elif [ "${SCORE_ONLY:-}" = 1 ]; then
  echo "SCORE_ONLY: $NAME is not trained"; exit 3
else
  clean_env; common
  export LADDER_RESUME=output/models/${NAME}_resume.pt LADDER_MMAP_DIR=/dev/shm/bassi_mmap_lmxpythia_${NAME}_$JOB
  MYDIRS+=("$LADDER_MMAP_DIR"); rm -rf "$LADDER_MMAP_DIR"
  if [ "$MODE" != p ]; then
    export DM_DATA=$STD DM_TAG=MIX$NAME STAGED_OUT=output/train_$NAME.json
    DM_DRYRUN=1 "$PY" -B -u stage_mixture.py || { echo "DRYRUN FAILED $NAME"; exit 2; }
    run_py stage_mixture.py || { echo "TRAIN FAILED $NAME"; exit 3; }
  else
    export STAGEP_DATA=$STD LADDER_SUFFIX=_$NAME LADDER_OUT=output/train_$NAME.json
    run_py r2_ladder.py || { echo "TRAIN FAILED $NAME"; exit 3; }
  fi
  rm -rf "$LADDER_MMAP_DIR"
  [ -f "$MODEL" ] || { echo "TRAIN FAILED $NAME: no $MODEL"; exit 3; }
  touch output/models/$NAME.trained; rm -f "$LADDER_RESUME"
  echo "=== $NAME trained $(date)"
fi
for TEST in $TESTS; do
  OUT=output/score_${NAME}_$TEST.json
  [ -s "$OUT" ] && { echo "=== $OUT exists"; continue; }
  DATA=$STD; [ $TEST = strict ] && DATA=$STRICT; [ $TEST = h400 ] && DATA=data_v3_h400_nb
  if [ $TEST = strict ] && [ ! -f "$READY" ]; then echo "=== STRICT DATA NOT READY ($READY): score_p.sbatch scores it later"; continue; fi
  clean_env; common
  export LADDER_SCORE_FROM=$MODEL LADDER_SCORE_T=1.0 LADDER_SCORE_LIGHT=1 LADDER_TRAINED_RESULT=
  export LADDER_MMAP_DIR=/dev/shm/bassi_mmap_lmxpythia_sc${NAME}${TEST}_$JOB; MYDIRS+=("$LADDER_MMAP_DIR"); rm -rf "$LADDER_MMAP_DIR"
  echo "=== score $NAME $TEST on $DATA ($(readlink -f $DATA)) $(date)"
  if [ "$MODE" != p ]; then
    export DM_DATA=$DATA DM_TAG=MIXsc${NAME}$TEST STAGED_OUT=$OUT.tmp
    run_py stage_mixture.py || { echo "SCORE FAILED $NAME $TEST"; exit 3; }
  else
    export STAGEP_DATA=$DATA LADDER_SUFFIX=_sc${NAME}$TEST LADDER_OUT=$OUT.tmp
    run_py r2_ladder.py || { echo "SCORE FAILED $NAME $TEST"; exit 3; }
  fi
  mv "$OUT.tmp" "$OUT"; rm -rf "$LADDER_MMAP_DIR"
done
echo "PYTHIA $NAME DONE $(date)"
