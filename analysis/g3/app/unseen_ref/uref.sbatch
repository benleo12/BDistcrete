#!/bin/bash
#SBATCH -J lmx_uref
#SBATCH -p h200preq
#SBATCH --gres=gpu:h200:1
#SBATCH -c 12
#SBATCH --mem=180G
#SBATCH -t 0:45:00
#SBATCH --signal=B:USR1@60
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/unseen_ref/logs/%x_%A_%a.out
# Closure on seen and unseen reference events (make_uref.py). One array element = one line of tasks.txt:
#   GROUP MODE PER_RUN SUB NREF_TOTAL name:kind:model:store [name:kind:model:store ...]
# Finished points are kept (out/), so a requeued task continues, and a GPU and a CPU task can share a line. CPU:
#   sbatch -p preq,amdpreq --gres=none -c 40 --mem=120G --exclusive --export=ALL,UREF_REV=1 --array=0-1 uref.sbatch
set -uo pipefail
U=/mnt/beegfs/bassi/reweighting/lmx_runs/unseen_ref; W=$U/work; cd $W || exit 2
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
read -r GROUP MODE PER SUB NTOT SPECS <<< "$(grep -v '^#' $U/tasks.txt | sed -n "$(( ${SLURM_ARRAY_TASK_ID:-0} + 1 ))p")"
: "${GROUP:?}" "${SPECS:?}"
[ -f $U/out/$GROUP.done ] && { echo "$GROUP done"; exit 0; }
unset $(compgen -e | grep -E '^(LADDER_|DM_|ARCH_|INDEP_|UREF_[CMOPSG])|^STAGE._(DATA|CSV)$|^STAGED_OUT$')
export PYTHONPATH=$W PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12} BEAM_PHOTONS=remove LADDER_FAST_HIST=1
export CUDA_CACHE_PATH=/dev/shm/bassi_uref_cuda_${SLURM_JOB_ID:-x}; trap 'rm -rf $CUDA_CACHE_PATH' EXIT
export LADDER_ENS=4 LADDER_K=48 LADDER_STEPS=648000 LADDER_SEED_OFFSET=0 LADDER_CKPT_EVERY=6000
export LADDER_ACT=silu LADDER_EMB_SCALE=auto LADDER_LR=1e-3 LADDER_LOWMEM=1 LADDER_MMAP=1 LADDER_GPU_FETCH=1
export LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1 LADDER_DEAD=report LADDER_REVIVE=1 LADDER_STAGE_THREADS=${SLURM_CPUS_PER_TASK:-12}
export LADDER_SCORE_T=1.0 LADDER_SCORE_LIGHT=1 LADDER_TRAINED_RESULT= LADDER_MMAP_DIR=/dev/shm/bassi_uref_none
rmdir /local1/bassi/lmx_uref_cache/data_* /local1/bassi/lmx_uref_cache 2>/dev/null   # empty folders of an earlier version
PID=
again() { echo "=== $(date): time limit near, requeue"; [ -n "$PID" ] && kill $PID 2>/dev/null; /cm/shared/apps/slurm/current/bin/scontrol requeue ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}; exit 0; }
trap again USR1
export UREF_REVERSE=${UREF_REV:-0}
[ "$GROUP" = mixA -o "$GROUP" = mixB ] && export UREF_CACHE=$U/scratch      # stage P stages in two minutes
case $GROUP in *subs) export UREF_SUBS=1; OUT=$U/out_subs ;; *) OUT=$U/out ;; esac     # the scatter with the draw
export UREF_GROUP=$GROUP UREF_OUT=$OUT UREF_PER_RUN=$PER UREF_SUB=$SUB
UREF_MODELS='['; FIRST=
for s in $SPECS; do IFS=: read -r n k m e <<< "$s"; [ -f "$m" ] || { echo "no $m"; exit 2; }
  [ -z "$FIRST" ] && { FIRST=$m; export LADDER_HEAD_KIND=$k LADDER_EMB_STORE=$e; } || UREF_MODELS+=','
  UREF_MODELS+="[\"$n\",\"$k\",\"$m\",\"$e\"]"; done
export UREF_MODELS+=']' LADDER_SCORE_FROM=$FIRST
nvidia-smi -L 2>/dev/null | head -1
echo "=== $GROUP on $(hostname) $(date) restart ${SLURM_RESTART_COUNT:-0}"
if [ "$MODE" = mix2 ]; then      # the two-generator networks of lmx_runs/arch/unseen, its test set and first its draw
  export DM_REF_TOTAL=1150000 LADDER_TARGET_PURE=1 DM_DATA=/mnt/beegfs/bassi/reweighting/lmx_runs/oos/data/v3_f320_nb DM_TAG=MIXuref$GROUP STAGED_OUT=$U/out/unused.json UREF_OLD_DRAW=1
  "$PY" -B -u stage_mixture.py & PID=$!; wait $PID; rc=$?
elif [ "$MODE" = mix ]; then
  export DM_REF_TOTAL=1725000 LADDER_TARGET_PURE=1 DM_DATA=data_g3_f320_nb DM_TAG=MIXuref$GROUP STAGED_OUT=$U/out/unused.json
  "$PY" -B -u stage_mixture.py & PID=$!; wait $PID; rc=$?
else
  export LADDER_STAGES=P STAGEP_CSV=stageP_design.csv STAGEP_DATA=data_p_f320_nb LADDER_SUFFIX=_uref$GROUP LADDER_OUT=$U/out/unused.json
  [ "$NTOT" != 0 ] && export LADDER_NREF_TOTAL=$NTOT
  "$PY" -B -u r2_ladder.py & PID=$!; wait $PID; rc=$?
fi
[ $rc -eq 0 ] || { echo "FAILED $GROUP exit $rc"; exit 3; }
touch $U/out/$GROUP.done; echo "=== $GROUP DONE $(date)"
