#!/bin/bash
#SBATCH -p h200preq
#SBATCH --gres=gpu:h200:1
#SBATCH -c 12
#SBATCH -t 1-00:00:00
#SBATCH -J lmx_resel
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/resel/work/logs/%x_%A_%a.out
# RESEL: retrain one network the paper quotes with its original recipe and seed, choosing the checkpoint on the
# photon-free observables (BEAM_PHOTONS=remove in training; the observables of every reported closure width).
# Training is bitwise reproducible (arch FAC324s0 and CAT324s0 reproduce MIXGEOV3S9 and MIXP2v3fullcat0 bit for bit),
# so the networks pass through the published checkpoints and only the choice can move.
# work/r2_ladder.py and work/stage_mixture.py are copies (not links): Python puts the real script folder on sys.path, and the
# helper modules (score_obs.py, ...) are linked in work/.
# One array element per non-comment line of ../specs.txt (make_specs.py: the recipes of train_p2.sbatch,
# train_mixgeo.sbatch, kscan_submit.sh and widebox_submit.sh). Code: ../code = arch/code r2_ladder.py (1c81982b) and
# arch/work stage_mixture.py (1b5badb6), unchanged. After training, check.py compares the chosen step with the published
# one and, at the same step, the weights bit for bit; a network equal to the published one keeps only its small files.
#   sbatch --array=0-5 --mem=300G train_resel.sbatch   (indices into specs.txt; see JOBS.tsv)
# A preempted element is requeued and continues from its last checkpoint (LADDER_RESUME).
set -uo pipefail
RS=/mnt/beegfs/bassi/reweighting/lmx_runs/resel; W=$RS/work; cd $W || exit 2
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
LINE=$(grep -v '^#' $RS/specs.txt | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
[ -n "$LINE" ] || { echo "no spec line $SLURM_ARRAY_TASK_ID"; exit 2; }
unset $(compgen -e | grep -E '^(LADDER_|DM_|ARCH_|STAGE[A-Z]_)|^STAGED_OUT$|^BEAM_PHOTONS$')
OUT= KIND= STAGE= NET= SEED= K= STEPS= TAG= ENS=4 HEAD= CKPT= OLDM= OLDR= MEM=
ABCDATA= ABCDESIGN= EDATA= ECSV= FDATA= FCSV= WDATA= WCSV= REFRUNS= NREF= DUMP=
for kv in $LINE; do
  case "${kv%%=*}" in
    OUT|KIND|STAGE|NET|SEED|K|STEPS|TAG|ENS|HEAD|CKPT|OLDM|OLDR|MEM|ABCDATA|ABCDESIGN|EDATA|ECSV|FDATA|FCSV|WDATA|WCSV|REFRUNS|NREF|DUMP)
      declare "$kv" ;;
    *) echo "unknown key in spec: $kv"; exit 2 ;;
  esac
done
echo "=== RESEL $OUT ($KIND) on $(hostname) job ${SLURM_ARRAY_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID:-x} restart ${SLURM_RESTART_COUNT:-0} $(date)"
echo "    $LINE"
$PY -B -c 'import torch, sys; ok = torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name(0) if ok else "none"); sys.exit(0 if ok else 3)' \
  || { echo "GPU CHECK FAILED on $(hostname -s)"; exit 3; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12} BEAM_PHOTONS=remove LADDER_FAST_HIST=1 ARCH_NO_REF=1
export CUDA_CACHE_PATH=$W/cuda-cache
# the recipe of train_p2.sbatch / train_mixgeo.sbatch
export LADDER_ENS=$ENS LADDER_K=$K LADDER_STEPS=$STEPS LADDER_SEED_OFFSET=$((SEED * 1000))
export LADDER_ACT=silu LADDER_EMB_SCALE=auto LADDER_LR=1e-3 LADDER_LOWMEM=1 LADDER_MMAP=1 LADDER_GPU_FETCH=1
export LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1 LADDER_DEAD=report LADDER_REVIVE=1 LADDER_PATIENCE=0
[ -n "$CKPT" ] && export LADDER_CKPT_EVERY=$CKPT
export LADDER_RESUME=output/models/${OUT}_resume.pt
if [ "$KIND" = ladder ]; then
  EXT=$([ "$NET" = cat ] && echo _concat.pt || echo _trunk.pt); NEWM=output/models/${STAGE}_${TAG}$EXT
  export LADDER_HEAD_KIND=$([ "$NET" = cat ] && echo concat || echo cond)
  export LADDER_STAGES=$STAGE LADDER_SUFFIX=_$TAG LADDER_OUT=output/$OUT.json
  case "$STAGE" in
    A|B|C) export STAGEA_DATA=$ABCDATA STAGEB_DATA=$ABCDATA STAGEC_DATA=$ABCDATA LADDER_ABC_DESIGN=$ABCDESIGN ;;
    E|F)   export STAGEE_DATA=$EDATA STAGEE_CSV=$ECSV STAGEF_DATA=$FDATA STAGEF_CSV=$FCSV ;;
    W)     export STAGEW_DATA=$WDATA STAGEW_CSV=$WCSV LADDER_NREF_TOTAL=$NREF LADDER_DUMP_WEIGHTS=$DUMP LADDER_REF_RUNS=$REFRUNS ;;
    *) echo "unknown stage $STAGE"; exit 2 ;;
  esac
  PROG=r2_ladder.py
elif [ "$KIND" = mix ]; then
  EXT=$([ "$HEAD" = geometric ] && echo _trunk.pt || echo _concat.pt); NEWM=output/models/${TAG}$EXT
  export LADDER_HEAD_KIND=$HEAD LADDER_EMB_STORE=a LADDER_TARGET_PURE=1
  export DM_DATA=data_stagePURE17_v3 DM_TAG=$TAG STAGED_OUT=output/$OUT.json
  PROG=stage_mixture.py
else
  echo "unknown kind $KIND"; exit 2
fi
# the memory map: the job's node-local scratch, else /dev/shm (after removing maps of our resel jobs that are gone)
mapdir() {
  local L=/local1/${SLURM_JOB_USER:-$USER}/${SLURM_JOB_ID:-x} FREE LIVE d j
  FREE=$(df -P -BG "$L" 2>/dev/null | awk 'NR==2{gsub("G","",$4); print $4}')
  if [ -d "$L" ] && [ -w "$L" ] && [ "${FREE:-0}" -ge 150 ]; then echo "$L/mmap_$1"; return; fi
  if LIVE=" $(/cm/shared/apps/slurm/current/bin/squeue -h -u $USER -o %i 2>/dev/null | tr '\n' ' ') " && [ "$LIVE" != "  " ]; then
    for d in /dev/shm/bassi_mmap_resel_*; do [ -d "$d" ] || continue; j=${d##*_}
      case "$LIVE" in *" $j "*) continue ;; esac
      [ -n "$(find "$d" -maxdepth 0 -mmin +30 2>/dev/null)" ] && rm -rf "$d"; done
  fi
  echo "/dev/shm/bassi_mmap_resel_$1_${SLURM_JOB_ID:-x}"
}
if [ -f output/$OUT.trained ] && [ -f "$NEWM" ]; then
  echo "=== $OUT already trained"
else
  OK=0
  for TRY in 1 2; do
    export LADDER_MMAP_DIR=$(mapdir $OUT); trap 'rm -rf "$LADDER_MMAP_DIR"' EXIT
    echo "=== $OUT try $TRY, $PROG, memory map $LADDER_MMAP_DIR $(date)"
    "$PY" -B -u $PROG && { OK=1; break; }
    echo "TRAIN FAILED $OUT (try $TRY) $(date)"; rm -rf "$LADDER_MMAP_DIR"
  done
  rm -rf "$LADDER_MMAP_DIR"
  [ $OK = 1 ] || exit 3
  [ -f "$NEWM" ] || { echo "TRAIN FAILED $OUT: no $NEWM"; exit 3; }
  touch output/$OUT.trained; rm -f "$LADDER_RESUME"
  echo "=== $OUT trained $(date)"
fi
"$PY" -B $RS/check.py "$OUT" "$NEWM" "$OLDM" "$OLDR" || { echo "CHECK FAILED $OUT"; exit 4; }
echo "RESEL $OUT DONE $(date)"
