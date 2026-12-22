#!/bin/bash
# Score one Stage P network (PS9s0-2, lmx_runs/pythia) on a test set of g3sec3/indepall at calibration constant 1,
# with the scoring block of analysis/g3/scripts/train_p.sbatch (MODE=p) unchanged: the same environment (common(),
# BEAM_PHOTONS=remove, LADDER_FAST_HIST=1), code (pythia/run's r2_ladder.py with stage P), model, reference and
# estimator. It runs in indepall/work_p, which holds links to every file of pythia/run except its output, and
# copies of r2_ladder.py and stage_mixture.py (Python puts the folder of the real script on its path), so nothing
# is written in lmx_runs/pythia. The held-out runs are those of the data folder's own stageP_design.csv, or with
# P_HELD_CSV those of that csv, through ladder_pheld.py (the published design file, so the same normalization).
# Line keys: OUT, SEED, MODEL (a P_*_trunk.pt), DATA, optional P_HELD_CSV.
set -uo pipefail
P=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia; IA=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepall
W=$IA/work_p; cd $W || exit 2
clean_env() { unset $(compgen -e | grep -E '^(LADDER_|DM_|ARCH_)|^STAGE._(DATA|CSV)$|^STAGED_OUT$'); }
: "${OUT:?}" "${SEED:?}" "${MODEL:?}" "${DATA:?}"
NAME=$(basename "$OUT" .json); OUT=$IA/results/$NAME.json; mkdir -p $IA/results
[ -s "$OUT" ] && { echo "=== $OUT exists"; exit 0; }
case "$(realpath "$DATA")" in *_nb) ;; *) echo "$DATA is not a photon-free folder"; exit 2 ;; esac
[ -f "$MODEL" ] && [ -f "${MODEL%_trunk.pt}_cond.npz" ] || { echo "missing $MODEL"; exit 2; }
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${NTHREADS:-${SLURM_CPUS_PER_TASK:-12}} BEAM_PHOTONS=remove LADDER_FAST_HIST=1
export CUDA_CACHE_PATH=$W/cuda-cache; mkdir -p $CUDA_CACHE_PATH output/models
# The published scores ran on one H200. Scoring needs no GPU: the script runs on the CPU when none is present
# (r2_ladder.py's DEV), and every random choice of the scoring (reference draw, report half) uses numpy with
# fixed seeds, so the same events enter; only the floating-point arithmetic differs. REQUIRE_GPU=1 restores
# the check of train_p.sbatch.
$PY -B -c 'import torch, sys; ok = torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name(0) if ok else "none (CPU, %d threads)" % torch.get_num_threads()); sys.exit(0 if ok else 3)' \
  || { [ "${REQUIRE_GPU:-0}" = 1 ] && { echo "GPU CHECK FAILED on $(hostname -s)"; exit 3; }; echo "no GPU on $(hostname -s): scoring on the CPU"; }
clean_env
STEPS=${STEPS:-324000}
export LADDER_ENS=4 LADDER_K=48 LADDER_STEPS=$STEPS LADDER_SEED_OFFSET=$((SEED*1000)) LADDER_CKPT_EVERY=6000
export LADDER_ACT=silu LADDER_EMB_SCALE=auto LADDER_LR=1e-3 LADDER_LOWMEM=1 LADDER_MMAP=1 LADDER_GPU_FETCH=1
export LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1 LADDER_DEAD=report LADDER_REVIVE=1
export LADDER_HEAD_KIND=cond LADDER_STAGES=P STAGEP_CSV=stageP_design.csv
export LADDER_SCORE_FROM=$MODEL LADDER_SCORE_T=1.0 LADDER_SCORE_LIGHT=1 LADDER_TRAINED_RESULT=
TAGX=${SLURM_JOB_ID:-$$}_$$
export LADDER_MMAP_DIR=/dev/shm/bassi_mmap_lmxindp_$TAGX; trap 'rm -rf $LADDER_MMAP_DIR' EXIT; rm -rf "$LADDER_MMAP_DIR"
export STAGEP_DATA=$DATA LADDER_SUFFIX=_indp$TAGX LADDER_OUT=$OUT.tmp
echo "=== indepall P score $MODEL seed $SEED on $DATA ($(realpath $DATA)) -> $OUT on $(hostname) $(date)"
if [ -n "${P_HELD_CSV:-}" ]; then export P_HELD_CSV; RUNPY="$IA/scripts/ladder_pheld.py"; else RUNPY=r2_ladder.py; fi
echo "=== runs $RUNPY ${P_HELD_CSV:+P_HELD_CSV=$P_HELD_CSV}"
"$PY" -B -u "$RUNPY" || { echo "SCORE FAILED $OUT"; rm -f "$OUT.tmp"; exit 3; }
mv "$OUT.tmp" "$OUT"
echo "SCORE DONE $OUT $(date)"
