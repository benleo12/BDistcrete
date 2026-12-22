#!/bin/bash
# Score one network of Table 2 (Stages A to E, code A, B, C, E, F) on a test set of g3sec3/indepall, at
# calibration constant 1. A copy of lmx_runs/fresh/scripts/score_fresh.sh (the logic of
# symmetry/rerun/score_p2_lmx.sbatch, untouched): same code (RUN's r2_ladder.py), models, reference, split rule
# and estimator; the differences: the result goes to indepall/results/<name>.json, no weight dumps, no logit
# cache (factorized networks only), and two keys of a line:
#   HELD_CSV=<csv>  (stages A-C) LADDER_HELD_CSV: the runs of the csv replace the registered held-out runs
#                   (r2_ladder.py: 'for the blind test of the paper'); the training runs and box stay
#   ABC=1           LADDER_ABC_DESIGN=$R/gen/designs, the densified A-C training designs (as score_oos.sh)
#   TEMP=<T>        the calibration constant (default 1.0)
# E_CSV, F_CSV give the design files of stages E and F (the fresh copies hold the 24 independent points as held).
set -uo pipefail
L=/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code
IA=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepall
export MAXENT_DIR=$L
unset $(compgen -e | grep -E '^(LADDER_|DM_)|^STAGE._(DATA|CSV)$|^(STAGED_OUT|PHOTON_FREE_DIR_RE|BEAM_PHOTONS_ALLOW_MIXED|TORCH_PY)$' \
        | grep -vx STAGEW_CSV)
source "$L/symmetry/rerun/common_lmx.sh" || exit 2
: "${OUT:?}" "${STAGE:?}" "${NET:?}" "${SEED:?}" "${MODEL:?}" "${DATA:?}"
[ "$NET" = fac ] || { echo "factorized networks only"; exit 2; }
NAME=$(basename "$OUT" .json); OUT=$IA/results/$NAME.json; mkdir -p $IA/results
need_nb "$DATA" || exit 2
export CUDA_CACHE_PATH=$L/cuda-cache; mkdir -p "$CUDA_CACHE_PATH"
need_gpu || exit 3
need_file "$MODEL" "${MODEL%_trunk.pt}_cond.npz" || exit 2
[ -s "$OUT" ] && { echo "=== $OUT exists"; exit 0; }
export OMP_NUM_THREADS=${NTHREADS:-40} LADDER_ENS=${ENS:-4} LADDER_K=${K:-48} LADDER_STEPS=${STEPS:-324000} LADDER_SEED_OFFSET=$((SEED*1000))
export LADDER_ACT=silu LADDER_EMB_SCALE=auto LADDER_LR=1e-3 LADDER_LOWMEM=1 LADDER_MMAP=1
export LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1 LADDER_DEAD=report LADDER_REVIVE=1
export LADDER_SCORE_FROM=$MODEL LADDER_SCORE_T=${TEMP:-1.0} LADDER_SCORE_LIGHT=1
export LADDER_TRAINED_RESULT= LADDER_TRUNCATE= LADDER_DUMP_WEIGHTS= LADDER_LOGIT_CACHE=
if [ "${ABC:-}" = 1 ]; then need_file "$R/gen/designs/stageA_design_aug.csv" || exit 2; export LADDER_ABC_DESIGN=$R/gen/designs; fi
if [ -n "${HELD_CSV:-}" ]; then need_file "$HELD_CSV" || exit 2; export LADDER_HELD_CSV=$HELD_CSV; fi
TAGX=${SLURM_JOB_ID:-$$}_$$
export LADDER_MMAP_DIR=/dev/shm/${USER}_mmap_lmxind_${SLURM_JOB_ID:-x}_$$
trap 'rm -rf $LADDER_MMAP_DIR' EXIT
echo "=== indepall score $MODEL ($(realpath $MODEL)) stage $STAGE seed $SEED on $DATA ($(realpath $DATA)) held ${HELD_CSV:-design} design ${E_CSV:-}/${F_CSV:-}, T ${TEMP:-1.0} -> $OUT on $(hostname) $(date)"
export LADDER_HEAD_KIND=cond
export LADDER_STAGES=$STAGE LADDER_SUFFIX=_indscore$TAGX LADDER_OUT=$OUT.tmp
export STAGEA_DATA=$DATA STAGEB_DATA=$DATA STAGEC_DATA=$DATA STAGEE_DATA=$DATA STAGEF_DATA=$DATA
export STAGEE_CSV=${E_CSV:-stageE_design.csv} STAGEF_CSV=${F_CSV:-stageF_design_aug.csv}
"$PY" -B -u r2_ladder.py || { echo "SCORE FAILED $OUT"; rm -f "$OUT.tmp"; exit 3; }
mv "$OUT.tmp" "$OUT"
echo "SCORE DONE $OUT $(date)"
