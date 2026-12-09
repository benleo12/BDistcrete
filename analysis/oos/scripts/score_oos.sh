#!/bin/bash
# Rescore one strict-test line of the rerun (symmetry/rerun/specs/strict_{fac,cat}.txt) on comparison events that
# never entered selection: DATA is a fresh-only folder of lmx_runs/oos/data (make_fresh.py), whose held-out runs
# hold only the four additional runs k1..k4 (320k events; the scorer reports on a random half, 160k), and the
# calibration constant is fixed at 1 (LADDER_SCORE_T=1.0), as the paper now states. Same code, models, reference,
# split rule and estimator as symmetry/rerun/score_p2_lmx.sbatch, which is left untouched (its md5 is part of the
# fingerprint of every stored result); modelled on lmx_runs/kappa1/score_k1.sh. Differences from production: the
# data, the temperature, the result goes to output/oos/<name>.json, no weight dumps, no refitted temperature
# written, no fingerprint stamp, and a DCTR network reads a private copy (links) of the logit cache, whose key
# (model, member, theta, reference) does not depend on the held-out events, so the production cache is never written.
# DRYRUN=1 runs every check and prints the setting without scoring.
set -uo pipefail
L=/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code
OOS=/mnt/beegfs/bassi/reweighting/lmx_runs/oos
export MAXENT_DIR=$L
unset $(compgen -e | grep -E '^(LADDER_|DM_)|^STAGE._(DATA|CSV)$|^(STAGED_OUT|PHOTON_FREE_DIR_RE|BEAM_PHOTONS_ALLOW_MIXED|TORCH_PY)$' \
        | grep -vx STAGEW_CSV)
source "$L/symmetry/rerun/common_lmx.sh" || exit 2
: "${OUT:?}" "${STAGE:?}" "${NET:?}" "${SEED:?}" "${MODEL:?}" "${DATA:?}"
case "$(realpath "$DATA")" in "$OOS"/data/*_f320_nb) ;; *) echo "DATA $DATA is not a fresh-only folder of $OOS/data"; exit 2 ;; esac
NAME=$(basename "$OUT" .json); OUT=output/oos/$NAME.json; mkdir -p output/oos
need_nb "$DATA" || exit 2
export CUDA_CACHE_PATH=$L/cuda-cache; mkdir -p "$CUDA_CACHE_PATH"
need_gpu || exit 3
need_file "$MODEL" || exit 2
[ "$NET" = cat ] || need_file "${MODEL%_trunk.pt}_cond.npz" || exit 2
[ -n "${TRAINED:-}" ] && { need_file "$TRAINED" || exit 2; }
export OMP_NUM_THREADS=${NTHREADS:-40} LADDER_ENS=${ENS:-4} LADDER_K=${K:-48} LADDER_STEPS=${STEPS:-324000} LADDER_SEED_OFFSET=$((SEED*1000))
export LADDER_ACT=silu LADDER_EMB_SCALE=auto LADDER_LR=1e-3 LADDER_LOWMEM=1 LADDER_MMAP=1
export LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1 LADDER_DEAD=report LADDER_REVIVE=1
export LADDER_SCORE_FROM=$MODEL LADDER_SCORE_T=1.0 LADDER_SCORE_LIGHT=1
export LADDER_TRAINED_RESULT=${TRAINED:-} LADDER_TRUNCATE= LADDER_DUMP_WEIGHTS=
LADDER_LOGIT_CACHE=
[ -n "${LOGIT_CACHE:-}" ] && LADDER_LOGIT_CACHE=$OOS/logitcache
export LADDER_LOGIT_CACHE
if [ "${ABC:-}" = 1 ]; then need_file "$R/gen/designs/stageA_design_aug.csv" || exit 2; export LADDER_ABC_DESIGN=$R/gen/designs; fi
TAGX=${SLURM_JOB_ID:-$$}_$$
echo "=== oos score $MODEL stage $STAGE net $NET on $DATA ($(realpath $DATA)), T 1.0 -> $OUT on $(hostname) $(date)"
if [ "${DRYRUN:-}" = 1 ]; then
  env | grep -E '^(LADDER_|OMP_NUM|BEAM_PHOTONS|T_DIR)' | sort
  echo "DRYRUN OK $NAME"; exit 0
fi
export LADDER_MMAP_DIR=/dev/shm/${USER}_mmap_lmxoos_${SLURM_JOB_ID:-x}_$$; trap 'rm -rf $LADDER_MMAP_DIR' EXIT
rm -f "$OUT"
if [ "$STAGE" = MIX ]; then
  export LADDER_HEAD_KIND=$([ $NET = cat ] && echo concat_geometric || echo geometric)
  export DM_DATA=$DATA DM_TAG=MIXoosscore$TAGX LADDER_EMB_STORE=a STAGED_OUT=$OUT
  "$PY" -B -u stage_mixture.py || { echo "SCORE FAILED $OUT"; exit 3; }
else
  export LADDER_HEAD_KIND=$([ $NET = cat ] && echo concat || echo cond)
  export LADDER_STAGES=$STAGE LADDER_SUFFIX=_oosscore$TAGX LADDER_OUT=$OUT
  export STAGEA_DATA=$DATA STAGEB_DATA=$DATA STAGEC_DATA=$DATA STAGEE_DATA=$DATA STAGEF_DATA=$DATA STAGEW_DATA=$DATA
  export STAGEE_CSV=${E_CSV:-stageE_design.csv} STAGEF_CSV=${F_CSV:-stageF_design_aug.csv}
  "$PY" -B -u r2_ladder.py || { echo "SCORE FAILED $OUT"; exit 3; }
fi
echo "SCORE DONE $OUT $(date)"
