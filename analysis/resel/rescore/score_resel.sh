#!/bin/bash
# Score one RESEL network (a retrained network whose photon-free checkpoint differs from the published one) on one
# test of the paper, at calibration constant 1. A copy of fresh/scripts/score_fresh.sh (itself kappa1/score_k1.sh,
# the logic of symmetry/rerun/score_p2_lmx.sbatch, which stays untouched): same scorer code (RUN's r2_ladder.py and
# stage_mixture.py), data, reference, split and estimator. Differences:
#  - MODEL must be a retrained network in resel/work/output/models (never a published one);
#  - the result goes to resel/rescore/results/<name>.json;
#  - TRAINED (standard tests): the network's own training record, whose selected step and stop trajectory the
#    result keeps (LADDER_TRAINED_RESULT when the record's temperature is 1; otherwise the same three keys are
#    copied in after scoring, since r2_ladder only accepts a record at the scoring temperature);
#  - a DCTR network reads and writes a private logit cache (resel/rescore/logitcache), never linked to the
#    production cache: the retrained networks carry the published file names, and the cache key holds the name;
#  - DUMP_W=1 or DUMP=1: the normalized reference weights at every held-out point go to rescore/weights/<name>/.
set -uo pipefail
L=/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code
RS=/mnt/beegfs/bassi/reweighting/lmx_runs/resel
SC=$RS/rescore
export MAXENT_DIR=$L
unset $(compgen -e | grep -E '^(LADDER_|DM_)|^STAGE._(DATA|CSV)$|^(STAGED_OUT|PHOTON_FREE_DIR_RE|BEAM_PHOTONS_ALLOW_MIXED|TORCH_PY)$' \
        | grep -vx STAGEW_CSV)
source "$L/symmetry/rerun/common_lmx.sh" || exit 2
: "${OUT:?}" "${STAGE:?}" "${NET:?}" "${SEED:?}" "${MODEL:?}" "${DATA:?}"
case "$(realpath "$MODEL")" in "$RS"/work/output/models/*) ;; *) echo "MODEL $MODEL is not a retrained network of $RS/work"; exit 2 ;; esac
NAME=$(basename "$OUT" .json); OUT=$SC/results/$NAME.json; mkdir -p $SC/results $SC/logitcache
need_nb "$DATA" || exit 2
export CUDA_CACHE_PATH=$L/cuda-cache; mkdir -p "$CUDA_CACHE_PATH"
need_gpu || exit 3
need_file "$MODEL" || exit 2
[ "$NET" = cat ] || need_file "${MODEL%_trunk.pt}_cond.npz" || exit 2
TRT=
if [ -n "${TRAINED:-}" ]; then
  need_file "$TRAINED" || exit 2
  TRT=$("$PY" -B -c 'import json,sys; d=json.load(open(sys.argv[1])); d=d if "master" in d else list(d.values())[0]; print(float(d["temperature"]))' "$TRAINED") || exit 2
fi
rm -f "$OUT"
export OMP_NUM_THREADS=${NTHREADS:-40} LADDER_ENS=${ENS:-4} LADDER_K=${K:-48} LADDER_STEPS=${STEPS:-324000} LADDER_SEED_OFFSET=$((SEED*1000))
export LADDER_ACT=silu LADDER_EMB_SCALE=auto LADDER_LR=1e-3 LADDER_LOWMEM=1 LADDER_MMAP=1
export LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1 LADDER_DEAD=report LADDER_REVIVE=1
export LADDER_SCORE_FROM=$MODEL LADDER_SCORE_T=1.0 LADDER_SCORE_LIGHT=1 LADDER_TRUNCATE=
LADDER_TRAINED_RESULT=; [ -n "$TRT" ] && [ "$TRT" = 1.0 ] && LADDER_TRAINED_RESULT=$TRAINED
export LADDER_TRAINED_RESULT
DW=${DUMP_W:-${DUMP:-}}; export LADDER_DUMP_WEIGHTS=$DW
LADDER_LOGIT_CACHE=; [ -n "${LOGIT_CACHE:-}" ] && LADDER_LOGIT_CACHE=$SC/logitcache
export LADDER_LOGIT_CACHE
if [ "${ABC:-}" = 1 ]; then need_file "$R/gen/designs/stageA_design_aug.csv" || exit 2; export LADDER_ABC_DESIGN=$R/gen/designs; fi
TAGX=${SLURM_JOB_ID:-$$}_$$
export LADDER_MMAP_DIR=/dev/shm/${USER}_mmap_lmxreselsc_${SLURM_JOB_ID:-x}_$$
WDUMPS="output/models/*reselscore${TAGX}_w_*.npy"
trap 'rm -rf $LADDER_MMAP_DIR; rm -f $WDUMPS' EXIT
echo "=== resel score $MODEL stage $STAGE net $NET on $DATA ($(realpath $DATA)) design ${E_CSV:-}/${F_CSV:-}, T 1.0, trained record T ${TRT:-none} -> $OUT on $(hostname) $(date)"
if [ "$STAGE" = MIX ]; then
  export LADDER_HEAD_KIND=$([ $NET = cat ] && echo concat_geometric || echo geometric)
  export DM_DATA=$DATA DM_TAG=MIXreselscore$TAGX LADDER_EMB_STORE=a STAGED_OUT=$OUT
  "$PY" -B -u stage_mixture.py || { echo "SCORE FAILED $OUT"; exit 3; }
else
  export LADDER_HEAD_KIND=$([ $NET = cat ] && echo concat || echo cond)
  export LADDER_STAGES=$STAGE LADDER_SUFFIX=_reselscore$TAGX LADDER_OUT=$OUT
  export STAGEA_DATA=$DATA STAGEB_DATA=$DATA STAGEC_DATA=$DATA STAGEE_DATA=$DATA STAGEF_DATA=$DATA STAGEW_DATA=$DATA
  export STAGEE_CSV=${E_CSV:-stageE_design.csv} STAGEF_CSV=${F_CSV:-stageF_design_aug.csv}
  if [ "$STAGE" = W ]; then
    need_file "${STAGEW_CSV:?}" || exit 2
    export STAGEW_CSV LADDER_REF_RUNS=${REF_RUNS:-} LADDER_NREF_TOTAL=${NREF_TOTAL:?}
  fi
  "$PY" -B -u r2_ladder.py || { echo "SCORE FAILED $OUT"; exit 3; }
fi
# a standard test whose training record is not at temperature 1: keep the record's step and trajectory
if [ -n "$TRT" ] && [ -z "$LADDER_TRAINED_RESULT" ]; then
  "$PY" -B - "$OUT" "$TRAINED" <<'PYEOF' || { echo "RECORD COPY FAILED $OUT"; exit 3; }
import json, sys
o, t = sys.argv[1:3]
d0 = json.load(open(o)); d = d0 if 'master' in d0 else list(d0.values())[0]
r = json.load(open(t)); r = r if 'master' in r else list(r.values())[0]
d.update(best_step=r['best_step'], stop_trajectory=r['stop_trajectory'], training_record=t,
         training_record_temperature=float(r['temperature']))
json.dump(d0, open(o, 'w'))
print(f'training record {t} (T {r["temperature"]}, step {r["best_step"]}) copied into {o}')
PYEOF
fi
if [ -n "$DW" ]; then
  WD=$SC/weights/$NAME; rm -rf "$WD"; mkdir -p "$WD"
  "$PY" -B - "$WD" $WDUMPS <<'PYEOF' || { echo "WEIGHT MOVE FAILED $OUT"; exit 3; }
import sys, os, re, numpy as np
wd, files = sys.argv[1], sys.argv[2:]
assert files and os.path.exists(files[0]), 'no weight dumps'
dev = 0.0
for f in files:
    rid = re.search(r'_w_(\d+)\.npy$', f).group(1)
    w = np.load(f).astype(np.float64); s = w.sum(); dev = max(dev, abs(s - 1))
    assert np.all(np.isfinite(w)) and abs(s - 1) < 1e-5, (f, s)
    np.save(f'{wd}/w_{rid}.npy', (w / s).astype(np.float32)); os.remove(f)
print(f'{len(files)} weight vectors of {len(w)} events -> {wd}, largest |sum-1| before renormalizing {dev:.2e}')
PYEOF
fi
echo "SCORE DONE $OUT $(date)"
