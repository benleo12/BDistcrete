#!/bin/bash
# g3sec3/dctr smoke test of one head, run inside a job: train_g3dctr.sbatch calls it before a fresh training (on the
# job's H200) and smoke.sbatch for all four heads. 300 steps with two members on the smoke sets (smoke_g3_nb,
# smoke_p_nb), export, reload, score; the training report width at T = 1 (master_raw) must equal the scoring at
# T = 1 bit for bit. Then, on a GPU, the same width must equal the one recorded before the staging threads and the
# resume inside a segment were added (jobs/smoke_ref.json, where it has the head), and the resume is tested: the
# training stopped at member 1, step 150 (LADDER_TEST_STOP, as SIGTERM stops it) and continued from its resume file
# must give the uninterrupted width bit for bit. Usage: smoke_one.sh MODE TAG MAPROOT (MODE g3cat | g3late | g3fac |
# pcat). Exit 0 when everything holds.
set -uo pipefail
MODE=$1; N=smoke${MODE}$2; MAPROOT=$3
D=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr; W=$D/work; cd $W || exit 2
# a training that passed its smoke test and was then preempted (h200preq requeues) does not repeat it
OKF=output/smoke_ok_$N; [ -f $OKF ] && { echo "SMOKE $MODE passed before ($(cat $OKF))"; exit 0; }
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export PYTHONPATH=$W PYTHONDONTWRITEBYTECODE=1 BEAM_PHOTONS=remove LADDER_FAST_HIST=1
clean_env() { unset $(compgen -e | grep -E "^(LADDER_|DM_|ARCH_)|^STAGE._(DATA|CSV)$|^STAGED_OUT$"); }
common() {
  export LADDER_ENS=2 LADDER_K=8 LADDER_STEPS=300 LADDER_SEED_OFFSET=0 LADDER_ACT=silu LADDER_EMB_SCALE=auto LADDER_LR=1e-3
  export LADDER_LOWMEM=1 LADDER_MMAP=1 LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1 LADDER_DEAD=report LADDER_REVIVE=1 ARCH_TIME=1 ARCH_NO_REF=1
  export LADDER_STAGE_THREADS=${STAGE_THREADS:-8}
  case $MODE in
    g3cat) export LADDER_HEAD_KIND=concat_geometric3 ;; g3late) export LADDER_HEAD_KIND=concat_late_geometric3 ;;
    g3fac) export LADDER_HEAD_KIND=geometric3 ;; pcat) export LADDER_HEAD_KIND=concat LADDER_STAGES=P STAGEP_CSV=stageP_design.csv ;;
    *) echo "unknown MODE $MODE"; exit 2 ;;
  esac
  [ $MODE != pcat ] && export DM_REF_TOTAL=12000 LADDER_TARGET_PURE=1 LADDER_EMB_STORE=a
  return 0
}
# train TAG: one training of the smoke set under the name $N$TAG (its output/train_$N$TAG.json); returns python's code
train() {
  local T=$N$1 rc
  export LADDER_MMAP_DIR=${MAPROOT}_train$1; rm -rf $LADDER_MMAP_DIR
  if [ $MODE = pcat ]; then export STAGEP_DATA=smoke_p_nb LADDER_SUFFIX=_$T LADDER_OUT=output/train_$T.json; $PY -B -u r2_ladder.py >> logs/smoke_train_$T.log 2>&1
  else export DM_DATA=smoke_g3_nb DM_TAG=MIX$T STAGED_OUT=output/train_$T.json; $PY -B -u stage_mixture.py >> logs/smoke_train_$T.log 2>&1
  fi
  rc=$?; rm -rf $LADDER_MMAP_DIR; return $rc
}
width() { $PY -B -c "import json, sys; d = json.load(open(sys.argv[1])); d = d if 'master' in d else list(d.values())[0]; print(repr(d['master_raw']))" "$1"; }
rm -f output/models/*${N}_* output/models/*${N}.* output/models/*${N}rt* output/train_$N*.json output/score_$N.json output/ctrl_$N.json logs/smoke_train_$N*.log
clean_env; common
train "" || { echo "SMOKE $MODE TRAIN FAILED (logs/smoke_train_$N.log)"; exit 1; }
MODEL=$([ $MODE = pcat ] && echo output/models/P_${N}_concat.pt || echo output/models/MIX${N}_$([ $MODE = g3fac ] && echo trunk || echo concat).pt)
clean_env; common; export LADDER_MMAP_DIR=${MAPROOT}_score LADDER_SCORE_FROM=$MODEL LADDER_SCORE_T=1.0 LADDER_SCORE_LIGHT=1 LADDER_TRAINED_RESULT= ARCH_DUMP_CTRL=output/ctrl_$N.json
rm -rf $LADDER_MMAP_DIR
if [ $MODE = pcat ]; then export STAGEP_DATA=smoke_p_nb LADDER_SUFFIX=_sc$N LADDER_OUT=output/score_$N.json
  $PY -B -u r2_ladder.py > logs/smoke_score_$N.log 2>&1 || { echo "SMOKE $MODE SCORE FAILED (logs/smoke_score_$N.log)"; rm -rf $LADDER_MMAP_DIR; exit 1; }
else export DM_DATA=smoke_g3_nb DM_TAG=MIXsc$N STAGED_OUT=output/score_$N.json
  $PY -B -u stage_mixture.py > logs/smoke_score_$N.log 2>&1 || { echo "SMOKE $MODE SCORE FAILED (logs/smoke_score_$N.log)"; rm -rf $LADDER_MMAP_DIR; exit 1; }
fi
rm -rf $LADDER_MMAP_DIR
[ -s output/train_$N.json ] && [ -s output/score_$N.json ] || { echo "SMOKE $MODE: no train or score json"; exit 1; }
$PY -B - output/train_$N.json output/score_$N.json $MODE <<"PYEOF"
import json, sys
def load(p):
    d = json.load(open(p)); return d if "master" in d else list(d.values())[0]
t, s = load(sys.argv[1]), load(sys.argv[2])
ok = t["master_raw"] == s["master"]
print(f"SMOKE {sys.argv[3]:7s} train master_raw {t['master_raw']!r} score at T=1 {s['master']!r} -> {'EQUAL' if ok else 'DIFFER'}; "
      f"best step {t['best_step']}, N_ref {t['N_ref']}, held {len(s['per_point'])}")
sys.exit(0 if ok else 1)
PYEOF
rc=$?
grep -h "staged .* runs with\|ms per member step" logs/smoke_train_$N.log | tail -2
W0=$(width output/train_$N.json)
if [ $rc = 0 ] && $PY -B -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  REF=$($PY -B -c "import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ''))" $D/jobs/smoke_ref.json $MODE 2>/dev/null)
  if [ -n "$REF" ]; then
    if [ "$W0" = "$REF" ]; then echo "SMOKE $MODE width $W0 equals the one before the change (smoke_ref.json)"
    else echo "SMOKE $MODE width $W0 DIFFERS from the one before the change, $REF"; rc=1; fi
  fi
  # the resume: stopped at member 1, step 150 of the 300-step segment, then continued
  clean_env; common; export LADDER_RESUME=output/models/${N}rt_resume.pt LADDER_RESUME_EVERY=100 LADDER_TEST_STOP=1:150
  train rt; r1=$?
  clean_env; common; export LADDER_RESUME=output/models/${N}rt_resume.pt LADDER_RESUME_EVERY=100
  train rt; r2=$?
  W1=$(width output/train_${N}rt.json 2>/dev/null)
  if [ $r1 = 75 ] && [ $r2 = 0 ] && [ "$W1" = "$W0" ] && grep -q "RESUMED .* members inside the next segment" logs/smoke_train_${N}rt.log; then
    echo "SMOKE $MODE resume: stopped at member 1 step 150 (code 75), continued, width $W1 EQUAL to the uninterrupted"
  else echo "SMOKE $MODE resume FAILED: codes $r1 $r2, widths $W1 vs $W0 (logs/smoke_train_${N}rt.log)"; rc=1; fi
fi
rm -f output/models/*${N}_* output/models/*${N}.* output/models/*sc${N}_* output/models/*sc${N}.* output/models/*${N}rt*
[ $rc = 0 ] && [ -n "$2" ] && date > $OKF      # per training (tag): smoke.sbatch (no tag) always runs
exit $rc
