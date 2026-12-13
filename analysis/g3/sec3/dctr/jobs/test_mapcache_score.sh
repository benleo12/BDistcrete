#!/bin/bash
#SBATCH -p preq,amdpreq
#SBATCH -c 12
#SBATCH --mem=40G
#SBATCH -t 02:00:00
#SBATCH -J lmx_g3_dctr_ctest
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr/logs/%x_%j.out
# g3sec3/dctr: test of a scoring that reads the reference rows from the map cache (LADDER_SCORE_LIGHT with
# LADDER_MAP_CACHE and LADDER_MAP_CACHE_DATA), on the smoke set of the mixture, on the CPU. One training A (no cache)
# and one training B that builds the cache; then the scoring of A's model four ways, which must agree bit for bit:
#   sA  no cache                                   sB  cache, the training's own data directory
#   sC  cache, another directory linking the same files (as data_g3_f320_nb links data_g3_nb's training runs)
#   sD  no cache, that other directory
set -uo pipefail
# CPU only: no GPU may be visible (a GPU node of a CPU partition can hand one over); checked before any other python
export CUDA_VISIBLE_DEVICES=
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -c "import torch, sys; sys.exit(0 if torch.cuda.device_count() == 0 else 1)" \
  || { echo "a GPU is visible to this CPU-only job: stop"; exit 3; }
D=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr; W=$D/work; cd $W || exit 2
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python; CODE=${CODE:-$D/code}
JOB=${SLURM_JOB_ID:-x}; L=/local1/${SLURM_JOB_USER:-$USER}/$JOB; [ -d "$L" ] && [ -w "$L" ] || L=/tmp/bassi_ctest_$JOB
ROOT=$L/mcache; T=cs$JOB; mkdir -p $L logs $L/data_s; ln -s $W/smoke_g3_nb/* $L/data_s/
echo "=== map cache scoring test on $(hostname -s), code $CODE, $(date)"
clean_env() { unset $(compgen -e | grep -E "^(LADDER_|DM_|ARCH_)|^STAGE._(DATA|CSV)$|^STAGED_OUT$"); }
common() {
  export PYTHONPATH=$W PYTHONDONTWRITEBYTECODE=1 BEAM_PHOTONS=remove LADDER_FAST_HIST=1 OMP_NUM_THREADS=4
  export LADDER_ENS=2 LADDER_K=8 LADDER_STEPS=40 LADDER_CKPT_EVERY=20 LADDER_SEED_OFFSET=0 LADDER_ACT=silu
  export LADDER_EMB_SCALE=auto LADDER_LR=1e-3 LADDER_LOWMEM=1 LADDER_MMAP=1 LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1
  export LADDER_DEAD=report LADDER_REVIVE=1 ARCH_TIME=1 ARCH_NO_REF=1 LADDER_STAGE_THREADS=4
  export LADDER_HEAD_KIND=concat_geometric3 DM_REF_TOTAL=12000 LADDER_TARGET_PURE=1 LADDER_EMB_STORE=a
  export LADDER_MAP_CACHE_NEED_GB=1 LADDER_MAP_CACHE_CAP_GB=20
}
train() {   # NAME [cache]
  clean_env; common; export DM_DATA=smoke_g3_nb DM_TAG=MIX$T$1 STAGED_OUT=output/train_$T$1.json LADDER_MMAP_DIR=$L/map_$1
  [ "${2:-}" = cache ] && export LADDER_MAP_CACHE=$ROOT
  $PY -B -u $CODE/stage_mixture.py > logs/ctest_$T$1.log 2>&1; echo "--- train $1: exit $?; $(grep -h 'map cache:' logs/ctest_$T$1.log | tr '\n' ' ')"
}
score() {  # NAME DATA [cache]
  clean_env; common
  export DM_DATA=$2 DM_TAG=MIXsc$T$1 STAGED_OUT=output/score_$T$1.json LADDER_MMAP_DIR=$L/map_s$1 LADDER_SCORE_FROM=output/models/MIX${T}A_concat.pt
  export LADDER_SCORE_T=1.0 LADDER_SCORE_LIGHT=1 LADDER_TRAINED_RESULT= ARCH_DUMP_CTRL=output/ctrl_$T$1.json
  [ "${3:-}" = cache ] && export LADDER_MAP_CACHE=$ROOT LADDER_MAP_CACHE_DATA=smoke_g3_nb
  $PY -B -u $CODE/stage_mixture.py > logs/ctest_$T$1.log 2>&1; echo "--- score $1: exit $?; $(grep -h 'map cache:\|staged' logs/ctest_$T$1.log | tr '\n' ' ')"
}
train A; train B cache
score sA smoke_g3_nb; score sB smoke_g3_nb cache; score sC $L/data_s cache; score sD $L/data_s
$PY -B - $T <<"PYEOF"
import json, sys
T = sys.argv[1]
def load(n):
    d = json.load(open(f'output/score_{T}{n}.json')); return d if 'master' in d else list(d.values())[0]
def ctrl(n):
    return json.load(open(f'output/ctrl_{T}{n}.json'))
def strip(x):   # everything but timings and paths
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not any(s in k for s in ('time', 'seconds', 'data', 'dump', 'path', 'host'))}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x
s = {n: strip(load(n)) for n in ('sA', 'sB', 'sC', 'sD')}
c = {n: strip(ctrl(n)) for n in ('sA', 'sB', 'sC', 'sD')}
ok = all(s[n] == s['sA'] for n in s) and all(c[n] == c['sA'] for n in c)
print('masters', {n: load(n)['master'] for n in s}, 'controls equal', all(c[n] == c['sA'] for n in c))
print('MAP CACHE SCORING TEST', 'PASSED: the four scorings agree bit for bit' if ok else 'FAILED')
for n in s:
    if s[n] != s['sA']:
        print(n, 'differs in', [k for k in s['sA'] if s['sA'].get(k) != s[n].get(k)][:10])
sys.exit(0 if ok else 1)
PYEOF
rc=$?
grep -q "map cache: scoring reuses" logs/ctest_${T}sB.log logs/ctest_${T}sC.log || { echo "a cached scoring did not reuse"; rc=1; }
[ $(grep -l "map cache: scoring reuses" logs/ctest_${T}sB.log logs/ctest_${T}sC.log | wc -l) = 2 ] || rc=1
rm -rf output/models/*${T}* output/train_${T}*.json output/score_${T}*.json output/ctrl_${T}*.json $L/map_* $ROOT $L/data_s
[ "$L" = /tmp/bassi_ctest_$JOB ] && rm -rf $L
exit $rc
