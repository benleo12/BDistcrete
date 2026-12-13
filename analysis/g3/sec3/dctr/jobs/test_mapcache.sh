#!/bin/bash
#SBATCH -p preq,amdpreq
#SBATCH -c 12
#SBATCH --mem=40G
#SBATCH -t 03:00:00
#SBATCH -J lmx_g3_dctr_ctest
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr/logs/%x_%j.out
# g3sec3/dctr: test of the map cache (LADDER_MAP_CACHE, r2_ladder.py MapCache) on the smoke set of the mixture
# (smoke_g3_nb, labelled DCTR head, 2 members, 40 steps), on a CPU node, the cache in this job's /local1 directory
# (removed by the node epilog). Every training must give the width of the one without the cache bit for bit:
#   A  no cache                                   (reference)
#   B  cache, C started at the same time          (one builds, the other waits on the lock, then reuses)
#   D  cache again                                (reuses at once)
#   E  one cached file truncated                  (the copy is found invalid, removed and rebuilt)
#   G  cache removed, the builder stopped by SIGTERM while it builds (exit 143, a temporary left behind)
#   H  then a new start                           (removes the temporary, builds, trains)
set -uo pipefail
# CPU only: no GPU may be visible (a GPU node of a CPU partition can hand one over); checked before any other python
export CUDA_VISIBLE_DEVICES=
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -c "import torch, sys; sys.exit(0 if torch.cuda.device_count() == 0 else 1)" \
  || { echo "a GPU is visible to this CPU-only job: stop"; exit 3; }
D=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr; W=$D/work; cd $W || exit 2
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python; CODE=${CODE:-$D/code}   # CODE=$D/code_test: the version under test
JOB=${SLURM_JOB_ID:-x}; L=/local1/${SLURM_JOB_USER:-$USER}/$JOB; [ -d "$L" ] && [ -w "$L" ] || L=/tmp/bassi_ctest_$JOB
ROOT=$L/mcache; T=ctest$JOB; mkdir -p $L logs
echo "=== map cache test on $(hostname -s), cache root $ROOT, $(date)"
clean_env() { unset $(compgen -e | grep -E "^(LADDER_|DM_|ARCH_)|^STAGE._(DATA|CSV)$|^STAGED_OUT$"); }
common() {
  export PYTHONPATH=$W PYTHONDONTWRITEBYTECODE=1 BEAM_PHOTONS=remove LADDER_FAST_HIST=1 OMP_NUM_THREADS=4

  export LADDER_ENS=2 LADDER_K=8 LADDER_STEPS=40 LADDER_CKPT_EVERY=20 LADDER_SEED_OFFSET=0 LADDER_ACT=silu
  export LADDER_EMB_SCALE=auto LADDER_LR=1e-3 LADDER_LOWMEM=1 LADDER_MMAP=1 LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1
  export LADDER_DEAD=report LADDER_REVIVE=1 ARCH_TIME=1 ARCH_NO_REF=1 LADDER_STAGE_THREADS=4
  export LADDER_HEAD_KIND=concat_geometric3 DM_REF_TOTAL=12000 LADDER_TARGET_PURE=1 LADDER_EMB_STORE=a DM_DATA=smoke_g3_nb
  export LADDER_MAP_CACHE_NEED_GB=1 LADDER_MAP_CACHE_CAP_GB=20
}
# run NAME [cache]: one training; its width is the master_raw of output/train_NAME.json
run() {
  local N=$T$1; clean_env; common
  export DM_TAG=MIX$N STAGED_OUT=output/train_$N.json LADDER_MMAP_DIR=$L/map_$1
  [ "${2:-}" = cache ] && export LADDER_MAP_CACHE=$ROOT
  [ -n "${3:-}" ] && export LADDER_RESUME=output/models/${N}_resume.pt
  $PY -B -u $CODE/stage_mixture.py > logs/ctest_$N.log 2>&1
}
width() { $PY -B -c "import json, sys; d = json.load(open(sys.argv[1])); d = d if 'master' in d else list(d.values())[0]; print(repr(d['master_raw']))" output/train_$T$1.json 2>/dev/null; }
say() { echo "--- $1: exit $2, width $(width $1); $(grep -h 'map cache:' logs/ctest_$T$1.log | tr '\n' ' ')"; }
run A; say A $?; WA=$(width A)
run B cache & PB=$!; sleep 2; run C cache & PC=$!; wait $PB; rB=$?; wait $PC; rC=$?; say B $rB; say C $rC
run D cache; say D $?
F=$(ls $ROOT/*/aux_*.npz | head -1); echo "--- truncating $F"; truncate -s 100 "$F"
run E cache; say E $?
rm -rf $ROOT/*/
( clean_env; common; export DM_TAG=MIX${T}G STAGED_OUT=output/train_${T}G.json LADDER_MMAP_DIR=$L/map_G LADDER_MAP_CACHE=$ROOT \
  LADDER_RESUME=output/models/${T}G_resume.pt; exec $PY -B -u $CODE/stage_mixture.py > logs/ctest_${T}G.log 2>&1 ) & PG=$!
for i in $(seq 1 3000); do ls $ROOT/*.tmp.*/f_*.npy > /dev/null 2>&1 && break; sleep 0.1; done   # the first run written
kill -TERM $PG; wait $PG; rG=$?
echo "--- G: exit $rG; $(grep -h 'map cache:\|SIGTERM' logs/ctest_${T}G.log | tr '\n' ' '); left: $(ls -d $ROOT/*.tmp.* 2>/dev/null)"
run H cache; say H $?
ok=1; for x in B C D E H; do [ "$(width $x)" = "$WA" ] && [ -n "$WA" ] || ok=0; done
grep -q "map cache: building" logs/ctest_${T}B.log logs/ctest_${T}C.log && grep -q "map cache: reusing" logs/ctest_${T}B.log logs/ctest_${T}C.log || ok=0
grep -q "map cache: reusing .*(waited 0 s)" logs/ctest_${T}D.log || ok=0
grep -q "map cache: removing .*invalid" logs/ctest_${T}E.log && grep -q "map cache: building" logs/ctest_${T}E.log || ok=0
[ "$rG" = 143 ] && grep -q "map cache: removing .*tmp" logs/ctest_${T}H.log && grep -q "map cache: built" logs/ctest_${T}H.log || ok=0
[ $ok = 1 ] && echo "MAP CACHE TEST PASSED: widths equal ($WA), build/wait/reuse/invalid/killed-build all as intended" \
            || echo "MAP CACHE TEST FAILED (logs/ctest_${T}*.log)"
rm -rf output/models/*${T}* output/train_${T}*.json $L/map_* $ROOT; [ "$L" = /tmp/bassi_ctest_$JOB ] && rm -rf $L
[ $ok = 1 ]
