#!/bin/bash
#SBATCH -p preq,amdpreq,gpupreq
#SBATCH -c 12
#SBATCH --mem=40G
#SBATCH -t 03:00:00
#SBATCH -J lmx_g3_ncvt
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3/logs/%x_%j.out
# g3sec3/nconv3: test of the map cache (g3sec3/MAPCACHE.md) and of a forced stop-and-restart with it, on the nconv3 code
# (train/r2_ladder.py with the dctr preemption and map-cache patches and the snapshot option), on the mixture smoke set
# (dctr/work/smoke_g3_nb, read only), the head of the NCV3 trainings (geometric3), 2 members, 40 steps, CPU only, the
# cache in this job's /local1 directory. Every training must give the width of the one without the cache bit for bit:
#   A  no cache, no resume                         (reference)
#   B  cache, C started 2 s later                   (one builds, the other waits on the lock, then reuses)
#   D  cache again, with the step-40 snapshot (the only checkpoint at 40 steps)       (reuses at once; the snapshot changes nothing)
#   R  cache and resume file (every 10 member steps), stopped as by SIGTERM at member 1 step 25 (exit 75), then
#   R2 the same training restarted                  (reuses the map, continues every member from its own step)
set -uo pipefail
export CUDA_VISIBLE_DEVICES=
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -c "import torch, sys; sys.exit(0 if torch.cuda.device_count() == 0 else 1)" \
  || { echo "a GPU is visible to this CPU-only job: stop"; exit 3; }
N3=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3; CODE=$N3/train; W=$N3/ctest
mkdir -p $W/output/models $W/logs; cd $W || exit 2
[ -e smoke_g3_nb ] || ln -s /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr/work/smoke_g3_nb smoke_g3_nb
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
JOB=${SLURM_JOB_ID:-x}; L=/local1/${SLURM_JOB_USER:-$USER}/$JOB; [ -d "$L" ] && [ -w "$L" ] || L=/tmp/bassi_ncvt_$JOB
ROOT=$L/mcache; T=ncvt$JOB; mkdir -p $L
echo "=== nconv3 map cache test on $(hostname -s), code md5 $(md5sum < $CODE/r2_ladder.py | cut -c1-8), root $ROOT, $(date)"
clean_env() { unset $(compgen -e | grep -E "^(LADDER_|DM_|ARCH_)|^STAGE._(DATA|CSV)$|^STAGED_OUT$"); }
common() {
  export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 BEAM_PHOTONS=remove LADDER_FAST_HIST=1 OMP_NUM_THREADS=4
  export LADDER_ENS=2 LADDER_K=8 LADDER_STEPS=40 LADDER_CKPT_EVERY=20 LADDER_SEED_OFFSET=0 LADDER_ACT=silu
  export LADDER_EMB_SCALE=auto LADDER_LR=1e-3 LADDER_LOWMEM=1 LADDER_MMAP=1 LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1
  export LADDER_DEAD=report LADDER_REVIVE=1 LADDER_STAGE_THREADS=4
  export LADDER_HEAD_KIND=geometric3 DM_REF_TOTAL=12000 LADDER_TARGET_PURE=1 LADDER_EMB_STORE=a DM_DATA=smoke_g3_nb
  export LADDER_MAP_CACHE_NEED_GB=1 LADDER_MAP_CACHE_CAP_GB=20
}
# run NAME [cache] [resume] [extra env...]: one training; its width is the master_raw of output/train_NAME.json
run() {
  local N=$T$1 c=${2:-} r=${3:-}; shift; shift; shift
  clean_env; common
  export DM_TAG=MIX$N STAGED_OUT=output/train_$N.json LADDER_MMAP_DIR=$L/map_$N
  [ "$c" = cache ] && export LADDER_MAP_CACHE=$ROOT
  [ "$r" = resume ] && export LADDER_RESUME=output/models/${N}_resume.pt LADDER_RESUME_EVERY=10
  for e in "$@"; do export "$e"; done
  $PY -B -u $CODE/stage_mixture.py >> logs/ctest_$N.log 2>&1
}
width() { $PY -B -c "import json, sys; d = json.load(open(sys.argv[1])); d = d if 'master' in d else list(d.values())[0]; print(repr(d['master_raw']))" output/train_$T$1.json 2>/dev/null; }
say() { echo "--- $1: exit $2, width $(width $1); $(grep -h 'map cache:\|STOPPED\|RESUMED\|snapshot' logs/ctest_$T$1.log | tr '\n' ' ')"; }
run A "" ""; say A $?; WA=$(width A)
run B cache "" & PB=$!; sleep 2; run C cache "" & PC=$!; wait $PB; rB=$?; wait $PC; rC=$?; say B $rB; say C $rC
run D cache "" LADDER_SNAPSHOT_STEPS=40; say D $?
run R cache resume LADDER_TEST_STOP=1:25; rR=$?; echo "--- R (stopped): exit $rR; $(grep -h 'map cache:\|STOPPED' logs/ctest_${T}R.log | tr '\n' ' ')"
run R cache resume; say R $?
ok=1; for x in B C D R; do [ "$(width $x)" = "$WA" ] && [ -n "$WA" ] || { ok=0; echo "width of $x differs"; }; done
grep -q "map cache: building" logs/ctest_${T}B.log logs/ctest_${T}C.log && grep -q "map cache: reusing" logs/ctest_${T}B.log logs/ctest_${T}C.log || { ok=0; echo "build/wait wrong"; }
grep -q "map cache: reusing .*(waited 0 s)" logs/ctest_${T}D.log && [ -s output/models/MIX${T}D_step40.pt ] || { ok=0; echo "D wrong"; }
[ "$rR" = 75 ] && grep -q "STOPPED at member 1 step 25" logs/ctest_${T}R.log && [ "$(grep -c 'map cache: reusing' logs/ctest_${T}R.log)" = 2 ] \
  && grep -q "RESUMED .*members inside the next segment" logs/ctest_${T}R.log || { ok=0; echo "stop/restart wrong"; }
[ $ok = 1 ] && echo "NCONV3 MAP CACHE TEST PASSED: widths equal ($WA); build, wait, reuse, snapshot, stop and restart with reuse as intended" \
            || echo "NCONV3 MAP CACHE TEST FAILED (ctest/logs/ctest_${T}*.log)"
rm -rf output/models/*${T}* output/train_${T}*.json $L/map_* $ROOT; [ "$L" = /tmp/bassi_ncvt_$JOB ] && rm -rf $L
[ $ok = 1 ]
