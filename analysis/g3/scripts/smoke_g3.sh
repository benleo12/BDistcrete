#!/bin/bash
# smoke test of the three-generator head on 6 runs (fake Pythia = relabelled Sherpa runs), login node, tiny budget
cd /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run
unset $(compgen -e | grep -E "^(LADDER_|DM_)")
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
export PYTHONDONTWRITEBYTECODE=1 BEAM_PHOTONS=remove OMP_NUM_THREADS=4 LADDER_FAST_HIST=1
common() { export LADDER_ENS=2 LADDER_K=8 LADDER_STEPS=300 LADDER_SEED_OFFSET=0 LADDER_ACT=silu LADDER_EMB_SCALE=auto LADDER_LR=1e-3 \
  LADDER_LOWMEM=1 LADDER_MMAP=1 LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1 LADDER_TARGET_PURE=1 LADDER_DEAD=report LADDER_REVIVE=1 \
  LADDER_HEAD_KIND=geometric3 LADDER_EMB_STORE=a DM_REF_TOTAL=12000 DM_DATA=smoke_g3_nb; }
common
export DM_TAG=MIXsmokeG3 STAGED_OUT=output/train_smokeG3.json LADDER_RESUME=output/models/MIXsmokeG3_resume.pt
export LADDER_MMAP_DIR=/tmp/bassi_mmap_smokeG3_$$; trap "rm -rf /tmp/bassi_mmap_smokeG3_$$ /tmp/bassi_mmap_smokeG3sc_$$" EXIT
nice -n 19 $PY -B -u stage_mixture.py || { echo SMOKE TRAIN FAILED; exit 3; }
rm -rf $LADDER_MMAP_DIR
unset $(compgen -e | grep -E "^(LADDER_|DM_)|^STAGED_OUT$"); common
export LADDER_SCORE_FROM=output/models/MIXsmokeG3_trunk.pt LADDER_SCORE_T=1.0 LADDER_SCORE_LIGHT=1 LADDER_TRAINED_RESULT=
export DM_TAG=MIXsmokeG3sc STAGED_OUT=output/score_smokeG3.json LADDER_MMAP_DIR=/tmp/bassi_mmap_smokeG3sc_$$
nice -n 19 $PY -B -u stage_mixture.py || { echo SMOKE SCORE FAILED; exit 3; }
echo SMOKE OK
