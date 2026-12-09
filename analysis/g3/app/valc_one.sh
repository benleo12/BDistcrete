#!/bin/bash
# lmx_pythia app/: one chunk of the Pythia DELPHI-convention sample with the long-lived decays in the record
# (scripts/val_one.sh, set pc, with pythia_ee_hist.py): valc_one.sh <seed> <events> -> app/val/pch/chunk_<seed>.{npz,json}
seed=$1; ev=$2
R=/mnt/beegfs/bassi/reweighting; P=$R/lmx_runs/pythia; C=$R/lmx_phaseA/conventions/scripts
OUT=${PCH_OUT:-$P/app/val/pch}; mkdir -p $OUT
[ -f $OUT/done_$seed ] && { echo "skip $seed"; exit 0; }
rd=$VAL_LOCAL/pch_$seed; rm -rf $rd; mkdir -p $rd; cd $rd || exit 1
source $P/scripts/pythia_env.sh >/dev/null || { echo "ENV FAIL"; exit 1; }
cat > card.cmnd <<CARD
Beams:idA = 11
Beams:idB = -11
Beams:eCM = 91.2
WeakSingleBoson:ffbar2gmZ = on
23:onMode = off
23:onIfAny = 1 2 3 4 5
PDF:lepton = on
SpaceShower:QEDshowerByL = off
ParticleDecays:limitTau0 = on
ParticleDecays:tau0Max = 299.792458
Random:setSeed = on
Random:seed = $seed
Next:numberCount = 0
Tune:ee = 7
CARD
python3 $P/app/pythia_ee_hist.py card.cmnd events.hepmc $ev partons.txt > pythia.log 2>&1 || { echo "PYTHIA FAIL $seed"; tail -3 pythia.log; exit 1; }
[ $seed = 1001 ] && cp card.cmnd $OUT/card.cmnd
tail -1 pythia.log > $OUT/pythia_$seed.txt
python3 $C/conv_process.py --input events.hepmc --fmt hepmc3 --out $OUT/chunk_$seed.npz --tally $OUT/chunk_$seed.json \
  --pipeline-dir $R/gen > conv.log 2>&1 || { echo "CONV FAIL $seed"; tail -3 conv.log; exit 1; }
touch $OUT/done_$seed; cd /; rm -rf $rd; echo "done $seed"
