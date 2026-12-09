#!/bin/bash
# lmx_pythia validation, one chunk, inside the container: val_one.sh <set> <seed> <events>
#  pa: Monash, the production card (ISR on, c tau > 10 mm stable)         -> conv_process.py tables (convention a)
#  pc: Monash, ISR on, hadrons with lifetimes below 1 ns decayed (DELPHI) -> conv_process.py tables (convention c)
#  pd: Monash, ISR off, 1 ns decays                                       -> Rivet DELPHI_1996_S3430090 (charged-particle thrust, d11-x01-y01)
set=$1; seed=$2; ev=$3
R=/mnt/beegfs/bassi/reweighting; P=$R/lmx_runs/pythia; C=$R/lmx_phaseA/conventions/scripts
OUT=$P/val/$set; mkdir -p $OUT
[ -f $OUT/done_$seed ] && { echo "skip $set $seed"; exit 0; }
rd=$VAL_LOCAL/${set}_$seed; rm -rf $rd; mkdir -p $rd; cd $rd || exit 1
source $P/scripts/pythia_env.sh >/dev/null || { echo "ENV FAIL"; exit 1; }
case $set in pa) isr=on; tau=10. ;; pc) isr=on; tau=299.792458 ;; pd) isr=off; tau=299.792458 ;; esac
cat > card.cmnd <<CARD
Beams:idA = 11
Beams:idB = -11
Beams:eCM = 91.2
WeakSingleBoson:ffbar2gmZ = on
23:onMode = off
23:onIfAny = 1 2 3 4 5
PDF:lepton = $isr
SpaceShower:QEDshowerByL = off
ParticleDecays:limitTau0 = on
ParticleDecays:tau0Max = $tau
Random:setSeed = on
Random:seed = $seed
Next:numberCount = 0
Tune:ee = 7
CARD
python3 $P/scripts/pythia_ee.py card.cmnd events.hepmc $ev partons.txt > pythia.log 2>&1 || { echo "PYTHIA FAIL $set $seed"; tail -3 pythia.log; exit 1; }
[ $seed = 1 ] && { cp card.cmnd $OUT/card.cmnd; grep -A200 "Changed Settings" pythia.log | head -60 > $OUT/changed_settings.txt; }
if [ $set = pd ]; then
  rivet -q -a DELPHI_1996_S3430090 -o $OUT/rivet_$seed.yoda events.hepmc > rivet.log 2>&1 || { echo "RIVET FAIL $set $seed"; tail -3 rivet.log; }
else
  python3 $C/conv_process.py --input events.hepmc --fmt hepmc3 --out $OUT/chunk_$seed.npz --tally $OUT/chunk_$seed.json \
    --pipeline-dir $R/gen > conv.log 2>&1 || { echo "CONV FAIL $set $seed"; tail -3 conv.log; exit 1; }
fi
touch $OUT/done_$seed; cd /; rm -rf $rd; echo "done $set $seed"
