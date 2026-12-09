#!/bin/bash
# One Pythia run (stage P): write the card, run Pythia 8.317 from CVMFS at the Z pole, extract,
# drop the HepMC. Mirrors gen/gen_stageE.sh (Sherpa) and gen/gen_stageF.sh (Herwig).
# usage: gen_stageP.sh <rid> <alphas_fsr> <ptmin> <alund> <blund> <sigma_pt> <prob_s_ud> <prob_qq_q> <meson_ud_vector> <events>
# Writes $STAGEP_DATA/particles_full_<rid>.npz (as gen/data_*) and $STAGEP_DATA_NB/shapes_run_<rid>.csv
# (beam photons removed, as gen/data_*_nb) with the npz linked next to it.
set -e
rid=$1; as=$2; pt=$3; al=$4; bl=$5; sg=$6; su=$7; qq=$8; uv=$9; ev=${10}
seed=${GEN_SEED:-$rid}
[ $# -eq 10 ] || { echo "BAD ARGC $# (want 10) for rid=$rid"; exit 2; }
chk() { awk -v v="$2" -v lo="$3" -v hi="$4" -v n="$1" \
  'BEGIN{ if (v+0<lo || v+0>hi) { printf "BAD %s=%s, expected [%g,%g]\n", n, v, lo, hi; exit 1 } }' || exit 2; }
chk ALPHAS_FSR "$as" 0.10 0.17 ; chk PTMIN "$pt" 0.1 2.0 ; chk ALUND "$al" 0.1 2.0
chk BLUND "$bl" 0.2 2.0 ; chk SIGMA_PT "$sg" 0.1 0.8 ; chk PROB_S_UD "$su" 0.05 0.6
chk PROB_QQ_Q "$qq" 0.01 0.4 ; chk MESON_UD_VECTOR "$uv" 0.05 1.5 ; chk EVENTS "$ev" 100 5000000
P=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia
G=/mnt/beegfs/bassi/reweighting/gen
source "$P/scripts/pythia_env.sh" || exit 1
BASE=${STAGEP_BASE:-$PWD}; DATA=${STAGEP_DATA:?}; DATA_NB=${STAGEP_DATA_NB:?}; rd=$BASE/runs/run_${rid}_s$seed
mkdir -p "$rd" "$DATA" "$DATA_NB"; cd "$rd"
cat > card.cmnd <<CARD
! e+e- -> gamma*/Z -> q qbar (u, d, s, c, b) at 91.2 GeV, Monash tune
Beams:idA = 11
Beams:idB = -11
Beams:eCM = 91.2
WeakSingleBoson:ffbar2gmZ = on
23:onMode = off
23:onIfAny = 1 2 3 4 5
! initial-state radiation from the lepton PDF only, as Sherpa and Herwig: the two beam-remnant photons
! lie exactly along the beam; no QED shower off the incoming leptons
PDF:lepton = on
SpaceShower:QEDshowerByL = off
! stable-particle convention of the other generators: every hadron with c tau > 10 mm undecayed
ParticleDecays:limitTau0 = on
ParticleDecays:tau0Max = 10.
Random:setSeed = on
Random:seed = $seed
Next:numberCount = 0
Next:numberShowEvent = 0
Next:numberShowInfo = 0
Next:numberShowProcess = 0
Init:showChangedParticleData = off
! the tune first (it resets the parameters), then the eight parameters of the design
Tune:ee = 7
TimeShower:alphaSvalue = $as
TimeShower:pTmin = $pt
StringZ:aLund = $al
StringZ:bLund = $bl
StringPT:sigma = $sg
StringFlav:probStoUD = $su
StringFlav:probQQtoQ = $qq
StringFlav:mesonUDvector = $uv
CARD
python3 "$P/scripts/pythia_ee.py" card.cmnd events.hepmc $ev partons.txt > pythia.log 2>&1 || { echo "PYTHIA FAIL $rid"; tail -5 pythia.log; exit 1; }
grep -q "PYTHIA_EE accepted $ev " pythia.log || { echo "PYTHIA SHORT $rid"; tail -3 pythia.log; exit 1; }
python3 "$G/extract_particles_full_flavor.py" --input events.hepmc --output $DATA/particles_full_${rid}.npz --fmt hepmc3 --no-parton > extract.log 2>&1 || { echo "EXTRACT FAIL $rid"; tail -5 extract.log; exit 1; }
python3 "$P/scripts/add_parton_tau.py" $DATA/particles_full_${rid}.npz partons.txt "$G" > parton.log 2>&1 || { echo "PARTON FAIL $rid"; tail -5 parton.log; exit 1; }
# Only the photon-free shapes are kept: the photon-inclusive shapes files of Sherpa and Herwig were removed
# in the Nov 11 cleanup, so every training and scoring on these data reads the _nb shapes (BEAM_PHOTONS=remove).
python3 "$P/scripts/filter_beam.py" events.hepmc events_nb.hepmc > filter.log 2>&1 || { echo "FILTER FAIL $rid"; tail -3 filter.log; exit 1; }
rm -f events.hepmc
python3 "$G/compute_shapes_only.py" --input events_nb.hepmc --output-dir $DATA_NB --run-id $rid --fmt hepmc3 > shapes_nb.log 2>&1 || { echo "SHAPES_NB FAIL $rid"; tail -5 shapes_nb.log; exit 1; }
rm -f events_nb.hepmc partons.txt
ln -sfn $DATA/particles_full_${rid}.npz $DATA_NB/particles_full_${rid}.npz
echo "done $rid seed $seed (as=$as pt=$pt al=$al bl=$bl sg=$sg su=$su qq=$qq uv=$uv) $(tail -1 filter.log)"
