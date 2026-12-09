#!/bin/bash
# One Pythia run of the released head `MIX26`: write the card, run Pythia 8.317 from CVMFS, extract, drop the HepMC.
# usage: gen_stageP.sh <rid> <alphas_fsr> <ptmin> <alund> <blund> <sigma_pt> <prob_s_ud> <prob_qq_q> <meson_ud_vector> <events>
set -e
rid=$1; as=$2; pt=$3; al=$4; bl=$5; sg=$6; su=$7; qq=$8; uv=$9; ev=${10}
# GEN_SEED gives a run extra, independent events at the same parameters (the default, the run id,
# is the published recipe).
seed=${GEN_SEED:-$rid}
[ $# -eq 10 ] || { echo "BAD ARGC $# (want 10) for rid=$rid"; exit 2; }
chk() { awk -v v="$2" -v lo="$3" -v hi="$4" -v n="$1" \
  'BEGIN{ if (v+0<lo || v+0>hi) { printf "BAD %s=%s, expected [%g,%g]\n", n, v, lo, hi; exit 1 } }' || exit 2; }
chk ALPHAS_FSR "$as" 0.10 0.17 ; chk PTMIN "$pt" 0.1 2.0 ; chk ALUND "$al" 0.1 2.0
chk BLUND "$bl" 0.2 2.0 ; chk SIGMA_PT "$sg" 0.1 0.8 ; chk PROB_S_UD "$su" 0.05 0.6
chk PROB_QQ_Q "$qq" 0.01 0.4 ; chk MESON_UD_VECTOR "$uv" 0.05 1.5 ; chk EVENTS "$ev" 100 5000000
# Generator environment, pinned (pythia_env.sh, run inside the EL9 container of README.md).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/pythia_env.sh" || exit 1
# Where runs and extracted data go. Defaults to the working directory.
BASE=${STAGEP_BASE:-$PWD}; DATA=${STAGEP_DATA:-$BASE/data}; rd=$BASE/runs/run_${rid}_s$seed
mkdir -p "$rd" "$DATA"; cd "$rd"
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
python3 "$HERE/pythia_ee.py" card.cmnd events.hepmc $ev partons.txt > pythia.log 2>&1 || { echo "PYTHIA FAIL $rid"; tail -5 pythia.log; exit 1; }
grep -q "PYTHIA_EE accepted $ev " pythia.log || { echo "PYTHIA SHORT $rid"; tail -3 pythia.log; exit 1; }
python3 "$HERE/extract_particles_full_flavor.py" --input events.hepmc --output $DATA/particles_full_${rid}.npz --fmt hepmc3 --no-parton > extract.log 2>&1 || { echo "EXTRACT FAIL $rid"; tail -5 extract.log; exit 1; }
# the record of Pythia has no partons, so the end-of-shower partons pythia_ee.py wrote give tau_parton
python3 "$HERE/add_parton_tau.py" $DATA/particles_full_${rid}.npz partons.txt "$HERE" > parton.log 2>&1 || { echo "PARTON FAIL $rid"; tail -5 parton.log; exit 1; }
# The event shapes leave out the photons radiated by the beams. Pythia writes them with px = py = 0
# exactly, so filter_beam.py drops them from the record and the shapes are computed with nothing
# further removed, as for the paper's Pythia runs.
python3 "$HERE/filter_beam.py" events.hepmc events_nb.hepmc > filter.log 2>&1 || { echo "FILTER FAIL $rid"; tail -3 filter.log; exit 1; }
python3 "$HERE/compute_shapes_only.py" --input events_nb.hepmc --output-dir $DATA --run-id $rid --fmt hepmc3 --beam-photons keep > shapes.log 2>&1 || { echo "SHAPES FAIL $rid"; tail -5 shapes.log; exit 1; }
rm -f events.hepmc events_nb.hepmc partons.txt
echo "done $rid seed $seed (as=$as pt=$pt al=$al bl=$bl sg=$sg su=$su qq=$qq uv=$uv) $(tail -1 filter.log)"
