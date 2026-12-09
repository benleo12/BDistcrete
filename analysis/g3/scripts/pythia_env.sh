#!/bin/bash
# Pythia 8 from CVMFS, pinned, inside the EL9 container (same LCG view as gen/cvmfs_env.sh).
#   source pythia_env.sh
# LCG_109's view links pythia8.so to the 317-bd2a2 build; the build hash is pinned here so a
# different build of 8.317 cannot replace it silently.
LCG_VIEW=/cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc13-opt
PYTHIA_BUILD=317-bd2a2
[ -d "$LCG_VIEW" ] || { echo "pythia_env.sh: no LCG view at $LCG_VIEW"; return 1 2>/dev/null || exit 1; }
source "$LCG_VIEW/setup.sh" 2>/dev/null
export PY8=/cvmfs/sft.cern.ch/lcg/releases/MCGenerators/pythia8/$PYTHIA_BUILD/x86_64-el9-gcc13-opt
[ -d "$PY8" ] || { echo "pythia_env.sh: no Pythia build at $PY8"; return 1 2>/dev/null || exit 1; }
export PYTHIA8DATA=$PY8/share/Pythia8/xmldoc
export LD_LIBRARY_PATH=$PY8/lib:$LD_LIBRARY_PATH
