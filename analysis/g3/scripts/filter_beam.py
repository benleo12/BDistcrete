#!/usr/bin/env python3
"""Drop the beam photons from a HepMC3 ascii file: status-1 photons with px = py = 0 exactly.

Pythia (PDF:lepton = on, no QED shower off the leptons) writes its initial-state radiation as the
two beam-remnant photons, exactly along the beam, like Sherpa and Herwig. The photon-free
observables (D4 of the rerun) leave them out; for Sherpa and Herwig the stored-feature rule
beam_photons.py recovers them, here the generator record says so directly. Only P lines are
removed, so the output is for the pipeline parsers (status-1 particles), not for Rivet.
    filter_beam.py in.hepmc out.hepmc"""
import sys
src, dst = sys.argv[1], sys.argv[2]
n_ev = n_drop = 0
with open(src) as f, open(dst, 'w') as g:
    for line in f:
        if line.startswith('P '):
            q = line.split()
            if q[3] == '22' and q[9] == '1' and float(q[4]) == 0.0 and float(q[5]) == 0.0:
                n_drop += 1
                continue
        elif line.startswith('E '):
            n_ev += 1
        g.write(line)
print(f'filter_beam: {n_ev} events, {n_drop} beam photons removed ({n_drop/max(n_ev,1):.3f} per event)')
