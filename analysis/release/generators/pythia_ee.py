#!/usr/bin/env python3
"""e+e- -> hadrons with Pythia 8 for the reweighting study.
    pythia_ee.py <card.cmnd> <out.hepmc> <nevents> <partons.txt>
Runs the parton level first (HadronLevel:all = off), writes the end-of-shower quarks and gluons of
every event to partons.txt (one line per event: n, then px py pz of each), then hadronizes the
same event (forceHadronLevel) and writes a compact HepMC3 record: the two beams (status 4) into
one vertex and every final-state particle (status 1) out of it. That is all the extraction
(status-1 particles), the shapes code and Rivet (beams and final state) read."""
import sys
import pythia8
import pyHepMC3
from pyHepMC3 import HepMC3 as hm
card, out, nev, ptxt = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
py = pythia8.Pythia("", False)
if not py.readFile(card):
    sys.exit('cannot read ' + card)
py.readString('HadronLevel:all = off')
if not py.init():
    sys.exit('Pythia init failed')
run = hm.GenRunInfo()
run.set_weight_names(pyHepMC3.std.vector_std_string(['Default']))
w = hm.WriterAscii(out, run)
part = open(ptxt, 'w')
nacc = ntry = nfail = 0
while nacc < nev:
    ntry += 1
    if ntry > 2*nev + 1000:
        sys.exit('too many failures')
    if not py.next():
        continue
    ev = py.event
    pp = []
    for i in range(ev.size()):
        q = ev[i]
        if q.isFinal() and (q.idAbs() <= 6 or q.id() == 21):
            pp.append((q.px(), q.py(), q.pz()))
    if not py.forceHadronLevel():
        nfail += 1
        continue
    part.write(str(len(pp)) + ''.join(' %.10g %.10g %.10g' % t for t in pp) + '\n')
    ev = py.event
    hev = hm.GenEvent(run, hm.Units.GEV, hm.Units.MM)
    hev.set_event_number(nacc)
    v = hm.GenVertex()
    for ib in (1, 2):
        b = ev[ib]
        p = hm.GenParticle(hm.FourVector(b.px(), b.py(), b.pz(), b.e()), b.id(), 4)
        p.set_generated_mass(b.m())
        v.add_particle_in(p)
    for i in range(ev.size()):
        q = ev[i]
        if q.isFinal():
            p = hm.GenParticle(hm.FourVector(q.px(), q.py(), q.pz(), q.e()), q.id(), 1)
            p.set_generated_mass(q.m())
            v.add_particle_out(p)
    hev.add_vertex(v)
    ws = hev.weights()
    if len(ws) == 0:
        ws.append(1.0)
    w.write_event(hev)
    nacc += 1
w.close()
part.close()
py.stat()
print(f'PYTHIA_EE accepted {nacc} tries {ntry} hadronization failures {nfail}')
