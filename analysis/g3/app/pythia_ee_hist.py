#!/usr/bin/env python3
"""pythia_ee.py (lmx_runs/pythia/scripts) with the decays of the long-lived hadrons kept in the record (lmx_pythia app/).
    pythia_ee_hist.py <card.cmnd> <out.hepmc> <nevents> <partons.txt>
The same run as pythia_ee.py (parton level first, then forceHadronLevel on the same event), and the same final state
out of the beam vertex, except that every decayed hadron of the species conv_process.py undoes (K0S, Lambda, Sigma+,
Sigma-, Xi0, Xi-, Omega- and their antiparticles: c tau between 10 mm and 299.79 mm) is written with status 2 and its
own end vertex, out of which come the final-state particles and the long-lived hadrons it decayed into (through any
shorter-lived intermediate hadron, e.g. a pi0). pythia_ee.py writes the final state only, so conv_process.py found
nothing to undo in the DELPHI-convention sample (its col columns equal the plain ones); with this record its col
columns rebuild the training convention on the same events, as for Sherpa and Herwig."""
import sys
import pythia8
import pyHepMC3
from pyHepMC3 import HepMC3 as hm
LONG = {310, 3122, 3222, 3112, 3322, 3312, 3334}         # conv_process.LONG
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
nacc = ntry = nfail = nlong = 0


def long_parent(ev, i):
    """The nearest decayed long-lived hadron up the single-mother decay chain of particle i, or 0."""
    cur = i
    while True:
        q = ev[cur]; m1, m2 = q.mother1(), q.mother2()
        if m1 <= 0 or (m2 != 0 and m2 != m1) or not ev[m1].isHadron():
            return 0
        if ev[m1].idAbs() in LONG:
            return m1
        cur = m1


def gp(q, status):
    p = hm.GenParticle(hm.FourVector(q.px(), q.py(), q.pz(), q.e()), q.id(), status)
    p.set_generated_mass(q.m())
    return p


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
        v.add_particle_in(gp(ev[ib], 4))
    longs = [i for i in range(ev.size()) if ev[i].idAbs() in LONG and not ev[i].isFinal() and ev[i].isHadron()]
    hp = {i: gp(ev[i], 2) for i in longs}
    kids = {i: [] for i in longs}
    for i in longs:
        m = long_parent(ev, i)
        (kids[m].append(hp[i]) if m else v.add_particle_out(hp[i]))
    for i in range(ev.size()):
        q = ev[i]
        if q.isFinal():
            m = long_parent(ev, i)
            (kids[m].append(gp(q, 1)) if m else v.add_particle_out(gp(q, 1)))
    hev.add_vertex(v)
    for i in longs:                                       # parents before daughters (record order)
        vl = hm.GenVertex()
        vl.add_particle_in(hp[i])
        for p in kids[i]:
            vl.add_particle_out(p)
        hev.add_vertex(vl)
    nlong += len(longs)
    ws = hev.weights()
    if len(ws) == 0:
        ws.append(1.0)
    w.write_event(hev)
    nacc += 1
w.close()
part.close()
py.stat()
print(f'PYTHIA_EE accepted {nacc} tries {ntry} hadronization failures {nfail} long-lived decays kept {nlong}')
