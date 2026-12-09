#!/usr/bin/env python3
"""The generator-dependent review numbers of the final chapter for G generators (lmx_pythia, app/): the moment pulls
before and after matching (MomResid*) and the moment-set check (MomSetChangeMax), at the central point.

The G = 2 values (review_numbers.tex) came from ~/lmx_rerun_state/jesse_max_1128/thrust (summarize.py, study.py):
  MomResid<G>Before  the largest |pull| of the fourteen moments under generator g's own weights before matching,
                     (m_g - c)/sd, sd the floored Sigma_c (sqrt(diag sigma + (floor_rel c)^2)), m_g the window mean
  MomResidAfter      the same after matching, largest over the generators (written as an upper bound, one digit up)
  MomSetChangeMax    the largest change of the window bins (0.05-0.30, DELPHI's hadron level, mixture at the centre)
                     when the moment sets le2, le3, le5, le6 of variants.pkl (5, 9, 20, 27 moments) are imposed instead
                     of the fourteen
Here per generator with g3lib (each generator's weights at its own parameters, its own factors, the mixture with the
shares at the centre). At G = 2 on the released MIX17 inputs it reproduces 0.79, 2.19, 0.0013 and 0.298.

    python review_g.py --export E --reference R [--ae E] --targets T --factors F --variants variants.pkl \\
        [--central 26 values] --out review_<TAG>.json [--tex review_<TAG>.tex]
"""
import argparse, json, math, pickle, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g3lib as L
from gentune import mixture
from gentune.maxent import Targets, load_targets

NAME = dict(sherpa='Sherpa', herwig='Herwig', pythia='Pythia')
SETS = ('le2', 'le3', 'le5', 'le6')


def make_targets(T):
    """study.make_targets."""
    return Targets(T['names'], T['c'], T['sigma'], (0.05, 1.0/3.0), variations=T['variations'], floor_rel=0.002,
                   powers=T['powers'], rate=T['rate'], rate_variations=T['rate_variations'])


def up1(x):
    """An upper bound with one significant digit (0.00132 -> 0.002)."""
    e = math.floor(math.log10(x)); return math.ceil(x/10**e)*10**e


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--export', required=True); p.add_argument('--reference', required=True); p.add_argument('--ae')
    p.add_argument('--targets', required=True); p.add_argument('--factors', required=True)
    p.add_argument('--variants', required=True); p.add_argument('--central'); p.add_argument('--out', required=True)
    p.add_argument('--tex')
    a = p.parse_args()
    mix = L.Mixture(a.export); gs = mix.gens; G = mix.G
    base = load_targets(a.targets)
    ref = L.Reference(a.reference, a.ae or a.reference, mix.heads[gs[0]], base)
    if a.central:
        theta = np.array([float(v) for v in a.central.split(',')])
    else:
        from gentune import axes
        theta = axes.default('MIX17')
    assert np.allclose(mix.xi(theta), 1/G)
    xibar = np.full(G, 1/G); fac = L.factor_vectors(a.factors, gs)
    w0 = mix.weights(ref.A, theta)
    sd = np.sqrt(np.diag(base.sigma) + (base.floor_rel*base.c)**2)
    pull = lambda w: ((w[ref.inwin] @ ref.F)/w[ref.inwin].sum() - base.c)/sd
    w14, info14 = mixture.impose(w0, ref.inwin, ref.F, base)
    assert all(i['converged'] for i in info14.values())
    before = {g: float(np.max(np.abs(pull(w0[g])))) for g in gs}
    after = {g: float(np.max(np.abs(pull(w14[g])))) for g in gs}
    internal = (ref.lo >= .05 - 1e-12) & (ref.hi <= .30 + 1e-12); H = slice(7, 27)
    mixed = lambda w: sum(xibar[k]*ref.predict(w[g])*fac[g] for k, g in enumerate(gs))[H][internal]
    m14 = mixed(w14)
    V = pickle.load(open(a.variants, 'rb'))['V']
    change = {}
    for n in SETS:
        calc = make_targets(V[n]); inwin, F = calc.functions(ref.tau)
        assert np.array_equal(inwin, ref.inwin)
        w, info = mixture.impose(w0, inwin, F, calc)
        assert all(i['converged'] for i in info.values()), n
        change[n] = dict(moments=len(V[n]['names']), window_change_pct=float(100*np.max(np.abs(mixed(w)/m14 - 1))))
        print(n, change[n], flush=True)
    res = dict(generators=gs, theta=theta.tolist(), pulls14_before=before, pulls14_after=after, moment_sets=change,
               export=str(Path(a.export).resolve()), targets=str(Path(a.targets).resolve()), factors=str(Path(a.factors).resolve()))
    mac = {f'MomResid{NAME[g]}Before': f'{before[g]:.1f}' for g in gs}
    mac['MomResidAfter'] = f'{up1(max(after.values())):g}'
    mac['MomSetChangeMax'] = f'{max(c["window_change_pct"] for c in change.values()):.1f}'
    res['macros'] = mac
    Path(a.out).write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(mac))
    if a.tex:
        Path(a.tex).write_text(f'% written by app/review_g.py ({G} generators: {", ".join(gs)})\n'
                               + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))


if __name__ == '__main__':
    main()
