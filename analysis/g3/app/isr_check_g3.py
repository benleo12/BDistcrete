#!/usr/bin/env python3
"""Pythia ISR check (lmx_pythia app/): b/a, the ISR-off hadron level against ours (a), at the Monash defaults, with
lmx_runs/conventions/make_factors.py's estimators unchanged, as the b_over_a of Sherpa and Herwig in factors.json.
  b  the d sample (val/pdh: ISR off, PDF:lepton = off, long-lived decays in the record) with the decays undone
  a  the a sample (../val/pa) pooled with the c sample's undone events (val/pch), as in make_factors_g3.py
Independent samples: r_ind for the means, the chunk tallies for the baryon count, bins_ind for the DELPHI bins.
Writes --out (json) and prints the seven means and the DELPHI thrust bins next to Sherpa's and Herwig's published b/a.

    python3 -B isr_check_g3.py --pythia-a ../val/pa --pythia-c val/pch --pythia-d val/pdh --out inputs/isr_check_g3.json
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, '/mnt/beegfs/bassi/reweighting/lmx_runs/conventions')
import make_factors as MF

SEVEN = ['one_minus_thrust', 'B_total', 'rho_heavy', 'P_win', 'tau_win', 'nch', 'nbaryon']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pythia-a', required=True); ap.add_argument('--pythia-c', required=True)
    ap.add_argument('--pythia-d', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--published', default='/mnt/beegfs/bassi/reweighting/lmx_runs/conventions/factors.json')
    ap.add_argument('--rivet', default='/mnt/beegfs/bassi/reweighting/maxent_code/rivet_ref')
    ap.add_argument('--targets', default='/mnt/beegfs/bassi/reweighting/maxent_code/output/thrust_targets_nlo_point.npz')
    a = ap.parse_args()
    pub = json.load(open(a.published))
    z = np.load(a.targets, allow_pickle=True)
    keys = [str(k) for k in z['keys']]; win = (float(z['window'][0]), float(z['window'][1]))
    ed = MF.yoda_table(f'{a.rivet}/DELPHI_1996_S3430090.yoda', 'DELPHI_1996_S3430090', 'd11-x01-y02', False)[0]
    Sa, CHa = MF.load(a.pythia_a); Sc, CHc = MF.load(a.pythia_c); Sd, CHd = MF.load(a.pythia_d)
    assert Sd['ncol'].sum() > 0, f'{a.pythia_d}: nothing undone (ncol = 0), the record has no long-lived decays'
    A = MF.pool(MF.variant(Sa, 'plain'), MF.variant(Sc, 'col'))
    B = MF.variant(Sd, 'col')
    EA, EB = MF.Obs(A, win, keys), MF.Obs(B, win, keys)
    means = {}
    for n in MF.MEANS:
        r, e = MF.r_ind(EB, EA, n); means[n] = dict(b_over_a=r, b_over_a_err=e)
    mA, eA = MF.tally_mean(CHa + CHc); mB, eB = MF.tally_mean(CHd); rb = mB/mA
    means['nbaryon'] = dict(b_over_a=rb, b_over_a_err=float(rb*np.hypot(eA/mA, eB/mB)))
    r, e, nB, nA = MF.bins_ind(B['tau'], A['tau'], ed)
    inside = (ed[:-1] >= win[0] - 1e-12) & (ed[1:] <= win[1] + 1e-12)
    below = ed[1:] <= win[0] + 1e-12
    out = dict(note=__doc__.split('\n')[0], samples=dict(a=int(len(A['tau'])), b=int(len(B['tau'])),
               a_dirs=[os.path.realpath(a.pythia_a), os.path.realpath(a.pythia_c)], b_dir=os.path.realpath(a.pythia_d)),
               window=win, means=means,
               delphi_y02=dict(lo=ed[:-1].tolist(), hi=ed[1:].tolist(), b_over_a=[MF.clean(x) for x in r],
                               b_over_a_err=[MF.clean(x) for x in e], inside_window=inside.tolist(), below_window=below.tolist(),
                               events_a=nA.astype(int).tolist(), events_b=nB.astype(int).tolist()))
    json.dump(out, open(a.out, 'w'), indent=1, allow_nan=False)
    print(f"samples: a {out['samples']['a']}, b {out['samples']['b']} events")
    print('means: b/a - 1 in percent (Pythia +- error | Sherpa | Herwig)')
    for n in SEVEN:
        p = means[n]; s = pub['sherpa']['means'][n]; h = pub['herwig']['means'][n]
        print(f"  {n:16s} {100*(p['b_over_a']-1):+7.3f} +- {100*p['b_over_a_err']:.3f} | {100*(s['b_over_a']-1):+7.3f} | "
              f"{100*(h['b_over_a']-1):+7.3f}")
    print('DELPHI bins: lo hi | Pythia b/a - 1 (pull) | Sherpa | Herwig')
    S, H = pub['sherpa']['delphi_y02'], pub['herwig']['delphi_y02']
    for i in range(len(r)):
        tag = 'in ' if inside[i] else ('low' if below[i] else 'out')
        print(f"  {tag} {ed[i]:.3f} {ed[i+1]:.3f} | {100*(r[i]-1):+6.2f}% ({(r[i]-1)/e[i]:+5.1f}) | "
              f"{100*(S['b_over_a'][i]-1):+6.2f}% | {100*(H['b_over_a'][i]-1):+6.2f}%")
    pin = (r[inside]-1)/e[inside]
    print(f"inside the window: chi2/ndf of b/a = 1 {np.sum(pin**2):.1f}/{inside.sum()}, largest |b/a-1| "
          f"{100*np.max(np.abs(r[inside]-1)):.2f}%; below: largest |b/a-1| {100*np.max(np.abs(r[below]-1)):.2f}%")
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
