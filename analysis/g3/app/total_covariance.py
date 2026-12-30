#!/usr/bin/env python3
"""The covariance of the matched predictions of Sec. 5, all four sources with their correlations between observables.

Reads rate_shape.npz (rate_shape_g.py) and adds
  generator    the covariance of the 2000 matched draws, both matching steps repeated at each
  learning     C_learn, the coefficient covariance through the matched slopes
  statistical  C_stat, the shared-event influence functions
  theory       sum_gh E[xi_g xi_h] [ sum over the two scales (d_up d_up^T + d_dn d_dn^T)/2 + d_R d_R^T
               + (1/3) sum over the three dispersive variations d_v d_v^T ], d the signed shift of generator g's
               matched prediction, with both steps repeated for each variation (weights of the moment covariance)
over the 27 predictions of Figs. 11 and 13 (seven means, twenty thrust bins). The arrays ending in _conv multiply each
generator by its factors to the DELPHI and OPAL final states first, as in Fig. 11; their statistical part takes its
correlations from C_stat and its errors from stat_conv.
    python total_covariance.py rate_shape.npz factors_g3.json wifi_fit.npz OUT.npz
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g3lib as L

N = 27
z = np.load(sys.argv[1]); fac = L.factor_vectors(sys.argv[2], [str(g) for g in z['gens']]); CW = np.load(sys.argv[3])['C']
gs = [str(g) for g in z['gens']]; E = z['xi_E']; labels = [str(l) for l in z['labels'][:N]]
delta = {g: {k[len(g) + 7:]: z[k][:N] for k in z.files if k.startswith(g + '_delta_')} for g in gs}
names = list(delta[gs[0]]); scale = [l for l in names if l.startswith('(') and 'logR' in l]
scheme = ["(1.0, 1.0, 'modR', 1.0)"]; assert scheme[0] in names; disp = [l for l in names if not l.startswith('(')]
assert (len(scale), len(disp)) == (4, 3), names
names = scale + scheme + disp                    # the variations of Eq. (thband)
wt = {**{l: .5 for l in scale}, **{l: 1. for l in scheme}, **{l: 1/3 for l in disp}}
print('variations and weights:', wt)
out = dict(labels=np.array(labels))
for tag in ('', '_conv'):
    f = {g: (fac[g][:N] if tag else np.ones(N)) for g in gs}
    D = np.stack([np.stack([delta[g][l]*f[g] for l in names]) for g in gs])
    Cth = np.einsum('gh,l,gli,hlj->ij', E, np.array([wt[l] for l in names]), D, D)
    Cgen = np.cov(z['draws' + tag][:, :N], rowvar=False)
    Cgen[1] = 0.; Cgen[:, 1] = 0.
    J = {g: z[g + '_J_omega'][:N]*f[g][:, None] for g in gs}
    CL = sum(E[a, b]*(J[ga] @ CW @ J[gb].T) for a, ga in enumerate(gs) for b, gb in enumerate(gs))
    assert np.allclose(CL, z['C_learn' + tag][:N, :N], rtol=1e-8, atol=1e-14), 'learning'
    CS = z['C_stat'][:N, :N]
    if tag:                              # the factors differ by generator: correlations of C_stat, errors of stat_conv
        s = np.sqrt(np.diag(CS)); r = np.divide(z['stat_conv'][:N], s, out=np.zeros(N), where=s > 0); CS = CS*np.outer(r, r)
    c0 = z['after' + tag][:N]; tot = Cgen + Cth + CL + CS
    out.update({'y' + tag: c0, 'total' + tag: tot, 'generator' + tag: Cgen, 'theory' + tag: Cth, 'learning' + tag: CL, 'statistical' + tag: CS})
    up, dn = z['theory_up' + tag][:N], z['theory_down' + tag][:N]; pc = lambda C: 100*np.sqrt(np.diag(C))/c0
    print(f'\n== {tag or "as calculated"}: percent of the prediction; theory up/down of the paper')
    for i, l in enumerate(labels):
        print(f'{l:18s} gen {pc(Cgen)[i]:7.3f}  th {pc(Cth)[i]:7.3f} (paper {100*up[i]/c0[i]:6.3f} {100*dn[i]/c0[i]:6.3f} rms {100*np.sqrt((up[i]**2+dn[i]**2)/2)/c0[i]:6.3f})  learn {pc(CL)[i]:7.4f}  stat {pc(CS)[i]:7.4f}  total {pc(tot)[i]:7.3f}')
    np.set_printoptions(precision=2, suppress=True, linewidth=230)
    for nm, C in (('total', tot), ('generator', Cgen), ('theory', Cth)):
        s = np.sqrt(np.diag(C)); k = np.r_[0, 2:7, 7:N]
        with np.errstate(all='ignore'):
            print(nm, 'correlation\n', [labels[i] for i in k]); print((C/np.outer(s, s))[np.ix_(k, k)])
    ev = np.linalg.eigvalsh(tot); print('total eigenvalues min/max', ev[0], ev[-1])
    w = np.array([float(l.split('_')[2]) - float(l.split('_')[1]) for l in labels[7:]]); inw = np.array([7 + i for i, l in enumerate(labels[7:]) if float(l.split('_')[1]) >= .05 - 1e-9 and float(l.split('_')[2]) <= .30 + 1e-9])
    v = np.zeros(N); v[inw] = w[inw - 7]
    for nm in ('generator', 'theory', 'learning', 'statistical', 'total'):
        C = out[nm + tag]; print(f'  fraction 0.05-0.30: {nm:12s} {100*np.sqrt(max(v @ C @ v, 0))/(v @ c0):.4f} %  without correlations {100*np.sqrt((v**2) @ np.diag(C))/(v @ c0):.4f} %')
np.savez(sys.argv[4], **out)
