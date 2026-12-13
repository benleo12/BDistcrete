#!/usr/bin/env python3
"""The learning bands of Secs. 4-5 and App. C at G = 3 with the joint numerator-denominator covariance (review item:
"including the covariance between the two contributions of one event changes no learning band by more than 0.2
percent"). The application outputs of G3X9s0 (pythia/app/output/G3X9s0N6000: rate_shape.npz, envelope_test_*.npz)
store each generator's slopes J_omega of every prediction in the WiFi weights and the mixture moments E[xi xi]; every
learning covariance there is sum_gh E_gh J_g C J_h^T (rate_shape_g.py, g3lib.mix_cov). Recomputed here with the
published C (checked against the stored covariance) and with C_joint (out/joint/wifi_G3X9s0_cov_joint.npz). Writes
out/joint/joint_app.json.   cwd pythia/app (read only): python joint_app.py"""
import json, glob, os, sys
import numpy as np
APP = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app'; N = '/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3'
os.chdir(APP); sys.path.insert(0, APP)
import g3lib as L
C = np.load('output/wifi_G3X9s0_fit.npz')['C']; Cj = np.load(f'{N}/out/joint/wifi_G3X9s0_cov_joint.npz')['C']
assert np.array_equal(np.load(f'{N}/out/joint/wifi_G3X9s0_cov_joint.npz')['C_published'], C)
D = 'output/G3X9s0N6000'; out = {}


def cov(Js, E, Cm):
    G = len(E); return sum(E[a, b]*(Js[a] @ Cm @ Js[b].T) for a in range(G) for b in range(G) if Js[a] is not None and Js[b] is not None and E[a, b] != 0)


def compare(name, Js, E, stored, labels):
    c0 = cov(Js, E, C); cj = cov(Js, E, Cj)
    chk = float(np.abs(c0 - stored).max()/np.abs(stored).max())
    d0, dj = np.diag(c0), np.diag(cj); ok = d0 > 0
    r = np.sqrt(dj[ok]/d0[ok])
    i, k = int(np.argmin(r)), int(np.argmax(r))
    lab = np.asarray(labels)[ok]
    out[name] = dict(check_vs_stored=chk, n=int(ok.sum()), band_ratio_min=float(r.min()), band_ratio_max=float(r.max()),
                     at_min=str(lab[i]), at_max=str(lab[k]), band_ratio_all={str(l): float(x) for l, x in zip(lab, r)})
    print(f'{name:55s} stored vs recomputed {chk:.1e}; band with C_joint / band: {r.min():.5f} ({lab[i]}) to {r.max():.5f} ({lab[k]})', flush=True)


z = np.load(f'{D}/rate_shape/rate_shape.npz', allow_pickle=True); gs = [str(g) for g in z['gens']]; E = z['xi_E']
fac = L.factor_vectors('inputs/factors_g3.json', gs); lab = [str(x) for x in z['labels'][:51]]
J = [z[f'{g}_J_omega'] for g in gs]; J0 = [z[f'{g}_J_omega_before'] for g in gs]
compare('rate_shape C_learn (Sec. 5, after the calculation)', J, E, z['C_learn'], lab)
compare('rate_shape C_learn_conv', [j*fac[g][:51, None] for j, g in zip(J, gs)], E, z['C_learn_conv'], lab)
compare('rate_shape C_learn_before (the generators alone)', J0, E, z['C_learn_before'], lab)
compare('rate_shape C_learn_before_conv', [j*fac[g][:51, None] for j, g in zip(J0, gs)], E, z['C_learn_before_conv'], lab)
for f in sorted(glob.glob(f'{D}/envelope_test_*.npz')):
    e = np.load(f, allow_pickle=True); egs = [str(g) for g in e['gens']]
    Js = [e[f'J_omega_{g[0].upper()}'] if f'J_omega_{g[0].upper()}' in e.files else None for g in egs]
    Js = [None if (j is None or not np.any(j)) else j for j in Js]
    labs = [str(x) for x in e['labels']]
    compare(os.path.basename(f)[:-4] + ' C_learn', Js, e['xi_E'], e['C_learn'], labs)
    compare(os.path.basename(f)[:-4] + ' C_learn_mid', Js, e['xi_E_mid'], e['C_learn_mid'], labs)
allr = [v[k] for v in out.values() for k in ('band_ratio_min', 'band_ratio_max')]
out['overall'] = dict(min=min(allr), max=max(allr))
print(f'overall: {min(allr):.5f} to {max(allr):.5f}')
json.dump(out, open(f'{N}/out/joint/joint_app.json', 'w'), indent=1)
