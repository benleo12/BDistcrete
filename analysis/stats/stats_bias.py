#!/usr/bin/env python3
"""STATS workstream, Jesse comment [37]: what a closure width near 1.2 means in percent.
The seventeen-parameter mixture MIXGEOV3S9 (export, mean of members, T = 1) reweighted to each held-out
point of the strict test (data_stagePURE17_v3_h400, 4e5 events, comparison half 2e5 as in
fig_closure_mix.py), against the independent run there: per-bin densities and errors for the six
observables of Table 1 (photon-free, as the paper), and the means of the seven quantities (the six plus
n_ch). Read-only on RUN; run with cwd = RUN; writes STATS_OUT/bias_<task>.npz.
    STATS_OUT=... STATS_TASK=k STATS_NTASK=n python stats_bias.py
"""
import os, sys, json
import numpy as np
sys.path.insert(0, 'release'); sys.path.insert(0, '.')
from gentune.head import MixtureHead
import r2_ladder as R
from mixture_cfg import mixture_cfg
import score_obs as SO

OUTD = os.environ['STATS_OUT']; TASK = int(os.environ.get('STATS_TASK', 0)); NT = int(os.environ.get('STATS_NTASK', 1))
DATA = os.environ.get('DM_DATA', 'data_stagePURE17_v3_h400')
cfg, _ = mixture_cfg(DATA)
TAG = 'MIXGEOV3S9'
EXPORT = SO.need(f'output/models/{TAG}_cond.npz'); REF = SO.need(f'output/models/{TAG}_ref_v2_slim.npz')
h = MixtureHead(EXPORT); SO.check_export_T(EXPORT, h.T)
A = h.pack(np.asarray(np.load(EXPORT, mmap_mode='r')['AE']))
OBS = ['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy', 'nbaryon', 'strange']
RP, RO = os.environ['REF_PARTICLES'], os.environ['REF_ORIG']
cache = os.path.join(os.environ['POBS_DIR'], os.path.basename(os.path.realpath(RP)).replace('.npz', '_pobs.npz'))
robs = SO.reference_obs(REF, OBS, particles=RP, orig=RO, cache=cache)
po = SO.particle_obs(RP, cache)
robs['nch'] = po['nch'].astype(float)
N = len(robs[OBS[0]])
rids = sorted(cfg['held'])[TASK::NT]
print('task', TASK, 'points', rids, 'N_ref', N, 'T', h.T, flush=True)


def targets(rid):
    sh = SO.read_shapes(f'{DATA}/shapes_run_{rid:04d}.csv')
    d = np.load(SO.need(f'{DATA}/particles_full_{rid:04d}.npz'))
    P, M = d['particles'], d['mask'].astype(bool)
    nb = SO.n_beam(P, M)
    out = {o: sh[o].values.astype(float) for o in ('1_minus_thrust', 'B_total', 'rho_heavy')}
    out['mult_total'] = SO.mult_total(sh['mult_total'].values, P, M, where=f'{DATA} run {rid}', nb=nb).astype(float)
    out['nbaryon'] = d['nbaryon'].astype(float)
    out['strange'] = SO.strange_frac(P, M, nb=nb).astype(float)
    out['nch'] = ((P[..., 5] != 0) & M).sum(1).astype(float)
    return out


def dens(v, w, bins):
    hh, _ = np.histogram(v, bins, weights=w); h2, _ = np.histogram(v, bins, weights=w**2)
    W = hh.sum(); bw = np.diff(bins)
    return hh/(W*bw), np.sqrt(h2)/(W*bw)


res = {}
for rid in rids:
    th = np.array(cfg['held'][rid]); w = np.asarray(h.weights(A, th), np.float64); w = w/w.sum()
    T_ = targets(rid); n = len(T_[OBS[0]])
    rep = np.random.default_rng(1000 + rid).permutation(n)[n//2:]
    res[f'{rid}__theta'] = th; res[f'{rid}__neff'] = np.array(1/np.sum(w*w)); res[f'{rid}__ncomp'] = np.array(len(rep))
    for o in OBS:
        tv = T_[o][rep]; bins = R.make_bins(np.r_[robs[o], tv], o)
        dw, ew = dens(robs[o], w, bins); dt, et = dens(tv, np.ones(len(tv)), bins)
        p, nkeep = R.pulls(robs[o], w, tv, bins)
        for k, v in (('bins', bins), ('dw', dw), ('ew', ew), ('dt', dt), ('et', et)):
            res[f'{rid}__{o}__{k}'] = np.asarray(v, float)
        res[f'{rid}__{o}__width'] = np.array(R.width_of(p)); res[f'{rid}__{o}__nkeep'] = np.array(nkeep)
    for o in OBS + ['nch']:
        tv = T_[o][rep]; r = robs[o]
        mw = float(np.sum(w*r)); sw = float(np.sqrt(np.sum(w*w*(r - mw)**2)))
        mt = float(np.mean(tv)); st = float(np.std(tv, ddof=1)/np.sqrt(len(tv)))
        res[f'{rid}__{o}__mean'] = np.array([mw, sw, mt, st])
    print(rid, 'xi', th[-1], 'widths', {o: round(float(res[f"{rid}__{o}__width"]), 3) for o in OBS}, flush=True)
np.savez(os.path.join(OUTD, f'bias_{TASK}.npz'), rids=np.array(rids), obs=np.array(OBS), **res)
print('wrote', os.path.join(OUTD, f'bias_{TASK}.npz'))
