#!/usr/bin/env python3
"""Why one held-out point dominates the held-out loss of Tab. wifi at G = 3: the numerator and denominator terms of
the symmetrized MLC loss (wifi_diag_g3.py, same draws) at chosen held-out runs, for the ensemble average and the fit.
    python diag_outlier.py TAG rid [rid ...]     (cwd pythia/run)"""
import sys, json, numpy as np
TAG = sys.argv[1]; WANT = [int(x) for x in sys.argv[2:]]
A = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app'
B = np.load(f'{A}/output/wifi_{TAG}_basis.npz'); c = np.load(f'output/models/MIX{TAG}_cond.npz', mmap_mode='r'); F = np.load(f'{A}/output/wifi_{TAG}_fit.npz')
ENS = int(B['ens']); M2 = ENS*ENS
norm = np.asarray(c['norm'], np.float64); Lnl = int(c['nlayers']); act = lambda z: z/(1 + np.exp(-z))
def bnet(p, mi, x):
    for li in range(Lnl):
        x = x @ c[f'{p}{mi}_W{li}'].T + c[f'{p}{mi}_b{li}']
        if li < Lnl - 1: x = act(x)
    return x
def btilde(theta):
    x = ((np.asarray(theta, np.float64) - norm[:, 0])/norm[:, 1]).reshape(1, -1)
    ns = c['B0_W0'].shape[1]; nh = c['BH0_W0'].shape[1]; npy = c['BP0_W0'].shape[1]
    xh, xp = (float(np.clip(v, 0, 1)) for v in np.asarray(theta, np.float64)[-2:])
    return np.stack([(1 - xh - xp)*bnet('B', mi, x[:, :ns]).ravel() + xh*bnet('BH', mi, x[:, ns:ns + nh]).ravel()
                     + xp*bnet('BP', mi, x[:, ns + nh:ns + nh + npy]).ravel() for mi in range(ENS)])
AE32 = np.ascontiguousarray(np.asarray(c['AE']).transpose(1, 0, 2)).astype(np.float32); Nref = AE32.shape[0]
HELD = [int(r) for r in B['held_rids']]; rng = np.random.default_rng(3); DENIDX = {}
for rid in HELD:
    _ = rng.choice(Nref, 4000, replace=False); DENIDX[rid] = np.sort(rng.choice(Nref, 20000, replace=False))
w_pub = np.zeros(M2 + 1); w_pub[1:] = np.eye(ENS).ravel()/ENS
out = {}
for rid, th in zip(HELD, B['held_theta']):
    if rid not in WANT: continue
    Fref = np.einsum('nik,jk->nij', AE32, btilde(th).astype(np.float32)).reshape(Nref, M2)
    hf = np.asarray(B[f'held_f_{rid}'], np.float64); n = len(hf); rep = np.random.default_rng(1000 + rid).permutation(n)[n//2:]
    for nm, wv in (('average', w_pub), ('fit', F['w'])):
        zn = wv[0] + hf[rep] @ wv[1:]; zd = wv[0] + Fref[DENIDX[rid]].astype(np.float64) @ wv[1:]
        zall = wv[0] + (Fref @ wv[1:].astype(np.float32)).astype(np.float64)
        tn = -zn + np.exp(-zn) - 1; td = zd + np.exp(zd) - 1
        o = np.argsort(td)[::-1][:5]
        out[f'{rid}_{nm}'] = dict(num_term=float(tn.mean()), den_term=float(td.mean()), num_max=float(tn.max()), den_max=float(td.max()),
                                  zn_min=float(zn.min()), zn_median=float(np.median(zn)), zd_max=float(zd.max()), zd_median=float(np.median(zd)),
                                  den_top_terms=[float(td[i]) for i in o], den_top_refidx=[int(DENIDX[rid][i]) for i in o],
                                  den_loss_without_top1=float(np.delete(td, o[0]).mean() + tn.mean()),
                                  zall_max=float(zall.max()), zall_q9999=float(np.quantile(zall, 0.9999)),
                                  log_mean_exp_zall=float(np.log(np.mean(np.exp(zall - zall.max()))) + zall.max()),
                                  ess_frac=float(1/np.sum((lambda w: (w/w.sum())**2)(np.exp(zall - zall.max())))/Nref))
        print(rid, nm, json.dumps(out[f'{rid}_{nm}']), flush=True)
    # which generator do the top reference events come from? reference order = training runs in order, 1597 each
json.dump(out, open(f'/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3/out/diag_outlier_{TAG}.json', 'w'), indent=1)
