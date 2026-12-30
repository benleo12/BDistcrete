#!/usr/bin/env python3
"""Linear propagation of the generator parameters and fractions through both matching steps of Sec. 5, against the
sampled predictions. The slopes are Eqs. (response) and (rateresponse) with f the derivative of the log weight in each
parameter, at the centre of the ranges; the covariance of the mixture is Eq. (ngencov) without the learning part.
  BOX full   the sampled predictions are the paper's 2000 (rate_shape.npz)
  BOX tune   ranges a third as wide around the default tunes; 2000 points sampled here
    python linear_after.py BOX EXPORT REFERENCE TARGETS RATE_SHAPE_NPZ OUT.npz [workers]
"""
import multiprocessing as mp, os, sys, time
import numpy as np
import g3lib as L, rate_shape_g as RS, envelope_g
from gentune.maxent import load_targets, _Response

NP = 51                                                              # seven means, twenty thrust bins, 24 multiplicity bins


def basis(hd, A, th):
    """d log w / d theta_p per event, up to a constant: (N, nt)."""
    Ap = hd.pack(A); out = 0.
    for m in range(hd.ENS):
        out = out + Ap[:, m*hd.K:(m + 1)*hd.K] @ hd.bjac(m, th)[1]
    return out/(hd.ENS*hd.T)


def slopes(theta):
    """Per generator: the matched predictions at theta and their derivatives in its own parameters."""
    mix, ref = RS.STATE['mix'], RS.STATE['ref']; rows, _, w, info = RS.evaluate(theta); Y, J = {}, {}
    for g in mix.gens:
        R = _Response(w[g], (ref.inwin, ref.F, info[g])); B = basis(mix.heads[g], ref.A, mix.part(theta, g))
        Y[g] = rows[g][:NP]; J[g] = np.zeros((NP, B.shape[1]))
        for a in range(0, NP, 4):
            b = min(a + 4, NP); r = ref.columns(a, b) - Y[g][None, a:b]
            if a == 0:
                r[:, 0] = np.where(ref.inwin, ref.tau - Y[g][0], 0)/w[g][ref.inwin].sum()
            u = w[g][:, None]*R.remove(r, prefactor_response=True)[0]
            if a <= 1 < b:
                u[:, 1 - a] = 0.
            J[g][a:b] = u.T @ B
    return Y, J


def fd(job):
    g, p, h = job; mix = RS.STATE['mix']; y = []
    for s in (1, -1):
        t = RS.STATE['centre'].copy(); t[mix.own[g][p]] += s*h; y.append(RS.evaluate(t, gens=[g])[0][g][:NP])
    return g, p, (y[0] - y[1])/(2*h)


def main():
    box, export, reference, targets, stored, out = sys.argv[1:7]; nw = int(sys.argv[7]) if len(sys.argv) > 7 else 56
    t0 = time.time(); mix = L.Mixture(export); gs = mix.gens; calc = load_targets(targets); z = np.load(stored)
    ae = export if 'AE' in np.load(export).files else reference      # the event vectors: in the export, or in the released reference
    ref = L.Reference(reference, ae, mix.heads[gs[0]], calc); default = z['theta']
    if box == 'full':
        nodes, lo, hi = z['nodes'], z['box_lo'], z['box_hi']; a, b = L.box(mix, default, 'full')
        assert np.allclose(a, lo) and np.allclose(b, hi), 'G3_PRIOR is not that of the stored run'
    else:
        nd = envelope_g.node_draws(mix, default, 'tune', 2000, 11); nodes, lo, hi = nd['TH'], nd['lo'], nd['hi']
    centre = (lo + hi)/2; centre[mix.fr] = 1/3
    RS.STATE.update(mix=mix, calc=calc, ref=ref, nodes=nodes, centre=centre)
    Y, J = slopes(centre); print(f'{box}: slopes at the centre [{time.time()-t0:.0f} s]', flush=True)
    jobs = [(g, p, 2e-3*(hi - lo)[mix.own[g][p]]) for g in gs for p in range(len(mix.own[g]))]
    with mp.get_context('fork').Pool(nw) as pool:
        worst = 0.
        for g, p, d in pool.imap_unordered(fd, jobs):
            s = np.sqrt((J[g]**2) @ ((hi - lo)[mix.own[g]]**2/12)); ok = s > 1e-9*np.abs(Y[g])
            worst = max(worst, np.max(np.abs(d - J[g][:, p])[ok]*(hi - lo)[mix.own[g][p]]/np.sqrt(12)/s[ok]))
        print(f'{box}: slopes against finite differences, largest difference {worst:.1e} of the band [{time.time()-t0:.0f} s]', flush=True)
        if box == 'full':
            D = z['draws'][:, :NP]
        else:
            P = np.zeros((2000, len(gs), 69)); k = 0
            for i, ya, _, _ in pool.imap_unordered(RS.worker, range(2000)):
                P[i] = ya; k += 1
                if k % 400 == 0: print(f'  {k}/2000 [{time.time()-t0:.0f} s]', flush=True)
            D = np.einsum('ng,ngi->ni', np.stack([mix.xi(t) for t in nodes]), P)[:, :NP]
    xb, E, Cx = L.dirichlet(3); V = (hi - lo)**2/12
    CL = L.mix_cov(E, Cx, ys=[Y[g] for g in gs], own=[(J[g], V[mix.own[g]]) for g in gs]); CS = np.cov(D, rowvar=False)
    yc = sum(xb[k]*Y[g] for k, g in enumerate(gs)); sl, ss = np.sqrt(np.diag(CL)), np.sqrt(np.diag(CS)); lab = L.labels()[:NP]
    frac = np.r_[np.ones(7), D.mean(0)[7:27]*ref.width, D.mean(0)[27:]]
    np.savez(out, labels=np.array(lab), centre=centre, y_centre=yc, linear=CL, sampled=CS, mean=D.mean(0), lo=lo, hi=hi, fraction=frac,
             **{f'J_{g}': J[g] for g in gs}, **{f'y_{g}': Y[g] for g in gs})
    print(f'{"":18s}{"events %":>9s}{"sampled %":>10s}{"linear %":>10s}{"ratio":>8s}{"shift/sd":>9s}')
    for i, l in enumerate(lab):
        if i != 1:
            print(f'{l:18s}{100*frac[i]:9.2f}{100*ss[i]/D.mean(0)[i]:10.3f}{100*sl[i]/D.mean(0)[i]:10.3f}{sl[i]/ss[i]:8.3f}{(D.mean(0)[i]-yc[i])/ss[i]:9.2f}')
    sel = lambda c: np.array([i for i in range(NP) if i != 1 and c(i)]); big = frac >= .005
    thr = lambda i: 7 <= i < 27; inw = lambda i: thr(i) and ref.lo[i-7] >= .05 - 1e-9 and ref.hi[i-7] <= .30 + 1e-9
    RL, RS_ = CL/np.outer(np.where(sl > 0, sl, 1), np.where(sl > 0, sl, 1)), CS/np.outer(np.where(ss > 0, ss, 1), np.where(ss > 0, ss, 1))
    for nm, c in (('five means', lambda i: 2 <= i < 7), ('thrust bins in the window', inw), ('thrust bins outside, over 0.5% of events', lambda i: thr(i) and not inw(i) and big[i]),
                  ('multiplicity bins over 0.5% of events', lambda i: i >= 27 and big[i])):
        k = sel(c); r = sl[k]/ss[k]; print(f'{box}: {nm}: linear/sampled {r.min():.3f} to {r.max():.3f}; largest correlation difference {np.abs((RL-RS_)[np.ix_(k, k)]).max():.3f}')
    print(f'DONE {box} [{time.time()-t0:.0f} s]')


if __name__ == '__main__':
    main()
