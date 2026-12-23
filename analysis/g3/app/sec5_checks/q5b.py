#!/usr/bin/env python3
"""Question 5, the joint statistics: every matched prediction at the 72 independent points and the 3 default tunes uses
the SAME reference events, so its statistical error is common to the points. Joint covariance of all the differences
(reference influence functions of every point, plus the independent runs), and tests against it."""
import multiprocessing as mp, time, sys
import direct as Q
from s5common import *
from multiprocessing import shared_memory
NB = 13; COL = np.r_[np.arange(5, 17), 20]


def work(a):
    k, (name, g, th) = a; S = Q.S; mix, ref, calc = S['mix'], S['ref'], S['calc']
    lw = mix.heads[g].logit(ref.A, th, False)/mix.T; X = Q.cols(ref.tau, ref.X[:, 3], ref.X[:, 4], ref.inwin)[:, COL]
    w0 = np.exp(lw - maxent.logsumexp(lw)); w, info = impose1(lw, ref.inwin, ref.F, calc)
    d = np.load(f'{Q.OUT}/{name}.npz')
    U = np.ndarray((2, ref.N, S['K']*NB), np.float32, buffer=S['shm'].buf)
    U[0][:, k*NB:(k + 1)*NB] = w0[:, None]*(X - w0 @ X)/d['dir_before'][COL]*100
    r = maxent._Response(w, (ref.inwin, ref.F, info)).remove(X - w @ X, prefactor_response=True)[0]
    U[1][:, k*NB:(k + 1)*NB] = w[:, None]*r/d['dir_after'][COL]*100
    return k


def main():
    t0 = time.time(); mix, ref, calc = setup(); T = Q.points(); K = len(T); shm = shared_memory.SharedMemory(create=True, size=2*ref.N*K*NB*4)
    try:
        Q.S.update(mix=mix, ref=ref, calc=calc, K=K, shm=shm)
        with mp.get_context('fork').Pool(14) as pool: list(pool.imap_unordered(work, enumerate(T)))
        U = np.ndarray((2, ref.N, K*NB), np.float32, buffer=shm.buf); print('influences', time.time() - t0, flush=True)
        G = [sum((lambda b: b.T @ b)(U[s, i:i + 200000].astype(np.float64)) for i in range(0, ref.N, 200000)) for s in (0, 1)]; del U
    finally:
        shm.close(); shm.unlink()
    print('gram', time.time() - t0, flush=True); rng = np.random.default_rng(3); g_of = np.array([t[1] for t in T]); ind = np.arange(3, K); res = {}
    for s, nm in enumerate(('before', 'after')):
        V = G[s].copy(); r = np.zeros((K, NB)); L2 = np.zeros((K, NB))
        for k, t in enumerate(T):
            d = np.load(f'{Q.OUT}/{t[0]}.npz'); y, x = d['rw_' + nm][COL], d['dir_' + nm][COL]; r[k] = 100*(y/x - 1); sc = 100/x
            V[k*NB:(k + 1)*NB, k*NB:(k + 1)*NB] += d['Cdir_' + nm][np.ix_(COL, COL)]*sc[:, None]*sc; L2[k] = np.diag(d['Clearn_' + nm])[COL]*sc**2
            e = np.diag(G[s])[k*NB:(k + 1)*NB]; assert np.allclose(e, np.diag(d['Crw_' + nm])[COL]*sc**2, rtol=2e-3), (t[0], e, np.diag(d['Crw_' + nm])[COL]*sc**2)
        w, v = np.linalg.eigh(V); H_ = v*np.sqrt(np.maximum(w, 0)); M = np.concatenate([(rng.standard_normal((500, K*NB)) @ H_.T).reshape(500, K, NB) for _ in range(40)])
        print(f'\n{nm}: statistic | observed | expected from statistics alone (median, 68 %) | p | implied extra rms (95 % upper limit)')
        def stat(lab, f):
            o = f(r[None])[0]; m = f(M); ex = o**2 - np.mean(m**2); sd = np.std(m**2); print(f'  {lab:46s} {o:.3f} | {np.median(m):.3f} ({np.percentile(m, 16):.3f}-{np.percentile(m, 84):.3f}) | {np.mean(m >= o):.3f} | {np.sqrt(max(ex, 0)):.3f} (< {np.sqrt(max(ex, 0) + 1.645*sd):.3f})')
        for sel, l in [(ind, 'all 72')] + [(ind[g_of[ind] == g], g) for g in L.GENS]:
            stat(f'{l}: rms, 12 bins', lambda a: np.sqrt((a[:, sel][:, :, :12]**2).mean((1, 2))))
            stat(f'{l}: rms of the mean over the points', lambda a: np.sqrt((a[:, sel][:, :, :12].mean(1)**2).mean(1)))
            stat(f'{l}: rms of the scatter about the mean', lambda a: np.sqrt(((a[:, sel][:, :, :12] - a[:, sel][:, :, :12].mean(1, keepdims=True))**2).mean((1, 2))))
            print(f'      learning band rms {np.sqrt(L2[sel][:, :12].mean()):.3f}')
        stat('default tunes, equal mixture: rms, 12 bins', lambda a: np.sqrt((a[:, :3, :12].mean(1)**2).mean(1)))
        stat('all 72: rms of n_ch, %', lambda a: np.sqrt((a[:, ind, 12]**2).mean(1))); print(f'      learning band of n_ch rms {np.sqrt(L2[ind][:, 12].mean()):.3f} %')
        mm = r[ind][:, :12].mean(0); se = M[:, ind][:, :, :12].mean(1).std(0); print('  mean difference per bin', ' '.join(f'{a:+.2f}' for a in mm), '\n  its statistical error  ', ' '.join(f'{a:5.2f}' for a in se))
        Cm = np.cov(M[:, ind][:, :, :12].mean(1).T); ww, vv = np.linalg.eigh(Cm); keep = ww > 1e-3*ww.max(); c2 = np.sum((mm @ vv[:, keep])**2/ww[keep]); print(f'  chi2 of the mean pattern {c2:.1f} for {keep.sum()} well-measured directions')
    print('DONE', time.time() - t0)


if __name__ == '__main__': main()
