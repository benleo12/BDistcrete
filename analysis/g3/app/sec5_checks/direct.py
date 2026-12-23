#!/usr/bin/env python3
"""Question 5: the calculation imposed on independent generator runs with unit weights, against the matched reweighted
prediction at the same parameters, with the statistical covariance of both sides (response of both matching steps kept)
and the learning covariance. Restartable: one small npz per point in direct/."""
import csv, multiprocessing as mp, time, sys
from s5common import *
sys.path.insert(0, R + '/lmx_runs/conventions'); import make_factors as MF
NW = int(sys.argv[1]); S = {}; OUT = HERE + '/direct'; os.makedirs(OUT, exist_ok=True)
CONV = R + '/lmx_phaseA/conventions/data'; P = R + '/lmx_runs/pythia'; G = R + '/lmx_runs/fresh'; I = R + '/lmx_runs/g3sec3/indep'
LAB = [f'thr_{a:.2f}_{b:.2f}' for a, b in zip(*bands.PAPER_THRUST_BINS)] + ['nch', 'nbaryon', 'pwin', 'thrust']


def points():
    T = [('default_' + g, g, CEN[k*8:(k + 1)*8]) for k, g in enumerate(L.GENS)]
    for f, g in ((G + '/designs/fresh_E.csv', 'sherpa'), (G + '/designs/fresh_F.csv', 'herwig'), (I + '/designs/indep_P.csv', 'pythia')):
        for r in list(csv.reader(open(f)))[1:]: T.append((r[0], g, np.array([float(v) for v in r[2:]])))
    return T


def sample(name, g):
    if name.startswith('default_'):
        if g != 'pythia': V = MF.variant(MF.load(f'{CONV}/{g}_a')[0], 'plain')
        else: V = MF.pool(MF.variant(MF.load(P + '/val/pa')[0], 'plain'), MF.variant(MF.load(P + '/app/val/pch')[0], 'col'))
        return V['tau'], V['nch'], None
    d, s = (I + '/merged_nb', I + '/merged_nb') if g == 'pythia' else (G + '/merged', G + '/data_stagePURE17_v3fresh_h400_nb')
    c = np.loadtxt(f'{s}/shapes_run_{name}.csv', delimiter=',', skiprows=1, usecols=(10, 12))
    z = np.load(f'{d}/particles_full_{name}.npz'); nch = ((z['particles'][:, :, 5] != 0) & z['mask']).sum(1).astype(float)
    r = np.corrcoef(z['counts'], c[:, 0])[0, 1]; assert len(c) == len(nch) and r > .98, (name, r)
    return c[:, 1], nch, z['nbaryon'].astype(float)


def cols(tau, nch, nb, inwin):
    lo, hi = bands.PAPER_THRUST_BINS; b = bands.bin_index(tau, lo, hi); X = np.zeros((len(tau), 24)); ok = b >= 0
    X[np.flatnonzero(ok), b[ok]] = 1/(hi - lo)[b[ok]]; X[:, 20] = nch; X[:, 21] = 0 if nb is None else nb; X[:, 22] = inwin; X[:, 23] = tau
    return X


def both(lw0, inwin, F, X, calc, basis=None):
    """y, statistical covariance, gradient in the learning weights, before and after matching."""
    w0 = np.exp(lw0 - maxent.logsumexp(lw0)); w, info = impose1(lw0, inwin, F, calc); o = []
    y = w0 @ X; u = w0[:, None]*(X - y); o.append((y, u.T @ u, None if basis is None else u.T @ basis))
    y = w @ X; r = maxent._Response(w, (inwin, F, info)).remove(X - y, prefactor_response=True)[0]; u = w[:, None]*r; u[:, 22] = 0
    o.append((y, u.T @ u, None if basis is None else u.T @ basis))
    sd = np.sqrt(np.diag(calc.sigma) + (calc.floor_rel*calc.c)**2); p = np.abs((w0[inwin] @ F/w0[inwin].sum() - calc.c)/sd).max()
    return o, p


def work(t):
    name, g, th = t; f = f'{OUT}/{name}.npz'
    if os.path.exists(f): return name
    mix, ref, calc, C = S['mix'], S['ref'], S['calc'], S['C']; hd = mix.heads[g]
    lw = hd.logit(ref.A, th, False)/mix.T; basis = hd.wifi_basis(ref.A, th, check_box=False)
    X = cols(ref.tau, ref.X[:, 3], ref.X[:, 4], ref.inwin); a, pa = both(lw, ref.inwin, ref.F, X, calc, basis); del X, basis
    tau, nch, nb = sample(name, g); iw, F = calc.functions(tau); X = cols(tau, nch, nb, iw)
    b, pb = both(np.zeros(len(tau)), iw, F, X, calc)
    d = dict(theta=th, gen=g, n=len(tau), pull_rw=pa, pull_dir=pb)
    for k, s in enumerate(('before', 'after')):
        d.update({f'rw_{s}': a[k][0], f'Crw_{s}': a[k][1], f'Clearn_{s}': a[k][2] @ C @ a[k][2].T, f'dir_{s}': b[k][0], f'Cdir_{s}': b[k][1]})
    np.savez(f + '.tmp.npz', **d); os.replace(f + '.tmp.npz', f); return name


def main():
    t0 = time.time(); mix, ref, calc = setup(); S.update(mix=mix, ref=ref, calc=calc, C=np.load(A + '/output/wifi_G3X9s0_fit.npz')['C'])
    T = points(); print(len(T), 'points', time.time() - t0, flush=True)
    with mp.get_context('fork').Pool(NW, maxtasksperchild=4) as pool:
        for n in pool.imap_unordered(work, T, chunksize=1): print(n, f'{time.time()-t0:.0f} s', flush=True)
    # control: the default points against the stored run (predictions, statistical errors, learning band)
    z = np.load(STORED)
    for g in mix.gens:
        d = np.load(f'{OUT}/default_{g}.npz'); C = S['C']; J = z[g + '_J_omega']; l = np.sqrt(np.einsum('ik,kl,il->i', J, C, J))
        print('CONTROL', g, 'prediction', np.abs(d['rw_after'][:20]/z[g + '_after'][7:27] - 1).max(), np.abs(d['rw_before'][:21]/np.r_[z[g + '_before'][7:27], z[g + '_before'][5]] - 1).max(),
              'stat', np.abs(np.sqrt(np.diag(d['Crw_after']))[:20]/z[g + '_stat'][7:27] - 1).max(), 'learning', np.abs(np.sqrt(np.diag(d['Clearn_after']))[:20]/l[7:27] - 1).max())
    print('DONE')


if __name__ == '__main__': main()
