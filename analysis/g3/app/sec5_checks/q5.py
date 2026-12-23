#!/usr/bin/env python3
"""Question 5: direct matched runs against matched reweighted predictions, from direct/*.npz."""
import glob
from s5common import *
z = np.load(STORED); D = {os.path.basename(f)[:-4]: dict(np.load(f)) for f in sorted(glob.glob(HERE + '/direct/*.npz')) if 'tmp' not in f}
B = np.arange(5, 17); lo, hi = bands.PAPER_THRUST_BINS; print('bins', lo[B[0]], hi[B[-1]], len(D), 'points'); rng = np.random.default_rng(5); gs = L.GENS
genb = 100*z['generator_conv'][7:27][B]/z['after_conv'][7:27][B]
def cmp(d, s, B=B):
    y, x = d[f'rw_{s}'], d[f'dir_{s}']; r = 100*(y - x)[B]/x[B]; sc = 100/x[B]
    f = lambda k: d[f'{k}_{s}'][np.ix_(B, B)]*sc[:, None]*sc[None]
    return r, f('Cdir'), f('Crw'), f('Clearn')
rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
def line(nm, r, Cd, Cr, Cl):
    e = np.sqrt(np.trace(Cd + Cr)/len(r)); el = np.sqrt(np.trace(Cd + Cr + Cl)/len(r)); C = Cd + Cr
    w, v = np.linalg.eigh(C); t = (rng.standard_normal((20000, len(r)))*np.sqrt(np.maximum(w, 0))) @ v.T; p = np.mean(np.sqrt((t**2).mean(1)) >= rms(r))
    return f'{nm:16s} rms {rms(r):6.3f} expected stat {e:6.3f} (run {np.sqrt(np.trace(Cd)/len(r)):.3f}, reference {np.sqrt(np.trace(Cr)/len(r)):.3f}) learning band {np.sqrt(np.trace(Cl)/len(r)):6.3f} stat+learn {el:6.3f} | largest {np.abs(r).max():5.2f} | p {p:.3f}'
print('\nDEFAULT TUNES, twelve bins, %'); acc = {}
for s in ('before', 'after'):
    for g in gs:
        d = D['default_' + g]; q = cmp(d, s); print(s, int(d['n']), line(g, *q)); acc[g] = q
        if s == 'after': print('     per bin diff', ' '.join(f'{v:+5.2f}' for v in q[0]), '\n     stat error  ', ' '.join(f'{v:5.2f}' for v in np.sqrt(np.diag(q[1] + q[2]))), '\n     learning    ', ' '.join(f'{v:5.2f}' for v in np.sqrt(np.diag(q[3]))))
    y = sum(D['default_' + g][f'rw_{s}'] for g in gs)/3; x = sum(D['default_' + g][f'dir_{s}'] for g in gs)/3; r = 100*(y - x)[B]/x[B]
    Cd = sum(D['default_' + g][f'Cdir_{s}'] for g in gs)/9; cr = z['C_stat'][7:27, 7:27] if s == 'after' else None
    e_d = 100*np.sqrt(np.diag(Cd))[B]/x[B]; e_r = 100*(z['C_stat'].diagonal()[7:27][B]**.5 if s == 'after' else z['stat_before'][7:27][B])/x[B]; e_l = 100*np.sqrt(np.diag(z['C_learn' if s == 'after' else 'C_learn_before']))[7:27][B]/x[B]
    print(f'{s} equal mixture rms {rms(r):.3f} expected stat {np.sqrt(np.mean(e_d**2 + e_r**2)):.3f} (runs {rms(e_d):.3f}, reference {rms(e_r):.3f}), learning band {rms(e_l):.3f}, generator band rms {rms(genb) if s == "after" else rms(100*z["generator_before_conv"][7:27][B]/z["before_conv"][7:27][B]):.3f}')
    print('     per bin', ' '.join(f'{v:+5.2f}' for v in r)); print('     stat   ', ' '.join(f'{v:5.2f}' for v in np.hypot(e_d, e_r)))
    for j, n in ((20, 'nch'), (22, 'pwin'), (23, 'thrust')):
        out = []
        for g in gs:
            d = D['default_' + g]; a, b = d[f'rw_{s}'][j], d[f'dir_{s}'][j]; e = np.sqrt(d[f'Cdir_{s}'][j, j] + d[f'Crw_{s}'][j, j]); out.append(f'{g} {b:.4f} {a:.4f} diff {a-b:+.5f} stat {e:.5f} learn {np.sqrt(d[f"Clearn_{s}"][j, j]):.5f}')
        a, b = y[j], x[j]; print(f'     {n}: ' + '; '.join(out) + f'; mixture diff {a-b:+.5f} ({100*(a/b-1):+.3f} %)')
print('\nINDEPENDENT POINTS')
for s in ('before', 'after'):
    allr = []
    for g in gs:
        N = [n for n in D if not n.startswith('default') and str(D[n]['gen']) == g]; Q = [cmp(D[n], s) for n in N]; r = np.array([q[0] for q in Q]); vs = np.array([np.diag(q[1] + q[2]) for q in Q]); vd = np.array([np.diag(q[1]) for q in Q]); vl = np.array([np.diag(q[3]) for q in Q])
        allr.append((r, vs, vl)); chi = np.array([rms(a/np.sqrt(b)) for a, b in zip(r, vs)])
        print(f'{s} {g} {len(N)} points: rms diff {rms(r):.3f} %, expected stat {np.sqrt(vs.mean()):.3f} (run {np.sqrt(vd.mean()):.3f}), learning band {np.sqrt(vl.mean()):.3f}, stat+learning {np.sqrt((vs+vl).mean()):.3f}; excess over stat {np.sqrt(max(rms(r)**2 - vs.mean(), 0)):.3f}; rms pull stat {rms(r/np.sqrt(vs)):.2f}, with learning {rms(r/np.sqrt(vs+vl)):.2f}; per-point rms median {np.median([rms(a) for a in r]):.3f} max {max(rms(a) for a in r):.3f} at {N[int(np.argmax([rms(a) for a in r]))]}')
        m = r.mean(0); sm = np.sqrt(vs.sum(0))/len(N); print('     mean diff per bin ', ' '.join(f'{v:+5.2f}' for v in m), '\n     its stat error     ', ' '.join(f'{v:5.2f}' for v in sm), '\n     rms per bin        ', ' '.join(f'{v:5.2f}' for v in np.sqrt((r**2).mean(0))), '\n     expected per bin   ', ' '.join(f'{v:5.2f}' for v in np.sqrt(vs.mean(0))))
        for j, n in ((20, 'nch'), (21, 'nbaryon')):
            a = np.array([D[k][f'rw_{s}'][j] - D[k][f'dir_{s}'][j] for k in N]); e = np.array([D[k][f'Cdir_{s}'][j, j] + D[k][f'Crw_{s}'][j, j] for k in N]); l = np.array([D[k][f'Clearn_{s}'][j, j] for k in N])
            print(f'     {n}: rms diff {rms(a):.4f}, expected stat {np.sqrt(e.mean()):.4f}, learning band {np.sqrt(l.mean()):.4f}, mean {a.mean():+.4f} +- {np.sqrt(e.sum())/len(a):.4f}')
    r, vs, vl = (np.concatenate([a[i] for a in allr]) for i in range(3))
    boot = [np.sqrt(max(rms(r[i])**2 - vs[i].mean(), 0)) for i in (rng.integers(0, len(r), len(r)) for _ in range(2000))]
    print(f'{s} ALL {len(r)} points: rms {rms(r):.3f} expected stat {np.sqrt(vs.mean()):.3f} stat+learning {np.sqrt((vs+vl).mean()):.3f} excess over stat {np.sqrt(max(rms(r)**2-vs.mean(),0)):.3f} (68% {np.percentile(boot,16):.3f}-{np.percentile(boot,84):.3f}) learning band {np.sqrt(vl.mean()):.3f}')
    print('     mean diff per bin', ' '.join(f'{v:+5.2f}' for v in r.mean(0)), '| stat', ' '.join(f'{v:4.2f}' for v in np.sqrt(vs.sum(0))/len(r)))
    print('     excess per bin   ', ' '.join(f'{np.sqrt(max(v, 0)):5.2f}' for v in (r**2).mean(0) - vs.mean(0)), '\n     expected stat    ', ' '.join(f'{v:5.2f}' for v in np.sqrt(vs.mean(0))))
print('generator band after matching per bin %', ' '.join(f'{v:.2f}' for v in genb), 'rms', rms(genb))
print('spread of the direct runs among themselves after matching, per generator, stat removed:')
for g in gs:
    N = [n for n in D if not n.startswith('default') and str(D[n]['gen']) == g]; x = np.array([D[n]['dir_after'][B] for n in N]); y = np.array([D[n]['rw_after'][B] for n in N]); v = np.array([np.diag(D[n]['Cdir_after'])[B] for n in N]); m = x.mean(0)
    print(f'  {g}: direct', ' '.join(f'{100*np.sqrt(max(a, 0)):.2f}' for a in (x.var(0, ddof=1) - v.mean(0))/m**2), ' | reweighted', ' '.join(f'{100*a:.2f}' for a in y.std(0, ddof=1)/m))
print('largest moment pull of the direct runs before matching: median', np.median([float(d['pull_dir']) for d in D.values()]), 'max', max(float(d['pull_dir']) for d in D.values()))
