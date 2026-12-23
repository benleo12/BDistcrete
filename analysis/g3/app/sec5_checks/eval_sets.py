#!/usr/bin/env python3
"""Single-generator evaluations, before and after matching, with the paper's own code: control nodes, one-parameter
scans, Herwig with AlphaIn limited to 0.1005-0.112 and Herwig with AlphaIn at its default (paired with the stored
2000 nodes). Restartable: eval_sets.npz."""
import multiprocessing as mp, time, sys
from s5common import *
NW = int(sys.argv[1]); OUT = HERE + '/eval_sets.npz'; S = {}


def work(i):
    g, th = S['tasks'][i][0], S['th'][i]
    mix, ref, calc = S['mix'], S['ref'], S['calc']
    f = mix.heads[g].logit(ref.A, th, False)/mix.T; f = f - maxent.logsumexp(f)
    w, info = impose1(f, ref.inwin, ref.F, calc)
    return i, ref.predict(np.exp(f)), ref.predict(w)


def main():
    t0 = time.time(); mix, ref, calc = setup(); z = np.load(STORED)
    nodes, lo, hi = z['nodes'], z['box_lo'], z['box_hi']
    tasks, th = [], []
    def add(tag, g, t): tasks.append((g, tag)); th.append(np.asarray(t, float))
    for n in range(0, 2000, 100):                       # control: 20 stored nodes, every generator
        for g in mix.gens: add(f'ctrl:{n}', g, nodes[n][mix.own[g]])
    for g in mix.gens: add('central', g, CEN[mix.own[g]])
    x, wx = np.polynomial.legendre.leggauss(8)           # one parameter over its range, the others at the defaults
    for g in mix.gens:
        for k in mix.own[g]:
            for a, xx in enumerate(x):
                t = CEN.copy(); t[k] = lo[k] + (hi[k] - lo[k])*(xx + 1)/2; add(f'scan:{k}:{a}', g, t[mix.own[g]])
    own = mix.own['herwig']; ia = own[0]
    assert abs(lo[ia] - .1005) < 1e-9 and abs(hi[ia] - .13) < 1e-9, (lo[ia], hi[ia])
    for n in range(2000):                                # Herwig, AlphaIn mapped onto [0.1005, 0.112]
        t = nodes[n].copy(); t[ia] = .1005 + (.112 - .1005)*(t[ia] - lo[ia])/(hi[ia] - lo[ia]); add(f'h112:{n}', 'herwig', t[own])
    for n in range(2000):                                # Herwig, AlphaIn at the default, the others over the prior
        t = nodes[n].copy(); t[ia] = CEN[ia]; add(f'hdef:{n}', 'herwig', t[own])
    N = len(tasks); Y0, Y, done = np.zeros((N, 69)), np.zeros((N, 69)), np.zeros(N, bool)
    if os.path.exists(OUT):
        c = np.load(OUT); assert len(c['done']) == N; Y0, Y, done = c['before'].copy(), c['after'].copy(), c['done'].copy()
    S.update(mix=mix, ref=ref, calc=calc, tasks=tasks, th=th)
    def save():
        np.savez(OUT + '.tmp.npz', before=Y0, after=Y, done=done, tags=np.array([t[1] for t in tasks]), gens=np.array([t[0] for t in tasks]))
        os.replace(OUT + '.tmp.npz', OUT)
    todo = np.flatnonzero(~done); print(f'{N} tasks, {len(todo)} to do, {time.time()-t0:.0f} s', flush=True); n0 = 0
    with mp.get_context('fork').Pool(NW) as pool:
        for i, a, b in pool.imap_unordered(work, todo, chunksize=1):
            Y0[i], Y[i], done[i] = a, b, True; n0 += 1
            if n0 % 100 == 0: save(); print(f'{done.sum()}/{N} {time.time()-t0:.0f} s', flush=True)
    save()
    d0 = d1 = 0.
    for i, (g, tag) in enumerate(tasks):
        if tag.startswith('ctrl:'):
            n = int(tag[5:]); d0 = max(d0, np.abs(Y0[i]/z['pure_draws_before_' + g][n] - 1)[:27].max()); d1 = max(d1, np.abs(Y[i]/z['pure_draws_' + g][n] - 1)[:27].max())
        if tag == 'central':
            d0 = max(d0, np.abs(Y0[i]/z[g + '_before'] - 1)[:27].max()); d1 = max(d1, np.abs(Y[i]/z[g + '_after'] - 1)[:27].max())
    print(f'CONTROL against the stored run: largest relative difference before {d0:.2e}, after {d1:.2e}')
    print(f'DONE {time.time()-t0:.0f} s')


main()
