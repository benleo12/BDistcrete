#!/usr/bin/env python3
"""Questions 1 (cause of the offset) and 3 (AlphaIn limited) from eval_sets.npz and the stored run."""
from s5common import *
z = np.load(STORED); gs = list(L.GENS); fac = L.factor_vectors(FACTORS, gs); e = np.load(HERE + '/eval_sets.npz'); assert e['done'].all()
tag, gen = e['tags'], e['gens']; lo, hi = z['lo'], z['hi']; b12 = [i for i in range(7, 27) if lo[i - 7] >= .05 - 1e-9 and hi[i - 7] <= .30 + 1e-9]
nm = list(L.OBS) + [f'{a:.2f}-{b:.2f}' for a, b in zip(lo, hi)]; XI = np.column_stack([1 - z['nodes'][:, 24] - z['nodes'][:, 25], z['nodes'][:, 24], z['nodes'][:, 25]])
c0 = c1 = 0.
for t, g, a, b in zip(tag, gen, e['before'], e['after']):
    if t.startswith('ctrl:'):
        n = int(t[5:]); c0 = max(c0, np.abs(a/z['pure_draws_before_' + g][n] - 1)[:27].max()); c1 = max(c1, np.abs(b/z['pure_draws_' + g][n] - 1)[:27].max())
print('CONTROL 60 stored evaluations repeated: largest relative difference', c0, c1)
def pick(p):
    m = np.array([t.startswith(p) for t in tag]); return e['before'][m], e['after'][m]
Yf = {'before': {g: z['pure_draws_before_' + g] for g in gs}, 'after': {g: z['pure_draws_' + g] for g in gs}}
cen = {'before': {g: z[g + '_before'] for g in gs}, 'after': {g: z[g + '_after'] for g in gs}}
h112 = dict(zip(('before', 'after'), pick('h112:'))); hdef = dict(zip(('before', 'after'), pick('hdef:')))
mixd = lambda Y, F=None: sum(XI[:, [k]]*Y[g]*(1 if F is None else F[g]) for k, g in enumerate(gs))
obs = [1, 2, 3, 4, 5, 6, 0] + b12
print('\nQ1: mean of the draws minus the default, in units of the PAPER band: full prior | AlphaIn fixed at its default (others over the prior) | AlphaIn 0.1005-0.112 (own band)')
for s, c, sd in (('before', z['before'], z['generator_before']), ('after', z['after'], z['generator'])):
    D = mixd(Yf[s]); Dd = mixd({**Yf[s], 'herwig': hdef[s]}); Dl = mixd({**Yf[s], 'herwig': h112[s]}); sl = Dl.std(0, ddof=1)
    print(s)
    for i in obs:
        if sd[i] < 1e-12: continue
        print(f'  {nm[i]:10s} {(D[:, i].mean()-c[i])/sd[i]:+6.2f} | {(Dd[:, i].mean()-c[i])/sd[i]:+6.2f} | {(Dl[:, i].mean()-c[i])/sd[i]:+6.2f}  in its own band {(Dl[:, i].mean()-c[i])/sl[i]:+6.2f}')
x, wx = np.polynomial.legendre.leggauss(8); sc = {t: i for i, t in enumerate(tag)}
print('\nQ1: one parameter over its range, the others at the defaults: (mean - default)/3 in units of the paper band, before (largest five) and sum over the parameters')
for s, c, sd in (('before', z['before'], z['generator_before']), ('after', z['after'], z['generator'])):
    E = np.array([sum(.5*wx[a]*e[s][sc[f'scan:{k}:{a}']] for a in range(8)) - cen[s][gs[k//8]] for k in range(24)])/3
    print(s)
    for i in [1, 2, 3, 4, 5, 6, 7 + 7, 7 + 10, 7 + 15, 7 + 16]:
        if sd[i] < 1e-12: continue
        v = E[:, i]/sd[i]; o = np.argsort(-np.abs(v))[:5]; tot = [((Yf[s][g][:, i].mean() - cen[s][g][i])/3/sd[i]) for g in gs]
        print(f'  {nm[i]:10s} ' + ', '.join(f'{PAR[k]} {v[k]:+.2f}' for k in o) + ' | one-at-a-time sums S H P ' + ' '.join(f'{v[8*k:8*k+8].sum():+.2f}' for k in range(3)) + ' | full S H P ' + ' '.join(f'{t:+.2f}' for t in tot))
print('position of the defaults in the ranges:', {PAR[k]: round(float((CEN[k] - z['box_lo'][k])/(z['box_hi'][k] - z['box_lo'][k])), 3) for k in range(24)})
print('\nQ3 band in % of the default prediction (DELPHI factors in the bins, as the paper): paper range | AlphaIn 0.1005-0.112; before, after; [stored draws with AlphaIn < 0.112 as a check]')
sel = z['nodes'][:, 8] < .112; print('stored draws below 0.112:', sel.sum())
R0 = {}
for s, c in (('before', z['before_conv']), ('after', z['after_conv'])):
    f = mixd(Yf[s], fac); l = mixd({**Yf[s], 'herwig': h112[s]}, fac); R0[s] = (100*f.std(0, ddof=1)/c, 100*l.std(0, ddof=1)/c, 100*f[sel].std(0, ddof=1)/c)
with np.errstate(all='ignore'):
    for i in obs + [j for j in range(7, 27) if j not in b12]:
        print(f'  {nm[i]:10s} before {R0["before"][0][i]:7.2f} -> {R0["before"][1][i]:7.2f} [{R0["before"][2][i]:7.2f}] ratio {R0["before"][1][i]/R0["before"][0][i]:.2f} | after {R0["after"][0][i]:7.3f} -> {R0["after"][1][i]:7.3f} [{R0["after"][2][i]:7.3f}]')
for s in ('before', 'after'): print(f'  twelve bins {s}: paper range {R0[s][0][b12].min():.3f} to {R0[s][0][b12].max():.3f}, limited {R0[s][1][b12].min():.3f} to {R0[s][1][b12].max():.3f}; bootstrap error of a band about {100/np.sqrt(4000):.1f} % of itself')
for s in ('before', 'after'):
    f = mixd(Yf[s]); l = mixd({**Yf[s], 'herwig': h112[s]}); print('  absolute sd', s, {nm[i]: (float(f'{f[:, i].std(ddof=1):.3g}'), float(f'{l[:, i].std(ddof=1):.3g}')) for i in [1, 2, 3, 4, 5, 6]})
print('  share of the variance from each generator\'s own parameters (5/27 Var y_g over the total), %: paper range S H P shares | limited S H P shares')
Cx = np.full((3, 3), 2/27 - 1/9); np.fill_diagonal(Cx, 5/27 - 1/9)
def shares(Y, i):
    m = np.array([Y[g][:, i].mean() for g in gs]); w = 5/27*np.array([Y[g][:, i].var(ddof=1) for g in gs]); b = m @ Cx @ m; return 100*np.r_[w, b]/(w.sum() + b)
for s in ('before', 'after'):
    a = []; b = []
    for i in obs:
        if z['generator'][i] < 1e-12 and s == 'after': continue
        p, q = shares(Yf[s], i), shares({**Yf[s], 'herwig': h112[s]}, i)
        if i in b12: a.append(p); b.append(q)
        print(f'  {s} {nm[i]:10s} ' + ' '.join(f'{v:5.1f}' for v in p) + ' | ' + ' '.join(f'{v:5.1f}' for v in q))
    a, b = np.array(a), np.array(b); print(f'  {s} twelve bins, Herwig: paper range {a[:, 1].min():.0f} to {a[:, 1].max():.0f}, mean {a[:, 1].mean():.0f}; limited {b[:, 1].min():.0f} to {b[:, 1].max():.0f}, mean {b[:, 1].mean():.0f}')
print('  Herwig variance before from AlphaIn alone (1 - Var at AlphaIn fixed at its default / Var), indicative:', {nm[i]: round(float(1 - hdef['before'][:, i].var()/Yf['before']['herwig'][:, i].var()), 2) for i in [1, 2, 5, 6, 14, 17, 23]})
# Q2 cross-check: the log decomposition of each generator's bins outside the window
print('\nQ2 per generator, ln y = ln s + ln(1-P): sd in %, correlation')
for g in gs:
    y = Yf['before'][g]; Q = np.log(1 - y[:, 1])
    for i in (7, 8, 9, 10, 11, 25, 26):
        s = np.log(y[:, i]) - Q; print(f'  {g:7s} {nm[i]} ln y {100*np.log(y[:, i]).std():6.1f} ln s {100*s.std():6.1f} ln(1-P) {100*Q.std():5.1f} corr {np.corrcoef(s, Q)[0, 1]:+.2f} slope dlns/dln(1-P) {np.polyfit(Q, s, 1)[0]:+.2f}')
