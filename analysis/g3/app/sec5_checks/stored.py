#!/usr/bin/env python3
"""Questions 1, 2, 6 and the variance shares of 3 from the stored rate_shape.npz."""
import json
from s5common import *
np.set_printoptions(linewidth=200, precision=3, suppress=True)
z = np.load(STORED); gs = ['sherpa', 'herwig', 'pythia']; fac = L.factor_vectors(FACTORS, gs)
lo, hi = z['lo'], z['hi']; b12 = np.flatnonzero((lo >= .05 - 1e-9) & (hi <= .30 + 1e-9)) + 7
XI = np.column_stack([1 - z['nodes'][:, 24] - z['nodes'][:, 25], z['nodes'][:, 24], z['nodes'][:, 25]])
Y0 = {g: z['pure_draws_before_' + g] for g in gs}; Y1 = {g: z['pure_draws_' + g] for g in gs}
lab = [f'{a:.2f}-{b:.2f}' for a, b in zip(lo, hi)]; OBS = list(L.OBS)
# --- controls
rel = lambda a, b: float(np.max(np.abs(a/b - 1)))
mixd = lambda Y, F=None: sum(XI[:, [k]]*Y[g]*(1 if F is None else F[g]) for k, g in enumerate(gs))
D0, D1, D0c, D1c = mixd(Y0), mixd(Y1), mixd(Y0, fac), mixd(Y1, fac)
print('CONTROL draws rebuilt from the pure draws:', rel(D0[:, :27], z['draws_before'][:, :27]), rel(D1[:, :27], z['draws'][:, :27]))
g0 = 100*D0c.std(0, ddof=1)/z['before_conv']; g1 = 100*D1c.std(0, ddof=1)/z['after_conv']
print('CONTROL paper: before 4.7-13, after 0.085-0.59 | here', g0[b12].min(), g0[b12].max(), g1[b12].min(), g1[b12].max())
print('CONTROL paper: Nch 18.01 -> 18.17, sd 0.69 -> 0.56; thrust sd 0.0040 -> 0.00077; Nb sd 0.27 | here', z['before'][5], z['after'][5], D0[:, 5].std(ddof=1), D1[:, 5].std(ddof=1), D0[:, 2].std(ddof=1), D1[:, 2].std(ddof=1), D0[:, 6].std(ddof=1))
# --- Q1
print('\nQ1 offset (mean of draws - default)/band; then each generator xibar*(mean - default)/band; residual; not converted')
idx = [1, 2, 3, 4, 5, 6, 0] + list(b12); names = [OBS[i] for i in range(7)] + lab
for nm, D, c, Y, suf in (('before', D0, z['before'], Y0, '_before'), ('after', D1, z['after'], Y1, '_after')):
    sd = D.std(0, ddof=1); tot = (D.mean(0) - c)
    part = np.array([(Y[g].mean(0) - z[g + suf])/3 for g in gs])
    se = 1/np.sqrt(2000)
    print(nm, 'obs | default, mean, sd | offset/sd | S H P parts/sd | LHS xi-theta remainder/sd')
    for i in idx:
        if sd[i] < 1e-12: print(f'  {names[i]:10s} fixed'); continue
        print(f'  {names[i]:10s} {c[i]:9.5f} {D[:, i].mean():9.5f} {sd[i]:9.6f} | {tot[i]/sd[i]:+6.2f} | ' + ' '.join(f'{p[i]/sd[i]:+6.2f}' for p in part) + f' | {(tot[i]-part[:, i].sum())/sd[i]:+6.3f}')
    r = np.abs(tot[b12]/sd[b12]); print('  twelve bins |offset|/sd: min', r.min(), 'max', r.max(), 'rms', np.sqrt((r**2).mean()))
    ownsd = {g: (Y[g].mean(0) - z[g + suf])/Y[g].std(0, ddof=1) for g in gs}
    for g in gs: print(f'  {g}: own offset in units of its own spread:', ' '.join(f'{names[i]}:{ownsd[g][i]:+.2f}' for i in [1, 2, 3, 4, 5, 6] + list(b12) if np.isfinite(ownsd[g][i]) and Y[g][:, i].std() > 1e-12))
# --- Q2
print('\nQ2 generator band, percent of the central prediction, all bins: before, after (raw), before, after (DELPHI factors); percent of the draws mean')
for i in range(7, 27):
    print(f'  {names[i]:10s} raw {100*D0[:, i].std(ddof=1)/z["before"][i]:8.2f} {100*D1[:, i].std(ddof=1)/z["after"][i]:8.2f}  conv {g0[i]:8.2f} {g1[i]:8.2f}  of mean {100*D0[:, i].std(ddof=1)/D0[:, i].mean():8.2f} {100*D1[:, i].std(ddof=1)/D1[:, i].mean():8.2f}  abs sd {D0[:, i].std(ddof=1):.5f} {D1[:, i].std(ddof=1):.5f} central {z["before"][i]:.5f} {z["after"][i]:.5f}')
Pc = z['after'][1]
print('decomposition outside the window: y = sum xi (1-P_g) s_g before, (1-Pcalc) sum xi s_g after')
out = [i for i in range(7, 27) if hi[i - 7] <= .05 + 1e-9 or lo[i - 7] >= 1/3 - 1e-9]
s = {g: Y0[g]/(1 - Y0[g][:, [1]]) for g in gs}                       # conditional shape outside
print('  CONTROL (1-Pcalc) s_g equals the stored matched draws:', max(rel(((1 - Pc)*s[g])[:, out], Y1[g][:, out]) for g in gs))
Q = {g: 1 - Y0[g][:, [1]] for g in gs}
c = z['before']; s0 = {g: z[g + '_before']/(1 - z[g + '_before'][1]) for g in gs}
qm = 1 - D0[:, 1].mean()
SH = sum(XI[:, [k]]*s[g] for k, g in enumerate(gs))                    # mixture shape term
for i in out:
    y = D0[:, i]; a = qm*SH[:, i]; b = y - a                          # a: shapes at a fixed outside fraction, b: the fraction's fluctuation
    m = y.mean(); V = lambda u, v: np.cov(u, v)[0, 1]/m**2*1e4
    print(f'  {names[i]:10s} var before {V(y,y):9.2f} = shapes {V(a,a):9.2f} + fraction {V(b,b):8.2f} + 2cov {2*V(a,b):9.2f} | corr {np.corrcoef(a,b)[0,1]:+.2f} | sd shapes {np.sqrt(V(a,a)):6.2f} % vs before {np.sqrt(V(y,y)):6.2f} %')
print('  total variance: between-generator (shares) and within-generator (parameters), before | after, percent of the total')
E2 = 5/27; Cx = np.full((3, 3), 2/27 - 1/9); np.fill_diagonal(Cx, 5/27 - 1/9)
def vdec(Y, i):
    m = np.array([Y[g][:, i].mean() for g in gs]); v = np.array([Y[g][:, i].var(ddof=1) for g in gs])
    bt = float(m @ Cx @ m); w = E2*v; return bt, w, bt + w.sum()
for i in range(7, 27):
    r = []
    for Y in (Y0, Y1):
        bt, w, t = vdec(Y, i); r.append(f'{100*bt/t:5.1f} S {100*w[0]/t:5.1f} H {100*w[1]/t:5.1f} P {100*w[2]/t:5.1f}')
    print(f'  {names[i]:10s} shares {r[0]} | {r[1]} | formula/draws sd {np.sqrt(vdec(Y0,i)[2])/D0[:,i].std(ddof=1):.3f} {np.sqrt(vdec(Y1,i)[2])/D1[:,i].std(ddof=1):.3f}')
print('Q3 share of Herwig own parameters before matching, observables'); 
for i in range(7):
    bt, w, t = vdec(Y0, i); print(f'  {names[i]:10s} shares {100*bt/t:5.1f} S {100*w[0]/t:5.1f} H {100*w[1]/t:5.1f} P {100*w[2]/t:5.1f}')
print('per generator: defaults and spread of the outside shape and window fraction')
for g in gs:
    print(' ', g, 'P default', z[g + '_before'][1], 'mean', Y0[g][:, 1].mean(), 'sd', Y0[g][:, 1].std())
    print('    bins', [names[i] for i in out]); print('    before default', z[g + '_before'][out]); print('    mean', Y0[g][:, out].mean(0)); print('    sd/mean %', 100*Y0[g][:, out].std(0)/Y0[g][:, out].mean(0)); print('    after sd/mean %', 100*Y1[g][:, out].std(0)/Y1[g][:, out].mean(0))
    print('    corr of outside shape with 1-P', [round(float(np.corrcoef(s[g][:, i], Q[g][:, 0])[0, 1]), 2) for i in out])
# --- Q6
print('\nQ6'); V = [str(l) for l in np.load(TARGETS)['variation_names']]; print(V)
d = {g: {l: z[f'{g}_delta_{l}']*fac[g] for l in V} for g in gs}
(p1, p2), SC, DI = maxent.SCALE_PAIRS, maxent.SCHEME, maxent.DISPERSIVE
X = L.prior_grid(3, 300); Dm = {l: X @ np.stack([d[g][l][:27] for g in gs]) for l in V}
f = lambda v, up: np.maximum(v if up else -v, 0)
def parts(up):
    return dict(muR=np.maximum(f(Dm[p1[0]], up), f(Dm[p1[1]], up))**2, xV=np.maximum(f(Dm[p2[0]], up), f(Dm[p2[1]], up))**2, scheme=f(Dm[SC], up)**2,
                disp3=sum(f(Dm[l], up)**2 for l in DI)/3, milan=np.maximum(f(Dm['milan_up'], up), f(Dm['milan_dn'], up))**2, sub2=f(Dm['sub2'], up)**2)
c = z['after_conv'][:27]
for up, st, nm in ((True, 'theory_up_conv', 'up'), (False, 'theory_down_conv', 'down')):
    P = {k: v.mean(0) for k, v in parts(up).items()}; tot = P['muR'] + P['xV'] + P['scheme'] + P['disp3']
    alt = P['muR'] + P['xV'] + P['scheme'] + P['milan']
    print(nm, 'CONTROL against stored band:', rel(np.sqrt(tot)[7:27], z[st][7:27]))
    pc = lambda v: 100*np.sqrt(v)/c
    print(f'  {"bin":10s} band%  | alone in %: scheme  muR   xV  scales  disp(1/3) | share of variance %: scheme scales disp | no scheme % | alternative Milan pair %  milan alone %')
    for i in list(range(7, 27)) + [1, 2, 3, 4, 5, 6]:
        if not tot[i] > 0: continue
        print(f'  {names[i]:10s} {pc(tot)[i]:6.2f} | {pc(P["scheme"])[i]:6.2f} {pc(P["muR"])[i]:6.2f} {pc(P["xV"])[i]:6.2f} {pc(P["muR"]+P["xV"])[i]:6.2f} {pc(P["disp3"])[i]:6.2f} | {100*P["scheme"][i]/tot[i]:5.1f} {100*(P["muR"]+P["xV"])[i]/tot[i]:5.1f} {100*P["disp3"][i]/tot[i]:5.1f} | {pc(tot-P["scheme"])[i]:6.2f} | {pc(alt)[i]:6.2f} {pc(P["milan"])[i]:6.2f}' + ('   <- 12' if i in b12 else ''))
    print('  twelve bins: band', pc(tot)[b12].min(), pc(tot)[b12].max(), ' alternative', pc(alt)[b12].min(), pc(alt)[b12].max(), ' no scheme', pc(tot-P['scheme'])[b12].min(), pc(tot-P['scheme'])[b12].max())
print('signed displacements of the equal mixture, % of prediction, per variation'); xb = {l: sum(d[g][l][:27] for g in gs)/3 for l in V}
for i in range(7, 27): print(f'  {names[i]:10s} ' + ' '.join(f'{100*xb[l][i]/c[i]:+7.2f}' for l in V))
