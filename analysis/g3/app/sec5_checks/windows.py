#!/usr/bin/env python3
"""Question 4: the matching repeated for other windows. Targets from the paper's NNLL+NLO chain (thrust_chain, np_shift
in maxent_code, the logic of rate_matching_targets.py / targets_nlo_point.py), control: the stored targets."""
from s5common import *
import json, ast
RUN = R + '/lmx_runs/maxent_code'; os.environ.update(THRUST_ORDER='2', RIVET_REF='rivet_ref')
W = {'paper 0.05-1/3': (.05, 1/3), '0.07-1/3': (.07, 1/3), '0.05-0.25': (.05, .25)}
stored = load_targets(TARGETS); names, powers = stored.names, stored.powers
cwd = os.getcwd(); os.chdir(RUN); sys.path.insert(0, RUN)
import np_shift as N, thrust_chain as TC
pt = json.load(open('output/calc_point.json')); asc, a0 = float(pt['alpha_s']), float(pt['alpha_0']); N.SUB_ORDER = int(pt.get('np_sub_order', 2))
ia = int(np.clip(np.searchsorted(TC.ASGRID, asc) - 1, 0, len(TC.ASGRID) - 2)); a1, a2 = TC.ASGRID[ia:ia + 2]; wg = (asc - a1)/(a2 - a1); cum = {}
def targets(win):
    edges = np.linspace(*win, 200001); c = .5*(edges[1:] + edges[:-1]); FW = np.array([c**a*np.log(c)**b for a, b in powers])
    def ev(mu, xv, sch, milan=None, sub=None):
        om, os_ = N.MILAN, N.SUB_ORDER; mom, pw = np.zeros(len(names)), 0.
        if milan: N.MILAN = milan*om
        if sub: N.SUB_ORDER = sub
        try:
            for al, w in ((a1, 1 - wg), (a2, wg)):
                k = (mu, xv, sch, al)
                if k not in cum: t, m = TC.build(*k); cum[k] = (t, N.sanitize(m/m[-1])[0])
                t, S = cum[k]; d = np.diff(N.cum_eval(edges, t + N.shift(mu, a0, asmz=al), S)); mom += w*(FW @ d)/d.sum(); pw += w*d.sum()
        finally: N.MILAN, N.SUB_ORDER = om, os_
        return mom, pw
    c0, p0 = ev(1., 1., 'logR'); v, r = {}, {}
    for l in stored.variations:
        if l.startswith('('): m = ast.literal_eval(l); v[l], r[l] = ev(*m[:3])
        elif l.startswith('milan'): v[l], r[l] = ev(1., 1., 'logR', milan=1.2 if l.endswith('up') else .8)
        else: v[l], r[l] = ev(1., 1., 'logR', sub=int(l[3:]))
    S = sum(.5*np.outer(v[a] - c0, v[a] - c0) for p in maxent.SCALE_PAIRS for a in p) + np.outer(v[maxent.SCHEME] - c0, v[maxent.SCHEME] - c0)
    return Targets(names, c0, S, win, variations=v, floor_rel=stored.floor_rel, powers=powers, rate=p0, rate_variations=r)
T = {k: targets(w) for k, w in W.items()}; os.chdir(cwd)
t = T['paper 0.05-1/3']; rel = lambda a, b: float(np.max(np.abs(np.asarray(a)/np.asarray(b) - 1)))
print('CONTROL targets rebuilt against the stored file: moments', rel(t.c, stored.c), 'Sigma', float(np.abs(t.sigma - stored.sigma).max()/np.abs(stored.sigma).max()), 'rate', rel(t.rate, stored.rate),
      'variations', max(rel(t[l], stored[l]) for l in stored.variations), 'their rates', max(rel(t.rate_variations[l], stored.rate_variations[l]) for l in stored.variations))
mix, ref, calc = setup(); gs = mix.gens; fac = L.factor_vectors(FACTORS, gs); z = np.load(STORED); lw0 = mix.log_weights(ref.A, CEN)
res = {}
for k, tt in T.items():
    iw, F = tt.functions(ref.tau); y = {}; d = {g: {} for g in gs}; pre = {}
    for g in gs:
        w, info = impose1(lw0[g], iw, F, tt); y[g] = ref.predict(w); pre[g] = info['pwin_before']
        sd = np.sqrt(np.diag(tt.sigma) + (tt.floor_rel*tt.c)**2); w0 = np.exp(lw0[g]); pull = np.abs((w0[iw] @ F/w0[iw].sum() - tt.c)/sd).max(); pull1 = np.abs((w[iw] @ F/w[iw].sum() - tt.c)/sd).max()
        for l in tt.variations: d[g][l] = ref.predict(impose1(lw0[g], iw, F, tt, l)[0]) - y[g]
        print(f'{k} {g}: window fraction before {pre[g]:.4f}, calculated {tt.rate:.4f}, largest moment pull before {pull:.2f}, after {pull1:.4f}')
    raw = sum(y[g] for g in gs)/3; conv = sum(y[g]*fac[g] for g in gs)/3
    res[k] = dict(raw=raw, conv=conv, up=L.theory_band_mix([d[g] for g in gs], True), dn=L.theory_band_mix([d[g] for g in gs], False), y=y)
p = res['paper 0.05-1/3']
print('CONTROL central against the stored run', rel(p['raw'][:27], z['after'][:27]), rel(p['conv'][:27], z['after_conv'][:27]), 'theory band', rel(p['up'][7:27], z['theory_up'][7:27]), rel(p['dn'][7:27], z['theory_down'][7:27]))
nm = list(L.OBS) + [f'{a:.2f}-{b:.2f}' for a, b in zip(ref.lo, ref.hi)]
b0 = z['before']
print('prediction | paper window: value, theory band +/- %, generator band after % | change % for 0.07-1/3, for 0.05-0.25 | the same in units of the theory band of that sign | own theory band of each window +/-')
for i in list(range(7, 27)) + [5, 6, 2, 3, 4]:
    v = p['raw'][i]; s = f'{nm[i]:10s} {b0[i]:9.5f}->{v:9.5f} +{100*p["up"][i]/v:5.2f} -{100*p["dn"][i]/v:5.2f} gen {100*z["generator"][i]/v:5.2f} |'
    r = []
    for k in list(W)[1:]:
        q = res[k]['raw'][i] - v; r.append((100*q/v, q/(p['up'][i] if q > 0 else p['dn'][i]), 100*res[k]['up'][i]/v, 100*res[k]['dn'][i]/v))
    s += ' '.join(f'{a[0]:+7.3f}' for a in r) + ' | ' + ' '.join(f'{a[1]:+6.3f}' for a in r) + ' | ' + ' '.join(f'+{a[2]:5.2f}-{a[3]:5.2f}' for a in r)
    common = i >= 7 and ref.lo[i - 7] >= .07 - 1e-9 and ref.hi[i - 7] <= .25 + 1e-9
    print(s + ('   <- in all windows' if common else ''))
ii = [i for i in range(7, 27) if ref.lo[i - 7] >= .07 - 1e-9 and ref.hi[i - 7] <= .25 + 1e-9]
for k in list(W)[1:]:
    q = (res[k]['raw']/p['raw'] - 1)[ii]*100; print(k, 'largest change of the common bins', np.abs(q).max(), 'rms', np.sqrt((q**2).mean()))
print('calculated fractions in bins of the window for reference (calc rate)', {k: tt.rate for k, tt in T.items()})
