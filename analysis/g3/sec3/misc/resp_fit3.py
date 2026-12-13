#!/usr/bin/env python3
"""g3sec3/misc (fork D): lmx_runs/arch/analysis resp_fit.py and resp_axes.py for the three generators. Sherpa and
Herwig from arch's resp_runs.json (the 720 training runs), Pythia from resp_p.json (the 360 Stage P training runs).
Per generator and observable, in units of the median per-run statistical error se of an 80k-event run:
  spread    standard deviation of the run means over the box
  lin_res, quad_res  residuals of linear and full quadratic fits in the standardized parameters (dof-corrected)
  nl_frac   share of the parameter-driven variance the linear fit misses, (lin_res^2 - quad_res^2)/spread^2
  slope     linear slope over the half-range of each parameter (resp_axes.py), and the curvature share by parameter
Also the paper's two sentences: the largest move of the baryon count (BaryonShiftErrors, the largest |slope| over
the half-range) and the shower coupling's move of the event shapes relative to Sherpa's (HerwigShowerShiftRatio).
    python resp_fit3.py <arch resp_runs.json> <resp_p.json> <out.json>"""
import json, sys
import numpy as np
RA = json.load(open(sys.argv[1])); RP = json.load(open(sys.argv[2]))
OBS = ['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy', 'nbaryon']
SHAPES = ['1_minus_thrust', 'B_total', 'rho_heavy']


def zs(theta, box):
    lo = np.array([b[0] for b in box]); hi = np.array([b[1] for b in box])
    return (np.asarray(theta) - (lo + hi)/2)/((hi - lo)/2)


def design(Z, quad):
    cols = [np.ones(len(Z))] + [Z[:, i] for i in range(Z.shape[1])]
    if quad:
        for i in range(Z.shape[1]):
            for j in range(i, Z.shape[1]):
                cols.append(Z[:, i]*Z[:, j])
    return np.stack(cols, 1)


def fit(X, y, w):
    sw = np.sqrt(w); b, *_ = np.linalg.lstsq(X*sw[:, None], y*sw, rcond=None); r = (y - X @ b)*sw
    return float(np.sum(r**2)/(len(y) - X.shape[1])), b


gens = {}
for g in ('S', 'H'):
    tr = [r for r in RA['runs'].values() if r['kind'] == 'train' and (r['theta'][-1] == 0) == (g == 'S')]
    box = RA['s_box'] if g == 'S' else RA['h_box']; ax = RA['s_axes'] if g == 'S' else RA['h_axes']
    Z = np.array([zs(r['theta'][:8] if g == 'S' else r['theta'][8:16], box) for r in tr])
    gens[g] = (tr, Z, ax)
trp = list(RP['runs'].values())
gens['P'] = (trp, np.array([zs(r['theta'], RP['p_box']) for r in trp]), RP['p_axes'])

res = {}
for g, (tr, Z, ax) in gens.items():
    res[g] = dict(n_runs=len(tr), axes=ax, obs={})
    lin = design(Z, False)
    for o in OBS:
        y = np.array([r[o][0] for r in tr]); se = np.array([r[o][1]/np.sqrt(r['n']) for r in tr])
        w = 1/se**2; s0 = float(np.median(se)); ybar = np.sum(w*y)/np.sum(w)
        spread = float(np.sqrt(np.sum(w*(y - ybar)**2)/np.sum(w))/s0)
        lv, bl = fit(lin, y, w); qv, _ = fit(design(Z, True), y, w)
        lr, qr = np.sqrt(lv), np.sqrt(qv)
        share = []
        for i in range(8):
            vi, _ = fit(np.column_stack([lin] + [Z[:, i]*Z[:, j] for j in range(8)]), y, w); share.append(max(lv - vi, 0))
        share = np.array(share)/max(sum(share), 1e-300)
        res[g]['obs'][o] = dict(spread=spread, lin_res=lr, quad_res=qr, nl_frac=(lr**2 - qr**2)/max(spread**2, 1e-12),
                                slope={a: float(bl[1 + i]/s0) for i, a in enumerate(ax)},
                                curv_share={a: float(share[i]) for i, a in enumerate(ax)}, se=s0, mean=float(ybar))

# the sentences
bary = {g: max(((a, abs(s)) for a, s in res[g]['obs']['nbaryon']['slope'].items()), key=lambda t: t[1]) for g in res}
other = {g: max(abs(s) for o in OBS if o != 'nbaryon' for s in res[g]['obs'][o]['slope'].values()) for g in res}
shower = {g: {o: abs(res[g]['obs'][o]['slope'][res[g]['axes'][0]]) for o in SHAPES} for g in res}
ratio = {g: {o: shower[g][o]/shower['S'][o] for o in SHAPES} for g in ('H', 'P')}
out = dict(per_generator=res, baryon_largest_slope=bary, largest_slope_other_obs=other, shower_slope_shapes=shower,
           shower_ratio_to_sherpa=ratio,
           shower_ratio_mean={g: float(np.mean(list(v.values()))) for g, v in ratio.items()})
json.dump(out, open(sys.argv[3], 'w'), indent=1)
for g in res:
    print(f'== {g} ({res[g]["n_runs"]} runs)')
    for o in OBS:
        r = res[g]['obs'][o]
        top = sorted(r['curv_share'].items(), key=lambda t: -t[1])[:3]
        print(f"  {o:15s} spread {r['spread']:6.1f} lin {r['lin_res']:6.2f} quad {r['quad_res']:6.2f} nl_frac {r['nl_frac']:.3f} | "
              + ' '.join(f"{a[:8]}:{s:6.1f}" for a, s in r['slope'].items()) + ' | curv ' + ' '.join(f'{a[:8]}:{s:.2f}' for a, s in top))
print('baryon largest |slope| over the half-range (se):', bary, ' largest other:', other)
print('shower coupling slope on the shapes:', shower)
print('ratio to Sherpa:', ratio, out['shower_ratio_mean'])
