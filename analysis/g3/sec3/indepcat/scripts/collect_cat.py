"""Conventional DCTR at the independent points in Table 2's convention (as indepall/scripts/collect_f320.py for fac), the
controls against the published held-out scores, and the truncation test at 1.6e5 events. -> results_cat.json"""
import json, os
from math import sqrt
import numpy as np
L = '/mnt/beegfs/bassi/reweighting/lmx_runs'; IC = L + '/g3sec3/indepcat'; IA = L + '/g3sec3/indepall'; DW = L + '/g3sec3/dctr/work/output'; RB = L + '/stats/farm_reselB/output'; OO = L + '/maxent_code/output/oos'
OBS6 = ['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy', 'nbaryon', 'strange']
def load(p): d = json.load(open(p)); return d if 'per_point' in d else list(d.values())[0]
def one(p, divided=False):
    d = load(p); B = d['nbins_used']; obs = [o for o in OBS6 if o in B]; fb = {o: 1. if divided else sqrt((B[o] - 1)/B[o]) for o in obs}
    pp = {k: {o: v[o]*fb[o] for o in obs} for k, v in d['per_point'].items()}; assert abs(d['temperature'] - 1) < 1e-12, p
    return dict(m=float(np.mean([np.mean(list(v.values())) for v in pp.values()])), uni=float(np.mean([d['width_uniform'][o]*fb[o] for o in obs])), pp=pp, n=len(pp), ev=sorted(set(d['n_held_events'].values())), obs={o: float(np.mean([v[o] for v in pp.values()])) for o in obs})
print('CONTROLS, new against published held-out scores, raw per-point per-observable widths')
for new, old in (('trunc_A_cat_s0', 'p2augfullstrict_A_cat_s0'), ('trunc_B_cat_s0', 'p2augfullstrict_B_cat_s0'), ('trunc_C_cat_s0', 'p2augfullstrict_C_cat_s0'), ('trunc_E_cat_s0', 'p2v3fullstrict_E_cat_s0'), ('ctrl_F_cat_s0', 'p2v3fullstrict_F_cat_s0'), ('ctrl_P_cat_s0', DW + '/score_PCAT9s0_strict.json'), ('ctrl_MIX_cat_s0', DW + '/score_G3CAT9s0_strict.json')):
    p = f'{IC}/results/{new}.json'; q = old if old[0] == '/' else f'{OO}/{old}.json'
    if not os.path.exists(p): print(new, 'missing'); continue
    a, b = load(p), load(q); assert set(a['per_point']) == set(b['per_point']), new
    d = max(abs(a['per_point'][k][o] - b['per_point'][k][o]) for k in a['per_point'] for o in a['per_point'][k]); print(f'{new:18s} points {len(a["per_point"])} largest difference {d:.1e}  master {a["master"]:.6f} {b["master"]:.6f}')
out = {}
print('\nTABLE (B-divided, 1.6e5 events)\nrow   points  DCTR independent   factorized independent   DCTR held-out   uniform independent (cat, fac runs)')
for r, c in (('A', 'A'), ('B', 'B'), ('C', 'C'), ('D', 'E'), ('E', 'F'), ('P', 'P'), ('Mix', 'MIX')):
    ps = [f'{IC}/results/indf320_{c}_cat_s{k}.json' for k in range(3)]
    if not all(map(os.path.exists, ps)): print(r, 'missing', [os.path.exists(p) for p in ps]); continue
    fs = [f'{IA}/run_g3/output/score_indf320_G3X9s{k}.json' if c == 'MIX' else f'{IA}/results/indf320_{c}_fac_s{k}.json' for k in range(3)]
    hs = {'P': [f'{DW}/score_PCAT9s{k}_strict.json' for k in range(3)], 'MIX': [f'{DW}/score_G3CAT9s{k}_strict.json' for k in range(3)]}.get(c) or [f'{OO}/{"p2v3fullstrict" if c in "EF" else "p2augstrict" if c + str(k) == "C2" else "p2augfullstrict"}_{c}_cat_s{k}.json' for k in range(3)]
    X, F, H = [one(p) for p in ps], [one(p) for p in fs], [one(p) for p in hs]; s = lambda v: (float(np.mean([x['m'] for x in v])), float(np.std([x['m'] for x in v], ddof=1)))
    assert all(set(x['pp']) == set(F[0]['pp']) for x in X), r; a = np.array([[np.mean(list(x['pp'][k].values())) for k in F[0]['pp']] for x in X]).mean(0) - np.array([[np.mean(list(x['pp'][k].values())) for k in F[0]['pp']] for x in F]).mean(0)
    out[r] = dict(dctr=s(X), dctr_by_network=[x['m'] for x in X], fac=s(F), dctr_heldout=s(H), uniform=X[0]['uni'], n_points=X[0]['n'], events=X[0]['ev'], per_obs={o: float(np.mean([x['obs'][o] for x in X])) for o in X[0]['obs']}, diff_dctr_minus_fac=[float(a.mean()), float(a.std(ddof=1)/sqrt(len(a)))], files=ps)
    print(f'{r:4s} {X[0]["n"]:3d}  {s(X)[0]:.3f} ± {s(X)[1]:.3f}   {s(F)[0]:.3f} ± {s(F)[1]:.3f}   {s(H)[0]:.3f} ± {s(H)[1]:.3f}   {X[0]["uni"]:.1f} {F[0]["uni"]:.1f}   DCTR - factorized {a.mean():+.3f} ± {a.std(ddof=1)/sqrt(len(a)):.3f}   networks {[round(x["m"], 3) for x in X]}   events {X[0]["ev"]}')
print('\nTRUNCATION'); tr = {}
for c in 'ABCE':
    for lab, p in (('4e4, published', f'{RB}/p2trunc_{c}_cat_s0.json'), ('1.6e5', f'{IC}/results/trunc_{c}_cat_s0.json')):
        if not os.path.exists(p): print(c, lab, 'missing'); continue
        t = load(p)['truncation']; f = t['closure_full']; q = {int(k): v - f for k, v in t['closure_truncated'].items()}; tr[c + ' ' + lab] = dict(rank=t['rank_within_0_02'], full=f, excess=q)
        print(f'{c} {lab:15s} count within 0.02: {t["rank_within_0_02"]}  K2 {t["K2"]}  full {f:.3f}  excess ' + ' '.join(f'{k}:{v:+.3f}' for k, v in q.items() if k <= 20))
json.dump(dict(table=out, truncation=tr), open(IC + '/results_cat.json', 'w'), indent=1)
