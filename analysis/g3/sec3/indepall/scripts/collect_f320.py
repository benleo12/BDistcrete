#!/usr/bin/env python3
"""The independent points in Table 2's convention (g3sec3/indepall, Dec 23): results.json (the macros numbers_g3.tex
takes from this part) and summary.md.

Convention of Table 2 (make_numbers.py, g3sec3/misc/tables.py): runs k = 1..4 of every point (3.2e5 events, the scorer
reports on a random half, 1.6e5), calibration constant 1, every width times sqrt((B-1)/B) with B the result's
nbins_used, the closure width of a network = the mean over points of the mean over the stage's observables (four for
A, five for B, six from C on), then mean and sample sd over the three networks of the row; uniform weights the same.
  rows     A, B, C, D (code E), E (code F), P: results/indf320_<code>_fac_s<k>.json (score_ind.sh, score_p_ind.sh);
           mixture: run_g3/output/score_indf320_G3X9s<k>.json (score_g3.sbatch)
  table2   the published strict factorized rows, recomputed here from their files with the same code (A to E: the
           B-divided farm_reselB copies; P and the mixture: lmx_runs/pythia/run/output/score_*_strict.json), which must
           give numbers.tex's and numbers_g3.tex's values
  mixture  Sec. 3.4: the 72 independent points against Table 2's strict held-out per-point widths of the same
           networks; groups by generator and by kind of held-out point (release = inner, v3 and pythia = spread);
           uniform weights from the per-point dumps (INDEP_DUMP_CTRL; the held-out ones of the control scoring, the
           uniform widths do not depend on the network); the largest residuals as g3sec3/indep/scripts/check_largest.py
  controls the rescorings that must reproduce Table 2's inputs point by point: run_g3's G3X9s0 on data_g3_f320_nb
           against pythia/run's score_G3X9s0_strict.json, and the earlier ones of this folder (collect_ind.py)
Macros: AccAug{A,B,C}FacIndep(Sd), AccDense{Sherpa,Herwig,Pythia}FacIndep(Sd), AccThreeMixFacIndep(Sd), the uniform
AccAug*UniIndep, ...; IndepPoints{A,B,C,D,E,P,Mix} (Table 1); Indep* of Sec. 3.4. \\IndepHeldSelPercent is gone: the
strict sets hold runs k1..k4 only, and network selection used half of run k0, so no selection event is scored.
    python collect_f320.py      (login node, seconds)"""
import json
from math import sqrt
import numpy as np

L = '/mnt/beegfs/bassi/reweighting/lmx_runs'; IA = f'{L}/g3sec3/indepall'; RB = f'{L}/stats/farm_reselB/output'
PY = f'{L}/pythia/run/output'; RG = f'{IA}/run_g3'
OBS6 = ['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy', 'nbaryon', 'strange']
ROWS = [('A', 'A', 'AugA'), ('B', 'B', 'AugB'), ('C', 'C', 'AugC'), ('D', 'E', 'DenseSherpa'), ('E', 'F', 'DenseHerwig'),
        ('P', 'P', 'DensePythia'), ('Mix', 'MIX', 'ThreeMix')]
T2 = {'A': [f'{RB}/p2augfullstrict_A_fac_s{k}.json' for k in range(3)],
      'B': [f'{RB}/p2augstrict_B_fac_s{k}.json' for k in range(3)],
      'C': [f'{RB}/p2augfullstrict_C_fac_s0.json', f'{RB}/p2augfullstrict_C_fac_s1.json', f'{RB}/p2augstrict_C_fac_s2.json'],
      'E': [f'{RB}/p2v3fullstrict_E_fac_s{k}.json' for k in range(3)], 'F': [f'{RB}/p2v3fullstrict_F_fac_s{k}.json' for k in range(3)],
      'P': [f'{PY}/score_PS9s{k}_strict.json' for k in range(3)], 'MIX': [f'{PY}/score_G3X9s{k}_strict.json' for k in range(3)]}
T2_DIVIDED = {'A', 'B', 'C', 'E', 'F'}          # the farm_reselB copies are divided by B already
PUB = {'AugA': (1.115, 0.020, 5.3), 'AugB': (1.196, 0.011, 10.8), 'AugC': (1.094, 0.058, 6.4), 'DenseSherpa': (1.035, 0.018, 10.3),
       'DenseHerwig': (1.124, 0.004, 12.2)}     # numbers.tex (the paper's file); P and the mixture from numbers_g3.tex below


def load(p):
    d = json.load(open(p)); return d if 'per_point' in d else list(d.values())[0]


def one(p, divided=False):
    d = load(p); B = d['nbins_used']; obs = [o for o in OBS6 if o in B]
    fb = {o: 1.0 if divided else sqrt((B[o] - 1)/B[o]) for o in obs}
    raw = float(np.mean([np.mean([po[o] for o in obs]) for po in d['per_point'].values()]))
    assert abs(raw - d['master']) < 1e-6 and abs(d['temperature'] - 1.0) < 1e-12, p
    pp = {k: {o: po[o]*fb[o] for o in obs} for k, po in d['per_point'].items()}
    return dict(master=float(np.mean([np.mean(list(v.values())) for v in pp.values()])),
                per_obs={o: float(np.mean([v[o] for v in pp.values()])) for o in obs},
                uniform=float(np.mean([d['width_uniform'][o]*fb[o] for o in obs])), n_points=len(pp),
                held_events=sorted(set(d['n_held_events'].values())), per_point=pp, nbins=B, fb=fb)


def three(ps, divided=False):
    r = [one(p, divided) for p in ps]; m = [x['master'] for x in r]
    return dict(master=float(np.mean(m)), sd=float(np.std(m, ddof=1)), by_network=m,
                per_obs={o: float(np.mean([x['per_obs'][o] for x in r])) for o in r[0]['per_obs']},
                uniform=float(np.mean([x['uniform'] for x in r])), n_points=r[0]['n_points'], held_events=r[0]['held_events'],
                files=ps), r


def ind_files(code):
    if code == 'MIX':
        return [f'{RG}/output/score_indf320_G3X9s{k}.json' for k in range(3)]
    return [f'{IA}/results/indf320_{code}_fac_s{k}.json' for k in range(3)]


out = dict(conventions=__doc__.split('\n\n')[0], rows={}, mixture={}, controls={}, macros={})
mm = json.load(open(f'{L}/g3sec3/misc/results.json'))['macros']          # numbers_g3.tex's source of these rows
PUB['DensePythia'] = tuple(float(mm[f'AccP{x}']['value']) for x in ('FacStrict', 'FacStrictSd', 'UniStrict'))
PUB['ThreeMix'] = tuple(float(mm[f'AccThreeMix{x}']['value']) for x in ('FacStrict', 'FacStrictSd', 'UniStrict'))
raw = {}
for row, code, name in ROWS:
    ind, ri = three(ind_files(code)); t2, rt = three(T2[code], code in T2_DIVIDED); raw[code] = (ri, rt)
    assert ind['held_events'] == [320000] and t2['held_events'] == [320000], (row, ind['held_events'], t2['held_events'])
    pub = PUB[name]
    t2['reproduces_published'] = bool(abs(round(t2['master'], 3) - pub[0]) < 1e-9 and abs(round(t2['sd'], 3) - pub[1]) < 1e-9
                                      and abs(round(t2['uniform'], 1) - pub[2]) < 1e-9)
    t2['published'] = dict(fac=pub[0], sd=pub[1], uni=pub[2])
    out['rows'][row] = dict(code=code, name=name, independent=ind, table2_strict=t2)
    M = out['macros']
    src = (f'lmx_runs/g3sec3/indepall (collect_f320.py): {ind["n_points"]} independent points, runs k1..k4 (1.6e5 report '
           f'events), the three networks of Table 2\'s row, T = 1, divided by B; ')
    M[f'Acc{name}FacIndep'] = dict(value=f'{ind["master"]:.3f}', source=src + 'mean over the networks')
    M[f'Acc{name}FacIndepSd'] = dict(value=f'{ind["sd"]:.3f}', source=src + 'sd over the networks')
    M[f'Acc{name}UniIndep'] = dict(value=f'{ind["uniform"]:.1f}', source=src + 'uniform weights')
    M[f'IndepPoints{row}'] = dict(value=str(ind['n_points']), source=src + 'number of points (Table 1)')

# ---- the mixture, Sec. 3.4 ----
mi = json.load(open(f'{RG}/data_g3indep_f320_nb/meta.json')); mh = json.load(open(f'{L}/pythia/run/data_g3_f320_nb/meta.json'))
EI = {str(tuple(e['theta'])): e for e in mi['held']}; EH = {str(tuple(e['theta'])): e for e in mh['held']}
ri, rt = raw['MIX']
assert all(set(x['per_point']) == set(EI) for x in ri) and all(set(x['per_point']) == set(EH) for x in rt)
cI = [json.load(open(f'{RG}/output/ctrl_indf320_G3X9s{k}.json')) for k in range(3)]
cH = json.load(open(f'{RG}/output/ctrl_ctrl_G3X9s0_f320.json'))


def uni_pts(c, res, E):
    """per-point uniform widths of a dump, divided by B with the result's nbins_used, keyed by theta"""
    th = {e['rid']: k for k, e in E.items()}
    return {th[int(r)]: float(np.mean([c['ctrl'][r]['per_obs'][o]['width_uniform']*res['fb'][o] for o in OBS6])) for r in c['ctrl']}


uI = uni_pts(cI[0], ri[0], EI)
for k in (1, 2):                                    # the uniform widths do not depend on the network
    u = uni_pts(cI[k], ri[k], EI); assert max(abs(u[x] - uI[x]) for x in u) < 1e-9
uH = uni_pts(cH, rt[0], EH)
wI = {k: float(np.mean([np.mean(list(x['per_point'][k].values())) for x in ri])) for k in EI}
wH = {k: float(np.mean([np.mean(list(x['per_point'][k].values())) for x in rt])) for k in EH}


def grp(res, E, sel):
    return float(np.mean([np.mean([np.mean(list(x['per_point'][k].values())) for k in E if sel(E[k])]) for x in res]))


g = dict(new=grp(ri, EI, lambda e: True), held=grp(rt, EH, lambda e: True),
         spread=grp(rt, EH, lambda e: e['held_set'] in ('v3', 'pythia')), inner=grp(rt, EH, lambda e: e['held_set'] == 'release'),
         spread_sh=grp(rt, EH, lambda e: e['held_set'] == 'v3'),
         uni_new=float(np.mean(list(uI.values()))), uni_inner=float(np.mean([uH[k] for k in EH if EH[k]['held_set'] == 'release'])),
         uni_held=float(np.mean(list(uH.values()))))
for gen in ('sherpa', 'herwig', 'pythia'):
    g[f'new_{gen}'] = grp(ri, EI, lambda e: e['generator'] == gen); g[f'held_{gen}'] = grp(rt, EH, lambda e: e['generator'] == gen)
    if gen != 'pythia':
        g[f'inner_{gen}'] = grp(rt, EH, lambda e: e['generator'] == gen and e['held_set'] == 'release')
        g[f'spread_{gen}'] = grp(rt, EH, lambda e: e['generator'] == gen and e['held_set'] == 'v3')
g['held_equals_table2'] = abs(g['held'] - out['rows']['Mix']['table2_strict']['master']) < 1e-12
# largest residuals (check_largest.py): new and held-out points together, the shower coupling as unit coordinate
boxes = dict(sherpa=(0, mi['s_box']), herwig=(8, mi['h_box']), pythia=(16, mi['p_box']))
rows = []
for tag, E, w in (('new', EI, wI), ('held', EH, wH)):
    for k, e in E.items():
        i0, b = boxes[e['generator']]; lo, hi = np.array(b, float).T; u = (np.array(e['theta'][i0:i0 + 8]) - lo)/(hi - lo)
        res_ = ri if tag == 'new' else rt
        rows.append(dict(set=tag, rid=e['rid'], generator=e['generator'], held_set=e.get('held_set'), width=w[k],
                         shower_coupling_unit=float(u[0]),
                         worst_obs=max(OBS6, key=lambda o: np.mean([x['per_point'][k][o] for x in res_]))))
rows.sort(key=lambda x: -x['width'])
rk = lambda v: np.argsort(np.argsort(v)); rng = np.random.default_rng(11)
spear = {}
for gen in ('sherpa', 'herwig', 'pythia'):
    R = [x for x in rows if x['generator'] == gen]; s = [x['shower_coupling_unit'] for x in R]; w = [x['width'] for x in R]
    rho = float(np.corrcoef(rk(s), rk(w))[0, 1]); perm = np.array([np.corrcoef(rk(s), rk(rng.permutation(w)))[0, 1] for _ in range(20000)])
    spear[gen] = dict(rho=round(rho, 3), p=round(float(np.mean(np.abs(perm) >= abs(rho))), 4), n=len(R))
top10 = rows[:10]
largest = dict(top10=[(x['set'], x['rid'], x['generator'], round(x['width'], 3), x['worst_obs'], round(x['shower_coupling_unit'], 2))
                      for x in top10],
               top10_herwig=sum(x['generator'] == 'herwig' for x in top10),
               top10_herwig_shower_ge_0p8=sum(x['generator'] == 'herwig' and x['shower_coupling_unit'] >= 0.8 for x in top10),
               spearman_width_vs_shower_coupling=spear)
claims = dict(
    independent_worse_than_held=dict(new=g['new'], held=g['held'], holds=g['new'] > g['held']),
    spread_close_to_new=dict(spread=g['spread'], new=g['new'], diff=g['new'] - g['spread'], inner=g['inner'],
                             holds_note='close means the spread-held to new gap is small next to the new to held gap'),
    inner_lower=dict(inner=g['inner'], spread=g['spread'], holds=g['inner'] < g['spread'],
                     per_generator={gen: dict(inner=g[f'inner_{gen}'], spread=g[f'spread_{gen}'], new=g[f'new_{gen}'],
                                              holds=g[f'inner_{gen}'] < g[f'spread_{gen}']) for gen in ('sherpa', 'herwig')}),
    pythia_alike=dict(held=g['held_pythia'], new=g['new_pythia'], diff=g['new_pythia'] - g['held_pythia']),
    largest_at_herwig_large_coupling=largest)
out['mixture'] = dict(groups=g, claims=claims, per_point=rows,
                      selection_events='none: the strict sets hold runs k1..k4, network selection used half of run k0 '
                                       '(IndepHeldSelPercent no longer applies)')
f2 = lambda v: f'{v:.2f}'; f1 = lambda v: f'{v:.1f}'
src = ('lmx_runs/g3sec3/indepall (collect_f320.py): G3X9s0-2, runs k1..k4 (1.6e5 report events per point), T = 1, divided by '
       'B (nbins_used), mean over the six observables, then the points, then the three networks; ')
M = out['macros']
M['IndepMixFac'] = dict(value=f2(g['new']), source=src + 'the 72 independent points (run_g3/data_g3indep_f320_nb)')
M['IndepHeldMixFac'] = dict(value=f2(g['held']), source=src + "the 72 held-out points, Table 2's strict per-point widths")
M['IndepSpreadMixFac'] = dict(value=f2(g['spread']), source=src + 'the 56 uniformly spread held-out points (16 + 16 v3, 24 Pythia)')
M['IndepInnerMixFac'] = dict(value=f2(g['inner']), source=src + 'the 8 + 8 inner (release) held-out points')
M['IndepSpreadMixFacSH'] = dict(value=f2(g['spread_sh']), source=src + 'the 32 spread Sherpa and Herwig held-out points')
M['IndepUniNew'] = dict(value=f1(g['uni_new']), source=src + 'uniform weights, the 72 independent points')
M['IndepUniInner'] = dict(value=f1(g['uni_inner']), source=src + 'uniform weights, the 16 inner held-out points')
for gen, G_ in (('sherpa', 'Sherpa'), ('herwig', 'Herwig'), ('pythia', 'Pythia')):
    M[f'IndepNew{G_}'] = dict(value=f2(g[f'new_{gen}']), source=src + f'independent {gen} points')
    M[f'IndepHeld{G_}'] = dict(value=f2(g[f'held_{gen}']), source=src + f'held-out {gen} points')

# ---- controls ----
a = load(f'{RG}/output/score_ctrl_G3X9s0_f320.json'); b = load(f'{PY}/score_G3X9s0_strict.json')
d = max(abs(a['per_point'][k][o] - b['per_point'][k][o]) for k in b['per_point'] for o in OBS6)
out['controls']['ctrl_G3X9s0_f320'] = dict(reference=f'{PY}/score_G3X9s0_strict.json', points=len(b['per_point']),
                                           same_points=set(a['per_point']) == set(b['per_point']), max_abs_diff=float(d),
                                           master=[a['master'], b['master']], ok=bool(d < 2e-3))
prev = json.load(open(f'{IA}/results_h400.json'))['controls']
out['controls'].update({k: dict(v, ok=v['reproduced']) for k, v in prev.items()})
out['controls']['table2_recomputed'] = {r: v['table2_strict']['reproduces_published'] for r, v in out['rows'].items()}
out['all_controls_ok'] = all(v['ok'] for k, v in out['controls'].items() if isinstance(v, dict) and 'ok' in v) and \
    all(out['controls']['table2_recomputed'].values())
for v in out['rows'].values():
    for t in ('independent', 'table2_strict'):
        v[t].pop('per_point', None)
json.dump(out, open(f'{IA}/results.json', 'w'), indent=1, default=float)

# ---- summary.md ----
S = ['# Independent points for every row of Table 1, in Table 2\'s convention', '',
     'Runs k1..k4 of every point (1.6e5 report events), T = 1, widths divided by B, mean (sd) over the three networks of '
     'each row. Table 2 strict recomputed from its files with the same code.', '',
     '| row | points | independent | Table 2 strict (held-out) | uniform, independent | uniform, Table 2 |', '|---|---|---|---|---|---|']
for r, v in out['rows'].items():
    i, t = v['independent'], v['table2_strict']
    S.append(f"| {r} | {i['n_points']} | {i['master']:.3f} ({i['sd']:.3f}) | {t['master']:.3f} ({t['sd']:.3f}) | "
             f"{i['uniform']:.1f} | {t['uniform']:.1f} |")
S += ['', 'Per observable at the independent points:', '', '| row | ' + ' | '.join(OBS6) + ' |', '|---' * 7 + '|']
for r, v in out['rows'].items():
    S.append(f'| {r} | ' + ' | '.join(f"{v['independent']['per_obs'][o]:.3f}" if o in v['independent']['per_obs'] else '-'
                                     for o in OBS6) + ' |')
S += ['', '## Mixture (Sec. 3.4)', '', '| macro | value |', '|---|---|'] + [f'| {k} | {m["value"]} |' for k, m in M.items()
                                                                           if k.startswith('Indep') and not k.startswith('IndepPoints')]
S += ['', f"Selection events in the held-out widths: {out['mixture']['selection_events']}.", '', '### Claims of the text', '']
c = claims
S.append(f"- independent close worse than held-out: {c['independent_worse_than_held']['new']:.3f} vs "
         f"{c['independent_worse_than_held']['held']:.3f}: {'holds' if c['independent_worse_than_held']['holds'] else 'does not hold'}")
S.append(f"- spread held-out close to independent: spread {g['spread']:.3f}, independent {g['new']:.3f}, inner {g['inner']:.3f}")
S.append(f"- inner lower: {'holds' if c['inner_lower']['holds'] else 'does not hold'}; per generator " +
         ', '.join(f"{gen}: inner {x['inner']:.3f}, spread {x['spread']:.3f}, new {x['new']:.3f}"
                   for gen, x in c['inner_lower']['per_generator'].items()))
S.append(f"- Pythia alike: held-out {g['held_pythia']:.3f}, independent {g['new_pythia']:.3f}")
S.append(f"- largest residuals: top ten {[x[2] for x in largest['top10']]}, Herwig with shower coupling in the top fifth of "
         f"its range: {largest['top10_herwig_shower_ge_0p8']} of {largest['top10_herwig']}; Spearman width vs coupling "
         + ', '.join(f"{gen} {x['rho']} (p {x['p']})" for gen, x in spear.items()))
S += ['', '## Controls', ''] + [f"- {k}: {'ok' if v['ok'] else 'FAILED'}, largest difference {v['max_abs_diff']:.2e}"
                                 for k, v in out['controls'].items() if isinstance(v, dict) and 'max_abs_diff' in v]
S.append(f"- Table 2 recomputed with this code: {out['controls']['table2_recomputed']}")
open(f'{IA}/summary.md', 'w').write('\n'.join(S) + '\n')
print('\n'.join(S))
assert out['all_controls_ok'], 'a control failed'
