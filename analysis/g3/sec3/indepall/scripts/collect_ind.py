#!/usr/bin/env python3
"""Collect the independent-point test of every Table 1 stage (g3sec3/indepall) at all five runs (4e5 events, 2e5 reported),
the first convention of this folder, into results_h400.json and summary_h400.md (a record; the paper uses collect_f320.py).

Conventions of Table 2 (make_numbers.py, g3sec3/misc/tables.py): calibration constant 1, every width divided by B
(factor sqrt((B-1)/B) per observable, B = the result's nbins_used), the closure width of a network = the mean over
points of the mean over the stage's photon-free observables (four for A, five for B, six from C on), then mean and sample sd over the three trainings; per observable the
mean over points, then over trainings; uniform = the same for the unweighted reference.
Per stage (paper names; code E = Stage D, Sherpa; code F = Stage E, Herwig):
  ind        the stage's networks at its independent points (all five runs, 4e5 events, the scorer reports on a
             random half), results/ind_<code>_fac_s<k>.json
  held       the same networks at the stage's own held-out points with all five runs, results/held_*.json (the
             comparison the paper makes for the mixture, \\IndepHeldMixFac)
  table2     Table 2's strict row (fresh-only k1..k4, 1.6e5 events): stats/farm_reselB/output (already divided by
             B) for A to E, lmx_runs/pythia/run/output/score_PS9s*_strict.json for P
  mixture    g3sec3/indep/results.json (IndepMixFac, IndepHeldMixFac and their per-generator parts), unchanged
  C_map      the paper's Stage C numbers (Sec. 3.4, Fig. 3): the twelve points, k = 0 report half (4e4 events), seed 0,
             from stats/farm_reselB/output/valid_map_C_P2augfullfac0_report.json
Controls (raw widths, before the division by B): each rescoring must reproduce its published result; listed with
the largest per-point difference.
    python collect_ind.py      (login node, seconds)"""
import json, os, re
from math import sqrt
import numpy as np

L = '/mnt/beegfs/bassi/reweighting/lmx_runs'; IA = f'{L}/g3sec3/indepall'; RUN = f'{L}/maxent_code'
RB = f'{L}/stats/farm_reselB/output'; RES = f'{L}/resel/rescore/results'; PY = f'{L}/pythia/run/output'
OBS6 = ['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy', 'nbaryon', 'strange']
PAPER = {'A': 'A', 'B': 'B', 'C': 'C', 'E': 'D', 'F': 'E', 'P': 'P'}
T2 = {'A': [f'p2augfullstrict_A_fac_s{k}' for k in range(3)], 'B': [f'p2augstrict_B_fac_s{k}' for k in range(3)],
      'C': ['p2augfullstrict_C_fac_s0', 'p2augfullstrict_C_fac_s1', 'p2augstrict_C_fac_s2'],
      'E': [f'p2v3fullstrict_E_fac_s{k}' for k in range(3)], 'F': [f'p2v3fullstrict_F_fac_s{k}' for k in range(3)]}


def load(p):
    d = json.load(open(p)); return d if 'per_point' in d else list(d.values())[0]


def stats(p, scale=True):
    """one result: master, per observable, uniform, points, held events; scale = divide by B here"""
    d = load(p); B = d['nbins_used']; obs = [o for o in OBS6 if o in B]
    assert sorted(obs) == sorted(B), (p, list(B))
    f = {o: (sqrt((B[o] - 1)/B[o]) if scale else 1.0) for o in obs}
    pp = {k: {o: po[o]*f[o] for o in obs} for k, po in d['per_point'].items()}
    raw = float(np.mean([np.mean([po[o] for o in obs]) for po in d['per_point'].values()]))
    assert abs(raw - d['master']) < 1e-6, (p, raw, d['master'])
    uni = d['width_uniform']
    return dict(master=float(np.mean([np.mean(list(po.values())) for po in pp.values()])),
                per_obs={o: float(np.mean([po[o] for po in pp.values()])) for o in obs},
                uniform=float(np.mean([uni[o]*f[o] for o in obs])),
                n_points=len(pp), held_events=sorted(set(d.get('n_held_events', {}).values())),
                T=d.get('temperature'), per_point=pp)


def seeds(ps, scale=True):
    r = [stats(p, scale) for p in ps]
    m = [x['master'] for x in r]
    return dict(master=float(np.mean(m)), sd=float(np.std(m, ddof=1)) if len(m) > 1 else None, by_seed=m,
                per_obs={o: float(np.mean([x['per_obs'][o] for x in r])) for o in r[0]['per_obs']},
                uniform=float(np.mean([x['uniform'] for x in r])),
                n_points=r[0]['n_points'], held_events=r[0]['held_events'], T=[x['T'] for x in r])


def cmp(a, b, keymap=None):
    """largest per-point, per-observable difference of two raw results (b's points matched by key or keymap)"""
    da, db = load(a), load(b)
    pa, pb = da['per_point'], db['per_point']
    if keymap:
        pb = {keymap(k, v): v for k, v in pb.items() if keymap(k, v) is not None}
    keys = sorted(set(pa) & set(pb)); obs = list(da['nbins_used'])
    diff = max(abs(pa[k][o] - pb[k][o]) for k in keys for o in obs) if keys else float('nan')
    return dict(points_matched=len(keys), points_a=len(pa), points_b=len(pb), max_abs_diff=float(diff),
                master_a=float(np.mean([np.mean([pa[k][o] for o in obs]) for k in keys])) if keys else None,
                master_b=float(np.mean([np.mean([pb[k][o] for o in obs]) for k in keys])) if keys else None,
                reproduced=bool(len(keys) == len(pa) == len(pb) and diff < 2e-3))


def have(p):
    return os.path.exists(p)


out = dict(conventions=__doc__.split('\n\n')[0], stages={}, controls={})
for c in 'ABCEFP':
    st = {}
    ind = [f'{IA}/results/ind_{c}_fac_s{k}.json' for k in range(3)]
    held = [f'{IA}/results/held_{c}_fac_s{k}.json' for k in range(3)]
    if all(map(have, ind)):
        st['ind'] = seeds(ind)
    if all(map(have, held)):
        st['held'] = seeds(held)
    if c in T2:
        st['table2'] = seeds([f'{RB}/{n}.json' for n in T2[c]], scale=False)
    else:
        st['table2'] = seeds([f'{PY}/score_PS9s{k}_strict.json' for k in range(3)])
    out['stages'][PAPER[c]] = dict(code=c, **st)

# Stage C as the paper has it (Sec. 3.4, Fig. 3): the B-divided copy of the report, the twelve 'valid' points
vm = json.load(open(f'{RB}/valid_map_C_P2augfullfac0_report.json'))
vp = {k: v for k, v in vm.items() if k != 'summary' and v.get('kind') == 'valid'}
out['stages']['C']['C_map'] = dict(n_points=len(vp), seed=0, events='k = 0 report half, 4e4',
                                   master=float(np.mean([np.mean([v[o] for o in OBS6]) for v in vp.values()])),
                                   per_obs={o: float(np.mean([v[o] for v in vp.values()])) for o in OBS6})
# the mixture (Sec. 3.4), as g3sec3/indep wrote it
mx = json.load(open(f'{L}/g3sec3/indep/results.json'))
out['stages']['mixture'] = dict(code='MIX26', from_file='g3sec3/indep/results.json',
                                values={k: (v['value'] if isinstance(v, dict) else v) for k, v in mx['macros'].items()})

# controls (raw widths)
C = out['controls']
pairs = {'ctrl_A_fac_s0': f'{RUN}/output/oos/p2augfullstrict_A_fac_s0.json',
         'ctrl_B_fac_s1': f'{RES}/p2augstrict_B_fac_s1.json',
         'ctrl_E_fac_s0': f'{RES}/p2v3fullstrict_E_fac_s0.json',
         'ctrl_P_fac_s0': f'{PY}/score_PS9s0_strict.json'}
for n, ref in pairs.items():
    a = f'{IA}/results/{n}.json'
    if have(a) and have(ref):
        C[n] = dict(reference=ref, **cmp(a, ref))
# Stage C on the paper's k = 0 runs against the report (its six scalar widths, keyed by run id; the scorer keys
# by theta, matched through designs/indep_C.csv)
a = f'{IA}/results/ctrl_C_fac_s0_blindk0.json'
if have(a):
    th = {}
    for ln in open(f'{IA}/designs/indep_C.csv').read().splitlines()[1:]:
        q = ln.split(','); th[tuple(round(float(x), 6) for x in q[2:])] = q[0]
    da = load(a); ref = json.load(open(f'{RUN}/output/valid_map_C_P2augfullfac0_report.json'))
    pa = {th[tuple(round(float(x), 6) for x in re.findall(r'[-0-9.eE]+', k))]: v for k, v in da['per_point'].items()}
    keys = sorted(set(pa) & {k for k, v in ref.items() if k != 'summary' and v.get('kind') == 'valid'})
    diff = max(abs(pa[k][o] - ref[k][o]) for k in keys for o in OBS6)
    C['ctrl_C_fac_s0_blindk0'] = dict(reference=f'{RUN}/output/valid_map_C_P2augfullfac0_report.json',
                                      points_matched=len(keys), max_abs_diff=float(diff),
                                      reproduced=bool(len(keys) == 12 and diff < 2e-3))
# D and E at the independent points: the rescoring against lmx_runs/fresh's own (E s0 from resel)
for c in 'EF':
    for k in range(3):
        a = f'{IA}/results/ind_{c}_fac_s{k}.json'
        ref = f'{RES}/freshstrict_E_fac_s0.json' if (c, k) == ('E', 0) else f'{L}/fresh/results/freshstrict_{c}_fac_s{k}.json'
        if have(a):
            C[f'ind_{c}_fac_s{k}_vs_fresh'] = dict(reference=ref, **cmp(a, ref))

# macros in the format of the other parts' results.json ({name: {value, source}}), not yet read by make_numbers_g3.py
SRC = ('lmx_runs/g3sec3/indepall (collect_ind.py): the stage\'s three networks of Table 2, strict protocol, all five runs '
       'per point, 2e5 report events per point, calibration constant 1, widths divided by B, mean over the stage\'s '
       'observables, then the points, then the three trainings; ')
mac = {}
for s, v in out['stages'].items():
    if s == 'mixture':
        continue
    if 'ind' in v:
        mac[f'NIndep{s}'] = dict(value=str(v['ind']['n_points']), source=SRC + 'number of independent points')
        mac[f'Indep{s}Fac'] = dict(value=f"{v['ind']['master']:.2f}", source=SRC + 'independent points')
        mac[f'Indep{s}FacSd'] = dict(value=f"{v['ind']['sd']:.2f}", source=SRC + 'independent points, sd over trainings')
        mac[f'IndepUni{s}'] = dict(value=f"{v['ind']['uniform']:.1f}", source=SRC + 'independent points, uniform weights')
    if 'held' in v:
        mac[f'IndepHeld{s}Fac'] = dict(value=f"{v['held']['master']:.2f}", source=SRC + 'held-out points')
        mac[f'IndepHeld{s}FacSd'] = dict(value=f"{v['held']['sd']:.2f}", source=SRC + 'held-out points, sd over trainings')
out['macros'] = mac
for v in out['stages'].values():
    for t in ('ind', 'held', 'table2'):
        if t in v:
            v[t].pop('per_point', None)
json.dump(out, open(f'{IA}/results_h400.json', 'w'), indent=1)

# summary.md
L_ = ['# Independent points for every stage of Table 1', '',
      'Closure width (mean over points of the mean over the stage\'s photon-free observables, divided by B, calibration constant 1); '
      'mean (sd) over three trainings.', '',
      '| stage | indep. points | independent | held-out, 5 runs | Table 2 strict | uniform, indep. |', '|---|---|---|---|---|---|']
def cell(v, t):
    return f"{v[t]['master']:.3f} ({v[t]['sd']:.3f})" if t in v else 'pending'


for s in ['A', 'B', 'C', 'D', 'E', 'P']:
    v = out['stages'][s]
    L_.append(f"| {s} | {v['ind']['n_points'] if 'ind' in v else '-'} | {cell(v, 'ind')} | {cell(v, 'held')} | "
              f"{cell(v, 'table2')} | {v['ind']['uniform']:.2f} |".replace('| None |', '| - |') if 'ind' in v else
              f"| {s} | - | pending | {cell(v, 'held')} | {cell(v, 'table2')} | - |")
L_ += ['', 'Per observable at the independent points (mean over trainings):', '',
       '| stage | ' + ' | '.join(OBS6) + ' |', '|---' * (len(OBS6) + 1) + '|']
for s in ['A', 'B', 'C', 'D', 'E', 'P']:
    v = out['stages'][s]
    if 'ind' in v:
        L_.append(f'| {s} | ' + ' | '.join(f"{v['ind']['per_obs'][o]:.3f}" if o in v['ind']['per_obs'] else '-'
                                         for o in OBS6) + ' |')
cm = out['stages']['C']['C_map']
L_ += ['', f"Stage C in the paper (Sec. 3.4): {cm['n_points']} points, {cm['events']}, seed 0: {cm['master']:.3f}; "
       'per observable ' + ', '.join(f"{o} {cm['per_obs'][o]:.2f}" for o in OBS6), '',
       'Mixture (g3sec3/indep/results.json): ' + ', '.join(f'{k} {v}' for k, v in out['stages']['mixture']['values'].items()),
       '', '## Controls (raw widths)', '']
for n, v in C.items():
    L_.append(f"- {n}: {'REPRODUCED' if v['reproduced'] else 'DIFFERS'}, {v['points_matched']} points, "
              f"largest difference {v['max_abs_diff']:.2e}")
open(f'{IA}/summary_h400.md', 'w').write('\n'.join(L_) + '\n')
print('\n'.join(L_))
