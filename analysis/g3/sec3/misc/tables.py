#!/usr/bin/env python3
"""g3sec3/misc (fork D, 2026-12-10): Sec. 3 table rows and sentences at G = 3 from existing score records.
Conventions of Table 1 (make_numbers.py, app/g3_closure.py): strict fresh-only test, T = 1, every width divided by B
(factor sqrt((B-1)/B) per observable, B = nbins_used), master = mean over points of the mean over observables, mean and
sample sd over three trainings, uniform = mean over observables of width_uniform.
Models: three-generator mixture G3X9s0-2 (run/output/score_G3X9s*_strict.json), Stage P PS9s0-2 (score_PS9s*_strict.json).
Also: per-observable and per-generator widths, AccFinal* ranges with the two-generator mixture replaced, the checkpoint
choice with the expected no-difference width as target (closure_model_check.py), and the per-bin and mean residuals
implied by the widths (stats [37], perbin_analytic: delta = sqrt(((B-1) w^2 - B)/N_c), N_c = 1/(1/N_eff + 1/N_cmp)).
    python tables.py <numbers.tex of the paper> <out.json>"""
import json, math, re, sys
from math import lgamma, exp, sqrt
import numpy as np

L = '/mnt/beegfs/bassi/reweighting/lmx_runs'
P = f'{L}/pythia/run/output'
APP = f'{L}/pythia/app/output'
NUM, OUT = sys.argv[1], sys.argv[2]
OBS6 = ['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy', 'nbaryon', 'strange']
NAME = dict(zip(OBS6, ['Thrust', 'Mult', 'Btot', 'RhoH', 'Nb', 'Strange']))
N_CMP = 1.6e5          # comparison events per point (paper Sec. ruler)


def load(p):
    d = json.load(open(p)); return d if 'master' in d else list(d.values())[0]


def gen_of(key):
    t = [float(x) for x in key.strip('()').split(',')]
    if len(t) == 26:
        return {(0.0, 0.0): 'Sherpa', (1.0, 0.0): 'Herwig', (0.0, 1.0): 'Pythia'}[(t[-2], t[-1])]
    return 'Pythia'


def one(p):
    d = load(p); B = d['nbins_used']; f = {o: sqrt((B[o] - 1)/B[o]) for o in B}
    pp = {k: {o: v*f[o] for o, v in po.items()} for k, po in d['per_point'].items()}
    raw = float(np.mean([np.mean(list(po.values())) for po in d['per_point'].values()]))
    assert abs(raw - d['master']) < 1e-9
    by, byo, byraw, neff = {}, {}, {}, {}
    for k, po in pp.items():
        g = gen_of(k)
        by.setdefault(g, []).append(float(np.mean(list(po.values()))))
        for o, v in po.items():
            byo.setdefault(g, {}).setdefault(o, []).append(v)
            byraw.setdefault(g, {}).setdefault(o, []).append(d['per_point'][k][o])
        ne = d['N_eff'][k]; neff.setdefault(g, []).append(float(np.mean(list(ne.values())) if isinstance(ne, dict) else ne))
    return dict(master=float(np.mean([np.mean(list(po.values())) for po in pp.values()])),
                uniform=float(np.mean([d['width_uniform'][o]*f[o] for o in d['width_uniform']])),
                per_obs={o: float(np.mean([po[o] for po in pp.values()])) for o in d['per_obs']},
                per_gen={g: float(np.mean(v)) for g, v in by.items()},
                per_gen_obs={g: {o: float(np.mean(v)) for o, v in x.items()} for g, x in byo.items()},
                per_gen_obs_raw={g: {o: float(np.mean(v)) for o, v in x.items()} for g, x in byraw.items()},
                neff={g: float(np.mean(v)) for g, v in neff.items()}, nbins=B, data=d['data'],
                n_held=sorted(set(d['n_held_events'].values())), N_ref=d['N_ref'], T=d['temperature'])


def summary(tag):
    r = [one(f'{P}/score_{tag}s{k}_strict.json') for k in range(3)]
    m = [x['master'] for x in r]
    gens = list(r[0]['per_gen'])
    return dict(per_training=r, master=float(np.mean(m)), master_sd=float(np.std(m, ddof=1)),
                uniform=float(np.mean([x['uniform'] for x in r])),
                per_obs={o: float(np.mean([x['per_obs'][o] for x in r])) for o in r[0]['per_obs']},
                per_gen={g: float(np.mean([x['per_gen'][g] for x in r])) for g in gens},
                per_gen_obs={g: {o: float(np.mean([x['per_gen_obs'][g][o] for x in r])) for o in OBS6} for g in gens})


out = dict(note=__doc__.split('\n')[0])
g3, ps = summary('G3X9'), summary('PS9')
out['g3'] = g3; out['stage_p'] = ps

# the published two-generator and stage values (numbers.tex)
tex = open(NUM).read()
def mv(name):
    m = re.search(r'\\newcommand\{\\' + name + r'\}\{([^}]*)\}', tex); return float(m.group(1))
pub = {S: dict(fac=mv(f'Acc{S}FacStrict'), uni=mv(f'Acc{S}UniStrict'))
       for S in ('AugA', 'AugB', 'AugC', 'DenseSherpa', 'DenseHerwig', 'DenseMix')}
out['published'] = pub
models = {S: v for S, v in pub.items() if S != 'DenseMix'}
models['P'] = dict(fac=round(ps['master'], 3), uni=round(ps['uniform'], 1))
models['ThreeMix'] = dict(fac=round(g3['master'], 3), uni=round(g3['uniform'], 1))
fac = [v['fac'] for v in models.values()]; uni = [v['uni'] for v in models.values()]
out['acc_final'] = dict(models=models, FacStrictMin=min(fac), FacStrictMax=max(fac), UniStrictMin=min(uni), UniStrictMax=max(uni),
                        published=dict(FacStrictMin=mv('AccFinalFacStrictMin'), FacStrictMax=mv('AccFinalFacStrictMax'),
                                       UniStrictMin=mv('AccFinalUniStrictMin'), UniStrictMax=mv('AccFinalUniStrictMax')))

# baryon count: the largest per-observable width in each larger model?
out['largest_obs'] = {nm: max(s['per_obs'], key=s['per_obs'].get) for nm, s in (('ThreeMix', g3), ('P', ps))}


# checkpoint choice with the expected no-difference width as target (closure_model_check.py)
def Ew(B):
    k = B - 1; return sqrt(B/(B - 1))*sqrt(2.0/k)*exp(lgamma((k + 1)/2) - lgamma(k/2))


sel = {}
for tag in ('G3X9', 'PS9'):
    for k in range(3):
        d = load(f'{P}/train_{tag}s{k}.json'); nb = d['nbins_used']; obs = list(d['per_obs'])
        t = sum(Ew(nb[o]) for o in obs)/len(obs)
        traj = d['stop_trajectory']
        c1 = min(traj, key=lambda r: abs(r[1] - 1.0)); ct = min(traj, key=lambda r: abs(r[1] - t))
        sel[f'{tag}s{k}'] = dict(null_target=t, best_step=d['best_step'], ckpt_on_1=c1, ckpt_on_null=ct,
                                 changes=c1[0] != ct[0], n_ckpt=len(traj), last=traj[-1])
out['selection_null'] = sel

# per-bin residual implied by the widths, per generator (perbin_analytic), with the raw (B-1) widths
pb = {}
for tag, s in (('G3X9', g3), ('PS9', ps)):
    for k, x in enumerate(s['per_training']):
        for g in x['per_gen_obs_raw']:
            Nc = 1/(1/x['neff'][g] + 1/N_CMP)
            row = {}
            for o in OBS6:
                w = x['per_gen_obs_raw'][g][o]; B = x['nbins'][o]
                row[o] = dict(w_raw=w, w_B=w*sqrt((B - 1)/B), delta_pct=100*sqrt(max((B - 1)*w*w - B, 0)/Nc))
            pb[f'{tag}s{k}:{g}'] = dict(mean_width_B=x['per_gen'][g], N_eff=x['neff'][g], obs=row)
out['perbin'] = pb

# means: rms relative error of the reweighted means per generator (wifi_coverage_G3X9s*.json)
mm = {}
for k in range(3):
    c = json.load(open(f'{APP}/wifi_coverage_G3X9s{k}.json'))
    mm[f'G3X9s{k}'] = {g: {o: 100*v['rms_rel_error'] for o, v in x.items()} for g, x in c['per_generator'].items()}
out['means_rms_rel_pct'] = mm

json.dump(out, open(OUT, 'w'), indent=1)

# ---- printout
print(f"G3X9 master {g3['master']:.4f} +- {g3['master_sd']:.4f}, uniform {g3['uniform']:.3f}; per gen",
      {g: round(v, 3) for g, v in g3['per_gen'].items()})
print('   per obs', {NAME[o]: round(v, 3) for o, v in g3['per_obs'].items()})
for g, x in g3['per_gen_obs'].items():
    print(f'   {g:7s}', {NAME[o]: round(v, 3) for o, v in x.items()})
print(f"PS9  master {ps['master']:.4f} +- {ps['master_sd']:.4f}, uniform {ps['uniform']:.3f}")
print('   per obs', {NAME[o]: round(v, 3) for o, v in ps['per_obs'].items()})
print('data', g3['per_training'][0]['data'], ps['per_training'][0]['data'], 'n_held', g3['per_training'][0]['n_held'],
      ps['per_training'][0]['n_held'], 'N_ref', g3['per_training'][0]['N_ref'], ps['per_training'][0]['N_ref'],
      'T', [x['T'] for x in g3['per_training'] + ps['per_training']])
print('AccFinal', {k: v for k, v in out['acc_final'].items() if k != 'models'})
print('largest obs', out['largest_obs'])
for k, v in sel.items():
    print('selection', k, f"target {v['null_target']:.4f} best {v['best_step']} on1 {v['ckpt_on_1']} onnull {v['ckpt_on_null']} changes {v['changes']}")
for k, v in pb.items():
    print('perbin', k, f"w {v['mean_width_B']:.3f}", ' '.join(f"{NAME[o]} {r['w_B']:.2f}->{r['delta_pct']:.2f}%" for o, r in v['obs'].items()))
for k, v in mm.items():
    print('means', k, {g: {o: round(p, 2) for o, p in x.items()} for g, x in v.items()})
