"""Closure of the three-generator mixture G3X (seeds 0-2) in the conventions of Table 1 (make_numbers.py): strict test
on the fresh-only held-out events (data_g3_f320_nb), T = 1, every width divided by B instead of B-1 (factor
sqrt((B-1)/B) per observable, B = nbins_used, as stats/make_farm_freshB.py), master = mean over points of the mean
over observables, mean and sample sd over the three trainings; uniform weights = mean over observables of
width_uniform (AccDense*UniStrict). Check first: the same code on the published two-generator mixture
(oos/p2v3fullstrict_MIX_fac_s0-2) must give numbers.tex's AccDenseMixFacStrict(Sd), AccDenseMixUniStrict,
MixSherpaPointsStrict and MixHerwigPointsStrict.
    python3 g3_closure.py  -> pythia/app/inputs/g3_closure.json"""
import json, math
import numpy as np
L = '/mnt/beegfs/bassi/reweighting/lmx_runs'


def load(p):
    d = json.load(open(p))
    return d if 'master' in d else list(d.values())[0]


def gen_of(key):
    t = [float(x) for x in key.strip('()').split(',')]
    if len(t) == 26:
        return {(0.0, 0.0): 'Sherpa', (1.0, 0.0): 'Herwig', (0.0, 1.0): 'Pythia'}[(t[-2], t[-1])]
    return 'Herwig' if t[-1] == 1.0 else 'Sherpa'


def one(p):
    d = load(p)
    B = d['nbins_used']; f = {o: math.sqrt((B[o] - 1) / B[o]) for o in B}
    pp = {k: {o: v * f[o] for o, v in po.items()} for k, po in d['per_point'].items()}
    raw = float(np.mean([np.mean(list(po.values())) for po in d['per_point'].values()]))
    assert abs(raw - d['master']) < 1e-9, (p, raw, d['master'])
    by = {}
    for k, po in pp.items():
        by.setdefault(gen_of(k), []).append(float(np.mean(list(po.values()))))
    out = dict(master=float(np.mean([np.mean(list(po.values())) for po in pp.values()])),
               uniform=float(np.mean([d['width_uniform'][o] * f[o] for o in d['width_uniform']])),
               per_gen={g: float(np.mean(v)) for g, v in by.items()}, n_points={g: len(v) for g, v in by.items()},
               per_obs={o: d['per_obs'][o] * f[o] for o in d['per_obs']}, temperature=d['temperature'],
               data=d['data'], best_step=d.get('best_step'))
    sh = by.get('Sherpa', []) + by.get('Herwig', [])
    out['sherpa_herwig'] = float(np.mean(sh))
    return out


def summary(files):
    r = [one(p) for p in files]
    m = [x['master'] for x in r]
    s = dict(per_training=r, master=float(np.mean(m)), master_sd=float(np.std(m, ddof=1)),
             uniform=float(np.mean([x['uniform'] for x in r])),
             per_gen={g: float(np.mean([x['per_gen'][g] for x in r])) for g in r[0]['per_gen']},
             sherpa_herwig=float(np.mean([x['sherpa_herwig'] for x in r])),
             per_obs={o: float(np.mean([x['per_obs'][o] for x in r])) for o in r[0]['per_obs']})
    return s


g2 = summary([f'{L}/maxent_code/output/oos/p2v3fullstrict_MIX_fac_s{k}.json' for k in range(3)])
g3 = summary([f'{L}/pythia/run/output/score_G3X9s{k}_strict.json' for k in range(3)])
pS = summary([f'{L}/pythia/run/output/score_PS9s{k}_strict.json' for k in range(3)]) if all(
    __import__('os').path.exists(f'{L}/pythia/run/output/score_PS9s{k}_strict.json') for k in range(3)) else None
json.dump(dict(note=__doc__.split('\n')[0], g2_check=g2, g3=g3, stage_p=pS), open(f'{L}/pythia/app/inputs/g3_closure.json', 'w'), indent=1)
for name, s in (('G=2 (check against numbers.tex)', g2), ('G=3 G3X', g3), ('Stage P', pS)):
    if s is None:
        continue
    print(f"{name}: master {s['master']:.3f} +- {s['master_sd']:.3f}, uniform {s['uniform']:.2f}, "
          f"per generator {', '.join(f'{g} {v:.3f}' for g, v in s['per_gen'].items())}, S+H {s['sherpa_herwig']:.3f}")
    print('   per training:', ', '.join(f"{x['master']:.3f}" for x in s['per_training']),
          '| per obs:', ', '.join(f'{o} {v:.2f}' for o, v in s['per_obs'].items()))
