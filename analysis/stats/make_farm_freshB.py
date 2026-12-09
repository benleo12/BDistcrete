"""Farm of the fresh-only output (oos/farm_fresh/output) with every closure width divided by B instead of B-1.

A width w = sqrt(sum z^2/(B-1)) becomes w*sqrt((B-1)/B), per observable. B: nbins_used of a result where stored (mean
retained bins), else the binning's count (DEF_B). sqrt((B-1)/B) changes by about 0.1 percent over the bin counts that
occur for the multiplicity and the kaon fraction; the 25-bin shapes, the five-bin baryon count and the toy keep all bins.

Before rescaling a file, every stored mean is recomputed from its per-point values with the same formula; a mismatch
stops the script (so the rescaled means are the means the file would have held). rank_scan_final.json is not copied:
kscan_collect.py rewrites it from the rescaled results.

    python3 make_farm_freshB.py SRC DST [--ident]      (--ident: factor 1, to check the farm reproduces SRC's numbers)
"""
import json, math, os, sys
import numpy as np

SRC, DST = sys.argv[1], sys.argv[2]
IDENT = '--ident' in sys.argv
f = (lambda B: 1.0) if IDENT else (lambda B: math.sqrt((B - 1) / B))
DEF_B = {'1_minus_thrust': 25, 'B_total': 25, 'rho_heavy': 25, 'mult_total': 63, 'nbaryon': 5, 'strange': 176,
         'x_p': 21, 'coordinate': 25, 'mean_square': 25}
SKIP = {'rank_scan_final.json'}
TOL = 1e-9


def mm(d):
    """mean over points of the mean over observables"""
    return float(np.mean([np.mean(list(v.values())) for v in d.values()]))


def check(a, b, what):
    if not (abs(a - b) <= TOL * max(1.0, abs(a))):
        sys.exit(f'STOP {what}: stored {a!r}, recomputed {b!r}')


os.makedirs(DST, exist_ok=True)
for e in os.listdir(DST):
    p = os.path.join(DST, e)
    if os.path.islink(p) or os.path.isfile(p):
        os.remove(p)
changed = []
for p in sorted(os.listdir(SRC)):
    if p.startswith('.') or p in SKIP:
        continue
    s, t = os.path.realpath(os.path.join(SRC, p)), os.path.join(DST, p)
    if not p.endswith('.json') or os.path.isdir(s):
        os.symlink(s, t); continue
    try:
        d0 = json.load(open(s))
    except Exception:
        os.symlink(s, t); continue
    wrap, d = None, d0
    if isinstance(d0, dict) and 'master' not in d0 and len(d0) == 1 and isinstance(list(d0.values())[0], dict) \
            and 'master' in list(d0.values())[0]:
        wrap = list(d0)[0]; d = d0[wrap]
    done = False
    if isinstance(d, dict) and 'per_point' in d and 'nbins_used' in d and 'master' in d:
        check(d['master'], mm(d['per_point']), f'{p} master')
        B = d['nbins_used']; fac = {o: f(B[o]) for o in B}
        for k in d['per_point']:
            d['per_point'][k] = {o: v * fac[o] for o, v in d['per_point'][k].items()}
        for key in ('per_obs', 'width_uniform', 'calibration_check', 'calibration_spread'):
            for o in d.get(key, {}) or {}:
                d[key][o] *= fac[o]
        d['master'] = mm(d['per_point'])
        for k in ('master_raw', 'master_at_trained_T'):
            if k in d:
                d[k] = d['master']
        done = True
    elif isinstance(d, dict) and p.startswith('widths_v2_') and 'per_run' in d:
        if d['per_run']:
            check(d['master'], mm(d['per_run']), f'{p} master')
        for r in d['per_run']:
            d['per_run'][r] = {o: v * f(DEF_B[o]) for o, v in d['per_run'][r].items()}
        for key in ('per_obs', 'per_obs_uniform'):
            if isinstance(d.get(key), dict):
                d[key] = {o: v * f(DEF_B[o]) for o, v in d[key].items()}
        if d['per_run']:
            d['master'] = mm(d['per_run'])
        done = True
    elif p.startswith('valid_map_'):
        for k, r in d.items():
            if k in ('summary', 'provenance') or not isinstance(r, dict):
                continue
            for o in list(r):
                if o in DEF_B:
                    r[o] = r[o] * f(DEF_B[o])
                if o.endswith('_uniform') and o[:-8] in DEF_B:
                    r[o] = r[o] * f(DEF_B[o[:-8]])
            if 'joint_thrust_mult' in r and r.get('joint_nbins'):
                r['joint_thrust_mult'] *= f(r['joint_nbins'])
        done = True
    elif p == 'xp_null.json':
        allv = [v for vs in d['per_run'].values() for v in vs]
        check(d['mean'], float(np.mean(allv)), f'{p} mean')
        d['per_run'] = {r: [v * f(21) for v in vs] for r, vs in d['per_run'].items()}
        allv = [v for vs in d['per_run'].values() for v in vs]
        d['mean'] = float(np.mean(allv)); d['sd'] = float(np.std(allv, ddof=1)) if len(allv) > 1 else d['sd']
        done = True
    elif p.startswith('wifi_') and p.endswith('_diag.json'):
        for sec, v in d.items():
            if not (isinstance(v, dict) and 'per_run_obs' in v and 'closure' in v):
                continue
            pro = v['per_run_obs']
            check(v['closure'], mm(pro), f'{p} {sec} closure')
            for r in v.get('closure_per_run', {}):
                check(v['closure_per_run'][r], float(np.mean(list(pro[r].values()))), f'{p} {sec} closure_per_run {r}')
            for r in pro:
                pro[r] = {o: x * f(DEF_B[o]) for o, x in pro[r].items()}
            for o in v.get('per_obs', {}):
                v['per_obs'][o] *= f(DEF_B[o])
            for r in v.get('closure_per_run', {}):
                v['closure_per_run'][r] = float(np.mean(list(pro[r].values())))
            v['closure'] = mm(pro)
        done = True
    elif p.startswith('toy_final_K') and p.endswith('.json'):
        check(d['width'], mm(d['per_point']), f'{p} width')
        check(d['uniform'], mm(d['uniform_per_point']), f'{p} uniform')
        for key in ('per_point', 'uniform_per_point'):
            for k in d[key]:
                d[key][k] = {o: v * f(DEF_B[o]) for o, v in d[key][k].items()}
        d['width'] = mm(d['per_point']); d['uniform'] = mm(d['uniform_per_point'])
        d['width_raw'] *= f(25)
        done = True
    if done:
        json.dump(d0 if wrap is None else {wrap: d}, open(t, 'w')); changed.append(p)
    else:
        os.symlink(s, t)
print(len(changed), 'files rescaled' + (' (identity)' if IDENT else ''))
open(os.path.join(os.path.dirname(DST.rstrip('/')), 'RESCALED.txt'), 'w').write('\n'.join(changed) + '\n')
