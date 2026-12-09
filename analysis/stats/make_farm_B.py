"""Farm of analysis/output with every closure width divided by B instead of B-1 (Jesse comment [31]).
A width w = sqrt(sum z^2/(B-1)) becomes w*sqrt((B-1)/B). B per observable: nbins_used of the result
(the mean retained bins of the uniform control, rounded down) where stored, else the code's bin count."""
import json, os, glob, sys, math
SRC = os.path.expanduser('~/BDistcrete/analysis/output'); DST = sys.argv[1]
f = lambda B: math.sqrt((B-1)/B)
DEF_B = {'1_minus_thrust': 25, 'B_total': 25, 'rho_heavy': 25, 'mult_total': 63, 'nbaryon': 5, 'strange': 176, 'x_p': 21}
changed = []
for p in os.listdir(SRC):
    s, t = os.path.join(SRC, p), os.path.join(DST, p)
    if os.path.lexists(t): os.remove(t)
    if not p.endswith('.json'):
        os.symlink(s, t); continue
    try: d0 = json.load(open(s))
    except Exception: os.symlink(s, t); continue
    wrap = None; d = d0
    if isinstance(d0, dict) and 'master' not in d0 and len(d0) == 1 and isinstance(list(d0.values())[0], dict) and 'master' in list(d0.values())[0]:
        wrap = list(d0)[0]; d = d0[wrap]
    done = False
    if isinstance(d, dict) and 'per_point' in d and 'nbins_used' in d and 'master' in d:
        B = d['nbins_used']; fac = {o: f(B[o]) for o in B}
        for k in d['per_point']:
            d['per_point'][k] = {o: v*fac[o] for o, v in d['per_point'][k].items()}
        for o in d['per_obs']: d['per_obs'][o] *= fac[o]
        for o in d.get('width_uniform', {}): d['width_uniform'][o] *= fac[o]
        for o in d.get('calibration_check', {}): d['calibration_check'][o] *= fac[o]
        import numpy as np
        d['master'] = float(np.mean([np.mean(list(v.values())) for v in d['per_point'].values()]))
        for k in ('master_at_trained_T',):
            if k in d: d[k] = d['master']
        done = True
    elif isinstance(d, dict) and p.startswith('widths_v2_') and 'per_run' in d:
        import numpy as np
        for r in d['per_run']: d['per_run'][r] = {o: v*f(DEF_B[o]) for o, v in d['per_run'][r].items()}
        for key in ('per_obs', 'per_obs_uniform'):
            if isinstance(d.get(key), dict): d[key] = {o: v*f(DEF_B[o]) for o, v in d[key].items()}
        d['master'] = float(np.mean([np.mean(list(v.values())) for v in d['per_run'].values()])) if d['per_run'] else d['master']
        done = True
    elif p.startswith('valid_map_'):
        for k, r in d.items():
            if k in ('summary', 'provenance') or not isinstance(r, dict): continue
            for o in list(r):
                if o in DEF_B: r[o] = r[o]*f(DEF_B[o])
                if o.endswith('_uniform') and o[:-8] in DEF_B: r[o] = r[o]*f(DEF_B[o[:-8]])
            if 'joint_thrust_mult' in r and r.get('joint_nbins'): r['joint_thrust_mult'] *= f(r['joint_nbins'])
        done = True
    elif p == 'xp_null.json':
        import numpy as np
        d['per_run'] = {r: [v*f(21) for v in vs] for r, vs in d['per_run'].items()}
        allv = [v for vs in d['per_run'].values() for v in vs]
        d['mean'] = float(np.mean(allv)); d['sd'] = float(np.std(allv, ddof=1)) if len(allv) > 1 else d['sd']
        done = True
    if done:
        json.dump(d0 if wrap is None else {wrap: d}, open(t, 'w')); changed.append(p)
    else:
        os.symlink(s, t)
for hidden in glob.glob(os.path.join(SRC, '.*')):
    t = os.path.join(DST, os.path.basename(hidden))
    if not os.path.lexists(t): os.symlink(hidden, t)
print(len(changed), 'files rescaled')
