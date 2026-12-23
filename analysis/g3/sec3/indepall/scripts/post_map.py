#!/usr/bin/env python3
"""Fig. 3 in Table 2's convention, from map_c.sbatch's outputs (work_c/output): controls, division by B, the average
over the three Stage C networks.

Controls (raw widths, eval_valid rounds to 1e-3): at the 5 held-out points each network's six scalar widths must equal
its Table 2 strict per-point widths (RUN/output/oos: p2augfullstrict_C_fac_s0, s1, p2augstrict_C_fac_s2; the scorer
r2_ladder.py on the same events and reference), and at the 12 independent points the widths of this folder's
r2_ladder scoring on the same runs (results/indf320_C_fac_s<k>.json). Tolerance 2e-3.
Division by B as stats/make_farm_B.py does it for valid_map files (it made the paper's farm_reselB copies): every
observable width and its uniform-weight width times sqrt((B-1)/B) with B of DEF_B, the joint test with its own
joint_nbins; z values and N_eff unchanged. xp_null: every split times sqrt(20/21), then mean and sd.
Average: per point, every number over the three networks (theta, kind, joint_nbins equal); the summary as eval_valid
writes it, over the averaged independent points.
Writes map/valid_map_C_f320_<net>_B.json (each network), map/valid_map_C_f320.json (the average, Fig. 3 and \\Map*),
map/xp_null_f320.json (\\XpNullMean, the dotted tick), map/post_map.json (controls).
    python post_map.py            (login node, seconds)"""
import json, math, os, re
import numpy as np

L = '/mnt/beegfs/bassi/reweighting/lmx_runs'; RUN = f'{L}/maxent_code'; IA = f'{L}/g3sec3/indepall'
W = f'{IA}/work_c/output'; OUT = f'{IA}/map'; os.makedirs(OUT, exist_ok=True)
NETS = ['C_P2augfullfac0', 'C_P2augfullfac1', 'C_P2augfac2']
T2 = ['p2augfullstrict_C_fac_s0', 'p2augfullstrict_C_fac_s1', 'p2augstrict_C_fac_s2']
OBS6 = ['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy', 'nbaryon', 'strange']
DEF_B = {'1_minus_thrust': 25, 'B_total': 25, 'rho_heavy': 25, 'mult_total': 63, 'nbaryon': 5, 'strange': 176, 'x_p': 21}
f = lambda B: math.sqrt((B - 1)/B)
TOL = 2e-3


def theta_key(k):
    return tuple(round(float(x), 6) for x in re.findall(r'[-0-9.eE]+', k))


def per_point(p):
    d = json.load(open(p)); d = d if 'per_point' in d else list(d.values())[0]
    return {theta_key(k): v for k, v in d['per_point'].items()}


ctrl = {}
maps = {}
for i, (net, t2) in enumerate(zip(NETS, T2)):
    m = json.load(open(f'{W}/valid_map_{net}_f320.json')); maps[net] = m
    pts = {k: r for k, r in m.items() if k not in ('summary', 'provenance')}
    assert sorted(r['kind'] for r in pts.values()).count('valid') == 12 and len(pts) == 17
    th = {theta_key(str(tuple(r['theta']))): k for k, r in pts.items()}
    for kind, ref in (('anchor', f'{RUN}/output/oos/{t2}.json'), ('valid', f'{IA}/results/indf320_C_fac_s{i}.json')):
        pp = per_point(ref)
        keys = [k for k, r in pts.items() if r['kind'] == kind]
        diff = max(abs(pts[k][o] - pp[theta_key(str(tuple(pts[k]['theta'])))][o]) for k in keys for o in OBS6)
        ctrl[f'{net}_{kind}'] = dict(reference=ref, points=len(keys), max_abs_diff=round(float(diff), 5), ok=bool(diff < TOL))
    assert m.get('provenance', {}).get('T') == 1.0, (net, m.get('provenance', {}).get('T'))


def divide(m):
    m = json.loads(json.dumps(m))
    for k, r in m.items():
        if k in ('summary', 'provenance') or not isinstance(r, dict):
            continue
        for o in list(r):
            if o in DEF_B:
                r[o] = r[o]*f(DEF_B[o])
            if o.endswith('_uniform') and o[:-8] in DEF_B:
                r[o] = r[o]*f(DEF_B[o[:-8]])
        if 'joint_thrust_mult' in r and r.get('joint_nbins'):
            r['joint_thrust_mult'] *= f(r['joint_nbins'])
    return m


mb = {net: divide(maps[net]) for net in NETS}
for net in NETS:
    json.dump(mb[net], open(f'{OUT}/valid_map_C_f320_{net}_B.json', 'w'), indent=1)
avg = {}
keys = [k for k in mb[NETS[0]] if k not in ('summary', 'provenance')]
for k in keys:
    rs = [mb[n][k] for n in NETS]
    assert all(r['theta'] == rs[0]['theta'] and r['kind'] == rs[0]['kind'] for r in rs), k
    row = dict(theta=rs[0]['theta'], kind=rs[0]['kind'])
    for o, v in rs[0].items():
        if o in ('theta', 'kind'):
            continue
        if o == 'joint_nbins':
            assert all(r[o] == v for r in rs), (k, o, [r[o] for r in rs])
            row[o] = v
        else:
            row[o] = float(np.mean([r[o] for r in rs]))
            if o.endswith("_z"):                 # as the widths: |z| of each ensemble, then the mean over the three
                row[o[:-2] + "_absz"] = float(np.mean([abs(r[o]) for r in rs]))
    avg[k] = row
val = [r for r in avg.values() if r['kind'] == 'valid']
allobs = ['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy', 'nbaryon', 'strange', 'x_p']
summ = {o: float(np.nanmean([r[o] for r in val])) for o in allobs}
summ['joint_thrust_mult'] = float(np.nanmean([r['joint_thrust_mult'] for r in val]))
summ['n_points'] = len(val)
summ['worst_single'] = float(np.nanmax([[r[o] for o in allobs] for r in val]))
for o in ['nbaryon', 'strange', 'mult_total']:
    zz = [r[f'{o}_absz'] for r in val]
    summ[f'{o}_absz_mean'] = float(np.mean(zz)); summ[f'{o}_absz_max'] = float(np.max(zz))
avg['summary'] = summ
avg['provenance'] = dict(networks=NETS, T=1.0, divided_by_B='stats/make_farm_B.py valid_map rule (DEF_B, joint_nbins)',
                         average='per point, every number over the three networks; _z is the mean of the three z values, _absz the mean of their absolute values',
                         held_out_data=f'{L}/oos/data/abc_f320_nb (Table 2 strict, runs k1..k4)',
                         independent_data=f'{IA}/f320_nb (runs k1..k4)', report_events=160000,
                         per_network=[maps[n].get('provenance') for n in NETS])
json.dump(avg, open(f'{OUT}/valid_map_C_f320.json', 'w'), indent=1)
xp = json.load(open(f'{W}/xp_null_f320.json'))
xp['per_run'] = {r: [v*f(21) for v in vs] for r, vs in xp['per_run'].items()}
allv = [v for vs in xp['per_run'].values() for v in vs]
xp.update(mean=float(np.mean(allv)), sd=float(np.std(allv, ddof=1)), divided_by_B='sqrt(20/21), as stats/make_farm_B.py')
json.dump(xp, open(f'{OUT}/xp_null_f320.json', 'w'), indent=1)
res = dict(controls=ctrl, all_ok=all(c['ok'] for c in ctrl.values()), summary_mean=summ, xp_null_mean=xp['mean'],
           per_network_means={n: {o: float(np.mean([r[o] for k, r in mb[n].items() if k not in ('summary', 'provenance')
                                                    and r['kind'] == 'valid'])) for o in allobs + ['joint_thrust_mult']}
                              for n in NETS})
json.dump(res, open(f'{OUT}/post_map.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
assert res['all_ok'], 'a control failed'
print('POST MAP DONE')
