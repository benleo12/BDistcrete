"""Do the Pythia box predictions cover the built-in e+e- tunes?  python tune_compare.py > ../tunes/COMPARE.md
Per run (8e4 events, photon-free shapes and the extraction npz, as in training): <tau>, <B_T>, <rho_H>, <n_ch>,
<n_b>, the window fraction P(0.05 <= tau < 1/3) and the thrust fractions in DELPHI's bins. Box: the 384 runs at
k = 0 (360 training, 24 held out). Tunes: 3 runs each, pooled (tasks/tunes.txt). For each observable: the box
range over runs, and where each tune falls in it, (v - min) / (max - min) (inside: 0 to 1), with its statistical
error in the same units."""
import glob, json, os, sys
import numpy as np
P = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia'
EDGES = [0, .01, .02, .03, .04, .05, .06, .07, .08, .09, .10, .12, .14, .16, .18, .20, .25, .30, .35, .40, .50]


def run_obs(nb, full, rid):
    import csv
    c = np.genfromtxt(f'{nb}/shapes_run_{rid}.csv', delimiter=',', names=True)
    tau, bt, rh = c['1_minus_thrust'], c['B_total'], c['rho_heavy']
    z = np.load(f'{full}/particles_full_{rid}.npz')
    nch = ((z['particles'][..., 5] != 0) & z['mask']).sum(1)
    nb_ = z['nbaryon']
    assert len(tau) == len(nch), (rid, len(tau), len(nch))
    h = np.histogram(tau, EDGES)[0] / len(tau)
    win = ((tau >= 0.05) & (tau < 1 / 3)).astype(float)
    cols = {'<tau>': tau, '<B_T>': bt, '<rho_H>': rh, '<n_ch>': nch.astype(float), '<n_b>': nb_.astype(float), 'P_win': win}
    return {k: (v.mean(), v.std() / np.sqrt(len(v))) for k, v in cols.items()}, h, len(tau)


def summary(rids, nb, full):
    vals, hs, ns = [], [], []
    for r in rids:
        o, h, n = run_obs(nb, full, r); vals.append(o); hs.append(h); ns.append(n)
    return vals, np.array(hs), np.array(ns)


box_rids = [int(os.path.basename(f)[11:-4]) for f in glob.glob(f'{P}/data/data_p_nb/shapes_run_*.csv')]
box_rids = sorted(r for r in box_rids if 40000 <= r < 40360 or 40400 <= r < 40424)
CACHE = f'{P}/tunes/box_summary.json'
if os.path.exists(CACHE) and json.load(open(CACHE))['rids'] == box_rids:
    c = json.load(open(CACHE)); keys = c['keys']; B = {k: np.array(c['B'][k]) for k in keys}; bh = np.array(c['bh'])
else:
    bv, bh, bn = summary(box_rids, f'{P}/data/data_p_nb', f'{P}/data/data_p')
    keys = list(bv[0])
    B = {k: np.array([v[k][0] for v in bv]) for k in keys}
    json.dump(dict(rids=box_rids, keys=keys, B={k: B[k].tolist() for k in keys}, bh=bh.tolist()), open(CACHE, 'w'))
if len(sys.argv) > 1 and sys.argv[1] == 'box':
    sys.exit(0)
tasks = [l.split() for l in open(f'{P}/tasks/tunes.txt') if l.strip() and not l.startswith('#')]
groups = {}
for t in tasks:
    groups.setdefault((t[1], int(t[2])), []).append(int(t[0]))
names = {1: 'OldJETSET', 2: 'Montull2007', 3: 'Hoeth2009', 4: 'Skands2013', 5: 'Fischer2013-1', 6: 'Fischer2013-2', 7: 'Monash2013'}
res = {}
print(f'# Pythia box vs built-in e+e- tunes\n\nBox: {len(box_rids)} runs of 8e4 events. Position = (v - box min)/(box max - box min); '
      'inside the box range: 0 to 1. Brackets: statistical error of the tune value in the same units.\n')
print('| tune | mode | ' + ' | '.join(keys) + ' | thrust bins outside (position) |')
print('|' + '---|' * (len(keys) + 3))
for (mode, t), rids in sorted(groups.items(), key=lambda x: (x[0][1], x[0][0])):
    have = [r for r in rids if os.path.exists(f'{P}/data/data_tunes_nb/shapes_run_{r}.csv')]
    if len(have) < len(rids):
        print(f'| {t} {names[t]} | {mode} | missing {len(rids) - len(have)} runs |'); continue
    tv, th, tn = summary(have, f'{P}/data/data_tunes_nb', f'{P}/data/data_tunes')
    row, out = [], {}
    for k in keys:
        n = tn.sum(); v = sum(x[k][0] * m for x, m in zip(tv, tn)) / n
        e = np.sqrt(sum((x[k][1] * m) ** 2 for x, m in zip(tv, tn))) / n
        lo, hi = B[k].min(), B[k].max(); pos = (v - lo) / (hi - lo); pe = e / (hi - lo)
        out[k] = dict(value=v, err=e, box_min=lo, box_max=hi, position=pos, position_err=pe)
        row.append(f'{pos:.2f} ({pe:.2f})' + ('' if -2 * pe <= pos <= 1 + 2 * pe else ' **out**'))
    h = (th * tn[:, None]).sum(0) / tn.sum(); he = np.sqrt(h * (1 - h) / tn.sum())
    lo, hi = bh.min(0), bh.max(0); pos = (h - lo) / np.where(hi > lo, hi - lo, 1)
    bad = [f'{EDGES[i]:.2f}-{EDGES[i+1]:.2f} ({pos[i]:.2f})' for i in range(len(h))
           if hi[i] > lo[i] and not (lo[i] - 2 * he[i] <= h[i] <= hi[i] + 2 * he[i])]
    out['thrust_bins'] = dict(value=h.tolist(), err=he.tolist(), box_min=lo.tolist(), box_max=hi.tolist(), outside=bad)
    res[f'{t}_{mode}'] = out
    print(f'| {t} {names[t]} | {mode} | ' + ' | '.join(row) + f' | {", ".join(bad) if bad else "none"} |')
print('\nBox range per observable: ' + '; '.join(f'{k} {B[k].min():.4g} to {B[k].max():.4g}' for k in keys))
json.dump(res, open(f'{P}/tunes/compare.json', 'w'), indent=1)
