#!/usr/bin/env python3
"""unseen_ref: check of the Dec 6-7 test lmx_runs/arch/unseen (two-generator networks): networks, data, widths in both
conventions, per point differences, and the reserved events it drew against the stored split of each network."""
import glob, json, math, os
import numpy as np
L = '/mnt/beegfs/bassi/reweighting/lmx_runs'; O = L + '/arch/unseen/results'; M = L + '/maxent_code/output/models'
def load(p):
    d = json.load(open(p)); return d if 'master' in d else list(d.values())[0]
res = {}
for n in ('MIXfac0', 'MIXcat0', 'Efac0', 'Ecat0'):
    r = {}
    for s in ('seen', 'unseen'):
        d = load(f'{O}/{n}_{s}.json'); B = d['nbins_used']
        w = {k: np.array([po[o]*math.sqrt((B[o] - 1)/B[o]) for o in B]) for k, po in d['per_point'].items()}
        r[s] = w
        if s == 'seen': print(n, 'model', os.path.realpath(d.get('scored_from', '') if os.path.isabs(d.get('scored_from', '')) else L + '/arch/unseen/work/' + str(d.get('scored_from'))), 'data', d.get('data'), 'N_ref', d['N_ref'], 'points', len(w), 'ntheta', len(next(iter(w)).split(',')), 'best_step', d.get('best_step'))
        print(f'   {s:7s} B-1 convention {d["master"]:.4f}   paper convention {np.mean([x.mean() for x in w.values()]):.4f}')
    dd = np.array([r['unseen'][k].mean() - r['seen'][k].mean() for k in r['seen']])
    gen = np.array([float(k.strip('()').split(',')[-1]) if len(k.split(',')) == 17 else 0. for k in r['seen']])
    print(f'   unseen - seen (paper convention) {dd.mean():+.4f}, sd over points {dd.std(ddof=1):.3f}, wider at {(dd > 0).sum()} of {len(dd)}; per generator ' + ' '.join(f'{g:.0f}:{dd[gen == g].mean():+.4f}' for g in sorted(set(gen))))
for name, nref, runs in (('MIXGEOV3S9', 1597, None), ('MIXP2v3fullcat0', 1597, None), ('E_P2v3fullfac0', 12000, None), ('E_P2v3fullcat0', 12000, None)):
    c = f'{M}/{name}_fitsplit.npz'
    if not os.path.exists(c): print(name, 'no stored split at', c, [os.path.basename(x) for x in glob.glob(f'{M}/{name}*')]); continue
    z = np.load(c); rids = z['rids']; bad = ov = 0; n = 80000
    for rid in rids:
        idx = np.random.default_rng(50000 + int(rid)).choice(n, nref, replace=False); non = np.setdiff1d(np.arange(n), idx)
        fit = np.sort(non[np.random.default_rng(70000 + int(rid)).permutation(len(non))[:int(round(.2*n))]])
        u = np.random.default_rng(60000 + int(rid)).choice(fit, nref, replace=False)
        bad += not np.array_equal(fit, z[f'fit_{rid}']); ov += (~np.isin(u, z[f'fit_{rid}'])).sum()
    print(name, 'runs', len(rids), 'nref_per', z['nref_per'], 'splits that differ from the stored one', bad, 'drawn events outside the stored reserved set', ov)
for p in sorted(glob.glob(L + '/arch/reftest/**/*.json', recursive=True)):
    try: d = load(p)
    except Exception: continue
    if isinstance(d, dict) and 'stop_trajectory' in d and d['stop_trajectory']:
        t = d['stop_trajectory']; t = [(int(a), float(b)) for a, b in (t.items() if isinstance(t, dict) else t)]
        if len(t) > 5: print(os.path.relpath(p, L), 'N_ref', d['N_ref'], 'best', d['best_step'], ' '.join(f'{a//1000}k:{b:.2f}' for a, b in t[::max(1, len(t)//9)]), f'last {t[-1][1]:.2f}')
