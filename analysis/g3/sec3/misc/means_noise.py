#!/usr/bin/env python3
"""g3sec3/misc (fork D): stats [37] for the three-generator mixture, means part. From wifi_coverage_G3X9s*.json
(fresh-only strict test, 3.2e5 events per point): per generator and observable, the root mean square over points of
the relative difference between reweighted and independent means, raw and with the statistical part removed,
sqrt(max(<r^2> - <(stat_pred^2 + stat_truth^2)/truth^2>, 0)), in percent; also the G = 2 published file for the check
against the paper's 0.26-0.52 percent at the Herwig points.
    python means_noise.py <out.json>"""
import json, sys
import numpy as np
A = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/output'
OBS = ['thrust', 'B_total', 'rho_heavy', 'nch', 'nbaryon']
files = {f'G3X9s{k}': f'{A}/wifi_coverage_G3X9s{k}.json' for k in range(3)}
files['MIX17'] = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/val_g2/wifi_coverage_MIX17.json'
out = {}
for tag, f in files.items():
    try:
        c = json.load(open(f))
    except FileNotFoundError:
        print('missing', f); continue
    by = {}
    for p in c['points']:
        g = p['generator']
        for o in OBS:
            x = p[o]; r = (x['pred'] - x['truth'])/x['truth']; n = (x['stat_pred']**2 + x['stat_truth']**2)/x['truth']**2
            by.setdefault(g, {}).setdefault(o, []).append((r*r, n))
    out[tag] = {g: {o: dict(raw=100*float(np.sqrt(np.mean([a for a, _ in v]))),
                            denoised=100*float(np.sqrt(max(np.mean([a for a, _ in v]) - np.mean([b for _, b in v]), 0))),
                            n=len(v)) for o, v in x.items()} for g, x in by.items()}
    for g, x in out[tag].items():
        print(tag, f'{g:7s}', ' '.join(f"{o} {v['raw']:.2f} ({v['denoised']:.2f})" for o, v in x.items()))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
