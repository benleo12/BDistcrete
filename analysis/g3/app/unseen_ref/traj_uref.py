#!/usr/bin/env python3
"""unseen_ref: the stop-split width (standard test, 4e4 events per point, seen reference) against the training step,
from the training records; no new computation."""
import json
L = '/mnt/beegfs/bassi/reweighting/lmx_runs'; P = L + '/pythia/run/output'; D = L + '/g3sec3/dctr/work/output'
out = {}
for d, n in [(P, f'G3X9s{k}') for k in range(3)] + [(D, f'G3CAT9s{k}') for k in range(3)] + [(D, f'G3LATE9s{k}') for k in range(3)] + \
            [(P, f'PS9s{k}') for k in range(3)] + [(D, f'PCAT9s{k}') for k in range(3)] + [(D, 'PCATR9s0')]:
    j = json.load(open(f'{d}/train_{n}.json')); j = j if 'master' in j else list(j.values())[0]
    t = j['stop_trajectory']; t = [(int(a), float(b)) for a, b in (t.items() if isinstance(t, dict) else t)]
    S = t[-1][0]; w = {int(round(S*q/6000))*6000 for q in (1/18, 1/9, 1/6, 1/4, 1/3, .5, 2/3, 5/6, 1)}
    out[n] = dict(best_step=j['best_step'], trajectory=t)
    print(f'{n:10s} best {j["best_step"]:6d} of {S} width {min(b for _, b in t):.3f} | ' + ' '.join(f'{a//1000}k:{b:.3f}' for a, b in t if a in w))
json.dump(out, open(f'{L}/unseen_ref/trajectories_uref.json', 'w'))
