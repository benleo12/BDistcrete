#!/usr/bin/env python3
"""g3sec3/misc (fork D): run-level response of the closure observables to the Pythia parameters (as
lmx_runs/arch/analysis/resp_runs.py for Sherpa and Herwig), and the fraction of Pythia training events with more
than 100 network-input particles (as maxent_code/trunc_frac.py). For each of the 360 Stage P training runs
(data/data_p_nb, 80k events): mean and standard deviation of 1-T, B_total, rho_heavy and mult_total (photon-free
shapes) and of the baryon count (npz). Input count = photon-free mult_total + beam photons; the beam photons are
the stored count minus mult_total in events with fewer than 100 stored particles, and two in a truncated event
(two in 99.95 percent of events; the count is also given with zero for truncated events).
    python resp_p.py <out.json>"""
import json, sys
import numpy as np, pandas as pd
D = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/data/data_p_nb'
OBS = ['1_minus_thrust', 'B_total', 'rho_heavy', 'mult_total']
meta = json.load(open('/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/designs/P_meta.json'))
des = pd.read_csv(f'{D}/stageP_design.csv')
tr = des[des.role == 'train']
assert len(tr) == 360, len(tr)
out = dict(p_axes=meta['axes'], p_box=meta['box'], monash=meta['monash'], runs={})
n = over = over0 = 0; mx = 0; nbeam_hist = np.zeros(5, np.int64)
for i, row in enumerate(tr.itertuples()):
    rid = int(row.run_id); theta = [float(getattr(row, a)) for a in meta['axes']]
    sh = pd.read_csv(f'{D}/shapes_run_{rid}.csv', usecols=OBS)
    z = np.load(f'{D}/particles_full_{rid}.npz')
    nb = z['nbaryon'].astype(np.float64); nk = z['mask'].sum(1)
    assert len(nb) == len(sh) == len(nk)
    r = dict(kind='train', theta=theta, n=int(len(sh)))
    for o in OBS:
        v = sh[o].values.astype(np.float64); r[o] = [float(v.mean()), float(v.std())]
    r['nbaryon'] = [float(nb.mean()), float(nb.std())]
    out['runs'][str(rid)] = r
    m = np.rint(sh['mult_total'].values).astype(np.int64)
    tru = nk == 100
    nbeam = np.where(tru, 2, nk - m)
    nbeam_hist += np.bincount(np.clip(nbeam[~tru], 0, 4), minlength=5)
    cnt = m + nbeam
    n += len(m); over += int((cnt > 100).sum()); over0 += int((m > 100).sum()); mx = max(mx, int(cnt.max()))
    if i % 60 == 0:
        print(i, rid, flush=True)
out['truncation'] = dict(events=n, over_100=over, fraction=over/n, max=mx, over_100_without_beam=over0,
                         beam_photons_untruncated_hist=nbeam_hist.tolist())
json.dump(out, open(sys.argv[1], 'w'))
print('done', out['truncation'])
