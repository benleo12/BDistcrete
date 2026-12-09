#!/usr/bin/env python3
"""Add the parton-level thrust (tau_parton, n_parton) to a Pythia particle file, from the
end-of-shower partons pythia_ee wrote, with the extraction's own exact thrust (exact_thrust_tau),
so the npz carries the same keys as the Sherpa and Herwig files.
    add_parton_tau.py particles_full_<rid>.npz partons.txt <gen dir>"""
import sys, numpy as np
npz, ptxt, gendir = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, gendir)
from extract_particles_full_flavor import exact_thrust_tau
taus, ns = [], []
for line in open(ptxt):
    v = line.split(); n = int(v[0])
    if n == 0:
        taus.append(np.nan); ns.append(0); continue
    p3 = np.array(v[1:], float).reshape(n, 3)
    taus.append(exact_thrust_tau(p3)); ns.append(n)
z = dict(np.load(npz))
assert len(taus) == len(z['mask']), f'{len(taus)} parton events, {len(z["mask"])} hadron events'
z['tau_parton'] = np.asarray(taus, np.float32); z['n_parton'] = np.asarray(ns, np.int16)
np.savez_compressed(npz, **z)
ok = np.isfinite(z['tau_parton'])
print(f'parton level: {z["n_parton"][ok].mean():.1f} partons/event, <tau> {np.nanmean(z["tau_parton"]):.4f}')
