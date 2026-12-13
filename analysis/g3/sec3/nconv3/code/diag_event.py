#!/usr/bin/env python3
"""The held-out event behind the positive mean loss of Tab. wifi at G = 3: for TAG and RID, the comparison-half
event with the lowest ensemble log ratio, each member's log ratio for it (f_ii), its observables and particles,
and how it ranks among the run's events in each observable.   python diag_event.py G3X9s0 40410"""
import sys, json
import numpy as np
TAG, RID = sys.argv[1], int(sys.argv[2])
APP = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app'; PR = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run'
B = np.load(f'{APP}/output/wifi_{TAG}_basis.npz'); ENS = int(B['ens'])
hf = np.asarray(B[f'held_f_{RID}'], np.float64); n = len(hf)
rep = np.random.default_rng(1000 + RID).permutation(n)[n//2:]
diag = [i*ENS + i for i in range(ENS)]
zmem = hf[:, diag]; z = zmem.mean(1)
order = np.argsort(z[rep])[:5]
OBS = [str(o) for o in B['obs']]
d = np.load(f'{PR}/data_g3_nb/particles_full_{RID:04d}.npz')
P, M = d['particles'], d['mask'].astype(bool)
print(f'{TAG} run {RID}: {n} events, comparison half {len(rep)}; ensemble log ratio median {np.median(z[rep]):.3f}, 0.01% quantile {np.quantile(z[rep], 1e-4):.3f}')
print('particle array', P.shape, 'columns 0-5 sample of event 0:', np.round(P[0][M[0]][:3], 3).tolist())
for j in order:
    e = rep[j]; nm = int(M[e].sum())
    obs = {o: float(B[f'held_{o}_{RID}'][e]) for o in OBS}
    rank = {o: float((np.asarray(B[f'held_{o}_{RID}']) < obs[o]).mean()) for o in OBS}
    print(f'event {e}: ensemble log ratio {z[e]:.3f}, members {np.round(zmem[e], 3).tolist()}, {nm} stored particles (cap {M.shape[1]})')
    print('   observables', {o: round(v, 4) for o, v in obs.items()}, ' quantile in the run', {o: round(v, 5) for o, v in rank.items()})
    pe = P[e][M[e]]
    print('   column ranges of its particles:', [(round(float(pe[:, c].min()), 3), round(float(pe[:, c].max()), 3)) for c in range(P.shape[2])])
    print('   distinct values of column 5 (charge?) and 4:', np.unique(pe[:, 5]).tolist(), np.unique(np.round(pe[:, 4], 2))[:20].tolist())
# how often the stored-particle cap is hit in the run
print('events at the particle cap:', int((M.sum(1) == M.shape[1]).sum()), 'of', len(M))
