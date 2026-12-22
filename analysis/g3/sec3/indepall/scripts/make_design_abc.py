#!/usr/bin/env python3
"""Independent points of Stages A and B, and the twelve of Stage C, for the Table 1 column (g3sec3/indepall).

Stage C already has twelve points that played no role in training or network selection (runs 6950-6961,
gen/tasks/abc_blind.txt, Sec. 3.4). Stages A and B get twelve each, placed the same way the mixture's
independent points were (lmx_runs/fresh/scripts/make_design_fresh.py): spread uniformly over the box of the
paper's Table 5 (A: shower coupling 0.110 to 0.130; B: the same and baryon fraction 0.05 to 0.35), from a
Latin hypercube (one point in each twelfth of every axis, so interior and edges are both covered), keeping of
400 seeds the one whose points lie farthest (smallest nearest distance in unit-box coordinates) from every
existing run of the stage, training and held-out (gen/designs/stage{A,B}_design_aug.csv).
Run ids 46000-46011 (A) and 46100-46111 (B) collide with no design or data folder (checked when chosen).
Values are rounded to six decimals, the strings written here are the ones the generator receives.
Writes designs/indep_{A,B,C}.csv (run_id, role = held, the stage's parameters in its design-file order),
designs/indep_summary.json and tasks/gen.txt (A, B: k = 0..4; C: k = 1..4, its k = 0 runs exist).
    python make_design_abc.py <out dir>          (light: seconds on the login node)"""
import csv, json, os, sys
import numpy as np
from scipy.stats import qmc

R = '/mnt/beegfs/bassi/reweighting'
OUT = sys.argv[1]
os.makedirs(f'{OUT}/designs', exist_ok=True); os.makedirs(f'{OUT}/tasks', exist_ok=True)
N, NSEED = 12, 400
BOX = {'A': {'alphas': (0.110, 0.130)},
       'B': {'alphas': (0.110, 0.130), 'baryon_fraction': (0.05, 0.35)}}
ID0 = {'A': 46000, 'B': 46100}


def existing(stage):
    rows = list(csv.DictReader(open(f'{R}/gen/designs/stage{stage}_design_aug.csv')))
    ax = [c for c in rows[0] if c not in ('run_id', 'role')]
    return ax, rows


summary, tasks = {}, []
for s in 'AB':
    ax, rows = existing(s)
    assert ax == list(BOX[s]), (s, ax)
    lo = np.array([BOX[s][a][0] for a in ax]); hi = np.array([BOX[s][a][1] for a in ax])
    old = np.array([[float(r[a]) for a in ax] for r in rows])
    oldu = (old - lo)/(hi - lo)
    best = None
    for seed in range(NSEED):
        u = qmc.LatinHypercube(d=len(ax), seed=seed).random(N)
        x = np.round(lo + u*(hi - lo), 6); uu = (x - lo)/(hi - lo)
        dist = np.sqrt(((uu[:, None, :] - oldu[None, :, :])**2).sum(-1)).min(1)
        if best is None or dist.min() > best[0]:
            best = (dist.min(), seed, x, dist)
    dmin, seed, x, dist = best
    assert np.all(x >= lo) and np.all(x <= hi)
    ids = [ID0[s] + i for i in range(N)]
    with open(f'{OUT}/designs/indep_{s}.csv', 'w') as f:
        f.write(','.join(['run_id', 'role'] + ax) + '\n')
        for rid, p in zip(ids, x):
            f.write(','.join([str(rid), 'held'] + [f'{v:.6f}' for v in p]) + '\n')
    for rid, p in zip(ids, x):
        args = [f'{p[0]:.6f}', f'{p[1]:.6f}' if s == 'B' else '-', '-', '-']
        for k in range(5):
            tasks.append(f'{k} gen_stageABC.sh {rid} ' + ' '.join(args) + ' 80000')
    held = np.array([[float(r[a]) for a in ax] for r in rows if r['role'] == 'held'])
    hu = (held - lo)/(hi - lo); tu = oldu[[r['role'] == 'train' for r in rows]]
    dh = np.sqrt(((hu[:, None, :] - tu[None, :, :])**2).sum(-1)).min(1)
    summary[s] = dict(seed=seed, box={a: BOX[s][a] for a in ax}, run_ids=[ids[0], ids[-1]],
                      nearest_existing_unit=dict(min=float(dist.min()), median=float(np.median(dist)),
                                                 max=float(dist.max())),
                      held_nearest_train_unit_median=float(np.median(dh)),
                      within_0p1_of_face=int((((x - lo)/(hi - lo) < 0.1) | ((x - lo)/(hi - lo) > 0.9)).any(1).sum()),
                      n_existing=len(rows))

# Stage C: the twelve points of the paper, from the published task file (seed = run id for k = 0, which exists)
crow = []
for line in open(f'{R}/gen/tasks/abc_blind.txt'):
    if line.startswith('#') or not line.strip():
        continue
    q = line.split(); assert q[0] == 'gen_stageABC.sh' and q[3] == '-' and q[6] == '80000', line
    crow.append((int(q[1]), q[2], q[4], q[5]))
assert [r[0] for r in crow] == list(range(6950, 6962))
with open(f'{OUT}/designs/indep_C.csv', 'w') as f:
    f.write('run_id,role,alphas,strange_fraction,kt_0\n')
    for rid, a, sf, kt in crow:
        f.write(f'{rid},held,{a},{sf},{kt}\n')
for rid, a, sf, kt in crow:
    for k in range(1, 5):
        tasks.append(f'{k} gen_stageABC.sh {rid} {a} - {sf} {kt} 80000')
summary['C'] = dict(run_ids=[6950, 6961], note='the paper\'s twelve; k = 0 exists (gen/data_abc_blind), k = 1..4 new')
# end-to-end check of the chain (build_ind.py nbcheck): the paper's run 6950 again with its own seed, whose
# particles and photon-free shapes must equal gen/data_abc_blind and gen/data_abc_blind_nb (the photon-inclusive
# shapes files of the published A-C runs no longer exist, so the photon-free step cannot be checked otherwise)
tasks.append(f'0 gen_stageABC.sh {crow[0][0]} {crow[0][1]} - {crow[0][2]} {crow[0][3]} 80000')
with open(f'{OUT}/tasks/gen.txt', 'w') as f:
    f.write('# k script rid args events: A, B k = 0..4 (seed rid + k 10^6), C k = 1..4\n' + '\n'.join(tasks) + '\n')
json.dump(summary, open(f'{OUT}/designs/indep_summary.json', 'w'), indent=1)
print(json.dumps(summary, indent=1)); print(len(tasks), 'runs')
