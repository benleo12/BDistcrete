#!/usr/bin/env python3
"""Design of the Pythia stage (P): 360 training and 24 held-out points, the counts per generator
of the paper's mixture (v3: 360 training, 24 held-out runs each for Sherpa and Herwig).

Training: a scrambled Sobol sequence, uniform over the box, the scramble chosen out of 100 for the
largest smallest pairwise distance (as gen/make_design_v3.py and v4). Held-out: an independent
scrambled Sobol sequence, a typical point a user would ask for, not a worst case (as v3).
Run ids 40000-40359 (training) and 40400-40423 (held-out), used by no other design; the run id is
the generator seed, the held-out extensions k = 1..4 use seed rid + k*10^6 (gen/data_ext convention).

The box: Monash 2013 (Tune:ee = 7) inside every range, widths comparable to those of the Sherpa and
Herwig boxes relative to their defaults. Measured on 1500 events per point (login node, Nov 28):
charged multiplicity 18.5 at Monash, 16.1 and 20.5 at the hardest and softest fragmentation
corners; baryons per event 1.49 and 2.61 at the ends of probQQtoQ.
    python make_design_p.py  ->  designs/stageP_design.csv, designs/P_meta.json"""
import json, os, csv
import numpy as np
from scipy.stats import qmc
from scipy.spatial.distance import cdist

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'designs')
AXES = ['alphas_fsr', 'ptmin', 'alund', 'blund', 'sigma_pt', 'prob_s_ud', 'prob_qq_q', 'meson_ud_vector']
SETTING = ['TimeShower:alphaSvalue', 'TimeShower:pTmin', 'StringZ:aLund', 'StringZ:bLund',
           'StringPT:sigma', 'StringFlav:probStoUD', 'StringFlav:probQQtoQ', 'StringFlav:mesonUDvector']
MONASH = [0.1365, 0.5, 0.68, 0.98, 0.335, 0.217, 0.081, 0.5]
BOX = [[0.127, 0.146], [0.3, 0.8], [0.5, 0.9], [0.7, 1.3], [0.27, 0.40], [0.16, 0.28], [0.055, 0.11], [0.35, 0.65]]
NTRAIN, NHELD, NSCRAMBLE = 360, 24, 100
TRAIN0, HELD0 = 40000, 40400
lo, hi = np.array(BOX).T
assert ((np.array(MONASH) > lo) & (np.array(MONASH) < hi)).all()
best = None
for s in range(NSCRAMBLE):
    u = qmc.Sobol(8, scramble=True, seed=9000*ord('P') + s).random(NTRAIN)
    d = cdist(u, u)[np.triu_indices(NTRAIN, 1)].min()
    if best is None or d > best[0]:
        best = (d, s, u)
dmin, s, u_tr = best
u_he = qmc.Sobol(8, scramble=True, seed=777000 + ord('P')).random(NHELD)
nn = cdist(u_he, u_tr).min(1)
print(f'P: scramble {s}, min training distance {dmin:.3f}; held points: median distance to nearest '
      f'training point {np.median(nn):.3f} (min {nn.min():.3f})')
os.makedirs(OUT, exist_ok=True)
rows = []
with open(os.path.join(OUT, 'stageP_design.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['run_id', 'role'] + AXES)
    for i, x in enumerate(lo + u_tr*(hi - lo)):
        w.writerow([TRAIN0 + i, 'train'] + [repr(round(float(v), 6)) for v in x])
    for i, x in enumerate(lo + u_he*(hi - lo)):
        w.writerow([HELD0 + i, 'held'] + [repr(round(float(v), 6)) for v in x])
json.dump(dict(axes=AXES, settings=SETTING, monash=MONASH, box=BOX, ntrain=NTRAIN, nheld=NHELD,
               train0=TRAIN0, held0=HELD0, scramble=s, min_distance=dmin,
               generator='Pythia 8.317 (LCG_109, build 317-bd2a2), Tune:ee = 7 (Monash 2013)'),
          open(os.path.join(OUT, 'P_meta.json'), 'w'), indent=1)
print('wrote', os.path.join(OUT, 'stageP_design.csv'))
