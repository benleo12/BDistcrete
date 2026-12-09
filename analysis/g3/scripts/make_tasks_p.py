#!/usr/bin/env python3
"""Task files for gen_batch_p.sbatch from designs/stageP_design.csv (lines: rid k p1..p8 events).
  tasks/prod.txt   the 360 training runs and the 24 held-out runs (k = 0), then the held-out
                   extensions k = 1..4: 480 runs of 80000 events"""
import csv, os
HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(HERE, '..')
rows = list(csv.DictReader(open(os.path.join(P, 'designs', 'stageP_design.csv'))))
ax = [c for c in rows[0] if c not in ('run_id', 'role')]
os.makedirs(os.path.join(P, 'tasks'), exist_ok=True)
lines = []
# held-out first (the dataset build and the closure need every one of them), then training
for k in range(5):
    for r in rows:
        if r['role'] == 'held':
            lines.append(' '.join([r['run_id'], str(k)] + [r[a] for a in ax] + ['80000']))
for r in rows:
    if r['role'] == 'train':
        lines.append(' '.join([r['run_id'], '0'] + [r[a] for a in ax] + ['80000']))
open(os.path.join(P, 'tasks', 'prod.txt'), 'w').write('\n'.join(lines) + '\n')
print(len(lines), 'runs ->', os.path.join(P, 'tasks', 'prod.txt'))
