#!/usr/bin/env python3
"""Run pythia/run's r2_ladder.py (the copy in indepall/work_p, checked by md5) with the held-out runs of stage P
replaced by the runs of P_HELD_CSV, which is what LADDER_HELD_CSV does for Stages A to C. The script cannot do it
for P itself: it applies LADDER_HELD_CSV before it registers the stages read from design files (E, F, P), so the
variable is silently ignored there.
Why not append the independent points to the design file instead (as lmx_runs/fresh did for Stages D and E): the
script normalizes each parameter by the minimum and maximum over all rows of the design file, and the 24
independent Pythia points 40500-40523, drawn uniformly over the nominal box of P_meta.json, reach ptmin = 0.79961,
above the largest value of the design (0.79830). Appending them would move the normalization the network was trained
with. Here the design file stays the published one, so the normalization is unchanged, and only the dictionary of
held-out runs changes, after registration, with the same check of the columns as LADDER_HELD_CSV.
The script's text is executed in this process's __main__ namespace (so pickled objects resolve as they do when the
script runs itself), with one block inserted before its line '# STAGEW_CSV=<design csv>'; nothing else changes.
    P_HELD_CSV=<csv> python ladder_pheld.py          (run in indepall/work_p, as score_p_ind.sh does)"""
import hashlib, os, sys
import __main__

SRC = os.path.abspath('r2_ladder.py')
MD5 = '3a5a18fa15b11ee8a9954191387f2629'          # g3sec3/dctr/code/r2_ladder.py
ANCHOR = '# STAGEW_CSV=<design csv>'
BLOCK = '''# --- inserted by g3sec3/indepall/scripts/ladder_pheld.py ---
if os.environ.get('P_HELD_CSV'):
    import pandas as _pd
    assert os.environ.get('LADDER_SCORE_FROM'), 'P_HELD_CSV only replaces the test points of a trained model'
    _d = _pd.read_csv(os.environ['P_HELD_CSV'])
    assert list(_d.columns) == ['run_id', 'role'] + list(P_AXES), list(_d.columns)
    assert not set(int(r) for r in _d.run_id) & set(STAGES['P']['train']), 'a P_HELD_CSV run is a training run'
    STAGES['P']['held'] = {int(r.run_id): tuple(float(r[a]) for a in P_AXES) for _, r in _d.iterrows()}
    print(f"[ladder_pheld] stage P: {len(STAGES['P']['held'])} held-out runs from {os.environ['P_HELD_CSV']}, "
          f"norm {STAGES['P']['norm']}", flush=True)
# --- end of insertion ---
'''
raw = open(SRC, 'rb').read()
assert hashlib.md5(raw).hexdigest() == MD5, f'{SRC} is not the expected r2_ladder.py'
src = raw.decode()
assert src.count(ANCHOR) == 1
src = src.replace(ANCHOR, BLOCK + ANCHOR, 1)
# the reference stays in host memory, as in r2_cpuref.py
for a, b in (
    ('ref_f = torch.cat(rf).to(DEV); ref_m = torch.cat(rm).to(DEV)', 'ref_f = torch.cat(rf).cpu(); ref_m = torch.cat(rm).cpu()'),
    ('m.autoscale(ref_f[:4096], ref_m[:4096])', 'm.autoscale(ref_f[:4096].to(DEV), ref_m[:4096].to(DEV))'),
    ('out.append(m.emb(f[i:i+chunk], mask[i:i+chunk]))', 'out.append(m.emb(f[i:i+chunk].to(DEV), mask[i:i+chunk].to(DEV)))'),
    ('cache[key] = torch.cat([m(ref_f[i:i+EMB_CHUNK], ref_m[i:i+EMB_CHUNK], th[i:i+EMB_CHUNK])',
     'cache[key] = torch.cat([m(ref_f[i:i+EMB_CHUNK].to(DEV), ref_m[i:i+EMB_CHUNK].to(DEV), th[i:i+EMB_CHUNK])')):
    assert src.count(a) == 1, (src.count(a), a); src = src.replace(a, b)
sys.argv[0] = SRC
sys.path[0] = os.path.dirname(SRC)
__main__.__file__ = SRC
exec(compile(src, SRC, 'exec'), __main__.__dict__)
