# Runs the r2_ladder.py of the present folder with the reference sample kept in host memory and moved to the GPU
# 10000 events at a time, so that a scoring fits on an 11 GB card. Nothing else differs; only for LADDER_SCORE_FROM.
import os, sys, __main__
assert os.environ.get('LADDER_SCORE_FROM'), 'for scoring only'
sys.path[0] = os.getcwd(); p = os.path.join(os.getcwd(), 'r2_ladder.py'); src = open(p).read()
for a, b in (
    ('ref_f = torch.cat(rf).to(DEV); ref_m = torch.cat(rm).to(DEV)', 'ref_f = torch.cat(rf).cpu(); ref_m = torch.cat(rm).cpu()'),
    ('m.autoscale(ref_f[:4096], ref_m[:4096])', 'm.autoscale(ref_f[:4096].to(DEV), ref_m[:4096].to(DEV))'),
    ('out.append(m.emb(f[i:i+chunk], mask[i:i+chunk]))', 'out.append(m.emb(f[i:i+chunk].to(DEV), mask[i:i+chunk].to(DEV)))'),
    ('cache[key] = torch.cat([m(ref_f[i:i+EMB_CHUNK], ref_m[i:i+EMB_CHUNK], th[i:i+EMB_CHUNK])',
     'cache[key] = torch.cat([m(ref_f[i:i+EMB_CHUNK].to(DEV), ref_m[i:i+EMB_CHUNK].to(DEV), th[i:i+EMB_CHUNK])')):
    assert src.count(a) == 1, (src.count(a), a); src = src.replace(a, b)
sys.argv = [p]; __main__.__file__ = p
exec(compile(src, p, "exec"), __main__.__dict__)
