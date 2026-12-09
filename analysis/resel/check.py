"""After a RESEL training: compare the photon-free checkpoint choice with the published one.

    check.py OUT NEWM OLDM OLDR      (run in resel/work)

- reproduction: the new photon-free stop width at the published step must equal (to 1e-4 relative: GPU training against CPU scoring) the published network's photon-free
  stop width at T = 1 (RUN/output/<OUT>.json if its temperature is 1, else RUN/output/kappa1/<OUT>.json), which shows
  the training passed through the published checkpoint;
- same step: the weights are compared bit for bit with the published network; equal, the new run's large exports
  (_cond.npz, _fitsplit.npz, weight dumps) are removed, since the published files are the same network;
- other step: everything is kept, and the network needs scoring.
Writes output/check_<OUT>.json."""
import glob, json, os, sys
import numpy as np, torch
OUT, NEWM, OLDM, OLDR = sys.argv[1:5]
RUN = '/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code'


def load(p):
    d = json.load(open(p))
    return d if 'master' in d else list(d.values())[0]


new = load(f'output/{OUT}.json')
old = load(f'{RUN}/output/published/{OLDR}')
tn = {int(s): float(w) for s, w in new['stop_trajectory']}
to = {int(s): float(w) for s, w in old['stop_trajectory']}
ob, nb = int(old['best_step']), int(new['best_step'])
ref = None
for p in (f'{RUN}/output/{OUT}.json', f'{RUN}/output/kappa1/{OUT}.json'):
    if os.path.exists(p):
        d = load(p)
        if abs(float(d['temperature']) - 1.0) < 1e-12 and 'stop_width' in d:
            ref = (p, float(d['stop_width']))
            break
res = dict(out=OUT, new_model=NEWM, old_model=OLDM, old_record=OLDR, old_step=ob, new_step=nb,
           same_step=nb == ob, steps_equal=sorted(tn) == sorted(to),
           new_stop_at_old_step=tn.get(ob), new_stop_at_new_step=tn.get(nb), old_stop_photon_incl_at_old_step=to.get(ob),
           published_photon_free_stop=ref[1] if ref else None, published_photon_free_file=ref[0] if ref else None)
if ref and tn.get(ob) is not None:
    res['reproduced'] = bool(abs(tn[ob] - ref[1]) <= 1e-4 * max(1.0, abs(ref[1])))
    res['reproduction_diff'] = tn[ob] - ref[1]
if nb == ob:
    a = torch.load(NEWM, map_location='cpu', weights_only=False)['models']
    b = torch.load(f'{RUN}/output/models/{OLDM}', map_location='cpu', weights_only=False)['models']
    res['bitwise_equal'] = len(a) == len(b) and all(x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
                                                    for x, y in zip(a, b))
    if res['bitwise_equal']:
        pre = NEWM.rsplit('_', 1)[0]
        gone = [f for f in [pre + '_cond.npz', pre + '_fitsplit.npz'] + glob.glob(pre + '_w_*.npy') if os.path.exists(f)]
        for f in gone:
            os.remove(f)
        res['removed'] = gone
json.dump(res, open(f'output/check_{OUT}.json', 'w'), indent=1)
print(json.dumps(res))
