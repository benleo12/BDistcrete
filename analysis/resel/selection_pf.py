"""Photon-free version of oos/scripts/selection.py: the checkpoint choice of every retrained network (resel/work/output,
photon-free stop trajectories), with the target one and with the expected no-difference width as the target.
MIXGEOV3S9 (fac s0) and MIXP2v3fullcat0 (cat s0) come from arch/work/output/train_{FAC,CAT}324s0.json.
    python3 selection_pf.py  -> resel/selection_pf.json, prints the mixture trainings and a summary"""
import glob, json, math, os
L = '/mnt/beegfs/bassi/reweighting/lmx_runs'


def load(p):
    d = json.load(open(p))
    return d if 'master' in d or 'stop_trajectory' in d else list(d.values())[0]


def enull(B):
    return math.sqrt(2.0 / (B - 1)) * math.exp(math.lgamma((B + 1) / 2) - math.lgamma(B / 2))


recs = {os.path.basename(p)[:-5]: p for p in glob.glob(f'{L}/resel/work/output/*.json')
        if not os.path.basename(p).startswith('check_')}
recs['arch_FAC324s0 (MIXGEOV3S9 s0)'] = f'{L}/arch/work/output/train_FAC324s0.json'
recs['arch_CAT324s0 (MIX cat s0)'] = f'{L}/arch/work/output/train_CAT324s0.json'
rows = []
for n, p in sorted(recs.items()):
    t = load(p)
    if 'stop_trajectory' not in t:
        continue
    traj = [(int(s), float(w)) for s, w in t['stop_trajectory'] if math.isfinite(w)]
    nb = t.get('nbins_used') or {}
    target = sum(enull(int(round(b))) for b in nb.values()) / len(nb)
    best = min(traj, key=lambda x: abs(x[1] - 1.0))
    alt = min(traj, key=lambda x: abs(x[1] - target))
    rows.append(dict(name=n, n_ckpt=len(traj), best_step=best[0], recorded_best_step=t.get('best_step'),
                     best_stop=best[1], null_target=target, alt_step=alt[0], alt_stop=alt[1],
                     choice_changes=alt[0] != best[0], mixture='MIX' in n or 'arch_' in n))
json.dump(rows, open(f'{L}/resel/selection_pf.json', 'w'), indent=1)
print(f"{'training':34s} ckpt   best  stop  target   alt  changes")
for r in rows:
    if r['mixture']:
        print(f"{r['name']:34s} {r['n_ckpt']:4d} {r['best_step'] // 1000:5d}k {r['best_stop']:.4f} {r['null_target']:.4f} "
              f"{r['alt_step'] // 1000:5d}k {'YES' if r['choice_changes'] else 'no'}")
mm = [r['name'] for r in rows if r['recorded_best_step'] is not None and r['best_step'] != int(r['recorded_best_step'])]
ch = [r['name'] for r in rows if r['choice_changes']]
print(f"\n{len(rows)} trainings; recorded best_step differs from argmin|stop-1| in {len(mm)}: {mm}")
print(f"choice changes with the null target in {len(ch)}: {ch}")
