"""Checkpoint selection of every model the paper quotes, from the stored training records (no scoring).

For each model: the number of saved checkpoints compared at selection (stop_trajectory, old observables
with beam photons, at T = 1, as in training), the spread of their stop widths, the chosen step, and the
choice again with the expected no-difference width as the target instead of one. The expected width of
one observable with B bins is E[sqrt(chi2_B/(B-1))]; the master target is the mean over the observables
of the training record (nbins_used). Also the photon-free stop width of the chosen checkpoint and the
report width of the standard test from the rerun (RUN/output/<std>.json), which shows how much the
stop half flatters the chosen checkpoint. A photon-free re-selection is not possible: training keeps
only the chosen checkpoint (r2_ladder.py, best[3]).
    python3 selection.py  (any cwd)  -> lmx_runs/oos/selection.json, prints a table
"""
import json, math, os, re
RUN = "/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code"
OOS = "/mnt/beegfs/bassi/reweighting/lmx_runs/oos"
os.chdir(RUN)
SPEC = "symmetry/rerun/specs"


def load(p):
    d = json.load(open(p))
    return d if "master" in d else list(d.values())[0]


def enull(B):
    """E[sqrt(chi2_B/(B-1))], the expected closure width of one observable with B bins and no difference."""
    return math.sqrt(2.0 / (B - 1)) * math.exp(math.lgamma((B + 1) / 2) - math.lgamma(B / 2))


ALIAS = {f"p2v3full_MIX_fac_s{k}": f"stage_mixture_{t}"
         for k, t in enumerate(["MIXGEOV3S9", "MIXGEOV3S9s1", "MIXGEOV3S9s2"])}
names = []
for f in ("strict_fac.txt", "strict_cat.txt"):
    for line in open(f"{SPEC}/{f}"):
        m = re.search(r"OUT=output/(\S+)\.json", line)
        if m and not line.startswith("#") and "orig" not in line:
            names.append(m.group(1))
for line in open(f"{SPEC}/std_fac.txt"):            # the wide scan (standard test only)
    m = re.search(r"OUT=output/(p2wb18\S+)\.json", line)
    if m and not line.startswith("#"):
        names.append(m.group(1))
rows = []
for n in names:
    std = ALIAS.get(n.replace("strict", ""), n.replace("strict", ""))
    rec = f"output/published/{std}.json"
    if not os.path.exists(rec):
        rows.append(dict(name=n, missing=rec))
        continue
    t = load(rec)
    traj = [(int(s), float(w)) for s, w in t["stop_trajectory"] if math.isfinite(w)]
    nb = t.get("nbins_used") or {}
    target = sum(enull(int(round(b))) for b in nb.values()) / len(nb) if nb else float("nan")
    best = min(traj, key=lambda x: abs(x[1] - 1.0))
    alt = min(traj, key=lambda x: abs(x[1] - target))
    ws = sorted(w for _, w in traj)
    gaps = sorted(abs(w - 1) for _, w in traj)
    r = dict(name=n, record=rec, n_ckpt=len(traj), best_step=best[0], best_stop_old=best[1],
             recorded_best_step=t.get("best_step"), stop_min=ws[0], stop_max=ws[-1],
             second_best_gap=(gaps[1] - gaps[0]) if len(gaps) > 1 else None,
             null_target=target, alt_step=alt[0], alt_stop_old=alt[1], choice_changes=alt[0] != best[0])
    so = f"output/{std}.json"
    if os.path.exists(so):
        s = load(so)
        r.update(stop_pf=s.get("stop_width"), report_std=s.get("master"), T_rerun=s.get("temperature"))
    rows.append(r)
json.dump(rows, open(f"{OOS}/selection.json", "w"), indent=1)
nan = float("nan")
print(f"{'model':34s} ckpt  best stop_old [min,max]     target  alt  chg stop_pf report_std")
for r in rows:
    if "missing" in r:
        print(r["name"], "MISSING", r["missing"])
        continue
    print(f"{r['name']:34s} {r['n_ckpt']:4d} {r['best_step'] // 1000:4d}k {r['best_stop_old']:.3f} "
          f"[{r['stop_min']:.3f},{r['stop_max']:.3f}] {r['null_target']:.3f} {r['alt_step'] // 1000:4d}k "
          f"{'YES' if r['choice_changes'] else 'no ':3s} {(r.get('stop_pf') or nan):.3f}  {(r.get('report_std') or nan):.3f}")
ok = [r for r in rows if "missing" not in r]
ch = [r["name"] for r in ok if r["choice_changes"]]
print(f"\n{len(ok)} models; the choice changes with the null target in {len(ch)}: {ch}")
mm = [r for r in ok if r["best_step"] != r["recorded_best_step"]]
print(f"recorded best_step differs from argmin|stop-1| of the stored trajectory in {len(mm)}: {[r['name'] for r in mm]}")
d = [r["report_std"] - r["stop_pf"] for r in ok if r.get("stop_pf") and r.get("report_std")]
if d:
    print(f"report minus photon-free stop width of the chosen checkpoint: mean {sum(d) / len(d):+.3f} over {len(d)} "
          f"models, positive in {sum(x > 0 for x in d)}")
