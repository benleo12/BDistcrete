"""24 independent Pythia points for the three-generator mixture (fork C of the G = 3 Sec. 3 campaign, 2026-12-10).

As lmx_runs/fresh/scripts/make_design_fresh.py for Sherpa and Herwig: 24 points uniform over the Stage P box
(lmx_runs/pythia/designs/P_meta.json) from a scrambled Sobol sequence, the scramble chosen out of 400 to keep the
points farthest from every existing Pythia design row (the 360 training and 24 held-out points of stageP_design.csv)
and from each other. They play no role in any training, network selection or calibration.
Run ids 40500-40523 (no design, task file or data folder uses them); seed = id + k*10^6 (k = 0..4).
    python make_design_indep.py  ->  designs/indep_P.csv, designs/indep_summary.json"""
import os, csv, json, warnings
import numpy as np
from scipy.stats import qmc
from scipy.spatial.distance import cdist
R = "/mnt/beegfs/bassi/reweighting"; P = f"{R}/lmx_runs/pythia"; G = f"{R}/lmx_runs/g3sec3/indep"
meta = json.load(open(f"{P}/designs/P_meta.json"))
rows = list(csv.DictReader(open(f"{P}/designs/stageP_design.csv")))
ax = meta["axes"]; lo, hi = np.array(meta["box"]).T
old = np.array([[float(r[a]) for a in ax] for r in rows]); u_old = (old - lo)/(hi - lo)
role = np.array([r["role"] for r in rows])
assert u_old.min() > -1e-9 and u_old.max() < 1 + 1e-9
NHELD, NSCRAMBLE, ID0 = 24, 400, 40500
used = {int(r["run_id"]) for r in rows}
for d in ("data/data_p", "data/data_p_nb", "data/data_tunes"):
    for f in os.listdir(f"{P}/{d}"):
        for tok in f.replace(".", "_").split("_"):
            if tok.isdigit(): used.add(int(tok))
ids = list(range(ID0, ID0 + NHELD)); assert not (set(ids) & used), "a run id is already used"
best = None
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for s in range(NSCRAMBLE):
        u = qmc.Sobol(8, scramble=True, seed=990000 + 1000*ord("P") + s).random(NHELD)
        dmin = min(cdist(u, u_old).min(), cdist(u, u)[np.triu_indices(NHELD, 1)].min())
        if best is None or dmin > best[0]: best = (dmin, s, u)
dmin, s, u = best
edge = np.minimum(u, 1 - u).min(1); u_he = u_old[role == "held"]; u_tr = u_old[role == "train"]
edge_he = np.minimum(u_he, 1 - u_he).min(1)
c = lambda x: np.linalg.norm(x - 0.5, axis=1)
summ = dict(scramble=int(s), sobol_seed=990000 + 1000*ord("P") + s, n=NHELD, run_ids=[ids[0], ids[-1]],
            min_distance_to_existing=float(dmin),
            nearest_training_point=dict(new_median=float(np.median(cdist(u, u_tr).min(1))),
                                        held_median=float(np.median(cdist(u_he, u_tr).min(1)))),
            distance_to_nearest_face=dict(new_mean=float(edge.mean()), new_lt_0p1=int((edge < 0.1).sum()),
                                          held_mean=float(edge_he.mean()), held_lt_0p1=int((edge_he < 0.1).sum())),
            distance_from_centre=dict(new_mean=float(c(u).mean()), held_mean=float(c(u_he).mean())),
            note="unit-box coordinates over the Stage P box")
print(json.dumps(summ, indent=1))
with open(f"{G}/designs/indep_P.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["run_id", "role"] + ax)
    for i, x in zip(ids, lo + u*(hi - lo)): w.writerow([i, "held"] + [repr(round(float(v), 6)) for v in x])
json.dump(summ, open(f"{G}/designs/indep_summary.json", "w"), indent=1)
lines = [" ".join([str(i), str(k)] + [repr(round(float(v), 6)) for v in x] + ["80000"])
         for k in range(5) for i, x in zip(ids, lo + u*(hi - lo))]
open(f"{G}/tasks/gen.txt", "w").write("\n".join(lines) + "\n"); print(len(lines), "runs -> tasks/gen.txt")
