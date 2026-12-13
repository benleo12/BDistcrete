"""Where the largest residuals sit (G = 3 independent-point test): Spearman of the per-point width and of the event-shape
excess against the shower coupling (unit coordinate), per generator, new and held-out points together; per-observable
widths per group. Reads results.json (analyze_indep.py)."""
import json
import numpy as np
r = json.load(open("/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indep/results.json"))
rows = r["g3"]["per_point"]; g = r["g3"]["groups"]
rng = np.random.default_rng(11)
rk = lambda v: np.argsort(np.argsort(v))
def spear(x, y):
    rho = float(np.corrcoef(rk(x), rk(y))[0, 1])
    perm = np.array([np.corrcoef(rk(x), rk(rng.permutation(y)))[0, 1] for _ in range(20000)])
    return round(rho, 3), round(float(np.mean(np.abs(perm) >= abs(rho))), 4)
out = {}
for gen in ("sherpa", "herwig", "pythia"):
    R = [x for x in rows if x["generator"] == gen]
    s = np.array([x["shower_coupling_unit"] for x in R]); w = np.array([x["width"] for x in R]); e = np.array([x["excess_shapes"] for x in R])
    out[gen] = dict(n=len(R), width_vs_shower=spear(s, w), shapes_excess_vs_shower=spear(s, e),
                    top5=[(x["set"], x["rid"], round(x["width"], 3), x["worst_obs"], round(x["shower_coupling_unit"], 2)) for x in sorted(R, key=lambda x: -x["width"])[:5]],
                    top5_shapes=[(x["set"], x["rid"], round(x["excess_shapes"], 3), round(x["shower_coupling_unit"], 2)) for x in sorted(R, key=lambda x: -x["excess_shapes"])[:5]])
    print(gen, json.dumps(out[gen]))
OBS = ["1_minus_thrust", "mult_total", "B_total", "rho_heavy", "nbaryon", "strange"]
for gen in ("sherpa", "herwig", "pythia"):
    print(gen, "new ", {o: g[f"new_{gen}_{o}"] for o in OBS})
    print(gen, "held", {o: g[f"held_{gen}_{o}"] for o in OBS})
top10 = sorted(rows, key=lambda x: -x["width"])[:10]
print("top10 generators", [x["generator"] for x in top10], "worst obs", [x["worst_obs"] for x in top10])
print("top10 shower >= 0.8:", sum(x["shower_coupling_unit"] >= 0.8 for x in top10))
json.dump(out, open("/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indep/largest_check.json", "w"), indent=1)
