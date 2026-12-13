"""g3sec3/dctr smoke data sets: smoke_g3_nb (2 Sherpa, 2 Herwig, 2 Pythia training runs, one held-out point of each)
from data_g3_nb, and smoke_p_nb (4 Pythia training runs, one held-out) from data_p_nb; files are links."""
import json, os
import pandas as pd
W = os.getcwd()
m = json.load(open("data_g3_nb/meta.json"))
def gen(t):
    return "P" if t[-1] == 1 else ("H" if t[-2] == 1 else "S")
tr = {"S": [], "H": [], "P": []}; hd = {"S": [], "H": [], "P": []}
for r in m["train"]: tr[gen(r["theta"])].append(r)
for r in m["held"]: hd[gen(r["theta"])].append(r)
sm = dict(m); sm["train"] = sum((tr[g][:2] for g in "SHP"), []); sm["held"] = [hd[g][0] for g in "SHP"]
sm["note"] = "g3sec3/dctr smoke subset of data_g3_nb"
os.makedirs("smoke_g3_nb", exist_ok=True)
json.dump(sm, open("smoke_g3_nb/meta.json", "w"))
src = os.path.realpath("data_g3_nb")
for r in sm["train"] + sm["held"]:
    rid = r["rid"]
    for f in (f"particles_full_{rid:04d}.npz", f"shapes_run_{rid:04d}.csv"):
        if not os.path.lexists(f"smoke_g3_nb/{f}"): os.symlink(f"{src}/{f}", f"smoke_g3_nb/{f}")
print("smoke_g3_nb:", [(r["rid"], gen(r["theta"])) for r in sm["train"]], [(r["rid"], gen(r["theta"])) for r in sm["held"]])
d = pd.read_csv("data_p_nb/stageP_design.csv")
sub = pd.concat([d[d.role == "train"].head(4), d[d.role == "held"].head(1)])
os.makedirs("smoke_p_nb", exist_ok=True); sub.to_csv("smoke_p_nb/stageP_design.csv", index=False)
srcp = os.path.realpath("data_p_nb")
for rid in sub.run_id:
    for f in (f"particles_full_{rid:04d}.npz", f"shapes_run_{rid:04d}.csv"):
        if not os.path.lexists(f"smoke_p_nb/{f}"): os.symlink(f"{srcp}/{f}", f"smoke_p_nb/{f}")
print("smoke_p_nb:", list(sub.run_id), list(sub.role))
