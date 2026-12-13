"""Control: G3X9s0 rescored on data_g3_f320_nb by this folder's code must equal lmx_runs/pythia's own scoring."""
import json
L = "/mnt/beegfs/bassi/reweighting/lmx_runs"
a = json.load(open(f"{L}/g3sec3/indep/run/output/score_ctrl_G3X9s0_f320.json"))
b = json.load(open(f"{L}/pythia/run/output/score_G3X9s0_strict.json"))
print("master", a.get("master"), b.get("master"), "N_ref", a.get("N_ref"), b.get("N_ref"), "T", a.get("temperature"), b.get("temperature"))
pa, pb = a["per_point"], b["per_point"]
print("points", len(pa), len(pb), "same keys", set(pa) == set(pb))
dmax = max(abs(pa[k][o] - pb[k][o]) for k in pa for o in pa[k] if isinstance(pa[k][o], (int, float)))
print("max per-point difference", dmax)
c = json.load(open(f"{L}/g3sec3/indep/run/output/ctrl_ctrl_G3X9s0_f320.json"))
print("dump keys", sorted(c), "n_report sample", list(c["n_report"].items())[:2])
r = next(iter(c["ctrl"])); print("ctrl keys", sorted(c["ctrl"][r]), sorted(c["ctrl"][r]["per_obs"]["mult_total"]))
