"""Photon-free path check of the two test sets (score_obs.check_csv under BEAM_PHOTONS=remove), run in run/."""
import json, sys
sys.path.insert(0, ".")
import score_obs as so
for d in ("data_g3indep_h400_nb", "data_g3held_h400_nb"):
    m = json.load(open(d + "/meta.json"))
    rids = [e["rid"] for e in m["held"]] + [e if isinstance(e, int) else e["rid"] for e in m["train"]]
    for r in rids:
        so.check_csv("%s/shapes_run_%d.csv" % (d, r))
        so.need("%s/particles_full_%d.npz" % (d, r))
    print(d, len(rids), "runs pass check_csv and need")
