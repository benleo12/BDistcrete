"""Add the G = 2 values and the notes string to results.json (fork C, lmx_runs/g3sec3/indep)."""
import json
G = "/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indep"
r = json.load(open(f"{G}/results.json"))
lc = json.load(open(f"{G}/largest_check.json"))
g = r["g3"]["groups"]; M = r["macros"]
g2 = dict(IndepMixFac="1.21", IndepHeldMixFac="1.13", IndepSpreadMixFac="1.18", IndepInnerMixFac="1.02", IndepUniNew="13.2",
          IndepUniInner="9.5", IndepNewSherpa="1.09", IndepNewHerwig="1.33", IndepSpreadMixFacSH="1.18")
for k, v in g2.items():
    M[k]["g2_value"] = v
r["largest_check"] = lc
r["control"] = dict(file="run/output/score_ctrl_G3X9s0_f320.json", master=1.1820219217908463, published_master=1.1820253708954356,
                    max_per_point_difference=3.7e-4, note="this folder's code on CPU against lmx_runs/pythia's own scoring on GPU "
                    "(cuda); same 72 points, same N_ref 1724760")
notes = (
    "G = 3 independent-point test (Sec. 3.4). 72 new points (48 Sherpa/Herwig of lmx_runs/fresh + 24 new Pythia 40500-40523, "
    "5 x 8e4 events each) and the 72 held-out points (original run + k1..k4 pooled), 2e5 report events per point, "
    "G3X9s0-2 factorized, strict, kappa 1, widths divided by B; G = 2 values in g2_value. "
    f"New {g['new']:.3f} (seed sd {g['seed_sd_new']:.3f}) vs held {g['held']:.3f}; spread held-out (56 points: 16+16 v3 and 24 "
    f"Pythia) {g['spread_all']:.3f} (Sherpa/Herwig only {g['spread_sh']:.3f}), inner (8+8) {g['inner']:.3f}. Per generator, "
    f"new / spread / inner: Sherpa {g['new_sherpa']:.2f}/{g['spread_sherpa']:.2f}/{g['inner_sherpa']:.2f}, Herwig "
    f"{g['new_herwig']:.2f}/{g['spread_herwig']:.2f}/{g['inner_herwig']:.2f}, Pythia {g['new_pythia']:.2f}/{g['spread_pythia']:.2f}/- "
    "(all Pythia held-out points are uniformly spread, so Pythia has no inner group; its new and held-out points close alike, "
    "the direct check that the gap is placement). Uniform weights: new 13.4, inner 10.0, all held 12.6, spread 13.3. "
    f"Selection events: {100*r['g3']['selection_fraction']['all']:.1f}% of the pooled held-out report events (exact, 9.1% for each "
    "generator; 20% of the report events come from the original run, half of whose events formed the stop half). "
    "Placement: new points within 0.1 of a face 88/83/88% (S/H/P), held-out 58/67/92%; Spearman of the event-shape excess "
    "against the distance from the box centre 0.39 (p 0.006), 0.34 (0.02), 0.32 (0.03). Largest residuals: 9 of the 10 "
    "largest are Herwig; the two largest (new 8918 2.55, held 8208 2.20) at shower couplings 0.82 and 0.91 of the range, "
    "driven by the event shapes; over all Herwig points the width rises with the shower coupling (Spearman 0.36, p 0.01); "
    "most others are baryon-count residuals near the cluster-model faces. Pythia shows no shower-coupling trend. "
    "Text: every claim of the G3CHECK paragraphs holds; 'about a tenth' stays (9.1%); '83%' stays; 'a third of their "
    "points in the inner part' becomes about a fifth (16 of 72) if Tab. accuracy is the G = 3 held-out set.")
r["notes"] = notes
json.dump(r, open(f"{G}/results.json", "w"), indent=1, default=float)
print(notes)
print({k: (v["value"], v.get("g2_value")) for k, v in M.items()})
