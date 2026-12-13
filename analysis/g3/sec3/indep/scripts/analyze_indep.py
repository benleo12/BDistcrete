"""Sec. 3.4 independent-point test at three generators (fork C, lmx_runs/g3sec3/indep, 2026-12-10).

Inputs: run/output/score_{indep,held}_G3X9s{0,1,2}.json and their per-point dumps ctrl_*.json (score.sbatch), the
test-set metas, the designs. Convention of the paper's Indep* macros (review_numbers.tex note): strict protocol,
2e5 report events per point, kappa = 1, each observable's width divided by B instead of B - 1 (w sqrt((B-1)/B)),
mean over the six observables, then over the points of a group, then over the three seeds. Uniform weights the same
way (they do not depend on the network). First reproduces the G = 2 macros from the published files with the same
code (method check), then the G = 3 numbers, the selection-event fraction of the pooled held-out set (exact), the
position analysis of lmx_runs/fresh/REPORT.md "Box-edge check" and the largest residuals.
    python analyze_indep.py   ->  results.json, analysis.md"""
import json, os, csv, itertools
import numpy as np
R = "/mnt/beegfs/bassi/reweighting"; L = f"{R}/lmx_runs"; G = f"{L}/g3sec3/indep"; W = f"{G}/run"
OBS = ["1_minus_thrust", "mult_total", "B_total", "rho_heavy", "nbaryon", "strange"]
SHAPES = ["1_minus_thrust", "mult_total", "B_total", "rho_heavy"]
rng = np.random.default_rng(7)
SEEDS_I = [int(x) for x in os.environ.get("INDEP_SEEDS", "0,1,2").split(",")]   # preliminary runs only; the results use all three
OUT = os.environ.get("INDEP_OUT", "results.json")
out = dict(macros={}, g2_method_check={}, g3={}, notes=[])

def corr_w(w, B): return w*np.sqrt((B - 1)/B)

# ---------------- G = 2 method check (published files, nbins_used as in the note) ----------------
def g2_points(fn, meta):
    d = json.load(open(fn)); key = {str(tuple(e["theta"])): e for e in meta["held"]}
    pts = {}
    for k, po in d["per_point"].items():
        e = key[k]; pts[e["rid"]] = np.mean([corr_w(po[o], d["nbins_used"][o]) for o in OBS])
    return pts
m_old = json.load(open(f"{R}/maxent_code/data_stagePURE17_v3_h400_nb/meta.json"))
m_new = json.load(open(f"{L}/fresh/data_stagePURE17_v3fresh_h400_nb/meta.json"))
hs_old = {e["rid"]: e["held_set"] for e in m_old["held"]}
gen2 = lambda e: "herwig" if e["theta"][16] == 1.0 else "sherpa"
g_old = {e["rid"]: gen2(e) for e in m_old["held"]}; g_new = {e["rid"]: gen2(e) for e in m_new["held"]}
old = [g2_points(f"{L}/maxent_code/output/p2v3fullstrict_MIX_fac_s{s}.json", m_old) for s in range(3)]
new = [g2_points(f"{L}/fresh/results/freshstrict_MIX_fac_s{s}.json", m_new) for s in range(3)]
def grp(pts, sel): return float(np.mean([np.mean([p[r] for r in p if sel(r)]) for p in pts]))
chk = dict(IndepMixFac=grp(new, lambda r: True), IndepHeldMixFac=grp(old, lambda r: True),
           IndepSpreadMixFac=grp(old, lambda r: hs_old[r] == "v3"), IndepInnerMixFac=grp(old, lambda r: hs_old[r] == "release"))
for g in ("sherpa", "herwig"):
    chk[f"new_{g}"] = grp(new, lambda r: g_new[r] == g); chk[f"inner_{g}"] = grp(old, lambda r: g_old[r] == g and hs_old[r] == "release")
    chk[f"spread_{g}"] = grp(old, lambda r: g_old[r] == g and hs_old[r] == "v3")
# uniform-weight check on the old held points: arch ctrl dump of the pooled strict test (MIXGEOV3S9)
a = json.load(open(f"{L}/arch/work/output/ctrl_diag_MIXGEOV3S9_strict.json"))
uni_old = {int(r): np.mean([corr_w(c["per_obs"][o]["width_uniform"], c["per_obs"][o]["nbins"]) for o in OBS]) for r, c in a["ctrl"].items()}
for g in ("sherpa", "herwig"):
    chk[f"uni_inner_{g}"] = float(np.mean([v for r, v in uni_old.items() if g_old[r] == g and hs_old[r] == "release"]))
chk["IndepUniInner"] = float(np.mean([chk["uni_inner_sherpa"], chk["uni_inner_herwig"]]))
chk["published"] = dict(IndepMixFac=1.21, IndepHeldMixFac=1.13, IndepSpreadMixFac=1.18, IndepInnerMixFac=1.02, IndepUniNew=13.2,
                        IndepUniInner=9.5, note="per generator S/H: inner 1.001/1.042, spread 1.080/1.280, new 1.088/1.334; "
                        "uniform inner 8.15/10.82, new 11.45/15.00")
out["g2_method_check"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in chk.items()}

# ---------------- G = 3 ----------------
def load_set(kind):
    meta = json.load(open(f"{W}/data_g3{'indep' if kind == 'indep' else 'held'}_h400_nb/meta.json"))
    E = {e["rid"]: e for e in meta["held"]}
    seeds = []
    for s in (SEEDS_I if kind == "indep" else range(3)):
        sc = json.load(open(f"{W}/output/score_{kind}_G3X9s{s}.json")); c = json.load(open(f"{W}/output/ctrl_{kind}_G3X9s{s}.json"))
        assert abs(sc["temperature"] - 1.0) < 1e-12 and sc["N_ref"] == 1724760, (kind, s)
        key = {str(tuple(E[int(r)]["theta"])): int(r) for r in c["report"]}
        for k, po in sc["per_point"].items():          # the dump is the scoring's own per-point widths
            r = key[k]; assert all(abs(po[o] - c["report"][str(r)][o]) < 1e-12 for o in OBS)
        pts = {}
        for r, rep in c["report"].items():
            cc = c["ctrl"][r]["per_obs"]
            pts[int(r)] = dict(w=float(np.mean([corr_w(rep[o], cc[o]["nbins"]) for o in OBS])),
                               u=float(np.mean([corr_w(cc[o]["width_uniform"], cc[o]["nbins"]) for o in OBS])),
                               e_sh=float(np.mean([rep[o]**2*(cc[o]["nbins"] - 1)/cc[o]["nbins"] - 1 for o in SHAPES])),
                               obs={o: corr_w(rep[o], cc[o]["nbins"]) for o in OBS}, n_report=c["n_report"][r],
                               neff=c["ctrl"][r]["N_eff"])
        seeds.append(pts)
    return E, seeds
EI, SI = load_set("indep"); EH, SH = load_set("held")
assert all(p["n_report"] == 200000 for s in SI + SH for p in s.values())
def mean3(S, sel, f="w"): return float(np.mean([np.mean([p[r][f] for r in p if sel(r)]) for p in S]))
def seedsd(S, sel, f="w"): return float(np.std([np.mean([p[r][f] for r in p if sel(r)]) for p in S]))
gI = {r: e["generator"] for r, e in EI.items()}; gH = {r: e["generator"] for r, e in EH.items()}; hsH = {r: e["held_set"] for r, e in EH.items()}
inner = lambda r: hsH[r] == "release"; spread_sh = lambda r: hsH[r] == "v3"; spread_all = lambda r: hsH[r] in ("v3", "pythia")
res = dict(new=mean3(SI, lambda r: True), held=mean3(SH, lambda r: True), inner=mean3(SH, inner),
           spread_all=mean3(SH, spread_all), spread_sh=mean3(SH, spread_sh),
           new_sh=mean3(SI, lambda r: gI[r] != "pythia"), held_sh=mean3(SH, lambda r: gH[r] != "pythia"),
           uni_new=mean3(SI, lambda r: True, "u"), uni_inner=mean3(SH, inner, "u"), uni_held=mean3(SH, lambda r: True, "u"),
           uni_spread_all=mean3(SH, spread_all, "u"), seed_sd_new=seedsd(SI, lambda r: True), seed_sd_held=seedsd(SH, lambda r: True))
for g in ("sherpa", "herwig", "pythia"):
    res[f"new_{g}"] = mean3(SI, lambda r: gI[r] == g); res[f"held_{g}"] = mean3(SH, lambda r: gH[r] == g)
    res[f"uni_new_{g}"] = mean3(SI, lambda r: gI[r] == g, "u"); res[f"uni_held_{g}"] = mean3(SH, lambda r: gH[r] == g, "u")
    res[f"spread_{g}"] = mean3(SH, lambda r: gH[r] == g and spread_all(r))
    if g != "pythia":
        res[f"inner_{g}"] = mean3(SH, lambda r: gH[r] == g and inner(r)); res[f"uni_inner_{g}"] = mean3(SH, lambda r: gH[r] == g and inner(r), "u")
    for o in OBS:
        res[f"new_{g}_{o}"] = float(np.mean([np.mean([p[r]["obs"][o] for r in p if gI[r] == g]) for p in SI]))
        res[f"held_{g}_{o}"] = float(np.mean([np.mean([p[r]["obs"][o] for r in p if gH[r] == g]) for p in SH]))
out["g3"]["groups"] = {k: round(v, 4) for k, v in res.items()}

# ---------------- selection events in the pooled held-out report halves (exact) ----------------
sel = {}
for r in EH:
    n = 400000; split = np.random.default_rng(1000 + r).permutation(n); rep = split[n//2:]
    stop0 = np.random.default_rng(1000 + r).permutation(80000)[:40000]          # the training's stop half (std run, 8e4)
    sel[r] = float(np.isin(rep, stop0).sum()/len(rep))
out["g3"]["selection_fraction"] = dict(all=round(float(np.mean(list(sel.values()))), 5),
    **{g: round(float(np.mean([v for r, v in sel.items() if gH[r] == g])), 5) for g in ("sherpa", "herwig", "pythia")},
    min=round(min(sel.values()), 5), max=round(max(sel.values()), 5),
    from_original_run=round(float(np.mean([np.mean(np.random.default_rng(1000 + r).permutation(400000)[200000:] < 80000) for r in EH])), 5),
    note="report half = second half of default_rng(1000+rid).permutation(4e5) (r2_ladder); stop half of training = first half of "
         "default_rng(1000+rid).permutation(8e4) on the original run (data_g3_nb, rows 0..8e4 of the pooled file)")

# ---------------- positions (unit box of each point's own generator) ----------------
mb = json.load(open(f"{W}/data_g3indep_h400_nb/meta.json"))
boxes = dict(sherpa=(0, mb["s_box"]), herwig=(8, mb["h_box"]), pythia=(16, mb["p_box"]))
axes = dict(sherpa=mb["s_axes"], herwig=mb["h_axes"], pythia=mb["p_axes"])
def unit(e):
    i0, b = boxes[e["generator"]]; lo, hi = np.array(b).T; return (np.array(e["theta"][i0:i0 + 8]) - lo)/(hi - lo)
pos = {}
for tag, E in (("new", EI), ("held", EH)):
    for r, e in E.items():
        u = unit(e); pos[(tag, r)] = dict(face=float(np.minimum(u, 1 - u).min()), centre=float(np.linalg.norm(u - 0.5)), u=u)
P = {}
for g in ("sherpa", "herwig", "pythia"):
    d = {}
    for tag, E, S in (("new", EI, SI), ("held", EH, SH)):
        rr = [r for r in E if E[r]["generator"] == g]
        d[tag] = dict(face_mean=float(np.mean([pos[(tag, r)]["face"] for r in rr])),
                      within_0p1=float(np.mean([pos[(tag, r)]["face"] < 0.1 for r in rr])),
                      centre_mean=float(np.mean([pos[(tag, r)]["centre"] for r in rr])))
    # excess against the distance from the centre (both sets, seeds averaged), Spearman
    xs, ys = [], []
    for tag, E, S in (("new", EI, SI), ("held", EH, SH)):
        for r in E:
            if E[r]["generator"] == g:
                xs.append(pos[(tag, r)]["centre"]); ys.append(np.mean([s[r]["e_sh"] for s in S]))
    rk = lambda v: np.argsort(np.argsort(v)); rho = float(np.corrcoef(rk(xs), rk(ys))[0, 1])
    perm = np.array([np.corrcoef(rk(xs), rk(rng.permutation(ys)))[0, 1] for _ in range(20000)])
    d["spearman_excess_vs_centre"] = dict(rho=rho, p_two_sided=float(np.mean(np.abs(perm) >= abs(rho))), n=len(xs))
    # new against the uniformly spread held-out points (v3 for S/H, all for Pythia): permutation of the shape width
    A = [np.sqrt(1 + np.mean([s[r]["e_sh"] for s in SH])) for r in EH if EH[r]["generator"] == g and spread_all(r)]
    B = [np.sqrt(1 + np.mean([s[r]["e_sh"] for s in SI])) for r in EI if EI[r]["generator"] == g]
    w = np.r_[A, B]; lab = np.r_[np.zeros(len(A), bool), np.ones(len(B), bool)]; d0 = w[lab].mean() - w[~lab].mean()
    ds = np.array([(lambda m: w[m].mean() - w[~m].mean())(rng.permutation(lab)) for _ in range(20000)])
    d["shape_width_new_vs_spread"] = dict(spread=float(w[~lab].mean()), new=float(w[lab].mean()), diff=float(d0),
                                          p_two_sided=float(np.mean(np.abs(ds) >= abs(d0))), n_spread=len(A), n_new=len(B))
    if g != "pythia":
        Rl = [np.sqrt(1 + np.mean([s[r]["e_sh"] for s in SH])) for r in EH if EH[r]["generator"] == g and inner(r)]
        d["shape_width_new_vs_spread"]["inner"] = float(np.mean(Rl))
    P[g] = d
out["g3"]["positions"] = P

# ---------------- largest residuals ----------------
rows = []
for tag, E, S in (("new", EI, SI), ("held", EH, SH)):
    for r, e in E.items():
        u = pos[(tag, r)]["u"]; g = e["generator"]
        rows.append(dict(set=tag, rid=r, generator=g, held_set=e.get("held_set"), width=float(np.mean([s[r]["w"] for s in S])),
                         uniform=float(np.mean([s[r]["u"] for s in S])), excess_shapes=float(np.mean([s[r]["e_sh"] for s in S])),
                         face=pos[(tag, r)]["face"], centre=pos[(tag, r)]["centre"],
                         shower_coupling_unit=float(u[0]), near_faces={axes[g][i]: round(float(u[i]), 3) for i in range(8) if min(u[i], 1 - u[i]) < 0.1},
                         worst_obs=max(OBS, key=lambda o: np.mean([s[r]["obs"][o] for s in S]))))
rows.sort(key=lambda x: -x["width"]); out["g3"]["largest"] = rows[:10]
out["g3"]["per_point"] = rows
top_share = {}
for g in ("sherpa", "herwig", "pythia"):
    for tag in ("new", "held"):
        ex = sorted([x["excess_shapes"] for x in rows if x["generator"] == g and x["set"] == tag], reverse=True)
        top_share[f"{tag}_{g}"] = round(float(sum(ex[:3])/sum(ex)), 3) if sum(ex) > 0 else None
out["g3"]["top3_share_of_excess"] = top_share

# ---------------- macros ----------------
f2 = lambda v: f"{v:.2f}"; f1 = lambda v: f"{v:.1f}"
src = ("lmx_runs/g3sec3/indep (analyze_indep.py): G3X9s0-2, strict protocol, 2e5 report events per point, kappa 1, widths "
       "divided by B, mean over the six observables, then the points, then the three seeds; ")
M = out["macros"]
M["IndepMixFac"] = dict(value=f2(res["new"]), source=src + "72 new points: 48 of lmx_runs/fresh + 24 Pythia 40500-40523 (run/data_g3indep_h400_nb)")
M["IndepHeldMixFac"] = dict(value=f2(res["held"]), source=src + "the 72 held-out points pooled with k1..k4 (run/data_g3held_h400_nb)")
M["IndepSpreadMixFac"] = dict(value=f2(res["spread_all"]), source=src + "the 56 uniformly spread held-out points: 16 + 16 v3 Sherpa/Herwig and all 24 Pythia")
M["IndepInnerMixFac"] = dict(value=f2(res["inner"]), source=src + "the 8 + 8 inner (release) Sherpa/Herwig held-out points; Pythia has none")
M["IndepUniNew"] = dict(value=f1(res["uni_new"]), source=src + "uniform weights, the 72 new points")
M["IndepUniInner"] = dict(value=f1(res["uni_inner"]), source=src + "uniform weights, the 16 inner held-out points")
for g, G_ in (("sherpa", "Sherpa"), ("herwig", "Herwig"), ("pythia", "Pythia")):
    M[f"IndepNew{G_}"] = dict(value=f2(res[f"new_{g}"]), source=src + f"new {g} points only")
    M[f"IndepHeld{G_}"] = dict(value=f2(res[f"held_{g}"]), source=src + f"held-out {g} points only")
M["IndepSpreadMixFacSH"] = dict(value=f2(res["spread_sh"]), source=src + "the 32 spread Sherpa/Herwig held-out points (the G = 2 definition)")
M["IndepHeldSelPercent"] = dict(value=f"{100*out['g3']['selection_fraction']['all']:.1f}", source=src + "percent of the pooled held-out report events that are stop-half (selection) events, exact")
json.dump(out, open(f"{G}/{OUT}", "w"), indent=1, default=float)
print(json.dumps(dict(g2_method_check=out["g2_method_check"], groups=out["g3"]["groups"], selection=out["g3"]["selection_fraction"],
                      positions=P, top3=top_share, macros={k: v["value"] for k, v in M.items()}), indent=1, default=float))
for x in rows[:10]: print(x["set"], x["rid"], x["generator"], x["held_set"], round(x["width"], 3), x["worst_obs"], round(x["face"], 3), x["near_faces"])
