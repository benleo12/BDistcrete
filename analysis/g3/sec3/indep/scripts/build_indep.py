"""Test sets of the three-generator mixture at independent points (fork C, lmx_runs/g3sec3/indep, 2026-12-10).

  merge_new    the 24 new Pythia points 40500-40523: k0..k4 (gen/k<k>, gen_nb/k<k>) -> merged/ (4e5 events,
               rows k0..k4 in order, checked array by array); RM_RAW=1 then deletes the per-k files of a point
  merge_held   the 24 Pythia held-out points 40400-40423: lmx_runs/pythia data_p (+_nb) k0 and data_p_ext k1..k4
               -> merged_held/ (4e5 events), the Pythia part of the pooled strict set (as data_stagePURE17_v3_h400_nb)
  sets         run/data_g3indep_h400_nb: the 1080 training runs linked exactly as lmx_runs/pythia/run/data_g3_f320_nb
               (same meta train list, so the same reference), held-out = the 48 fresh Sherpa/Herwig points of
               lmx_runs/fresh (data_stagePURE17_v3fresh_h400_nb, 4e5 events) + the 24 new Pythia points (merged/);
               run/data_g3held_h400_nb: the same training runs, held-out = the 48 Sherpa/Herwig held-out points of
               maxent_code/data_stagePURE17_v3_h400_nb (run + k1..k4) + the 24 Pythia held-out points (merged_held/).
               Thetas as make_dataset_g3.py: other generators' blocks at their box centres, (x_H, x_P) pure.
Never writes outside lmx_runs/g3sec3/indep.
    python build_indep.py merge_new | merge_held | sets | all"""
import csv, hashlib, json, os, sys
from multiprocessing import Pool
import numpy as np
R = "/mnt/beegfs/bassi/reweighting"; P = f"{R}/lmx_runs/pythia"; G = f"{R}/lmx_runs/g3sec3/indep"
FRESH = f"{R}/lmx_runs/fresh/data_stagePURE17_v3fresh_h400_nb"; SH_H400 = f"{R}/maxent_code/data_stagePURE17_v3_h400_nb"
BASE = f"{P}/run/data_g3_f320_nb"
N0, K = 80000, 5
NEWROWS = list(csv.DictReader(open(f"{G}/designs/indep_P.csv")))
NEW = [int(r["run_id"]) for r in NEWROWS]
pmeta = json.load(open(f"{P}/designs/P_meta.json"))
NEWTH = {int(r["run_id"]): [float(r[a]) for a in pmeta["axes"]] for r in NEWROWS}
PDES = list(csv.DictReader(open(f"{P}/designs/stageP_design.csv")))
PHELD = [int(r["run_id"]) for r in PDES if r["role"] == "held"]
PTH = {int(r["run_id"]): [float(r[a]) for a in pmeta["axes"]] for r in PDES}


def pf(r): return f"particles_full_{r:04d}.npz"
def cf(r): return f"shapes_run_{r:04d}.csv"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def link(src, dst):
    real = os.path.realpath(src)
    assert os.path.exists(real), f"missing {src}"
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(real, dst)


def merge(rid, src_npz, src_csv, dst):
    ok = f"{dst}/.ok_{rid}.json"
    if os.path.exists(ok) and os.path.exists(f"{dst}/{pf(rid)}") and os.path.exists(f"{dst}/{cf(rid)}"):
        return rid, json.load(open(ok))
    head, body = None, []
    for s in src_csv:
        L = open(s).read().splitlines()
        assert head is None or L[0] == head, (rid, s)
        head = L[0]
        assert len(L) == 1 + N0, (rid, s, len(L))
        body += L[1:]
    tmp = f"{dst}/{cf(rid)}.tmp"
    open(tmp, "w").write("\n".join([head] + body) + "\n")
    os.replace(tmp, f"{dst}/{cf(rid)}")
    zs = [np.load(s) for s in src_npz]
    keys = sorted(zs[0].files)
    arr = {}
    for key in keys:
        parts = []
        for z in zs:
            assert sorted(z.files) == keys, (rid, z.files)
            parts.append(z[key])
        if parts[0].ndim and parts[0].shape[0] == N0:
            arr[key] = np.concatenate(parts, 0)
        else:
            assert all(np.array_equal(parts[0], q) for q in parts[1:]), f"{rid}: {key} differs between k runs"
            arr[key] = parts[0]
    assert arr["mask"].shape[0] == K*N0
    tmp = f"{dst}/{pf(rid)[:-4]}.tmp.npz"
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, f"{dst}/{pf(rid)}")
    z = np.load(f"{dst}/{pf(rid)}")
    for key in keys:
        if zs[0][key].ndim and zs[0][key].shape[0] == N0:
            for k in range(K):
                assert np.array_equal(z[key][k*N0:(k + 1)*N0], zs[k][key]), f"{rid}: {key} k{k}"
    assert open(f"{dst}/{cf(rid)}").read().splitlines()[1:] == body
    res = dict(events=K*N0, sources=src_npz + src_csv, shapes_sha256=sha(f"{dst}/{cf(rid)}"),
               particles_sha256=sha(f"{dst}/{pf(rid)}"))
    json.dump(res, open(ok + ".tmp", "w"))
    os.replace(ok + ".tmp", ok)
    return rid, res


def merge_new_one(rid):
    out = merge(rid, [f"{G}/gen/k{k}/{pf(rid)}" for k in range(K)],
                [f"{G}/gen_nb/k{k}/{cf(rid)}" for k in range(K)], f"{G}/merged_nb")
    if os.environ.get("RM_RAW") == "1":
        for k in range(K):
            for f in (f"{G}/gen/k{k}/{pf(rid)}", f"{G}/gen_nb/k{k}/{cf(rid)}", f"{G}/gen_nb/k{k}/{pf(rid)}"):
                if os.path.lexists(f):
                    os.remove(f)
    return out


def merge_held_one(rid):
    npz = [f"{P}/data/data_p/{pf(rid)}"] + [f"{P}/data/data_p_ext/k{k}/{pf(rid)}" for k in range(1, K)]
    cs = [f"{P}/data/data_p_nb/{cf(rid)}"] + [f"{P}/data/data_p_ext_nb/k{k}/{cf(rid)}" for k in range(1, K)]
    return merge(rid, npz, cs, f"{G}/merged_held_nb")


def run_merge(fn, rids, dst):
    os.makedirs(dst, exist_ok=True)
    with Pool(int(os.environ.get("NWORK", "8"))) as pool:
        res = dict(pool.map(fn, rids, chunksize=1))
    json.dump({str(k): v for k, v in res.items()}, open(f"{dst}/BUILD_CHECK.json", "w"), indent=1)
    print(f"{dst}: {len(res)} points merged ({K*N0} events each)", flush=True)


def build_set(name, sh_src, p_rids, p_dir, p_label, pth):
    base = json.load(open(f"{BASE}/meta.json"))
    dst = f"{G}/run/{name}"
    os.makedirs(dst, exist_ok=True)
    for e in base["train"]:
        for f in (pf(e["rid"]), cf(e["rid"])):
            link(f"{BASE}/{f}", f"{dst}/{f}")
    m2 = json.load(open(f"{sh_src}/meta.json"))
    assert m2["ntheta"] == 17 and m2["n_held_events"] == K*N0
    assert m2["s_box"] == base["s_box"] and m2["h_box"] == base["h_box"]
    p_c = [(lo + hi)/2 for lo, hi in base["p_box"]]
    s_c = [(lo + hi)/2 for lo, hi in base["s_box"]]
    h_c = [(lo + hi)/2 for lo, hi in base["h_box"]]
    held = []
    for e in m2["held"]:
        t = list(e["theta"])
        f = t[16]
        assert f in (0.0, 1.0)
        held.append(dict(rid=e["rid"], theta=t[:16] + p_c + [f, 0.0], generator="herwig" if f == 1.0 else "sherpa",
                         held_set=e.get("held_set", "?")))
        for fl in (pf(e["rid"]), cf(e["rid"])):
            link(f"{sh_src}/{fl}", f"{dst}/{fl}")
    for rid in p_rids:
        held.append(dict(rid=rid, theta=s_c + h_c + pth[rid] + [0.0, 1.0], generator="pythia", held_set=p_label))
        for fl in (pf(rid), cf(rid)):
            link(f"{p_dir}/{fl}", f"{dst}/{fl}")
    for e in held:
        n = np.load(f"{dst}/{pf(e['rid'])}")["mask"].shape[0]
        c = sum(1 for _ in open(f"{dst}/{cf(e['rid'])}")) - 1
        assert n == K*N0 and c == K*N0, (name, e["rid"], n, c)
    if p_label == "pythia":          # the pooled held-out set: the same points and thetas as data_g3_f320_nb
        bt = {e["rid"]: e["theta"] for e in base["held"]}
        assert sorted(bt) == sorted(e["rid"] for e in held)
        assert all(np.allclose(bt[e["rid"]], e["theta"], rtol=0, atol=1e-12) for e in held), "thetas differ"
    meta = dict(base)
    meta.update(held=held, n_held_events=K*N0,
                note=(f"lmx_runs/g3sec3/indep/scripts/build_indep.py: training runs as {BASE}; held-out = {sh_src} "
                      f"(Sherpa/Herwig, {K*N0} events, rows k0..k4) + Pythia {p_dir} ({p_label}, {K*N0} events, rows k0..k4)"))
    json.dump(meta, open(f"{dst}/meta.json.tmp", "w"))
    os.replace(f"{dst}/meta.json.tmp", f"{dst}/meta.json")
    ng = {g: sum(e["generator"] == g for e in held) for g in ("sherpa", "herwig", "pythia")}
    print(f"{dst}: {len(meta['train'])} training runs, held {ng} at {K*N0} events", flush=True)
    return dst, held


if __name__ == "__main__":
    w = sys.argv[1]
    if w in ("merge_new", "all"):
        run_merge(merge_new_one, NEW, f"{G}/merged_nb")
    if w in ("merge_held", "all"):
        run_merge(merge_held_one, PHELD, f"{G}/merged_held_nb")
    if w in ("sets", "all"):
        a, ha = build_set("data_g3indep_h400_nb", FRESH, NEW, f"{G}/merged_nb", "fresh", NEWTH)
        b, hb = build_set("data_g3held_h400_nb", SH_H400, PHELD, f"{G}/merged_held_nb", "pythia", PTH)
        gl = lambda h, g: [e["rid"] for e in h if e["generator"] == g]
        ready = dict(
            written="lmx_runs/g3sec3/indep/scripts/build_indep.py sets",
            indep_h400=dict(path=a, n_points=len(ha), n_events_per_point=K*N0, scorer_report_half=K*N0//2,
                            rids={g: gl(ha, g) for g in ("sherpa", "herwig", "pythia")},
                            note=("the 72 independent points (48 of lmx_runs/fresh + 24 new Pythia 40500-40523), each five "
                                  "runs of 8e4 events (rows k0..k4), photon-free shapes, Pythia parton tau stored; the 1080 "
                                  "training runs linked as data_g3_f320_nb (same meta train list, so the same reference); "
                                  "meta.json in the G = 3 format (theta 26, generator, held_set). Coverage as nconv_fresh.py: "
                                  "all 4e5 events per point; closure (stage_mixture.py, DM_DATA): the scorer reports on a "
                                  "random half (2e5)")),
            held_h400=dict(path=b, n_points=len(hb), n_events_per_point=K*N0,
                           note="the 72 held-out points of the G3 networks, original run + k1..k4 pooled (as "
                                "data_stagePURE17_v3_h400_nb); about a tenth of the reported events are selection events"),
            pythia_merged_new=f"{G}/merged_nb", pythia_design=f"{G}/designs/indep_P.csv")
        json.dump(ready, open(f"{G}/READY_indep.json.tmp", "w"), indent=1)
        os.replace(f"{G}/READY_indep.json.tmp", f"{G}/READY_indep.json")
        print("READY_indep.json written")
