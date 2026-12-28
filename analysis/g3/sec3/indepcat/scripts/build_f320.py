#!/usr/bin/env python3
"""The independent points in Table 2's convention (g3sec3/indepall, Dec 23): runs k = 1..4 of every point, as the
strict sets (lmx_runs/oos/data/*_f320_nb, pythia data_p_f320_nb, data_g3_f320_nb) hold them for the held-out points.

  slice   every independent point's merged file (five runs, rows k = 0..4 in order) -> f320_nb/ rows 8e4..4e5 = runs
          k = 1..4 (3.2e5 events, k = 1..4 in order). A copy, because the scorers read one file per run id; scratch,
          deleted when the scores are in (this script makes it again). Sources: A, B, C indepall/merged_nb (36),
          D, E lmx_runs/fresh/merged (48, through data_stagePURE17_v3fresh_h400_nb), P g3sec3/indep/merged_nb (24).
          Checks: every array with one row per event is the source's rows 8e4..4e5; the csv lines are the source's
          lines 8e4+1..; for A to C each run's rows equal the per-run photon-free csv gen_nb/k<k> of its generation.
  sets    links only:
          sets/abcind_f320_nb  every file of oos/data/abc_f320_nb (Table 2's strict A-C set) + the 36 A-C points
          sets/v3ind_f320_nb   every file of oos/data/v3_f320_nb (Table 2's strict D, E set) + the 48 D, E points
                               (scored with lmx_runs/fresh's design files, whose held-out rows are these points)
          sets/pind_f320_nb    the 360 Stage P training runs of data_p_f320_nb + the 24 P points, stageP_design.csv
                               as published (the points enter through P_HELD_CSV, ladder_pheld.py)
          run_g3/data_g3indep_f320_nb  the 1080 training runs of data_g3_f320_nb (same meta train list, so the same
                               reference) + the 72 points, meta.json as g3sec3/indep/scripts/build_indep.py writes it,
                               with n_held_events 3.2e5
Never writes outside lmx_runs/g3sec3/indepall. Idempotent. Writes summary_f320.json.
    OMP_NUM_THREADS=1 python build_f320.py NPROC [slice | sets | all]"""
import csv, hashlib, json, os, sys, time
from multiprocessing import Pool
import numpy as np

R = '/mnt/beegfs/bassi/reweighting'; L = f'{R}/lmx_runs'; IA = f'{L}/g3sec3/indepall'; GI = f'{L}/g3sec3/indep'
FR = f'{L}/fresh'; FRESH = f'{FR}/data_stagePURE17_v3fresh_h400_nb'
ABC_F320 = f'{L}/oos/data/abc_f320_nb'; V3_F320 = f'{L}/oos/data/v3_f320_nb'
P_F320 = os.path.realpath(f'{L}/pythia/run/data_p_f320_nb'); G3_F320 = f'{L}/pythia/run/data_g3_f320_nb'
IC = f'{L}/g3sec3/indepcat'; OUT = f'{IC}/f320_nb'
N0 = 80000
NPROC = int(sys.argv[1]) if len(sys.argv) > 1 else 16
MODE = sys.argv[2] if len(sys.argv) > 2 else 'all'
rows = lambda p: list(csv.DictReader(open(p)))
PTS = {s: [int(r['run_id']) for r in rows(f'{IA}/designs/indep_{s}.csv')] for s in 'ABC'}
FMETA = json.load(open(f'{FRESH}/meta.json'))
PTS['D'] = [e['rid'] for e in FMETA['held'] if e['theta'][16] == 0.0]
PTS['E'] = [e['rid'] for e in FMETA['held'] if e['theta'][16] == 1.0]
PROWS = rows(f'{GI}/designs/indep_P.csv'); PTS['P'] = [int(r['run_id']) for r in PROWS]
SRC = {**{r: f'{IA}/merged_nb' for s in 'ABC' for r in PTS[s]}, **{r: FRESH for s in 'DE' for r in PTS[s]},
       **{r: f'{GI}/merged_nb' for r in PTS['P']}}
pf = lambda r: f'particles_full_{r:04d}.npz'
cf = lambda r: f'shapes_run_{r:04d}.csv'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def link(src, dst):
    real = os.path.realpath(src)
    assert os.path.exists(real), f'missing {src}'
    if os.path.lexists(dst):
        if os.path.realpath(dst) == real:
            return
        os.remove(dst)
    os.symlink(real, dst)


def slice_one(rid):
    ok = f'{OUT}/.ok_{rid}.json'
    if os.path.exists(ok) and os.path.exists(f'{OUT}/{pf(rid)}') and os.path.exists(f'{OUT}/{cf(rid)}'):
        return rid, json.load(open(ok))
    s = SRC[rid]
    L_ = open(f'{s}/{cf(rid)}').read().splitlines()
    assert len(L_) == 1 + 5*N0, (rid, len(L_))
    body = L_[1 + N0:]
    if rid in SRC and SRC[rid] == f'{IA}/merged_nb':          # A to C: each run against its own photon-free csv
        for k in range(1, 5):
            g = open(f'{IA}/gen_nb/k{k}/{cf(rid)}').read().splitlines()
            assert g[0] == L_[0] and g[1:] == body[(k - 1)*N0:k*N0], (rid, k)
    tmp = f'{OUT}/{cf(rid)}.tmp'
    open(tmp, 'w').write('\n'.join([L_[0]] + body) + '\n')
    os.replace(tmp, f'{OUT}/{cf(rid)}')
    z = np.load(f'{s}/{pf(rid)}')
    arr = {k: (z[k][N0:] if z[k].ndim and z[k].shape[0] == 5*N0 else z[k]) for k in z.files}
    assert arr['mask'].shape[0] == 4*N0
    tmp = f'{OUT}/{pf(rid)[:-4]}.tmp.npz'
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, f'{OUT}/{pf(rid)}')
    y = np.load(f'{OUT}/{pf(rid)}')
    assert sorted(y.files) == sorted(z.files)
    for k in z.files:
        assert np.array_equal(y[k], arr[k]), (rid, k)
    assert open(f'{OUT}/{cf(rid)}').read().splitlines()[1:] == body
    res = dict(events=4*N0, source=os.path.realpath(f'{s}/{pf(rid)}'), rows='8e4..4e5 = runs k1..k4',
               shapes_sha256=sha(f'{OUT}/{cf(rid)}'), particles_sha256=sha(f'{OUT}/{pf(rid)}'))
    json.dump(res, open(ok + '.tmp', 'w')); os.replace(ok + '.tmp', ok)
    return rid, res


def nrows(p):
    return sum(1 for _ in open(p)) - 1


summ = dict(points={s: len(v) for s, v in PTS.items()})
t0 = time.time()
if MODE in ('slice', 'all'):
    os.makedirs(OUT, exist_ok=True)
    allp = [r for s in 'ABCDEP' for r in PTS[s]]
    assert len(allp) == len(set(allp)) == 108
    with Pool(NPROC) as p:
        res = dict(p.map(slice_one, allp, chunksize=1))
    summ['slice'] = dict(n=len(res), seconds=round(time.time() - t0))
    print(f'sliced {len(res)} points, {time.time() - t0:.0f} s', flush=True)
if MODE in ('sets', 'all'):
    S = f'{IC}/sets'
    for name, base, extra in (('abcind_f320_nb', ABC_F320, [r for s in 'ABC' for r in PTS[s]]),
                              ('v3ind_f320_nb', V3_F320, PTS['D'] + PTS['E'])):
        d = f'{S}/{name}'; os.makedirs(d, exist_ok=True)
        files = [f for f in os.listdir(base) if not f.startswith('.')]
        for f in files:
            link(f'{base}/{f}', f'{d}/{f}')
        for r in extra:
            assert not os.path.lexists(f'{base}/{pf(r)}'), r
            link(f'{OUT}/{pf(r)}', f'{d}/{pf(r)}'); link(f'{OUT}/{cf(r)}', f'{d}/{cf(r)}')
            assert nrows(f'{d}/{cf(r)}') == 4*N0
        summ[name] = dict(base=base, base_files=len(files), added=len(extra), events=4*N0)
    # Stage P
    import pandas as pd
    pdes = pd.read_csv(f'{P_F320}/stageP_design.csv')
    train = [int(r) for r in pdes[pdes.role == 'train'].run_id]
    d = f'{S}/pind_f320_nb'; os.makedirs(d, exist_ok=True)
    for r in train:
        link(f'{P_F320}/{pf(r)}', f'{d}/{pf(r)}'); link(f'{P_F320}/{cf(r)}', f'{d}/{cf(r)}')
    for r in PTS['P']:
        link(f'{OUT}/{pf(r)}', f'{d}/{pf(r)}'); link(f'{OUT}/{cf(r)}', f'{d}/{cf(r)}')
    dst = f'{d}/stageP_design.csv'
    if os.path.lexists(dst):
        os.remove(dst)
    open(dst, 'w').write(open(f'{P_F320}/stageP_design.csv').read())
    summ['pind_f320_nb'] = dict(train=len(train), held_from='g3sec3/indep/designs/indep_P.csv (P_HELD_CSV)', events=4*N0)
    # the mixture: build_indep.build_set with the k = 1..4 files
    base = json.load(open(f'{G3_F320}/meta.json'))
    d = f'{IC}/sets/data_g3indep_f320_nb'; os.makedirs(d, exist_ok=True)
    for e in base['train']:
        link(f'{G3_F320}/{pf(e["rid"])}', f'{d}/{pf(e["rid"])}'); link(f'{G3_F320}/{cf(e["rid"])}', f'{d}/{cf(e["rid"])}')
    assert FMETA['ntheta'] == 17 and FMETA['s_box'] == base['s_box'] and FMETA['h_box'] == base['h_box']
    c = lambda b: [(lo + hi)/2 for lo, hi in b]
    pmeta = json.load(open(f'{L}/pythia/designs/P_meta.json'))
    assert np.allclose(np.array(pmeta['box'], float), np.array(base['p_box'], float), rtol=0, atol=1e-12)
    held = []
    for e in FMETA['held']:
        t = list(e['theta']); f = t[16]; assert f in (0.0, 1.0)
        held.append(dict(rid=e['rid'], theta=t[:16] + c(base['p_box']) + [f, 0.0],
                         generator='herwig' if f == 1.0 else 'sherpa', held_set='fresh'))
    for r in PROWS:
        held.append(dict(rid=int(r['run_id']), theta=c(base['s_box']) + c(base['h_box']) + [float(r[a]) for a in pmeta['axes']] + [0.0, 1.0],
                         generator='pythia', held_set='fresh'))
    # the same thetas as the scoring at five runs (g3sec3/indep/run/data_g3indep_h400_nb)
    old = {e['rid']: e['theta'] for e in json.load(open(f'{GI}/run/data_g3indep_h400_nb/meta.json'))['held']}
    assert sorted(old) == sorted(e['rid'] for e in held)
    assert all(np.allclose(old[e['rid']], e['theta'], rtol=0, atol=1e-12) for e in held), 'thetas differ from g3sec3/indep'
    for e in held:
        link(f'{OUT}/{pf(e["rid"])}', f'{d}/{pf(e["rid"])}'); link(f'{OUT}/{cf(e["rid"])}', f'{d}/{cf(e["rid"])}')
        assert nrows(f'{d}/{cf(e["rid"])}') == 4*N0
    meta = dict(base)
    meta.update(held=held, n_held_events=4*N0,
                note=('lmx_runs/g3sec3/indepall/scripts/build_f320.py: training runs as data_g3_f320_nb; held-out = the 72 '
                      'independent points (48 of lmx_runs/fresh, 24 Pythia 40500-40523), runs k = 1..4 (3.2e5 events)'))
    json.dump(meta, open(f'{d}/meta.json.tmp', 'w')); os.replace(f'{d}/meta.json.tmp', f'{d}/meta.json')
    summ['data_g3indep_f320_nb'] = dict(train=len(meta['train']), held={g: sum(e['generator'] == g for e in held)
                                                                        for g in ('sherpa', 'herwig', 'pythia')}, events=4*N0)
summ['seconds'] = round(time.time() - t0)
json.dump(summ, open(f'{IC}/summary_f320_{MODE}.json', 'w'), indent=1)
print(json.dumps(summ, indent=1))
print('F320 BUILD DONE')
