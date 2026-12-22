#!/usr/bin/env python3
"""Test sets at independent points for every stage of Table 1 (g3sec3/indepall), in the layout the scorers read
(r2_ladder.py with BEAM_PHOTONS=remove; single-generator stages read particles_full_<rid>.npz and
shapes_run_<rid>.csv by run id from the data folder).

  nbcheck   the whole chain on a published run: the paper's Stage C run 6950 generated again with its own seed
            (gen/k0, the last line of tasks/gen.txt) must give the particles of gen/data_abc_blind exactly and,
            through nb_fresh.photon_free (lmx_runs/fresh, rule v3), the photon-free shapes of
            gen/data_abc_blind_nb to rounding (1e-12; those were recomputed, rule v3 subtracts)
  pieces    the photon-free shapes (nb_fresh.photon_free) of every generated run gen/k<k> -> gen_nb/k<k>
  merge     per point, k = 0..4 in order -> merged_nb/{particles_full,shapes_run}_<rid> (4e5 events), checked
            array by array; Stage C's k = 0 is the paper's run (gen/data_abc_blind, gen/data_abc_blind_nb).
            RM_RAW=1 then deletes the per-k particle files of the new runs (the merged file holds them).
  sets      sets/abcind_h400_nb   every file of maxent_code/data_abc_h400_nb (the strict A-C set: the training
                                  runs, so the same reference) + the 36 merged independent points of A, B and C
                                  (their run ids differ from every training and held-out run);
            sets/abcblind_k0_nb   the same training files + the paper's k = 0 runs of the twelve Stage C points
                                  (the control: the closure scoring there must give the six scalar widths of
                                  output/valid_map_C_P2augfullfac0_report.json, Sec. 3.4 and Fig. 3);
            sets/pind_h400_nb     the 360 Stage P training runs as linked in pythia/data/data_p_f320_nb + the 24
                                  independent Pythia points 40500-40523 (g3sec3/indep/merged_nb, 4e5 events), with
                                  the published stageP_design.csv (r2_ladder normalizes by the min and max over all
                                  its rows, which the independent points would move: ptmin reaches 0.79961, above
                                  the design's 0.79830, inside the nominal box of P_meta.json); the scorer takes
                                  the 24 as held-out runs from P_HELD_CSV (ladder_pheld.py);
            sets/pheld_h400_nb    the same training runs + the 24 Pythia held-out points with all five runs
                                  (g3sec3/indep/merged_held_nb, 4e5 events), design file unchanged.
  Stages D and E (code E and F) use lmx_runs/fresh/data_stagePURE17_v3fresh_h400_nb with the fresh design files
  (checked here: same box and training list as the production design files).
Never writes outside lmx_runs/g3sec3/indepall. Idempotent. Writes summary_build_<mode>.json.
    OMP_NUM_THREADS=1 python build_ind.py NPROC [nbcheck | psets | all]   (psets: the Stage P sets and the D, E checks only)"""
import csv, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

R = '/mnt/beegfs/bassi/reweighting'; L = f'{R}/lmx_runs'; IA = f'{L}/g3sec3/indepall'
sys.path.insert(0, f'{L}/fresh/scripts')
import nb_fresh                                                        # noqa: E402
NPROC = int(sys.argv[1]) if len(sys.argv) > 1 else 40
NEV = 80000
ABC_H400 = os.path.realpath(f'{R}/maxent_code/data_abc_h400_nb')
P_F320 = os.path.realpath(f'{L}/pythia/run/data_p_f320_nb')
GI = f'{L}/g3sec3/indep'
FR = f'{L}/fresh'


def rows(p):
    return list(csv.DictReader(open(p)))


PTS = {s: [int(r['run_id']) for r in rows(f'{IA}/designs/indep_{s}.csv')] for s in 'ABC'}
KS = {rid: (range(5) if s in 'AB' else range(1, 5)) for s in 'ABC' for rid in PTS[s]}


def nrows(path):
    with open(path) as f:
        return sum(1 for _ in f) - 1


def src_of(rid, k):
    if rid in PTS['C'] and k == 0:
        return f'{R}/gen/data_abc_blind/particles_full_{rid}.npz', None, f'{R}/gen/data_abc_blind_nb/shapes_run_{rid}.csv'
    return (f'{IA}/gen/k{k}/particles_full_{rid}.npz', f'{IA}/gen/k{k}/shapes_run_{rid}.csv',
            f'{IA}/gen_nb/k{k}/shapes_run_{rid}.csv')


def piece(a):
    rid, k = a
    npz, src, out = src_of(rid, k)
    if os.path.exists(out) and nrows(out) == NEV and os.path.exists(f'{IA}/merged_nb/shapes_run_{rid}.csv'):
        return (rid, k, 'ok (merged)', None)
    if not (os.path.exists(npz) and os.path.exists(src)):
        return (rid, k, 'missing', None)
    n = len(np.load(npz)['mask'])
    if n != NEV or nrows(src) != NEV:
        return (rid, k, f'events {n}, csv rows {nrows(src)}', None)
    if os.path.exists(out) and nrows(out) == NEV:
        return (rid, k, 'ok (kept)', None)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    return (rid, k, 'ok', nb_fresh.photon_free(npz, src, out))


def merge(rid):
    npz_out, csv_out = f'{IA}/merged_nb/particles_full_{rid}.npz', f'{IA}/merged_nb/shapes_run_{rid}.csv'
    ok = f'{IA}/merged_nb/.ok_{rid}.json'
    if os.path.exists(ok) and os.path.exists(npz_out) and os.path.exists(csv_out):
        return rid, json.load(open(ok))
    srcs = [src_of(rid, k) for k in range(5)]
    zs = [np.load(s[0]) for s in srcs]
    keys = sorted(zs[0].files)
    arr = {}
    for key in keys:
        parts = []
        for z in zs:
            assert sorted(z.files) == keys, (rid, z.files)
            parts.append(z[key])
        if parts[0].ndim and parts[0].shape[0] == NEV:
            arr[key] = np.concatenate(parts, 0)
        else:
            assert all(np.array_equal(parts[0], q) for q in parts[1:]), f'{rid}: {key} differs between k runs'
            arr[key] = parts[0]
    assert arr['mask'].shape[0] == 5*NEV, rid
    csvs = [open(s[2]).read().splitlines() for s in srcs]
    assert all(c[0] == csvs[0][0] for c in csvs), f'{rid}: headers differ'
    assert all(len(c) == 1 + NEV for c in csvs), f'{rid}: csv lengths'
    body = [x for c in csvs for x in c[1:]]
    os.makedirs(f'{IA}/merged_nb', exist_ok=True)
    tmp = npz_out[:-4] + f'.tmp{os.getpid()}.npz'; np.savez_compressed(tmp, **arr); os.replace(tmp, npz_out)
    tmp = csv_out + f'.tmp{os.getpid()}'; open(tmp, 'w').write('\n'.join([csvs[0][0]] + body) + '\n')
    os.replace(tmp, csv_out)
    # check: the merged arrays equal the pieces, row block by row block
    z = np.load(npz_out)
    for k, zk in enumerate(zs):
        for key in keys:
            a = z[key]
            if a.ndim and a.shape[0] == 5*NEV:
                assert np.array_equal(a[k*NEV:(k+1)*NEV], zk[key]), (rid, k, key)
    assert nrows(csv_out) == 5*NEV
    info = dict(events=5*NEV, sources=[s[0] for s in srcs])
    json.dump(info, open(ok, 'w'))
    return rid, info


def link(target, name):
    target = os.path.realpath(target)
    assert os.path.exists(target), target
    if os.path.lexists(name):
        if os.path.islink(name) and os.readlink(name) == target:
            return
        os.remove(name)
    os.symlink(target, name)


def box(d, axes):
    return {a: (float(d[a].min()), float(d[a].max())) for a in axes}


if __name__ == '__main__':
    t0 = time.time(); summ = dict(started=time.strftime('%Y-%m-%dT%H:%M:%S'))
    MODE = sys.argv[2] if len(sys.argv) > 2 else "all"   # nbcheck | psets | all
    S = f'{IA}/sets'; os.makedirs(S, exist_ok=True)
    if MODE in ("all", "nbcheck"):
        # nbcheck
        os.makedirs(f'{IA}/check', exist_ok=True)
        g0 = f'{IA}/gen/k0'
        st = nb_fresh.photon_free(f'{g0}/particles_full_6950.npz', f'{g0}/shapes_run_6950.csv', f'{IA}/check/shapes_run_6950.csv')
        # The particles must be identical. The stored photon-free shapes were made by recomputing the observables,
        # nb_fresh subtracts the photons' share from the stored values (rule v3), so the two agree to rounding:
        # required here to 1e-12 in every column (found: at most 8e-16).
        ca = pd.read_csv(f'{IA}/check/shapes_run_6950.csv'); cb = pd.read_csv(f'{R}/gen/data_abc_blind_nb/shapes_run_6950.csv')
        same = open(f'{IA}/check/shapes_run_6950.csv', 'rb').read() == open(f'{R}/gen/data_abc_blind_nb/shapes_run_6950.csv', 'rb').read()
        assert list(ca.columns) == list(cb.columns) and ca.shape == cb.shape
        dmax = float(np.abs(ca.to_numpy(float) - cb.to_numpy(float)).max())
        ndiff = {c: int((ca[c] != cb[c]).sum()) for c in ca.columns if (ca[c] != cb[c]).any()}
        za, zb = np.load(f'{g0}/particles_full_6950.npz'), np.load(f'{R}/gen/data_abc_blind/particles_full_6950.npz')
        psame = sorted(za.files) == sorted(zb.files) and all(np.array_equal(za[k], zb[k]) for k in za.files)
        summ['nbcheck'] = dict(run=6950, particles_identical=bool(psame), photon_free_csv_identical_bytes=same,
                               photon_free_max_abs_diff=dmax, photon_free_rows_differing=ndiff, **st)
        print('nbcheck 6950: particles identical', psame, 'photon-free csv byte-identical', same,
              'largest difference', dmax, ndiff, flush=True)
        assert psame and dmax < 1e-12, 'the regenerated run 6950 does not reproduce gen/data_abc_blind(_nb)'
        if sys.argv[2:3] == ['nbcheck']:
            json.dump(summ, open(f'{IA}/summary_build_{MODE}.json', 'w'), indent=1); sys.exit(0)
    if MODE == "all":
        # pieces
        todo = [(rid, k) for rid in KS for k in KS[rid]]
        with Pool(NPROC) as p:
            res = p.map(piece, todo, chunksize=1)
        bad = [r for r in res if not r[2].startswith('ok')]
        summ['pieces'] = dict(n=len(res), bad=[list(map(str, r[:3])) for r in bad],
                              nb=[dict(rid=r[0], k=r[1], **r[3]) for r in res if r[3]])
        if bad:
            json.dump(summ, open(f'{IA}/summary_build_{MODE}.json', 'w'), indent=1)
            sys.exit(f'BUILD FAILED: {len(bad)} of {len(res)} runs missing or short, e.g. {bad[:3]}')
        print(f'photon-free csv of {len(res)} runs, {time.time() - t0:.0f} s', flush=True)
        with Pool(min(NPROC, 12)) as p:
            mres = dict(p.map(merge, list(KS), chunksize=1))
        print(f'merged {len(mres)} points, {time.time() - t0:.0f} s', flush=True)
        if os.environ.get('RM_RAW') == '1':
            nrm = 0
            for rid in KS:
                for k in KS[rid]:
                    f = f'{IA}/gen/k{k}/particles_full_{rid}.npz'
                    if os.path.exists(f):
                        os.remove(f); nrm += 1
            summ['removed_raw_npz'] = nrm
        # sets
        allind = [rid for s in 'ABC' for rid in PTS[s]]
        base = [f for f in os.listdir(ABC_H400) if f.startswith(('particles_full_', 'shapes_run_'))]
        for name, extra in (('abcind_h400_nb', 'merged'), ('abcblind_k0_nb', 'blind')):
            d = f'{S}/{name}'; os.makedirs(d, exist_ok=True)
            for f in base:
                link(f'{ABC_H400}/{f}', f'{d}/{f}')
            for rid in (allind if extra == 'merged' else PTS['C']):
                assert not os.path.lexists(f'{ABC_H400}/particles_full_{rid}.npz'), rid
                if extra == 'merged':
                    link(f'{IA}/merged_nb/particles_full_{rid}.npz', f'{d}/particles_full_{rid}.npz')
                    link(f'{IA}/merged_nb/shapes_run_{rid}.csv', f'{d}/shapes_run_{rid}.csv')
                else:
                    link(f'{R}/gen/data_abc_blind/particles_full_{rid}.npz', f'{d}/particles_full_{rid}.npz')
                    link(f'{R}/gen/data_abc_blind_nb/shapes_run_{rid}.csv', f'{d}/shapes_run_{rid}.csv')
            n = 5*NEV if extra == 'merged' else NEV
            for rid in (allind if extra == 'merged' else PTS['C']):
                assert nrows(f'{d}/shapes_run_{rid}.csv') == n and len(np.load(f'{d}/particles_full_{rid}.npz')['mask']) == n
                assert '_nb' in os.path.realpath(f'{d}/shapes_run_{rid}.csv')
            summ[name] = dict(files_from_abc_h400=len(base), added=len(allind if extra == 'merged' else PTS['C']), events=n)
        # the independent points against the A-C designs: not a training or held-out run, inside the box
        for s in 'ABC':
            des = pd.read_csv(f'{R}/gen/designs/stage{s}_design_aug.csv'); ind = pd.read_csv(f'{IA}/designs/indep_{s}.csv')
            ax = [c for c in des.columns if c not in ('run_id', 'role')]
            assert list(ind.columns) == ['run_id', 'role'] + ax
            assert not set(ind.run_id) & set(des.run_id)
            X = des[ax].to_numpy(); Y = ind[ax].to_numpy()
            assert (np.abs(Y[:, None, :] - X[None, :, :]).max(-1) > 0).all(), s
            tb = box(des[des.role == 'train'], ax)
            summ[f'indep_{s}'] = dict(n=len(ind), train_box=tb, indep_box=box(ind, ax),
                                      inside=bool(all(tb[a][0] <= ind[a].min() and ind[a].max() <= tb[a][1] for a in ax)))
    # Stage P
    pdes = pd.read_csv(f'{P_F320}/stageP_design.csv'); pind = pd.read_csv(f'{GI}/designs/indep_P.csv')
    pax = [c for c in pdes.columns if c not in ('run_id', 'role')]
    assert list(pind.columns) == ['run_id', 'role'] + pax and (pind.role == 'held').all()
    assert not set(pind.run_id) & set(pdes.run_id)
    train = [int(r) for r in pdes[pdes.role == 'train'].run_id]; held = [int(r) for r in pdes[pdes.role == 'held'].run_id]
    for name, hrids, hsrc in (('pind_h400_nb', list(pind.run_id), f'{GI}/merged_nb'),
                              ('pheld_h400_nb', held, f'{GI}/merged_held_nb')):
        d = f'{S}/{name}'; os.makedirs(d, exist_ok=True)
        for rid in train:
            for f in (f'particles_full_{rid}.npz', f'shapes_run_{rid}.csv'):
                link(f'{P_F320}/{f}', f'{d}/{f}')
        for rid in hrids:
            for f in (f'particles_full_{rid}.npz', f'shapes_run_{rid}.csv'):
                link(f'{hsrc}/{f}', f'{d}/{f}')
            assert nrows(f'{d}/shapes_run_{rid}.csv') == 5*NEV, rid
            assert '_nb' in os.path.realpath(f'{d}/shapes_run_{rid}.csv')
        dst = f'{d}/stageP_design.csv'
        if os.path.lexists(dst): os.remove(dst)
        open(dst, 'w').write(open(f'{P_F320}/stageP_design.csv').read())
        chk = pd.read_csv(dst)
        assert box(chk, pax) == box(pdes, pax), f'{name}: the box derived from the design file changed'
        assert sorted(chk[chk.role == 'train'].run_id) == sorted(train)
        if name == 'pheld_h400_nb':
            assert sorted(chk[chk.role == 'held'].run_id) == sorted(hrids)
        summ[name] = dict(train=len(train), held=len(hrids), events_per_held=5*NEV, box_unchanged=True,
                          held_from='stageP_design.csv' if name == 'pheld_h400_nb' else
                          'g3sec3/indep/designs/indep_P.csv through P_HELD_CSV (ladder_pheld.py)')
    tb = box(pdes[pdes.role == 'train'], pax)
    mbox = json.load(open(f'{L}/pythia/designs/P_meta.json'))['box']
    summ['indep_P'] = dict(n=len(pind), inside_nominal_box=bool(all(lo <= pind[a].min() and pind[a].max() <= hi
                                                                    for a, (lo, hi) in zip(pax, mbox))),
                           outside_design_minmax={a: [float(pind[a].min()), float(pind[a].max()), float(pdes[a].min()), float(pdes[a].max())]
                                                  for a in pax if pind[a].min() < pdes[a].min() or pind[a].max() > pdes[a].max()},
                           note='r2_ladder normalizes by the min and max over all design rows, so the independent points '
                                'are not added to the design file; score_p_ind.sh passes them as P_HELD_CSV (ladder_pheld.py)')
    assert summ['indep_P']['inside_nominal_box']
    # Stages D and E (code E, F): the fresh design files keep the production box and training list
    for g, prod in (('E', 'stageE_design_v3all.csv'), ('F', 'stageF_design_v3all.csv')):
        a = pd.read_csv(f'{L}/maxent_code/{prod}'); b = pd.read_csv(f'{FR}/designs/stage{g}_design_v3all_fresh.csv')
        ax = [c for c in a.columns if c not in ('run_id', 'role')]
        assert box(a, ax) == box(b, ax), g
        assert sorted(a[a.role == 'train'].run_id) == sorted(b[b.role == 'train'].run_id), g
        assert (b.role == 'held').sum() == 24 and not set(b[b.role == 'held'].run_id) & set(a.run_id), g
        summ[f'fresh_{g}'] = dict(box_unchanged=True, train=int((b.role == 'train').sum()), held=24)
    summ['seconds'] = round(time.time() - t0)
    json.dump(summ, open(f'{IA}/summary_build_{MODE}.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != 'pieces'}, indent=1))
    print('BUILD DONE', summ['seconds'], 's')
