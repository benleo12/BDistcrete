"""Data folders of the Pythia workstream (lmx_runs/pythia), photon-free observables (_nb, BEAM_PHOTONS=remove).

  data/data_p_nb          stage P (Pythia alone): the production folder plus stageP_design.csv
  data/data_p_f320_nb     stage P, fresh-only strict test: training runs linked, each of the 24 held-out runs
                          holds only its four additional runs k1..k4 (320k events, rows k1..k4 in order)
  run/data_g3_nb          three-generator mixture, standard test: the 768 Sherpa/Herwig runs of
                          maxent_code/data_stagePURE17_v3_nb (the MIXGEOV3S9 training set) plus the 384 Pythia runs
  run/data_g3_f320_nb     the same, fresh-only strict test: Sherpa/Herwig as lmx_runs/oos/data/v3_f320_nb,
                          Pythia held-out runs from data/data_p_f320_nb

theta of the mixture = (theta_S [8], theta_H [8], theta_P [8], x_H, x_P), 26 numbers. A run of one generator
carries the other generators' blocks at their box centres and (x_H, x_P) = (0, 0) Sherpa, (1, 0) Herwig,
(0, 1) Pythia, so every run is pure and the multiplicative head reduces to that generator alone.
Every link points at the real file (realpath), so score_obs.check_csv sees a photon-free (_nb) folder.
Never writes into a folder outside lmx_runs/pythia.
    python make_dataset_g3.py p | p_f320 | g3 | g3_f320 | all     (NWORK workers for the merges)
"""
import csv, hashlib, json, os, sys
from multiprocessing import Pool
import numpy as np

R = '/mnt/beegfs/bassi/reweighting'
P = f'{R}/lmx_runs/pythia'
SH_STD = f'{R}/maxent_code/data_stagePURE17_v3_nb'
SH_F320 = f'{R}/lmx_runs/oos/data/v3_f320_nb'
N0, K = 80000, 4
pmeta = json.load(open(f'{P}/designs/P_meta.json'))
design = list(csv.DictReader(open(f'{P}/designs/stageP_design.csv')))
P_AX = pmeta['axes']
PTRAIN = [int(r['run_id']) for r in design if r['role'] == 'train']
PHELD = [int(r['run_id']) for r in design if r['role'] == 'held']
PTHETA = {int(r['run_id']): [float(r[a]) for a in P_AX] for r in design}
assert len(PTRAIN) == pmeta['ntrain'] and len(PHELD) == pmeta['nheld']


def pf(rid): return f'particles_full_{rid:04d}.npz'
def cf(rid): return f'shapes_run_{rid:04d}.csv'


def link(src, dst):
    real = os.path.realpath(src)
    assert os.path.exists(real), f'missing {src}'
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(real, dst)


def nrows(csvfile):
    with open(csvfile) as f:
        return sum(1 for _ in f) - 1


def check_run(folder, rid, n):
    z = np.load(f'{folder}/{pf(rid)}')
    m = z['mask'].shape[0]
    c = nrows(f'{folder}/{cf(rid)}')
    assert m == n and c == n, f'{folder} run {rid}: npz {m}, csv {c}, expected {n}'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def stage_p():
    d = f'{P}/data/data_p_nb'
    for rid in PTRAIN + PHELD:
        check_run(d, rid, N0)
    open(f'{d}/stageP_design.csv', 'w').write(open(f'{P}/designs/stageP_design.csv').read())
    print(f'{d}: {len(PTRAIN)} training and {len(PHELD)} held-out runs at {N0} events, design copied')


def merge_one(rid):
    dst = f'{P}/data/data_p_f320_nb'
    ok = f'{dst}/.ok_{rid}.json'
    if os.path.exists(ok) and os.path.exists(f'{dst}/{pf(rid)}') and os.path.exists(f'{dst}/{cf(rid)}'):
        return rid, json.load(open(ok))          # merged and verified by an earlier build
    src_npz = [f'{P}/data/data_p_ext/k{k}/{pf(rid)}' for k in range(1, K + 1)]
    src_csv = [f'{P}/data/data_p_ext_nb/k{k}/{cf(rid)}' for k in range(1, K + 1)]
    head, body = None, []
    for s in src_csv:
        L = open(s).read().splitlines()
        assert head is None or L[0] == head, (rid, s)
        head = L[0]
        assert len(L) == 1 + N0, (rid, s, len(L))
        body += L[1:]
    tmp = f'{dst}/{cf(rid)}.tmp'
    open(tmp, 'w').write('\n'.join([head] + body) + '\n'); os.replace(tmp, f'{dst}/{cf(rid)}')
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
            assert all(np.array_equal(parts[0], q) for q in parts[1:]), f'{rid}: {key} differs between k runs'
            arr[key] = parts[0]
    assert arr['mask'].shape[0] == K * N0
    tmp = f'{dst}/{pf(rid)[:-4]}.tmp.npz'
    np.savez_compressed(tmp, **arr); os.replace(tmp, f'{dst}/{pf(rid)}')
    # check what was written against the sources, array by array
    z = np.load(f'{dst}/{pf(rid)}')
    for key in keys:
        if zs[0][key].ndim and zs[0][key].shape[0] == N0:
            for k in range(K):
                assert np.array_equal(z[key][k*N0:(k + 1)*N0], zs[k][key]), f'{rid}: {key} k{k + 1}'
    res = dict(events=K * N0, extensions=[f'k{k}' for k in range(1, K + 1)],
               shapes_sha256=sha(f'{dst}/{cf(rid)}'), particles_sha256=sha(f'{dst}/{pf(rid)}'))
    json.dump(res, open(ok + '.tmp', 'w')); os.replace(ok + '.tmp', ok)
    return rid, res


def stage_p_f320():
    src, dst = f'{P}/data/data_p_nb', f'{P}/data/data_p_f320_nb'
    os.makedirs(dst, exist_ok=True)
    for rid in PTRAIN:
        link(f'{src}/{pf(rid)}', f'{dst}/{pf(rid)}'); link(f'{src}/{cf(rid)}', f'{dst}/{cf(rid)}')
    open(f'{dst}/stageP_design.csv', 'w').write(open(f'{P}/designs/stageP_design.csv').read())
    with Pool(int(os.environ.get('NWORK', '8'))) as pool:
        res = dict(pool.map(merge_one, PHELD, chunksize=1))
    json.dump(dict(held=PHELD, runs={str(k): v for k, v in res.items()}), open(f'{dst}/BUILD_CHECK.json.tmp', 'w'), indent=1)
    os.replace(f'{dst}/BUILD_CHECK.json.tmp', f'{dst}/BUILD_CHECK.json')
    print(f'{dst}: {len(PTRAIN)} training runs linked, {len(PHELD)} held-out runs merged from k1..k4 ({K * N0} events)')


def g3(fresh):
    shsrc = SH_F320 if fresh else SH_STD
    psrc = f'{P}/data/data_p_f320_nb' if fresh else f'{P}/data/data_p_nb'
    dst = f'{P}/run/data_g3_f320_nb' if fresh else f'{P}/run/data_g3_nb'
    os.makedirs(dst, exist_ok=True)
    m2 = json.load(open(f'{shsrc}/meta.json'))
    assert m2['ntheta'] == 17 and len(m2['s_box']) == 8 and len(m2['h_box']) == 8
    s_c = [(lo + hi)/2 for lo, hi in m2['s_box']]
    h_c = [(lo + hi)/2 for lo, hi in m2['h_box']]
    p_box = pmeta['box']
    p_c = [(lo + hi)/2 for lo, hi in p_box]
    nh = K * N0 if fresh else N0
    if fresh:
        assert m2['n_held_events'] == K * N0, m2['n_held_events']
    else:
        assert m2['n_held_events'] == N0, m2['n_held_events']

    def conv(e):
        t = list(e['theta'])
        f = t[16]
        assert f in (0.0, 1.0), f'{e["rid"]}: fraction {f} is not pure'
        out = dict(rid=e['rid'], theta=t[:16] + p_c + [f, 0.0], generator='herwig' if f == 1.0 else 'sherpa')
        if 'held_set' in e:
            out['held_set'] = e['held_set']
        return out

    train = [conv(e) for e in m2['train']]
    held = [conv(e) for e in m2['held']]
    for e in m2['train'] + m2['held']:
        link(f'{shsrc}/{pf(e["rid"])}', f'{dst}/{pf(e["rid"])}'); link(f'{shsrc}/{cf(e["rid"])}', f'{dst}/{cf(e["rid"])}')
    for e in m2['held']:
        check_run(dst, e['rid'], nh)
    for rid in PTRAIN + PHELD:
        link(f'{psrc}/{pf(rid)}', f'{dst}/{pf(rid)}'); link(f'{psrc}/{cf(rid)}', f'{dst}/{cf(rid)}')
        check_run(dst, rid, nh if rid in PHELD else N0)
    train += [dict(rid=r, theta=s_c + h_c + PTHETA[r] + [0.0, 1.0], generator='pythia') for r in PTRAIN]
    held += [dict(rid=r, theta=s_c + h_c + PTHETA[r] + [0.0, 1.0], generator='pythia', held_set='pythia') for r in PHELD]
    rids = [e['rid'] for e in train + held]
    assert len(set(rids)) == len(rids), 'a run id appears twice'
    meta = dict(seed=0, s_axes=m2['s_axes'], h_axes=m2['h_axes'], p_axes=P_AX,
                s_box=m2['s_box'], h_box=m2['h_box'], p_box=p_box, ntheta=26,
                theta_layout='theta_S (8), theta_H (8), theta_P (8), x_H, x_P',
                s_src=m2.get('s_src'), h_src=m2.get('h_src'), p_src=f'{psrc} ({pmeta["generator"]})',
                note=(f'three-generator mixture (lmx_runs/pythia/scripts/make_dataset_g3.py) from {shsrc} and {psrc}'
                      + (': fresh-only strict test, held-out runs hold only k1..k4' if fresh else ': standard test')),
                n_train_events=N0, n_held_events=nh, train=train, held=held)
    json.dump(meta, open(f'{dst}/meta.json.tmp', 'w')); os.replace(f'{dst}/meta.json.tmp', f'{dst}/meta.json')
    ng = {g: sum(e['generator'] == g for e in train) for g in ('sherpa', 'herwig', 'pythia')}
    nhg = {g: sum(e['generator'] == g for e in held) for g in ('sherpa', 'herwig', 'pythia')}
    print(f'{dst}: train {ng}, held {nhg} at {nh} events, ntheta 26')


if __name__ == '__main__':
    what = sys.argv[1]
    if what in ('p', 'all'):
        stage_p()
    if what in ('p_f320', 'all'):
        stage_p_f320()
    if what in ('g3', 'all'):
        g3(False)
    if what in ('g3_f320', 'all'):
        g3(True)
