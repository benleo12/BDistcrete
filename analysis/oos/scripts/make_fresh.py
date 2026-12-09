"""Fresh-only strict-test data folders: the held-out runs hold only the four additional runs (k1..k4).

The strict test of the paper pools each held-out run (80k events, half of them the stop half that chose
the checkpoint and, before the paper dropped it, fitted the temperature) with four additional runs of new
seeds (rid + k*10^6, k = 1..4) into 400k events, rows in the order [run, k1, k2, k3, k4]
(make_abc_strict.py; checked for data_stagePURE17_v3_h400 too), and reports on a random half of them.
Here each held-out run keeps rows 80000..399999 of the photon-free pooled files the rerun read, that is
k1..k4 only (320k events, no event of the original run), and every other file is linked exactly as in
the pooled folder. The scorer then reports on a random half, 160k events that never entered selection.

Checks, per held-out run: the 320k shapes rows equal the photon-free extension files k1..k4 row for row,
and every array of the new particle file equals the concatenated extension arrays. Writes
DST/BUILD_CHECK.json (event counts, sha256 of the files written). Never touches an existing data folder.
    python make_fresh.py abc|v3 [--links-only]   (NWORK workers)
"""
import hashlib, json, os, sys
from multiprocessing import Pool
import numpy as np

R = '/mnt/beegfs/bassi/reweighting'
OOS = f'{R}/lmx_runs/oos/data'
SETS = {
    'abc': dict(src=f'{R}/maxent_code/data_abc_h400_nb', ext=f'{R}/gen/data_abc_ext_nb',
                held=list(range(6200, 6206)) + list(range(6700, 6705)) + list(range(6900, 6905)),
                dst=f'{OOS}/abc_f320_nb'),
    'v3': dict(src=f'{R}/maxent_code/data_stagePURE17_v3_h400_nb', ext=f'{R}/gen/data_ext_nb',
               held=None, dst=f'{OOS}/v3_f320_nb'),
}
N0, NK, K = 80000, 80000, 4


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def one(args):
    name, rid = args
    s = SETS[name]; src, ext, dst = s['src'], s['ext'], s['dst']
    pf, cf = f'particles_full_{rid:04d}.npz', f'shapes_run_{rid:04d}.csv'
    # shapes: rows 80000.. of the pooled photon-free file, checked against k1..k4
    L = open(f'{src}/{cf}').read().splitlines()
    assert len(L) == 1 + N0 + K * NK, (rid, len(L))
    head, body = L[0], L[1 + N0:]
    E = []
    for k in range(1, K + 1):
        Lk = open(f'{ext}/k{k}/{cf}').read().splitlines()
        assert Lk[0] == head and len(Lk) == 1 + NK, (rid, k)
        E += Lk[1:]
    assert body == E, f'{rid}: pooled rows 80000.. differ from the extension shapes files'
    tmp = f'{dst}/{cf}.tmp'
    open(tmp, 'w').write('\n'.join([head] + body) + '\n'); os.replace(tmp, f'{dst}/{cf}')
    # particles: every array sliced from row 80000, checked against k1..k4
    z = np.load(f'{src}/{pf}')
    arr = {}
    for key in z.files:
        a = z[key]
        assert a.shape[0] == N0 + K * NK, (rid, key, a.shape)
        arr[key] = np.ascontiguousarray(a[N0:])
    del z
    for k in range(1, K + 1):
        zk = np.load(f'{ext}/k{k}/{pf}')
        assert sorted(zk.files) == sorted(arr), (rid, k, zk.files)
        for key in arr:
            assert np.array_equal(arr[key][(k - 1) * NK:k * NK], zk[key]), f'{rid}: {key} differs from k{k}'
    tmp = f'{dst}/{pf[:-4]}.tmp.npz'
    np.savez_compressed(tmp, **arr); os.replace(tmp, f'{dst}/{pf}')
    return rid, dict(events=len(body), shapes_sha256=sha(f'{dst}/{cf}'), particles_sha256=sha(f'{dst}/{pf}'),
                     source_rows=[N0, N0 + K * NK], extensions=[f'{ext}/k{k}' for k in range(1, K + 1)])


if __name__ == '__main__':
    name = sys.argv[1]; s = SETS[name]; src, dst = s['src'], s['dst']
    os.makedirs(dst, exist_ok=True)
    meta = None
    if os.path.exists(f'{src}/meta.json'):
        meta = json.load(open(f'{src}/meta.json'))
        if s['held'] is None:
            s['held'] = [int(h['rid']) for h in meta['held']]
    held = s['held']; hfiles = {f'{p}_{r:04d}.{e}' for r in held for p, e in (('particles_full', 'npz'), ('shapes_run', 'csv'))}
    nlink = 0
    for f in sorted(os.listdir(src)):
        if f in hfiles or f == 'meta.json':
            continue
        p = f'{dst}/{f}'
        if os.path.lexists(p):
            os.remove(p)
        os.symlink(os.path.realpath(f'{src}/{f}'), p); nlink += 1
    if meta is not None:
        meta['n_held_events'] = K * NK
        meta['note'] = meta.get('note', '') + (' | fresh-only strict test (lmx_runs/oos/scripts/make_fresh.py): held runs '
                                               'hold only their four extensions k1..k4, 320k events, no event of the original run')
        json.dump(meta, open(f'{dst}/meta.json', 'w'))
    if '--links-only' in sys.argv:
        print(f'{dst}: {nlink} files linked, held runs not built (--links-only)'); sys.exit(0)
    with Pool(int(os.environ.get('NWORK', '8'))) as pool:
        res = dict(pool.map(one, [(name, r) for r in held], chunksize=1))
    json.dump(dict(set=name, source=src, held=held, linked_files=nlink, runs={str(k): v for k, v in res.items()}),
              open(f'{dst}/BUILD_CHECK.json', 'w'), indent=1)
    print(f'{dst}: {len(held)} held runs at {K * NK} events (k1..k4 only, checked), {nlink} files linked')
