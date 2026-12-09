#!/usr/bin/env python3
"""Build the deposit of the MIX26 reference sample, reference_MIX26.npz.

The released MIX26 head gives a weight to every event of one fixed reference sample, the pooled
union of its 1080 training runs (352 Sherpa, 368 Herwig and 360 Pythia), 1597 events from each,
1,724,760 in all. This script writes them, with the per-event observables of the paper, as one
numpy file in the layout of reference_MIX17.npz (tools_build_reference.py). Nothing in it is
recomputed: every array is copied from the files the paper's numbers were made from, and the
script checks that before it writes.

The checks, all of which must pass before the file is moved into place:
  provenance   the released head file holds the export's arrays bitwise, apart from the a(Phi) it
               leaves out; the observables are those of the export's reference bundle, bitwise;
               nch, recomputed from the stored particles, equals that of the application's input
  order        the reference is run after run in the training order of meta.json, and within run
               r the events are numpy.random.default_rng(50000 + r).choice(n_r, 1597,
               replace=False): three runs, the first of each generator, are drawn again from
               their particle files and must give the stored particles bitwise
  trunk        the released numpy trunk on the stored particles of 8 events of every run (8640
               events) reproduces the export's a(Phi), and the same events shifted by one do not
  logits       the released head on the shipped a(Phi) reproduces the export's checksum logits
               and the training run's logits of MIX26_selftest.npz at its reference_index events
After writing, the file is read back and every array is checked against its sha256 in the
metadata. The paper's numbers are then checked by examples/reproduce_paper.py --stage MIX26.

On Symmetry, from lmx_runs/pythia/run, with the release staged in release_g3:

    BEAM_PHOTONS=remove python -B tools_build_reference_g3.py --gentune release_g3 \\
        --models release_g3/models --tag G3X9s0 --data data_g3_nb --out <folder>
"""
import argparse, hashlib, json, os, sys, time
from datetime import datetime, timezone
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--gentune', required=True, help='the folder holding gentune/')
p.add_argument('--models', required=True, help='the folder of MIX26_head.npz, _trunk.npz, _selftest.npz')
p.add_argument('--tag', default='G3X9s0', help='the export, output/models/MIX<tag>_*')
p.add_argument('--data', default='data_g3_nb', help='the data set of the training runs')
p.add_argument('--app-input', default='../app/inputs', help='the application inputs (reference_<tag>.npz)')
p.add_argument('--out', required=True)
a = p.parse_args()
sys.path.insert(0, a.gentune)
from gentune import load_head, axes
from gentune.trunk import Trunk
from gentune.features import trunk_features

t0 = time.time()
NPER, PER_RUN = 1597, 8
GENERATORS = ('sherpa', 'herwig', 'pythia')
M = f'output/models/MIX{a.tag}'
checks = {}


def log(s):
    print(f'{s} [{time.time() - t0:.0f} s]', flush=True)


def need(ok, what):
    if not ok:
        sys.exit(f'CHECK FAILED: {what}')


def sha_file(path, blocks=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(blocks), b''):
            h.update(b)
    return h.hexdigest()


def sha_array_typed(x):
    """sha256 over the dtype, the shape and the bytes, the convention of reference_MIX17.npz."""
    x = np.ascontiguousarray(x)
    h = hashlib.sha256()
    h.update(str(x.dtype.str).encode()); h.update(str(x.shape).encode()); h.update(x.tobytes())
    return h.hexdigest()


# -- provenance ----------------------------------------------------------------------------------
c = np.load(f'{M}_cond.npz')
head_path = f'{a.models}/MIX26_head.npz'
hz = np.load(head_path)
for k in c.files:
    if k == 'AE':
        continue
    need(k in hz.files and np.array_equal(np.asarray(hz[k]), np.asarray(c[k])), f'head key {k} differs from the export')
extra = sorted(set(hz.files) - set(c.files))
need(set(extra) <= {'n_reference_events', 'theta_train'}, f'the head adds {extra}')
AE = c['AE']
ENS, N, K = AE.shape
need(N == 1080*NPER and str(c['head_kind']) == 'geometric3', f'export has {N} events, kind {c["head_kind"]}')
checks['provenance'] = dict(head_equals_export_but_AE=True, added_keys=extra, N=N)
log(f'export {a.tag}: AE {AE.shape}, the head file matches it')

meta = json.load(open(f'{a.data}/meta.json'))
run_ids = np.array([int(t['rid']) for t in meta['train']], np.int64)
need(np.array_equal(np.sort(run_ids), np.sort(np.asarray(c['train_rids'], np.int64))), 'runs differ from the export')
need(tuple(meta['s_axes']) == axes.SHERPA8 and tuple(meta['h_axes']) == axes.HERWIG8
     and tuple(meta['p_axes']) == axes.PYTHIA8, 'parameter names differ from gentune.axes')
run_theta = np.array([t['theta'] for t in meta['train']], np.float64)
fitted = {int(r): np.asarray(t, np.float64) for r, t in zip(c['train_rids'], c['fitted_theta'])}
need(all(np.array_equal(fitted[int(r)], run_theta[i]) for i, r in enumerate(run_ids)), 'run theta differs from the export')
corner = {(0.0, 0.0): 0, (1.0, 0.0): 1, (0.0, 1.0): 2}
gen = np.array([corner[(float(t[-2]), float(t[-1]))] for t in run_theta], np.int8)
checks['runs'] = dict(n=len(run_ids), **{g: int((gen == i).sum()) for i, g in enumerate(GENERATORS)}, nper=NPER)
log(f'{len(run_ids)} runs ' + ', '.join(f'{v} {g}' for g, v in checks['runs'].items() if g in GENERATORS))

R = np.load(f'{M}_ref.npz', mmap_mode='r')
OBS = ('1_minus_thrust', 'B_total', 'rho_heavy', 'mult_total', 'nbaryon', 'strange')
obs = {k: np.asarray(R[k]) for k in OBS}
need(all(len(v) == N for v in obs.values()), 'observable lengths')
app = np.load(f'{a.app_input}/reference_{a.tag}.npz')
need(all(np.array_equal(obs[k], app[k]) for k in OBS), 'the application input holds other observables')
particles, mask = R['particles'], R['mask']
nch = np.zeros(N, np.int16)
for s in range(0, N, 200000):
    P, Mk = np.asarray(particles[s:s + 200000]), np.asarray(mask[s:s + 200000]).astype(bool)
    nch[s:s + 200000] = ((P[..., 5] != 0) & Mk).sum(1)
need(np.array_equal(nch, app['nch']), 'nch recomputed from the particles differs')
checks['provenance'].update(observables_equal_bundle=True, nch_recomputed=True)
log('observables are the bundle\'s, nch recomputed from the particles')

# -- order ---------------------------------------------------------------------------------------
replayed = []
for k in (0, int(np.argmax(gen == 1)), int(np.argmax(gen == 2))):
    rid = int(run_ids[k])
    d = np.load(f'{a.data}/particles_full_{rid:04d}.npz')
    n = len(d['mask'])
    idx = np.random.default_rng(50000 + rid).choice(n, NPER, replace=False)
    sl = slice(k*NPER, (k + 1)*NPER)
    need(np.array_equal(d['particles'][idx], np.asarray(particles[sl])) and
         np.array_equal(d['mask'][idx], np.asarray(mask[sl])), f'run {rid} does not replay')
    replayed.append(dict(run=rid, generator=GENERATORS[gen[k]], position=k, n_run=n))
checks['order'] = dict(replayed=replayed)
log('three runs replay bitwise: ' + ', '.join(f'{r["run"]} ({r["generator"]})' for r in replayed))

# -- trunk ---------------------------------------------------------------------------------------
sel = (np.arange(len(run_ids))[:, None]*NPER + np.linspace(0, NPER - 1, PER_RUN).astype(int)[None, :]).ravel()
tr = Trunk(f'{a.models}/MIX26_trunk.npz')
Ps, Ms = np.asarray(particles[sel]), np.asarray(mask[sel])
A = tr.embed(trunk_features(Ps), Ms)
ref = np.asarray(AE[:, sel, :], np.float64)
sd = float(ref.std())
d0 = float(np.abs(np.asarray(A, np.float64) - ref).max())/sd
A1 = tr.embed(trunk_features(np.roll(Ps, 1, 0)), np.roll(Ms, 1, 0))
d1 = float(np.abs(np.asarray(A1, np.float64) - ref).max())/sd
need(d0 < 1e-3 and d1 > 0.1, f'trunk check: {d0:.2e} (must be < 1e-3), shifted {d1:.2e} (must be > 0.1)')
checks['trunk'] = dict(events=len(sel), max_dA_over_sd=d0, shifted_by_one=d1,
                       feature_precision=str(np.load(f'{a.models}/MIX26_trunk.npz')['feature_precision']))
log(f'trunk on {len(sel)} events: max|dA|/sd = {d0:.2e}, shifted by one {d1:.2f}')

# -- logits --------------------------------------------------------------------------------------
h = load_head(head_path)
f = h.logit(AE[:, :256, :], c['f_checksum_theta'], check_box=False)
dck = float(np.abs(f - c['f_checksum']).max())
sb = np.load(f'{a.models}/MIX26_selftest.npz')
Asb = AE[:, sb['reference_index'], :]
need(np.array_equal(Asb, sb['AE']), 'the self-test bundle holds other a(Phi) at its reference_index')
dsb = max(float(np.abs(h.logit(Asb, t) - l).max()) for t, l in zip(sb['theta_probe'], sb['logit_probe_from_export']))
need(dck < 1e-5 and dsb < 1e-5, f'logits: checksum {dck:.2e}, self-test {dsb:.2e}')
checks['logits'] = dict(checksum_max_abs=dck, selftest_max_abs=dsb)
log(f'logits: checksum {dck:.1e}, self-test bundle {dsb:.1e}')

# -- write ---------------------------------------------------------------------------------------
KEYS = {
    'AE': 'a(Phi) of every event and ensemble member, (4, N, 48) float32: pass to head.logit or head.weights of '
          'models/MIX26_head.npz at a corner of the shares, (0, 0) Sherpa, (1, 0) Herwig, (0, 1) Pythia, or to '
          'gentune.mixture.weights. Bitwise the AE of the export the paper used.',
    '1_minus_thrust': 'tau = 1 - T, exact thrust axis, all final-state particles but neutrinos, the beam photons left out',
    'B_total': 'total jet broadening B_W + B_N, hemispheres split by the exact thrust axis, the beam photons left out',
    'rho_heavy': 'heavy hemisphere mass M_H^2 / E_vis^2, exact thrust axis, the beam photons left out',
    'nch': 'number of charged particles among the stored particles (at most 100, the hardest)',
    'nbaryon': 'number of baryons plus antibaryons in the full event',
    'mult_total': 'number of final-state particles in the full event, neutrinos excluded, the beam photons left out',
    'strange': 'fraction of the stored particles other than the beam photons with 10^-0.36 < m/GeV < 10^-0.20 (the kaons)',
    'run_id': 'the training run each event comes from',
    'generator': 'the generator of each event, an index into generator_names',
    'generator_names': 'the three generators',
    'run_ids': 'the 1080 training runs in reference order, nper events each, event i in run i // nper',
    'run_theta': 'the 26 parameters of each run, physical units, columns theta_names',
    'run_generator': 'the generator of each run, an index into generator_names',
    'theta_names': 'the parameter names, as gentune.axes.NAMES["MIX26"]',
    'nper': 'events per run',
    'meta': 'this metadata, a JSON string',
}
arrays = dict(AE=AE, **obs, nch=nch,
              run_id=np.repeat(run_ids, NPER).astype(np.int32), generator=np.repeat(gen, NPER).astype(np.int8),
              generator_names=np.array(GENERATORS), run_ids=run_ids, run_theta=run_theta, run_generator=gen,
              theta_names=np.array(axes.names('MIX26')), nper=np.int64(NPER))
meta_out = dict(
    name='reference_MIX26', built=datetime.now(timezone.utc).isoformat(timespec='seconds'),
    build_script_sha256=sha_file(os.path.abspath(__file__)),
    paper='B. Assi and J. Thaler, Combined Uncertainties from Event Generators and Precision QCD',
    N=N, ens=ENS, K=K, process='e+e- -> hadrons at 91.2 GeV',
    order=f'run after run in run_ids, the training order of {a.data}/meta.json, {NPER} events per run. Within run r '
          f'the events are numpy.random.default_rng(50000 + r).choice(n_r, {NPER}, replace=False) of its n_r training '
          f'events, in the order drawn. Event i of every array is event i of AE[:, i].',
    pairs_with=dict(head='models/MIX26_head.npz', head_sha256=sha_file(head_path),
                    trunk='models/MIX26_trunk.npz', trunk_sha256=sha_file(f'{a.models}/MIX26_trunk.npz'),
                    export=a.tag),
    mixture='the paper mixes the generators linearly: the weights of each generator are those of the head at its '
            'corner of the shares, each normalized over all events of this file, a calculation is imposed on each '
            'generator alone, and a prediction at the shares xi is sum_g xi_g <O>_g',
    source={f'{M}_cond.npz': sha_file(f'{M}_cond.npz'), f'{M}_ref.npz': sha_file(f'{M}_ref.npz'),
            f'{a.data}/meta.json': sha_file(f'{a.data}/meta.json')},
    keys=KEYS, checks=checks,
    arrays={k: dict(dtype=np.asarray(v).dtype.str, shape=list(np.shape(v)), sha256=sha_array_typed(np.asarray(v)))
            for k, v in arrays.items()})
os.makedirs(a.out, exist_ok=True)
part = f'{a.out}/reference_MIX26.part.npz'
np.savez(part, **arrays, meta=np.array(json.dumps(meta_out, indent=1)))
log(f'wrote {part}')
B = np.load(part)
mb = json.loads(str(B['meta']))
for k, d in mb['arrays'].items():
    need(sha_array_typed(B[k]) == d['sha256'], f'{k} does not read back')
os.replace(part, f'{a.out}/reference_MIX26.npz')
json.dump(dict(built=meta_out['built'], build_script=os.path.basename(__file__),
               build_script_sha256=meta_out['build_script_sha256'],
               outputs={'reference_MIX26.npz': dict(bytes=os.path.getsize(f'{a.out}/reference_MIX26.npz'),
                                                    sha256=sha_file(f'{a.out}/reference_MIX26.npz'))},
               sources=meta_out['source'], release=meta_out['pairs_with'],
               numpy=np.__version__, python=sys.version.split()[0], checks=checks,
               seconds=round(time.time() - t0)),
          open(f'{a.out}/build_reference_MIX26.json', 'w'), indent=1)
log(f'read back, every array matches its sha256: {a.out}/reference_MIX26.npz')
