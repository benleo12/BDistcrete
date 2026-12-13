#!/usr/bin/env python3
"""g3sec3/misc (fork D): the 100-particle cap at the default point of the three-generator mixture (App. spec), as
review_1110 audit_obs_defs.py did for the two-generator one: the charged multiplicity at the central point (default
tunes, equal fractions), as stored (the hardest 100 particles) and with the dropped particles counted charged in the
proportion of the ten softest stored ones (estimate) or all charged (bound); its mean and the fraction with
n_ch >= 46 (the last bin of the envelope). Weights: g3lib.Mixture of the export (each generator normalized, then
mixed with xi = 1/G). First the same code on the published two-generator mixture (MIXGEOV3S9, release AE, MIX17
default point), which must give audit_obs_defs.json: nch 17.778 (est +2.0e-5, bound +1.56e-4), 46+ 6.138e-4,
est 6.208e-4, bound 7.069e-4.
Particles: the training bundles MIX<tag>_ref.npz. Original (pre-truncation) counts: for Sherpa and Herwig events the
photon-inclusive mult_total of the original bundle of the published run (the same events, checked), for Pythia
events the photon-free mult_total plus the beam photons (stored count minus mult_total where nothing was dropped,
two where the event is truncated: two in 99.95 percent of Pythia events).
    python central_nch.py <out.json>"""
import json, os, sys, time
import numpy as np
APP = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app'
sys.path.insert(0, APP)
import g3lib as L                                   # noqa: E402
from gentune import axes                             # noqa: E402

R = '/mnt/beegfs/bassi/reweighting'
RUN = f'{R}/lmx_runs/maxent_code'; OLD = f'{R}/maxent_code'; PO = f'{R}/lmx_runs/pythia/run/output/models'
EDGES = np.r_[np.arange(0, 48, 2), np.inf]
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:6.0f} s]', *a, flush=True)


def analyse(name, ref_particles, ref_obs_path, export, ae_path, th0, gen_of_event, mult_orig_fn):
    zp = np.load(ref_particles)
    P = zp['particles']; M = zp['mask'].astype(bool)
    log(name, 'particles', P.shape)
    r = np.load(ref_obs_path)
    assert np.array_equal(np.asarray(r['1_minus_thrust'], np.float64), np.asarray(zp['1_minus_thrust'], np.float64)), 'order'
    nk = M.sum(1); trunc = nk == M.shape[1]
    nch = ((P[..., 5] != 0) & M).sum(1)
    if 'nch' in r.files:
        assert np.array_equal(nch, np.asarray(r['nch']).astype(nch.dtype)), 'stored nch'
    gen = gen_of_event(len(nk))
    mult_orig = mult_orig_fn(zp, nk, trunc, gen)
    dropped = np.where(trunc, mult_orig - nk, 0)
    assert (dropped >= 0).all(), dropped.min()
    soft_ch = (P[:, -10:, 5] != 0).mean(1)
    miss_est = dropped*soft_ch
    del P
    mix = L.Mixture(export)
    AE = np.load(ae_path, mmap_mode='r')['AE']
    A = mix.heads[mix.gens[0]].pack(AE, np.float64); del AE
    w = mix.weights(A, th0); xi = mix.xi(th0)
    W = sum(x*w[g] for x, g in zip(xi, mix.gens))
    log(name, 'gens', mix.gens, 'xi', xi, 'sum W', W.sum())
    out = dict(theta=[float(x) for x in th0], xi=[float(x) for x in xi], n_events=int(len(W)),
               truncated={g: int((trunc & (gen == k)).sum()) for k, g in enumerate(mix.gens)},
               truncated_fraction_ref={g: float(trunc[gen == k].mean()) for k, g in enumerate(mix.gens)},
               truncated_weighted_fraction=float(W @ trunc))
    a = float(W @ nch); e = float(W @ (nch + miss_est)); b = float(W @ (nch + dropped))
    out['nch'] = dict(as_used=a, est=e, bound=b, rel_shift_est=e/a - 1, rel_shift_bound=b/a - 1)
    bins = {}
    for k in range(20, len(EDGES) - 1):
        lo, hi = EDGES[k], EDGES[k + 1]
        f = lambda x: float(W @ ((x >= lo) & (x < hi)).astype(np.float64))
        nm = f'{int(lo)}+' if not np.isfinite(hi) else f'{int(lo)}-{int(hi)}'
        bins[nm] = dict(as_used=f(nch), est=f(nch + np.rint(miss_est)), bound=f(nch + dropped))
        bins[nm]['rel_est'] = bins[nm]['est']/bins[nm]['as_used'] - 1
        bins[nm]['rel_bound'] = bins[nm]['bound']/bins[nm]['as_used'] - 1
    out['nch_bins'] = bins
    # per generator, the same at its own default point (diagnostic)
    out['per_generator_46plus'] = {}
    for k, g in enumerate(mix.gens):
        f = lambda x: float(w[g] @ (x >= 46).astype(np.float64))
        out['per_generator_46plus'][g] = dict(as_used=f(nch), est=f(nch + np.rint(miss_est)), bound=f(nch + dropped))
    log(name, json.dumps(dict(nch=out['nch'], b46=bins['46+'], trunc=out['truncated_weighted_fraction'])))
    return out


res = {}
# ---- G = 2 check: MIXGEOV3S9 with the release AE (reference_MIX17.npz has the refreshed bundle's order)
old_mult = np.asarray(np.load(f'{OLD}/output/models/MIXGEOV3S9_ref.npz')['mult_total'], np.float64)
rel = f'{R}/lmx_runs/release_ref/reference_MIX17.npz'
g2gen = np.asarray(np.load(rel)['generator'])
res['g2_check'] = analyse(
    'G2', f'{RUN}/output/models/MIXGEOV3S9_ref.npz', rel, f'{RUN}/output/models/MIXGEOV3S9_cond.npz', rel,
    np.asarray(axes.default('MIX17'), np.float64), lambda n: g2gen,
    lambda zp, nk, trunc, gen: np.rint(old_mult).astype(np.int64))

# ---- G = 3: G3X9s0; events in blocks of 1597 per training run, in the order of the data set's train list
meta = json.load(open(f'{R}/lmx_runs/pythia/run/data_g3_nb/meta.json'))
corner = {(0.0, 0.0): 0, (1.0, 0.0): 1, (0.0, 1.0): 2}
run_gen = np.array([corner[(t['theta'][-2], t['theta'][-1])] for t in meta['train']])
NPER = 1597
g3gen = np.repeat(run_gen, NPER)
z3 = np.load(f'{PO}/MIXG3X9s0_ref.npz')
t3 = np.asarray(z3['1_minus_thrust'], np.float64)
assert len(t3) == len(g3gen), (len(t3), len(g3gen))
# are the Sherpa and Herwig events those of the two-generator bundle (same draw)? then their original counts are known
t2 = np.asarray(np.load(f'{RUN}/output/models/MIXGEOV3S9_ref.npz')['1_minus_thrust'], np.float64)
sh = g3gen < 2
same = bool(sh.sum() == len(t2) and np.array_equal(t3[sh], t2))
res['g3_sherpa_herwig_events_are_g2s'] = same
log('G3 Sherpa/Herwig events identical to the G2 bundle:', same, int(sh.sum()), len(t2))
assert same, 'the original counts of the Sherpa and Herwig events need the same events as the G2 bundle'


def g3_mult(zp, nk, trunc, gen):
    m = np.zeros(len(nk), np.int64)
    m[gen < 2] = np.rint(old_mult).astype(np.int64)
    p = gen == 2
    mpf = np.rint(np.asarray(zp['mult_total'], np.float64)[p]).astype(np.int64)     # photon-free
    nbeam = np.where(trunc[p], 2, nk[p] - mpf)
    m[p] = mpf + nbeam
    res['pythia_beam_photons_untruncated'] = np.bincount(nbeam[~trunc[p]], minlength=4).tolist()
    return m


TH3 = np.array([0.118, 0.68, 3.9, 0.48, 0.46, 0.17, 0.97, 0.18, 0.102337, 0.654714, 3.528693, 1.849375, 0.914156,
                0.374094, 0.33107, 0.78, 0.1365, 0.5, 0.68, 0.98, 0.335, 0.217, 0.081, 0.5, 1/3, 1/3])   # chain_rate CEN
res['g3'] = analyse('G3', f'{PO}/MIXG3X9s0_ref.npz', f'{APP}/inputs/reference_G3X9s0.npz', f'{PO}/MIXG3X9s0_cond.npz',
                    f'{PO}/MIXG3X9s0_cond.npz', TH3, lambda n: g3gen, g3_mult)
json.dump(res, open(sys.argv[1], 'w'), indent=1)
log('done')
