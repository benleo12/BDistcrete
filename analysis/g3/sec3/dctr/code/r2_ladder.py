import os
#!/usr/bin/env python3
# lmx_pythia COPY of lmx_runs/maxent_code/r2_ladder.py (md5 e1d340ae87a340ad1b2ae782ca2b8049), changed only by:
# (1) the three-generator head Geo3MixturePFN (LADDER_HEAD_KIND=geometric3), (2) stage P (Pythia, STAGEP_DATA,
# STAGEP_CSV), (3) the export of the third parameter network (BP) and its replay. Every other path is unchanged.
# g3sec3/dctr COPY (2026-12-10): lmx_runs/arch/code/r2_ladder.py (md5 1c81982b; ARCH_TIME, ARCH_DUMP_CTRL, ARCH_NO_REF,
# the heads concat_geometric_sep and concat_late_geometric) with the lmx_pythia changes above applied, plus the
# three-generator DCTR heads concat_geometric3 (ConcatGeo3Mixture) and concat_late_geometric3 (LateGeo3Mixture).
"""R2: the unified conditional ladder (Stages A, B, C) under the FROZEN recipe.
One code path, one recipe for every stage; produces output/ladder_final.json and exports
each stage's conditional (cached A-vectors on a reference set + numpy B-net) to
output/models/<stage>_cond.npz for R3/R4.

FROZEN RECIPE (identical across stages): full-event thrust-frame representation; 4-model
ensemble; K=24; 12000 steps; cosine LR 1e-3->1e-5; Adam.

THE RULER (rewritten after an adversarial review of the first version found the metric could
be satisfied by degenerate weights rather than by a good model):
 * width = sqrt(mean(pull^2)), the RMS about ZERO, not np.std(). A standard deviation is
   taken about the sample mean and therefore subtracts exactly the coherent bin-to-bin offset
   that a normalization error produces, hiding it.
 * both histograms are normalized to their mass INSIDE the bin range, because the reference
   and a single-theta target lose different tail fractions outside it, which would otherwise
   put a common offset in every bin.
 * errors are propagated on both sides, so a correct model has width 1 BY CONSTRUCTION. The
   null is 1. Checkpoints are therefore selected on |width - 1|, never on the smallest width:
   minimizing the width alone rewards over-dispersed weights, whose inflated sigma shrinks
   every pull, i.e. it selects for the most degenerate model available.
 * a bin is used only if BOTH sides hold at least MIN_COUNT (effective) events, since a bin
   with one event on one side and none on the other returns a pull of exactly +/-1 and drags
   the answer toward the null mechanically.
 * integer observables get integer bin edges, so the multiplicity-like distributions are not
   chopped into mostly-empty float bins.
 * two controls accompany every quoted number: N_eff = 1/sum(w^2) of the reference weights
   (a width is uninterpretable if the weights have collapsed), and the width obtained with
   UNIFORM weights (if that is no worse, the conditional is doing nothing).
 * the same-run calibration check replaces the old "floor": two disjoint halves of one held
   run compared through the identical estimator and the identical bin edges. It should also
   be 1; its deviation measures how well calibrated the ruler itself is.
Early stopping uses a stop split that is event-disjoint from the reported split.
Usage: python r2_ladder.py A|B|C   (or `all`)."""
import sys, os, json
import numpy as np, torch, torch.nn as nn, pandas as pd
DEV = ('cuda' if torch.cuda.is_available() else
       'mps' if torch.backends.mps.is_available() else 'cpu')
# ARCH_TIME=1 (ARCH cost timing, logging only): wall time of the data staging and, at every checkpoint, of the
# gradient steps, the revival check, the stop-split evaluation and the resume save (GPU synchronized).
import time as _time
ARCH_TIME = os.environ.get('ARCH_TIME', '') == '1'
_T_START = _time.time()
def _atime():
    if ARCH_TIME and DEV == 'cuda':
        torch.cuda.synchronize()
    return _time.time()
# The ensemble size. Unset LADDER_ENS reproduces the published four members. Larger ensembles
# are the basis of the wifi fit (M^2 cross terms, wifi_fit.py), so the size is a choice of
# basis and not of accuracy, and the members train one after another, so the cost is linear.
ENS = int(os.environ.get('LADDER_ENS', '4'))
K, STEPS = 24, int(os.environ.get('LADDER_STEPS', '36000'))
# LADDER_EMB_STORE=a keeps the reference side of every member as its K-vector a(Phi) instead of
# the 256-wide pooled latent, which the closures at the checkpoints and the export need in
# full for every member at once. At four members the latent costs 5 GB of GPU memory, at
# sixteen 19 GB, and at thirty-two more than the card holds, while a(Phi) is a fifth of that.
# The log ratio is the same inner product either way (f_from_a below); unset reproduces the
# published path exactly.
EMB_STORE = os.environ.get('LADDER_EMB_STORE', 'latent')
assert EMB_STORE in ('latent', 'a'), EMB_STORE
# LADDER_MMAP=1 (requires LADDER_LOWMEM=1): training-run features are written once as float16
# memory-mapped files and gathered per batch, so they are not resident. The dense float32
# tensors (3.2 KB per event, ~21 GB for Stage D) are what took the machine down twice.
MMAP = os.environ.get('LADDER_MMAP', '') == '1'
MMAP_DIR = os.environ.get('LADDER_MMAP_DIR', 'mmap_cache')
# The rank K of the factorized head <a(Phi), b(theta)> is overridable so that a run at the
# PHYSICAL rank predicted by the score expansion (K_2 = 1 + d + d(d+1)/2 per stage) can use
# this exact code path with nothing else changed. Unset LADDER_K reproduces the production 24.
K = int(os.environ.get('LADDER_K', '24'))
# Optional suffix on the exported model filenames, so a non-production K never clobbers the
# production output/models/<stage>_cond.npz. Unset LADDER_SUFFIX reproduces the production path.
SUF = os.environ.get('LADDER_SUFFIX', '')
# Optional results file. Unset LADDER_OUT reproduces the production output/ladder_final.json.
OUT_JSON = os.environ.get('LADDER_OUT', 'output/ladder_final.json')
# Committed recipe: the standard PFN with SiLU activation (LADDER_ACT, a documented energyflow
# option) at lr 1e-3 on STANDARDIZED inputs. The story of how this was settled: at the
# published width (256 latent) with the package-default ReLU, the flavor stages plateaued near
# 1.8 with the baryon direction badly mis-weighted (per-observable 3.5), independent of lr
# (3e-4 and 1e-3 both). SiLU on the same sizes recovered it to ~1.25 and still descending,
# because ReLU dead units on the sparse flavor features (baryon number, charge) killed exactly
# the direction those stages depend on. The step budget is 36000 so the flavor stages, which
# converge more slowly than the kinematic Stage A, reach their floor rather than stopping at
# the edge of the budget.
LR = float(os.environ.get('LADDER_LR', '1e-3'))
# Unset LADDER_SEED_OFFSET reproduces the published seeds 0..ENS-1.
SEED_OFFSET = int(os.environ.get('LADDER_SEED_OFFSET', '0'))
# LADDER_REVIVE=1: reinitialize a member whose logit spread collapses during training
# (representation collapse observed under torch 2.7.1 MPS; the published-era environment
# never triggered it, so the frozen recipe only had a post-hoc dead-member guard).
REVIVE = os.environ.get('LADDER_REVIVE', '') == '1'
# LADDER_POINT_SAMPLING=1: training draws pick a theta label uniformly, then a run at that
# label (default: uniform over runs, the published behaviour bit for bit).
POINT_SAMPLING = os.environ.get('LADDER_POINT_SAMPLING', '') == '1'
# Unset LADDER_FEATS reproduces the published 7-feature flavor stages.
FEATS = os.environ.get('LADDER_FEATS', 'full')
STAGES_ENV = os.environ.get('LADDER_STAGES', '')
# The budget was raised from 12000 once, for every stage together, because at 12000 Stage B
# selected the FINAL checkpoint while still descending monotonically (1.535 -> 1.207). A rung
# that stops at the edge of its own budget measures the budget, not the difficulty of the
# stage, and would have made the 2-parameter rung look harder than the 3-parameter one. The
# recipe stays identical across stages; only the common budget changed.
CKPTS = [c for c in (6000, 12000, 18000, 24000, 30000, 33000, 36000) if c <= STEPS] or [STEPS]
if STEPS > CKPTS[-1]:
    # Longer budgets (LADDER_STEPS above 36000) keep checkpointing every 6000 steps up to
    # STEPS, so selection can pick a late checkpoint and the cosine schedule actually ends.
    # Unchanged for STEPS <= 36000, which reproduces the published checkpoint list.
    # LADDER_CKPT_EVERY spaces them more widely for very long budgets, where scoring every 6000
    # steps would cost more than the training; 6000, the default, is unchanged.
    _every = int(os.environ.get('LADDER_CKPT_EVERY', '6000'))
    CKPTS += list(range(CKPTS[-1] + _every, STEPS, _every)) + [STEPS]
NREF_PER = 12000
MIN_COUNT = 5          # per-bin occupancy required on BOTH sides
NBIN = 26
os.makedirs('output/models', exist_ok=True)

# observables binned on their value support (with sparse-tail merging) rather than on an
# equal-width grid. Integer counts belong here, and so does the strange fraction: it is
# lattice-valued (a ratio k/n of small integers), its spikes fall essentially ON equal-width
# bin edges, and float32/float64 rounding then flips entire spikes across an edge, producing
# giant anticorrelated adjacent pulls that measure the binning rather than the physics
# (observed: the same model and weights read 0.75 or 5.3 depending on value dtype).
DISCRETE = {'mult_total', 'nbaryon', 'strange'}

# ---------- stage configuration ----------
ASV_A = [0.11000, 0.11167, 0.11333, 0.11500, 0.11667, 0.11833, 0.12000, 0.12167, 0.12333,
         0.12500, 0.12667, 0.12833, 0.13000, 0.10667, 0.13333]                       # incl margin
STAGES = {
 'A': dict(data=os.environ.get('STAGEA_DATA', 'data_stageA_full'), flavor=False, ntheta=1,
           train={6100+i: (a,) for i, a in enumerate(ASV_A[:13])} | {6113: (0.10667,), 6114: (0.13333,)},
           held={6200: (0.11250,), 6201: (0.11583,), 6202: (0.11917,), 6203: (0.12250,),
                 6204: (0.12583,), 6205: (0.12917,)},
           norm=[(0.120, 0.010)], obs=['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy'],
           flav_obs=[]),
 'B': dict(data=os.environ.get('STAGEB_DATA', 'data_stageB_full'), flavor=True, ntheta=2,
           train={6600+i*4+j: (a, b) for i, a in enumerate([0.1100, 0.1133, 0.1167, 0.1200, 0.1233, 0.1267, 0.1300])
                  for j, b in enumerate([0.05, 0.15, 0.25, 0.35])},
           held={6700: (0.1175, 0.10), 6701: (0.1225, 0.30), 6702: (0.1150, 0.20),
                 6703: (0.1280, 0.30), 6704: (0.1200, 0.15)},
           norm=[(0.120, 0.012), (0.20, 0.18)],
           obs=['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy'], flav_obs=['nbaryon']),
 # STAGEC_DATA points the Stage C design at a regenerated copy of the same runs, the v2 with
 # exact event shapes and parton-level thrust, without editing the registry.
 'C': dict(data=os.environ.get('STAGEC_DATA', 'data_stageC'), flavor=True, ntheta=3,
           train={6800+i: t for i, t in enumerate([(a, s, k) for a in [0.112, 0.120, 0.128]
                  for s in [0.30, 0.46, 0.65] for k in [0.80, 1.21, 1.80]])},
           held={6900: (0.116, 0.38, 1.00), 6901: (0.124, 0.55, 1.50), 6902: (0.120, 0.46, 1.21),
                 6903: (0.114, 0.60, 0.95), 6904: (0.126, 0.35, 1.60)},
           norm=[(0.120, 0.008), (0.475, 0.175), (1.30, 0.50)],
           obs=['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy'], flav_obs=['nbaryon', 'strange']),
}


# LADDER_ABC_DESIGN=<dir> replaces the training runs of the ladder stages A, B and C by those of
# <dir>/stage{A,B,C}_design_aug.csv (the original grid plus space-filling points in the same box).
# The held-out points, observables, normalization and everything else stay as registered above.
_ABC_DESIGN = os.environ.get('LADDER_ABC_DESIGN', '')
if _ABC_DESIGN:
    import pandas as _pd
    for _s in 'ABC':
        _f = os.path.join(_ABC_DESIGN, f'stage{_s}_design_aug.csv')
        if os.path.exists(_f):
            _d = _pd.read_csv(_f); _ax = [c for c in _d.columns if c not in ('run_id', 'role')]
            assert len(_ax) == STAGES[_s]['ntheta'], f'{_f}: {len(_ax)} parameters for stage {_s}'
            _held = {int(r.run_id): tuple(float(r[a]) for a in _ax) for _, r in _d[_d.role == 'held'].iterrows()}
            assert _held.keys() == STAGES[_s]['held'].keys(), f'{_f}: held-out runs differ from the registry'
            STAGES[_s]['train'] = {int(r.run_id): tuple(float(r[a]) for a in _ax)
                                   for _, r in _d[_d.role == 'train'].iterrows()}
# LADDER_HELD_CSV=<csv>, only with LADDER_SCORE_FROM: score a trained model at other points, the
# runs of the csv (run_id, role and the parameters in the column order of the stage's design file)
# in place of the registered held-out runs, for the blind test of the paper. Unset, nothing changes.
_HELD_CSV = os.environ.get('LADDER_HELD_CSV', '')
if _HELD_CSV:
    assert os.environ.get('LADDER_SCORE_FROM'), 'LADDER_HELD_CSV only replaces the test points of a trained model'
    import pandas as _pd
    _d = _pd.read_csv(_HELD_CSV); _ax = [c for c in _d.columns if c not in ('run_id', 'role')]
    for _s in os.environ.get('LADDER_STAGES', '').split(','):
        if _s in STAGES:
            assert len(_ax) == STAGES[_s]['ntheta'], f'{_HELD_CSV}: {len(_ax)} parameters for stage {_s}'
            STAGES[_s]['held'] = {int(r.run_id): tuple(float(r[a]) for a in _ax) for _, r in _d.iterrows()}


def _stage_from_csv(data, csv, axes, roles_train=('train',), role_held='held', flavor=True,
                    flav_obs=('nbaryon', 'strange')):
    """Build a STAGES entry from a design CSV instead of hard-coding run ids and thetas.

    The redesigned boxes (Stage E, Sherpa, 8 axes; Stage F, Herwig, 8 parameters on a 6-dimensional
    locus) have 96 and 64 training points, so transcribing them by hand is how a column
    misalignment gets in. norm is (box midpoint, box half-range) per axis, the same convention the
    A/B/C entries use. Requires only the CSV; the npz and shapes files are found by run id."""
    import pandas as _pd
    d = _pd.read_csv(f'{data}/{csv}') if os.path.exists(f'{data}/{csv}') else _pd.read_csv(csv)
    tr = d[d.role.isin(roles_train)]; hd = d[d.role == role_held]
    assert len(tr) and len(hd), f'{csv}: train {len(tr)} held {len(hd)}'
    mk = lambda g: {int(r.run_id): tuple(float(r[a]) for a in axes) for _, r in g.iterrows()}
    lo = d[list(axes)].min(); hi = d[list(axes)].max()
    return dict(data=data, flavor=flavor, ntheta=len(axes),
                train=mk(tr), held=mk(hd),
                norm=[(float((lo[a]+hi[a])/2), float((hi[a]-lo[a])/2)) for a in axes],
                obs=['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy'],
                flav_obs=list(flav_obs))


E_AXES = ('alphas', 'pt_max', 'alpha_l', 'gamma_l', 'strange_fraction', 'baryon_fraction',
          'alpha_g', 'beta_l')
F_AXES = ('alpha_fsr', 'ptmin', 'clmax', 'clpow', 'psplit', 'pwtsquark', 'pwtdiquark', 'clsmr')
P_AXES = ('alphas_fsr', 'ptmin', 'alund', 'blund', 'sigma_pt', 'prob_s_ud', 'prob_qq_q', 'meson_ud_vector')   # lmx_pythia
# STAGEF_CSV lets the Herwig stage train on the augmented 112-point design without overwriting
# the original 64-point file, so the two runs stay separately reproducible and the box the head
# declares can be compared between them rather than silently replaced.
for _tag, _data, _csv, _ax in (('E', os.environ.get('STAGEE_DATA', 'data_stageE'),
                                os.environ.get('STAGEE_CSV', 'stageE_design.csv'), E_AXES),
                               ('F', os.environ.get('STAGEF_DATA', 'data_stageF'),
                                os.environ.get('STAGEF_CSV', 'stageF_design.csv'), F_AXES),
                               ('P', os.environ.get('STAGEP_DATA', 'data_stageP'),
                                os.environ.get('STAGEP_CSV', 'stageP_design.csv'), P_AXES)):
    try:
        STAGES[_tag] = _stage_from_csv(_data, _csv, _ax)
    except Exception as _e:
        # A MISSING design means the stage is simply not available here, which is normal on a
        # machine that holds only some of the data. A design that is PRESENT and still fails
        # is a real error, and staying silent about it once cost a confusing afternoon.
        if os.path.exists(f'{_data}/{_csv}') or os.path.exists(_csv):
            print(f'[stage {_tag}] design {_csv} is present but unusable: {_e}')
# STAGEW_CSV=<design csv> (with STAGEW_DATA) registers the wide coupling scan as stage W: the
# coupling alone over a wide range, the inputs and observables of Stage A, the box from the design.
if os.environ.get('STAGEW_CSV'):
    STAGES['W'] = _stage_from_csv(os.environ.get('STAGEW_DATA', 'data_widebox'), os.environ['STAGEW_CSV'],
                                  ('alphas',), flavor=False, flav_obs=())
# LADDER_REF_RUNS=<run ids, comma separated> draws the pooled reference from those training runs
# only, and LADDER_NREF_TOTAL=<n> fixes its total size (n divided equally among the runs that
# supply it), so references of different composition compare at the same statistics. Both need
# LADDER_LOWMEM=1 (per-run reference draws). Unset, the reference is NREF_PER events of every
# training run, as published.
REF_RUNS = [int(x) for x in os.environ.get('LADDER_REF_RUNS', '').split(',') if x.strip()]
NREF_TOTAL = int(os.environ.get('LADDER_NREF_TOTAL', '0'))


def build_feats(p, mask, flavor, eps=1e-6):
    cos = p[..., 1]; phi = p[..., 2]; z = p[..., 0]
    cols = [cos, phi, np.log(np.clip(z, eps, None)), np.log(np.clip(1 - cos**2 + eps, eps, None))]
    if flavor:
        # FEATS='mass' drops the two signed species tags and keeps only log10 m, testing
        # whether the mass column alone carries the species information they encode.
        cols += [p[..., 3]] if FEATS == 'mass' else [p[..., 3], p[..., 4], p[..., 5]]
    feats = np.stack(cols, -1) * mask[..., None]
    return torch.tensor(feats.astype(np.float32)), torch.tensor(mask.astype(np.float32))


def fit_feature_norm(fs, ms, max_ev=4000):
    """Per-feature mean and standard deviation over REAL particles, pooled across runs.

    The published PFN uses ReLU with he_uniform initialization, which assumes standardized
    inputs. Our raw features are not: log z reaches about -10 and log sin^2(theta) further, and
    feeding those to the published architecture trains badly (measured: closure stuck near 2.1
    instead of converging to 1). The old bespoke network used SiLU and a narrow latent, which
    tolerated the raw scale, which is why this only surfaced on adopting the standard one.

    The statistics MUST be pooled over all runs and applied identically. Normalizing each run
    against its own mean would remove exactly the between-run differences that carry the
    parameter dependence the classifier is meant to learn."""
    C = fs[0].shape[-1]
    tot = torch.zeros(C, dtype=torch.float64); tot2 = torch.zeros(C, dtype=torch.float64); n = 0.0
    for f, m in zip(fs, ms):
        sel = m[:max_ev].bool()
        v = f[:max_ev][sel].double()
        tot += v.sum(0); tot2 += (v*v).sum(0); n += v.shape[0]
    mu = tot/n; sd = torch.sqrt(torch.clamp(tot2/n - mu*mu, min=1e-12))
    return mu.float(), sd.float()


def apply_feature_norm(f, m, mu, sd):
    """Standardize, then re-zero the padded slots so pooling still ignores them."""
    return ((f - mu)/sd) * m.unsqueeze(-1)


# D4 at score time (score_obs.py): BEAM_PHOTONS=remove takes the beam photons out of the
# observables computed here from all kept particles (the kaon fraction, the multiplicity) and makes
# run_stage read only photon-free shapes files. Unset (keep), everything is as published.
try:
    import score_obs as _SO
except ImportError:
    _SO = None
    if (os.environ.get('BEAM_PHOTONS') or 'keep') != 'keep':
        raise SystemExit('BEAM_PHOTONS is set, but score_obs.py is not next to r2_ladder.py')


def strange_frac(p, mask):
    if _SO is not None and _SO.REMOVE:
        return _SO.strange_frac(p, mask)          # the beam photons leave the denominator
    lm = p[..., 3]; m = mask.astype(bool); ink = ((lm > -0.36) & (lm < -0.20)) & m
    return ink.sum(1) / np.maximum(m.sum(1), 1)


# Published Particle Flow Network hyperparameters (Komiske, Metodiev, Thaler, 1810.05165),
# as documented for the energyflow package: Phi and F layer sizes, ReLU activations on every
# layer including the latent, he_uniform initialization. The latent dimension is the last
# entry of PHI_SIZES. These are NOT tuned here; they are the published values.
PHI_SIZES = (100, 100, 256)
F_SIZES = (100, 100, 100)
# The activation is a documented argument of the energyflow PFN (Phi_acts / F_acts); ReLU is
# the package default but swish/SiLU is supported. It is selected here by closure, not invented.
ACT_NAME = os.environ.get('LADDER_ACT', 'relu')
_ACTS = {'relu': nn.ReLU, 'silu': nn.SiLU, 'gelu': nn.GELU}

# ---------------------------------------------------------------------------------------
# Options that address the event-side collapse of a(Phi). EVERY default below reproduces the
# published behaviour bit for bit, in the same style as LADDER_K / LADDER_SEED_OFFSET.
#
# LADDER_ADDITIVE=1 makes the two rank-one pieces that the score expansion says the log ratio
# carries ANYWAY explicit:  f = <a(Phi), b(theta)> + g(Phi) + c(theta).  g is the
# theta-independent event offset (the pooled mixture reference is not any single theta) and c
# is the event-independent normalization.  It is implemented by widening A and B by ONE output
# each and contracting the extra pair against a constant 1, so the bilinear part is still
# exactly K-dimensional and nothing else in the network changes.
ADDITIVE = os.environ.get('LADDER_ADDITIVE', '0') == '1'
# LADDER_PHI_NORM=ln puts a LayerNorm before every activation of the PER-PARTICLE map, so its
# pre-activations cannot drift into the region where SiLU and its derivative both vanish.
PHI_NORM = os.environ.get('LADDER_PHI_NORM', 'none')
# LADDER_HEAD_NORM=ln does the same inside the head A that turns the pooled embedding into
# a(Phi). This is the one aimed at the measured failure: pooling is a SUM over ~44 particles,
# so A's first layer receives pre-activations with a standard deviation near 20 instead of the
# unit scale he_uniform assumes, and that layer dies of SiLU saturation. It is applied to A
# only, never to B: B reads standardized theta of order one and has no such problem, and
# leaving it a plain MLP keeps the exported B weights in the Linear-only format every
# downstream reader (ab_analysis, reeval_bins, wave2_cond, ...) already understands.
HEAD_NORM = os.environ.get('LADDER_HEAD_NORM', 'none')
# LADDER_INIT_GAIN scales the he_uniform weights of the per-particle map at initialization.
INIT_GAIN = float(os.environ.get('LADDER_INIT_GAIN', '1.0'))
# LADDER_EMB_SCALE divides the POOLED embedding by a constant before the head reads it. Pooling
# is a SUM over ~44 particles, so E is ~20x larger than the unit-scale input he_uniform assumes,
# and the head's first layer starts with a large fraction of its units already in the region
# where SiLU and its derivative both vanish. This is a pure rescaling: the head's first layer is
# linear, so the constant can be absorbed into its weights and the function class is UNCHANGED.
# 'auto' measures the constant at initialization so that the head's first-layer pre-activations
# have unit standard deviation, which is the same standardization fit_feature_norm already
# applies to the raw inputs, applied one level later where sum pooling undoes it.
EMB_SCALE = os.environ.get('LADDER_EMB_SCALE', '1.0')
EMB_SCALE = EMB_SCALE if EMB_SCALE == 'auto' else float(EMB_SCALE)
# LADDER_WD > 0 switches Adam for AdamW with that decoupled weight decay. An L2 penalty on both
# factors of a bilinear form has a genuine restoring force along the scale degeneracy: at fixed
# product |a||b| it is minimized at |a| = |b|, which is exactly the direction that drifts.
WD = float(os.environ.get('LADDER_WD', '0.0'))


def _mlp(inp, sizes, out=None, norm='none'):
    """Dense stack with the configured activation after every listed layer, optional linear
    output layer. `norm='ln'` inserts a LayerNorm between each Linear and its activation."""
    Act = _ACTS[ACT_NAME]
    layers = []; d = inp
    for h in sizes:
        layers += [nn.Linear(d, h)]
        if norm == 'ln':
            layers += [nn.LayerNorm(h)]
        layers += [Act()]; d = h
    if out is not None:
        layers += [nn.Linear(d, out)]
    return nn.Sequential(*layers), d


class CondPFN(nn.Module):
    """The standard PFN of Komiske, Metodiev and Thaler, with one stated deviation.

    Event side: a per-particle network Phi, masked SUM pooling over particles, then the
    downstream network F, at the published sizes (100,100,256) and (100,100,100) with ReLU and
    he_uniform initialization. The energyflow package implements exactly this, but its
    architectures require a TensorFlow/Keras backend that is not installed here, and more
    importantly its PFN emits a single classification output.

    Deviation: F's final layer emits K numbers which are contracted with a parameter network
    b(theta), because one network has to serve every theta rather than one network per
    parameter point. The event side never sees theta, so a(Phi) is computed once per event and
    the weights at any new theta cost one K-term inner product per event (bench_cost.py). The
    score expansion of the log ratio says how large K must be, and the K-scan measures it. That
    low rank is a property of the ratio, which the concatenation networks of concat_baseline.py
    show as well (dctr_rank.py). No published package provides a theta-conditioned PFN."""
    def __init__(s, C, ntheta, K=24, phi_sizes=PHI_SIZES, f_sizes=F_SIZES,
                 additive=None, phi_norm=None, init_gain=None, head_norm=None, emb_scale=None):
        super().__init__()
        es = EMB_SCALE if emb_scale is None else emb_scale
        s.emb_auto = (es == 'auto')
        s.emb_scale = 1.0 if s.emb_auto else float(es)
        # None means "take the module-level default", which is the env flag, which defaults to
        # the published behaviour. Passing them explicitly lets a sweep vary them in-process.
        s.additive = ADDITIVE if additive is None else bool(additive)
        s.phi_norm = PHI_NORM if phi_norm is None else phi_norm
        s.head_norm = HEAD_NORM if head_norm is None else head_norm
        gain = INIT_GAIN if init_gain is None else float(init_gain)
        s.K = K
        s.phi, L = _mlp(C, phi_sizes, norm=s.phi_norm)
        nout = K + 1 if s.additive else K
        s.A, _ = _mlp(L, f_sizes, nout, norm=s.head_norm)
        s.B, _ = _mlp(ntheta, f_sizes, nout)
        s.latent = L
        for mod in s.modules():
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_uniform_(mod.weight, nonlinearity='relu')   # he_uniform
                nn.init.zeros_(mod.bias)
        if gain != 1.0:
            with torch.no_grad():
                for mod in s.phi.modules():
                    if isinstance(mod, nn.Linear):
                        mod.weight.mul_(gain)
    def emb(s, f, m):
        # Lazy autoscale: satellite trainers (rank scan, wide box, showers, disjoint halves)
        # build CondPFN directly and never call autoscale(), so under LADDER_EMB_SCALE=auto the
        # first batch fixes the constant here. Deterministic given the batch stream, a no-op
        # once set, and identical in effect to the explicit call in run_stage.
        if s.emb_auto and s.emb_scale == 1.0:
            s.autoscale(f, m)
        B, P, _ = f.shape
        E = (s.phi(f.reshape(B*P, -1)).reshape(B, P, -1) * m.unsqueeze(-1)).sum(1)
        return E if s.emb_scale == 1.0 else E/s.emb_scale
    @torch.no_grad()
    def autoscale(s, f, m):
        """Fix emb_scale ONCE, at initialization, so the head's first layer sees pre-activations
        of unit standard deviation. Computes the RAW pooled embedding inline rather than through
        emb(), which under lazy triggering would recurse. Idempotent: emb_auto drops after the
        first call, so later calls (or the explicit one in run_stage) return the stored scale."""
        if not s.emb_auto: return s.emb_scale
        B, P, _ = f.shape
        E = (s.phi(f.reshape(B*P, -1)).reshape(B, P, -1) * m.unsqueeze(-1)).sum(1)
        lin0 = [l for l in s.A if isinstance(l, nn.Linear)][0]
        s.emb_scale = float(lin0(E).std())
        s.emb_auto = False
        return s.emb_scale
    def f_from(s, E, th):
        return s.f_from_a(s.A(E), th)
    def f_from_a(s, a, th):
        """The log ratio from the event vectors a(Phi) already computed."""
        b = s.B(th)
        if s.additive:
            # <a, b> + g(Phi) + c(theta), i.e. the augmented vectors [a, g, 1] and [b, 1, c]
            return (a[..., :s.K]*b[..., :s.K]).sum(-1) + a[..., s.K] + b[..., s.K]
        return (a*b).sum(-1)


class MixturePFN(CondPFN):
    """EXACT MIXTURE HEAD for two generators with their own parameters and a mixing fraction.

    theta = (theta_S, theta_H, f), the two generators' parameters followed by the mixing
    fraction. Each generator gets its own bilinear log ratio to the
    common pooled reference, l_k = <a(Phi), b_k(theta_k)>, on a SHARED event map, and the
    mixture q = (1-f) q_S + f q_H enters the logit analytically,
        f_total = log[(1-f) e^{l_S} + f e^{l_H}],
    so nothing is learned in f, the f-derivative is exact, d/dtheta_H vanishes identically at
    f = 0 (and d/dtheta_S at f = 1), and w <= M holds for every f because the mixture is a
    convex combination of pool components. A generic head must learn log(1-f+f e^Delta) in f,
    which is not low rank near the endpoints, and it failed at d = 7 (stageDM.json, 2.0-2.2).
    The fraction f is standardized like every other component, norm (0.5, 0.5).

    The block sizes are NOT fixed. They default to an equal split of the parameters either
    side of the fraction, which reproduces the published seven-parameter mixture exactly at
    three and three, and LADDER_MIX_SPLIT="nS,nH" sets them when the two generators carry
    different numbers of parameters. This used to be written in as literal slices, which is
    why a seventeen-parameter mixture stopped at the assertion below rather than training."""
    def __init__(s, C, ntheta, K=24, **kw):
        env = os.environ.get('LADDER_MIX_SPLIT', '')
        if env:
            nS, nH = (int(x) for x in env.split(','))
        else:
            nS = nH = (ntheta - 1)//2
        assert nS + nH + 1 == ntheta, (
            f'mixture blocks {nS} + {nH} + 1 do not make {ntheta} parameters. Set '
            f'LADDER_MIX_SPLIT="nS,nH" when the two generators differ in size.')
        assert nS > 0 and nH > 0, f'both blocks must be non-empty, got {nS} and {nH}'
        super().__init__(C, nS, K, **kw)
        assert not s.additive, 'additive offsets are not supported by the mixture head'
        s.BH, _ = _mlp(nH, F_SIZES, K)
        for mod in s.BH.modules():
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_uniform_(mod.weight, nonlinearity='relu'); nn.init.zeros_(mod.bias)
        s.ntheta = ntheta
        s.nS, s.nH = nS, nH
    def f_from_a(s, a, th):
        lS = (a*s.B(th[..., :s.nS])).sum(-1)
        lH = (a*s.BH(th[..., s.nS:s.nS + s.nH])).sum(-1)
        f = (0.5 + 0.5*th[..., -1]).clamp(0.0, 1.0)
        return torch.logaddexp(torch.log1p(-f) + lS, torch.log(f) + lH)


class GeoMixturePFN(MixturePFN):
    """MULTIPLICATIVE MIXTURE HEAD: q = q_S^(1-f) q_H^f up to normalization, so the log ratio is
    linear in the fraction, f_total = (1 - f) l_S + f l_H = <a(Phi), (1-f) b_S + f b_H>. Everything
    stays an inner product with the stored a(Phi), the derivative in f is l_H - l_S, and at f = 0
    and f = 1 the head is exactly one generator. No generator produces the interpolation between
    the ends, so it is trained on pure runs only (LADDER_TARGET_PURE=1)."""
    def f_from_a(s, a, th):
        lS = (a*s.B(th[..., :s.nS])).sum(-1)
        lH = (a*s.BH(th[..., s.nS:s.nS + s.nH])).sum(-1)
        f = (0.5 + 0.5*th[..., -1]).clamp(0.0, 1.0)
        return (1.0 - f)*lS + f*lH


class Geo3MixturePFN(CondPFN):
    """THREE-GENERATOR MULTIPLICATIVE HEAD (lmx_pythia): theta = (theta_S, theta_H, theta_P, x_H, x_P), each
    generator its own parameter network on the SHARED event map a(Phi), and the log ratio
        f = (1 - x_H - x_P) <a, b_S(theta_S)> + x_H <a, b_H(theta_H)> + x_P <a, b_P(theta_P)>,
    so at the corners of the simplex (the pure runs, the only classifier targets) it is exactly one
    generator, as GeoMixturePFN is for two. x_H and x_P are standardized like the two-generator fraction,
    norm (0.5, 0.5) each. Block sizes from LADDER_MIX_SPLIT3="nS,nH,nP"."""
    def __init__(s, C, ntheta, K=24, **kw):
        nS, nH, nP = (int(x) for x in os.environ['LADDER_MIX_SPLIT3'].split(','))
        assert nS + nH + nP + 2 == ntheta, f'blocks {nS}+{nH}+{nP}+2 do not make {ntheta} parameters'
        super().__init__(C, nS, K, **kw)
        assert not s.additive, 'additive offsets are not supported by the mixture head'
        s.BH, _ = _mlp(nH, F_SIZES, K)
        s.BP, _ = _mlp(nP, F_SIZES, K)
        for net in (s.BH, s.BP):
            for mod in net.modules():
                if isinstance(mod, nn.Linear):
                    nn.init.kaiming_uniform_(mod.weight, nonlinearity='relu'); nn.init.zeros_(mod.bias)
        s.ntheta = ntheta
        s.nS, s.nH, s.nP = nS, nH, nP
    def f_from_a(s, a, th):
        lS = (a*s.B(th[..., :s.nS])).sum(-1)
        lH = (a*s.BH(th[..., s.nS:s.nS + s.nH])).sum(-1)
        lP = (a*s.BP(th[..., s.nS + s.nH:s.nS + s.nH + s.nP])).sum(-1)
        xH = (0.5 + 0.5*th[..., -2]).clamp(0.0, 1.0)
        xP = (0.5 + 0.5*th[..., -1]).clamp(0.0, 1.0)
        return (1.0 - xH - xP)*lS + xH*lH + xP*lP


HEAD_KIND = os.environ.get('LADDER_HEAD_KIND', 'cond')    # 'cond' (published), 'mixture' or 'geometric'
MIXTURE_KINDS = ('mixture', 'geometric', 'concat_geometric', 'concat_geometric_sep', 'concat_late_geometric',
                 'geometric3', 'concat_geometric3', 'concat_late_geometric3')
# 'concat' (one generator) and 'concat_geometric' (the multiplicative mixture) train the
# concatenation network of DCTR, theta appended to every particle, through exactly the same data,
# fit split, bootstrap members, reference, checkpoint selection, temperature and closure as the
# factorized heads, so the two networks differ only in the function class.
# g3sec3 (lmx_runs/g3sec3/dctr): 'concat_geometric3' and 'concat_late_geometric3' are the same two networks
# for the three-generator mixture of geometric3 (ConcatGeo3Mixture, LateGeo3Mixture below).
CONCAT_KINDS = ('concat', 'concat_geometric', 'concat_geometric_sep', 'concat_late_geometric',
                'concat_geometric3', 'concat_late_geometric3')
CONCAT = HEAD_KIND in CONCAT_KINDS
# ARCH (lmx_runs/arch, answers to the review): 'concat_late_geometric' is the late-fusion network of
# Fig. cost (theta joins after the sum over particles, as concat_baseline.LatePFN in the mixture form of
# bench_cost_final.py), trained and scored through exactly the recipe of the other two networks. It is
# exported and loaded like a concatenation network (the whole model in _concat.pt), but its reference side
# is theta-free: embeddings() stores each member's pooled features once and the head runs per theta.
# 'concat_geometric_sep' is the DCTR mixture with two separate concatenation networks, one per generator
# (no generator label, no shared weights), on the same pooled reference.
LATE = HEAD_KIND in ('concat_late_geometric', 'concat_late_geometric3')
# LADDER_SCORE_FROM=<output/models/..._trunk.pt or ..._concat.pt> scores an ensemble that was
# already trained instead of training one: the data, reference, feature standardization and
# held-out split are rebuilt exactly as in training (all deterministic), the saved members and
# their pooled-sum scales are loaded, and the closure is reported at the temperature fixed in
# training. Pointing the data at a held-out set with more events gives the sharper test with
# the same estimator. Nothing is exported.
SCORE_FROM = os.environ.get('LADDER_SCORE_FROM', '')
# LADDER_SCORE_T (with LADDER_SCORE_FROM): the temperature of the scoring. 'trained', the default, is
# the one stored with the model, as published. 'refit' fits it again on the stop split by the
# training run's own procedure (fit_temperature, the same objective and grid), for observables that
# changed (D11), and writes it to T_DIR/<model>.json when T_DIR is set; 'table' reads it from there
# (the strict test of a model refitted on its standard test); a number is used as given.
SCORE_T_MODE = os.environ.get('LADDER_SCORE_T', 'trained')
# LADDER_SCORE_LIGHT=1 (with LADDER_SCORE_FROM, LADDER_LOWMEM=1 and LADDER_MMAP=1): build the features
# of the training runs only where a scoring reads them, the reference draw (rounded to float16 as
# the memory map stores it) and the first 4000 events of each run (the standardization), and keep no
# particles of the held-out runs. The same numbers as the memory-map path, bit for bit, without
# writing a memory map of every training run or holding the held-out particles.
SCORE_LIGHT = os.environ.get('LADDER_SCORE_LIGHT', '') == '1'
# LADDER_PATIENCE=<steps> ends training once the stop-split width has not improved for that many
# steps (the selected checkpoint is unchanged whenever no later improvement would have come after
# such a stretch). 0, the default, trains the full budget.
PATIENCE = int(os.environ.get('LADDER_PATIENCE', '0'))
# LADDER_RESUME=<file> writes the whole training state (members, optimizers, schedules, the
# draw generators, the trajectory and the best snapshot) to <file> at every checkpoint, and a job
# that finds the file continues from its last checkpoint. A budget longer than one queue slot
# then runs as a chain of jobs and trains as one job would. Unset, nothing is written or read.
RESUME = '' if SCORE_FROM else os.environ.get('LADDER_RESUME', '')
# g3sec3/dctr (h200preq preempts with requeue, 30 s grace): with LADDER_RESUME, LADDER_RESUME_EVERY=<n> also writes
# the file every n steps of a member inside a segment (the members of a segment train one after another), and SIGTERM
# writes it at the next step and exits (code 75); before training starts SIGTERM exits at once. The file then records
# each member's own step in the segment (mstep), and a job that finds it continues every member from there without
# repeating the segment's revive check, so the training is the one an uninterrupted job makes. The file is also
# written once a segment is trained, before its closure check. LADDER_TEST_STOP=<member>:<step> stops there as
# SIGTERM would (the smoke test of the resume). LADDER_STAGE_THREADS=<n> stages n runs at once (_stage_one).
RESUME_EVERY = int(os.environ.get('LADDER_RESUME_EVERY', '0'))
TEST_STOP = os.environ.get('LADDER_TEST_STOP', '')
STAGE_THREADS = int(os.environ.get('LADDER_STAGE_THREADS', '1'))
_STOP, _TRAINING = [], []
if RESUME:
    import signal as _signal
    def _on_term(signum, frame):
        if not _TRAINING:
            print('SIGTERM before training: exit', flush=True); os._exit(143)
        _STOP.append(signum)
    _signal.signal(_signal.SIGTERM, _on_term)
# g3sec3/dctr map cache, LADDER_MAP_CACHE=ROOT (with LADDER_MMAP=1 and LADDER_LOWMEM=1; never in a scoring): what the
# staging keeps of each TRAINING run (its float16 feature map and mask, its reference draw with the draw's particles,
# its observables) and the pooled feature standardization are stored once per node under ROOT/KEY, where KEY is the
# sha256 of everything the staging of those runs reads or is told (the event and shapes files by path, size and
# mtime, the training runs in order, flavour, observables, the beam-photon rule and its code, the reference draw
# sizes, the code of the features). A later start with the same KEY reads that instead of staging the training runs
# again; the held runs are staged as before. The first start builds it into ROOT/KEY.tmp.JOB holding an exclusive
# flock on ROOT/KEY.lock, writes FOOTER.json (every file with its size) last, renames the directory to ROOT/KEY and
# keeps a shared lock while it trains; others wait for the exclusive lock, then reuse. Reuse needs the footer and
# every file at its recorded size, else the copy is rebuilt (only under the exclusive lock, so never while in use).
# LADDER_MAP_CACHE_NEED_GB is the map's size and LADDER_MAP_CACHE_CAP_GB the most ROOT may hold: when the disk has
# less than NEED + 20 GB free or ROOT would pass CAP, nothing is cached and the run stages into LADDER_MMAP_DIR as
# before. The result of a training is the same bit for bit with or without the cache (jobs/test_mapcache.sh).
MAP_CACHE = os.environ.get('LADDER_MAP_CACHE', '')
MAP_CACHE_NEED_GB = float(os.environ.get('LADDER_MAP_CACHE_NEED_GB', '150'))
MAP_CACHE_CAP_GB = float(os.environ.get('LADDER_MAP_CACHE_CAP_GB', '300'))
MAP_CACHE_FORMAT = 1


class MapCache:
    """One cached staging, ROOT/KEY (see LADDER_MAP_CACHE). acquire() returns 'reuse' (shared lock held), 'build'
    (exclusive lock held; write into self.tmp, then commit()) or None (no cache)."""

    def __init__(self, root, key, tag):
        self.root, self.key, self.tag = root, key, tag
        self.dir = f'{root}/{key}'; self.tmp = None; self.fd = None

    def valid(self):
        try:
            ft = json.load(open(f'{self.dir}/FOOTER.json'))
            if ft.get('key') != self.key or ft.get('format') != MAP_CACHE_FORMAT:
                return False
            return all(os.path.getsize(f'{self.dir}/{n}') == s for n, s in ft['files'].items())
        except (OSError, ValueError, KeyError):
            return False

    def attach(self):
        """a scoring: reuse a valid copy under a shared lock, never wait for one nor build it"""
        import fcntl
        if not os.path.exists(f'{self.dir}.lock'):
            return False
        self.fd = os.open(f'{self.dir}.lock', os.O_RDWR)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:                                # being built right now
            os.close(self.fd); self.fd = None; return False
        if self.valid():
            print(f'[{self.tag}] map cache: scoring reuses {self.dir}', flush=True)
            return True
        fcntl.flock(self.fd, fcntl.LOCK_UN); os.close(self.fd); self.fd = None
        return False

    def acquire(self):
        import fcntl, shutil, glob as _glob
        os.makedirs(self.root, exist_ok=True)
        self.fd = os.open(f'{self.dir}.lock', os.O_RDWR | os.O_CREAT, 0o600)
        t0 = _time.time()
        fcntl.flock(self.fd, fcntl.LOCK_SH)           # waits while another job builds it
        if self.valid():
            print(f'[{self.tag}] map cache: reusing {self.dir} (waited {_time.time() - t0:.0f} s)', flush=True)
            return 'reuse'
        fcntl.flock(self.fd, fcntl.LOCK_EX)           # converting drops the shared lock first, so check again
        if self.valid():
            fcntl.flock(self.fd, fcntl.LOCK_SH)
            print(f'[{self.tag}] map cache: reusing {self.dir}, built meanwhile (waited {_time.time() - t0:.0f} s)',
                  flush=True)
            return 'reuse'
        # this job alone holds the lock: an invalid copy and the temporaries of builds that died go
        for x in [self.dir] + _glob.glob(f'{self.dir}.tmp.*'):
            if os.path.exists(x):
                print(f'[{self.tag}] map cache: removing {x} (incomplete or invalid)', flush=True)
                shutil.rmtree(x, ignore_errors=True)
        st = os.statvfs(self.root); free = st.f_bavail*st.f_frsize/1e9
        used = sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(self.root) for f in fs)/1e9
        if free < MAP_CACHE_NEED_GB + 20 or used + MAP_CACHE_NEED_GB > MAP_CACHE_CAP_GB:
            print(f'[{self.tag}] map cache: not cached ({self.root}: {free:.0f} GB free, holds {used:.0f} GB; '
                  f'the map needs {MAP_CACHE_NEED_GB:.0f} GB + 20, cap {MAP_CACHE_CAP_GB:.0f} GB)', flush=True)
            fcntl.flock(self.fd, fcntl.LOCK_UN); os.close(self.fd); self.fd = None
            return None
        self.tmp = f'{self.dir}.tmp.{os.environ.get("SLURM_JOB_ID", "x")}_{os.getpid()}'
        os.makedirs(self.tmp)
        print(f'[{self.tag}] map cache: building {self.dir} ({free:.0f} GB free, root holds {used:.0f} GB)', flush=True)
        return 'build'

    def commit(self):
        import fcntl
        files = {n: os.path.getsize(f'{self.tmp}/{n}') for n in sorted(os.listdir(self.tmp))}
        for n in files:                              # the data on disk before the footer that vouches for it
            _fd = os.open(f'{self.tmp}/{n}', os.O_RDONLY); os.fsync(_fd); os.close(_fd)
        with open(f'{self.tmp}/FOOTER.json.part', 'w') as fh:
            json.dump(dict(key=self.key, format=MAP_CACHE_FORMAT, files=files, total_bytes=sum(files.values()),
                           job=os.environ.get('SLURM_JOB_ID'), host=os.uname().nodename,
                           made=_time.strftime('%Y-%m-%d %H:%M:%S')), fh)
            fh.flush(); os.fsync(fh.fileno())
        os.rename(f'{self.tmp}/FOOTER.json.part', f'{self.tmp}/FOOTER.json')
        os.rename(self.tmp, self.dir)
        _dfd = os.open(self.root, os.O_RDONLY); os.fsync(_dfd); os.close(_dfd)
        fcntl.flock(self.fd, fcntl.LOCK_SH)
        print(f'[{self.tag}] map cache: built {self.dir}, {len(files)} files, {sum(files.values())/1e9:.1f} GB',
              flush=True)
        print(f'[{self.tag}] memory map in {self.dir}', flush=True)


def map_cache_key(cfg, data, ref_from, nref_per, remove):
    """sha256 of everything the staging of the training runs depends on (MapCache)."""
    import hashlib, inspect
    def st(p):
        s = os.stat(p); return [os.path.realpath(p), s.st_size, s.st_mtime_ns]
    _so = None
    if _SO is not None:
        _so = hashlib.sha256(open(_SO.__file__, 'rb').read()).hexdigest()
    spec = dict(format=MAP_CACHE_FORMAT, data=os.path.realpath(data), train=[int(r) for r in cfg['train']],
                files=[st(f'{data}/particles_full_{r:04d}.npz') + st(f'{data}/shapes_run_{r:04d}.csv')
                       for r in cfg['train']],
                flavor=bool(cfg['flavor']), feats=FEATS, obs=list(cfg['obs']), flav_obs=list(cfg['flav_obs']),
                remove=bool(remove), score_obs=_so, ref_from=[int(r) for r in ref_from], nref_per=int(nref_per),
                code=[inspect.getsource(f) for f in (build_feats, strange_frac, fit_feature_norm)],
                numpy=np.__version__)
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:32]


# LADDER_GPU_FETCH=1 (with LADDER_MMAP=1) moves each gathered float16 batch to the device before
# the float32 standardization instead of after it. The arithmetic is the same and the result is
# bitwise equal to the CPU path (checked on an H200), only faster when the CPU is the bottleneck.
GPU_FETCH = os.environ.get('LADDER_GPU_FETCH', '') == '1'
TARGET_PURE = os.environ.get('LADDER_TARGET_PURE', '') == '1'
FIT_FRAC = float(os.environ.get('LADDER_FIT_FRAC', '0'))
BOOTSTRAP = os.environ.get('LADDER_BOOTSTRAP', '') == '1'


def fit_split(rid, n, ref_idx, frac):
    """(fit indices, training indices) of one run: the fit set is a fixed fraction of the run's
    NON-reference events, drawn with the run's own seed, and the training set is everything else
    (reference events included, as in the published recipe). Shared with wifi_embed.py."""
    nonref = np.setdiff1d(np.arange(n), ref_idx)
    perm = np.random.default_rng(70000 + rid).permutation(len(nonref))
    nfit = int(round(frac*n))
    fit = np.sort(nonref[perm[:nfit]])
    return fit, np.setdiff1d(np.arange(n), fit)


def bootstrap_idx(member, rid, train_idx):
    """The bootstrap resample of one run's training events for one ensemble member."""
    g = np.random.default_rng(80000 + 100000*member + rid)
    return np.sort(g.choice(train_idx, len(train_idx), replace=True))


class ConcatPFN(nn.Module):
    """The concatenation network of DCTR: theta appended to every particle's features, the PFN
    sizes of CondPFN (Phi: (C + d) -> 100 -> 100 -> 256, masked sum, F: 256 -> 100 -> 100 -> 100
    -> 1), he_uniform initialization and the same pooled-sum scaling. The event side depends on
    theta, so emb() passes the particles through and f_from() runs the whole network; run_stage
    evaluates it on the reference once per theta (see _concat_logits)."""
    def __init__(s, C, ntheta, K=None):
        super().__init__()
        s.phi, L = _mlp(C + ntheta, PHI_SIZES)
        s.head, _ = _mlp(L, F_SIZES, 1)
        s.ntheta = ntheta; s.additive = False
        s.emb_auto = (EMB_SCALE == 'auto')
        s.emb_scale = 1.0 if s.emb_auto else float(EMB_SCALE)
        for mod in s.modules():
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_uniform_(mod.weight, nonlinearity='relu'); nn.init.zeros_(mod.bias)
    def pooled(s, f, m, th):
        B, P, _ = f.shape
        x = torch.cat([f, th.unsqueeze(1).expand(B, P, th.shape[-1])], dim=-1)
        return (s.phi(x.reshape(B*P, -1)).reshape(B, P, -1) * m.unsqueeze(-1)).sum(1)
    @torch.no_grad()
    def autoscale(s, f, m, th=None):
        """Fix emb_scale once, at initialization, at the centre of the box (theta = 0 in the
        standardized coordinates), so the head's first layer sees unit-variance inputs."""
        if not s.emb_auto: return s.emb_scale
        if th is None: th = f.new_zeros(f.shape[0], s.ntheta)
        lin0 = [l for l in s.head if isinstance(l, nn.Linear)][0]
        s.emb_scale = float(lin0(s.pooled(f, m, th)).std()); s.emb_auto = False
        return s.emb_scale
    def forward(s, f, m, th):
        if s.emb_auto: s.autoscale(f, m)
        E = s.pooled(f, m, th)
        return s.head(E if s.emb_scale == 1.0 else E/s.emb_scale).squeeze(-1)
    def emb(s, f, m):
        return (f, m)
    def f_from(s, E, th):
        return s.forward(E[0], E[1], th)


class ConcatGeoMixture(nn.Module):
    """The multiplicative mixture on the concatenation network, as GeoMixturePFN on the factorized
    one: one network g sees a generator's own parameters, zero-padded to the larger block, and a
    one-hot generator label, and log w = (1 - f) g(Phi; theta_S, S) + f g(Phi; theta_H, H)."""
    def __init__(s, C, ntheta, K=None):
        super().__init__()
        env = os.environ.get('LADDER_MIX_SPLIT', '')
        nS, nH = (int(x) for x in env.split(',')) if env else ((ntheta - 1)//2, (ntheta - 1)//2)
        assert nS + nH + 1 == ntheta, f'mixture blocks {nS} + {nH} + 1 do not make {ntheta} parameters'
        s.nS, s.nH, s.npad, s.ntheta = nS, nH, max(nS, nH), ntheta
        s.g = ConcatPFN(C, s.npad + 2); s.additive = False
    @property
    def emb_auto(s): return s.g.emb_auto
    @property
    def emb_scale(s): return s.g.emb_scale
    def _arg(s, t, k):
        lab = t.new_zeros(t.shape[0], 2); lab[:, k] = 1.0
        return torch.cat([t, t.new_zeros(t.shape[0], s.npad - t.shape[1]), lab], dim=1)
    @torch.no_grad()
    def autoscale(s, f, m):
        return s.g.autoscale(f, m, s._arg(f.new_zeros(f.shape[0], s.nS), 0))
    def forward(s, f, m, th):
        lS = s.g(f, m, s._arg(th[:, :s.nS], 0)); lH = s.g(f, m, s._arg(th[:, s.nS:s.nS + s.nH], 1))
        fr = (0.5 + 0.5*th[:, -1]).clamp(0.0, 1.0)
        return (1.0 - fr)*lS + fr*lH
    def emb(s, f, m):
        return (f, m)
    def f_from(s, E, th):
        return s.forward(E[0], E[1], th)


def _mix_split(ntheta):
    env = os.environ.get('LADDER_MIX_SPLIT', '')
    nS, nH = (int(x) for x in env.split(',')) if env else ((ntheta - 1)//2, (ntheta - 1)//2)
    assert nS + nH + 1 == ntheta, f'mixture blocks {nS} + {nH} + 1 do not make {ntheta} parameters'
    return nS, nH


class ConcatGeoMixtureSep(nn.Module):
    """ARCH: the multiplicative mixture on TWO concatenation networks, gS on the Sherpa block and gH on
    the Herwig block, log w = (1 - f) gS(Phi; theta_S) + f gH(Phi; theta_H). No label and no shared
    weights, so each network learns one generator, as in the single-generator stages E and F, but against
    the pooled reference of both. One embedding scale serves both networks (fixed at initialization from
    gS at the centre of its box; a pure rescaling of the pooled sum, so the function class is unchanged).
    At f = 0 or 1 (every training run and held point of the pure-run protocol) only the network with a
    nonzero coefficient is evaluated, which changes no value and no gradient."""
    def __init__(s, C, ntheta, K=None):
        super().__init__()
        s.nS, s.nH = _mix_split(ntheta); s.ntheta = ntheta
        s.gS = ConcatPFN(C, s.nS); s.gH = ConcatPFN(C, s.nH); s.additive = False
    @property
    def emb_auto(s): return s.gS.emb_auto
    @emb_auto.setter
    def emb_auto(s, v): s.gS.emb_auto = v; s.gH.emb_auto = v
    @property
    def emb_scale(s): return s.gS.emb_scale
    @emb_scale.setter
    def emb_scale(s, v): s.gS.emb_scale = v; s.gH.emb_scale = v
    @torch.no_grad()
    def autoscale(s, f, m):
        sc = s.gS.autoscale(f, m, f.new_zeros(f.shape[0], s.nS))
        s.gH.emb_scale = sc; s.gH.emb_auto = False
        return sc
    def forward(s, f, m, th):
        if s.emb_auto: s.autoscale(f, m)
        fr = (0.5 + 0.5*th[:, -1]).clamp(0.0, 1.0)
        if bool((fr == 0).all()):
            return s.gS(f, m, th[:, :s.nS])
        if bool((fr == 1).all()):
            return s.gH(f, m, th[:, s.nS:s.nS + s.nH])
        return (1.0 - fr)*s.gS(f, m, th[:, :s.nS]) + fr*s.gH(f, m, th[:, s.nS:s.nS + s.nH])
    def emb(s, f, m):
        return (f, m)
    def f_from(s, E, th):
        return s.forward(E[0], E[1], th)


class LateGeoMixture(nn.Module):
    """ARCH: the late-fusion network of Fig. cost in the multiplicative mixture, as concat_baseline.LatePFN
    inside bench_cost_final.py: Phi: C -> 100 -> 100 -> 256 per particle, masked sum, then
    F: (256 + npad + 2) -> 100 -> 100 -> 100 -> 1 on the pooled features with a generator's own
    parameters (zero-padded to the larger block) and a one-hot generator label appended, and
    log w = (1 - f) F(E; theta_S, S) + f F(E; theta_H, H). Both generators share the pooled features, as the
    factorized head shares a(Phi). he_uniform initialization, zero biases, and the embedding-scale fix of
    the other networks (the pooled sum divided by a constant fixed at initialization so the head's first
    layer has unit-variance pre-activations at the centre of the Sherpa box)."""
    def __init__(s, C, ntheta, K=None):
        super().__init__()
        s.nS, s.nH = _mix_split(ntheta); s.npad = max(s.nS, s.nH); s.ntheta = ntheta
        s.phi, L = _mlp(C, PHI_SIZES)
        s.head, _ = _mlp(L + s.npad + 2, F_SIZES, 1)
        s.latent = L; s.additive = False
        s.emb_auto = (EMB_SCALE == 'auto')
        s.emb_scale = 1.0 if s.emb_auto else float(EMB_SCALE)
        for mod in s.modules():
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_uniform_(mod.weight, nonlinearity='relu'); nn.init.zeros_(mod.bias)
    def _raw(s, f, m):
        B, P, _ = f.shape
        return (s.phi(f.reshape(B*P, -1)).reshape(B, P, -1) * m.unsqueeze(-1)).sum(1)
    def _arg(s, t, k):
        lab = t.new_zeros(t.shape[0], 2); lab[:, k] = 1.0
        return torch.cat([t, t.new_zeros(t.shape[0], s.npad - t.shape[1]), lab], dim=1)
    @torch.no_grad()
    def autoscale(s, f, m):
        if not s.emb_auto: return s.emb_scale
        E = s._raw(f, m)
        lin0 = [l for l in s.head if isinstance(l, nn.Linear)][0]
        s.emb_scale = float(lin0(torch.cat([E, s._arg(E.new_zeros(E.shape[0], s.nS), 0)], 1)).std())
        s.emb_auto = False
        return s.emb_scale
    def emb(s, f, m):
        if s.emb_auto: s.autoscale(f, m)
        E = s._raw(f, m)
        return E if s.emb_scale == 1.0 else E/s.emb_scale
    def f_from(s, E, th):
        fr = (0.5 + 0.5*th[:, -1]).clamp(0.0, 1.0)
        lS = s.head(torch.cat([E, s._arg(th[:, :s.nS], 0)], 1)).squeeze(-1)
        lH = s.head(torch.cat([E, s._arg(th[:, s.nS:s.nS + s.nH], 1)], 1)).squeeze(-1)
        return (1.0 - fr)*lS + fr*lH
    def forward(s, f, m, th):
        return s.f_from(s.emb(f, m), th)


def _mix_split3(ntheta):
    nS, nH, nP = (int(x) for x in os.environ['LADDER_MIX_SPLIT3'].split(','))
    assert nS + nH + nP + 2 == ntheta, f'blocks {nS}+{nH}+{nP}+2 do not make {ntheta} parameters'
    return nS, nH, nP


def _coef3(th):
    """The three shares of geometric3: (1 - x_H - x_P, x_H, x_P), x standardized as 0.5 + 0.5 u."""
    xH = (0.5 + 0.5*th[:, -2]).clamp(0.0, 1.0); xP = (0.5 + 0.5*th[:, -1]).clamp(0.0, 1.0)
    return (1.0 - xH - xP, xH, xP)


class ConcatGeo3Mixture(nn.Module):
    """g3sec3: the multiplicative mixture of geometric3 on the concatenation network, as ConcatGeoMixture for two:
    one network g sees a generator's own parameters, zero-padded to the largest block, and a one-hot label of
    the three generators, and log w = (1 - x_H - x_P) g(Phi; theta_S, S) + x_H g(Phi; theta_H, H)
    + x_P g(Phi; theta_P, P). A generator whose share is zero on every row is not evaluated: its term is then
    exactly zero in value and gradient, so the result is the same, and at the pure runs (every training run and
    held-out point) the network runs once per batch, as a separate network for each generator would."""
    def __init__(s, C, ntheta, K=None):
        super().__init__()
        s.sizes = _mix_split3(ntheta); s.offs = (0, s.sizes[0], s.sizes[0] + s.sizes[1])
        s.nS, s.nH, s.nP = s.sizes; s.npad = max(s.sizes); s.ntheta = ntheta
        s.g = ConcatPFN(C, s.npad + 3); s.additive = False
    @property
    def emb_auto(s): return s.g.emb_auto
    @property
    def emb_scale(s): return s.g.emb_scale
    def _arg(s, t, k):
        lab = t.new_zeros(t.shape[0], 3); lab[:, k] = 1.0
        return torch.cat([t, t.new_zeros(t.shape[0], s.npad - t.shape[1]), lab], dim=1)
    @torch.no_grad()
    def autoscale(s, f, m):
        return s.g.autoscale(f, m, s._arg(f.new_zeros(f.shape[0], s.nS), 0))
    def forward(s, f, m, th):
        out = None
        for k, c in enumerate(_coef3(th)):
            if not bool((c != 0).any()):
                continue
            t = c*s.g(f, m, s._arg(th[:, s.offs[k]:s.offs[k] + s.sizes[k]], k))
            out = t if out is None else out + t
        return out if out is not None else th.new_zeros(th.shape[0])
    def emb(s, f, m):
        return (f, m)
    def f_from(s, E, th):
        return s.forward(E[0], E[1], th)


class LateGeo3Mixture(nn.Module):
    """g3sec3: the late-fusion network (LateGeoMixture) for the three generators of geometric3: Phi: C -> 100 ->
    100 -> 256 per particle, masked sum, then F: (256 + npad + 3) -> 100 -> 100 -> 100 -> 1 on the pooled features
    with a generator's own parameters (zero-padded) and a one-hot label of three, log w = sum_g share_g F(E; theta_g, g).
    A generator whose share is zero on every row is not evaluated (exactly the same value and gradient)."""
    def __init__(s, C, ntheta, K=None):
        super().__init__()
        s.sizes = _mix_split3(ntheta); s.offs = (0, s.sizes[0], s.sizes[0] + s.sizes[1])
        s.nS, s.nH, s.nP = s.sizes; s.npad = max(s.sizes); s.ntheta = ntheta
        s.phi, L = _mlp(C, PHI_SIZES)
        s.head, _ = _mlp(L + s.npad + 3, F_SIZES, 1)
        s.latent = L; s.additive = False
        s.emb_auto = (EMB_SCALE == 'auto')
        s.emb_scale = 1.0 if s.emb_auto else float(EMB_SCALE)
        for mod in s.modules():
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_uniform_(mod.weight, nonlinearity='relu'); nn.init.zeros_(mod.bias)
    def _raw(s, f, m):
        B, P, _ = f.shape
        return (s.phi(f.reshape(B*P, -1)).reshape(B, P, -1) * m.unsqueeze(-1)).sum(1)
    def _arg(s, t, k):
        lab = t.new_zeros(t.shape[0], 3); lab[:, k] = 1.0
        return torch.cat([t, t.new_zeros(t.shape[0], s.npad - t.shape[1]), lab], dim=1)
    @torch.no_grad()
    def autoscale(s, f, m):
        if not s.emb_auto: return s.emb_scale
        E = s._raw(f, m)
        lin0 = [l for l in s.head if isinstance(l, nn.Linear)][0]
        s.emb_scale = float(lin0(torch.cat([E, s._arg(E.new_zeros(E.shape[0], s.nS), 0)], 1)).std())
        s.emb_auto = False
        return s.emb_scale
    def emb(s, f, m):
        if s.emb_auto: s.autoscale(f, m)
        E = s._raw(f, m)
        return E if s.emb_scale == 1.0 else E/s.emb_scale
    def f_from(s, E, th):
        out = None
        for k, c in enumerate(_coef3(th)):
            if not bool((c != 0).any()):
                continue
            t = c*s.head(torch.cat([E, s._arg(th[:, s.offs[k]:s.offs[k] + s.sizes[k]], k)], 1)).squeeze(-1)
            out = t if out is None else out + t
        return out if out is not None else th.new_zeros(th.shape[0])
    def forward(s, f, m, th):
        return s.f_from(s.emb(f, m), th)


def make_model(C, ntheta, K):
    if HEAD_KIND == 'concat_geometric3':
        return ConcatGeo3Mixture(C, ntheta)
    if HEAD_KIND == 'concat_late_geometric3':
        return LateGeo3Mixture(C, ntheta)
    if HEAD_KIND == 'concat_geometric_sep':
        return ConcatGeoMixtureSep(C, ntheta)
    if HEAD_KIND == 'concat_late_geometric':
        return LateGeoMixture(C, ntheta)
    if HEAD_KIND == 'concat':
        return ConcatPFN(C, ntheta)
    if HEAD_KIND == 'concat_geometric':
        return ConcatGeoMixture(C, ntheta)
    if HEAD_KIND == 'geometric3':
        return Geo3MixturePFN(C, ntheta, K=K)
    return (GeoMixturePFN(C, ntheta, K=K) if HEAD_KIND == 'geometric' else
            MixturePFN(C, ntheta, K=K) if HEAD_KIND == 'mixture' else CondPFN(C, ntheta, K=K))


EMB_CHUNK = 10000


def emb_all(m, f, mask, chunk=EMB_CHUNK):
    """Pool a large reference in chunks.

    The per-particle activations are (events x particles x latent), so at the published latent
    of 256 a 180k-event reference needs ~18 GB in one shot and exhausts the GPU. Chunking over
    events changes nothing numerically because the pooling sum is per event."""
    out = []
    with torch.no_grad():
        for i in range(0, len(f), chunk):
            out.append(m.emb(f[i:i+chunk], mask[i:i+chunk]))
    return torch.cat(out)


MIN_BIN_FRAC = 0.002        # a bin must hold this fraction of the combined sample
# the temperatures fit_temperature chooses from (recalibrate_T.py and single_members.py use the same)
T_GRID = sorted(set([0.5, 0.6, 0.7, 0.8] + [round(x, 3) for x in np.arange(0.85, 1.60, 0.025)]
                    + [1.75, 2.0, 2.5, 3.0]))


def make_bins(vals_all, obs):
    """Bin edges shared by the closure, the controls and the calibration check.

    Discrete observables are binned on their ACTUAL support rather than on a unit-spaced
    integer grid. The baryon count, for instance, only takes even values because baryons are
    produced in pairs, so a unit grid leaves every odd bin empty by construction and silently
    throws away half the resolution of the test. Sparse values in the tail are merged into
    their neighbour so that every bin can meet the occupancy requirement instead of being
    dropped, which would discard those events entirely."""
    v = np.asarray(vals_all)
    if obs in DISCRETE:
        # canonicalize the value lattice before taking the support: mixed float32 (stored
        # reference) and float64 (freshly computed target) values of the SAME lattice point
        # differ at the 1e-8 level and would otherwise become distinct "support values" with
        # an edge between them, splitting one physical spike across two bins. Real lattice
        # spacings here are > 1e-3, so rounding at 1e-5 merges dtype jitter only.
        u, c = np.unique(np.round(v, 5), return_counts=True)
        if len(u) == 1:
            return np.array([u[0]-0.5, u[0]+0.5])
        # merge sparse values (from both tails inward) until each group is populated enough
        frac = c/c.sum(); groups = [[i] for i in range(len(u))]
        gf = list(frac)
        while len(groups) > 2:
            i = int(np.argmin(gf))
            if gf[i] >= MIN_BIN_FRAC: break
            j = i+1 if i == 0 else (i-1 if i == len(groups)-1 else
                                    (i-1 if gf[i-1] <= gf[i+1] else i+1))
            lo_, hi_ = min(i, j), max(i, j)
            groups[lo_] = groups[lo_] + groups[hi_]; gf[lo_] = gf[lo_] + gf[hi_]
            del groups[hi_]; del gf[hi_]
        # edges at the midpoints between the outermost members of adjacent groups
        edges = [u[groups[0][0]] - 0.5]
        for a, b in zip(groups[:-1], groups[1:]):
            edges.append((u[a[-1]] + u[b[0]]) / 2.0)
        edges.append(u[groups[-1][-1]] + 0.5)
        return np.array(edges, dtype=float)
    lo, hi = np.percentile(v, [0.5, 99.5])
    if hi <= lo: hi = lo + 1e-6
    return np.linspace(lo, hi, NBIN)


# LADDER_FAST_HIST=1: the weighted histograms of a reference observable, which the calibration of the
# temperature recomputes for every value of its grid with new weights only, reuse the sorting that
# np.histogram does on each block of 65536 values (register_sorted, once per observable) and then repeat
# numpy's own arithmetic on the sorted weights, so the counts are bit for bit those of np.histogram.
# Unset, np.histogram is called as before.
FAST_HIST = os.environ.get('LADDER_FAST_HIST', '') == '1'
_HBLOCK = 65536                       # numpy's BLOCK in np.histogram (numpy/lib/_histograms_impl.py)
_SORTED = {}


def register_sorted(v):
    """Sort the blocks of a reference observable once, for hist_dens (LADDER_FAST_HIST=1 only)."""
    if FAST_HIST and isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype.kind == 'f' and id(v) not in _SORTED:
        blocks = []
        for i in range(0, len(v), _HBLOCK):
            tmp = v[i:i+_HBLOCK]; si = np.argsort(tmp)
            blocks.append((i, si, tmp[si]))
        _SORTED[id(v)] = (v, blocks)


def _histogram_sorted(entry, w, bin_edges):
    """np.histogram(v, bin_edges, weights=w)[0] for a registered v: numpy's sorted-block path, its steps
    and their order unchanged, with the sorting of each block taken from the registry."""
    w = np.asarray(w).ravel()
    ntype = w.dtype
    cum_n = np.zeros(bin_edges.shape, ntype)
    zero = np.zeros(1, dtype=ntype)
    for i, si, sa in entry[1]:
        sw = w[i:i+_HBLOCK][si]
        cw = np.concatenate((zero, sw.cumsum()))
        bin_index = np.concatenate((sa.searchsorted(bin_edges[:-1], 'left'), sa.searchsorted(bin_edges[-1:], 'right')))
        cum_n += cw[bin_index]
    return np.diff(cum_n)


def hist_dens(o, w, bins):
    """In-range-normalized density, the effective count per bin, and the effective total.
    Weighted case uses Kish effective counts so that a weighted sample is described by the
    statistics it actually carries rather than by its raw length."""
    bw = np.diff(bins)
    if w is None:
        n, _ = np.histogram(o, bins); N = float(n.sum())
        if N <= 0: return np.zeros(len(bw)), np.zeros(len(bw)), 0.0
        return n/(N*bw), n.astype(float), N
    _ent = _SORTED.get(id(o)) if FAST_HIST else None
    if _ent is not None and _ent[0] is o and np.ndim(bins) == 1 and np.all(np.diff(bins) >= 0):
        _b = np.asarray(bins)
        h = _histogram_sorted(_ent, w, _b); h2 = _histogram_sorted(_ent, w**2, _b)
    else:
        h, _ = np.histogram(o, bins, weights=w); h2, _ = np.histogram(o, bins, weights=w**2)
    W = float(h.sum()); W2 = float(h2.sum())
    if W <= 0 or W2 <= 0: return np.zeros(len(bw)), np.zeros(len(bw)), 0.0
    neff = np.where(h2 > 0, h**2/np.where(h2 > 0, h2, 1.0), 0.0)     # effective count per bin
    return h/(W*bw), neff, W*W/W2                                    # in-range effective total


def pulls(oref, w, otgt, bins):
    """Per-bin pulls with errors from BOTH sides. A correct model gives RMS 1.

    The bin variance uses the POOLED density estimate rather than each side's own observed
    count. Taking sigma from the observed count makes an upward-fluctuating bin carry a
    correspondingly larger error, which compresses the pull and biases the whole width low
    (measured: 0.96 instead of 1.00 on identical samples)."""
    bw = np.diff(bins)
    pa, na, Na = hist_dens(oref, w, bins)
    pb, nb, Nb = hist_dens(otgt, None, bins)
    if Na <= 0 or Nb <= 0: return np.array([]), 0
    # Each side contributes its own per-bin variance, carrying the multinomial (1-q) factor.
    # The bin occupancies are constrained to sum to the sample size, so treating them as free
    # Poisson draws inflates sigma and biases the width low. Using each side's own effective
    # per-bin count (rather than a global effective size) matters once the weights correlate
    # with the bin, which is exactly what reweighting does.
    # The pooled bin probability must come from the DENSITIES, not from the effective counts.
    # Once the weights correlate with the bin (which is precisely what reweighting does), the
    # ratio na/Na is no longer the bin probability, and using it inflates sigma and drags the
    # width below its null.
    qa = pa*bw; qb = pb*bw
    qhat = (Na*qa + Nb*qb) / (Na + Nb)
    safe_a = np.where(na > 0, na, 1.0); safe_b = np.where(nb > 0, nb, 1.0)
    var = qhat**2 * (1.0 - qhat) * (1.0/safe_a + 1.0/safe_b) / bw**2
    sig = np.sqrt(np.maximum(var, 0.0))
    keep = (sig > 0) & (na >= MIN_COUNT) & (nb >= MIN_COUNT)
    if keep.sum() == 0: return np.array([]), 0
    return (pa[keep]-pb[keep])/sig[keep], int(keep.sum())


def width_of(p, nbins=None):
    """sqrt(chi^2/ndf) about ZERO, with ndf = nbins - 1.

    One degree of freedom is subtracted because both densities are normalized over the same
    bins, so the pulls are not free: that constraint alone pulls a naive RMS below 1. Squaring
    first and dividing by ndf also avoids the Jensen bias of averaging square roots. With
    multinomial errors and this ndf the null value is 1."""
    if not len(p): return float('nan')
    ndf = max((nbins if nbins is not None else len(p)) - 1, 1)
    return float(np.sqrt(np.sum(p**2)/ndf))


def run_stage(tag):
    cfg = STAGES[tag]; DATA = cfg['data']; OBS = cfg['obs'] + cfg['flav_obs']
    norm = np.array(cfg['norm'])
    def tn_base(theta):
        """The reader's convention: each parameter shifted to its box centre and divided by its
        box half-range. Every exported model is evaluated downstream this way."""
        return ((np.asarray(theta) - norm[:, 0]) / norm[:, 1]).astype(np.float32)

    # LADDER_WHITEN=1 additionally rotates and rescales theta by the covariance of the TRAINING
    # DESIGN, so one unit of input means one standard deviation of the design in every
    # direction. Per-axis standardization alone does not achieve that when the design is
    # anisotropic: the Herwig box varies two of its eight parameters at 30 percent of the
    # amplitude of the other six, following published tune correlations, which leaves its
    # design covariance spread over a factor 13 in variance. The parameter network is
    # initialized and regularized isotropically, so nothing then discourages a steep response
    # along a low-variance direction, and the Herwig head duly fits one 2.05 times steeper
    # than along its well-sampled directions where the isotropic Sherpa box gives 0.59.
    # Measured first: those directions are not short of information, carrying a signal to
    # noise near 10 on multiplicity, so this is a conditioning problem and not a data problem.
    # The transform is FOLDED INTO THE EXPORTED FIRST LAYER, so every downstream reader keeps
    # using tn_base and needs no knowledge of it. Off by default.
    WHITEN = os.environ.get('LADDER_WHITEN', '') == '1'
    _wmu = np.zeros(cfg['ntheta'])
    _wm = np.eye(cfg['ntheta'])
    if WHITEN:
        assert HEAD_KIND not in MIXTURE_KINDS, (
            'whitening the full theta would mix the two generators of the mixture head, whose '
            'two blocks feed separate networks. It needs a block-diagonal transform, which is '
            'not implemented.')
        _Z = np.array([tn_base(t) for t in cfg['train'].values()], np.float64)
        _wmu = _Z.mean(0)
        _wev, _wv = np.linalg.eigh(np.cov((_Z - _wmu).T))
        _wev = np.maximum(_wev, 1e-8)
        _wm = (_wv / np.sqrt(_wev)).T                 # Lambda^{-1/2} V^T
        print(f'[{tag}] whitening theta: design sd per direction '
              f'{np.round(np.sqrt(_wev), 3).tolist()}, condition number '
              f'{np.sqrt(_wev.max()/_wev.min()):.2f}', flush=True)

    def tn(theta):
        if not WHITEN:
            return tn_base(theta)
        return ((np.asarray(tn_base(theta), np.float64) - _wmu) @ _wm.T).astype(np.float32)
    # load
    # LOWMEM: with many training runs, holding every run's full particle array at once is what
    # dominates memory (192 runs x 40k events x 100 x 6 float32 is about 18 GB, which the OS
    # kills). Under LADDER_LOWMEM each training run's features and reference subsample are taken
    # while that run is in hand and the full array is released immediately. Held runs keep their
    # particles, since the report needs them. The subsample RNG becomes per-run rather than one
    # shared stream, so the drawn events differ from the default path while remaining
    # deterministic. Off by default so the published stages are bit-for-bit unchanged.
    LOWMEM = os.environ.get('LADDER_LOWMEM', '') == '1'
    P = {}; SH = {}; NB = {}; STR = {}
    tf = {}; tm = {}; Psub = {}; SUBIDX = {}; HEAD = {}; FITIDX = {}; TRAINIDX = {}; REFROWS = {}
    assert SCORE_T_MODE == 'trained' or SCORE_FROM, 'LADDER_SCORE_T needs LADDER_SCORE_FROM'
    assert not SCORE_LIGHT or (SCORE_FROM and LOWMEM and MMAP), \
        'LADDER_SCORE_LIGHT is the memory-map path of a scoring (LADDER_SCORE_FROM) without the map'
    _remove = _SO is not None and _SO.REMOVE
    assert not (FIT_FRAC > 0 and not LOWMEM), 'the fit split needs LADDER_LOWMEM=1 (per-run reference draws)'
    assert LOWMEM or not (REF_RUNS or NREF_TOTAL), 'LADDER_REF_RUNS and LADDER_NREF_TOTAL need LADDER_LOWMEM=1'
    assert set(REF_RUNS) <= set(cfg['train']), f'LADDER_REF_RUNS {REF_RUNS} are not all training runs'
    _ref_from = REF_RUNS or list(cfg['train'])
    _nref_per = NREF_TOTAL // len(_ref_from) if NREF_TOTAL else NREF_PER
    if REF_RUNS or NREF_TOTAL:
        print(f'[{tag}] reference: {_nref_per} events from each of {len(_ref_from)} training runs', flush=True)
    # g3sec3/dctr map cache (LADDER_MAP_CACHE, MapCache): 'reuse' reads the training runs from the cache, 'build'
    # stages them into its temporary directory and commits it once the standardization is written, None stages into
    # LADDER_MMAP_DIR as before
    _mc, _mode, _mdir = None, None, MMAP_DIR
    if MAP_CACHE and MMAP and LOWMEM and not SCORE_LIGHT:
        _mc = MapCache(MAP_CACHE, map_cache_key(cfg, DATA, _ref_from, _nref_per, _remove), tag)
        _mode = _mc.acquire()
        if _mode == 'build':
            _mdir = _mc.tmp
        elif _mode is None:
            _mc = None
    elif MAP_CACHE and MMAP and LOWMEM and SCORE_LIGHT:
        # a scoring reads the reference rows of the training runs from the copy its training left, when its own
        # training-run files are those of the copy (LADDER_MAP_CACHE_DATA, the training's data directory: the strict
        # test's directory links the same files); it never waits for or builds a copy
        _cdata = os.environ.get('LADDER_MAP_CACHE_DATA', DATA)
        def _st(p):
            s = os.stat(p); return (os.path.realpath(p), s.st_size, s.st_mtime_ns)
        try:
            _same = all(_st(f'{DATA}/{n}_{r:04d}.{x}') == _st(f'{_cdata}/{n}_{r:04d}.{x}')
                        for r in cfg['train'] for n, x in (('particles_full', 'npz'), ('shapes_run', 'csv')))
        except OSError:
            _same = False
        if _same:
            _mc = MapCache(MAP_CACHE, map_cache_key(cfg, _cdata, _ref_from, _nref_per, _remove), tag)
            _mode = 'reuse' if _mc.attach() else None
            if _mode is None:
                print(f'[{tag}] map cache: no valid copy for this scoring, staged as before', flush=True)
                _mc = None
    if MMAP and LOWMEM and not SCORE_LIGHT:
        print(f'[{tag}] memory map in {_mc.dir if _mode == "reuse" else _mdir}', flush=True)

    def _load_one(rid):
        """a training run as its staging left it, from the map cache (a scoring: the reference rows only, as the
        light scoring path below stores them)"""
        d = np.load(f'{_mc.dir}/aux_{rid}.npz')
        n = int(d['n']); idx = d['idx']
        _f = np.load(f'{_mc.dir}/f_{rid}.npy', mmap_mode='r')
        _m = np.load(f'{_mc.dir}/m_{rid}.npy', mmap_mode='r')
        assert len(_f) == n == len(_m), f'map cache {_mc.dir}: run {rid} has {len(_f)} events, not {n}'
        if SCORE_LIGHT:
            REFROWS[rid] = (np.asarray(_f[idx]), np.asarray(_m[idx]))
            Psub[rid] = (None, None)
        else:
            tf[rid], tm[rid] = _f, _m
            Psub[rid] = (d['psub_p'], d['psub_m'])
        SH[rid] = pd.DataFrame({c: d[f'sh_{c}'] for c in cfg['obs']})
        if 'nb' in d.files: NB[rid] = d['nb']
        if 'str' in d.files: STR[rid] = d['str']
        SUBIDX[rid] = idx
        if FIT_FRAC > 0:
            FITIDX[rid], TRAINIDX[rid] = fit_split(rid, n, idx, FIT_FRAC)

    # g3sec3/dctr: the staging of one run (formerly the body of a loop over the runs), so that LADDER_STAGE_THREADS
    # can run several at once; each run's work depends on that run alone, and the dictionaries are put back in run
    # order afterwards, so the result is the serial one
    def _stage_one(rid):
        d = np.load(f'{DATA}/particles_full_{rid:04d}.npz')
        part, msk = d['particles'], d['mask']
        _csv = f'{DATA}/shapes_run_{rid:04d}.csv'
        if _SO is not None:
            _SO.check_csv(_csv)          # photon-free shapes under BEAM_PHOTONS=remove, the old ones under keep
        SH[rid] = pd.read_csv(_csv)
        # the CSV and the npz are indexed by the same event order; a mismatch would silently
        # pair one event's shape with another event's particles
        assert len(SH[rid]) == len(msk), f'{rid}: csv {len(SH[rid])} vs npz {len(msk)}'
        if 'nbaryon' in cfg['flav_obs']: NB[rid] = d['nbaryon'].astype(np.float32)
        if SCORE_LIGHT and rid in cfg['train']:
            # the reference draw of a training run, the only events of it a scoring reads
            n = len(msk)
            idx = np.random.default_rng(50000 + rid).choice(n, min(_nref_per if rid in _ref_from else 0, n), replace=False)
        if _remove and SCORE_LIGHT and rid in cfg['train']:
            # D4 on the reference draw only (the rest of the run is never read): the kaon fraction and the
            # multiplicity of all kept particles without the beam photons, event by event as below
            _pi, _mi = part[idx], msk[idx]; _nb = _SO.n_beam(_pi, _mi)
            if 'strange' in cfg['flav_obs']:
                STR[rid] = np.zeros(n, np.float32); STR[rid][idx] = _SO.strange_frac(_pi, _mi, nb=_nb).astype(np.float32)
            if 'mult_total' in cfg['obs']:
                _m = SH[rid]['mult_total'].values.copy()
                _m[idx] = _SO.mult_total(_m[idx], _pi, _mi, where=f'{DATA} run {rid}', nb=_nb)
                SH[rid]['mult_total'] = _m
        elif _remove:
            # D4: the kaon fraction and the multiplicity of all kept particles without the beam photons
            _nb = _SO.n_beam(part, msk)
            if 'strange' in cfg['flav_obs']: STR[rid] = _SO.strange_frac(part, msk, nb=_nb).astype(np.float32)
            if 'mult_total' in cfg['obs']:
                SH[rid]['mult_total'] = _SO.mult_total(SH[rid]['mult_total'].values, part, msk,
                                                       where=f'{DATA} run {rid}', nb=_nb)
        elif 'strange' in cfg['flav_obs']: STR[rid] = strange_frac(part, msk).astype(np.float32)
        if SCORE_LIGHT and rid in cfg['train']:
            # the memory-map path below without the map: the first 4000 events for the
            # standardization, and the reference draw stored as the map would return it
            HEAD[rid] = build_feats(part[:4000], msk[:4000], cfg['flavor'])
            SUBIDX[rid] = idx
            Psub[rid] = (None, None)     # the reference particles are written only by a training's export
            _rf, _rm = build_feats(part[idx], msk[idx], cfg['flavor'])
            REFROWS[rid] = (_rf.numpy().astype(np.float16), _rm.numpy().astype(np.uint8))
            if FIT_FRAC > 0:
                FITIDX[rid], TRAINIDX[rid] = fit_split(rid, n, idx, FIT_FRAC)
        elif SCORE_LIGHT:
            P[rid] = None                # a scoring needs only the held-out observables above
        elif LOWMEM and rid in cfg['train']:
            tf[rid], tm[rid] = build_feats(part, msk, cfg['flavor'])
            if MMAP:
                os.makedirs(_mdir, exist_ok=True)
                HEAD[rid] = (tf[rid][:4000].clone(), tm[rid][:4000].clone())
                np.save(f'{_mdir}/f_{rid}.npy', tf[rid].numpy().astype(np.float16))
                np.save(f'{_mdir}/m_{rid}.npy', tm[rid].numpy().astype(np.uint8))
                tf[rid] = np.load(f'{_mdir}/f_{rid}.npy', mmap_mode='r')
                tm[rid] = np.load(f'{_mdir}/m_{rid}.npy', mmap_mode='r')
            n = len(tf[rid])
            idx = np.random.default_rng(50000 + rid).choice(n, min(_nref_per if rid in _ref_from else 0, n), replace=False)
            SUBIDX[rid] = idx
            Psub[rid] = (part[idx].copy(), msk[idx].copy())
            if FIT_FRAC > 0:
                FITIDX[rid], TRAINIDX[rid] = fit_split(rid, n, idx, FIT_FRAC)
            if _mode == 'build':
                # everything else of this run that the training reads, for _load_one
                np.savez(f'{_mdir}/aux_{rid}.npz', n=np.int64(n), idx=idx, psub_p=Psub[rid][0], psub_m=Psub[rid][1],
                         **{f'sh_{c}': SH[rid][c].values for c in cfg['obs']},
                         **({'nb': NB[rid]} if rid in NB else {}), **({'str': STR[rid]} if rid in STR else {}))
        else:
            P[rid] = (part, msk)
        del part, msk, d
    _order = list(cfg['train']) + list(cfg['held'])
    _todo = list(cfg['held']) if _mode == 'reuse' else _order
    if _mode == 'reuse':
        from concurrent.futures import ThreadPoolExecutor
        _t0s = _time.time()
        with ThreadPoolExecutor(max(STAGE_THREADS, 1)) as _ex:
            for _ in _ex.map(_load_one, cfg['train']):
                pass
        print(f'[{tag}] map cache: read {len(cfg["train"])} training runs in {_time.time() - _t0s:.0f} s', flush=True)
    if STAGE_THREADS > 1:
        from concurrent.futures import ThreadPoolExecutor
        if _remove:
            _SO._bp()                       # import the beam-photon rule once, before the threads
        _t0s = _time.time()
        with ThreadPoolExecutor(STAGE_THREADS) as _ex:
            for _ in _ex.map(_stage_one, _todo):
                pass
        print(f'[{tag}] staged {len(_todo)} runs with {STAGE_THREADS} threads in {_time.time() - _t0s:.0f} s', flush=True)
    else:
        for rid in _todo:
            _stage_one(rid)
    if STAGE_THREADS > 1 or _mode == 'reuse':
        for _D in (P, SH, NB, STR, tf, tm, Psub, SUBIDX, HEAD, FITIDX, TRAINIDX, REFROWS):
            _it = [(r, _D[r]) for r in _order if r in _D]; _D.clear(); _D.update(_it)
    def obsvals(rid, o, idx=None):
        v = (SH[rid][o].values if o in cfg['obs'] else (NB[rid] if o == 'nbaryon' else STR[rid]))
        return v if idx is None else v[idx]
    # features (train on CPU, reference on GPU)
    if not LOWMEM:
        for rid in cfg['train']:
            tf[rid], tm[rid] = build_feats(*P[rid], cfg['flavor'])
    # standardize with statistics pooled over all training runs (see fit_feature_norm)
    if MMAP and _mode == 'reuse':
        FMU = torch.from_numpy(np.load(f'{_mc.dir}/norm_mu.npy')); FSD = torch.from_numpy(np.load(f'{_mc.dir}/norm_sd.npy'))
    elif MMAP:
        FMU, FSD = fit_feature_norm([HEAD[r][0] for r in cfg['train']], [HEAD[r][1] for r in cfg['train']])
        HEAD.clear()
        if _mode == 'build':
            np.save(f'{_mc.tmp}/norm_mu.npy', FMU.numpy()); np.save(f'{_mc.tmp}/norm_sd.npy', FSD.numpy())
            _mc.commit()
    else:
        FMU, FSD = fit_feature_norm([tf[r] for r in cfg['train']], [tm[r] for r in cfg['train']])
        for rid in cfg['train']:
            tf[rid] = apply_feature_norm(tf[rid], tm[rid], FMU, FSD)
    FMU_D, FSD_D = FMU.to(DEV), FSD.to(DEV)
    def fetch(rid, idx):
        """Normalized (features, mask) rows of a training run; from the memmap under MMAP."""
        if SCORE_LIGHT:
            assert idx is SUBIDX[rid], 'the light scoring path holds only the reference draw'
            _f16, _m8 = REFROWS.pop(rid)
            f = torch.from_numpy(_f16.astype(np.float32)); m = torch.from_numpy(_m8.astype(np.float32))
            return apply_feature_norm(f, m, FMU, FSD), m
        if MMAP and GPU_FETCH:
            f = torch.from_numpy(np.asarray(tf[rid][idx])).to(DEV).float()
            m = torch.from_numpy(np.asarray(tm[rid][idx])).to(DEV).float()
            return apply_feature_norm(f, m, FMU_D, FSD_D), m
        if MMAP:
            f = torch.from_numpy(np.asarray(tf[rid][idx]).astype(np.float32))
            m = torch.from_numpy(np.asarray(tm[rid][idx]).astype(np.float32))
            return apply_feature_norm(f, m, FMU, FSD), m
        return tf[rid][idx], tm[rid][idx]
    print(f'[{tag}] feature norm mu={np.round(FMU.numpy(),2)} sd={np.round(FSD.numpy(),2)}')
    rng = np.random.default_rng(0)
    rf, rm, robs, rpart, rpmask = [], [], {o: [] for o in OBS}, [], []
    for rid in cfg['train']:
        if LOWMEM:
            idx = SUBIDX[rid]
            rpart.append(Psub[rid][0]); rpmask.append(Psub[rid][1])
            Psub[rid] = None
        else:
            n = len(tf[rid]); idx = rng.choice(n, min(NREF_PER, n), replace=False)
            rpart.append(P[rid][0][idx]); rpmask.append(P[rid][1][idx])
        _f, _m = fetch(rid, idx); rf.append(_f); rm.append(_m)
        for o in OBS: robs[o].append(obsvals(rid, o, idx))
    ref_particles = None if SCORE_LIGHT else np.concatenate(rpart)
    ref_pmask = None if SCORE_LIGHT else np.concatenate(rpmask)
    ref_f = torch.cat(rf).to(DEV); ref_m = torch.cat(rm).to(DEV)
    if SCORE_LIGHT:
        rf = rm = None                             # the pieces of the reference, now in ref_f and ref_m
    robs = {o: np.concatenate(v) for o, v in robs.items()}; Nref = len(ref_f)
    for o in OBS:
        register_sorted(robs[o])                   # LADDER_FAST_HIST=1 only
    Cdim = ref_f.shape[-1]
    for rid in cfg['train']:                       # particles are no longer needed once features exist
        P[rid] = None
    rpart = rpmask = None
    # disjoint stop / report split of each held run
    split = {rid: np.random.default_rng(1000+rid).permutation(len(SH[rid])) for rid in cfg['held']}
    stop_idx = {rid: split[rid][:len(split[rid])//2] for rid in cfg['held']}
    rep_idx = {rid: split[rid][len(split[rid])//2:] for rid in cfg['held']}
    # bins are fixed ONCE per (held run, observable) from reference+report, then reused by the
    # closure, the uniform control and the calibration check so all three are commensurate
    BINS = {(rid, o): make_bins(np.r_[robs[o], obsvals(rid, o, rep_idx[rid])], o)
            for rid in cfg['held'] for o in OBS}
    print(f'[{tag}] ref {Nref}, C={Cdim}, {len(cfg["train"])} train, {len(cfg["held"])} held')

    models, opts, schs, gens = [], [], [], []
    for sd0 in range(ENS):
        sd = sd0 + SEED_OFFSET
        torch.manual_seed(sd); m = make_model(Cdim, cfg['ntheta'], K).to(DEV); models.append(m)
        if m.emb_auto:
            print(f'[{tag}] seed {sd} emb_scale=auto -> {m.autoscale(ref_f[:4096], ref_m[:4096]):.2f}')
        opts.append(torch.optim.Adam(m.parameters(), LR) if WD == 0.0 else
                    torch.optim.AdamW(m.parameters(), LR, weight_decay=WD))
        schs.append(torch.optim.lr_scheduler.CosineAnnealingLR(opts[-1], STEPS, eta_min=LR/100))
        gens.append(torch.Generator().manual_seed(sd))
    bce = nn.BCEWithLogitsLoss(); lab = torch.cat([torch.zeros(1024), torch.ones(1024)]).to(DEV)
    rids = list(cfg['train'])
    if TARGET_PURE:
        assert HEAD_KIND in MIXTURE_KINDS, 'LADDER_TARGET_PURE needs a mixture head'
        rids = [r_ for r_ in rids if abs(float(tn_base(cfg['train'][r_])[-1])) > 0.999]
        print(f'[{tag}] classifier targets restricted to the {len(rids)} pure runs '
              f'({sum(tn_base(cfg["train"][r_])[-1] < 0 for r_ in rids)} at f=0, the rest at f=1); '
              f'the reference pools all {len(cfg["train"])} runs', flush=True)
    POOL = {}                               # (member, rid) -> index pool for the target draws
    if FIT_FRAC > 0 and not SCORE_FROM:
        for r_ in rids:
            for mi_ in range(ENS):
                POOL[(mi_, r_)] = bootstrap_idx(mi_ + SEED_OFFSET, r_, TRAINIDX[r_]) if BOOTSTRAP else TRAINIDX[r_]
        np.savez_compressed(f'output/models/{tag}{SUF}_fitsplit.npz', fit_frac=FIT_FRAC, bootstrap=int(BOOTSTRAP),
                            seed_offset=SEED_OFFSET, nref_per=NREF_PER, rids=np.array(rids),
                            **{f'fit_{r_}': FITIDX[r_] for r_ in rids})
        print(f'[{tag}] fit set {FIT_FRAC:.0%} of each run held out of training'
              f'{" and bootstrap resamples per member" if BOOTSTRAP else ""}; '
              f'written to output/models/{tag}{SUF}_fitsplit.npz', flush=True)
    LABELS = sorted(set(cfg['train'][r] for r in rids)); BY_LABEL = {lab: [r for r in rids if cfg['train'][r] == lab] for lab in LABELS}

    # logits_at keeps, for one embeddings() result and one ensemble, what the temperature scan (39
    # stop-split closures) and the report closures recomputed at every call of a factorized head: the
    # array it returned at each theta (returned again, the same object, read only) and, under the latent
    # store, each member's m.A(E), the very call f_from makes on the very same tensor, which the
    # member's f_from_a then contracts with b(theta) as f_from does. Nothing is computed differently, so
    # every number is the old one bit for bit. Es and the members are held by reference and compared
    # with `is` (an id() is handed on once an object is collected), the weights by their version
    # counters; embeddings() empties the cache, and a closure that makes its own embeddings (a training
    # checkpoint) does not use it. The concatenation networks (_concat_logits) are unchanged.
    _LC = {}

    def embeddings():
        """Reference embeddings do not depend on theta, so they are computed once per pass.
        Under LADDER_EMB_STORE=a they are reduced at once to the K-vectors a(Phi). For the
        concatenation network nothing is theta-free: each member gets an empty cache of its
        reference logits per theta, filled by _concat_logits and dropped with the pass."""
        _LC.clear()                               # logits_at's cache belongs to the previous pass
        if CONCAT and not LATE:
            return [dict() for _ in models]
        Es = []
        for m in models:
            m.eval(); E = emb_all(m, ref_f, ref_m)
            if EMB_STORE == 'a' and not LATE:
                with torch.no_grad():
                    E = torch.cat([m.A(E[i:i+EMB_CHUNK]) for i in range(0, len(E), EMB_CHUNK)])
            Es.append(E); m.train()
        return Es

    # LADDER_LOGIT_CACHE=<dir> (with LADDER_SCORE_FROM): a concatenation member's log ratio on the
    # reference at a theta is kept on disk, keyed by the model, the member, the theta and a fingerprint
    # of the reference features, so the strict test and the truncation test of a model read what its
    # standard test computed (the same reference and the same held-out points) instead of evaluating
    # the network again. The values are the same float32 numbers either way. Unset, nothing is kept.
    _LCACHE = os.environ.get('LADDER_LOGIT_CACHE', '') if (SCORE_FROM and CONCAT) else ''
    if _LCACHE:
        import hashlib
        _h = hashlib.md5(); _h.update(np.int64(Nref).tobytes())
        _h.update(ref_f[::max(1, Nref//2000)].detach().cpu().numpy().tobytes())
        _h.update(ref_m[::max(1, Nref//2000)].detach().cpu().numpy().tobytes())
        _REFKEY = _h.hexdigest()[:16]
        _MKEY = os.path.basename(os.path.realpath(SCORE_FROM)).replace('.pt', '')
        os.makedirs(_LCACHE, exist_ok=True)

    def _concat_logits(m, cache, th):
        """A concatenation member's log ratio on the whole reference at one theta (th holds the
        same theta on every row), computed in chunks and cached for the rest of the pass."""
        key = tuple(np.round(th[0].detach().cpu().numpy().astype(np.float64), 10))
        if key not in cache:
            f = None
            if _LCACHE:
                _mi = [i for i, x in enumerate(models) if x is m][0]
                _tk = hashlib.md5(np.array(key, np.float64).tobytes()).hexdigest()[:16]
                f = f'{_LCACHE}/{_MKEY}_m{_mi}_{_tk}_{_REFKEY}.npy'
                if os.path.exists(f):
                    cache[key] = torch.from_numpy(np.load(f)).to(DEV)
                    return cache[key]
            was = m.training; m.eval()
            with torch.no_grad():
                cache[key] = torch.cat([m(ref_f[i:i+EMB_CHUNK], ref_m[i:i+EMB_CHUNK], th[i:i+EMB_CHUNK])
                                        for i in range(0, Nref, EMB_CHUNK)])
            m.train(was)
            if f:
                _tmp = f[:-4] + f'.tmp{os.getpid()}.npy'
                np.save(_tmp, cache[key].detach().cpu().numpy()); os.replace(_tmp, f)
        return cache[key]

    def fval(m, E, th):
        """The member's log ratio from what embeddings() stored for it."""
        if LATE:
            return m.f_from(E, th)
        if CONCAT:
            return _concat_logits(m, E, th)
        return m.f_from_a(E, th) if EMB_STORE == 'a' else m.f_from(E, th)

    def _lcache(Es):
        """logits_at's cache (_LC) for these embeddings, these members and their present weights;
        emptied and started again if any of the three is not the one it was made for."""
        ver = [p._version for m in models for p in m.parameters()]
        if not (_LC.get('Es') is Es and len(_LC['models']) == len(models) and _LC['ver'] == ver
                and all(a is b for a, b in zip(_LC['models'], models))):
            _LC.clear(); _LC.update(Es=Es, models=list(models), ver=ver, a={}, f={})
        return _LC

    def logits_at(Es, theta, cache=True):
        th = torch.tensor(tn(theta), device=DEV).float().expand(Nref, cfg['ntheta'])
        c = _lcache(Es) if cache and not CONCAT else None
        if c is not None:
            key = th[0].cpu().numpy().tobytes()           # the float32 theta the members read
            if key in c['f']:
                return c['f'][key]
        def fv(i, m, E):
            if c is None or EMB_STORE == 'a' or type(m).f_from is not CondPFN.f_from:
                return fval(m, E, th)
            if i not in c['a']:
                c['a'][i] = m.A(E)                        # f_from(E, th) = f_from_a(A(E), th)
            return m.f_from_a(c['a'][i], th)
        with torch.no_grad():
            # the ensemble is combined as the MEAN OF LOGITS (a geometric mean of density
            # ratios); downstream reloads must use the same rule
            f = np.mean([fv(i, m, E).cpu().numpy() for i, (m, E) in enumerate(zip(models, Es))], 0)
        if c is not None:
            f.flags.writeable = False; c['f'][key] = f
        return f

    def weights_from(f, T=1.0):
        w = np.exp((f - f.max())/T); w /= w.sum()
        return w, float(1.0/np.sum(w**2))               # weights and their effective count

    def closure(which, T=1.0, want_controls=False, Es=None):
        idxs = stop_idx if which == 'stop' else rep_idx
        own = Es is None                 # a training checkpoint: these embeddings are read here only
        if own: Es = embeddings()
        out = {}; ctrl = {}; uni = np.full(Nref, 1.0/Nref)
        for rid, theta in cfg['held'].items():
            w, neff = weights_from(logits_at(Es, theta, cache=not own), T); po = {}; cu = {}
            for o in OBS:
                ot = obsvals(rid, o, idxs[rid]); b = BINS[(rid, o)]
                p, nb = pulls(robs[o], w, ot, b)
                po[o] = width_of(p)
                if want_controls:
                    pu, _ = pulls(robs[o], uni, ot, b)
                    cu[o] = dict(width_uniform=width_of(pu), nbins=nb,
                                 pull_mean=float(np.mean(p)) if len(p) else float('nan'))
            out[rid] = po
            if want_controls: ctrl[rid] = dict(N_eff=neff, per_obs=cu)
        return (out, ctrl) if want_controls else out

    def master(cl): return float(np.mean([np.mean(list(po.values())) for po in cl.values()]))

    def fit_temperature(Es):
        """Post-hoc temperature calibration (Guo et al. 2017): rescale the log-ratio by T so
        the softmax weights exp(f/T) are correctly sharp. T is chosen on the STOP split by
        minimizing |width - 1| and applied to the disjoint REPORT split, so it can never see
        the reported number. T=1 is the identity, so this only helps a mis-scaled ratio."""
        # The grid has to be fine where the answer lives. The original grid was
        # [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 3.0], with nothing between 1.0 and 1.2,
        # and the Stage C anchor head was assigned 1.2 when its optimum under this same objective
        # is 1.10: on twelve fresh validation points the rms closure of all six observables is
        # 0.83 percent at 1.2 and 0.65 at 1.10. A coarse grid is a systematic, not a convenience.
        best_T, best_d = 1.0, None
        for T in T_GRID:
            d = abs(master(closure('stop', T=T, Es=Es)) - 1.0)
            if best_d is None or d < best_d: best_d, best_T = d, T
        return best_T

    step = 0; best = None; traj = []
    revived = {}
    MSTEP = {}                         # g3sec3/dctr: each member's step inside the current segment (resume)
    SCORE_T = None
    if SCORE_FROM:
        _sv = torch.load(SCORE_FROM, map_location=DEV, weights_only=False)
        assert len(_sv['models']) == len(models), f'{SCORE_FROM} holds {len(_sv["models"])} members, not {len(models)}'
        if CONCAT:
            _scales = _sv['emb_scale']
        else:
            _scales = list(np.load(SCORE_FROM.replace('_trunk.pt', '_cond.npz'))['emb_scale_used'])
        for _m, _sc in zip(models, _scales):
            _tgt = getattr(_m, 'g', _m)
            _tgt.emb_scale = float(_sc); _tgt.emb_auto = False
        SCORE_T = float(_sv['temperature'])
        best = (0.0, 'loaded', float('nan'), _sv['models'])
        print(f'[{tag}] SCORING {SCORE_FROM}: {len(models)} members, T={SCORE_T} as trained', flush=True)
    if RESUME and os.path.exists(RESUME):
        _rs = torch.load(RESUME, map_location='cpu', weights_only=False)
        assert (_rs['steps'], _rs['ens'], _rs['ckpts']) == (STEPS, len(models), CKPTS), \
            f'{RESUME} was written by another configuration'
        for mi, m in enumerate(models):
            m.load_state_dict(_rs['models'][mi])
            _tgt = getattr(m, 'g', m); _tgt.emb_scale = float(_rs['emb_scale'][mi]); _tgt.emb_auto = False
            opts[mi].load_state_dict(_rs['opts'][mi]); schs[mi].load_state_dict(_rs['schs'][mi])
            gens[mi].set_state(_rs['gens'][mi])
        step, traj, revived, best = _rs['step'], _rs['traj'], _rs['revived'], _rs['best']
        MSTEP.update(_rs.get('mstep', {}))
        print(f'[{tag}] RESUMED from {RESUME} at step {step} (best so far step {best[1] if best else None})'
              + (f', members inside the next segment at steps {dict(MSTEP)}' if MSTEP else ''), flush=True)

    def save_resume():
        torch.save(dict(steps=STEPS, ens=len(models), ckpts=CKPTS, step=step, traj=traj, revived=revived, mstep=dict(MSTEP),
                        best=best, models=[m.state_dict() for m in models],
                        emb_scale=[m.emb_scale for m in models],
                        opts=[o.state_dict() for o in opts], schs=[s.state_dict() for s in schs],
                        gens=[g_.get_state() for g_ in gens]), RESUME + '.tmp')
        os.replace(RESUME + '.tmp', RESUME)

    def member_sd(mi, npb=20000):
        npb = min(Nref, npb)
        pth = torch.tensor(tn(list(cfg['held'].values())[0]),
                           device=DEV).float().expand(npb, cfg['ntheta'])
        m = models[mi]; m.eval()
        with torch.no_grad():
            if CONCAT:
                sd_i = float(torch.cat([m(ref_f[i:min(i+EMB_CHUNK, npb)], ref_m[i:min(i+EMB_CHUNK, npb)],
                                          pth[i:min(i+EMB_CHUNK, npb)]) for i in range(0, npb, EMB_CHUNK)]
                                       ).cpu().numpy().std())
            else:
                E = emb_all(m, ref_f[:npb], ref_m[:npb])
                sd_i = float(m.f_from(E, pth).cpu().numpy().std())
        m.train()
        return sd_i

    _done = bool(PATIENCE and best is not None and step - best[1] >= PATIENCE)   # only after a resume
    if ARCH_TIME and not SCORE_FROM:
        print(f'[{tag}] time: {_atime() - _T_START:.1f} s from start to the first training segment '
              f'(staging, normalization, emb scale{", resume load" if step else ""})', flush=True)
    for ck in ([] if SCORE_FROM or _done else [c for c in CKPTS if c > step]):
        _ta = _atime()
        # revive BEFORE the segment, so a fresh member always trains before it is judged,
        # with a cosine over its REMAINING budget so it actually learns
        if REVIVE and step > 0 and not MSTEP:          # MSTEP: resumed inside a segment, checked when it began
            for mi in range(ENS):
                sd_i = member_sd(mi)
                if sd_i < 1e-3:
                    revived[mi] = revived.get(mi, 0) + 1
                    ns = SEED_OFFSET + 100 + 10*mi + revived[mi]
                    torch.manual_seed(ns)
                    m2 = make_model(Cdim, cfg['ntheta'], K).to(DEV)
                    models[mi] = m2
                    opts[mi] = (torch.optim.Adam(m2.parameters(), LR) if WD == 0.0 else
                                torch.optim.AdamW(m2.parameters(), LR, weight_decay=WD))
                    schs[mi] = torch.optim.lr_scheduler.CosineAnnealingLR(
                        opts[mi], max(STEPS - step, 1), eta_min=LR/100)
                    best = None   # snapshots holding the collapsed member are not selectable
                    print(f'[{tag}] member {mi} COLLAPSED by step {step} '
                          f'(logit sd {sd_i:.1e}); reinitialized with seed {ns}', flush=True)
        _tb = _atime(); _nst = ck - step
        _nms = sum(ck - MSTEP.get(mi, step) for mi in range(len(models)))     # member steps this job runs
        _TRAINING.append(True)
        for mi, m in enumerate(models):
            opt, sch, g = opts[mi], schs[mi], gens[mi]
            _s0 = MSTEP.get(mi, step)
            for _k in range(ck - _s0):
                if POINT_SAMPLING:
                    # one draw per theta LABEL, then a run at that label: a label carried by
                    # many runs (the 20 Herwig pseudo-runs) no longer dominates the draws
                    plab = LABELS[int(torch.randint(len(LABELS), (1,), generator=g))]
                    rl = BY_LABEL[plab]; j = rl[int(torch.randint(len(rl), (1,), generator=g))]
                else:
                    j = rids[int(torch.randint(len(rids), (1,), generator=g))]
                ir = torch.randint(Nref, (1024,), generator=g)
                if (mi, j) in POOL:
                    pool_ = POOL[(mi, j)]
                    it = torch.from_numpy(pool_[torch.randint(len(pool_), (1024,), generator=g).numpy()])
                else:
                    it = torch.randint(len(tf[j]), (1024,), generator=g)
                _fj, _mj = fetch(j, np.sort(it.numpy()) if MMAP else it)
                fb = torch.cat([ref_f[ir], _fj.to(DEV)]); mb = torch.cat([ref_m[ir], _mj.to(DEV)])
                th = torch.tensor(tn(cfg['train'][j]), device=DEV).float().expand(2048, cfg['ntheta'])
                loss = bce(m.f_from(m.emb(fb, mb), th), lab); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
                if RESUME:
                    _cur = _s0 + _k + 1
                    _halt = bool(_STOP) or TEST_STOP == f'{mi}:{_cur}'
                    if _halt or (RESUME_EVERY and _cur % RESUME_EVERY == 0 and _cur < ck):
                        MSTEP[mi] = _cur; save_resume()
                        if _halt:
                            print(f'[{tag}] STOPPED at member {mi} step {_cur} of segment {step}-{ck}: resume '
                                  f'written', flush=True)
                            os._exit(75)
            MSTEP[mi] = ck
        _tc = _atime()
        if RESUME and RESUME_EVERY:
            save_resume()              # the segment trained, its closure check pending
        step = ck
        ms = master(closure('stop'))
        MSTEP.clear()
        _td = _atime()
        traj.append((ck, ms))
        # select on |width - 1|: the null is 1, and minimizing the width itself would reward
        # over-dispersed weights whose inflated errors shrink every pull.
        # A non-finite width (possible transiently around a revival) is never selectable.
        score = abs(ms - 1.0)
        if np.isfinite(ms) and (best is None or score < best[0]):
            best = (score, ck, ms, [{kk: vv.detach().cpu().clone() for kk, vv in m.state_dict().items()}
                                    for m in models])
        print(f'[{tag}] step {ck}: stop-width={ms:.3f} (|w-1|={score:.3f})', flush=bool(RESUME))
        if RESUME:
            save_resume()
        if ARCH_TIME:
            _te = _atime()
            print(f'[{tag}] time at step {ck}: {_nst} steps x {len(models)} members {_tc - _tb:.2f} s '
                  f'({1e3*(_tc - _tb)/max(_nms, 1):.4f} ms per member step), revive check '
                  f'{_tb - _ta:.2f} s, stop eval {_td - _tc:.2f} s, save {_te - _td:.2f} s', flush=True)
        if PATIENCE and best is not None and ck - best[1] >= PATIENCE:
            print(f'[{tag}] stopping at step {ck}: the stop width has not improved for {PATIENCE} steps '
                  f'(best at step {best[1]})', flush=True)
            break
    if best is None:                   # only possible if a revival hit the final segment
        best = (abs(traj[-1][1]-1.0), step, traj[-1][1],
                [{kk: vv.detach().cpu().clone() for kk, vv in m.state_dict().items()}
                 for m in models])
    for m, st in zip(models, best[3]): m.load_state_dict(st)
    print(f'[{tag}] selected step {best[1]} with stop-width {best[2]:.3f}; reporting on disjoint split')

    Es_final = embeddings()
    Traw = master(closure('report', T=1.0, Es=Es_final))
    if SCORE_FROM and SCORE_T_MODE == 'refit':
        T = fit_temperature(Es_final)                     # D11: the training run's own procedure
    elif SCORE_FROM and SCORE_T_MODE == 'table':
        assert _SO is not None and _SO.T_DIR, 'LADDER_SCORE_T=table reads the refitted temperature from T_DIR'
        T = _SO.temperature(_SO.model_key(SCORE_FROM))
    elif SCORE_FROM and SCORE_T_MODE != 'trained':
        T = float(SCORE_T_MODE)
    else:
        T = SCORE_T if SCORE_FROM else fit_temperature(Es_final)
    _tsrc = ('fit on stop split' if not SCORE_FROM else 'as trained' if SCORE_T_MODE == 'trained'
             else 'refit on the stop split' if SCORE_T_MODE == 'refit' else f'given ({SCORE_T_MODE})')
    print(f'[{tag}] temperature T={T} ({_tsrc}); raw report width={Traw:.3f}')
    rep, ctrl = closure('report', T=T, want_controls=True, Es=Es_final)
    # ARCH_DUMP_CTRL=<file.json>: the per-run report closure, the per-run uniform-weight control, N_eff and
    # pull means, and the per-run calibration null (two halves of the same run, the estimator below), for
    # the residual-fraction and distance analyses of lmx_runs/arch
    if os.environ.get('ARCH_DUMP_CTRL', ''):
        _cal = {}
        for rid in cfg['held']:
            _cal[str(rid)] = {}
            for o in OBS:
                ot = obsvals(rid, o, rep_idx[rid]); b = BINS[(rid, o)]; _v = []
                for r in range(3):
                    pr = np.random.default_rng(1_000_000 + 1000*r + rid).permutation(len(ot)); h = len(ot)//2
                    _v.append(width_of(pulls(ot[pr[:h]], np.full(h, 1.0/h), ot[pr[h:]], b)[0]))
                _cal[str(rid)][o] = float(np.nanmedian(_v))
        _rmean = {o: float(np.mean(robs[o])) for o in OBS}
        _hmean = {str(rid): {o: float(np.mean(obsvals(rid, o, rep_idx[rid]))) for o in OBS} for rid in cfg['held']}
        _hsd = {str(rid): {o: float(np.std(obsvals(rid, o, rep_idx[rid]))) for o in OBS} for rid in cfg['held']}
        _wm = {}
        for rid, theta in cfg['held'].items():
            w, _ = weights_from(logits_at(Es_final, theta), T)
            _wm[str(rid)] = {o: float(np.sum(w*robs[o])) for o in OBS}
        json.dump(dict(T=T, held={str(r): list(map(float, t)) for r, t in cfg['held'].items()},
                       report={str(r): rep[r] for r in cfg['held']},
                       ctrl={str(r): ctrl[r] for r in cfg['held']}, calib=_cal,
                       ref_mean=_rmean, held_mean=_hmean, held_sd=_hsd, weighted_mean=_wm,
                       n_report={str(r): int(len(rep_idx[r])) for r in cfg['held']}, N_ref=int(Nref)),
                  open(os.environ['ARCH_DUMP_CTRL'], 'w'), indent=1)
        print(f'[{tag}] per-run controls written to {os.environ["ARCH_DUMP_CTRL"]}', flush=True)
    # LADDER_DUMP_WEIGHTS=1 saves the normalized reference weights at every held-out point
    # (output/models/<stage><suffix>_w_<rid>.npy), for the weight panel of the wide scan
    if os.environ.get('LADDER_DUMP_WEIGHTS', '') == '1':
        for rid, theta in cfg['held'].items():
            np.save(f'output/models/{tag}{SUF}_w_{rid}.npy', weights_from(logits_at(Es_final, theta), T)[0])
    # LADDER_TRUNCATE=1: the ensemble's log ratio on the reference at the held-out points and at 48
    # points uniform in the box, truncated to its leading r singular components and scored at the
    # held-out points as above, with the same temperature (Sec. 3.6, the DCTR network)
    trunc = None
    if os.environ.get('LADDER_TRUNCATE', '') == '1':
        assert not WHITEN, 'the truncation test takes the box points in the unwhitened convention'
        held_ids = list(cfg['held'])
        U48 = np.random.default_rng(0).uniform(-1.0, 1.0, size=(48, cfg['ntheta']))
        cols = [np.asarray(cfg['held'][r], np.float64) for r in held_ids] + [norm[:, 0] + u*norm[:, 1] for u in U48]
        Fm = np.stack([logits_at(Es_final, th) for th in cols], 1).astype(np.float64)     # events x points
        def trunc_closure(F):
            ws = []
            for j, rid in enumerate(held_ids):
                w, _ = weights_from(F[:, j], T)
                ws.append(np.mean([width_of(pulls(robs[o], w, obsvals(rid, o, rep_idx[rid]), BINS[(rid, o)])[0]) for o in OBS]))
            return float(np.mean(ws))
        Uv, Sv, Vt = np.linalg.svd(Fm, full_matrices=False)
        d_ = cfg['ntheta']; K2_ = 1 + d_ + d_*(d_ + 1)//2
        ranks = [r for r in range(1, len(Sv) + 1) if r <= 12 or r % 4 == 0 or r in (K2_, d_ + 1)]
        full_ = trunc_closure(Fm)
        tc = {r: trunc_closure((Uv[:, :r]*Sv[:r]) @ Vt[:r]) for r in ranks}
        within = [r for r in ranks if tc[r] - full_ <= 0.02]
        trunc = dict(n_points=len(cols), K2=K2_, closure_full=full_, closure_truncated={str(r): v for r, v in tc.items()},
                     singular_values=(Sv/Sv[0]).tolist(), rank_within_0_02=(min(within) if within else None))
        print(f'[{tag}] truncation: full {full_:.3f}, within 0.02 from r={trunc["rank_within_0_02"]}; '
              + ' '.join(f'r={r}:{v:.3f}' for r, v in tc.items()), flush=True)
    # calibration check: two disjoint halves of the SAME held run, identical estimator and
    # identical bins. This should also be 1; its deviation is the ruler's own miscalibration.
    calib = {o: [] for o in OBS}
    for o in OBS:
        for rid in cfg['held']:
            ot = obsvals(rid, o, rep_idx[rid]); b = BINS[(rid, o)]
            for r in range(3):
                pr = np.random.default_rng(1_000_000 + 1000*r + rid).permutation(len(ot))
                h = len(ot)//2
                o1, o2 = ot[pr[:h]], ot[pr[h:]]
                p, _ = pulls(o1, np.full(len(o1), 1.0/len(o1)), o2, b)
                calib[o].append(width_of(p))
    calib_med = {o: float(np.nanmedian(calib[o])) for o in OBS}
    calib_sd = {o: float(np.nanstd(calib[o])) for o in OBS}
    per_obs = {o: float(np.mean([rep[rid][o] for rid in cfg['held']])) for o in OBS}
    uni_obs = {o: float(np.mean([ctrl[rid]['per_obs'][o]['width_uniform'] for rid in cfg['held']]))
               for o in OBS}
    result = dict(master=master(rep), master_raw=Traw, temperature=T,
                  rank_K=K, best_step=best[1], stop_trajectory=traj,
                  per_obs=per_obs, width_uniform=uni_obs,
                  gain_over_uniform={o: round(uni_obs[o]/per_obs[o], 2) for o in OBS},
                  calibration_check=calib_med, calibration_spread=calib_sd,
                  N_eff={str(cfg['held'][rid]): ctrl[rid]['N_eff'] for rid in cfg['held']},
                  N_ref=Nref, min_count=MIN_COUNT,
                  nbins_used={o: int(np.mean([ctrl[rid]['per_obs'][o]['nbins'] for rid in cfg['held']]))
                              for o in OBS},
                  pull_mean={o: float(np.mean([ctrl[rid]['per_obs'][o]['pull_mean'] for rid in cfg['held']]))
                             for o in OBS},
                  per_point={str(cfg['held'][rid]): rep[rid] for rid in cfg['held']})
    if trunc is not None:
        result['truncation'] = trunc
    if SCORE_FROM:
        result.update(scored_from=SCORE_FROM, data=DATA, n_held_events={str(r): int(len(SH[r])) for r in cfg['held']})
        # LADDER_TRAINED_RESULT=<the result file the training wrote>: a scoring that stands in for the
        # training's own standard test keeps the training's record (the selected step and the stop
        # trajectory), which the network carries unchanged and make_numbers.py reads
        _trf = os.environ.get('LADDER_TRAINED_RESULT', '')
        if _trf:
            _trd = json.load(open(_trf)); _trd = _trd if 'master' in _trd else list(_trd.values())[0]
            assert abs(float(_trd['temperature']) - SCORE_T) < 1e-12 and int(_trd['rank_K']) == K, \
                f'{_trf} is not the training of {SCORE_FROM} (T {_trd["temperature"]} against {SCORE_T})'
            result.update(best_step=_trd['best_step'], stop_trajectory=_trd['stop_trajectory'], training_record=_trf)
        if SCORE_T_MODE != 'trained' or _remove:
            # the rerun's record: where the temperature came from, the observables, and the
            # same test at the temperature stored with the model
            _sw = master(closure('stop', T=T, Es=Es_final))
            _swt = master(closure('stop', T=SCORE_T, Es=Es_final))
            result.update(temperature_trained=SCORE_T, temperature_source=SCORE_T_MODE,
                          stop_width=_sw, stop_width_at_trained_T=_swt,
                          master_at_trained_T=master(closure('report', T=SCORE_T, Es=Es_final)),
                          beam_photons=_SO.MODE if _SO is not None else 'keep',
                          data_realpath=os.path.realpath(DATA), model_realpath=os.path.realpath(SCORE_FROM))
            if SCORE_T_MODE == 'refit' and _SO is not None and _SO.T_DIR:
                _SO.write_temperature(_SO.model_key(SCORE_FROM), dict(
                    T=T, T_trained=SCORE_T, stop_width=_sw, stop_width_at_trained_T=_swt,
                    objective='|master width - 1| on the stop split (r2_ladder.fit_temperature)', grid=T_GRID,
                    data=DATA, data_realpath=os.path.realpath(DATA), beam_photons=_SO.MODE,
                    scored_from=SCORE_FROM, tool='r2_ladder.py LADDER_SCORE_T=refit'))
        print(f'[{tag}] RESULT width={result["master"]:.3f} (null 1.0), scored from {SCORE_FROM}')
        return result
    # export: cached A-vectors + B nets + the conventions needed to rebuild f, plus a checksum
    Es = embeddings()
    if CONCAT:
        # the concatenation network has no theta-free event vectors to export: save it whole,
        # with everything needed to evaluate it, and the member logit sds for the dead check
        chk_theta = list(cfg['held'].values())[0]
        with torch.no_grad():
            _th = torch.tensor(tn(chk_theta), device=DEV).float().expand(Nref, cfg['ntheta'])
            _sds = [float(fval(_m, _E, _th).cpu().numpy().std()) for _m, _E in zip(models, Es)]
        for _mi, _sd in enumerate(_sds):
            print(f'[{tag}] member {_mi} logit sd = {_sd:.3e}')
        torch.save(dict(models=[m.state_dict() for m in models], head_kind=HEAD_KIND,
                        emb_scale=[float(m.emb_scale) for m in models], feat_mu=FMU, feat_sd=FSD,
                        phi_sizes=PHI_SIZES, f_sizes=F_SIZES, act=ACT_NAME, ens=ENS,
                        ntheta=cfg['ntheta'], norm=norm, temperature=T, combine='mean_logits',
                        train_rids=sorted(cfg['train']), held_rids=sorted(cfg['held']),
                        fitted_theta=[cfg['train'][r] for r in sorted(cfg['train'])],
                        member_logit_sd=_sds),
                   f'output/models/{tag}{SUF}_concat.pt')
    else:
        with torch.no_grad():
            AE = np.stack([E.cpu().numpy() if EMB_STORE == 'a' else
                           np.concatenate([m.A(E[i:i+EMB_CHUNK]).cpu().numpy()
                                           for i in range(0, len(E), EMB_CHUNK)])
                           for m, E in zip(models, Es)])                           # (ENS, Nref, K)
        if ADDITIVE:
            # Export the AUGMENTED vectors [a, g, 1] and [b, 1, c] so that every downstream reader,
            # which forms AE @ b(theta) and knows nothing about the offsets, still reconstructs
            # f = <a,b> + g + c exactly. K is the CONTRACTION width; K_bilinear is the rank.
            AE = np.concatenate([AE, np.ones((AE.shape[0], AE.shape[1], 1), AE.dtype)], -1)
        exp = dict(AE=AE, norm=norm, ntheta=cfg['ntheta'], ens=ENS, K=AE.shape[-1], K_bilinear=K,
                   additive=int(ADDITIVE), phi_norm=PHI_NORM, head_norm=HEAD_NORM,
                   init_gain=INIT_GAIN, weight_decay=WD, emb_scale=str(EMB_SCALE),
                   emb_scale_used=np.array([m.emb_scale for m in models]),
                   act=ACT_NAME, nlayers=len(F_SIZES)+1, combine='mean_logits', temperature=T,
                   feat_mu=FMU.numpy(), feat_sd=FSD.numpy(),
                   phi_sizes=np.array(PHI_SIZES), f_sizes=np.array(F_SIZES),
                   whiten=int(WHITEN))
        for mi, m in enumerate(models):
            Ws = [l.weight.detach().cpu().numpy() for l in m.B if isinstance(l, nn.Linear)]
            bs = [l.bias.detach().cpu().numpy() for l in m.B if isinstance(l, nn.Linear)]
            if ADDITIVE:
                # insert the constant-1 output between b and c, matching the extra column above
                Ws[-1] = np.concatenate([Ws[-1][:K], np.zeros((1, Ws[-1].shape[1]), Ws[-1].dtype),
                                         Ws[-1][K:K+1]], 0)
                bs[-1] = np.concatenate([bs[-1][:K], np.ones(1, bs[-1].dtype), bs[-1][K:K+1]])
            if WHITEN:
                # reader: h = W1' tn_base + b1'.  training: h = W1 (M (tn_base - mu)) + b1.
                # equal for all theta when W1' = W1 M and b1' = b1 - W1 M mu. float64 because the
                # rescaling spans a factor of a few and the reader upcasts anyway.
                _W0 = np.asarray(Ws[0], np.float64)
                bs[0] = np.asarray(bs[0], np.float64) - _W0 @ (_wm @ _wmu)
                Ws[0] = _W0 @ _wm
            for li, (W, b) in enumerate(zip(Ws, bs)):
                exp[f'B{mi}_W{li}'] = W; exp[f'B{mi}_b{li}'] = b
            if HEAD_KIND in MIXTURE_KINDS:
                for li, l in enumerate([l for l in m.BH if isinstance(l, nn.Linear)]):
                    exp[f'BH{mi}_W{li}'] = l.weight.detach().cpu().numpy(); exp[f'BH{mi}_b{li}'] = l.bias.detach().cpu().numpy()
            if HEAD_KIND == 'geometric3':
                for li, l in enumerate([l for l in m.BP if isinstance(l, nn.Linear)]):
                    exp[f'BP{mi}_W{li}'] = l.weight.detach().cpu().numpy(); exp[f'BP{mi}_b{li}'] = l.bias.detach().cpu().numpy()
        exp['head_kind'] = HEAD_KIND
        chk_theta = list(cfg['held'].values())[0]
        th = torch.tensor(tn(chk_theta), device=DEV).float().expand(Nref, cfg['ntheta'])
        with torch.no_grad():
            exp['f_checksum'] = np.mean([fval(m, E, th).cpu().numpy() for m, E in zip(models, Es)], 0)[:256]
        exp['f_checksum_theta'] = np.array(chk_theta, dtype=float)
        # The run ids this head was actually fitted on. Without them nothing downstream can tell
        # which design an export belongs to, and two designs of the same stage can share a box and
        # a run count exactly, which is the case for the 64 and 112 point Herwig designs and for the
        # two mixture data sets. The packager ships the design for support(), so shipping the wrong
        # one is a head that misreports where it was trained. This makes that checkable.
        exp['train_rids'] = np.array(sorted(cfg['train']), dtype=np.int64)
        exp['held_rids'] = np.array(sorted(cfg['held']), dtype=np.int64)
        # The run ids alone are not enough. The two mixture data sets number their runs identically,
        # 9700 upward from a fixed base, and hold the same 192 runs at the same reference size, so a
        # head trained on one and shipped with the other's design would match on every attribute
        # except the parameter values themselves. Record those.
        exp['fitted_theta'] = np.array([cfg['train'][r] for r in sorted(cfg['train'])], dtype=float)
        # Replay the export the way every downstream reader does (AE @ b(theta), numpy, no torch)
        # and require it to agree with the model. This is what makes the additive offsets safe:
        # they are folded into the exported vectors, so a reader that knows nothing about them is
        # still exact, and if that ever stops being true the run fails here rather than silently.
        _relu = lambda z: np.maximum(z, 0.0)
        _npact = {'relu': _relu, 'silu': lambda z: z/(1+np.exp(-z)),
                  'gelu': lambda z: 0.5*z*(1+np.tanh(np.sqrt(2/np.pi)*(z+0.044715*z**3)))}[ACT_NAME]
        _nl = sum(1 for kk in exp if kk.startswith('B0_W'))
        _fr = np.zeros(256)
        def _bnet(prefix, mi, xin):
            x = xin
            for li in range(_nl):
                x = x @ exp[f'{prefix}{mi}_W{li}'].T + exp[f'{prefix}{mi}_b{li}']
                if li < _nl-1: x = _npact(x)
            return x.ravel()
        for mi in range(ENS):
            # tn_base, not tn: the replay exists to verify that a reader knowing only the
            # exported arrays reproduces the model, so it must use the reader's convention. With
            # whitening off the two are identical, so this changes nothing for the published path.
            x0 = tn_base(chk_theta).reshape(1, -1).astype(np.float64)
            if HEAD_KIND == 'geometric3':
                _ns = exp['B0_W0'].shape[1]; _nh = exp['BH0_W0'].shape[1]; _np3 = exp['BP0_W0'].shape[1]
                assert _ns + _nh + _np3 + 2 == cfg['ntheta'], f'{_ns}+{_nh}+{_np3}+2 is not {cfg["ntheta"]}'
                lS = exp['AE'][mi, :256] @ _bnet('B', mi, x0[:, :_ns])
                lH = exp['AE'][mi, :256] @ _bnet('BH', mi, x0[:, _ns:_ns+_nh])
                lP = exp['AE'][mi, :256] @ _bnet('BP', mi, x0[:, _ns+_nh:_ns+_nh+_np3])
                xH = float(np.clip(0.5 + 0.5*x0[0, -2], 0.0, 1.0)); xP = float(np.clip(0.5 + 0.5*x0[0, -1], 0.0, 1.0))
                _fr += (1.0 - xH - xP)*lS + xH*lH + xP*lP
            elif HEAD_KIND in MIXTURE_KINDS:
                # block sizes from the networks themselves: the old literal 0:3 and 3:6 were the
                # seven-parameter mixture and would silently mis-slice any other one.
                _ns = exp['B0_W0'].shape[1]; _nh = exp['BH0_W0'].shape[1]
                assert _ns + _nh + 1 == cfg['ntheta'], f'{_ns}+{_nh}+1 is not {cfg["ntheta"]}'
                lS = exp['AE'][mi, :256] @ _bnet('B', mi, x0[:, :_ns])
                lH = exp['AE'][mi, :256] @ _bnet('BH', mi, x0[:, _ns:_ns+_nh])
                fmix = float(np.clip(0.5 + 0.5*x0[0, -1], 0.0, 1.0))
                if HEAD_KIND == 'geometric':
                    _fr += (1.0 - fmix)*lS + fmix*lH
                else:
                    with np.errstate(divide='ignore'):
                        _fr += np.logaddexp(np.log1p(-fmix) + lS, np.log(fmix) + lH)
            else:
                _fr += exp['AE'][mi, :256] @ _bnet('B', mi, x0)
        _fr /= ENS
        _err = float(np.max(np.abs(_fr - exp['f_checksum'])))
        print(f'[{tag}] export replay max|df| = {_err:.2e}')
        assert _err < 1e-3, f'{tag}: exported AE @ b(theta) does not reproduce f (max err {_err:.2e})'
        # A member whose logit is constant is a dead network. Averaging it into the ensemble
        # divides the live signal by ENS/(live members), which the temperature then silently
        # absorbs. Stage B shipped with one such member once; never again unnoticed. The sds are
        # always recorded, and the artifact is saved before we raise, so nothing is lost.
        with torch.no_grad():
            _th = torch.tensor(tn(chk_theta), device=DEV).float().expand(Nref, cfg['ntheta'])
            _sds = [float(fval(_m, _E, _th).cpu().numpy().std()) for _m, _E in zip(models, Es)]
        exp['member_logit_sd'] = np.array(_sds)
        for _mi, _sd in enumerate(_sds):
            print(f'[{tag}] member {_mi} logit sd = {_sd:.3e}')
        np.savez_compressed(f'output/models/{tag}{SUF}_cond.npz', **exp)
        # Full event-side weights, so FUTURE reference events can be embedded with a
        # forward pass instead of a retrain. The 324k-era exports lacked this, which is
        # why growing the reference once forced a retrain; never again.
        torch.save(dict(models=[m.state_dict() for m in models],
                        feat_mu=FMU, feat_sd=FSD,
                        phi_sizes=PHI_SIZES, f_sizes=F_SIZES, K=K, ens=ENS,
                        ntheta=cfg['ntheta'], norm=norm, temperature=T),
                   f'output/models/{tag}{SUF}_trunk.pt')
    _dead = [i for i, v in enumerate(_sds) if v < 1e-4]
    if _dead and os.environ.get('LADDER_DEAD', 'raise') != 'report':
        raise RuntimeError(
            f'{tag} members {_dead} are DEAD (logit sd < 1e-4). The export was saved for '
            'inspection, but do not use it: retrain those seeds with LADDER_SEED_OFFSET.')
    if _dead:
        # LADDER_DEAD=report: instead of discarding hours of training, re-report on the LIVE
        # members only. logits_at() zips the enclosing `models` list with Es, so restricting
        # both in place is exactly an ensemble of the survivors. The number is flagged in
        # the result (dead_members / live_members) and the export above was written with the
        # full ensemble, so nothing about the published raise-path changes.
        live = [i for i in range(len(models)) if i not in _dead]
        print(f'[{tag}] WARNING: members {_dead} are DEAD; re-reporting on live members {live}')
        models[:] = [models[i] for i in live]
        Es_live = [Es_final[i] for i in live]
        Traw = master(closure('report', T=1.0, Es=Es_live))
        T = fit_temperature(Es_live)
        rep, ctrl = closure('report', T=T, want_controls=True, Es=Es_live)
        per_obs = {o: float(np.mean([rep[rid][o] for rid in cfg['held']])) for o in OBS}
        uni_obs = {o: float(np.mean([ctrl[rid]['per_obs'][o]['width_uniform'] for rid in cfg['held']]))
                   for o in OBS}
        result.update(master=master(rep), master_raw=Traw, temperature=T, per_obs=per_obs,
                      width_uniform=uni_obs,
                      gain_over_uniform={o: round(uni_obs[o]/per_obs[o], 2) for o in OBS},
                      N_eff={str(cfg['held'][rid]): ctrl[rid]['N_eff'] for rid in cfg['held']},
                      nbins_used={o: int(np.mean([ctrl[rid]['per_obs'][o]['nbins'] for rid in cfg['held']]))
                                  for o in OBS},
                      pull_mean={o: float(np.mean([ctrl[rid]['per_obs'][o]['pull_mean'] for rid in cfg['held']]))
                                 for o in OBS},
                      per_point={str(cfg['held'][rid]): rep[rid] for rid in cfg['held']},
                      dead_members=_dead, live_members=live)
        print(f'[{tag}] live-member temperature T={T}; raw report width={Traw:.3f}')
    if os.environ.get('ARCH_NO_REF', '') != '1':
        np.savez_compressed(f'output/models/{tag}{SUF}_ref.npz',
                            particles=ref_particles, mask=ref_pmask,
                            **{o: robs[o] for o in OBS})
    print(f'[{tag}] RESULT width={result["master"]:.3f} (null 1.0)  calib={ {o: round(calib_med[o],2) for o in OBS} }')
    print(f'[{tag}]   per_obs={ {o: round(per_obs[o],2) for o in OBS} }')
    print(f'[{tag}]   uniform-weight control={ {o: round(uni_obs[o],2) for o in OBS} }  (>1 means the model helps)')
    print(f'[{tag}]   N_eff={ {k: int(v) for k, v in result["N_eff"].items()} } of {Nref}')
    return result


def main():
    which = STAGES_ENV or (sys.argv[1] if len(sys.argv) > 1 else 'all')
    stages = ['A', 'B', 'C'] if which == 'all' else list(which)
    out = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    for s in stages:
        out[s] = run_stage(s)
        json.dump(out, open(OUT_JSON, 'w'), indent=1)
    print('R2 LADDER DONE:', {s: round(out[s]['master'], 2) for s in stages})


if __name__ == '__main__':
    main()
