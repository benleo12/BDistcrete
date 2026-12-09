#!/usr/bin/env python3
"""Closure of the released MIX26 at the 72 parameter points held out of its training, in the form of
make_stage_table.py: for each held run the reference sample, reweighted to the run's point, against the
generator's own run there, as a relative shift and a pull (the held run's statistical error and the
weighted sample's in quadrature), for the six closure observables of the other stages.

Each held point is one generator alone, at its corner of the shares, (0, 0) Sherpa, (1, 0) Herwig or
(0, 1) Pythia, so the closure does not depend on how the predictions are mixed. The head and the
reference sample are the released files, models/MIX26_head.npz and deposit/reference_MIX26.npz, whose
observables are the training bundle's, without the beam photons (tools_build_reference_g3.py checks
both against the export). The held runs are those of the fresh-only strict test, data_g3_f320_nb
(320,000 events each, the test of the paper's Table 1), read by make_stage_table.obs_of under
BEAM_PHOTONS=remove, as for the other stages.

    BEAM_PHOTONS=remove python stage_table_g3.py <release folder> <data folder> <out folder>

writes <out>/closure_MIX26.csv, <out>/closure_MIX26_summary.json and prints the STAGES.md table. With
--gap <tag> it then measures, as precision_gap.py does for the other stages, how far the reweighted means
move when a user's features are read in float32 rather than rounded to float16 as in training: 200,000
reference events of the export output/models/MIX<tag>_ref.npz embedded both ways by the released trunk, at
every held point, written to <out>/precision_gap_MIX26.json.
"""
import json, os, sys
import numpy as np
import pandas as pd

rel, data, out = sys.argv[1:4]
gap_tag = sys.argv[sys.argv.index('--gap') + 1] if '--gap' in sys.argv else None
assert os.environ.get('BEAM_PHOTONS') == 'remove', 'run with BEAM_PHOTONS=remove'
sys.path[:0] = [rel, os.getcwd()]          # the release's gentune, then the analysis scripts of the run folder
from gentune import load_head, mixture       # the release's gentune, cached before make_stage_table's import
import make_stage_table as MST               # obs_of: the held run's photon-free observables
import score_obs as SO

head = load_head(f'{rel}/models/MIX26_head.npz')
assert head.G == 3 and head.T == 1.0
ref = np.load(f'{rel}/deposit/reference_MIX26.npz')
AE = np.asarray(ref['AE'])
OBS = ['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy', 'nbaryon', 'strange']
R = {o: np.asarray(ref[o], np.float64) for o in OBS}
meta = json.load(open(f'{data}/meta.json'))
rows = []
for m in meta['held']:
    rid, th, g = int(m['rid']), np.asarray(m['theta'], np.float64), m['generator']
    assert head.corner(th) == g, (rid, g, th[-2:])
    w = head.weights(AE, th)
    neff = head.n_eff(w)
    for o in OBS:
        t = MST.obs_of({}, data, rid, o)
        mt, et = float(t.mean()), float(t.std()/np.sqrt(len(t)))
        mw = float(np.sum(w*R[o]))
        ew = float(np.sqrt(float(np.sum(w*(R[o] - mw)**2))/neff))
        rows.append(dict(run=rid, obs=o, generator=mt, reweighted=mw, rel=100.0*(mw - mt)/mt,
                         pull=(mw - mt)/np.hypot(et, ew), neff_frac=neff/len(w), n_held=len(t),
                         generator_name=g))
    print(f'{rid} {g}: N_eff/N = {neff/len(w):.3f}', flush=True)
df = pd.DataFrame(rows)
os.makedirs(out, exist_ok=True)
df.to_csv(f'{out}/closure_MIX26.csv', index=False)
print('\n| observable | worst relative shift | worst pull | held points |\n|---|---|---|---|')
for o in OBS:
    s = df[df.obs == o]
    i, j = s.rel.abs().idxmax(), s.pull.abs().idxmax()
    print(f'| {MST.PRETTY.get(o, o)} | {s.loc[i, "rel"]:+.2f}% | {s.loc[j, "pull"]:+.1f} | {len(s)} |')
print(f'\nEffective sample fraction across the held points: {df.neff_frac.min():.2f} to {df.neff_frac.max():.2f}.')
by = {g: dict(worst_rel=float(s.rel.abs().max()), worst_pull=float(s.pull.abs().max()),
              n_points=int(s.run.nunique()), neff_frac=[float(s.neff_frac.min()), float(s.neff_frac.max())])
      for g, s in df.groupby('generator_name')}
summ = dict(worst_rel=float(df.rel.abs().max()), worst_pull=float(df.pull.abs().max()),
            n_points=int(df.run.nunique()), by_generator=by)
json.dump(summ, open(f'{out}/closure_MIX26_summary.json', 'w'), indent=1)
print(json.dumps(summ, indent=1))

if gap_tag:
    from gentune.trunk import Trunk
    from gentune.features import trunk_features
    tr = Trunk(f'{rel}/models/MIX26_trunk.npz', feature_precision='float32')     # rounding by hand below
    b = np.load(f'output/models/MIX{gap_tag}_ref.npz', mmap_mode='r')
    N = len(b['mask'])
    assert N == AE.shape[1]
    sel = np.sort(np.random.default_rng(7).choice(N, min(200000, N), replace=False))
    P, Mk = np.asarray(b['particles'][sel]), np.asarray(b['mask'][sel])
    F32 = trunk_features(P)
    A32, A16 = tr.embed(F32, Mk), tr.embed(F32.astype(np.float16).astype(np.float32), Mk)
    At = np.asarray(AE[:, sel, :], np.float64)
    sd = float(np.std(At))
    res = dict(n_sub=int(len(sel)), n_ref=int(N), a16_vs_training=float(np.max(np.abs(A16 - At))/sd),
               a32_vs_training=float(np.max(np.abs(A32 - At))/sd))
    X = {o: R[o][sel] for o in OBS}
    wp = wr = 0.0
    lr, lm = [], []
    for m in meta['held']:
        th = np.asarray(m['theta'], np.float64)
        d = head.logit(A32, th)/head.T - head.logit(A16, th)/head.T
        d = d - d.mean()
        lr.append(float(np.sqrt(np.mean(d**2)))); lm.append(float(np.max(np.abs(d))))
        w32, w16 = head.weights(A32, th), head.weights(A16, th)
        nf = head.n_eff(w16)/len(w16)
        for o, x in X.items():
            m32, m16 = float(w32 @ x), float(w16 @ x)
            err = float(np.sqrt((w16 @ (x - m16)**2)/(nf*N)))
            wp, wr = max(wp, abs(m32 - m16)/err), max(wr, abs(m32 - m16)/abs(m16))
    res.update(n_points=len(meta['held']), logit_gap_rms=float(np.mean(lr)), logit_gap_max=float(np.max(lm)),
               worst_mean_shift_over_stat=wp, worst_mean_shift_relative=wr)
    json.dump(dict(MIX26=res), open(f'{out}/precision_gap_MIX26.json', 'w'), indent=1)
    print('MIX26', json.dumps(res))
