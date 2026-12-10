#!/usr/bin/env python3
"""Does the learning band cover what the weights get wrong? Sec. 3.5 of the paper (maxent_code/wifi_coverage.py) for a
mixture export of any number of generators, numpy only, on g3lib and gentune.

At every held-out point of a data set (a pure run of one generator, a corner of the simplex), the prediction of the
paper (the ensemble average at the export's temperature, no calculation imposed) of the means of 1 - T, B_total,
rho_heavy, the charged multiplicity and the baryon count is compared with the held-out run itself:

    z = (prediction - truth) / sqrt(stat_pred^2 + stat_truth^2 [+ learning^2])

stat_pred is the statistical error of the reweighted reference mean, sqrt(sum_e w_e^2 (O_e - <O>)^2), stat_truth
that of the held-out run's mean, and learning the learning band of that generator at that point, sqrt(g^T C g) with
g_k = Cov_w(O, basis_k) and C the WiFi covariance (gentune Head.learning_band, the band of the generator alone, which
at a corner is the mixture's). As wifi_coverage.py: the held-out shapes are read from the photon-free
shapes_run_<rid>.csv of the data folder, the charged multiplicity counted among the stored particles
(particles[..., 5] != 0 under the mask) and the baryon count taken from particles_full_<rid>.npz.

    python wifi_coverage_g3.py --export MIXG3X9s0_cond.npz --reference reference_G3X9s0.npz \\
        --wifi wifi_G3X9s0_fit.npz --data data_g3_f320_nb --out wifi_coverage_G3X9s0.json
The reference file gives the per-event observables (gentune.bands.reference_observables) and, when it holds AE (the
released reference_MIX17.npz), the event vectors; otherwise they come from the export. --check <published json>
compares every point with a published wifi_coverage.py output (the G = 2 check on MIX17)."""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g3lib as L
from gentune import bands

OBS = {'thrust': '1-T', 'B_total': 'B_T', 'rho_heavy': 'rho_H', 'nch': 'n_ch', 'nbaryon': 'n_baryon'}
SHAPE_COLS = {'thrust': '1_minus_thrust', 'B_total': 'B_total', 'rho_heavy': 'rho_heavy'}


def generator_of(mix, theta):
    fr = theta[mix.fr]
    for g in mix.gens:
        if np.array_equal(fr, mix.corner[g]):
            return g
    raise ValueError(f'held-out point with fractions {fr} is not a pure run')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--export', required=True); p.add_argument('--reference', required=True)
    p.add_argument('--wifi', required=True); p.add_argument('--data', required=True)
    p.add_argument('--out', required=True); p.add_argument('--check')
    a = p.parse_args()
    t0 = time.time()
    mix = L.Mixture(a.export)
    r = np.load(a.reference)
    if 'beam_photons' in r.files:
        assert str(r['beam_photons']) == 'remove', f'{a.reference}: its shapes count the beam photons'
    obs = bands.reference_observables(r)
    X = np.column_stack([obs[OBS[k]] for k in OBS])
    ae_src = a.reference if 'AE' in r.files else a.export
    AE = np.load(ae_src, mmap_mode='r')['AE']
    head0 = mix.heads[mix.gens[0]]
    A = head0.pack(AE, np.float64); del AE
    assert len(A) == len(X), (A.shape, X.shape)
    W = np.load(a.wifi); C = W['C']
    for g in mix.gens:
        mix.heads[g]._check_wifi(W, a.wifi)
    meta = json.load(open(f'{a.data}/meta.json'))
    print(f'{mix.path}: {mix.G} generators {mix.gens}, T = {mix.T}, {len(X):,} reference events (AE from {ae_src}), '
          f'{len(meta["held"])} held-out points [{time.time()-t0:.0f} s]', flush=True)
    rows = []
    for h in meta['held']:
        rid, theta = int(h['rid']), np.asarray(h['theta'], np.float64)
        g = generator_of(mix, theta)
        if 'generator' in h:
            assert h['generator'] == g, (rid, h['generator'], g)
        head, th = mix.heads[g], mix.part(theta, g)
        w = head.weights(A, th, check_box=False)
        pred = w @ X
        R = X - pred[None, :]
        stat_pred = np.sqrt((w**2) @ (R**2))
        basis = head.wifi_basis(A, th, check_box=False)
        G = (w[:, None]*R).T @ basis                                   # (5, 1 + ENS^2): Cov_w(O, basis_k)
        learn = np.sqrt(np.maximum(np.einsum('ak,kl,al->a', G, C, G), 0.0))
        check = head.learning_band(A, th, X[:, :1], a.wifi, check_box=False)[0]
        assert abs(check - learn[0]) <= 1e-9*max(abs(check), 1e-300), (check, learn[0])
        sh = pd.read_csv(f'{a.data}/shapes_run_{rid:04d}.csv', usecols=list(SHAPE_COLS.values()))
        z = np.load(f'{a.data}/particles_full_{rid:04d}.npz')
        truth_x = {k: sh[c].values.astype(np.float64) for k, c in SHAPE_COLS.items()}
        truth_x['nch'] = ((z['particles'][..., 5] != 0) & z['mask'].astype(bool)).sum(1).astype(np.float64)
        truth_x['nbaryon'] = z['nbaryon'].astype(np.float64)
        n = {len(v) for v in truth_x.values()}
        assert len(n) == 1 and n.pop() == meta['n_held_events'], (rid, {k: len(v) for k, v in truth_x.items()})
        rec = dict(rid=rid, generator=g, held_set=h.get('held_set', ''), n_held=len(sh))
        for i, k in enumerate(OBS):
            tx = truth_x[k]; truth = float(tx.mean()); st = float(tx.std(ddof=1)/np.sqrt(len(tx)))
            s0 = np.hypot(stat_pred[i], st)
            rec[k] = dict(pred=float(pred[i]), truth=truth, learn=float(learn[i]), stat_pred=float(stat_pred[i]),
                          stat_truth=st, z_without=float((pred[i] - truth)/s0),
                          z_with=float((pred[i] - truth)/np.sqrt(s0**2 + learn[i]**2)))
        rows.append(rec)
        print(f'{g:6s} {rid}: <1-T> {rec["thrust"]["pred"]:.5f} vs {rec["thrust"]["truth"]:.5f}, '
              f'z {rec["thrust"]["z_without"]:+.2f} -> {rec["thrust"]["z_with"]:+.2f}; '
              f'<n_ch> {rec["nch"]["pred"]:.3f} vs {rec["nch"]["truth"]:.3f} [{time.time()-t0:.0f} s]', flush=True)

    def summ(rs):
        return {k: dict(rms_z_without=float(np.sqrt(np.mean([x[k]['z_without']**2 for x in rs]))),
                        rms_z_with=float(np.sqrt(np.mean([x[k]['z_with']**2 for x in rs]))),
                        median_learn_over_stat=float(np.median([x[k]['learn']/np.hypot(x[k]['stat_pred'], x[k]['stat_truth'])
                                                                for x in rs])),
                        rms_rel_error=float(np.sqrt(np.mean([((x[k]['pred'] - x[k]['truth'])/x[k]['truth'])**2 for x in rs]))),
                        n_beyond_2_with=int(sum(abs(x[k]['z_with']) > 2 for x in rs)))
                for k in OBS}
    summary = summ(rows)
    per_gen = {g: summ([x for x in rows if x['generator'] == g]) for g in mix.gens}
    for k, s in summary.items():
        print(f'{k:9s} rms z {s["rms_z_without"]:.2f} without the learning band, {s["rms_z_with"]:.2f} with it; '
              f'band/stat {s["median_learn_over_stat"]:.2f}; rms relative error {100*s["rms_rel_error"]:.3f}%; '
              f'|z| > 2 with it: {s["n_beyond_2_with"]}; per generator rms z with: '
              + ', '.join(f'{g} {per_gen[g][k]["rms_z_with"]:.2f}' for g in mix.gens), flush=True)
    out = dict(note=__doc__.split('\n')[0], export=os.path.realpath(a.export), reference=os.path.realpath(a.reference),
               wifi_fit=os.path.realpath(a.wifi), data=os.path.realpath(a.data), temperature=mix.T, gens=list(mix.gens),
               n_points=len(rows), summary=summary, per_generator=per_gen, points=rows)
    if a.check:
        pub = json.load(open(a.check)); pp = {int(x['rid']): x for x in pub['points']}
        worst = {}
        for x in rows:
            q = pp[x['rid']]
            for k in OBS:
                for f in ('pred', 'learn', 'stat_pred', 'z_without', 'z_with'):
                    d = abs(x[k][f] - q[k][f])/max(abs(q[k][f]), 1e-12)
                    worst[f] = max(worst.get(f, 0.0), d)
        out['check'] = dict(published=os.path.realpath(a.check), n_points=len(pp), max_rel_diff=worst,
                            published_summary=pub['summary'])
        print('against', a.check, ':', ', '.join(f'{f} {v:.1e}' for f, v in worst.items()), flush=True)
        for k in OBS:
            print(f'  {k:9s} rms z with: new {summary[k]["rms_z_with"]:.4f}, published {pub["summary"][k]["rms_z_with"]:.4f}')
    json.dump(out, open(a.out, 'w'), indent=1)
    print(f'COVERAGE WRITTEN {a.out} [{time.time()-t0:.0f} s]', flush=True)


if __name__ == '__main__':
    main()
