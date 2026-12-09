#!/usr/bin/env python3
"""Hadron-level convention factors with Pythia added (lmx_pythia, app/): factors_g3.json.

lmx_runs/conventions/make_factors.py made factors.json for Sherpa and Herwig from samples a, b, c and d. Pythia has
samples a (200k events, pythia/val/pa) and c (1M, app/val/pch: pythia_ee_hist.py, which keeps the long-lived decays in
the record so that conv_process.py can undo them on the same event; pythia/val/pc was written without them, and its
col columns equal its plain ones) only, which carry the three same-event ratios the application can use: c/a (the DELPHI bins), cnu/a (OPAL <1-T>) and nu/a. This script computes those three, with
make_factors.py's own functions and estimators (imported from it, unchanged), for every generator given, and writes
factors_g3.json: the published Sherpa and Herwig blocks of factors.json unchanged, and a Pythia block with the
three ratios (b_over_a, which needs the ISR-off sample b, is null). With --check it first recomputes the three
ratios of Sherpa and Herwig from their own samples and requires them equal to factors.json.

    python3 -B make_factors_g3.py --pythia-a ../val/pa --pythia-c val/pch --published ../../conventions/factors.json \\
        --out inputs/factors_g3.json [--check]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, '/mnt/beegfs/bassi/reweighting/lmx_runs/conventions')
import make_factors as MF

RATIOS = ('c_over_a', 'nu_over_a', 'cnu_over_a')


def block(a_dir, c_dir, keys, win, bins):
    Sa, CHa = MF.load(a_dir); Sc, CHc = MF.load(c_dir)
    Va, Vanu = MF.variant(Sa, 'plain'), MF.variant(Sa, 'nu')
    Vc, Vcnu = MF.variant(Sc, 'plain'), MF.variant(Sc, 'nu')
    Vca, Vcanu = MF.variant(Sc, 'col'), MF.variant(Sc, 'colnu')
    A, Anu = MF.pool(Va, Vca), MF.pool(Vanu, Vcanu)
    E = {k: MF.Obs(V, win, keys) for k, V in dict(c=Vc, cnu=Vcnu, a_c=Vca, A=A, Anu=Anu).items()}
    est = {'c_over_a': lambda n: MF.r_same(E['c'], E['a_c'], n), 'nu_over_a': lambda n: MF.r_same(E['Anu'], E['A'], n),
           'cnu_over_a': lambda n: MF.r_same(E['cnu'], E['a_c'], n)}
    G = {'means': {}}
    for n in MF.MEANS + keys:
        G['means'][n] = {}
        for rk, f in est.items():
            r, e = f(n); G['means'][n][rk] = r; G['means'][n][rk + '_err'] = e
        G['means'][n]['b_over_a'] = None; G['means'][n]['b_over_a_err'] = None
    G['means']['nbaryon'] = dict(c_over_a=1.0, c_over_a_err=0.0, nu_over_a=1.0, nu_over_a_err=0.0, cnu_over_a=1.0,
                                 cnu_over_a_err=0.0, b_over_a=None, b_over_a_err=None)
    order = ['one_minus_thrust', 'B_total', 'rho_heavy', 'P_win', 'tau_win', 'nch', 'nbaryon'] + keys
    G['means'] = {k: G['means'][k] for k in order}
    for bn, (ed, _, _) in bins.items():
        r_c, e_c, _, _ = MF.bins_same(Vc['tau'], Vca['tau'], ed)
        r_n, e_n, _, _ = MF.bins_same(Anu['tau'], A['tau'], ed)
        r_cn, e_cn, _, _ = MF.bins_same(Vcnu['tau'], Vca['tau'], ed)
        G[bn] = dict(lo=[float(x) for x in ed[:-1]], hi=[float(x) for x in ed[1:]],
                     c_over_a=[MF.clean(x) for x in r_c], c_over_a_err=[MF.clean(x) for x in e_c],
                     nu_over_a=[MF.clean(x) for x in r_n], nu_over_a_err=[MF.clean(x) for x in e_n],
                     cnu_over_a=[MF.clean(x) for x in r_cn], cnu_over_a_err=[MF.clean(x) for x in e_cn],
                     b_over_a=None, b_over_a_err=None)
    return G, dict(a_events=int(len(Sa['tau'])), c_events=int(len(Sc['tau'])), a_chunks=len(CHa), c_chunks=len(CHc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pythia-a', required=True); ap.add_argument('--pythia-c', required=True)
    ap.add_argument('--published', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--data', default='/mnt/beegfs/bassi/reweighting/lmx_phaseA/conventions/data')
    ap.add_argument('--rivet', default='/mnt/beegfs/bassi/reweighting/maxent_code/rivet_ref')
    ap.add_argument('--targets', default='/mnt/beegfs/bassi/reweighting/maxent_code/output/thrust_targets_nlo_point.npz')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    pub = json.load(open(a.published))
    z = np.load(a.targets, allow_pickle=True)
    keys = [str(k) for k in z['keys']]; win = (float(z['window'][0]), float(z['window'][1]))
    bins = {'delphi_y02': MF.yoda_table(f'{a.rivet}/DELPHI_1996_S3430090.yoda', 'DELPHI_1996_S3430090', 'd11-x01-y02', False),
            'aleph_d54': MF.yoda_table(f'{a.rivet}/ALEPH_2004_S5765862.yoda', 'ALEPH_2004_S5765862', 'd54-x01-y01', True)}
    check = {}
    if a.check:
        for g in ('sherpa', 'herwig'):
            G, _ = block(f'{a.data}/{g}_a', f'{a.data}/{g}_c', keys, win, bins)
            dm = max(abs(G['means'][n][rk] - pub[g]['means'][n][rk]) for n in G['means'] for rk in RATIOS)
            db = max(abs((x or 0) - (y or 0)) for bn in bins for rk in RATIOS for x, y in zip(G[bn][rk], pub[g][bn][rk]))
            check[g] = dict(max_abs_diff_means=dm, max_abs_diff_bins=db)
            print(f'{g}: recomputed c/a, nu/a, cnu/a against factors.json: means {dm:.1e}, bins {db:.1e}', flush=True)
            assert dm < 1e-12 and db < 1e-12, (g, dm, db)
    P, sizes = block(a.pythia_a, a.pythia_c, keys, win, bins)
    Sc, _ = MF.load(a.pythia_c)
    assert Sc['ncol'].sum() > 0, f'{a.pythia_c}: nothing undone (ncol = 0), the record has no long-lived decays'
    meta = dict(pub['meta'])
    meta['title'] = 'Hadron-level convention factors of Sherpa, Herwig and Pythia at their default tunes'
    meta['pythia'] = dict(note='Pythia 8.317, Tune:ee = 7 (Monash 2013), at the Monash defaults: samples a and c of '
                               'lmx_runs/pythia/val (conv_process.py per-event tables, the same code as Sherpa and '
                               'Herwig); c/a, nu/a and cnu/a with make_factors.py\'s estimators; no ISR-off sample, so '
                               'no b/a', samples=sizes, a=os.path.realpath(a.pythia_a), c=os.path.realpath(a.pythia_c),
                          script='app/make_factors_g3.py', check_against_published=check)
    res = dict(meta=meta, sherpa=pub['sherpa'], herwig=pub['herwig'], pythia=P)
    json.dump(res, open(a.out, 'w'), indent=1, allow_nan=False)
    T = P['delphi_y02']; th = P['means']['one_minus_thrust']
    print('pythia DELPHI c/a:', np.round(T['c_over_a'], 4).tolist())
    print(f"pythia <1-T> cnu/a {th['cnu_over_a']:.5f} +- {th['cnu_over_a_err']:.5f}; sherpa "
          f"{pub['sherpa']['means']['one_minus_thrust']['cnu_over_a']:.5f}, herwig {pub['herwig']['means']['one_minus_thrust']['cnu_over_a']:.5f}")
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
