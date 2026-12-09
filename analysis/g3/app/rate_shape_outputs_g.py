#!/usr/bin/env python3
"""The result files and Rate macros of Sec. 5 from rate_shape_g.py, for G generators: BDistcrete/analysis/
rate_matching_outputs.py written for G generators (lmx_pythia, app/).

Writes, next to rate_shape.npz (INPUT):
  three_bands_<TAG>_lin.json/.npz   in the format of analysis/output/rate_shape/three_bands_MIXGEOV3S9_lin (the keys
                                    figs_r8.bands, polish_paper_figures.draw_budget and make_numbers read), with the
                                    generators-alone ("before") quantities from rate_shape_g.py's own before arrays
                                    (the published G = 2 file took them from the shape-only three_bands.py run, which
                                    rate_shape_g.py reproduces; compare_g2.py), and every per-generator key for each
                                    generator (h_central_<g>, theory_hist_up_<g>, ...)
  theory_variations_MIX_lin.json    each generator alone at its default tune before and after (xi0 Sherpa, xi1 Herwig,
                                    xi2 Pythia: the corners), and every variation of the calculation, mixed with the
                                    shares at the centre and per generator
  distribution_variations.npz, distribution_nominal.npz   the inputs of plot_before_after_distributions.py
  rate_numbers.tex, manuscript_numbers.json               the Rate macros (as rate_matching_outputs.py; the
                                    per-generator ones for every generator, so Pythia adds RateMaxWeightPythia,
                                    RatePythiaBeforeDevMax, RatePythiaAfterDevMax, RatePeakPythiaBefore; RateGenDiff*
                                    is the largest difference between any two generators)
The DELPHI data (lo, hi, data, err and their _low parts) are those of the published three_bands npz (--data), which
only carries them here.
    python rate_shape_outputs_g.py --input DIR --tag G3S9s0 --data <published three_bands_MIXGEOV3S9_lin.npz> \\
        --published-vars <published theory_variations_MIX_lin.json> --targets T --factors F --wifi W
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g3lib as L
from gentune.maxent import load_targets
from rate_shape_g import dump

NAME = dict(sherpa='Sherpa', herwig='Herwig', pythia='Pythia')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', type=Path, required=True); p.add_argument('--tag', required=True)
    p.add_argument('--data', required=True); p.add_argument('--published-vars', required=True)
    p.add_argument('--targets', required=True); p.add_argument('--factors', required=True); p.add_argument('--wifi', required=True)
    p.add_argument('--numbers', type=Path, help='default INPUT/rate_numbers.tex')
    args = p.parse_args(); out = args.input.resolve()
    z = np.load(out/'rate_shape.npz'); old = np.load(args.data)
    report = json.loads((out/'rate_shape.json').read_text())
    V = json.loads(Path(args.published_vars).read_text())
    calc = load_targets(args.targets)
    gs = [str(g) for g in z['gens']]; G = len(gs); xibar = z['xi_mean']; OBS = list(L.OBS)
    factors = L.factor_vectors(args.factors, gs)
    theta = z['theta']; nodes = z['nodes']; lo = z['lo']; hi = z['hi']; low = lo < .05 - 1e-12; fit = ~low
    width = hi - lo; internal = (lo >= .05 - 1e-12) & (hi <= .30 + 1e-12)
    before = z['before']; after = z['after']; beforec = z['before_conv']; afterc = z['after_conv']
    gsd = z['generator'].copy(); gsdc = z['generator_conv'].copy(); gsd[1] = gsdc[1] = 0.
    gsd0, gsd0c = z['generator_before'], z['generator_before_conv']
    learn = np.sqrt(np.maximum(np.diag(z['C_learn']), 0)); learnc = np.sqrt(np.maximum(np.diag(z['C_learn_conv']), 0))
    learn0 = np.sqrt(np.maximum(np.diag(z['C_learn_before']), 0)); learn0c = np.sqrt(np.maximum(np.diag(z['C_learn_before_conv']), 0))
    stat = np.sqrt(np.maximum(np.diag(z['C_stat']), 0)); statc = z['stat_conv']; stat0, stat0c = z['stat_before'], z['stat_before_conv']
    up = z['theory_up']; dn = z['theory_down']; upc = z['theory_up_conv']; dnc = z['theory_down_conv']
    mean_dict = lambda a: dict(zip(OBS, map(float, a[:7])))
    q = lambda *a: np.sqrt(sum(v*v for v in a))
    band_dict = lambda d, sd: {k: dict(mean=float(d[:, i].mean()), sd=float(sd[i]), p16=float(np.percentile(d[:, i], 16)),
                                       p84=float(np.percentile(d[:, i], 84))) for i, k in enumerate(OBS)}
    c = dict(theta=theta.tolist(), generator_only=mean_dict(before), imposed=mean_dict(after),
             learning_band=mean_dict(learn), statistical=mean_dict(stat), theory_up=mean_dict(up), theory_down=mean_dict(dn),
             theory_band=mean_dict(np.sqrt((up*up + dn*dn)/2)), combined_up=mean_dict(q(gsd[:51], learn, stat, up[:51])),
             combined_down=mean_dict(q(gsd[:51], learn, stat, dn[:51])),
             learning_band_generator_only=mean_dict(learn0), statistical_generator_only=mean_dict(stat0),
             combined_generator_only=mean_dict(q(gsd0[:51], learn0, stat0)))
    c['combined'] = mean_dict(q(gsd[:51], learn, stat, np.sqrt((up[:51]**2 + dn[:51]**2)/2)))
    cc = dict(generator_only=mean_dict(beforec), imposed=mean_dict(afterc), learning_band=mean_dict(learnc),
              statistical=mean_dict(statc), theory_up=mean_dict(upc), theory_down=mean_dict(dnc),
              combined_up=mean_dict(q(gsdc[:51], learnc, statc, upc[:51])), combined_down=mean_dict(q(gsdc[:51], learnc, statc, dnc[:51])),
              learning_band_generator_only=mean_dict(learn0c), statistical_generator_only=mean_dict(stat0c),
              combined_generator_only=mean_dict(q(gsd0c[:51], learn0c, stat0c)))
    cc['combined'] = mean_dict(q(gsdc[:51], learnc, statc, np.sqrt((upc[:51]**2 + dnc[:51]**2)/2)))
    with np.load(args.wifi) as wifi:
        C = wifi['C'].copy()
    c['generators'] = {}
    for g in gs:
        J = z[g + '_J_omega']; l = np.sqrt(np.maximum(np.einsum('ik,kl,il->i', J, C, J), 0))
        c['generators'][g] = dict(generator_only=mean_dict(z[g + '_before']), imposed=mean_dict(z[g + '_after']),
                                  learning_band=mean_dict(l), statistical=mean_dict(z[g + '_stat']),
                                  theory_up=mean_dict(z[g + '_theory_up']), theory_down=mean_dict(z[g + '_theory_down']))
    j = dict(mix='linear', box='full', nodes=2000, test='delphi', central=c, generators=gs, xi_prior=report['xi_prior'],
             calc=dict(window=calc.window, alpha_s=calc.meta['alpha_s'], alpha_0=calc.meta['alpha_0'], pwin=calc.rate),
             prescription='Conditional shape fit followed by exact rate matching, separately before mixing.',
             generator_band=dict(before=band_dict(z['draws_before'], gsd0), after=band_dict(z['draws'], gsd)),
             conv=dict(central=cc, generator_band=dict(before=band_dict(z['draws_before_conv'], gsd0c),
                                                       after=band_dict(z['draws_conv'], gsdc))),
             conventions=dict(factors=os.path.realpath(args.factors), DELPHI='c_over_a', OPAL_mean_one_minus_thrust='cnu_over_a',
                              L3_nch='no factor', note='each generator multiplied by its own factors after the calculation '
                                                       'is imposed and before mixing (D8)'))
    prefix = out/f'three_bands_{args.tag}_lin'; dump(prefix.with_suffix('.json'), j)
    H = slice(7, 27)
    arr = {k: old[k].copy() for k in ('lo', 'hi', 'lo_low', 'hi_low', 'data', 'err', 'data_low', 'err_low')}
    arr.update(mix=np.array('linear'), obs=np.array(OBS), nodes=nodes, gens=np.array(gs),
               rows_before=z['draws_before'][:, :7], H_before=z['draws_before'][:, H][:, fit],
               rows_before_conv=z['draws_before_conv'][:, :7], H_before_conv=z['draws_before_conv'][:, H][:, fit],
               rows_after=z['draws'][:, :7], H_after=z['draws'][:, H][:, fit],
               H_after_conv=z['draws_conv'][:, H][:, fit], rows_after_conv=z['draws_conv'][:, :7],
               C_learn=z['C_learn'][:27, :27], C_learn_conv=z['C_learn_conv'][:27, :27],
               C_learn_before=z['C_learn_before'][:27, :27])
    for suffix, h, g_, l, s, u, d, h0, g0, l0, s0 in [
            ('', after, gsd, learn, stat, up, dn, before, gsd0, learn0, stat0),
            ('_conv', afterc, gsdc, learnc, statc, upc, dnc, beforec, gsd0c, learn0c, stat0c)]:
        vals = dict(h_central=h[H], gen_hist=g_[H], learn_hist=l[H], stat_hist=s[H], theory_hist_up=u[H], theory_hist_down=d[H],
                    comb_hist_up=q(g_[H], l[H], s[H], u[H]), comb_hist_down=q(g_[H], l[H], s[H], d[H]),
                    h_central_before=h0[H], gen_hist_before=g0[H], learn_hist_before=l0[H], stat_hist_before=s0[H],
                    comb_hist_before=q(g0[H], l0[H], s0[H]))
        for key, value in vals.items():
            arr[key + suffix] = value[fit]; arr[key + suffix + '_low'] = value[low]
    deltas = {g: {k[len(g) + 7:]: z[k] for k in z.files if k.startswith(g + '_delta_')} for g in gs}
    vl = [l for l in calc.variations if l.startswith('(')]; npl = [l for l in calc.variations if not l.startswith('(')]
    arr['theory_var_labels'] = np.array(vl); arr['np_labels'] = np.array(npl)
    for g in gs:
        for suffix, factor in [('', np.ones(20)), ('_conv', factors[g][H])]:
            for key, values in [('h_central_' + g, z[g + '_after'][H]), ('h_central_before_' + g, z[g + '_before'][H]),
                                ('theory_hist_up_' + g, z[g + '_theory_up'][H]), ('theory_hist_down_' + g, z[g + '_theory_down'][H])]:
                values = values*factor; arr[key + suffix] = values[fit]; arr[key + suffix + '_low'] = values[low]
        arr['theory_var_hist_' + g] = np.stack([deltas[g][l][H][fit] for l in vl])
        arr['np_hist_' + g] = np.stack([deltas[g][l][H][fit] for l in npl])
    # the shape inside the window (the twelve bins from 0.05 to 0.30, normalized there; figs_r8.window_split), as the
    # published file: the shapes of the central predictions and the SD over the 2000 points of the normalized draws
    wl, wh = arr['lo'], arr['hi']; ww = wh - wl; w12 = (wl >= .05 - 1e-9) & (wh <= 1/3 + 1e-9)
    nrm = lambda h: np.asarray(h, float)[..., w12]/np.sum(np.asarray(h, float)[..., w12]*ww[w12], axis=-1, keepdims=True)
    sw = float(np.sum(arr['data'][w12]*ww[w12]))
    arr.update(lo_win=wl[w12], hi_win=wh[w12], data_win=arr['data'][w12]/sw, err_win=arr['err'][w12]/sw)
    for suffix in ('', '_conv'):
        arr['h_central_win' + suffix] = nrm(arr['h_central' + suffix])
        arr['h_central_before_win' + suffix] = nrm(arr['h_central_before' + suffix])
        arr['gen_hist_win' + suffix] = nrm(arr['H_after' + suffix]).std(0, ddof=1)
        arr['gen_hist_before_win' + suffix] = nrm(arr['H_before' + suffix]).std(0, ddof=1)
    arr.update(cov_labels=np.array([str(l) for l in z['labels'][:27]]), xi_E=z['xi_E'], xi_mean=xibar,
               box_lo=z['box_lo'], box_hi=z['box_hi'])
    np.savez_compressed(prefix.with_suffix('.npz'), **arr)
    # theory_variations: each generator alone at its default tune, the corners xi0, xi1 (, xi2)
    V['prescription'] = j['prescription']; V['neff_imposed'] = report['central']['mixture']['n_eff']
    # nothing of the G = 2 template stays: the keys this run has are rewritten, the others removed
    V.update(tag=args.tag, central=theta.tolist(), n_ref=int(report['n_events']), conventions=j['conventions'],
             o_gen_only=mean_dict(before), o_gen_only_conv=mean_dict(beforec))
    V.pop('neff_gen_only', None)
    for k in [k for k in V if k.startswith('xi') and k[2:].isdigit() and int(k[2:]) >= G]:
        V.pop(k)
    for k in range(G):
        V.get(f'xi{k}', {}).pop('neff_gen_only', None)
    V['generators'] = gs; V['corners'] = {f'xi{k}': g for k, g in enumerate(gs)}
    for k, g in enumerate(gs):
        pure = V.setdefault(f'xi{k}', {})
        for kind, row in (('imposed', z[g + '_after']), ('gen_only', z[g + '_before'])):
            vc = row*factors[g]
            for key, value in [(f'h_{kind}', row[H]), (f'h_{kind}_conv', vc[H])]:
                pure[key] = value[fit].tolist(); pure[key + '_low'] = value[low].tolist()
            pure[f'o_{kind}'] = mean_dict(row); pure[f'o_{kind}_conv'] = mean_dict(vc)
        pure['neff_imposed'] = report['central'][g]['n_eff']; pure['generator'] = g
    for key, value in [('h_imposed', after[H]), ('h_imposed_conv', afterc[H]), ('h_gen_only', before[H]), ('h_gen_only_conv', beforec[H])]:
        V[key] = value[fit].tolist(); V[key + '_low'] = value[low].tolist()
    V['o_imposed'] = mean_dict(after); V['o_imposed_conv'] = mean_dict(afterc)
    V['variations'] = {}
    for label in calc.variations:
        family = 'scale:' if label.startswith('(') else 'np:'
        dm = sum(xibar[k]*deltas[g][label] for k, g in enumerate(gs))
        dmc = sum(xibar[k]*deltas[g][label]*factors[g] for k, g in enumerate(gs))
        rec = dict(dh=dm[H][fit].tolist(), dh_low=dm[H][low].tolist(), do=mean_dict(dm),
                   dh_conv=dmc[H][fit].tolist(), dh_conv_low=dmc[H][low].tolist(), do_conv=mean_dict(dmc))
        for g in gs:
            rec['dh_' + g] = deltas[g][label][H][fit].tolist(); rec['dh_' + g + '_low'] = deltas[g][label][H][low].tolist()
            rec['do_' + g] = mean_dict(deltas[g][label])
        V['variations'][family + label] = rec
    dump(out/'theory_variations_MIX_lin.json', V)
    labels = z['labels']
    np.savez_compressed(out/'distribution_variations.npz', labels=labels, mix=np.array('linear'),
                        lo=z['box_lo'], hi=z['box_hi'],
                        Y_theta=np.c_[z['draws_before'], z['draws']], thrust_edges=np.r_[lo, hi[-1]], nch_edges=z['nch_edges'],
                        gens=np.array(gs))
    np.savez_compressed(out/'distribution_nominal.npz', labels=labels, mix=np.array('linear'), centre=theta,
                        y_central=np.r_[before, after], gens=np.array(gs))
    # ---- the Rate macros (rate_matching_outputs.py) ----
    data = np.r_[old['data_low'], old['data']]; err = np.r_[old['err_low'], old['err']]
    macros = {}
    put = lambda key, value: macros.__setitem__('Rate' + key, str(value))
    fmt = lambda value, digits=2: f'{float(value):.{digits}g}'

    def sci(value):
        s = fmt(value)
        if 'e' not in s:
            return s
        a, b = s.split('e'); return r'\ensuremath{' + a + r'\times10^{' + str(int(b)) + '}}'
    fw = width*internal
    fd = float(data @ fw); fp = float(afterc[H] @ fw)
    put('WindowFraction', f'{100*calc.rate:.2f}'); put('DataFraction', f'{100*fd:.2f}'); put('PredictionFraction', f'{100*fp:.2f}')
    put('FractionExcess', f'{100*(fp/fd - 1):.2f}'); put('PeakRatio', f'{afterc[7]/data[0]:.2f}')
    put('LastInternalDeficit', fmt(100*(1 - afterc[H][internal][-1]/data[internal][-1])))
    relgen = 100*gsdc[H][internal]/afterc[H][internal]
    put('BinGenMin', sci(relgen.min())); put('BinGenMax', sci(relgen.max()))
    for name, value in [('TheoryRateUp', 100*up[1]/after[1]), ('TheoryRateDown', 100*dn[1]/after[1]),
                        ('StatMeansMax', 100*np.max(stat[:7]/np.abs(after[:7])))]:
        put(name, sci(value))
    put('Thrust', f'{afterc[2]:.5f}'); put('ThrustUp', f'{q(gsdc[2], learnc[2], statc[2], upc[2]):.5f}')
    put('ThrustDown', f'{q(gsdc[2], learnc[2], statc[2], dnc[2]):.5f}')
    put('Nch', f'{after[5]:.2f}'); put('NchGen', fmt(gsd[5])); put('NchDataPull', fmt((18.63 - after[5])/np.hypot(.11, q(gsd[5], learn[5], stat[5], up[5]))))
    for g in gs:
        put('MaxWeight' + NAME[g], fmt(report['central'][g]['max_weight_over_mean']))
    put('MaxWeightMid', fmt(report['central']['mixture']['max_weight_over_mean']))
    gb_before = 100*gsd0c[H]/beforec[H]
    put('BinGenBeforeMin', fmt(gb_before[internal].min())); put('BinGenBeforeMax', fmt(gb_before[internal].max()))
    tu = 100*upc[H]/afterc[H]; td = 100*dnc[H]/afterc[H]
    put('BinTheoryUpMin', fmt(tu[internal].min())); put('BinTheoryUpMax', fmt(tu[internal].max()))
    put('BinTheoryDownMin', fmt(td[internal].min())); put('BinTheoryDownMax', fmt(td[internal].max()))
    th2 = (upc[H]**2 + dnc[H]**2)/2; tot2 = gsdc[H]**2 + learnc[H]**2 + statc[H]**2 + th2
    put('TheoryShareMin', f'{100*(th2/tot2)[internal].min():.0f}')
    rr = {(g, k): (z[g + '_' + k][:27]*factors[g][:27])[H] for g in gs for k in ('before', 'after')}
    for g in gs:
        r = rr[g, 'before'][internal]/data[internal]; put(NAME[g] + 'BeforeDevMax', fmt(100*np.max(np.abs(r - 1))))
        r = rr[g, 'after'][internal]/data[internal]; put(NAME[g] + 'AfterDevMax', fmt(100*np.max(np.abs(r - 1))))
    pairs = [(a, b) for i, a in enumerate(gs) for b in gs[i + 1:]]
    for k in ('before', 'after'):
        put('GenDiff' + k.capitalize(), fmt(max(100*np.max(np.abs(rr[a, k][internal]/rr[b, k][internal] - 1)) for a, b in pairs)))
    ra = afterc[H]/data; rbf = beforec[H]/data
    put('MixBeforeDeficitMax', fmt(100*(1 - rbf[internal].min()))); put('MixAfterExcessMax', fmt(100*(ra[internal].max() - 1)))
    comb_up = q(gsdc[H], learnc[H], statc[H], upc[H]); comb_dn = q(gsdc[H], learnc[H], statc[H], dnc[H])
    il = np.flatnonzero(internal)[-1]
    put('LastInternalPull', fmt(abs(afterc[H][il] - data[il])/np.hypot(err[il], comb_up[il] if afterc[H][il] < data[il] else comb_dn[il])))
    gap = (lo >= .02 - 1e-12) & (hi <= .05 + 1e-12)
    put('GapBeforeDevMax', fmt(100*np.max(np.abs(rbf[gap] - 1))))
    put('GapAfterDeficitMin', fmt(100*(1 - ra[gap].max()))); put('GapAfterDeficitMax', fmt(100*(1 - ra[gap].min())))
    put('PeakRatioBefore', f'{rbf[0]:.2f}')
    for g in gs:
        put(f'Peak{NAME[g]}Before', f'{rr[g, "before"][0]/data[0]:.1f}')
    gbb = j['generator_band']['before']; gba = j['generator_band']['after']
    for k, tag in (('thrust', 'Thrust'), ('B_total', 'Bt'), ('rho_heavy', 'Rho'), ('nch', 'Nch'), ('nbaryon', 'Nb')):
        i = OBS.index(k)
        put(tag + 'Shift', fmt(100*(after[i]/before[i] - 1)))
        put(tag + 'GenBefore', fmt(gbb[k]['sd'])); put(tag + 'GenAfter', fmt(gba[k]['sd']))
        put(tag + 'GenReduction', fmt(gbb[k]['sd']/gba[k]['sd']))
    put('NchBefore', f'{before[OBS.index("nch")]:.2f}')
    target = args.numbers or out/'rate_numbers.tex'
    Path(target).write_text(f'% Generated by app/rate_shape_outputs_g.py ({G} generators: {", ".join(gs)}); rate-and-shape prescription.\n'
                            + ''.join('\\newcommand{\\' + k + '}{' + v + '}\n' for k, v in macros.items()))
    dump(out/'manuscript_numbers.json', macros)
    print(f'Wrote {prefix}.json/.npz, theory_variations_MIX_lin.json, distribution_*.npz, {target} ({len(macros)} macros)')


if __name__ == '__main__':
    main()
