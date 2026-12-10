#!/usr/bin/env python3
"""The figures of the final chapter at three generators (Sherpa, Herwig, Pythia): a G = 3 copy of the figs_r8.py
figures of Sec. 5 and Apps. B and C, drawn from the G = 3 result files (lmx_runs/pythia/app, rate_shape_outputs_g.py
and envelope_g.py), in the same names and styles:
  bands             r8_bands_lin.pdf               figs_r8.bands with a line per generator (Pythia dash-dot)
  window            r8_window_shape.pdf            rate_matching_outputs.py's window figure (prediction over DELPHI
                                                   from 0.05 to 0.30, before and after), a line per generator
  obs               r8_obs_lin.pdf                 polish_paper_figures.draw_budget (generator-agnostic), unchanged
  before_after      before_after_distributions.pdf plot_before_after_distributions.py, run from its own source with its
                                                   two G = 2 asserts (shares 1/2, one share in [0, 1]) made G-general
  envelope          r8_envelope_lin.pdf, r8_envelope_corr_lin.pdf   plot_envelope.env_pair and corr_pair, unchanged
  aleph             r8_aleph.pdf                   figs_r8.aleph (the calculation only; no generator enters)

    cd analysis && G3DIR=<dir> TAG=G3S9s0 [ENV_DIR=<dir>] [R8_OUT=output_g3] python figs_g3.py [figure ...]
G3DIR holds three_bands_<TAG>_lin.json/.npz, theory_variations_MIX_lin.json and distribution_{variations,nominal}.npz;
ENV_DIR (default G3DIR) envelope_test_<TAG>_{tune,full}_lin.npz/.json. At G = 2 (G3DIR = output/rate_shape, TAG =
MIXGEOV3S9, ENV_DIR = output) it redraws the published figures (the check of this copy)."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault('R8_OUT', os.path.join(HERE, 'output_g3'))
import figs_r8 as F
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
import matplotlib.pyplot as plt

G3 = os.environ.get('G3DIR') or sys.exit('figs_g3.py: set G3DIR')
TAG = os.environ.get('TAG', 'G3S9s0'); ENV = os.environ.get('ENV_DIR', G3)
CALC = os.environ.get('CALC_BINS', os.path.join(HERE, 'output', 'calc_bins_nlo_point.json'))
NPZ, JSN = f'{G3}/three_bands_{TAG}_lin.npz', f'{G3}/three_bands_{TAG}_lin.json'
VARS = f'{G3}/theory_variations_MIX_lin.json'
NAME = dict(sherpa='Sherpa', herwig='Herwig', pythia='Pythia')
STYLE = dict(sherpa=((0, (4, 2)), 1.0), herwig=((0, (1, 1)), 1.2), pythia=((0, (5, 1.5, 1, 1.5)), 1.0))


def generators(V):
    return V.get('generators', ['sherpa', 'herwig'])


def bands():
    """figs_r8.bands with one line per generator at its default tune."""
    D, J, V = np.load(NPZ), json.load(open(JSN)), json.load(open(VARS))
    lin = F.linear_inputs((NPZ, D), (JSN, J), (VARS, V)); gs = generators(V)
    CV = '_conv' if ('h_central_conv' in D.files and 'h_imposed_conv' in V['xi0']) else ''
    low = 'lo_low' in D.files and len(D['lo_low']) > 0 and 'lo_low' in V
    cat = (lambda k: np.r_[D[k + '_low'], D[k]]) if low else (lambda k: D[k])
    vcat = (lambda d, k: np.r_[d[k + '_low'], d[k]]) if low else (lambda d, k: np.asarray(d[k]))
    lo, hi, y, e = cat('lo'), cat('hi'), cat('data'), cat('err'); edges = np.r_[lo, hi[-1]]
    assert np.allclose(vcat(V, 'lo'), lo) and np.allclose(vcat(V, 'data'), y)
    WLO, WHI = J['calc']['window']; TEST = J['test'].upper()
    h0, h1 = cat('h_central_before' + CV), cat('h_central' + CV)
    g0, g1, le, le0 = cat('gen_hist_before' + CV), cat('gen_hist' + CV), cat('learn_hist' + CV), cat('learn_hist_before' + CV)
    thu, thd = cat('theory_hist_up' + CV), cat('theory_hist_down' + CV)
    c0, cu, cd = cat('comb_hist_before' + CV), cat('comb_hist_up' + CV), cat('comb_hist_down' + CV)
    st = cat('stat_hist' + CV)
    single = {g: (vcat(V[f'xi{k}'], 'h_gen_only' + CV), vcat(V[f'xi{k}'], 'h_imposed' + CV)) for k, g in enumerate(gs)}
    fig = plt.figure(figsize=(F.TW, 7.0))
    gsp = GridSpec(3, 3, figure=fig, height_ratios=[1, 1, 1.05], hspace=0.62, wspace=0.18, left=0.13, right=0.97,
                   top=0.95, bottom=0.075)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    YL, YT = F.nice_range([(h0 + c0)/y, (h0 - c0)/y, (h1 + cu)/y, (h1 - cd)/y, 1 + e/y, 1 - e/y]
                          + [single[g][k]/y for g in gs for k in (0, 1)])
    for row, (ttl, h, up, dn, col, k) in enumerate((
            ('(a) generators alone', h0, c0, c0, F.BASE, 0),
            ('(b) calculation imposed', h1, cu, cd, F.METHOD, 1))):
        ax = fig.add_subplot(gsp[row, :])
        F.window(ax, WLO, WHI)
        lc = col if k else F.BASE_DARK; al = F.BAND_ALPHA if k else 0.3
        ax.stairs((h + up)/y, edges, baseline=(h - dn)/y, fill=True, color=col, alpha=al, lw=0)
        ax.stairs(h/y, edges, baseline=None, color=lc, lw=1.3 if k else 1.1)
        for g in gs:
            ax.stairs(single[g][k]/y, edges, baseline=None, color=lc, lw=STYLE[g][1], ls=STYLE[g][0])
        eb = ax.errorbar(0.5*(lo + hi), y/y, yerr=e/y, fmt='o', ms=2.6, lw=0.8, color=F.DATA, zorder=5)
        ax.set_xlim(0, edges[-1]); ax.set_ylim(*YL); ax.set_yticks(YT)
        ax.set_ylabel(f'ratio to {TEST}')
        hs = [(Patch(color=col, alpha=al, lw=0), Line2D([], [], color=lc, lw=1.2))]
        hs += [Line2D([], [], color=lc, lw=STYLE[g][1], ls=STYLE[g][0]) for g in gs] + [eb]
        ax.legend(hs, ['Mixture'] + [NAME[g] for g in gs] + [TEST], loc='upper left', fontsize=10, ncol=2 if len(gs) < 3 else 3,
                  handlelength=1.9, bbox_to_anchor=((0.095 if low else 0.0)/edges[-1], 1.0), columnspacing=1.2, frameon=False)
        F.title(ax, ttl); F.trim(ax)
        ax.set_xlabel(r'$\tau=1-T$', labelpad=1.5)
    rel = lambda b, p: 100*b/np.maximum(p, 1e-12)
    axes = [fig.add_subplot(gsp[2, i]) for i in range(3)]
    curves = [
        ('(c) Generator', [(rel(g0, h0), F.BASE, '-', 'Before'), (rel(g1, h1), F.GEN, '-', 'After')]),
        ('(d) Theory', [(rel(thu, h1), F.THEORY, '-', 'Upper'), (rel(thd, h1), F.THEORY, (0, (3, 1.5)), 'Lower')]),
        ('(e) Learning', [(rel(le0, h0), F.BASE, '-', 'Before'), (rel(le, h1), F.LEARN, '-', 'After'),
                         (rel(st, h1), F.METHOD, (0, (1, 1.2)), 'Statistical')])]
    PL = F.widen(3e-3, 1e3, [v for _, cs in curves for v, _, _, _ in cs], log=True)
    DEC = [10.0**k for k in range(-12, 13) if 2*PL[0] <= 10.0**k <= PL[1]/5]
    for j, (a, (ttl, cs)) in enumerate(zip(axes, curves)):
        F.window(a, WLO, WHI)
        for v, col, ls, lab in cs:
            a.stairs(v, edges, baseline=None, color=col, lw=1.2, ls=ls, label=lab)
        a.set_xlim(0, edges[-1]); a.set_yscale('log'); a.set_ylim(*PL)
        a.yaxis.set_major_locator(FixedLocator(DEC)); a.yaxis.set_minor_locator(NullLocator())
        a.yaxis.set_major_formatter(FixedFormatter([f'{t:g}' for t in DEC]))
        if j:
            plt.setp(a.get_yticklabels(), visible=False)
        a.set_xlabel(r'$\tau$', labelpad=1.5); F.title(a, ttl); F.trim(a)
        a.legend(loc='upper right' if j == 1 else 'upper left', fontsize=10, ncol=1, handlelength=1.4)
    axes[0].set_ylabel('percent of prediction', fontsize=10)
    F.save(fig, 'bands' + ('_lin' if lin else ''))


def window():
    """rate_matching_outputs.py's window figure (r8_window_shape): the prediction over DELPHI from 0.05 to 0.30 before
    and after, with the combined band (before: generator, learning, statistical; after: also the theory band, each side
    apart), at DELPHI's hadron level, with a line per generator at its default tune."""
    from matplotlib.lines import Line2D
    z, V = np.load(NPZ), json.load(open(VARS)); gs = generators(V)
    F.linear_inputs((NPZ, z), (VARS, V))
    cat = lambda k: np.r_[z[k + '_low'], z[k]]
    lo, hi, data, err = cat('lo'), cat('hi'), cat('data'), cat('err')
    internal = (lo >= .05 - 1e-12) & (hi <= .30 + 1e-12); edges = np.r_[lo[internal], hi[internal][-1]]
    ls = dict(sherpa=(0, (4, 2)), herwig=(0, (1, 1.2)), pythia=(0, (5, 1.5, 1, 1.5)))
    fig, axs = plt.subplots(1, 2, figsize=(F.TW, 3.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.12, right=.97, bottom=.31, top=.90, wspace=.13)
    rec = {}
    for k, ax in enumerate(axs):
        if k == 0:
            h, upper = cat('h_central_before_conv'), cat('comb_hist_before_conv'); lower = upper; color = F.BASE_DARK; fill = F.BASE
        else:
            h, upper, lower = cat('h_central_conv'), cat('comb_hist_up_conv'), cat('comb_hist_down_conv'); color = fill = F.METHOD
        ax.stairs((h + upper)[internal]/data[internal], edges, baseline=(h - lower)[internal]/data[internal], fill=True,
                  color=fill, alpha=.22, lw=0)
        ax.stairs(h[internal]/data[internal], edges, baseline=None, color=color, lw=1.3)
        side = 'before' if k == 0 else 'after'; rec[side] = dict(mixture=(h/data)[internal].tolist())
        for g in gs:
            raw = cat(('h_central_before_' if k == 0 else 'h_central_') + g + '_conv')
            ax.stairs(raw[internal]/data[internal], edges, baseline=None, color=color, ls=ls[g], lw=1)
            rec[side][g] = (raw/data)[internal].tolist()
        ax.errorbar((lo[internal] + hi[internal])/2, np.ones(internal.sum()), yerr=err[internal]/data[internal], fmt='o',
                    ms=2.2, lw=.6, color=F.DATA)
        ax.axhline(1, color=F.REF, lw=.65); ax.set_xlim(.05, .30); ax.set_ylim(.67, 1.22)
        ax.set_xticks([.05, .10, .15, .20, .25, .30]); ax.set_xlabel(r'$\tau=1-T$')
        ax.set_title('(a) Before' if k == 0 else '(b) After', loc='left', pad=6); F.trim(ax)
    axs[0].set_ylabel('Prediction / DELPHI')
    hs = [Line2D([], [], color=F.METHOD, label='Mixture')]
    hs += [Line2D([], [], color=F.METHOD, ls=dict(sherpa='--', herwig=':', pythia='-.')[g], label=NAME[g]) for g in gs]
    hs += [Line2D([], [], color=F.DATA, ls='', marker='o', label='DELPHI')]
    fig.legend(handles=hs, loc='lower center', bbox_to_anchor=(.55, .03), ncol=len(hs))
    out = os.path.join(F.OUT, 'r8_window_shape')
    fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=240); plt.close(fig); print('wrote', out + '.pdf')
    json.dump(dict(generators=gs, source=NPZ, ratios_to_delphi=rec), open(out + '.json', 'w'), indent=1)


def obs():
    os.environ['BANDS_JSON'] = JSN
    from polish_paper_figures import draw_budget
    draw_budget()


def before_after():
    """plot_before_after_distributions.py from its source, its G = 2 asserts on the shares made G-general."""
    path = os.path.join(HERE, 'plot_before_after_distributions.py'); src = open(path).read()
    old = ['    assert np.isclose(nominal["centre"][-1], .5)\n',
           '    assert np.isclose(full["lo"][-1], 0) and np.isclose(full["hi"][-1], 1)\n']
    new = ['    _G = len(full["gens"]) if "gens" in full.files else 2; assert np.allclose(nominal["centre"][-(_G - 1):], 1/_G)\n',
           '    assert np.allclose(full["lo"][-(_G - 1):], 0) and np.allclose(full["hi"][-(_G - 1):], 1)\n']
    for o, n_ in zip(old, new):
        assert src.count(o) == 1, f'{path} changed: {o.strip()}'
        src = src.replace(o, n_)
    out = os.path.join(F.OUT, 'before_after_distributions.pdf')
    sys.argv = ['plot_before_after_distributions.py', '--variations', f'{G3}/distribution_variations.npz',
                '--nominal', f'{G3}/distribution_nominal.npz', '--published-check', NPZ, '--output', out,
                '--record', os.path.join(F.OUT, 'before_after_distributions.json')]
    ns = dict(__name__='plot_before_after_g3', __file__=path); exec(compile(src, path, 'exec'), ns); ns['main']()


def envelope():
    os.environ['SUFFIX'] = '_lin'; sys.argv = ['plot_envelope.py', f'{ENV}/envelope_test_{TAG}', 'tune', 'full']
    import plot_envelope as P
    plain = F.save; F.save = lambda fig, name: plain(fig, name + '_lin')
    try:
        P.env_pair(); P.corr_pair()
    finally:
        F.save = plain


def aleph():
    os.environ['CALC_BINS'] = CALC; F.aleph()


def coverage():
    """polish_paper_figures.draw_coverage with a column per generator: the pulls of the reweighted means against the
    independent runs at the held-out points of every ensemble (COV_IN, the wifi_coverage_<TAG>.json files of
    g3/app/wifi_coverage_g3.py), without (top) and with (bottom) the learning band."""
    from polish_paper_figures import export
    files = (os.environ.get('COV_IN') or sys.exit('figs_g3.py coverage: set COV_IN')).split()
    points = []
    for filename in files:
        points.extend(json.load(open(filename))['points'])
    gens = [g for g in NAME if any(p['generator'] == g for p in points)]
    groups = {g: [p for p in points if p['generator'] == g] for g in gens}
    assert len({len(v) for v in groups.values()}) == 1, {g: len(v) for g, v in groups.items()}
    obs = [('thrust', r'$\langle1-T\rangle$'), ('B_total', r'$\langle B_{\rm tot}\rangle$'),
           ('rho_heavy', r'$\langle\rho_H\rangle$'), ('nch', r'$\langle n_{\rm ch}\rangle$'),
           ('nbaryon', r'$\langle n_{\rm b}\rangle$')]
    for p in points:
        for key, _ in obs:
            v = p[key]; var = v['stat_pred']**2 + v['stat_truth']**2
            assert np.isclose((v['pred'] - v['truth'])/np.sqrt(var), v['z_without'], rtol=1e-10, atol=1e-10)
            assert np.isclose((v['pred'] - v['truth'])/np.sqrt(var + v['learn']**2), v['z_with'], rtol=1e-10, atol=1e-10)
    limits = [np.ceil(max(abs(p[k][z]) for p in points for k, _ in obs) + .65) for z in ('z_without', 'z_with')]
    fig, axes = plt.subplots(2, len(gens), figsize=(F.TW, 4.55), sharex=True, sharey='row')
    fig.subplots_adjust(left=.1, right=.99, bottom=.12, top=.93, hspace=.36, wspace=.1)
    rng = np.random.default_rng(5)
    record = {'purpose': 'Same residuals, different uncertainty denominators, separated by generator.',
              'source_files': files, 'panels': {}, 'pooled_rms_by_observable': {}}
    for row, (z, ylabel, color) in enumerate((
            ('z_without', r'$\Delta/\sigma_{\rm stat}$', F.BASE_DARK),
            ('z_with', r'$\Delta/\sqrt{\sigma_{\rm stat}^2+\sigma_{\rm learn}^2}$', F.LEARN_TEXT))):
        for col, g in enumerate(gens):
            ax = axes[row, col]
            ax.axhspan(-1, 1, color=F.BASE, alpha=.10, lw=0)
            ax.axhline(0, color=F.REF, lw=.65)
            for y in (-2, 2):
                ax.axhline(y, color=F.REF, lw=.65, ls=(0, (3, 3)))
            all_z, per_obs = [], {}
            for i, (key, _) in enumerate(obs):
                values = np.array([p[key][z] for p in groups[g]])
                assert np.all(np.isfinite(values))
                all_z.extend(values)
                ax.scatter(i + rng.uniform(-.16, .16, len(values)), values, s=5.5, color=color, alpha=.72,
                           linewidths=0, zorder=3)
                per_obs[key] = float(np.sqrt(np.mean(values**2)))
            rms = float(np.sqrt(np.mean(np.asarray(all_z)**2)))
            ax.text(.98, .95, f'RMS {rms:.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=9.5,
                    color=color, bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=1))
            ax.set_ylim(-limits[row], limits[row]); ax.set_xlim(-.5, 4.5)
            ax.set_title(f'({chr(97 + len(gens)*row + col)}) {NAME[g]}', loc='left', fontsize=10, pad=7)
            ax.set_xticks(range(5), [label for _, label in obs], rotation=40, ha='right', rotation_mode='anchor')
            ax.tick_params(axis='x', length=0, labelsize=9)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=10)
            F.trim(ax)
            record['panels'][f'{NAME[g]}/{z}'] = dict(number_of_points_per_observable=len(groups[g]), rms_all=rms,
                                                      rms_by_observable=per_obs)
    for key, _ in obs:
        record['pooled_rms_by_observable'][key] = {
            z: float(np.sqrt(np.mean([p[key][z]**2 for p in points]))) for z in ('z_without', 'z_with')}
    record['points_beyond_two_with_learning'] = {
        NAME[g]: int(sum(abs(p[key]['z_with']) > 2 for p in rows for key, _ in obs)) for g, rows in groups.items()}
    export(fig, 'coverage', record)


FIGS = dict(bands=bands, window=window, obs=obs, before_after=before_after, envelope=envelope, aleph=aleph,
            coverage=coverage)

if __name__ == '__main__':
    names = sys.argv[1:] or list(FIGS)
    bad = [n for n in names if n not in FIGS]
    if bad:
        sys.exit(f'figs_g3.py: no figure {", ".join(bad)}; the figures are {", ".join(FIGS)}')
    F.OUT = os.environ['R8_OUT']; os.makedirs(F.OUT, exist_ok=True); F.style()
    for n in names:
        FIGS[n]()
