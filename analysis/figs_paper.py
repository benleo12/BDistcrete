#!/usr/bin/env python3
"""Figs. 4, 6 and 8 to 13 of the paper. Same inputs, colors and file names as
figs_r8.py, figs_g3.py, plot_envelope.py, plot_before_after_distributions.py and polish_paper_figures.draw_budget,
which drew the earlier layouts and whose input checks are kept there.
  kscan         r8_kscan.pdf                    one small panel per model, d+1 and K_2 marked
  envelope      r8_envelope_lin.pdf             size of the band, linear against sampled, for both parameter ranges
  generators    r8_generators.pdf               the mixture set to one generator, against the model trained on that generator
  corr          r8_envelope_corr_lin.pdf        correlations, linear above and sampled below the diagonal
  before_after  before_after_distributions.pdf  thrust and multiplicity, before and after in one pair of panels
  bands         r8_bands_lin.pdf                thrust over DELPHI and the size of each band
  window        r8_window_shape.pdf             the same ratio in the twelve bins from 0.05 to 0.30
  obs           r8_obs_lin.pdf                  uncertainty components of seven observables as bars around zero

    cd analysis && G3DIR=<dir> ENV_DIR=<dir> TAG=G3X9s0 R8_OUT=<out> python figs_paper.py [figure ...]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import figs_r8 as F
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

G3 = os.environ.get('G3DIR', ''); ENV = os.environ.get('ENV_DIR', G3); TAG = os.environ.get('TAG', 'G3X9s0')
NPZ, JSN = f'{G3}/three_bands_{TAG}_lin.npz', f'{G3}/three_bands_{TAG}_lin.json'
VARS = f'{G3}/theory_variations_MIX_lin.json'
LS = dict(sherpa=(0, (4, 2)), herwig=(0, (1, 1.2)), pythia=(0, (5, 1.5, 1, 1.5)))
NAME = dict(sherpa='Sherpa', herwig='Herwig', pythia='Pythia')
RLIM = (.85, 1.15); NPT = 15      # generators(): ratio range, and independent points per generator


def out(fig, name):
    p = os.path.join(F.OUT, name + '.pdf'); fig.savefig(p); fig.savefig(p[:-3] + 'png', dpi=170); plt.close(fig); print('wrote', p)


def log_ticks(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks)); axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FixedFormatter([f'{t:g}' for t in ticks]))


def kscan():
    """Closure width against the number of terms, one curve per model, darker with more parameters. The ring is K = d + 1, the bars
    the standard deviation over the held-out points. The curves are set slightly apart in K so that the bars do not overlap."""
    rs = json.load(open(os.environ.get('RANK_IN', os.path.join(HERE, 'output/rank_scan_final.json'))))
    fig, ax = plt.subplots(figsize=(F.TW*.75, 2.9)); fig.subplots_adjust(left=.115, right=.985, top=.97, bottom=.155); vals = []
    shade = lambda t: tuple(1 - t*(1 - c) for c in to_rgb(F.METHOD)) if t <= 1 else tuple(c*(2 - t) for c in to_rgb(F.METHOD))
    F.unit_line(ax)
    for n, (st, d, t, m) in enumerate((('A', 1, .45, 's'), ('B', 2, .72, '^'), ('C', 3, 1., 'D'), ('E', 8, 1.5, 'o'))):
        sc = rs[st]['scan_strict']; K = [k for k in sorted(map(int, sc)) if k != 45]; y, e = (np.array([sc[str(k)][q] for k in K]) for q in ('width', 'spread')); x = np.array(K)*2**(.085*(n - 1.5))     # 45 lies on top of 48
        assert np.all(np.isfinite(y) & (y > 0)) and K[-1] == 48 and d + 1 in K; vals += [y + e, y - e]; col = shade(t)
        ax.vlines(x, y - e, y + e, color=col, lw=.8, zorder=2)
        ax.plot(x, y, color=col, lw=1.2, marker=m, ms=3.8, mew=0, zorder=3, label=f'{d} parameter' + 's'*(d > 1))
        ax.plot(x[K.index(d + 1)], y[K.index(d + 1)], 'o', ms=9, mfc='none', mec=F.INK, mew=.8, zorder=5, label='parameters + 1' if d == 8 else None)
        print(d, dict(zip(K, np.round(y, 2).tolist())))
    v = np.concatenate(vals); ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xlim(.8, 60); ax.plot([], [], color=F.METHOD, lw=0, marker='|', ms=9, mew=.9, label='spread of test points')
    ax.legend(loc='upper right', handlelength=1.8); ax.set_ylim(v.min()/1.03, v.max()*1.06)
    log_ticks(ax.yaxis, [1, 1.5, 2, 3, 5]); log_ticks(ax.xaxis, [1, 2, 4, 8, 16, 48]); F.trim(ax)
    ax.set_ylabel('closure width'); ax.set_xlabel('number of terms $K$')
    out(fig, 'r8_kscan')


def env_load(box):
    os.environ.setdefault('SUFFIX', '_lin'); sys.argv = ['plot_envelope.py', f'{ENV}/envelope_test_{TAG}', 'tune', 'full']
    import plot_envelope as P
    d, lab, no, idx = P.load(box)
    return P, d, no, idx


EBINS = dict(thrust=np.r_[np.arange(0, .1, .01), .1, .12, .14, .16, .18, .2, .25, .3, .5], nch=np.r_[0, np.arange(8, 37, 2), 48.])   # bins of envelope() and corr()


def env_bins(P, d, idx, no, key, new=None):
    """Bins for the band: those of the test, joined at the ends so that each holds at least half a percent of the events. Returns the
    columns of the test's bins, the matrix that turns them into fractions of events in the joined bins, the edges and the axis label."""
    ii = np.array(idx[key]); e, xl = P.edges_of(d, key); e = np.asarray(e, float); new = EBINS[key] if new is None else np.asarray(new, float)
    k = np.searchsorted(e, new - 1e-9); assert np.allclose(e[k], new) and len(e) == len(ii) + 1
    M = np.add.reduceat(np.diag(np.diff(e) if key == 'thrust' else np.ones(len(ii))), k[:-1], axis=0)      # thrust is stored per unit of thrust
    y = M@d['y_central'][:no][ii]; assert abs(y.sum() - 1) < .01, y.sum(); assert len(new) == len(e) or y.min() > .005, y
    return ii, M, new, xl


def env_numbers():
    """The numbers quoted with envelope() and corr(), in the joined bins, and with OLD=1 in the bins of the test."""
    cor = lambda A: A/np.sqrt(np.outer(np.diag(A), np.diag(A)))
    for old in (1, 0):
        for box in ('tune', 'full', 'tune_sherpa', 'tune_herwig', 'tune_pythia'):
            if not os.path.exists(f'{ENV}/envelope_test_{TAG}_{box}_lin.npz'): print('missing', box); continue
            P, d, no, idx = env_load(box); yc = d['y_central'][:no]; Cj = P.model_cov(d, 'lin_flat', 'before', no); Cw = d['C_learn_mid' if 'C_learn_mid' in d.files else 'C_learn'][:no, :no]; res = {}
            mi = [[str(l) for l in d['labels']].index(k) for k in ('thrust', 'B_total', 'rho_heavy', 'nch', 'nbaryon')]; sets = [('means', np.array(mi), np.eye(5))]
            for key in ('thrust', 'nch'):
                ii, M = env_bins(P, d, idx, no, key, P.edges_of(d, key)[0] if old else None)[:2]; sets.append((key, ii, M))
            for nm, Y, C in (('joint', d['Y_joint'][:, :no], Cj), ('omega', d['Y_omega'][:, :no], Cw)):
                R, S, D = [], [], []
                for key, ii, M in sets:
                    y = Y[:, ii]@M.T; ce, cl = np.cov(y, rowvar=False), M@C[np.ix_(ii, ii)]@M.T; ok = np.diag(ce) > 0
                    r = np.sqrt(np.diag(cl)[ok]/np.diag(ce)[ok]); R.append(r); S.append(np.abs(y.mean(0) - M@yc[ii])[ok]/np.sqrt(np.diag(ce)[ok]))
                    D.append(np.abs(cor(ce[np.ix_(ok, ok)]) - cor(cl[np.ix_(ok, ok)])).max())
                res[nm] = f'{nm}: largest |ratio-1| {np.abs(np.concatenate(R) - 1).max():.4f}, means {R[0].min():.3f}..{R[0].max():.3f}, thrust {R[1].min():.3f}..{R[1].max():.3f}, nch {R[2].min():.3f}..{R[2].max():.3f}, shift {np.concatenate(S).max():.3f}, corr thrust {D[1]:.3f} nch {D[2]:.3f}'
            print('test bins  ' if old else 'joined bins', box, '|', res['joint'], '|', res['omega'], flush=True)


def envelope():
    fig, axs = plt.subplots(2, 2, figsize=(F.TW, 3.7), sharex='col', gridspec_kw=dict(height_ratios=[2.5, 1]))
    fig.subplots_adjust(left=.115, right=.985, top=.865, bottom=.12, hspace=.1, wspace=.2)
    rec = {}
    for box, ls in (('tune', (0, (3, 1.6))), ('full', '-')):
        P, d, no, idx = env_load(box); Y = d['Y_joint'][:, :no]; yc = d['y_central'][:no]
        Cm = P.model_cov(d, 'lin_flat', 'before', no)
        for c, key in enumerate(('thrust', 'nch')):
            ii, M, e, xl = env_bins(P, d, idx, no, key); a, b = axs[:, c]; y = M@yc[ii]
            if key == 'nch': e = np.r_[4, e[1:-1], 40]      # the end bins collect all events below 8 and from 36 on
            s, l = 100*(Y[:, ii]@M.T).std(0, ddof=1)/y, 100*np.sqrt(np.maximum(np.diag(M@Cm[np.ix_(ii, ii)]@M.T), 0))/y; rec[box, key] = (e, s, l)
            a.stairs(s, e, baseline=None, color=F.GEN, lw=3.2, alpha=.42, zorder=2)
            a.stairs(l, e, baseline=None, color=F.METHOD, lw=1.1, ls=ls, zorder=3)
            b.stairs(l/s, e, baseline=None, color=F.METHOD, lw=1.1, ls=ls, zorder=3)
            b.set_xlabel(xl, labelpad=1.5); a.set_xlim(e[0], e[-1])
    for c, t in enumerate(('Thrust', 'Charged multiplicity')):
        a, b = axs[:, c]; F.title(a, t); a.set_yscale('log')
        v = np.concatenate([np.r_[rec[x, k][1], rec[x, k][2]] for x in ('tune', 'full') for k in ('thrust', 'nch')])
        a.set_ylim(v.min()/1.35, v.max()*1.35); log_ticks(a.yaxis, [t_ for t_ in (.5, 1, 2, 5, 10, 20, 50, 100, 200) if v.min()/1.35 < t_ < v.max()*1.35])
        F.unit_line(b); r = np.concatenate([rec[x, k][2]/rec[x, k][1] for x in ('tune', 'full') for k in ('thrust', 'nch')])
        assert r.min() > .5 and r.max() < 1.5; b.set_ylim(.45, 1.55); b.set_yticks([.5, 1, 1.5])
        F.trim(a); F.trim(b)
        if c:
            a.tick_params(labelleft=False); b.tick_params(labelleft=False)
    axs[0, 0].set_ylabel(r'band [\% of prediction]'); axs[1, 0].set_ylabel('ratio')
    fig.align_ylabels(axs[:, 0])
    fig.legend([Line2D([], [], color=F.GEN, lw=3.2, alpha=.42), Line2D([], [], color=F.METHOD, lw=1.1),
                Line2D([], [], color=F.METHOD, lw=1.1, ls=(0, (3, 1.6)))],
               ['Sampled', 'Linear, full ranges', 'Linear, tune-sized ranges'], loc='upper center', bbox_to_anchor=(.55, 1), ncol=3)
    out(fig, 'r8_envelope_lin')


TBINS = np.array([0, .01, .02, .03, .04, .06, .08, .1, .14, .2, .25, .3, .5])              # thrust bins of generators(), each with at least half a percent of the events


def merge(y, v, old, new):
    """Fractions y of the events per bin (last column: outside the bins) and their variances v = q(1 - 2y) + y^2 W, with q the sum of the
    squared weights in the bin and W their total, in the wider bins new. W follows from the sum of q over all columns."""
    W = (v/(1 - 2*y)).sum(1)/(1 + (y*y/(1 - 2*y)).sum(1)); q = (v - y*y*W[:, None])/(1 - 2*y); assert q.min() > -1e-12
    k = np.searchsorted(old, new - 1e-9); assert np.allclose(old[k], new); Y, Q = (np.add.reduceat(a[:, :-1], k[:-1], axis=1) for a in (y, q))
    return Y, Q*(1 - 2*Y) + Y*Y*W[:, None]


def generators():
    """One mixture model with the fraction of one generator set to one (METHOD), against the model trained on that generator alone (BASE_DARK,
    line styles LS as in bands() and window()): distributions and ratios at the default tunes, and the range of the ratio over the
    first NPT independent points of each generator inside the prior ranges, in the order of their design. SINGLE_IN: fractions of
    events per bin and their variances, the three defaults first."""
    z = np.load(os.environ.get('SINGLE_IN', f'{G3}/mixture_vs_single.npz')); names = [str(s) for s in z['name']]; gen = np.array([str(s) for s in z['gen']]); inside = z['inside'] & ~np.char.startswith(names, 'default_')
    pts = {g: np.flatnonzero((gen == g) & inside)[:NPT] for g in LS}; assert all(len(k) == NPT for k in pts.values())
    off = np.r_[0, np.cumsum(z['NE'])]; et = np.r_[z['thr_lo'], z['thr_hi'][-1]]; assert np.allclose(z['thr_lo'][1:], z['thr_hi'][:-1]); D = {}
    for m in ('single', 'mix'): Y, V = merge(z[m + '_y'][:, :off[1]].astype(float), z[m + '_v'][:, :off[1]].astype(float), et, TBINS); D[m + '_y'], D[m + '_v'] = (np.c_[A, z[f'{m}_{k}'][:, off[1]:]] for A, k in ((Y, 'y'), (V, 'v')))
    n = len(TBINS) - 1; off = off - off[1] + n; off[0] = 0
    sets = ((slice(0, n), TBINS, np.diff(TBINS), 'Thrust', r'$\tau=1-T$'), (slice(off[1], off[2]), np.arange(5) - .5, .01, 'Baryon count', r'$n_{\rm b}$'),
            (slice(off[2], off[3]), np.linspace(0, 1, 11), .01, 'Mass ratio', r'$\rho_L/\rho_H$'))
    fig = plt.figure(figsize=(F.TW, 4.45)); gs = GridSpec(2, 3, figure=fig, height_ratios=[1.32, 1], width_ratios=[1.6, .85, 1.05], left=.098, right=.99, top=.885, bottom=.093, hspace=.075, wspace=.3)
    top, low = [], []
    for c, (s, e, w, t, xl) in enumerate(sets):
        a = fig.add_subplot(gs[0, c]); sub = gs[1, c].subgridspec(3, 1, hspace=.08); x = (e[1:] + e[:-1])/2; d = np.diff(e); top.append(a); low.append([])
        for r, g in enumerate(('sherpa', 'herwig', 'pythia')):
            i = names.index('default_' + g); one, v1, mix, vm = (D[k][i][s] for k in ('single_y', 'single_v', 'mix_y', 'mix_v'))
            k = pts[g]; R = D['mix_y'][k][:, s]/D['single_y'][k][:, s]; q = mix/one; dq = q*np.sqrt(v1/one**2 + vm/mix**2); b = fig.add_subplot(sub[r], sharex=a); low[c].append(b)
            a.stairs(one/w, e, baseline=None, color=F.BASE, lw=.5, alpha=.55, zorder=2); a.hlines(one/w, e[:-1], e[1:], color=F.BASE_DARK, lw=1.15, ls=LS[g], zorder=3)      # faint risers, the line style on the bins
            a.plot(x + (r - 1)*.25*d*(d > .04), mix/w, 'o', ms=3.3, color=F.METHOD, mec='white', mew=.5, zorder=4)      # side by side where the bin is wide enough
            b.stairs(R.max(0), e, baseline=R.min(0), fill=True, color=F.METHOD, alpha=F.BAND_ALPHA, lw=0, zorder=1)
            b.axhline(1, color=F.BASE_DARK, lw=.6, zorder=2); b.errorbar(x, q, yerr=dq, fmt='o', ms=3.3, color=F.METHOD, mec='white', mew=.4, elinewidth=.9, zorder=4)
            b.set_ylim(*RLIM); b.set_yticks([.9, 1, 1.1], ['0.9', '1', '1.1']); F.trim(b); assert q.min() > RLIM[0] and q.max() < RLIM[1] and R.min() > RLIM[0] and R.max() < RLIM[1]
            if c: b.tick_params(labelleft=False)
            else: b.text(.05, 1.03, NAME[g], transform=b.transAxes, ha='left', va='top')
            if r < 2: b.spines['bottom'].set_visible(False); b.tick_params(bottom=False, labelbottom=False)
            print(t, g, len(k), 'points; default ratios %s +- %s | lowest %s highest %s' % (q.round(3).tolist(), dq.round(3).tolist(), R.min(0).round(3).tolist(), R.max(0).round(3).tolist()))
        k = np.concatenate(list(pts.values())); R = np.abs(D['mix_y'][k][:, s]/D['single_y'][k][:, s] - 1); print('SUMMARY', t, len(k), 'points: median %.4f, 95%% within %.4f, largest %.4f, beyond 5%% %d of %d' % (np.median(R), np.quantile(R, .95), R.max(), (R > .05).sum(), R.size))
        F.trim(a); F.title(a, t); a.tick_params(labelbottom=False); low[c][2].set_xlabel(xl, labelpad=1.5)
    a, b, m = top
    a.set_yscale('log'); a.set_ylim(1e-2, 40); a.set_yticks([.01, .1, 1, 10], ['0.01', '0.1', '1', '10']); a.yaxis.set_minor_locator(NullLocator()); a.set_ylabel(r'$(1/\sigma)\,d\sigma/d\tau$')
    a.set_xlim(0, .5); tau_ticks(low[0][2], True); b.set_ylim(0, 50); b.set_yticks([0, 20, 40]); b.set_xlim(-.5, 3.5); low[1][2].set_xticks(range(4), ['0', '2', '4', r'$\ge6$'])
    m.set_ylim(0, 15); m.set_yticks([0, 5, 10, 15]); m.set_xlim(0, 1); low[2][2].set_xticks([0, .5, 1], ['0', '0.5', '1'])
    for v in (b, m): v.set_ylabel(r'events per bin [\%]')
    low[0][1].set_ylabel('mixture / separate model'); fig.align_ylabels([a, low[0][1]])
    a.legend([Line2D([], [], color=F.BASE_DARK, lw=1.1, ls=LS[g]) for g in LS], [NAME[g] for g in LS], loc='upper right', handlelength=2.1)
    fig.legend([Line2D([], [], color=F.METHOD, marker='o', ls='', ms=3.8), Line2D([], [], color=F.BASE_DARK, lw=1.1), Patch(color=F.METHOD, alpha=F.BAND_ALPHA, lw=0)],
               ['One mixture', 'Three separate models', 'Other parameter points'], loc='upper center', bbox_to_anchor=(.545, 1), ncol=3, handlelength=1.4, columnspacing=1.8)
    out(fig, 'r8_generators')


def corr():
    cor = lambda A: A/np.sqrt(np.outer(np.diag(A), np.diag(A)))
    fig, axs = plt.subplots(2, 2, figsize=(F.TW, 5.35))
    fig.subplots_adjust(left=.085, right=.86, bottom=.085, top=.95, wspace=.24, hspace=.33)
    for r, (box, bl) in enumerate((('tune', 'tune-sized ranges'), ('full', 'full ranges'))):
        P, d, no, idx = env_load(box)
        Ce = np.cov(d['Y_joint'][:, :no], rowvar=False); Cm = P.model_cov(d, 'lin_flat', 'before', no)
        for c, (key, t) in enumerate((('thrust', 'Thrust'), ('nch', 'Multiplicity'))):
            ax = axs[r, c]; ii, J, e, xl = env_bins(P, d, idx, no, key); n = len(J)
            A, B = cor(J@Ce[np.ix_(ii, ii)]@J.T), cor(J@Cm[np.ix_(ii, ii)]@J.T)
            up = np.triu(np.ones((n, n), bool), 1); M = np.where(up, A, np.where(up.T, B, 1.))   # origin lower: column > row lies below the diagonal
            im = ax.pcolormesh(np.arange(n + 1), np.arange(n + 1), M, cmap='RdBu_r', vmin=-1, vmax=1, edgecolors='face', linewidth=.1)
            ax.plot([0, n], [0, n], color='white', lw=.8); ax.set_aspect('equal')
            lows = e[:-1]
            want = [0, .05, .1, .2] if key == 'thrust' else [10, 20, 30]
            tk = [int(np.argmin(np.abs(np.asarray(lows) - w))) for w in want]; lab = [f'{lows[t]:g}' for t in tk]
            ax.set_xticks(tk, lab); ax.set_yticks(tk, lab); ax.tick_params(direction='out')
            ax.set_xlabel(xl, labelpad=1); F.title(ax, f'{t}, {bl}')
            for s in ax.spines.values(): s.set_visible(False)
            p = .74*n; o = .055*n
            ax.text(p - o, p + o, 'linear', rotation=45, ha='center', va='center', color='white', fontsize=9)
            ax.text(p + o, p - o, 'sampled', rotation=45, ha='center', va='center', color='white', fontsize=9)
    cax = fig.add_axes([.89, .3, .02, .42]); cb = fig.colorbar(im, cax=cax, ticks=[-1, -.5, 0, .5, 1]); cb.outline.set_visible(False)
    cb.set_label('correlation')
    out(fig, 'r8_envelope_corr_lin')


def edge_band(ax, lo, hi, e):
    """A band drawn by its edges, so that it stays readable on top of a filled one."""
    ax.stairs(hi, e, baseline=lo, fill=True, color=F.GEN, alpha=.13, lw=0)
    for v in (lo, hi): ax.stairs(v, e, baseline=None, color=F.GEN, lw=.8, zorder=3)


def tau_ticks(ax, last):
    """Ticks 0 to 0.5; the last label only where no panel follows, so that neighbors do not collide."""
    ax.set_xticks([0, .1, .2, .3, .4, .5], ['0', '0.1', '0.2', '0.3', '0.4', '0.5' if last else ''])


def before_after():
    v, nom = (np.load(f'{G3}/distribution_{k}.npz', allow_pickle=True) for k in ('variations', 'nominal'))
    lab = [str(x) for x in v['labels']]; n = len(lab); assert lab == [str(x) for x in nom['labels']] and str(v['mix']) == 'linear'
    fig, axs = plt.subplots(2, 2, figsize=(F.TW, 3.9), sharex='col', gridspec_kw=dict(height_ratios=[1.5, 1]))
    fig.subplots_adjust(left=.115, right=.985, top=.87, bottom=.115, hspace=.1, wspace=.27)
    for c, (key, pre, t) in enumerate((('thrust', 'thr_', 'Thrust'), ('nch', 'nch_', 'Charged multiplicity'))):
        ii = np.array([i for i, x in enumerate(lab) if x.startswith(pre)]); e = np.array(v[f'{key}_edges'], float)
        if key == 'nch': e[-1] = 48                                                              # the last bin holds every n_ch >= 46
        new = EBINS[key]; k = np.searchsorted(e, new - 1e-9); assert np.allclose(e[k], new)      # the bins of envelope(), each with at least half a percent of the events
        w = np.diff(e) if key == 'thrust' else np.ones(len(ii)); M = np.add.reduceat(np.diag(w), k[:-1], axis=0)/(np.diff(new)[:, None] if key == 'thrust' else 1)
        y0, y1 = M@nom['y_central'][ii], M@nom['y_central'][n + ii]; assert ((y0*np.diff(new) if key == 'thrust' else y0) > .005).all()
        s0, s1 = (v['Y_theta'][:, ii]@M.T).std(0, ddof=1), (v['Y_theta'][:, n + ii]@M.T).std(0, ddof=1); e = new if key == 'thrust' else np.r_[4, new[1:-1], 40]
        a, b = axs[:, c]
        if key == 'thrust':
            a.set_yscale('log'); a.set_ylim(8e-3, 40); a.set_yticks([1e-2, 1e-1, 1, 1e1]); a.yaxis.set_minor_locator(NullLocator())
            a.set_ylabel(r'$(1/\sigma)\,d\sigma/d\tau$'); a.set_xlim(0, .5)
            for x in (a, b): F.window(x, .05, 1/3)
        else:
            a.stairs(y0 + s0, e, baseline=y0 - s0, fill=True, color=F.BASE, alpha=.35, lw=0)
            edge_band(a, y1 - s1, y1 + s1, e)
            a.set_ylim(0, .165); a.set_yticks([0, .05, .1, .15]); a.set_ylabel('fraction of events'); a.set_xlim(4, 40)
        a.stairs(y0, e, baseline=None, color=F.BASE_DARK, lw=1.1); a.stairs(y1, e, baseline=None, color=F.METHOD, lw=1.1)
        b.stairs((y0 + s0)/y0, e, baseline=(y0 - s0)/y0, fill=True, color=F.BASE, alpha=.35, lw=0)
        edge_band(b, (y1 - s1)/y0, (y1 + s1)/y0, e)
        b.axhline(1, color=F.BASE_DARK, lw=.9); b.stairs(y1/y0, e, baseline=None, color=F.METHOD, lw=1.1)
        b.set_ylim(*((.75, 1.25) if key == 'thrust' else (.4, 1.6))); b.set_yticks([.8, .9, 1, 1.1, 1.2] if key == 'thrust' else [.5, 1, 1.5])
        b.set_xlabel(r'$\tau=1-T$' if key == 'thrust' else r'$n_{\rm ch}$', labelpad=1.5)
        F.title(a, t); F.trim(a); F.trim(b)
    axs[1, 0].set_ylabel('ratio to before'); fig.align_ylabels(axs[:, 0])
    fig.legend([(Patch(color=F.BASE, alpha=.35, lw=0), Line2D([], [], color=F.BASE_DARK, lw=1.1)),
                (Patch(facecolor=(*to_rgb(F.GEN), .13), edgecolor=F.GEN, lw=.8), Line2D([], [], color=F.METHOD, lw=1.1)), Patch(color=F.THEORY, alpha=.15, lw=0)],
               ['Before', 'After', 'Window'], loc='upper center', bbox_to_anchor=(.55, 1), ncol=3)
    out(fig, 'before_after_distributions')


def bands():
    D, J, V = np.load(NPZ), json.load(open(JSN)), json.load(open(VARS)); F.linear_inputs((NPZ, D), (JSN, J), (VARS, V))
    cat = lambda k: np.r_[D[k + '_low'], D[k]]; vcat = lambda d, k: np.r_[d[k + '_low'], d[k]]; gs = V['generators']
    lo, hi, y, err = cat('lo'), cat('hi'), cat('data'), cat('err'); edges = np.r_[lo, hi[-1]]; W = J['calc']['window']; C = '_conv'
    h0, h1 = cat('h_central_before' + C), cat('h_central' + C); c0, cu, cd = cat('comb_hist_before' + C), cat('comb_hist_up' + C), cat('comb_hist_down' + C)
    single = {g: (vcat(V[f'xi{k}'], 'h_gen_only' + C), vcat(V[f'xi{k}'], 'h_imposed' + C)) for k, g in enumerate(gs)}
    fig = plt.figure(figsize=(F.TW, 4.9))
    top = GridSpec(1, 2, figure=fig, left=.085, right=.985, top=.865, bottom=.53, wspace=.07)
    bot = GridSpec(1, 3, figure=fig, left=.085, right=.985, top=.39, bottom=.09, wspace=.08); ax0 = None
    for k, (t, h, up, dn, col, lc) in enumerate((('(a) Generators alone', h0, c0, c0, F.BASE, F.BASE_DARK), ('(b) Calculation imposed', h1, cu, cd, F.METHOD, F.METHOD))):
        ax = fig.add_subplot(top[k], sharey=ax0); ax0 = ax0 or ax; ax.set_xlim(0, edges[-1]); F.window(ax, *W)
        ax.stairs((h + up)/y, edges, baseline=(h - dn)/y, fill=True, color=col, alpha=.27, lw=0); ax.stairs(h/y, edges, baseline=None, color=lc, lw=1.3)
        for g in gs: ax.stairs(single[g][k]/y, edges, baseline=None, color=lc, lw=.9, ls=LS[g])
        ax.errorbar((lo + hi)/2, np.ones_like(y), yerr=err/y, fmt='o', ms=2.2, lw=.7, color=F.DATA, zorder=5)
        ax.set_xlabel(r'$\tau=1-T$', labelpad=1.5); F.title(ax, t); F.trim(ax)
        if k: ax.tick_params(labelleft=False)
        tau_ticks(ax, k == 1)
    lims = np.concatenate([(h0 + c0)/y, (h0 - c0)/y, (h1 + cu)/y, (h1 - cd)/y] + [s/y for g in gs for s in single[g]])
    ax0.set_xlim(0, edges[-1]); ax0.set_ylim(min(0, lims.min()) - .1, lims.max() + .15); ax0.set_yticks([0, 1, 2, 3]); ax0.set_ylabel('ratio to DELPHI')
    fig.legend([(Patch(color=F.BASE, alpha=.35, lw=0), Line2D([], [], color=F.INK, lw=1.3))] + [Line2D([], [], color=F.INK, lw=.9, ls=LS[g]) for g in gs]
               + [Line2D([], [], color=F.DATA, ls='', marker='o', ms=2.6)], ['Mixture'] + [NAME[g] for g in gs] + ['DELPHI'],
               loc='upper center', bbox_to_anchor=(.54, 1), ncol=5, handlelength=2)
    pc = lambda k, h: 100*cat(k + C)/h
    cur = (('(c) Generator', ((pc('gen_hist_before', h0), F.BASE, '-', 'before'), (pc('gen_hist', h1), F.GEN, '-', 'after'))),
           ('(d) Theory', ((pc('theory_hist_up', h1), F.THEORY, '-', 'upward'), (pc('theory_hist_down', h1), F.THEORY, (0, (3, 1.5)), 'downward'))),
           ('(e) Learning', ((pc('learn_hist_before', h0), F.BASE, '-', 'before'), (pc('learn_hist', h1), F.LEARN, '-', 'after'), (pc('stat_hist', h1), F.INK, (0, (1, 1.2)), 'statistical'))))
    allv = np.concatenate([v for _, cs in cur for v, *_ in cs]); allv = allv[allv > 0]; b0 = None
    for j, (t, cs) in enumerate(cur):
        b = fig.add_subplot(bot[j], sharey=b0); b0 = b0 or b; b.set_xlim(0, edges[-1]); F.window(b, *W)
        for v, col, ls, lab in cs: b.stairs(v, edges, baseline=None, color=col, lw=1.2, ls=ls, label=lab)
        b.set_yscale('log'); b.set_xlabel(r'$\tau=1-T$', labelpad=1.5); F.title(b, t); F.trim(b)
        b.legend(loc='upper left' if j != 1 else 'lower left', bbox_to_anchor=(.0, 1.02) if j != 1 else (.12, 0), fontsize=9, handlelength=1.5)
        if j: b.tick_params(labelleft=False)
        tau_ticks(b, j == 2)
    b0.set_ylim(allv.min()/2, allv.max()*25); log_ticks(b0.yaxis, [.01, .1, 1, 10, 100]); b0.set_ylabel(r'band [\%]')
    out(fig, 'r8_bands_lin')


def window():
    """Fig. 12: the prediction over DELPHI in the twelve bins from 0.05 to 0.30, before and after."""
    z, V = np.load(NPZ), json.load(open(VARS)); F.linear_inputs((NPZ, z), (VARS, V)); gs = V['generators']
    cat = lambda k: np.r_[z[k + '_low'], z[k]]; lo, hi, y, err = cat('lo'), cat('hi'), cat('data'), cat('err')
    m = (lo >= .05 - 1e-12) & (hi <= .3 + 1e-12); e = np.r_[lo[m], hi[m][-1]]; assert m.sum() == 12
    fig, axs = plt.subplots(1, 2, figsize=(F.TW, 2.75), sharex=True, sharey=True)
    fig.subplots_adjust(left=.095, right=.985, top=.8, bottom=.16, wspace=.07)
    for k, ax in enumerate(axs):
        h = cat('h_central_conv' if k else 'h_central_before_conv'); up = cat('comb_hist_up_conv' if k else 'comb_hist_before_conv')
        dn = cat('comb_hist_down_conv') if k else up; col, lc = (F.METHOD, F.METHOD) if k else (F.BASE, F.BASE_DARK)
        ax.stairs(((h + up)/y)[m], e, baseline=((h - dn)/y)[m], fill=True, color=col, alpha=.25, lw=0)
        ax.stairs((h/y)[m], e, baseline=None, color=lc, lw=1.4)
        for g in gs: ax.stairs((cat(('h_central_' if k else 'h_central_before_') + g + '_conv')/y)[m], e, baseline=None, color=lc, lw=.9, ls=LS[g])
        ax.axhline(1, color=F.REF, lw=.6, zorder=1); ax.errorbar(((lo + hi)/2)[m], np.ones(12), yerr=(err/y)[m], fmt='o', ms=2.2, lw=.7, color=F.DATA, zorder=5)
        ax.set_xlabel(r'$\tau=1-T$', labelpad=1.5); F.title(ax, '(b) Calculation imposed' if k else '(a) Generators alone'); F.trim(ax)
    axs[0].set_xlim(.05, .3); axs[0].set_xticks([.05, .1, .15, .2, .25, .3], ['0.05', '0.1', '0.15', '0.2', '0.25', '']); axs[0].set_ylim(.69, 1.15); axs[0].set_yticks([.7, .8, .9, 1, 1.1]); axs[0].set_ylabel('ratio to DELPHI')
    fig.legend([(Patch(color=F.BASE, alpha=.35, lw=0), Line2D([], [], color=F.INK, lw=1.3))] + [Line2D([], [], color=F.INK, lw=.9, ls=LS[g]) for g in gs]
               + [Line2D([], [], color=F.DATA, ls='', marker='o', ms=2.6)], ['Mixture'] + [NAME[g] for g in gs] + ['DELPHI'],
               loc='upper center', bbox_to_anchor=(.54, 1), ncol=5, handlelength=2)
    out(fig, 'r8_window_shape')


def obs():
    d = json.load(open(JSN)); F.linear_inputs((JSN, d)); c, g = d['central'], d['generator_band']
    keys = ['tau_win', 'pwin', 'thrust', 'B_total', 'rho_heavy', 'nch', 'nbaryon']
    lab = [r'$\langle\tau\rangle_{\rm win}$', r'$P_{\rm win}$', r'$\langle\tau\rangle$', r'$\langle B_{\rm tot}\rangle$', r'$\langle\rho_H\rangle$',
           r'$\langle n_{\rm ch}\rangle$', r'$\langle n_{\rm b}\rangle$']
    y = -np.array([0, 1, 2.35, 3.35, 4.35, 5.7, 6.7]); H = .2; p = np.array([c['imposed'][k] for k in keys]); p0 = np.array([c['generator_only'][k] for k in keys])
    pc = lambda q: 100*np.array([q[k] for k in keys])/np.abs(p)
    b0 = 100*np.array([g['before'][k]['sd'] for k in keys])/np.abs(p0); b1 = 100*np.array([g['after'][k]['sd'] for k in keys])/np.abs(p)
    rows = ((b0, b0, F.BASE, 'Generator, before'), (b1, b1, F.GEN, 'Generator, after'),
            (pc(c['theory_down']), pc(c['theory_up']), F.THEORY, 'Thrust calculation'), (pc(c['learning_band']),)*2 + (F.LEARN, 'Learning'))
    fig, ax = plt.subplots(figsize=(F.TW, 3.75)); fig.subplots_adjust(left=.1, right=.985, top=.9, bottom=.115)
    for i, (dn, up, col, l) in enumerate(rows):
        assert np.all(np.isfinite(dn) & np.isfinite(up) & (dn >= 0) & (up >= 0))
        ax.barh(y + (1.5 - i)*H, dn + up, left=-dn, height=H*.86, color=col, alpha=.55 if i == 0 else .95, lw=0, label=l, zorder=3)
    ax.axvline(0, color=F.INK, lw=.7, zorder=4); m = np.ceil(max(b0.max(), b1.max())) + 1
    for yy in (-1.675, -5.025): ax.axhline(yy, color=F.BASE, lw=.5, alpha=.5)
    ax.set_xlim(-m, m); ax.set_ylim(y.min() - .55, .55); ax.set_yticks(y, lab); ax.tick_params(axis='y', length=0)
    ax.set_xticks([-15, -10, -5, 0, 5, 10, 15], ['$-15$', '$-10$', '$-5$', '0', '5', '10', '15']); ax.grid(axis='x', color=F.BASE, alpha=.2, lw=.5); ax.set_axisbelow(True)
    ax.set_xlabel(r'uncertainty [\% of the prediction]'); ax.spines['left'].set_visible(False); F.trim(ax)
    fig.legend(loc='upper center', bbox_to_anchor=(.54, 1), ncol=4, handlelength=1.1, columnspacing=1.5)
    out(fig, 'r8_obs_lin')


ALL = dict(kscan=kscan, envelope=envelope, env_numbers=env_numbers, generators=generators, corr=corr, before_after=before_after, bands=bands, window=window, obs=obs)
if __name__ == '__main__':
    todo = sys.argv[1:] or list(ALL); F.style(); os.makedirs(F.OUT, exist_ok=True)
    for k in todo: ALL[k]()
