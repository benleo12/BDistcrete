#!/usr/bin/env python3
"""The G = 2 reproduction checks of the copied chain (lmx_pythia app/): rate_shape_g.py and envelope_g.py on the released
MIX17 inputs against the published files.

    python compare_g2.py rate  <new rate_shape dir> <published analysis/output/rate_shape> <published three_bands npz>
    python compare_g2.py env   <new envelope prefix> <published envelope_test_MIXGEOV3S9_<box>_lin prefix>
Prints, for every array compared, the largest relative difference (|a - b| / max|b|) and writes <new>/compare_g2.json.
"""
import json, sys
import numpy as np


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.max(np.abs(b)) if b.size else 0.0
    return float(np.max(np.abs(a - b))/s) if s > 0 else float(np.max(np.abs(a - b)))


def rate(new, pub, tb):
    z = np.load(f'{new}/rate_shape.npz'); p = np.load(f'{pub}/rate_shape.npz'); o = np.load(tb)
    dr = np.load(f'{new}/generator_draws.npz'); dp = np.load(f'{pub}/generator_draws.npz')
    out = {}
    done = dr['done']
    out['nodes_compared'] = int(done.sum())
    for k, g in enumerate(('sherpa', 'herwig')):
        out[f'pure_draws_{g}'] = rel(dr['after'][done, k], dp[g][done])
    keys = ['before', 'after', 'before_conv', 'after_conv', 'theory_up', 'theory_down', 'theory_up_conv',
            'theory_down_conv', 'C_learn', 'C_stat', 'C_learn_conv', 'stat_conv']
    for g in ('sherpa', 'herwig'):
        keys += [f'{g}_{x}' for x in ('before', 'after', 'J_omega', 'stat', 'theory_up', 'theory_down')]
    keys += [k for k in p.files if '_delta_' in k]
    for k in keys:
        out[k] = rel(z[k], p[k])
    # the before arrays of three_bands_MIXGEOV3S9_lin (made by three_bands.py in torch, float32 draws)
    fit = slice(5, 20); H = slice(7, 27)
    lb = np.sqrt(np.maximum(np.diag(z['C_learn_before']), 0))
    out['three_bands:learn_hist_before'] = rel(lb[H][fit], o['learn_hist_before'])
    out['three_bands:learn_hist_before_conv'] = rel(np.sqrt(np.maximum(np.diag(z['C_learn_before_conv']), 0))[H][fit], o['learn_hist_before_conv'])
    out['three_bands:stat_hist_before'] = rel(z['stat_before'][H][fit], o['stat_hist_before'])
    out['three_bands:stat_hist_before_conv'] = rel(z['stat_before_conv'][H][fit], o['stat_hist_before_conv'])
    out['three_bands:h_central_before'] = rel(z['before'][H][fit], o['h_central_before'])
    out['three_bands:h_central_before_conv'] = rel(z['before_conv'][H][fit], o['h_central_before_conv'])
    if done.all():
        out['generator'] = rel(z['generator'], p['generator']); out['generator_conv'] = rel(z['generator_conv'], p['generator_conv'])
        out['three_bands:gen_hist_before'] = rel(z['generator_before'][H][fit], o['gen_hist_before'])
        out['three_bands:H_before'] = rel(z['draws_before'][:, H][:, fit], o['H_before'])
    else:
        out['three_bands:H_before(nodes done)'] = rel(z['draws_before'][done][:, H][:, fit], o['H_before'][done])
    return out


def env(new, pub):
    a = np.load(new + '.npz'); b = np.load(pub + '.npz'); ja = json.load(open(new + '.json')); jb = json.load(open(pub + '.json'))
    no = len(a['labels']); n = len(a['Y_joint'])
    out = dict(draws_compared=n, labels_equal=bool([str(x) for x in a['labels']] == [str(x) for x in b['labels']]))
    for k in ('TH', 'U', 'OM'):
        out[k] = rel(a[k][:n], b[k][:n])
    out['y_central'] = rel(a['y_central'], b['y_central'][:no])
    for k in ('Y_joint', 'Y_theta', 'Y_omega') + (('Y_ref',) if 'Y_ref' in a.files else ()):
        out[k] = rel(a[k], b[k][:len(a[k]), :no])
    for k in ('C_lin_flat', 'C_lin_z', 'C_learn', 'C_learn_mid'):
        out[k] = rel(a[k], b[k][:no, :no])
    for g in ('S', 'H'):
        for k in ('y_central', 'J_theta', 'J_omega'):
            if f'{k}_{g}' in a.files:
                out[f'{k}_{g}'] = rel(a[f'{k}_{g}'], b[f'{k}_{g}'][:no])
    if n == len(b['Y_joint']):
        for key in ja['compare']:
            if key in jb['compare']:
                ra = np.array([v for v in ja['compare'][key]['ratio'].values()], float)
                rb = np.array([v for v in jb['compare'][key]['ratio'].values()], float)
                ok = np.isfinite(ra) & np.isfinite(rb)
                out[f'ratio {key}'] = float(np.max(np.abs(ra[ok] - rb[ok])))
    return out


if __name__ == '__main__':
    kind = sys.argv[1]
    res = rate(*sys.argv[2:5]) if kind == 'rate' else env(*sys.argv[2:4])
    w = max(len(k) for k in res)
    for k, v in res.items():
        print(f'{k:<{w}}  {v:.2e}' if isinstance(v, float) else f'{k:<{w}}  {v}')
    target = (sys.argv[2] + '/compare_g2.json') if kind == 'rate' else (sys.argv[2] + '_compare_g2.json')
    json.dump(res, open(target, 'w'), indent=1)
