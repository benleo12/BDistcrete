#!/usr/bin/env python3
"""Tab. wifi at G = 3: the numerator term of the held-out loss of Eq. wifiloss at every held-out point, for the
ensemble average and the published fit of each G3X9 ensemble, and the per-point loss with the single most extreme
target event of the 72 x 4e4 comparison events left out. The denominator term is taken from wifi_<TAG>_diag.json
(per-point loss minus the numerator term recomputed here; the numerator term of point 40410 must equal
diag_outlier's). Writes out/diag_num.json.   python diag_num.py"""
import json
import numpy as np
APP = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/output'; N = '/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3'
out = {}
for t in range(3):
    TAG = f'G3X9s{t}'
    B = np.load(f'{APP}/wifi_{TAG}_basis.npz'); W = np.load(f'{APP}/wifi_{TAG}_fit.npz'); dg = json.load(open(f'{APP}/wifi_{TAG}_diag.json'))
    held = [int(r) for r in B['held_rids']]
    res = {}
    for nm, key, wv in (('average', 'published', W['w_published']), ('fit', 'wifi', W['w'])):
        lpp = np.asarray(dg[key]['held_loss_per_run']); assert len(lpp) == len(held)
        num, top, topev, zmin = [], [], [], []
        for rid in held:
            hf = np.asarray(B[f'held_f_{rid}'], np.float64); n = len(hf)
            rep = np.random.default_rng(1000 + rid).permutation(n)[n//2:]
            zn = wv[0] + hf[rep] @ wv[1:]; tn = -zn + np.exp(-zn) - 1
            num.append(tn.mean()); j = int(np.argmax(tn)); top.append(float(tn[j])); topev.append(int(rep[j])); zmin.append(float(zn[j]))
        num = np.array(num); den = lpp - num; k = int(np.argmax(top))
        num_wo = num.copy(); n_ = 40000; num_wo[k] = (num[k]*n_ - top[k])/(n_ - 1)
        lwo = num_wo + den
        res[nm] = dict(loss_mean=float(lpp.mean()), loss_median=float(np.median(lpp)), num_term=num.tolist(), den_term=den.tolist(),
                       worst_point=held[k], worst_event=topev[k], worst_z=zmin[k], worst_term=top[k],
                       loss_mean_without_worst_event=float(lwo.mean()), loss_per_point_without_worst_event=lwo.tolist(),
                       second_worst_term=float(sorted(top)[-2]), second_worst_point=held[int(np.argsort(top)[-2])],
                       points_with_a_term_above_100=[held[i] for i in range(len(held)) if top[i] > 100])
        print(f'{TAG} {nm:8s}: mean {lpp.mean():.4g}, median {np.median(lpp):.3f}; most extreme event {topev[k]} of run {held[k]} '
              f'(log ratio {zmin[k]:.2f}, term {top[k]:.4g}); without it: mean {lwo.mean():.3f}; next most extreme term {sorted(top)[-2]:.4g} '
              f'(run {held[int(np.argsort(top)[-2])]}); numerator / denominator mean without it {num_wo.mean():.3f} / {den.mean():.3f}', flush=True)
    la = np.array(res['average']['loss_per_point_without_worst_event']); lf = np.array(res['fit']['loss_per_point_without_worst_event'])
    res['fit_lower_points_without_worst'] = int((lf < la).sum())
    out[TAG] = res
json.dump(out, open(f'{N}/out/diag_num.json', 'w'), indent=1)
