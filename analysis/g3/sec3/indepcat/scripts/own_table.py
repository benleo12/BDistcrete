"""Table of the own-sample test: own/net*.json -> own_table.txt."""
import glob, json, sys
import numpy as np
IC = '/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepcat'; N = [json.load(open(p)) for p in sorted(glob.glob(IC + '/own/net*.json'))]; GEN = ('sherpa', 'herwig', 'pythia'); OBS = list(N[0]['res'][N[0]['tgt']['sherpa'][0]]['combined']['width'])
print(len(N), 'networks; sources', N[0]['src'], 'controls', [(round(d['control_width'], 4), d['control_emb']) for d in N])
def row(lab, src, pts):
    pts = [n for n in pts if src in N[0]['res'][n]]
    f = lambda d, k: np.array([np.mean(list(d['res'][n][src][k].values())) for n in pts]); w = [f(d, 'width').mean() for d in N]; ne = np.array([[d['res'][n][src]['neff']/d['res'][n][src]['n'] for n in pts] for d in N]).mean(0)
    dm = np.array([[[abs(d['res'][n][src]['dmean_width'][o]) for o in OBS] for n in pts] for d in N]).mean((0, 1))*100; du = np.array([[abs(N[0]['res'][n][src]['dmean_uniform'][o]) for o in OBS] for n in pts]).mean(0)*100
    per = np.array([[[d['res'][n][src]['width'][o] for o in OBS] for n in pts] for d in N]).mean((0, 1)); worst = np.array([f(d, 'width') for d in N]).mean(0)
    print(f'{lab:26s} {src:13s} n={len(pts):2d} width {np.mean(w):6.3f} ± {np.std(w, ddof=1) if len(w) > 1 else 0:.3f} (largest point {worst.max():6.2f}) uniform {f(N[0], "uniform").mean():6.2f}  Neff/N mean {ne.mean():.3f} min {ne.min():.4f} | per obs ' + ' '.join(f'{x:.2f}' for x in per) + ' | mean off by % ' + ' '.join(f'{x:.2f}' for x in dm) + ' (unweighted ' + ' '.join(f'{x:.1f}' for x in du) + ')')
print('observables', OBS)
for g in GEN:
    for s in ('own_' + g, 'combined_4e5', 'combined'): row(f'{g}, 14 points', s, N[0]['tgt'][g])
    print()
print('near-default points of the other generators')
for g0 in GEN:
    for g in GEN:
        if g != g0: row(f'{g0} -> {g}', 'own_' + g0, [N[0]['src'][g]])
for g in GEN:
    for s in ('combined_4e5', 'combined'): row(f'combined -> {g}', s, [N[0]['src'][g]])
print('\nthe 14 points of the other generators')
for g0 in GEN:
    for g in GEN:
        if g != g0: row(f'{g0} -> {g}, 14 points', 'own_' + g0, N[0]['tgt'][g])
