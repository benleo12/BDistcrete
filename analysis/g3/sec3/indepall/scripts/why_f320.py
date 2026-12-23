#!/usr/bin/env python3
"""Why a row closes differently at the independent and at the held-out points, in Table 2's convention
(g3sec3/indepall, Dec 23). Reads the files of collect_f320.py and post_map.py, changes none of them.

Per point: the closure width averaged over the stage's observables and the three networks (runs k1..k4, T = 1, divided
by B). For every row, and for the mixture per generator:
  - independent minus held-out with the standard error of the difference over points, the difference for each network,
    and a two-sided permutation test (20000 shuffles of the labels; for the mixture within each generator);
  - the held-out points of Stages D and E split into the 8 interior ones (held_set release) and the 16 uniform ones
    (v3), the independent points against the uniform ones with the same test: both sets are uniform over the box, and
    only the held-out ones entered network selection;
  - per observable, independent minus held-out;
  - position: distance from the centre and to the nearest face in unit-box coordinates, Spearman with the width;
  - the shower coupling (first parameter), Spearman with the width, and the width above and below 0.8 of its range.
For Fig. 3's text: the mean baryon count's z at the five points nearest the centre and the seven farther out, with |z|
taken for each network and then averaged, and with the three z averaged first.
    python why_f320.py            (login node, seconds) -> why_f320.json"""
import json, re
from math import sqrt
import numpy as np
import importlib.util, io, contextlib

L = '/mnt/beegfs/bassi/reweighting/lmx_runs'; IA = f'{L}/g3sec3/indepall'
src = open(f'{IA}/scripts/collect_f320.py').read().split("out = dict(conventions=")[0]     # load, one, three, T2, ind_files
ns = {}; exec(compile(src, 'collect_f320_head', 'exec'), ns)
one, T2, DIV, ind_files, OBS6 = ns['one'], ns['T2'], ns['T2_DIVIDED'], ns['ind_files'], ns['OBS6']
rng = np.random.default_rng(20261223)
num = lambda k: tuple(round(float(x), 6) for x in re.findall(r'[-+0-9.eE]+', k))
mh = json.load(open(f'{L}/pythia/run/data_g3_f320_nb/meta.json')); mi = json.load(open(f'{IA}/run_g3/data_g3indep_f320_nb/meta.json'))
I0 = dict(sherpa=0, herwig=8, pythia=16); BOXES = dict(sherpa=mh['s_box'], herwig=mh['h_box'], pythia=mh['p_box'])
BOXABC = dict(A=[(0.110, 0.130)], B=[(0.110, 0.130), (0.05, 0.35)], C=[(0.112, 0.128), (0.30, 0.65), (0.80, 1.80)])


def width(paths, div):
    rs = [one(p, div) for p in paths]
    keys = list(rs[0]['per_point'])
    assert all(set(r['per_point']) == set(keys) for r in rs)
    obs = list(rs[0]['per_obs'])
    a = np.array([[[r['per_point'][k][o] for o in obs] for k in keys] for r in rs])      # network, point, observable
    return keys, obs, a


def perm(x, y, strata=None, n=20000):
    """two-sided permutation p of mean(x) - mean(y); strata: (labels of x, labels of y), shuffled within each"""
    v = np.concatenate([x, y]); lab = np.r_[np.ones(len(x), bool), np.zeros(len(y), bool)]
    st = np.zeros(len(v), int) if strata is None else np.concatenate(strata)
    gs = np.unique(st)

    def stat(l):
        return np.mean([v[(st == g) & l].mean() - v[(st == g) & ~l].mean() for g in gs])
    d = stat(lab); c = 0
    for _ in range(n):
        l = lab.copy()
        for g in gs:
            i = np.where(st == g)[0]; l[i] = lab[rng.permutation(i)]
        c += abs(stat(l)) >= abs(d) - 1e-12
    return float(d), (c + 1)/(n + 1)


def cmp(x, y, strata=None):
    d, p = perm(x, y, strata)
    if strata is None:
        se = sqrt(x.var(ddof=1)/len(x) + y.var(ddof=1)/len(y))
    else:
        gs = np.unique(np.concatenate(strata))
        se = sqrt(sum(x[strata[0] == g].var(ddof=1)/(strata[0] == g).sum() + y[strata[1] == g].var(ddof=1)/(strata[1] == g).sum()
                      for g in gs))/len(gs)
    return dict(new=float(x.mean()), other=float(y.mean()), diff=d, se=float(se), p=round(p, 4), n=[len(x), len(y)])


rank = lambda v: np.argsort(np.argsort(v)).astype(float)


def spear(a, b, n=20000):
    r = float(np.corrcoef(rank(a), rank(b))[0, 1]); rb = rank(b)
    c = sum(abs(np.corrcoef(rank(a), rng.permutation(rb))[0, 1]) >= abs(r) for _ in range(n))
    return dict(rho=round(r, 3), p=round((c + 1)/(n + 1), 4))


def position(u):
    return np.sqrt(((2*u - 1)**2).mean(1)), np.minimum(u, 1 - u).min(1)       # distance from centre (rms, 1 = corner), to a face


held_kind = {}
for e in mh['held']:
    i = I0[e['generator']]; held_kind[tuple(round(float(x), 6) for x in e['theta'][i:i + 8])] = e['held_set']
out = {}


def study(name, kI, aI, kH, aH, obs, box, i0=0):
    wI, wH = aI.mean((0, 2)), aH.mean((0, 2)); lo, hi = np.array(box, float).T; d = len(lo)
    uI = (np.array([num(k)[i0:i0 + d] for k in kI]) - lo)/(hi - lo); uH = (np.array([num(k)[i0:i0 + d] for k in kH]) - lo)/(hi - lo)
    assert min(uI.min(), uH.min()) > -5e-3 and max(uI.max(), uH.max()) < 1 + 5e-3, (name, uI.min(), uI.max(), uH.min(), uH.max())
    r = dict(new_vs_held=cmp(wI, wH), by_network=[float(aI[k].mean() - aH[k].mean()) for k in range(3)],
             per_obs={o: dict(new=float(aI[:, :, j].mean()), held=float(aH[:, :, j].mean())) for j, o in enumerate(obs)})
    kinds = np.array([held_kind.get(num(k)[i0:i0 + d], '') for k in kH])
    cI, fI = position(uI); cH, fH = position(uH)
    r['position'] = dict(new=dict(centre=float(cI.mean()), face=float(fI.mean())), held=dict(centre=float(cH.mean()), face=float(fH.mean())))
    if (kinds == 'release').any():
        u, n = kinds == 'v3', kinds == 'release'; assert u.sum() == 16 and n.sum() == 8
        r['new_vs_uniform_held'] = cmp(wI, wH[u]); r['uniform_held_vs_interior'] = cmp(wH[u], wH[n])
        r['uniform_held_by_network'] = [float(aH[k][u].mean()) for k in range(3)]
        r['position']['uniform_held'] = dict(centre=float(cH[u].mean()), face=float(fH[u].mean()))
        r['position']['interior'] = dict(centre=float(cH[n].mean()), face=float(fH[n].mean()))
    w, c, s = np.r_[wI, wH], np.r_[cI, cH], np.r_[uI[:, 0], uH[:, 0]]
    r['width_vs_centre_distance'] = spear(c, w); r['width_vs_shower_coupling'] = spear(s, w)
    top = s >= 0.8
    r['shower_coupling_top_fifth'] = dict(n=int(top.sum()), width=float(w[top].mean()) if top.any() else None, width_rest=float(w[~top].mean()))
    if d > 1:                                  # what is left for the label once the position is in the fit
        X = np.c_[np.ones(len(w)), c, s, s**2, np.r_[np.ones(len(wI)), np.zeros(len(wH))]]
        b, *_ = np.linalg.lstsq(X, w, rcond=None); res = w - X @ b
        cov = res @ res/(len(w) - X.shape[1])*np.linalg.inv(X.T @ X); r['label_term_in_fit'] = [float(b[-1]), float(sqrt(cov[-1, -1]))]
    o = np.argsort(-w); lab = ['new']*len(wI) + ['held ' + k for k in kinds]
    r['largest'] = [(lab[i], round(float(w[i]), 3), round(float(s[i]), 2)) for i in o[:6]]
    r['median'] = dict(new=float(np.median(wI)), held=float(np.median(wH)))
    # the hardest point of each set left out
    r['without_hardest'] = dict(new=float(np.sort(wI)[:-1].mean()), held=float(np.sort(wH)[:-1].mean()))
    out[name] = r
    return wI, wH, kinds, s


for row, code, _ in ns['ROWS']:
    kI, obs, aI = width(ind_files(code), False); kH, _, aH = width(T2[code], code in DIV)
    if code != 'MIX':
        box = BOXABC.get(code) or BOXES[dict(E='sherpa', F='herwig', P='pythia')[code]]
        study(row, kI, aI, kH, aH, obs, box)
        continue
    gI = {num(str(tuple(e['theta']))): e['generator'] for e in mi['held']}; gH = {num(str(tuple(e['theta']))): e for e in mh['held']}
    sI = np.array([gI[num(k)] for k in kI]); sH = np.array([gH[num(k)]['generator'] for k in kH])
    kd = np.array([gH[num(k)]['held_set'] for k in kH])
    for g in ('sherpa', 'herwig', 'pythia'):
        i, h = sI == g, sH == g
        study(f'Mix_{g}', [k for k, t in zip(kI, i) if t], aI[:, i], [k for k, t in zip(kH, h) if t], aH[:, h], obs, BOXES[g], I0[g])
    wI, wH = aI.mean((0, 2)), aH.mean((0, 2)); sp = kd != 'release'
    out['Mix'] = dict(new_vs_held=cmp(wI, wH, (sI, sH)), by_network=[float(aI[k].mean() - aH[k].mean()) for k in range(3)],
                      new_vs_uniform_held=cmp(wI, wH[sp], (sI, sH[sp])), interior=float(wH[~sp].mean()),
                      note='differences averaged over the three generators (equal weights), labels shuffled within a generator; '
                           'the plain mean over the 56 uniform held-out points is collect_f320.py\'s IndepSpreadMixFac')
    # how much of the gap the interior points make: held-out average with and without them, S+H and all
    out['Mix']['gap_removed_by_dropping_interior'] = float((wI.mean() - wH.mean()) - out['Mix']['new_vs_uniform_held']['diff'])
    # Herwig's coupling against 0.119, where the prior of Sec. 4 now ends
    lo, hi = BOXES['herwig'][0]
    c = np.array([num(k)[8] for k in kI]); m = (sI == 'herwig'); cH = np.array([num(k)[8] for k in kH]); mH = sH == 'herwig'
    out['Herwig_coupling_0p119'] = dict(box=[lo, hi],
        mixture=dict(new_below=[float(wI[m & (c <= .119)].mean()), int((m & (c <= .119)).sum())], new_above=[float(wI[m & (c > .119)].mean()), int((m & (c > .119)).sum())],
                     held_below=[float(wH[mH & (cH <= .119)].mean()), int((mH & (cH <= .119)).sum())], held_above=[float(wH[mH & (cH > .119)].mean()), int((mH & (cH > .119)).sum())]))

# ---- Fig. 3's text ----
NETS = ['C_P2augfullfac0', 'C_P2augfullfac1', 'C_P2augfac2']; BOX = [(0.120, 0.008), (0.475, 0.175), (1.30, 0.50)]
M = [json.load(open(f'{IA}/map/valid_map_C_f320_{n}_B.json')) for n in NETS]
ks = [k for k, r in M[0].items() if isinstance(r, dict) and r.get('kind') == 'valid']
dist = np.array([max(abs((M[0][k]['theta'][i] - BOX[i][0])/BOX[i][1]) for i in range(3)) for k in ks]); o = np.argsort(dist)
z = np.array([[m[k]['nbaryon_z'] for k in ks] for m in M]); wb = np.array([[m[k]['nbaryon'] for k in ks] for m in M])
zu = np.array([[m[k].get('nbaryon_uniform', np.nan) for k in ks] for m in M])
near, far = o[:5], o[5:]
az = np.abs(z)
out['map_baryon'] = dict(points=[int(ks[i]) for i in o], distance=[round(float(dist[i]), 2) for i in o],
    z_by_network=[[round(float(v), 2) for v in z[k][o]] for k in range(3)],
    width_by_network=[[round(float(v), 2) for v in wb[k][o]] for k in range(3)],
    abs_then_mean=dict(near=float(az[:, near].mean()), far=float(az[:, far].mean()), by_network=[[float(az[k, near].mean()), float(az[k, far].mean())] for k in range(3)],
                       over_two_near=int((az.mean(0)[near] > 2).sum()), over_two_far=int((az.mean(0)[far] > 2).sum()),
                       over_two_by_network=[[int((az[k, near] > 2).sum()), int((az[k, far] > 2).sum())] for k in range(3)]),
    mean_then_abs=dict(near=float(np.abs(z.mean(0))[near].mean()), far=float(np.abs(z.mean(0))[far].mean()),
                       over_two_near=int((np.abs(z.mean(0))[near] > 2).sum()), over_two_far=int((np.abs(z.mean(0))[far] > 2).sum())),
    abs_z_vs_distance=spear(dist, az.mean(0)), width_vs_distance=spear(dist, wb.mean(0)),
    width_near_far=[float(wb.mean(0)[near].mean()), float(wb.mean(0)[far].mean())],
    near_vs_far_abs_z=cmp(az.mean(0)[far], az.mean(0)[near]))
json.dump(out, open(f'{IA}/why_f320.json', 'w'), indent=1)
for k, r in out.items():
    print('==', k)
    for q, v in r.items():
        print('  ', q, json.dumps(v, default=float)[:900])
