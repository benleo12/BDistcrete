#!/usr/bin/env python3
"""unseen_ref: collect out/<model>__<set>__<rid>.npz into results_uref.json and a printed table. Width convention of
Table tab:accuracy (dctr/code/summarize.py): width x sqrt((B-1)/B), B = int(mean retained bins over the points), mean
over observables, then over points; the control is compared point by point with score_<model>_strict.json."""
import glob, json, math, os, re, sys
import numpy as np
U = '/mnt/beegfs/bassi/reweighting/lmx_runs/unseen_ref'; L = '/mnt/beegfs/bassi/reweighting/lmx_runs'
meta = {}
for p in glob.glob(f'{U}/out/meta_*.json'): meta[os.path.basename(p)[5:-5]] = json.load(open(p))
GROUP = lambda n: 'P1597' if n.startswith('PCATR') else 'P12k' if n.startswith('P') else ('mixA' if 'mixA' in meta else 'mixB')
def gen(t):
    return 'Pythia' if len(t) == 8 else {(0., 0.): 'Sherpa', (1., 0.): 'Herwig', (0., 1.): 'Pythia'}[tuple(t[-2:])]
files = {}
for p in glob.glob(f'{U}/out/*__*__*.npz'):
    if '.tmp' in p: continue
    n, s, r = os.path.basename(p)[:-4].split('__'); files.setdefault((n, s), {})[int(r)] = p
def paper(d, pre=''):
    w = np.stack([x[pre + 'width'] for x in d]); B = np.array([int(np.mean([x[pre + 'nbins'][k] for x in d])) for k in range(w.shape[1])])
    return w*np.sqrt((B - 1)/B)
R = {}
for (n, s), fs in sorted(files.items()):
    m = meta[GROUP(n)]; rids = [int(r) for r in m['held'] if int(r) in fs]; nh = len(m['held'])
    d = [dict(np.load(fs[r])) for r in rids]; g = np.array([gen(m['held'][str(r)]) for r in rids])
    tg = np.array([gen(t) for t in m['train'].values()]); gens = [x for x in ('Sherpa', 'Herwig', 'Pythia') if (g == x).any()]
    out = dict(points=len(rids), of=nh, n_ref=int(d[0]['n_ref']), n_report=int(d[0]['n_report']))
    for pre in ('', 'sub_'):
        if pre + 'width' not in d[0]: continue
        w = paper(d, pre); wp = w.mean(1)
        out[pre + 'width'] = float(wp.mean()); out[pre + 'width_gen'] = {x: float(wp[g == x].mean()) for x in gens}
        out[pre + 'width_obs'] = {o: float(v) for o, v in zip(m['obs'], w.mean(0))}
        out[pre + 'width_points'] = {str(r): float(v) for r, v in zip(rids, wp)}
        out[pre + 'neff_median'] = float(np.median([x[pre + 'neff'] for x in d])); out[pre + 'neff_mean'] = float(np.mean([x[pre + 'neff'] for x in d]))
        out[pre + 'neff_gen'] = {x: float(np.mean([y[pre + 'neff'] for y, h in zip(d, g) if h == x])) for x in gens}
        out[pre + 'neff_points'] = {str(r): float(x[pre + 'neff']) for r, x in zip(rids, d)}
        out[pre + 'width_uniform'] = float(np.mean(np.stack([x[pre + 'width_uniform'] for x in d])))
    F = np.stack([x['f_run'] for x in d])                      # points x runs
    same = g[:, None] == tg[None]
    out['meanlogw_all'] = float(F.mean()); out['meanlogw_same'] = float(np.mean([F[i, same[i]].mean() for i in range(len(d))]))
    out['softplus_same'] = float(np.mean([d[i]['sp_run'][same[i]].mean() for i in range(len(d))]))
    out['sd_same'] = float(np.mean([math.sqrt(max(d[i]['f2_run'][same[i]].mean() - F[i, same[i]].mean()**2, 0)) for i in range(len(d))]))
    out['lme'] = float(np.mean([x['lme'] for x in d])); out['lme_gen'] = {x: float(np.mean([y['lme'] for y, h in zip(d, g) if h == x])) for x in gens}
    out['neff_member'] = float(np.mean([x['neff_m'].mean() for x in d]))
    out['meanlogw_member_same'] = float(np.mean([d[i]['fm_run'][:, same[i]].mean() for i in range(len(d))]))
    out['_F'] = F; out['_same'] = same; out['_g'] = g; out['_tg'] = tg; out['_d'] = d; out['_rids'] = rids
    if s == 'seen':
        for q in (f'{L}/pythia/run/output/score_{n}_strict.json', f'{L}/g3sec3/dctr/work/output/score_{n}_strict.json'):
            if os.path.exists(q):
                j = json.load(open(q)); j = j if 'master' in j else list(j.values())[0]
                B = j['nbins_used']; pw = {k: np.mean([v*math.sqrt((B[o] - 1)/B[o]) for o, v in po.items()]) for k, po in j['per_point'].items()}
                th = {str(tuple(m['held'][str(r)])): r for r in rids}
                dd = [abs(pw[k] - out['width_points'][str(th[k])]) for k in pw if k in th]
                out['paper_width'] = float(np.mean(list(pw.values()))); out['paper_points_matched'] = len(dd); out['paper_max_point_diff'] = float(max(dd)) if dd else None
    R[(n, s)] = out
print(f'{"model":10s} {"set":7s} pts   width  sub1597 | {"Sherpa":>7s}{"Herwig":>7s}{"Pythia":>7s} |   Neff     sub Neff | <f>same   <f>all   lme     sd_same | paper  maxdiff')
for (n, s), o in R.items():
    gg = ' '.join(f'{o["width_gen"].get(x, float("nan")):.3f} ' for x in ('Sherpa', 'Herwig', 'Pythia'))
    print(f'{n:10s} {s:7s} {o["points"]:2d}/{o["of"]:2d} {o["width"]:.4f} {o.get("sub_width", float("nan")):.4f} | {gg}| {o["neff_mean"]:9.0f} {o.get("sub_neff_mean", float("nan")):9.0f} | '
          f'{o["meanlogw_same"]:8.4f} {o["meanlogw_all"]:8.3f} {o["lme"]:7.4f} {o["sd_same"]:.3f} | {o.get("paper_width", float("nan")):.4f} {o.get("paper_max_point_diff") or 0:.1e}')
print('\nseen minus unseen (same points): width, mean log weight on the reference events of the target generator (error from the runs), lme, Neff ratio, member <f>')
DIFF = {}
for n in sorted({k[0] for k in R}):
    if (n, 'seen') not in R or (n, 'unseen') not in R: continue
    a, b = R[(n, 'seen')], R[(n, 'unseen')]; ra, rb = a['_rids'], b['_rids']; common = [r for r in ra if r in rb]
    ia = [ra.index(r) for r in common]; ib = [rb.index(r) for r in common]
    D = a['_F'][ia] - b['_F'][ib]; same = a['_same'][ia]; g = a['_g'][ia]; vals, errs = [], []
    for x in sorted(set(g)):
        sel = a['_tg'] == x; dj = D[g == x][:, sel].mean(0); vals.append(dj.mean()); errs.append(dj.std(ddof=1)/math.sqrt(len(dj)))
    dja = D.mean(0); dw = np.array([b['width_points'][str(r)] - a['width_points'][str(r)] for r in common])
    DIFF[n] = dict(points=len(common), dwidth_unseen_minus_seen=float(dw.mean()), dwidth_sd_points=float(dw.std(ddof=1)) if len(dw) > 1 else None,
                   points_wider_unseen=int((dw > 0).sum()),
                   dlogw_same=float(np.mean(vals)), dlogw_same_err=float(math.sqrt(np.sum(np.square(errs)))/len(errs)), dlogw_all=float(dja.mean()), dlogw_all_err=float(dja.std(ddof=1)/math.sqrt(len(dja))),
                   dlme=float(np.mean([a['_d'][i]['lme'] - b['_d'][j]['lme'] for i, j in zip(ia, ib)])),
                   neff_ratio_seen_over_unseen=float(np.mean([a['_d'][i]['neff']/a['n_ref'] / (b['_d'][j]['neff']/b['n_ref']) for i, j in zip(ia, ib)])),
                   dlogw_member_same=float(np.mean([a['_d'][i]['fm_run'][:, same[k]].mean() - b['_d'][j]['fm_run'][:, same[k]].mean() for k, (i, j) in enumerate(zip(ia, ib))])))
    x = DIFF[n]; print(f'{n:10s} {x["points"]:2d} pts  dwidth(unseen-seen) {x["dwidth_unseen_minus_seen"]:+.4f} (sd over points {x["dwidth_sd_points"] or 0:.3f}, wider at {x["points_wider_unseen"]})  '
                       f'd<f>same {x["dlogw_same"]:+.4f}({x["dlogw_same_err"]:.4f})  d<f>all {x["dlogw_all"]:+.4f}({x["dlogw_all_err"]:.4f})  dlme {x["dlme"]:+.4f}  Neff frac ratio {x["neff_ratio_seen_over_unseen"]:.4f}  member d<f> {x["dlogw_member_same"]:+.4f}')
print('\nresidual of the weighted mean, seen against unseen events: correlation over the points, per observable; and rms(unseen - seen)/rms(seen)')
for n in DIFF:
    a, b = R[(n, 'seen')], R[(n, 'unseen')]; common = [r for r in a['_rids'] if r in b['_rids']]
    if len(common) < 10: continue
    ea = np.stack([a['_d'][a['_rids'].index(r)]['wmean'] - a['_d'][a['_rids'].index(r)]['held_mean'] for r in common])
    eb = np.stack([b['_d'][b['_rids'].index(r)]['wmean'] - b['_d'][b['_rids'].index(r)]['held_mean'] for r in common])
    c = [float(np.corrcoef(ea[:, k], eb[:, k])[0, 1]) for k in range(ea.shape[1])]
    q = [float(np.sqrt(np.mean((eb - ea)[:, k]**2)/np.mean(ea[:, k]**2))) for k in range(ea.shape[1])]
    wa = np.array([a['width_points'][str(r)] for r in common]); wb = np.array([b['width_points'][str(r)] for r in common])
    DIFF[n].update(residual_corr=c, residual_rms_ratio=q, width_corr_points=float(np.corrcoef(wa, wb)[0, 1]))
    print(f'{n:10s} corr ' + ' '.join(f'{x:.2f}' for x in c) + '   rms ratio ' + ' '.join(f'{x:.2f}' for x in q) + f'   width corr over points {DIFF[n]["width_corr_points"]:.2f}')
SUBS = {}
for p in sorted(glob.glob(f'{U}/out_subs/*__*__*.npz')):
    if '.tmp' in p: continue
    z = np.load(p)
    if 'subs_width' in z.files: SUBS.setdefault('__'.join(os.path.basename(p)[:-4].split('__')[:2]), []).append((z['subs_width'], z['subs_nbins'], int(p[:-4].split('__')[-1])))
SUBR = {}; PW = {}
for k, v in SUBS.items():
    w = np.stack([x[0] for x in v]); B = np.stack([x[1] for x in v]).mean((0, 1)).astype(int); pw = (w*np.sqrt((B - 1)/B)).mean(2); m_ = pw.mean(0); PW[k] = {x[2]: pw[i] for i, x in enumerate(v)}
    SUBR[k] = dict(points=len(v), widths=m_.tolist(), mean=float(m_.mean()), sd=float(m_.std(ddof=1)))
    print(f'draws of 1597 per run  {k:20s} {len(v)} pts  ' + ' '.join(f'{x:.3f}' for x in m_) + f'  mean {m_.mean():.4f} sd {m_.std(ddof=1):.4f}')
OLD = {}
def shifts(n, seen, label, old=None):      # seen: {rid: width}; unseen draws at the same points
    pw = PW[f'{n}__unseen']; c = [r for r in pw if r in seen]; M = np.array([pw[r] - seen[r] for r in c]); d_ = M.mean(0)
    x = dict(points=len(c), seen=float(np.mean([seen[r] for r in c])), shift_per_draw=d_.tolist(), shift_mean=float(d_.mean()), shift_sd=float(d_.std(ddof=1)))
    if old: x.update(old_seen=x['seen'], old_shift_same_points=float(np.mean([old[r] - seen[r] for r in c])), old_shift_all=float(np.mean([old[r] - seen[r] for r in old])), old_points=len(old))
    print(f'{label} {n:16s} {len(c)} pts seen {x["seen"]:.4f}; unseen - seen per draw ' + ' '.join(f'{y:+.4f}' for y in d_) + f'  mean {d_.mean():+.4f} sd {d_.std(ddof=1):.4f}'
          + (f'; old test, same points {x["old_shift_same_points"]:+.4f}, all points {x["old_shift_all"]:+.4f}' if old else ''))
    return x
for n, q in (('MIXGEOV3S9', 'MIXfac0'), ('MIXP2v3fullcat0', 'MIXcat0')):      # the two-generator test of lmx_runs/arch/unseen; its first draw is the old one
    if f'{n}__unseen' not in PW: continue
    held = json.load(open(f'{U}/out_subs/meta_mix2subs.json'))['held']; byth = {str(tuple(t)): int(r) for r, t in held.items()}; r_ = {}
    for s_ in ('seen', 'unseen'):
        j = json.load(open(f'{L}/arch/unseen/results/{q}_{s_}.json')); B = j['nbins_used']
        r_[s_] = {byth[k]: float(np.mean([v*math.sqrt((B[o] - 1)/B[o]) for o, v in po.items()])) for k, po in j['per_point'].items()}
    OLD[n] = shifts(n, r_['seen'], 'two generators', r_['unseen'])
for k in list(PW):
    n = k.split('__')[0]
    if k.endswith('__unseen') and (n, 'seen') in R:
        SUBR[k]['shift'] = shifts(n, {int(a_): b_ for a_, b_ in R[(n, 'seen')].get('sub_width_points', R[(n, 'seen')]['width_points']).items()}, 'paper networks')
print('\nover seeds (mean, sd ddof=1)')
SUM = {}
for fam in ('G3X9', 'G3CAT9', 'G3LATE9', 'PS9', 'PCAT9', 'PCATR9'):
    for s in ('seen', 'unseen'):
        ks = [k for k in R if re.fullmatch(fam + r's\d', k[0]) and k[1] == s and R[k]['points'] == R[k]['of']]
        if not ks: continue
        for q in ('width', 'sub_width'):
            v = [R[k][q] for k in ks if q in R[k]]
            if v: SUM[f'{fam}_{s}_{q}'] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else None, n=len(v), values=v); print(f'{fam:8s} {s:7s} {q:10s} {np.mean(v):.4f} +- {np.std(v, ddof=1) if len(v) > 1 else float("nan"):.4f}  n={len(v)}  per obs ' + ' '.join(f'{o}:{np.mean([R[k][q + "_obs"][o] for k in ks]):.3f}' for o in R[ks[0]][q + '_obs']))
chk = {g: dict(runs=len(m['check']), unseen=sum(c['n_unseen'] for c in m['check'].values()), copies_in_train=sum(c['copies_in_train'] for c in m['check'].values()),
               copies_in_ref=sum(c['copies_in_ref'] for c in m['check'].values()), zero_shape=sum(c['zero_shape'] for c in m['check'].values())) for g, m in meta.items()}
print('\nchecks', json.dumps(chk))
json.dump(dict(per_model={f'{n}__{s}': {k: v for k, v in o.items() if not k.startswith('_')} for (n, s), o in R.items()}, difference=DIFF, over_seeds=SUM, draws_of_1597=SUBR, two_generator_test=OLD, checks=chk),
          open(f'{U}/results_uref.json', 'w'), indent=1)
