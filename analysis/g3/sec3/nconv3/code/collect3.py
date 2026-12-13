#!/usr/bin/env python3
"""NCONV3 collect: validation, Tab. wifi, the fit variants, the joint covariance, the band against the number of
members, the eight-member ensemble and the coverage at the independent points; writes out/SUMMARY.md,
out/summary.json and results.json (paper macros, G = 3 values, with their sources).
    cd /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3 && python code/collect3.py"""
import os, json, glob, re
import numpy as np
N = '/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3'
APP = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/output'
R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(f'{N}/out/an/*.json'))}
FR = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(f'{N}/out/fresh/*.json'))}
ST = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(f'{N}/out/strict/*.json'))}
OBS = ['thrust', 'B_total', 'rho_heavy', 'nch', 'nbaryon']; GEN = ['sherpa', 'herwig', 'pythia']
ORD = ['One', 'Two', 'Three']
L = []; S = {}; MAC = {}
def p(s=''): L.append(s)
def macro(name, value, source): MAC[name] = dict(value=value, source=source)
def rng_(v, d): return f'{min(v):.{d}f}-{max(v):.{d}f}'

# ---- 1. validation -------------------------------------------------------------------------------
p('# NCONV3 summary'); p()
p('## 1. Validation: N04_X0-2 against the published G3X9s0-2 WiFi files'); p()
p('| ensemble | max abs w diff | closure avg (pub / here) | closure fit (pub / here) | max abs diff of point z_with (5 obs x 72) | max rel diff learn |')
p('|---|---|---|---|---|---|')
val = {}
for t in range(3):
    r = R.get(f'N04_X{t}')
    if r is None:
        p(f'| G3X9s{t} | (not run yet) | | | | |'); continue
    pf = json.load(open(f'{APP}/wifi_G3X9s{t}_fit.json')); pc = json.load(open(f'{APP}/wifi_coverage_G3X9s{t}.json'))
    dw = float(np.max(np.abs(np.array(r['w']) - np.array(pf['w']))))
    pp = {int(q['rid']): q for q in pc['points']}
    dz = max(abs(q['average'][k]['z_with'] - pp[q['rid']][k]['z_with']) for q in r['points'] for k in OBS)
    dl = max(abs(q['average'][k]['learn']/pp[q['rid']][k]['learn'] - 1) for q in r['points'] for k in OBS)
    val[t] = dict(dw=dw, dz=dz, dlearn=dl, closure_pub=pf['closure']['published']['master'], closure_here=r['closure']['average']['master'],
                  closure_fit_pub=pf['closure']['wifi']['master'], closure_fit_here=r['closure']['fit']['master'])
    p(f'| G3X9s{t} | {dw:.1e} | {val[t]["closure_pub"]:.4f} / {val[t]["closure_here"]:.4f} | {val[t]["closure_fit_pub"]:.4f} / {val[t]["closure_fit_here"]:.4f} | {dz:.1e} | {dl:.1e} |')
S['validation'] = val; p()

# ---- 2. Tab. wifi ---------------------------------------------------------------------------------
p('## 2. Tab. wifi: held-out loss (wifi_G3X9s*_diag.json) and closure width divided by B (N04_X*)'); p()
p('| ensemble | loss avg: mean / median / mean without the worst point | loss fit: mean / median / mean without the worst point | worst point (avg, fit) | closure avg B-1 / B | closure fit B-1 / B |')
p('|---|---|---|---|---|---|')
tw = {}
for t in range(3):
    dg = json.load(open(f'{APP}/wifi_G3X9s{t}_diag.json')); r = R.get(f'N04_X{t}')
    hrid = sorted(int(x) for x in dg['published']['closure_per_run'])
    la, lf = np.array(dg['published']['held_loss_per_run']), np.array(dg['wifi']['held_loss_per_run'])
    ia, i_f = int(np.argmax(la)), int(np.argmax(lf))
    row = dict(loss_mean=float(la.mean()), loss_median=float(np.median(la)), loss_mean_wo=float(np.delete(la, ia).mean()),
               loss_fit_mean=float(lf.mean()), loss_fit_median=float(np.median(lf)), loss_fit_mean_wo=float(np.delete(lf, i_f).mean()),
               n_fit_lower=int((lf < la).sum()), worst_avg=(ia, float(la[ia])), worst_fit=(i_f, float(lf[i_f])),
               closure_avg=dg['published']['closure'], closure_fit=dg['wifi']['closure'])
    if r:
        row.update(closure_avg_B=r['closure']['average']['master_B'], closure_fit_B=r['closure']['fit']['master_B'],
                   nbins=r['closure']['average']['nbins_used'], nbins_fit=r['closure']['fit']['nbins_used'])
    tw[t] = row
    p(f'| G3X9s{t} | {row["loss_mean"]:.3f} / {row["loss_median"]:.3f} / {row["loss_mean_wo"]:.3f} | {row["loss_fit_mean"]:.4g} / {row["loss_fit_median"]:.3f} / {row["loss_fit_mean_wo"]:.4g} | '
      f'{la[ia]:.4g}, {lf[i_f]:.4g} | {row["closure_avg"]:.4f} / {row.get("closure_avg_B", float("nan")):.4f} | {row["closure_fit"]:.4f} / {row.get("closure_fit_B", float("nan")):.4f} |')
S['tab_wifi'] = tw; p()
# Tab. wifi at G = 3 (coordinator, Dec 10): the MEDIAN over the 72 points of the held-out loss, event 71328 of run 40410
# included (the mean is dominated by it; nconv3/REPORT.md), and the number of points where the fit lowers the loss
for t in range(3):
    row = tw[t]; src = f'pythia/app/output/wifi_G3X9s{t}_diag.json: median over the 72 held-out points of the per-point loss (all events included)'
    macro(f'WifiLossMean{ORD[t]}', f'{row["loss_median"]:.3f}', src + ', ensemble average')
    macro(f'WifiLossFit{ORD[t]}', f'{row["loss_fit_median"]:.3f}', src + ', fitted combination')
    macro(f'WifiFitLowerPoints{ORD[t]}', str(row['n_fit_lower']), f'pythia/app/output/wifi_G3X9s{t}_diag.json: points of 72 where the fit loss is below the ensemble-average loss (all events included)')
    if 'closure_avg_B' in row:
        s2 = f'nconv3/out/an/N04_X{t}.json closure master_B (= wifi_G3X9s{t}_diag closure with each width divided by B)'
        macro(f'WifiWidthMean{ORD[t]}', f'{row["closure_avg_B"]:.2f}', s2); macro(f'WifiWidthFit{ORD[t]}', f'{row["closure_fit_B"]:.2f}', s2)

fa = f'{N}/out/diag_ablate.json'
if os.path.exists(fa):
    ev = json.load(open(fa))['event']
    S['outlier'] = dict(rid=ev['rid'], event=ev['event'], z=ev['z'], members=ev['members'])
    macro('WifiOutlierLogRatio', f'{abs(round(ev["z"])):d}',
          f'nconv3/out/diag_ablate.json: ensemble log ratio of event {ev["event"]} of the Pythia held-out run {ev["rid"]}, {ev["z"]:.3f} (G3X9s0; -19.0 and -21.1 in the other two ensembles); quoted with a minus sign in the text')

# ---- 3. fit variants --------------------------------------------------------------------------------
p('## 3. Fit variants (own-generator pairing, cross entropy); closures divided by B'); p()
p('| set | loss | pairing | closure avg | closure fit | closure fit, own ref | closure avg, own ref | cov. avg pred + band (rms z with, mean of 5; S/H/P) | cov. fit pred + band | Newton it |')
p('|---|---|---|---|---|---|---|---|---|---|')
var = {}
for base in ('N04_X0', 'N04_X1', 'N04_X2', 'N16_all', 'N32_all'):
    for suf in ('', '_own', '_bce', '_own_bce'):
        r = R.get(base + suf)
        if r is None:
            continue
        c = r['closure']; cv = r['coverage']
        mz = lambda nm: ' / '.join(f'{np.mean([cv[nm][g][k]["rms_z_with"] for k in OBS]):.2f}' for g in GEN if cv[nm][g])
        var[base + suf] = dict(closure_avg=c['average']['master_B'], closure_fit=c['fit']['master_B'],
                               closure_fit_ownref=c.get('fit_ownref', {}).get('master_B'), closure_avg_ownref=c.get('average_ownref', {}).get('master_B'),
                               cov_avg_with={g: float(np.mean([cv['average'][g][k]['rms_z_with'] for k in OBS])) for g in GEN},
                               cov_avg_without={g: float(np.mean([cv['average'][g][k]['rms_z_without'] for k in OBS])) for g in GEN},
                               band_pct={k: 100*cv['average']['all'][k]['rms_rel_band'] for k in OBS},
                               learn_over_stat={k: cv['average']['all'][k]['median_learn_over_stat'] for k in OBS})
        f_ = lambda v: f'{v:.3f}' if v is not None else '-'
        p(f'| {base} | {r["loss"]} | {r["pair"]} | {f_(var[base + suf]["closure_avg"])} | {f_(var[base + suf]["closure_fit"])} | {f_(var[base + suf]["closure_fit_ownref"])} | '
          f'{f_(var[base + suf]["closure_avg_ownref"])} | {mz("average")} | {mz("fit")} | {r["newton_iterations"]} |')
S['variants'] = var; p()
own = [var[f'N04_X{t}_own'][k] for t in range(3) if f'N04_X{t}_own' in var for k in ('closure_fit', 'closure_fit_ownref')]
if len(own) == 6:
    macro('WifiOwnGenMin', f'{min(own):.1f}', 'nconv3/out/an/N04_X{0,1,2}_own.json: closure (divided by B) of the fit with own-generator pairing, on the whole and on the own-generator reference')
    macro('WifiOwnGenMax', f'{max(own):.1f}', 'as WifiOwnGenMin')

# ---- 4. joint covariance --------------------------------------------------------------------------
p('## 4. The covariance between the two contributions of one event'); p()
jo = {}
for t in range(3):
    f = f'{N}/out/joint/wifi_G3X9s{t}_cov.json'
    if os.path.exists(f):
        d = json.load(open(f)); jo[f'G3X9s{t}'] = dict(gen_eig=[d['gen_eig']['joint']['min'], d['gen_eig']['joint']['max']],
                                                        band_ratio=[np.sqrt(d['gen_eig']['joint']['min']), np.sqrt(d['gen_eig']['joint']['max'])],
                                                        C_pub_vs_stored=d['C_pub_vs_stored_rel'])
for nm, r in R.items():
    if r.get('joint_gen_eig') and 'min' in r['joint_gen_eig'] and r['loss'] == 'mlc' and r['pair'] == 'all':
        ratios = [x for k in OBS for x in r['coverage']['average']['all'][k]['joint_band_ratio']]
        jo[nm] = dict(gen_eig=[r['joint_gen_eig']['min'], r['joint_gen_eig']['max']], coverage_band_ratio=[min(ratios), max(ratios)])
for nm, d in jo.items():
    p(f'- {nm}: generalized eigenvalues of C_joint against C {d["gen_eig"][0]:.4f} to {d["gen_eig"][1]:.4f}'
      + (f' (any band changes by a factor {d["band_ratio"][0]:.4f} to {d["band_ratio"][1]:.4f})' if 'band_ratio' in d else '')
      + (f'; coverage bands at the 72 points: {d["coverage_band_ratio"][0]:.4f} to {d["coverage_band_ratio"][1]:.4f}' if 'coverage_band_ratio' in d else ''))
S['joint'] = jo; p()

# ---- 5. band against the number of members --------------------------------------------------------
p('## 5. Learning band against the number of members (ensemble-average prediction, mlc fit, all pairings, 72 strict points)'); p()
byN = {}
for nm, r in R.items():
    m = re.match(r'N(\d\d)_', nm)
    if m and r['loss'] == 'mlc' and r['pair'] == 'all' and not r.get('test'):
        byN.setdefault(int(m.group(1)), []).append(nm)
p('| N | subsets | closure avg (B) | ' + ' | '.join(f'rms z with: {k}' for k in OBS) + ' | ' + ' | '.join(f'band %: {k}' for k in OBS) + ' | rms z with, S / H / P (mean of 5) | rms z without (mean of 5) |')
p('|---|---|---|' + '---|'*(2*len(OBS) + 2))
fm = lambda v: f'{np.mean(v):.2f} [{min(v):.2f}-{max(v):.2f}]' if len(v) > 1 else f'{v[0]:.2f}'
rowsN = {}
for n in sorted(byN):
    rs = [R[x] for x in sorted(byN[n])]
    cl = [x['closure']['average']['master_B'] for x in rs]
    z = {k: [x['coverage']['average']['all'][k]['rms_z_with'] for x in rs] for k in OBS}
    bd = {k: [100*x['coverage']['average']['all'][k]['rms_rel_band'] for x in rs] for k in OBS}
    zg = {g: [np.mean([x['coverage']['average'][g][k]['rms_z_with'] for k in OBS]) for x in rs] for g in GEN}
    zw = [np.mean([x['coverage']['average']['all'][k]['rms_z_without'] for k in OBS]) for x in rs]
    rowsN[n] = dict(subsets=sorted(byN[n]), closure=cl, rms_z_with=z, band_pct=bd, rms_z_with_gen=zg, rms_z_without=zw)
    p(f'| {n} | {len(rs)} | {fm(cl)} | ' + ' | '.join(fm(z[k]) for k in OBS) + ' | ' + ' | '.join(fm(bd[k]) for k in OBS)
      + ' | ' + ' / '.join(f'{np.mean(zg[g]):.2f}' for g in GEN) + f' | {fm(zw)} |')
S['by_N'] = rowsN; p()
p('## 5b. Band against the actual error and the member spread (rms over the 72 points, percent of the truth)'); p()
p('error = rms (pred - truth)/truth of the N-member average, mean over subsets; learning error = sqrt(error^2 - mean (stat_pred^2 +')
p('stat_truth^2)/truth^2); spread = sd of the N-member average across disjoint subsets; band = WiFi band. Per observable: error / learning error / spread / band.'); p()
DISJ = {4: [['N04_X0', 'N04_X1', 'N04_X2', 'N04_M8x']], 8: [['N08_X0M8x', 'N08_X1X2'], ['N08_mixA', 'N08_mixB'], ['N08_T3', 'N08_T4']],
        16: [['N16_all', 'N16_T3T4']]}
p('| N | ' + ' | '.join(OBS) + ' |'); p('|---|' + '---|'*len(OBS))
esb = {}
for n in sorted(byN):
    names = sorted(byN[n]); pts = {x: {q['rid']: q['average'] for q in R[x]['points']} for x in names}
    rids = sorted(set.intersection(*[set(v) for v in pts.values()]))
    err2 = {k: [np.mean([((pts[x][r][k]['pred'] - pts[x][r][k]['truth'])/pts[x][r][k]['truth'])**2 for r in rids]) for x in names] for k in OBS}
    st2 = {k: [np.mean([(pts[x][r][k]['stat_pred']**2 + pts[x][r][k]['stat_truth']**2)/pts[x][r][k]['truth']**2 for r in rids]) for x in names] for k in OBS}
    err = {k: float(np.mean(np.sqrt(err2[k]))) for k in OBS}
    lerr = {k: float(np.mean(np.sqrt(np.maximum(np.array(err2[k]) - np.array(st2[k]), 0.0)))) for k in OBS}
    band = {k: float(np.mean([np.sqrt(np.mean([(pts[x][r][k]['learn']/pts[x][r][k]['truth'])**2 for r in rids])) for x in names])) for k in OBS}
    groups = DISJ.get(n) or ([names] if n in (1, 2) else [])
    sp = {}
    for k in OBS:
        vals = []
        for gl in groups:
            gl = [x for x in gl if x in pts]
            if len(gl) < 2:
                continue
            for r in rids:
                pr = [pts[x][r][k]['pred'] for x in gl]; vals.append((np.std(pr, ddof=1)/pts[gl[0]][r][k]['truth'])**2)
        sp[k] = float(np.sqrt(np.mean(vals))) if vals else float('nan')
    esb[n] = dict(error=err, learning_error=lerr, spread=sp, band=band)
    p(f'| {n} | ' + ' | '.join(f'{100*err[k]:.2f} / {100*lerr[k]:.2f} / {100*sp[k]:.2f} / {100*band[k]:.2f}' for k in OBS) + ' |')
S['error_spread_band'] = esb; p()
if 1 in rowsN and 4 in rowsN:
    b1 = rowsN[1]["band_pct"]["thrust"]; b4 = rowsN[4]["band_pct"]["thrust"]
    macro('BandThrustOne', f'{np.median(b1):.2f}', f'nconv3 out/SUMMARY.md 5: thrust band percent, median over the {len(b1)} single members (mean {np.mean(b1):.2f}, raised by two members that fail alone at the Sherpa points; all: ' + ', '.join(f'{x:.2f}' for x in b1) + ')')
    macro('BandThrustFour', f'{np.median(b4):.2f}', f'as BandThrustOne, median over the {len(b4)} four-member sets (mean {np.mean(b4):.2f}; all: ' + ', '.join(f'{x:.2f}' for x in b4) + ')')
    if 8 in rowsN:
        b8 = rowsN[8]['band_pct']['thrust']
        macro('BandThrustEight', f'{np.median(b8):.1f}', f'as BandThrustOne, median over the {len(b8)} eight-member sets (mean {np.mean(b8):.2f}; all: ' + ', '.join(f'{x:.2f}' for x in b8) + ')')
    # coordinator Dec 13: the range over N = 12-32, where the band has levelled off (N = 8 is BandThrustEight)
    bigN = sorted(n for n in rowsN if n >= 12)
    big = [np.median(rowsN[n]['band_pct']['thrust']) for n in bigN]
    if big:
        macro('BandThrustBigMin', f'{min(big):.1f}', 'as BandThrustOne, median over the sets of each N from 12 to 32, smallest; per N: ' + ', '.join(f'{n}: {b:.2f} ({len(rowsN[n]["subsets"])} sets)' for n, b in zip(bigN, big)))
        macro('BandThrustBigMax', f'{max(big):.1f}', 'as BandThrustBigMin, largest')
    le = [100*esb[n]['learning_error']['thrust'] for n in esb if n >= 4]
    macro('LearnErrThrust', f'{np.mean(le):.2f}', f'nconv3 SUMMARY 5b: learning error of thrust for N >= 4 ({", ".join(f"{x:.2f}" for x in le)} percent)')

# ---- 6. the eight-member ensemble ------------------------------------------------------------------
p('## 6. The trained eight-member ensemble against the four-member ones (72 strict points)'); p()
E8 = 'N08_M8' if 'N08_M8' in R else ('N08_X0M8x' if 'N08_X0M8x' in R else None)
if E8:
    cv = R[E8]['coverage']['average']['all']
    zwo = [cv[k]['rms_z_without'] for k in OBS]; zw = [cv[k]['rms_z_with'] for k in OBS]; er = [100*cv[k]['rms_rel_error'] for k in OBS]
    four = {k: [R[f'N04_X{t}']['coverage']['average']['all'][k]['rms_z_with'] for t in range(3) if f'N04_X{t}' in R] for k in OBS}
    fourwo = [R[f'N04_X{t}']['coverage']['average']['all'][k]['rms_z_without'] for t in range(3) if f'N04_X{t}' in R for k in OBS]
    below = all(cv[k]['rms_z_with'] < min(four[k]) for k in OBS)
    S['eight'] = dict(set=E8, z_without=zwo, z_with=zw, err_pct=er, four_with=four, four_without_range=[min(fourwo), max(fourwo)], below_every_four=below)
    p(f'{E8}: rms z without {rng_(zwo, 2)} (four members: {rng_(fourwo, 2)}), with {rng_(zw, 3)}, rms relative error {rng_(er, 2)} percent; '
      f'below every four-member ensemble for each observable: {below}')
    p('per observable, with the band: ' + ', '.join(f'{k} {cv[k]["rms_z_with"]:.3f} (four: {"/".join(f"{x:.2f}" for x in four[k])})' for k in OBS)); p()
    src = f'nconv3/out/an/{E8}.json coverage average all (the trained eight-member ensemble NCV3M8)'
    macro('CovEightZWithoutMin', f'{min(zwo):.1f}', src); macro('CovEightZWithoutMax', f'{max(zwo):.1f}', src)
    macro('CovEightZWithMin', f'{min(zw):.2f}', src); macro('CovEightZWithMax', f'{max(zw):.2f}', src)
    macro('CovEightErrMin', f'{min(er):.1f}', src); macro('CovEightErrMax', f'{max(er):.1f}', src)

# ---- 7. independent points --------------------------------------------------------------------------
p('## 7. Coverage at the 72 independent points (24 per generator, 4e5 events each)'); p()
p('rms z with the band, mean of the 5 observables, mean over the sets of each N [min-max]; strict points alongside'); p()
p('| N | sets | Sherpa | Herwig | Pythia | all, without band | strict: Sherpa | strict: Herwig | strict: Pythia | pulls beyond 2 with band |'); p('|---|---|---|---|---|---|---|---|---|---|')
fN = {}
for nm in FR:
    m = re.match(r'N(\d\d)_', nm)
    if m:
        fN.setdefault(int(m.group(1)), []).append(nm)
fo = {}
for n in sorted(fN):
    nms = sorted(fN[n])
    mz = lambda g: [np.mean([FR[x]['coverage'][g][k]['rms_z_with'] for k in OBS]) for x in nms]
    mo = lambda g: [np.mean([R[x]['coverage']['average'][g][k]['rms_z_with'] for k in OBS]) for x in nms if x in R]
    wo = [np.mean([FR[x]['coverage']['all'][k]['rms_z_without'] for k in OBS]) for x in nms]
    b2 = sum(FR[x]['coverage']['all'][k]['n_beyond2_with'] for x in nms for k in OBS)
    fo[n] = dict(sets=nms, **{g: mz(g) for g in GEN}, without=wo, beyond2=b2)
    p(f'| {n} | {len(nms)} | ' + ' | '.join(fm(mz(g)) for g in GEN) + f' | {fm(wo)} | ' + ' | '.join(fm(mo(g)) if mo(g) else '' for g in GEN) + f' | {b2} |')
S['fresh'] = fo; p()
for n, nmn in ((4, 'Four'), (8, 'Eight')):
    if n in fo:
        for g in GEN:
            macro(f'CovFresh{nmn}{g.capitalize()}', f'{np.mean(fo[n][g]):.2f}', f'nconv3 SUMMARY 7: rms z with the band at the 24 independent {g} points, mean of 5 observables, mean over the {len(fo[n]["sets"])} {n}-member sets')

# ---- fit settings -----------------------------------------------------------------------------------
sp_ = np.load('/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run/output/models/MIXG3X9s0_fitsplit.npz')
nres = sorted({len(sp_[f'fit_{int(r)}']) for r in sp_['rids']}); nruns = len(sp_['rids'])
S['fit_settings'] = dict(reserved_per_run=nres, used_per_run=4000, runs=nruns, events_each_kind=4000*nruns)
macro('FitSetReservedPerRun', f'{nres[0]}' if len(nres) == 1 else str(nres), 'MIXG3X9s{0,1,2}_fitsplit.npz (identical)')
macro('FitSetUsedPerRun', '4000', 'wifi_embed_g3.py NFIT_PER/NDEN_PER')
macro('FitSetEventsEachKind', f'{4000*nruns}', f'4000 x {nruns} training runs (G = 2: 2 880 000)')

os.makedirs(f'{N}/out', exist_ok=True)
open(f'{N}/out/SUMMARY.md', 'w').write('\n'.join(L) + '\n')
json.dump(S, open(f'{N}/out/summary.json', 'w'), indent=1, default=float)
old = json.load(open(f'{N}/results.json')) if os.path.exists(f'{N}/results.json') else {}
json.dump(dict(macros=MAC, notes=open(f'{N}/notes.txt').read() if os.path.exists(f'{N}/notes.txt') else old.get('notes', '')), open(f'{N}/results.json', 'w'), indent=1)
print('\n'.join(L)); print(json.dumps(MAC, indent=1))
