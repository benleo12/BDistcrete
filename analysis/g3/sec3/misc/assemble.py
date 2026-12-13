#!/usr/bin/env python3
"""g3sec3/misc (fork D): results.json from the pieces (tables.json, resp_p.json, resp_fit3.json, central_nch.json,
tune_ranges.json, means_noise.json): {"macros": {name: {"value", "source", "g2"}}, "notes": ...}.
    python assemble.py"""
import json, math
import numpy as np
M = '/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/misc'
T = json.load(open(f'{M}/tables.json')); RP = json.load(open(f'{M}/resp_p.json'))
RF = json.load(open(f'{M}/resp_fit3.json')); CN = json.load(open(f'{M}/central_nch.json'))
TU = json.load(open(f'{M}/tune_ranges.json')); MN = json.load(open(f'{M}/means_noise.json'))
OBS6 = ['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy', 'nbaryon', 'strange']
NAME = dict(zip(OBS6, ['Thrust', 'Mult', 'Btot', 'RhoH', 'Nb', 'Strange']))
mac = {}


def put(name, value, source, g2=None):
    mac[name] = dict(value=value, source=source, **({} if g2 is None else dict(g2=g2)))


def sig(v, n=2):
    e = int(math.floor(math.log10(abs(v)))); return f'{round(v, n - 1 - e):.{max(n - 1 - e, 0)}f}'


S_TAB = 'g3sec3/misc/tables.json (tables.py: strict fresh-only, T = 1, widths / B, mean and sd over seeds 0-2)'
g3, ps = T['g3'], T['stage_p']
# ---- Table accuracy
put('AccPFacStrict', f"{ps['master']:.3f}", S_TAB + ', PS9s0-2 (data_p_f320_nb)')
put('AccPFacStrictSd', f"{ps['master_sd']:.3f}", S_TAB)
put('AccPUniStrict', f"{ps['uniform']:.1f}", S_TAB)
put('AccThreeMixFacStrict', f"{g3['master']:.3f}", S_TAB + ', G3X9s0-2 (data_g3_f320_nb); = numbers_g3.tex', g2='AccDenseMixFacStrict 1.096')
put('AccThreeMixFacStrictSd', f"{g3['master_sd']:.3f}", S_TAB, g2='0.019')
put('AccThreeMixUniStrict', f"{g3['uniform']:.1f}", S_TAB, g2='10.8')
af = T['acc_final']
# Stages A-E enter through their rounded macros (Stage D's 1.035 is 1.0353 unrounded, published min 1.04), so the range
# is the published one unless Stage P or the G = 3 mixture lies outside it
new = [(af['models'][m]['fac'], af['models'][m]['uni']) for m in ('P', 'ThreeMix')]
pubr = af['published']
assert all(pubr['FacStrictMin'] <= f <= pubr['FacStrictMax'] and pubr['UniStrictMin'] <= u <= pubr['UniStrictMax'] for f, u in new), new
for k in ('FacStrictMin', 'FacStrictMax'):
    put(f'AccFinal{k}', f"{pubr[k]:.2f}", 'unchanged: Stage P (1.075) and the G = 3 mixture (1.120) lie inside the published '
        'range of Stages A-E and the G = 2 mixture, whose ends are Stages D and B', g2=pubr[k])
for k in ('UniStrictMin', 'UniStrictMax'):
    put(f'AccFinal{k}', f"{pubr[k]:.1f}", 'unchanged: Stage P (10.9) and the G = 3 mixture (11.5) lie inside the published '
        'range, whose ends are Stages A and E', g2=pubr[k])
# ---- Table perobs
for o in OBS6:
    put(f'ObsDensePythia{NAME[o]}Strict', f"{ps['per_obs'][o]:.2f}", S_TAB + ' per observable, Stage P')
    put(f'ObsThreeMix{NAME[o]}Strict', f"{g3['per_obs'][o]:.2f}", S_TAB + ' per observable, G = 3 mixture',
        g2=f'ObsDenseMix{NAME[o]}Strict')
for g in ('Sherpa', 'Herwig', 'Pythia'):
    put(f'ThreeMix{g}PointsStrict', f"{g3['per_gen'][g]:.2f}", S_TAB + ' per generator (= numbers_g3.tex)')
# ---- Sec. ladder sentences
bary = RF['baryon_largest_slope']
put('BaryonShiftErrors', str(int(round(max(v[1] for v in bary.values()), -1))),
    'resp_fit3.json: largest |linear slope over the half-range| of the mean baryon count, in per-run (80k) errors: '
    + ', '.join(f'{g} {a} {s:.1f}' for g, (a, s) in bary.items()), g2='80 (S BARYON_FRACTION 79.1, H PwtDIquark 81.6)')
rat = RF['shower_ratio_mean']
put('HerwigShowerShiftRatio', f"{rat['H']:.0f}", 'resp_fit3.json: shower-coupling slope on 1-T, B_T, rho_H relative to Sherpa: '
    + json.dumps({g: {o: round(x, 2) for o, x in v.items()} for g, v in RF['shower_ratio_to_sherpa'].items()}), g2='2')
put('PythiaShowerShiftRatio', f"{rat['P']:.1f}", 'resp_fit3.json, as HerwigShowerShiftRatio for Pythia (mean over the three shapes)')
# ---- closure width in percent (stats [37])
pb = T['perbin']
her = [r['delta_pct'] for k, v in pb.items() if k.startswith('G3X9') and k.endswith('Herwig')
       for o, r in v['obs'].items() if o in ('1_minus_thrust', 'B_total', 'rho_heavy')]
mh = [x['raw'] for k in ('G3X9s0', 'G3X9s1', 'G3X9s2') for o, x in MN[k]['herwig'].items() if o != 'nbaryon']
put('WidthBinPercent', f"{np.mean(her):.0f}", f'tables.json perbin: G = 3 mixture at its Herwig points (widths 1.16-1.24), '
    f'25-bin shapes {min(her):.2f}-{max(her):.2f} percent per bin', g2='1 (0.85-1.13)')
put('WidthMeanPercentMin', f"{min(mh):.1f}", f'means_noise.json: rms relative error of the means at the Herwig points, shapes '
    f'and n_ch, raw {min(mh):.2f}-{max(mh):.2f} percent', g2='0.3')
put('WidthMeanPercentMax', f"{max(mh):.1f}", 'means_noise.json, as above', g2='0.5')
# ---- truncation
tp = RP['truncation']
g2 = dict(events=57600000, over_100=26232)          # maxent_code/output/truncation_fraction.json, mixture (720 runs)
mixfrac = (g2['over_100'] + tp['over_100'])/(g2['events'] + tp['events'])
fr_all = {'Stage A': 0.0004471518987341772, 'Stage B': 0.0003747596153846154, 'Stage C': 0.0003786660777385159,
          'Stage P (360 runs)': tp['fraction'], 'three-generator mixture (1080 runs)': mixfrac}
put('TruncMaxPercent', sig(100*max(fr_all.values())), 'resp_p.json truncation (Pythia 360 runs, input count = photon-free '
    f'mult_total + beam photons) and truncation_fraction.json: ' + ', '.join(f'{k} {100*v:.4f}%' for k, v in fr_all.items()),
    g2='0.046')
put('TruncMinPercent', sig(100*min(fr_all.values())), 'as TruncMaxPercent', g2='0.037')
c3, c2 = CN['g3'], CN['g2_check']
put('TruncNchFortySixEstPercent', f"{100*c3['nch_bins']['46+']['rel_est']:.1f}",
    'central_nch.json: fraction with n_ch >= 46 at the G = 3 default point, dropped particles charged as the ten softest stored',
    g2=f"{100*c2['nch_bins']['46+']['rel_est']:.1f} (paper: about one percent)")
put('TruncNchFortySixBoundPercent', f"{100*c3['nch_bins']['46+']['rel_bound']:.0f}",
    'central_nch.json: same, every dropped particle charged', g2=f"{100*c2['nch_bins']['46+']['rel_bound']:.0f} (paper: about fifteen percent)")
put('TruncNchMeanBoundPercent', f"{100*c3['nch']['rel_shift_bound']:.3f}", 'central_nch.json: mean n_ch, all dropped charged',
    g2=f"{100*c2['nch']['rel_shift_bound']:.3f} (paper: less than 0.02 percent)")
# ---- reference passes, rank counts
passes = {'G = 3 mixture (648000 steps, 1724760 events)': 648000*1024/1724760,
          'G = 2 mixture (324000, 1149840)': 324000*1024/1149840,
          'wide scan (18000, 63000)': 18000*1024/63000, 'toy (28000, 100000)': 28000*1024/100000,
          'Stage D (324000, 4224000)': 324000*1024/4224000, 'Stage E (324000, 4416000)': 324000*1024/4416000,
          'Stage P (324000, 4320000)': 324000*1024/4320000}
put('RefPassesThreeMix', f"{648000*1024/1724760:.0f}", '1024 reference events per step and member (r2_ladder.py): '
    + ', '.join(f'{k} {v:.0f}' for k, v in passes.items()))
put('RefPassesWide', f"{18000*1024/63000:.0f}", 'as RefPassesThreeMix')
put('RankKTwoThree', '135', '3 K_2, K_2 = 1 + d + d(d+1)/2 = 45 at d = 8', g2='2K_2 = 90')
put('RankLeadThree', '27', '3(d + 1) at d = 8, within K = 48', g2='2(d + 1) = 18')
notes = dict(
    selection='Repeating the checkpoint choice with the expected no-difference width (1.0144 for G3X9, 1.0130 for PS9) '
              'as target leaves every choice unchanged (G3X9s0-2: 600k, 612k, 642k; PS9s0-2: 306k, 282k, 312k): '
              + json.dumps({k: v['changes'] for k, v in T['selection_null'].items()}),
    largest_observable=T['largest_obs'],
    stages='Stage P: Pythia, d = 8, shower coupling and cutoff, six string parameters, 360 training runs, 24 held-out points. '
           'Mixture: all three generators, d = 26, those of Stages D, E and P and two fractions, 1080 training runs, 72 held-out '
           'points (+ 72 independent points once fork C has the 24 Pythia ones).',
    baryon_range=f"baryon-count widths of the larger models: D 1.18, E 1.26 (numbers.tex), P {ps['per_obs']['nbaryon']:.2f}, "
                 f"G = 3 mixture {g3['per_obs']['nbaryon']:.2f}: range {ps['per_obs']['nbaryon']:.2f} to {g3['per_obs']['nbaryon']:.2f}",
    tune_ranges={a: dict(range=v['tune_range'], ratio_lep=v['ratio_lep'], ratio_all=v['ratio_all']) for a, v in TU.items()},
    central_nch=dict(g3=dict(nch=c3['nch'], b46=c3['nch_bins']['46+'], trunc_w=c3['truncated_weighted_fraction']),
                     g2_check=dict(nch=c2['nch'], b46=c2['nch_bins']['46+'])),
    pythia_curvature={o: dict(nl_frac=v['nl_frac'], top=sorted(v['curv_share'].items(), key=lambda t: -t[1])[:2])
                      for o, v in RF['per_generator']['P']['obs'].items()},
)
json.dump(dict(macros=mac, notes=notes), open(f'{M}/results.json', 'w'), indent=1)
for k, v in mac.items():
    print(f"{k:32s} {v['value']:>8s}   g2: {v.get('g2', '')}")
print(json.dumps(notes, indent=1)[:4000])
