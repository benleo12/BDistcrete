#!/usr/bin/env python3
"""The macros of the independent points and of Fig. 3 as an overlay on the paper's numbers (g3sec3/indepall, Dec 23).

Reads results.json (collect_f320.py), map/valid_map_C_f320.json and map/xp_null_f320.json (post_map.py), why_f320.json,
and copies of the paper's numbers.tex and numbers_g3.tex (PAPER_DIR; numbers_g3.tex is read last and wins, as in
main.tex). Writes overlay/numbers_indep.tex, one \\def per macro, to be input after numbers_g3.tex, and
overlay/macros_old_new.md. The Map block is make_numbers_g3.py's, and AccFinal*Indep* are the smallest and largest of
the seven rows, as AccFinal*Strict* are for the held-out points.
    PAPER_DIR=<dir> python make_overlay.py      (login node, seconds)"""
import json, os, re
import numpy as np

IA = '/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepall'
PD = os.environ['PAPER_DIR']; OUT = f'{IA}/overlay'; os.makedirs(OUT, exist_ok=True)
pat = re.compile(r'\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}')
old = {}
for f in ('numbers.tex', 'numbers_g3.tex'):
    for n, v in pat.findall(open(f'{PD}/{f}').read()):
        old[n] = (v, f)

R = json.load(open(f'{IA}/results.json')); assert R['all_controls_ok']
P = json.load(open(f'{IA}/map/post_map.json')); assert P['all_ok']
M = {k: v['value'] for k, v in R['macros'].items()}
rows = R['rows']
fac = [v['independent']['master'] for v in rows.values()]; uni = [v['independent']['uniform'] for v in rows.values()]
M['AccFinalFacIndepMin'], M['AccFinalFacIndepMax'] = f'{min(fac):.2f}', f'{max(fac):.2f}'
M['AccFinalUniIndepMin'], M['AccFinalUniIndepMax'] = f'{min(uni):.1f}', f'{max(uni):.1f}'
nb = {r: rows[r]['independent']['per_obs']['nbaryon'] for r in ('D', 'E', 'P', 'Mix')}
M['IndepLargeNbMin'], M['IndepLargeNbMax'] = f'{min(nb.values()):.2f}', f'{max(nb.values()):.2f}'

vm = json.load(open(f'{IA}/map/valid_map_C_f320.json'))
pts = [r for r in vm.values() if isinstance(r, dict) and r.get('kind') == 'valid']; assert len(pts) == 12
NONB = ['1_minus_thrust', 'B_total', 'rho_heavy', 'mult_total', 'x_p', 'strange', 'joint_thrust_mult']
mean = {o: float(np.mean([r[o] for r in pts])) for o in NONB + ['nbaryon']}
run = [r[o] for r in pts for o in NONB]; b = [r['nbaryon'] for r in pts]; z = np.array([r['nbaryon_absz'] for r in pts])
BOX = [(0.120, 0.008), (0.475, 0.175), (1.30, 0.50)]
order = np.argsort([max(abs((r['theta'][i] - BOX[i][0])/BOX[i][1]) for i in range(3)) for r in pts])
M.update(MapNonbMeanMin=f'{min(mean[o] for o in NONB):.2f}', MapNonbMeanMax=f'{max(mean[o] for o in NONB):.2f}',
         MapNonbRunMin=f'{min(run):.1f}', MapNonbRunMax=f'{max(run):.1f}', MapBaryonRunMin=f'{min(b):.1f}',
         MapBaryonRunMax=f'{max(b):.1f}', MapBaryonMean=f'{mean["nbaryon"]:.2f}', MapBaryonZNear=f'{z[order[:5]].mean():.1f}',
         MapBaryonZFar=f'{z[order[5:]].mean():.1f}', MapBaryonZOverTwo=str(int((z > 2).sum())),
         MapBaryonZOverTwoNear=str(int((z[order[:5]] > 2).sum())), MapBaryonZOverTwoFar=str(int((z[order[5:]] > 2).sum())))
wb = np.array(b)
M['MapBaryonWidthNear'], M['MapBaryonWidthFar'] = f'{wb[order[:5]].mean():.2f}', f'{wb[order[5:]].mean():.2f}'
M['XpNullMean'] = f"{json.load(open(f'{IA}/map/xp_null_f320.json'))['mean']:.2f}"

w = json.load(open(f'{IA}/why_f320.json'))['map_baryon']['abs_then_mean']      # a second route to the same numbers
assert f"{w['near']:.1f}" == M['MapBaryonZNear'] and f"{w['far']:.1f}" == M['MapBaryonZFar']
assert (w['over_two_near'], w['over_two_far']) == (int(M['MapBaryonZOverTwoNear']), int(M['MapBaryonZOverTwoFar']))

changed = [n for n in M if n in old and old[n][0] != M[n]]; same = [n for n in M if n in old and old[n][0] == M[n]]
new = [n for n in M if n not in old]
with open(f'{OUT}/numbers_indep.tex', 'w') as f:
    f.write("% Independent points in Table 2's convention and Fig. 3 (analysis/g3/sec3/indepall/scripts/make_overlay.py).\n"
            '% Input after numbers_g3.tex. \\IndepHeldSelPercent of numbers_g3.tex no longer applies and is not set here.\n')
    for title, ns in (('redefined', changed), ('unchanged in value, now from the new runs', same), ('new', new)):
        f.write(f'% {title}\n' + ''.join(f'\\def\\{n}{{{M[n]}}}\n' for n in ns))
L = ['| macro | old | new | set in |', '|---|---|---|---|'] + [f'| {n} | {old[n][0]} | {M[n]} | {old[n][1]} |' for n in changed]
L += ['', 'Same value: ' + (', '.join(f'{n} {M[n]}' for n in same) or 'none'), '', '| new macro | value |', '|---|---|']
L += [f'| {n} | {M[n]} |' for n in new]
L += ['', '`IndepHeldSelPercent` (9.1) has no new value: no scored event entered network selection.', '',
      'Fig. 3, means over the twelve points: ' + ', '.join(f'{o} {v:.3f}' for o, v in mean.items())]
open(f'{OUT}/macros_old_new.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
