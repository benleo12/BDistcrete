"""Collect the fresh-only strict test: old against new, result by result, macro by macro, and the K scan.

Three versions of every strict number:
  pub    the published result (RUN/output/<name>.json): pooled 400k events (9.1 percent of the reported half are
         events of the stop half that chose the checkpoint), at the temperature of the paper's run
  k1     the same events at T = 1: pub when its temperature is 1, else lmx_runs/kappa1 (RUN/output/kappa1/<name>.json)
  fresh  T = 1 on the four additional runs only (RUN/output/oos/<name>.json): no event that entered selection
fresh - k1 is the effect of the reused selection events alone; fresh - pub adds dropping kappa.

Macro level: three symlink farms of RUN/output (oos/farm_{pub,k1,fresh}/output) with the strict results (and,
for fresh, the four coverage files of cov_oos.sbatch) swapped in, each run through phase2tools/make_numbers.py
(NUMBERS_TEST=1, SUFFIX=_lin; output via /tmp, copied to oos/numbers_test_<tag>.tex) and kscan_collect.py (cwd = the farm; its rank_scan_final.json is written into the
farm, never through a link). Prints every macro that changes and writes oos/COLLECT.md and oos/collect.json.
    python3 collect_oos.py   (on the login node: JSON only, plus make_numbers, a few seconds)
"""
import glob, json, os, re, subprocess, sys
RUN = '/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code'
OOS = '/mnt/beegfs/bassi/reweighting/lmx_runs/oos'
PY = '/mnt/beegfs/bassi/reweighting/env/torch/bin/python'
COV = ['MIXGEOV3S9', 'MIXGEOV3S9s1', 'MIXGEOV3S9s2', 'MIXGEOV3M8S9']


def load(p):
    d = json.load(open(p))
    return d if 'master' in d else list(d.values())[0]


names = [re.search(r'OUT=output/(\S+)\.json', l).group(1)
         for t in ('fac', 'cat') for l in open(f'{OOS}/scripts/lines_{t}.txt') if l.strip() and not l.startswith('#')]
rows, missing = [], []
for n in names:
    pub = load(f'{RUN}/output/{n}.json')
    k1p = f'{RUN}/output/kappa1/{n}.json'
    k1 = pub if abs(float(pub['temperature']) - 1) < 1e-12 else (load(k1p) if os.path.exists(k1p) else None)
    fp = f'{RUN}/output/oos/{n}.json'
    fr = load(fp) if os.path.exists(fp) else None
    if fr is None:
        missing.append(n)
    rows.append(dict(name=n, T_pub=float(pub['temperature']), pub=pub['master'], k1=k1['master'] if k1 else None,
                     fresh=fr['master'] if fr else None,
                     n_held_events=sorted(set(fr.get('n_held_events', {}).values())) if fr else None,
                     per_obs_k1=k1.get('per_obs') if k1 else None, per_obs_fresh=fr.get('per_obs') if fr else None))
bad = [r['name'] for r in rows if r['n_held_events'] not in (None, [320000])]
assert not bad, f'fresh results not on 320k-event held-out runs: {bad}'


def f3(x):
    return f'{x:.3f}' if isinstance(x, (int, float)) else '  -  '


out = ['# Fresh-only strict test: old against new', '',
       f'{len(rows) - len(missing)} of {len(rows)} fresh results present' + (f'; missing: {missing}' if missing else ''), '',
       '| result | T pub | pub | k1 (T=1) | fresh (T=1) | fresh - k1 |', '|---|---|---|---|---|---|']
for r in rows:
    d = r['fresh'] - r['k1'] if r['fresh'] is not None and r['k1'] is not None else None
    out.append(f"| {r['name']} | {r['T_pub']:.3f} | {f3(r['pub'])} | {f3(r['k1'])} | {f3(r['fresh'])} | "
               f"{(f'{d:+.3f}' if d is not None else '-')} |")
dd = [r['fresh'] - r['k1'] for r in rows if r['fresh'] is not None and r['k1'] is not None]
if dd:
    out += ['', f'fresh - k1 over {len(dd)} results: mean {sum(dd) / len(dd):+.4f}, min {min(dd):+.3f}, max {max(dd):+.3f}, '
                f'positive in {sum(x > 0 for x in dd)}']

# coverage
out += ['', '## Coverage of the learning band (wifi_coverage summary), production against fresh-only', '']
for t in COV:
    a, b = f'{RUN}/output/wifi_coverage_{t}.json', f'{RUN}/output/oos/wifi_coverage_{t}.json'
    sa = json.load(open(a)).get('summary') if os.path.exists(a) else None
    sb = json.load(open(b)).get('summary') if os.path.exists(b) else None
    out.append(f'- {t}: production {json.dumps(sa)[:400]}')
    out.append(f'  fresh {json.dumps(sb)[:400] if sb else "(missing)"}')


# farms
def farm(tag, swap):
    d = f'{OOS}/farm_{tag}/output'
    os.makedirs(d, exist_ok=True)
    for e in os.listdir(d):
        p = f'{d}/{e}'
        if os.path.islink(p):
            os.remove(p)
    skip = {'oos', 'kappa1', 'rank_scan_final.json'}
    for e in os.listdir(f'{RUN}/output'):
        if e.startswith('.') or e in skip:
            continue
        os.symlink(f'{RUN}/output/{e}', f'{d}/{e}')
    for e, src in swap.items():
        if os.path.lexists(f'{d}/{e}'):
            os.remove(f'{d}/{e}')
        os.symlink(src, f'{d}/{e}')
    return d


swaps = {'pub': {}, 'k1': {}, 'fresh': {}}
for r in rows:
    n = r['name']
    if os.path.exists(f'{RUN}/output/kappa1/{n}.json'):
        swaps['k1'][f'{n}.json'] = f'{RUN}/output/kappa1/{n}.json'
    if r['fresh'] is not None:
        swaps['fresh'][f'{n}.json'] = f'{RUN}/output/oos/{n}.json'
for t in COV:
    if os.path.exists(f'{RUN}/output/oos/wifi_coverage_{t}.json'):
        swaps['fresh'][f'wifi_coverage_{t}.json'] = f'{RUN}/output/oos/wifi_coverage_{t}.json'
macros, kscan = {}, {}
for tag, sw in swaps.items():
    d = farm(tag, sw)
    # make_numbers writes no NUMBERS_TEST output under lmx_runs (its guard E10): it writes to a scratch folder
    # outside, and the macros are copied into oos/numbers_test_<tag>.tex (labelled test output)
    od = f'/tmp/{os.environ.get("USER", "u")}_lmx_oos_numbers/{tag}'
    os.makedirs(od, exist_ok=True)
    env = dict(os.environ, SUFFIX='_lin', INDIR=d, OUTDIR=od, NUMBERS_TEST='1')
    env.pop('LMX_CHECK', None)
    p = subprocess.run([PY, '-B', f'{RUN}/phase2tools/make_numbers.py'], cwd=RUN, env=env, capture_output=True, text=True)
    if p.returncode:
        print(f'make_numbers failed for {tag}:\n{p.stderr[-2000:]}'); sys.exit(1)
    tex = open(f'{od}/numbers_lin.tex').read()
    open(f'{OOS}/numbers_test_{tag}.tex', 'w').write(tex)
    macros[tag] = dict(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}', tex))
    rs = f'{os.path.dirname(d)}/output/rank_scan_final.json'
    assert not os.path.islink(rs)
    p = subprocess.run([PY, '-B', f'{RUN}/kscan_collect.py'], cwd=os.path.dirname(d), env=env, capture_output=True, text=True)
    if p.returncode:
        print(f'kscan_collect failed for {tag}:\n{p.stderr[-2000:]}'); sys.exit(1)
    kscan[tag] = json.load(open(rs))
out += ['', '## Macros that change (numbers_lin.tex of each farm, NUMBERS_TEST=1)', '',
        '| macro | pub | k1 | fresh |', '|---|---|---|---|']
for k in sorted(set(macros['pub']) | set(macros['fresh'])):
    v = [macros[t].get(k) for t in ('pub', 'k1', 'fresh')]
    if len(set(v)) > 1:
        out.append(f'| {k} | {v[0]} | {v[1]} | {v[2]} |')
out += ['', '## K scan (rank_scan_final.json of each farm): see oos/farm_*/output/rank_scan_final.json; '
            'figs_r8.py kscan with cwd = oos/farm_fresh redraws Fig. 6 from it']
open(f'{OOS}/COLLECT.md', 'w').write('\n'.join(out) + '\n')
json.dump(dict(rows=rows, macros=macros, kscan=kscan), open(f'{OOS}/collect.json', 'w'), indent=1)
print('\n'.join(out))
