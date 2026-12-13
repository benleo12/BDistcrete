#!/usr/bin/env python3
"""g3sec3/dctr: every number of the fork in one file, results.json = {"macros": {name: {"value", "source", "g2"}},
"notes", "tables"}, re-run as results come in (missing inputs are listed in notes, never guessed).

Closure (conventions of pythia/app/g3_closure.py, Table tab:accuracy): strict test on the fresh-only events
(data_g3_f320_nb, data_p_f320_nb), std on data_g3_nb / data_p_nb, T = 1, every width x sqrt((B-1)/B), B = nbins_used,
master = mean over points of the mean over observables, mean and sample sd over the three seeds; uniform weights =
mean over observables of width_uniform x the same factor; generator of a point from the last two coordinates.
  mixture: labelled DCTR G3CAT9s0-2, late fusion G3LATE9s0-2 (work/output), factorized G3X9s0-2 (pythia/run/output)
  Stage P: DCTR PCAT9s0-2 (work/output), factorized PS9s0-2 (pythia/run/output)
Check: the same code on G3X9 must give pythia/app/inputs/g3_closure.json.
Training cost (ARCH_TIME=1 lines of the job logs, as lmx_runs/arch/RESULTS.md): median over the timed checkpoint
segments of the time per member step and of one closure check (stop eval) of a saved network.
Cost per point: bench/bench_final_{cpu_4,cuda_12}_lin.json (bench_cost_g3.py), macros as make_numbers.py.
    python3 summarize.py  -> results.json (and a printed table)"""
import glob, json, math, os, re
import numpy as np

L = '/mnt/beegfs/bassi/reweighting/lmx_runs'
D = f'{L}/g3sec3/dctr'; W = f'{D}/work/output'; PR = f'{L}/pythia/run/output'
SEEDS = (0, 1, 2)
NDRAW_TWO, NDRAW_G3 = 2000, 6000          # \EnvNdrawTwo (numbers.tex) and \EnvNdraw (numbers_g3.tex)
COST_STEPS = 6000
notes, macros, tables = [], {}, {}

# two-generator counterparts: Reweighting-generator-parameters origin/main 85a6cbe (numbers.tex, review_numbers.tex)
G2 = dict(AccMixCatStrict=1.261, AccMixCatStrictSd=0.012, AccMixCatStd=1.083, AccMixCatStdSd=0.002,
          AccMixFacStrict=1.096, AccMixFacStrictSd=0.019, AccMixFacStd=1.029, AccMixFacStdSd=0.012,
          AccMixUniStrict=10.8, AccMixUniStd=5.9, MixFacSherpaPointsStrict=1.03, MixFacHerwigPointsStrict=1.16,
          MixFacSherpaPointsStd=1.02, MixFacHerwigPointsStd=1.04,
          CostWFacCpu='0.064\\,s', CostWCatCpuMin='7', CostWCatGpu='1.9\\,s', CostFacCpu='0.11\\,s',
          CostRestCpu='0.4\\,s', CostLateCpu='18\\,s', CostCatCpuMin='23', CostFacGpu='4.7\\,ms',
          CostLateGpu='0.087\\,s', CostCatGpu='5.7\\,s', CostFitFacHours='0.87', CostFitLateDays='1.3',
          CostFitFacMin='52', CostFitCatDays='97', CostVarFacSec='127', CostVarLateHours='5.3', CostVarCatDays='9.4',
          CostOneTimeCpu='205\\,s', CostOneTimeGpu='0.93\\,s', CostSpeedupCpu='6\\times10^{3}',
          CostSpeedupGpu='7\\times10^{2}', CostTrainStep='4\\,ms', CostTrainStepLabel='6\\,ms', CostStopFac='7\\,s',
          CostStopSep='100\\,s', CostTrainStepSep='3.5\\,ms (review_numbers.tex comment)',
          CostStopLabel='194\\,s (review_numbers.tex comment)', CostNref='1.15\\times10^{6}',
          RefPerRunMix='1597')


def put(name, value, source):
    macros[name] = dict(value=value, source=source)
    if name in G2:
        macros[name]['g2'] = G2[name]


def sig(v, n=2):
    """make_numbers.py sig() with the linear run's carry (9.95 is 10, not 10.0)"""
    if v == 0 or not np.isfinite(v):
        return '0'
    e = int(np.floor(np.log10(abs(v))))
    if abs(float(f'{v:.{max(n - 1 - e, 0)}f}')) >= 10**(e + 1):
        e += 1
    return f'{v:.{max(n - 1 - e, 0)}f}'


def times10(v):
    e = int(np.floor(np.log10(v))); m = round(v/10**e)
    if m >= 10:
        m, e = 1, e + 1
    return f'{m}\\times10^{{{e}}}'


# ---- closure -------------------------------------------------------------------------------------
def load(p):
    d = json.load(open(p))
    return d if 'master' in d else list(d.values())[0]


def gen_of(key):
    t = [float(x) for x in key.strip('()').split(',')]
    if len(t) == 26:
        return {(0.0, 0.0): 'Sherpa', (1.0, 0.0): 'Herwig', (0.0, 1.0): 'Pythia'}[(t[-2], t[-1])]
    if len(t) == 8:
        return 'Pythia'
    return 'Herwig' if t[-1] == 1.0 else 'Sherpa'


def one(p):
    d = load(p)
    B = d['nbins_used']; f = {o: math.sqrt((B[o] - 1)/B[o]) for o in B}
    pp = {k: {o: v*f[o] for o, v in po.items()} for k, po in d['per_point'].items()}
    raw = float(np.mean([np.mean(list(po.values())) for po in d['per_point'].values()]))
    assert abs(raw - d['master']) < 1e-9, (p, raw, d['master'])
    assert float(d.get('temperature', 1.0)) == 1.0, (p, d.get('temperature'))
    by = {}
    for k, po in pp.items():
        by.setdefault(gen_of(k), []).append(float(np.mean(list(po.values()))))
    by_obs = {}
    for k, po in pp.items():
        for o, v in po.items():
            by_obs.setdefault(gen_of(k), {}).setdefault(o, []).append(v)
    return dict(file=p, master=float(np.mean([np.mean(list(po.values())) for po in pp.values()])),
                uniform=float(np.mean([d['width_uniform'][o]*f[o] for o in d['width_uniform']])),
                per_gen={g: float(np.mean(v)) for g, v in by.items()}, n_points={g: len(v) for g, v in by.items()},
                per_obs={o: d['per_obs'][o]*f[o] for o in d['per_obs']},
                per_gen_obs={g: {o: float(np.mean(v)) for o, v in x.items()} for g, x in by_obs.items()},
                data=d.get('data'), best_step=d.get('best_step'), N_ref=d.get('N_ref'), scored_from=d.get('scored_from'))


def summary(files):
    have = [p for p in files if os.path.exists(p)]
    miss = [p for p in files if not os.path.exists(p)]
    if miss:
        notes.append('missing: ' + ', '.join(os.path.relpath(p, L) for p in miss))
    if not have:
        return None
    r = [one(p) for p in have]; m = [x['master'] for x in r]
    gens = sorted({g for x in r for g in x['per_gen']}, key=['Sherpa', 'Herwig', 'Pythia'].index)
    return dict(n=len(r), per_training=r, master=float(np.mean(m)),
                master_sd=float(np.std(m, ddof=1)) if len(m) > 1 else float('nan'),
                uniform=float(np.mean([x['uniform'] for x in r])),
                per_gen={g: float(np.mean([x['per_gen'][g] for x in r])) for g in gens},
                per_gen_sd={g: float(np.std([x['per_gen'][g] for x in r], ddof=1)) if len(r) > 1 else float('nan')
                            for g in gens},
                n_points=r[0]['n_points'],
                per_obs={o: float(np.mean([x['per_obs'][o] for x in r])) for o in r[0]['per_obs']},
                per_gen_obs={g: {o: float(np.mean([x['per_gen_obs'][g][o] for x in r])) for o in r[0]['per_obs']}
                             for g in gens})


SETS = {  # macro stem: files per test
    'MixCat': lambda t: [f'{W}/score_G3CAT9s{k}_{t}.json' for k in SEEDS],
    'MixLate': lambda t: [f'{W}/score_G3LATE9s{k}_{t}.json' for k in SEEDS],
    'MixFac': lambda t: [f'{PR}/score_G3X9s{k}_{t}.json' for k in SEEDS],
    'DensePythiaCat': lambda t: [f'{W}/score_PCAT9s{k}_{t}.json' for k in SEEDS],   # Stage P, DCTR (PCAT9)
    'DensePythiaCatRef': lambda t: [f'{W}/score_PCATR9s0_{t}.json'],   # the same with 1597 reference events per run
    'PFac': lambda t: [f'{PR}/score_PS9s{k}_{t}.json' for k in SEEDS],
}
TESTS = {'Strict': 'strict', 'Std': 'std', 'Indep': 'indep'}
for stem, files in SETS.items():
    for T, t in TESTS.items():
        s = summary(files(t)) if (t != 'indep' or any(os.path.exists(p) for p in files(t))) else None
        if s is None:
            continue
        tables[f'{stem}{T}'] = s
        nexp = len(files(t))
        part = f'PARTIAL: {s["n"]} of {nexp} seeds; ' if s['n'] < nexp else ''
        src = part + f'{s["n"]} trainings: ' + ', '.join(os.path.relpath(x['file'], L) for x in s['per_training'])
        mk = [f'Acc{stem}{T}', f'Acc{stem}{T}N']
        put(f'Acc{stem}{T}', f"{s['master']:.3f}", src)
        if s['n'] > 1:
            put(f'Acc{stem}{T}Sd', f"{s['master_sd']:.3f}", src); mk.append(f'Acc{stem}{T}Sd')
        put(f'Acc{stem}{T}N', s['n'], src)
        if stem in ('MixFac', 'PFac'):
            put(f'Acc{stem[:-3]}Uni{T}', f"{s['uniform']:.1f}", src + ' (uniform weights)'); mk.append(f'Acc{stem[:-3]}Uni{T}')
        if stem.startswith('Mix'):
            for g, v in s['per_gen'].items():
                put(f'{stem}{g}Points{T}', f'{v:.2f}', src + f' ({s["n_points"][g]} {g} points; sd over seeds '
                    f'{s["per_gen_sd"][g]:.3f})'); mk.append(f'{stem}{g}Points{T}')
        if part:
            for m_ in mk:
                macros[m_]['partial'] = part.rstrip('; ')
            notes.append(f'{stem}{T}: {part.rstrip("; ")}')
# the check against g3_closure.json
try:
    gc = json.load(open(f'{L}/pythia/app/inputs/g3_closure.json'))
    for k, key in (('MixFacStrict', 'g3'), ('PFacStrict', 'stage_p')):
        if k in tables and gc.get(key):
            ok = abs(tables[k]['master'] - gc[key]['master']) < 1e-9
            notes.append(f'check {k}: {tables[k]["master"]:.6f} against g3_closure.json {gc[key]["master"]:.6f} '
                         + ('EQUAL' if ok else 'DIFFER'))
except FileNotFoundError:
    notes.append('pythia/app/inputs/g3_closure.json missing: no check of the summary code')
# the two-generator late fusion on the paper's fresh-only test (lmx_runs/arch, LATE324s0-2 f320), same code
s2 = summary([f'{L}/arch/work/output/arch_LATE324s{k}_f320.json' for k in SEEDS])
if s2:
    tables['G2MixLateStrict'] = s2
    G2['AccMixLateStrict'] = f"{s2['master']:.3f}"; G2['AccMixLateStrictSd'] = f"{s2['master_sd']:.3f}"
    for g, v in s2['per_gen'].items():
        G2[f'MixLate{g}PointsStrict'] = f'{v:.2f}'
    for k in ('AccMixLateStrict', 'AccMixLateStrictSd'):
        if k in macros:
            macros[k]['g2'] = G2[k]
    notes.append('g2 of AccMixLateStrict: lmx_runs/arch/work/output/arch_LATE324s0-2_f320.json (324k steps, the '
                 'two-generator late fusion of Sec. 3.7) through the same code')
# reference events per training run
for stem in ('MixCatStrict', 'MixFacStrict', 'DensePythiaCatStrict', 'DensePythiaCatRefStrict', 'PFacStrict'):
    if stem in tables:
        nref = {x['N_ref'] for x in tables[stem]['per_training']}
        tables[stem]['N_ref'] = sorted(nref)
if 'MixCatStrict' in tables:
    put('RefPerRunMix', '1597', f'DM_REF_TOTAL 1725000 over 1080 training runs = {1725000/1080:.1f}; N_ref of the '
        f'scores {tables["MixCatStrict"]["N_ref"]}')

# ---- training cost from the job logs -------------------------------------------------------------
STEP_RE = re.compile(r'time at step (\d+): (\d+) steps x (\d+) members ([\d.]+) s \(([\d.]+) ms per member step\), '
                     r'revive check ([\d.]+) s, stop eval ([\d.]+) s')
STAGE_RE = re.compile(r'time: ([\d.]+) s from start to the first training segment')


def timing(name):
    """median ms per member step and stop eval over the checkpoint segments of training NAME (all its logs)"""
    seg, stage, logs = [], [], []
    for p in sorted(glob.glob(f'{D}/logs/lmx_g3_dctr*.out')):
        txt = open(p, errors='replace').read()
        if not re.search(rf'=== G3DCTR {name} mode', txt):
            continue
        part = txt.split(f'=== G3DCTR {name} mode', 1)[1].split('=== score', 1)[0]
        logs.append(os.path.basename(p))
        seg += [(int(m[0]), float(m[4]), float(m[6])) for m in STEP_RE.findall(part)]
        stage += [float(x) for x in STAGE_RE.findall(part)]
    if not seg:
        return None
    seg = sorted(set(seg))
    # a segment resumed after all its member steps were done logs 0 ms per member step (no step timed): left out
    ms = [s[1] for s in seg if s[1] > 0]; st = [s[2] for s in seg if s[2] > 0]
    return dict(logs=logs, segments=len(seg), ms_per_member_step=float(np.median(ms)) if ms else None,
                stop_eval_s=float(np.median(st)) if st else None, staging_s=stage)


tt = {n: timing(n) for n in ('G3FACT', 'G3CAT9s0', 'G3CAT9s1', 'G3CAT9s2', 'G3LATE9s0', 'G3LATE9s1', 'G3LATE9s2',
                             'PCAT9s0', 'PCAT9s1', 'PCAT9s2')}
tables['training_cost'] = {k: v for k, v in tt.items() if v}
def tmed(prefix, key):
    who = [k for k, x in tt.items() if x and k.startswith(prefix) and x[key] is not None]
    return (float(np.median([tt[k][key] for k in who])), who) if who else (None, [])
# CostTrainStep (coordinator, Dec 11): the common time per member step of the factorized network and of DCTR at
# three generators, one figure ("about 4 ms"); each one is also given (CostTrainStepFac, CostTrainStepLabel)
_tf, _wf = tmed('G3FACT', 'ms_per_member_step'); _tc, _wc = tmed('G3CAT', 'ms_per_member_step')
if _tf is not None and _tc is not None:
    put('CostTrainStep', sig((_tf + _tc)/2, 1) + '\\,ms',
        f'common time per member step of factorized ({", ".join(_wf)}: {_tf:.3g} ms) and labelled DCTR '
        f'({", ".join(_wc)}: {_tc:.3g} ms), medians over checkpoint segments of the ARCH_TIME lines')
for mac, prefix, key, fmt in (('CostTrainStepFac', 'G3FACT', 'ms_per_member_step', 'ms'),
                              ('CostTrainStepLabel', 'G3CAT', 'ms_per_member_step', 'ms'),
                              ('CostTrainStepLate', 'G3LATE', 'ms_per_member_step', 'ms'),
                              ('CostTrainStepP', 'PCAT', 'ms_per_member_step', 'ms'),
                              ('CostStopFac', 'G3FACT', 'stop_eval_s', 's'),
                              ('CostStopSep', 'G3CAT', 'stop_eval_s', 's'),
                              ('CostStopLate', 'G3LATE', 'stop_eval_s', 's'),
                              ('CostStopP', 'PCAT', 'stop_eval_s', 's')):
    v, who = tmed(prefix, key)
    if v is not None:
        put(mac, sig(v, 2) + f'\\,{fmt}',
            f'median over checkpoint segments, ARCH_TIME lines of {", ".join(who)}: {v:.4g} {fmt}')
notes.append('CostStopSep is the closure check of DCTR at three generators (G3CAT; the labelled network skips the '
             'generators of zero share, so it costs what separate networks cost); the paper: "instead of \\CostStopSep '
             'for DCTR". Its g2 value (100 s) was the separate networks at two generators')

# ---- cost per point (bench_cost_g3.py) -------------------------------------------------------------
fc, fg = f'{D}/bench/bench_final_cpu_4_lin.json', f'{D}/bench/bench_final_cuda_12_lin.json'
bc = json.load(open(fc)) if os.path.exists(fc) else None
bg = json.load(open(fg)) if os.path.exists(fg) else None
for f, b in ((fc, bc), (fg, bg)):
    if b is None:
        notes.append(f'missing: {os.path.relpath(f, L)}')
    else:
        assert b.get('mix') == 'linear' and b.get('generators') == 3, f
src_c = f'g3sec3/dctr/bench/bench_final_cpu_4_lin.json ({bc.get("cpu")}, {bc.get("host")})' if bc else None
src_g = f'g3sec3/dctr/bench/bench_final_cuda_12_lin.json ({bg.get("gpu")}, {bg.get("host")})' if bg else None
if bc:
    nc, ac, rest = bc['n_network_step_seconds'], bc['a_weights_seconds'], bc.get('b_tilt_and_chi2_seconds')
    put('CostNref', f'{bc["n_events"]/1e6:.2f}\\times10^{{6}}', src_c + f': {bc["n_events"]} events, '
        f'{bc["n_particles"]} particles')
    put('CostWFacCpu', sig(ac['factorized']) + '\\,s', src_c)
    put('CostFacCpu', sig(nc['factorized']) + '\\,s', src_c)
    put('CostLateCpu', sig(nc['late']) + '\\,s', src_c)
    put('CostWLateCpu', sig(ac['late']) + '\\,s', src_c)
    if rest is not None:
        put('CostRestCpu', sig(rest, 1) + '\\,s', src_c + ' (b_tilt_and_chi2_seconds)')
    if 'one_time_seconds' in bc:
        put('CostOneTimeCpu', f'{bc["one_time_seconds"]["factorized"]:.0f}\\,s', src_c)
    for k, mac in (('concatenation', 'Cat'), ('separate', 'Sep')):
        if k in ac:
            put(f'CostW{mac}CpuMin', f'{ac[k]/60:.0f}', src_c + f' ({ac[k]:.1f} s)')
        if k in nc:
            put(f'Cost{mac}CpuMin', f'{nc[k]/60:.0f}', src_c + f' ({nc[k]:.1f} s)')
    if 'concatenation' in ac:
        put('CostSpeedupCpu', times10(ac['concatenation']/ac['factorized']),
            src_c + f': {ac["concatenation"]:.1f} s / {ac["factorized"]:.4g} s = {ac["concatenation"]/ac["factorized"]:.0f}')
    if rest is not None and 'concatenation' in nc:
        fh = {k: COST_STEPS*(v + rest)/3600 for k, v in nc.items()}
        put('CostFitFacHours', sig(fh['factorized']), src_c + ' (not used by the paper)')
        put('CostFitFacMin', f'{60*fh["factorized"]:.0f}', src_c + ' (not used by the paper)')
        put('CostFitLateDays', sig(fh['late']/24), src_c + ' (not used by the paper)')
        put('CostFitCatDays', f'{fh["concatenation"]/24:.0f}', src_c + ' (not used by the paper)')
    # the paper's sentence counts \EnvNdraw draws (6000 at three generators; coordinator, Dec 11): one set, no duplicates
    nv = NDRAW_G3
    s_ = src_c + f': {nv} draws (\\EnvNdraw) x weights per point'
    put('CostVarFacSec', f'{nv*ac["factorized"]:.0f}', s_)
    put('CostVarLateHours', f'{nv*ac["late"]/3600:.1f}', s_)
    if 'concatenation' in ac:
        put('CostVarCatDays', f'{nv*ac["concatenation"]/86400:.1f}', s_)
    notes.append(f'CostVar*: {NDRAW_G3} draws, \\EnvNdraw of numbers_g3 (their g2 values were for the two-generator '
                 f'{NDRAW_TWO} draws, \\EnvNdrawTwo)')
if bg:
    ng, ag = bg['n_network_step_seconds'], bg['a_weights_seconds']
    put('CostFacGpu', sig(1e3*ng['factorized']) + '\\,ms', src_g)
    put('CostLateGpu', sig(ng['late']) + '\\,s', src_g)
    put('CostWFacGpu', sig(1e3*ag['factorized']) + '\\,ms', src_g)
    put('CostWLateGpu', sig(ag['late']) + '\\,s', src_g)
    if 'one_time_seconds' in bg:
        put('CostOneTimeGpu', sig(bg['one_time_seconds']['factorized']) + '\\,s', src_g)
    for k, mac in (('concatenation', 'Cat'), ('separate', 'Sep')):
        if k in ng:
            put(f'Cost{mac}Gpu', sig(ng[k]) + '\\,s', src_g)
        if k in ag:
            put(f'CostW{mac}Gpu', sig(ag[k]) + '\\,s', src_g)
    if 'concatenation' in ag:
        put('CostSpeedupGpu', times10(ag['concatenation']/ag['factorized']),
            src_g + f': {ag["concatenation"]:.3g} s / {1e3*ag["factorized"]:.3g} ms = {ag["concatenation"]/ag["factorized"]:.0f}')
    notes.append(f'gradient check on the GPU: {"OK" if bg.get("gradcheck_ok") else "NOT OK"} '
                 + json.dumps({k: round(v['rel_diff'], 8) for k, v in bg.get('gradcheck', {}).items()}))
fctl = f'{D}/bench/control_g2_cpu_4_lin.json'
if os.path.exists(fctl):
    ct = json.load(open(fctl)); tables['control_g2_cpu'] = {k: ct.get(k) for k in ('cpu', 'host', 'a_weights_seconds',
                                                                                  'n_network_step_seconds', 'b_tilt_and_chi2_seconds')}
    notes.append('the CPU benchmark ran on another CPU than the two-generator run; the two-generator benchmark was '
                 'repeated on the same node: tables.control_g2_cpu')

out = dict(macros=macros, notes=notes, tables=tables,
           doc=__doc__.split('\n')[0], g2_source='Reweighting-generator-parameters origin/main 85a6cbe numbers.tex, '
           'review_numbers.tex; lmx_runs/arch for late fusion')
json.dump(out, open(f'{D}/results.json', 'w'), indent=1)
w = max(len(k) for k in macros) if macros else 10
for k, v in macros.items():
    print(f'{k:{w}s} {str(v["value"]):>22s}   g2 {str(v.get("g2", "")):>18s}   {v.get("partial", "")}')
for n_ in notes:
    print('NOTE', n_)
# per-generator table of the mixture (strict and std): mean over seeds and sd over seeds of the per-point widths
for T in ('Strict', 'Std'):
    for stem in ('MixFac', 'MixCat', 'MixLate'):
        s = tables.get(f'{stem}{T}')
        if s:
            print(f'PERGEN {stem}{T} (n={s["n"]}): ' + ', '.join(
                f'{g} {s["per_gen"][g]:.3f}' + (f' ± {s["per_gen_sd"][g]:.3f}' if s['n'] > 1 else '') for g in s['per_gen'])
                + f'; all {s["master"]:.3f}' + (f' ± {s["master_sd"]:.3f}' if s['n'] > 1 else ''))
