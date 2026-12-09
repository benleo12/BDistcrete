"""Collect the PYTHIA workstream into lmx_runs/pythia/RESULTS.md (and print it): job states, generation progress,
disk, validation summary, and the kappa = 1 closure widths of every training (master width = mean over held-out
points of the mean over the six observables, as r2_ladder.py), split by generator, next to the two-generator
reference networks scored on the same Sherpa/Herwig points.
    python collect_pythia.py
"""
import glob, json, os, subprocess

P = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia'
L = '/mnt/beegfs/bassi/reweighting/lmx_runs'
OUT = []


def say(s=''):
    OUT.append(s); print(s)


def gen_of(key):
    t = [float(x) for x in key.strip('()').split(',')]
    if len(t) == 26:
        return {(0.0, 0.0): 'Sherpa', (1.0, 0.0): 'Herwig', (0.0, 1.0): 'Pythia'}[(t[-2], t[-1])]
    if len(t) == 17:
        return 'Herwig' if t[-1] == 1.0 else 'Sherpa'
    return 'Pythia' if len(t) == 8 else '?'


def widths(f):
    d = json.load(open(f))
    if 'master' not in d and len(d) == 1:      # r2_ladder.py writes {stage: result}
        d = list(d.values())[0]
    pp = d.get('per_point', {})
    by = {}
    for k, po in pp.items():
        by.setdefault(gen_of(k), []).append(sum(po.values())/len(po))
    sub = {g: (sum(v)/len(v), len(v)) for g, v in by.items()}
    sh = by.get('Sherpa', []) + by.get('Herwig', [])
    if sh:
        sub['S+H'] = (sum(sh)/len(sh), len(sh))
    return d.get('master'), sub, d


def row(name, f):
    m, sub, d = widths(f)
    cells = ' | '.join(f'{sub[g][0]:.3f} ({sub[g][1]})' if g in sub else '-' for g in ('Sherpa', 'Herwig', 'Pythia', 'S+H'))
    say(f'| {name} | {m if m is None else round(m, 3)} | {cells} | {d.get("best_step", "")} |')


say('# PYTHIA workstream: collected results')
say()
try:
    q = subprocess.run(['/cm/shared/apps/slurm/current/bin/squeue', '-h', '-u', os.environ.get('USER', 'bassi'),
                        '-n', 'lmx_pythia,lmx_pythia_gen,lmx_pythia_val,lmx_pythia_build', '-o', '%i %j %T %M %R'],
                       capture_output=True, text=True, timeout=30).stdout.strip()
    say('## Jobs in the queue'); say('```'); say(q or '(none)'); say('```')
except Exception as e:
    say(f'(squeue failed: {e})')
n0 = len(glob.glob(f'{P}/data/data_p_nb/shapes_run_*.csv'))
nk = len(glob.glob(f'{P}/data/data_p_ext_nb/k*/shapes_run_*.csv'))
say(f'\n## Generation\n\n{n0}/384 runs at k=0 and {nk}/96 extension runs written (480 in all).')
try:
    du = subprocess.run(['du', '-sh', f'{P}/data', f'{P}/run/output'], capture_output=True, text=True, timeout=300).stdout
    say('\n## Disk\n```\n' + du.strip() + '\n```')
except Exception:
    pass
if os.path.exists(f'{P}/val/SUMMARY.md'):
    say('\n## Validation (val/SUMMARY.md)\n'); say(open(f'{P}/val/SUMMARY.md').read())
say('\n## Closure at kappa = 1 (width per generator, number of held-out points in brackets)\n')
say('| result | master | Sherpa | Herwig | Pythia | Sherpa+Herwig | best step |')
say('|---|---|---|---|---|---|---|')
for f in sorted(glob.glob(f'{P}/run/output/score_*.json')):
    row(os.path.basename(f)[6:-5], f)
for f in sorted(glob.glob(f'{P}/run/output/train_*.json')):
    m, sub, d = widths(f)
    say(f'| train record {os.path.basename(f)[6:-5]} (report half, chosen checkpoint) | {m if m is None else round(m, 3)} | '
        + ' | '.join(f'{sub[g][0]:.3f} ({sub[g][1]})' if g in sub else '-' for g in ('Sherpa', 'Herwig', 'Pythia', 'S+H'))
        + f' | {d.get("best_step", "")} |')
say('\n## Two-generator references on the same Sherpa/Herwig held-out points\n')
say('| result | master | Sherpa | Herwig | Pythia | Sherpa+Herwig | best step |')
say('|---|---|---|---|---|---|---|')
refs = sorted(glob.glob(f'{L}/arch/work/output/arch_FAC324s*_*.json'))
refs += sorted(f for f in glob.glob(f'{L}/maxent_code/output/oos/*.json') if 'MIX' in f and 'fac' in f and 'v3' in f)
refs += sorted(f for f in glob.glob(f'{L}/maxent_code/output/kappa1/*.json') if 'MIX' in f and 'fac' in f and 'v3' in f)
for f in refs:
    try:
        row(f.replace(L + '/', ''), f)
    except Exception as e:
        say(f'| {f} | unreadable: {e} |')
open(f'{P}/RESULTS.md', 'w').write('\n'.join(OUT) + '\n')
