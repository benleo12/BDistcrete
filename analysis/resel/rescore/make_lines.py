"""Scoring lines for the RESEL networks whose photon-free checkpoint choice differs from the published one.

    python3 make_lines.py            (in resel/rescore; reads ../specs.txt and ../work/output/check_*.json)

A network needs scoring when its check_<OUT>.json says it is not bit for bit the published network. For each such
network, every scoring line of the published network that feeds the paper's farm is copied with MODEL pointed at the
retrained network (resel/work/output/models) and, for a standard test, TRAINED at its own training record:
  std     symmetry/rerun/specs/std_{fac,cat}.txt     standard test, production data
  strict  oos/scripts/lines_{fac,cat}.txt            fresh-only strict test (k1..k4)
  fresh   fresh/tasks/lines_{fac,cat}.txt            the 48 independent points, standard then strict
Lines are matched on the published model's file name (OLDM of specs.txt); the Orig sets (not quoted) and the controls of fresh/ are skipped.
Every scoring is at calibration constant 1 (score_resel.sh), so TMODE is dropped.
Writes lines_fac.txt and lines_cat.txt, '<group> <kind> <line>', one group per network (one array element of
array_rescore.sbatch; factorized on preq, DCTR on h200preq), and pending.txt, the networks that have no check yet. A network with no line at all stops the script."""
import glob, json, os, re, sys

RS = '/mnt/beegfs/bassi/reweighting/lmx_runs/resel'
L = '/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code'
R = os.path.dirname(L)
SRC = [('std', f'{L}/symmetry/rerun/specs/std_{{}}.txt'), ('strict', f'{R}/oos/scripts/lines_{{}}.txt'),
       ('fresh', f'{R}/fresh/tasks/lines_{{}}.txt')]


def kv(line):
    return dict(x.split('=', 1) for x in line.split())


def lines_of(path):
    return [l.strip() for l in open(path) if l.strip() and not l.lstrip().startswith('#')]


specs = [kv(l) for l in lines_of(f'{RS}/specs.txt')]
out, pending, stop = {'fac': [], 'cat': []}, [], []
g = {'fac': 0, 'cat': 0}
for s in specs:
    ck = f'{RS}/work/output/check_{s["OUT"]}.json'
    if not os.path.exists(ck):
        pending.append(s['OUT']); continue
    c = json.load(open(ck))
    if c.get('bitwise_equal') is True:
        continue
    net = 'cat' if s['OLDM'].endswith('_concat.pt') else 'fac'
    newm = os.path.join(RS, 'work', c['new_model'])
    rec = f'{RS}/work/output/{s["OUT"]}.json'
    assert os.path.exists(newm) and os.path.exists(rec), (newm, rec)
    mine = []
    for kind, pat in SRC:
        for l in lines_of(pat.format(net)):
            d = kv(l)
            if os.path.basename(d['MODEL']) != s['OLDM'] or 'orig' in d['OUT'] or 'control_' in d['OUT']:
                continue
            d.pop('TMODE', None)
            d['MODEL'] = newm
            if kind == 'std':
                d['TRAINED'] = rec
            else:
                d.pop('TRAINED', None)
            mine.append(f'{kind} ' + ' '.join(f'{k}={v}' for k, v in d.items()))
    if not any(m.startswith('std ') for m in mine) and s['OUT'].startswith('stage_mixture_'):
        # the factorized mixtures: the paper's standard test is the training's own record (make_numbers ALIAS), so
        # the production scoring has no line; score it here like the others, at calibration constant 1
        mine.insert(0, f'std OUT=output/{s["OUT"]}.json STAGE=MIX NET={net} SEED={s["SEED"]} K={s["K"]} '
                       f'MODEL={newm} DATA=data_stagePURE17_v3 TRAINED={rec}')
    if not any(m.startswith('std ') for m in mine):
        stop.append(f'{s["OUT"]}: no standard line')
    if not mine:
        stop.append(f'{s["OUT"]}: no line at all'); continue
    for m in mine:
        out[net].append(f'{g[net]} {m}')
    g[net] += 1
if stop:
    sys.exit('STOP\n' + '\n'.join(stop))
for net in out:
    open(f'lines_{net}.txt', 'w').write(''.join(l + '\n' for l in out[net]))
open('pending.txt', 'w').write('\n'.join(pending) + ('\n' if pending else ''))
print(f'networks to score: {g}; lines -> lines_fac.txt, lines_cat.txt; {len(pending)} networks without a check yet -> pending.txt')
for l in out['fac'] + out['cat']:
    print('  ' + re.sub(r' (DATA|MODEL|TRAINED|E_CSV|F_CSV)=\S+', lambda m: f' {m.group(1)}=…' + m.group(0)[-28:], l)[:230])
