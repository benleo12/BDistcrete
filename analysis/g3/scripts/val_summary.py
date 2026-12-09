#!/usr/bin/env python3
"""Summary of the Pythia validation (lmx_pythia): Monash at the Z pole against DELPHI and against Sherpa
and Herwig at their default tunes, all from the same per-event code (lmx_phaseA conv_process.py).
Writes markdown to stdout. Run inside the container after val.sbatch's chunks."""
import glob, json, os, sys
import numpy as np
R = '/mnt/beegfs/bassi/reweighting'; P = f'{R}/lmx_runs/pythia'; CD = f'{R}/lmx_phaseA/conventions/data'
EDGES = np.array([0, .01, .02, .03, .04, .05, .06, .07, .08, .09, .10, .12, .14, .16, .18, .20, .25, .30, .35, .40, .50])

def load(globpat):
    fs = sorted(glob.glob(globpat))
    if not fs:
        return None
    zs = [np.load(f) for f in fs]
    d = {k: np.concatenate([z[k] for z in zs]) for k in zs[0].files}
    tal = {}
    for f in fs:
        t = json.load(open(f.replace('.npz', '.json')))
        for pid, n in t.get('fs_pid', {}).items():
            tal[int(pid)] = tal.get(int(pid), 0) + n
    d['_nbar'] = sum(n for pid, n in tal.items() if 1000 <= abs(pid) < 1000000) / len(d['tau'])
    d['_files'] = len(fs)
    return d

def stats(d):
    tau = d['tau'].astype(float); n = len(tau)
    h = np.histogram(tau, EDGES)[0] / n / np.diff(EDGES)          # 1/N dN/dtau, all events
    win = (tau >= 0.05) & (tau < 1/3)
    return dict(n=n, h=h, h_err=np.sqrt(np.histogram(tau, EDGES)[0]) / n / np.diff(EDGES),
                tau=tau.mean(), bt=d['bt'].mean(), rho=d['rho'].mean(), pwin=win.mean(),
                tauwin=tau[win].mean(), nch=d['nch'].mean(), nbar=d['_nbar'], nbp=d['nbp'].mean(),
                ebp=d['ebp'].mean())

S = {}
for gen, path in (('Sherpa', 'sherpa'), ('Herwig', 'herwig')):
    for conv in 'ac':
        d = load(f'{CD}/{path}_{conv}/chunk_*.npz')
        if d is not None:
            S[(gen, conv)] = stats(d)
for conv, sset in (('a', 'pa'), ('c', 'pc')):
    d = load(f'{P}/val/{sset}/chunk_*.npz')
    if d is not None:
        S[('Pythia', conv)] = stats(d)

# DELPHI all-particle thrust d11-x01-y02 (the paper's table) from the Rivet reference
delphi = None
try:
    import yoda
    ref = yoda.read(f'{R}/lmx_runs/maxent_code/rivet_ref/DELPHI_1996_S3430090.yoda')
    key = [k for k in ref if k.endswith('d11-x01-y02')][0]
    sc = ref[key]
    pts = sorted([(p.xMin(), p.xMax(), p.y(), max(p.yErrs())) for p in sc.points()])
    delphi = dict(lo=np.array([p[0] for p in pts]), hi=np.array([p[1] for p in pts]),
                  y=np.array([p[2] for p in pts]), e=np.array([p[3] for p in pts]))
except Exception as e:
    print(f'(DELPHI reference not read: {e})', file=sys.stderr)

print('# Pythia 8.317 (Monash) validation at the Z pole\n')
print('Events: ' + ', '.join(f'{g} {c}: {v["n"]}' for (g, c), v in S.items()) + '\n')
print('Conventions: a = ours (ISR on, c tau > 10 mm stable, no neutrinos, beam photons removed); '
      'c = as a with hadrons below 1 ns decayed (DELPHI). Sherpa and Herwig from lmx_phaseA/conventions/data '
      '(same per-event code, conv_process.py).\n')
print('## Means, convention a\n')
print('| | <1-T> | <B_T> | <rho_H> | P_win | tau_win | <n_ch> | <n_b> | beam photons/event | <E beam photons> |')
print('|---|---|---|---|---|---|---|---|---|---|')
for g in ('Sherpa', 'Herwig', 'Pythia'):
    v = S.get((g, 'a'))
    if v:
        print(f'| {g} | {v["tau"]:.4f} | {v["bt"]:.4f} | {v["rho"]:.4f} | {v["pwin"]:.4f} | {v["tauwin"]:.4f} | '
              f'{v["nch"]:.2f} | {v["nbar"]:.3f} | {v["nbp"]:.2f} | {v["ebp"]:.2f} |')
print('\n## Thrust, 1/N dN/dtau, convention c (DELPHI\'s stable definition, ISR on), against DELPHI d11-x01-y02\n')
hdr = '| tau bin | DELPHI | ' + ' | '.join(g for g in ('Sherpa', 'Herwig', 'Pythia') if (g, 'c') in S) + ' | Pythia/DELPHI |'
print(hdr); print('|' + '---|'*(hdr.count('|') - 1))
for i in range(len(EDGES) - 1):
    row = f'| {EDGES[i]:.2f}-{EDGES[i+1]:.2f} | '
    dv = None
    if delphi is not None:
        j = np.where(np.isclose(delphi['lo'], EDGES[i]) & np.isclose(delphi['hi'], EDGES[i+1]))[0]
        if len(j):
            dv = delphi['y'][j[0]]; row += f'{dv:.3f} +- {delphi["e"][j[0]]:.3f} | '
        else:
            row += '- | '
    for g in ('Sherpa', 'Herwig', 'Pythia'):
        if (g, 'c') in S:
            row += f'{S[(g, "c")]["h"][i]:.3f} | '
    pv = S.get(('Pythia', 'c'))
    row += (f'{pv["h"][i]/dv:.2f} |' if (pv and dv) else '- |')
    print(row)

# Rivet 4.1.2 (DELPHI_1996_S3430090 = DELPHI_1996_I424112) fills the charged-particle thrust d11-x01-y01 only;
# compare it with the reference table of the same name. Parsed from the yoda text (no binding needed).
def read_est(path, key):
    lines = open(path).read().splitlines(); out = None
    for i, l in enumerate(lines):
        if l.startswith('BEGIN') and l.split()[-1] == key:
            j = i
            while not lines[j].startswith('Edges'):
                j += 1
            edges = [float(x) for x in lines[j].split(':', 1)[1].strip(' []').split(',')]
            vals = []; k = j + 1
            while not lines[k].startswith('END'):
                if lines[k][:1] not in ('#', 'E') and lines[k].strip():
                    vals.append(lines[k].split()[0])
                k += 1
            v = np.array([float(x) if x not in ('nan', '---') else np.nan for x in vals])[1:-1]   # drop under/overflow
            out = (np.array(edges), v)
            break
    return out
def read_ref(path, key):
    lines = open(path).read().splitlines(); rows = []; on = False
    for l in lines:
        if l.startswith('BEGIN') and l.split()[-1] == key: on = True; continue
        if on and l.startswith('END'): break
        if on and l[:1].isdigit() or (on and l[:1] == '-' and l[1:2].isdigit()):
            rows.append([float(x) for x in l.split()])
    r = np.array(rows); return r[:, 0] - r[:, 1], r[:, 0] + r[:, 2], r[:, 3], r[:, 4]
try:
    fs = sorted(glob.glob(f'{P}/val/pd/rivet_*.yoda'))
    vs = [read_est(f, '/DELPHI_1996_I424112/d11-x01-y01') for f in fs]
    vs = [v for v in vs if v is not None]
    if vs:
        edges = vs[0][0]; v = np.nanmean(np.array([x[1] for x in vs]), 0)
        lo, hi, y, e = read_ref(f'{R}/lmx_runs/maxent_code/rivet_ref/DELPHI_1996_S3430090.yoda', '/REF/DELPHI_1996_S3430090/d11-x01-y01')
        print(f'\n## Rivet DELPHI_1996_S3430090 d11-x01-y01 (charged particles), Pythia ISR off, 1 ns decays ({len(vs)} chunks of equal size)\n')
        print('| bin | DELPHI | Pythia (Rivet) | ratio |'); print('|---|---|---|---|')
        for i in range(min(len(v), len(y))):
            print(f'| {lo[i]:.2f}-{hi[i]:.2f} | {y[i]:.3f} +- {e[i]:.3f} | {v[i]:.3f} | {v[i]/y[i]:.2f} |')
except Exception as ex:
    print(f'\n(Rivet summary failed: {ex})')
