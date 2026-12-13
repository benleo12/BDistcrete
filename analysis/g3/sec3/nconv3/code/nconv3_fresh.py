#!/usr/bin/env python3
"""NCONV3: learning-band coverage at the 72 independent points of the three-generator mixture (G = 3 nconv_fresh.py).

The test of wifi_coverage_g3.py (pulls of the five means, ensemble-average prediction minus the independent-run mean,
with and without the learning band) at points no network saw: the 48 fresh Sherpa/Herwig points of lmx_runs/fresh and
the 24 new Pythia points of g3sec3/indep (FRESH_DATA, 4e5 events per point, photon-free, G = 3 meta). For every set of
members fitted by nconv3_analyze.py (out/an/<name>_fit.npz: the WiFi covariance C, and C_joint), the prediction is the
ensemble average of those members rebuilt from the exports and the band sqrt(g^T C g). numpy only (CPU).
Truth as wifi_coverage_g3.py (shapes from shapes_run_<rid>.csv, n_ch counted among the stored particles, the baryon
count of particles_full_<rid>.npz), cached in out/fresh_truth.json; the 48 Sherpa/Herwig truths are checked against
lmx_runs/nconv/sel/fresh_truth.json (the same events at G = 2).
    FRESH_DATA=<dir> python nconv3_fresh.py [names...]   (default: every out/an/*_fit.npz with loss mlc, pairing all)
Writes out/fresh/<name>.json; skips names already done."""
import os, sys, json, time, glob
import numpy as np, pandas as pd
NC = '/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3'
APP = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app'
DATA = os.environ['FRESH_DATA']
assert os.environ.get('BEAM_PHOTONS') == 'remove'
t0 = time.time()
def log(s): print(f'{s} [{time.time()-t0:.0f} s]', flush=True)
COBS = {'thrust': '1_minus_thrust', 'B_total': 'B_total', 'rho_heavy': 'rho_heavy', 'nch': 'nch', 'nbaryon': 'nbaryon'}
KS = list(COBS); GEN = ['sherpa', 'herwig', 'pythia']
def gen_of(th):
    xh, xp = float(th[-2]), float(th[-1])
    return 1 if xh > 0.5 else (2 if xp > 0.5 else 0)

# ---- truth ------------------------------------------------------------------------------------------
TAG = os.environ.get("FRESH_TAG", "fresh")          # strict: the 72 strict held-out points, to check against wifi_coverage_G3X9s*.json
TR = f"{NC}/out/{TAG}_truth.json"
meta = json.load(open(f'{DATA}/meta.json'))
if os.path.exists(TR):
    truth = json.load(open(TR))
else:
    truth = []
    for h in meta['held']:
        rid = int(h['rid'])
        sh = pd.read_csv(f'{DATA}/shapes_run_{rid:04d}.csv', usecols=['1_minus_thrust', 'B_total', 'rho_heavy'])
        z = np.load(f'{DATA}/particles_full_{rid:04d}.npz')
        tx = {'thrust': sh['1_minus_thrust'].values.astype(np.float64), 'B_total': sh['B_total'].values.astype(np.float64),
              'rho_heavy': sh['rho_heavy'].values.astype(np.float64),
              'nch': ((z['particles'][..., 5] != 0) & z['mask'].astype(bool)).sum(1).astype(np.float64),
              'nbaryon': z['nbaryon'].astype(np.float64)}
        assert len({len(v) for v in tx.values()}) == 1
        g = gen_of(h['theta'])
        if 'generator' in h:
            assert h['generator'] == GEN[g], (rid, h['generator'], g)
        truth.append(dict(rid=rid, theta=[float(x) for x in h['theta']], gen=GEN[g], n=int(len(sh)),
                          **{k: dict(truth=float(np.mean(v)), stat_truth=float(np.std(v, ddof=1)/np.sqrt(len(v)))) for k, v in tx.items()}))
        log(f'  truth {rid} ({GEN[g]}): {len(sh)} events')
    old = {int(t['rid']): t for t in json.load(open('/mnt/beegfs/bassi/reweighting/lmx_runs/nconv/sel/fresh_truth.json'))}
    worst = 0.0; nchk = 0
    for t in truth:
        if t['rid'] in old:
            nchk += 1
            for k in KS:
                worst = max(worst, abs(t[k]['truth'] - old[t['rid']][k]['truth'])/abs(old[t['rid']][k]['truth']),
                            abs(t[k]['stat_truth'] - old[t['rid']][k]['stat_truth'])/old[t['rid']][k]['stat_truth'])
    log(f'truth checked against the G = 2 fresh truth at {nchk} points: largest relative difference {worst:.1e}')
    json.dump(dict(data=os.path.realpath(DATA), checked_against_g2=nchk, max_rel_diff_g2=worst, points=truth), open(TR, 'w'), indent=1)
    truth = json.load(open(TR))
if isinstance(truth, dict):
    truth = truth['points']
log(f'{len(truth)} independent points: ' + ', '.join(f'{g} {sum(t["gen"] == g for t in truth)}' for g in GEN))

# ---- members and the reference ----------------------------------------------------------------------
allm = {}
for f in sorted(glob.glob(f'{NC}/members_*.json')):
    for m in json.load(open(f)):
        allm[m['label']] = m
names = sys.argv[1:] or sorted(os.path.basename(f)[:-8] for f in glob.glob(f'{NC}/out/an/*_fit.npz'))
names = [n for n in names if os.path.exists(f"{NC}/out/an/{n}_fit.npz")]
fits = {}
for nm in names:
    F = np.load(f'{NC}/out/an/{nm}_fit.npz')
    if str(F['loss']) == 'mlc' and str(F['pair']) == 'all':
        fits[nm] = F
os.makedirs(f"{NC}/out/{TAG}", exist_ok=True)
todo = [nm for nm in fits if not os.path.exists(f'{NC}/out/{TAG}/{nm}.json')]
if not todo:
    log('nothing to do'); sys.exit(0)
ACT = {'relu': lambda z: np.maximum(z, 0.0), 'silu': lambda z: z/(1 + np.exp(-z))}


class Member:
    def __init__(self, m):
        c = np.load(m['export'], mmap_mode='r'); i = int(m['index'])
        self.norm = np.asarray(c['norm'], np.float64); self.L = int(c['nlayers']); self.act = ACT[str(c['act'])]
        assert str(c['head_kind']) == 'geometric3' and float(c['temperature']) == 1.0
        self.W = {p: [(np.asarray(c[f'{p}{i}_W{l}']), np.asarray(c[f'{p}{i}_b{l}'])) for l in range(self.L)] for p in ('B', 'BH', 'BP')}
        self.ns, self.nh, self.np_ = (self.W[p][0][0].shape[1] for p in ('B', 'BH', 'BP'))

    def b(self, th):
        x = ((np.asarray(th, np.float64) - self.norm[:, 0])/self.norm[:, 1]).reshape(1, -1)
        xh, xp = (float(np.clip(v, 0, 1)) for v in np.asarray(th, np.float64)[-2:])
        def net(p, x):
            for l, (W, bb) in enumerate(self.W[p]):
                x = x @ W.T + bb
                if l < self.L - 1:
                    x = self.act(x)
            return x.ravel()
        a, b_ = self.ns, self.ns + self.nh
        return (1 - xh - xp)*net('B', x[:, :a]) + xh*net('BH', x[:, a:b_]) + xp*net('BP', x[:, b_:b_ + self.np_])


need = sorted({str(l) for nm in todo for l in fits[nm]['members']}, key=lambda l: (allm[l]['export'], allm[l]['index']))
MEM = {l: Member(allm[l]) for l in need}; ID = {l: e for e, l in enumerate(need)}
rz = np.load(f'{APP}/inputs/reference_G3X9s0.npz')
X5 = np.stack([np.asarray(rz[v], np.float64) for v in COBS.values()], 1); Nref = len(X5)
AEm = np.empty((Nref, len(need), 48), np.float32); cache = {}
for l in need:
    m = allm[l]
    if m['export'] not in cache:
        cache = {m['export']: np.load(m['export'])['AE']}
    AEm[:, ID[l]] = cache[m['export']][int(m['index'])]
del cache
log(f'{len(todo)} member sets, {len(need)} members, reference {Nref} events')

for nm in sorted(todo, key=lambda n: len(fits[n]['members'])):
    ts = time.time(); F = fits[nm]; labels = [str(l) for l in F['members']]; E = len(labels); M2 = E*E
    C, Cj, wpub = F['C'], F['C_joint'], F['w_published']
    assert np.allclose(wpub[1:], np.eye(E).ravel()/E) and wpub[0] == 0
    A = AEm[:, [ID[l] for l in labels]]                                   # (Nref, E, K)
    rows = []
    for t in truth:
        Bt = np.stack([MEM[l].b(t['theta']) for l in labels]).astype(np.float32)   # (E, K)
        Fr = np.matmul(A, Bt.T).reshape(Nref, M2)                         # f_ij
        z = (Fr @ wpub[1:].astype(np.float32)).astype(np.float64); p = np.exp(z - z.max()); p /= p.sum()
        pred = p @ X5; R = X5 - pred[None, :]; stat = np.sqrt((p**2) @ (R**2))
        pR = p[:, None]*R; G = np.zeros((M2 + 1, 5))
        for i0 in range(0, Nref, 200000):
            G[1:] += Fr[i0:i0 + 200000].astype(np.float64).T @ pR[i0:i0 + 200000]
        learn = np.sqrt(np.maximum(np.einsum('ak,kl,al->a', G.T, C, G.T), 0)); learn_j = np.sqrt(np.maximum(np.einsum('ak,kl,al->a', G.T, Cj, G.T), 0))
        rec = dict(rid=t['rid'], gen=t['gen'])
        for i, k in enumerate(KS):
            tr, st = t[k]['truth'], t[k]['stat_truth']; s0 = np.hypot(stat[i], st)
            rec[k] = dict(pred=float(pred[i]), truth=tr, learn=float(learn[i]), learn_joint=float(learn_j[i]), stat_pred=float(stat[i]),
                          stat_truth=st, z_without=float((pred[i] - tr)/s0), z_with=float((pred[i] - tr)/np.sqrt(s0**2 + learn[i]**2)))
        rows.append(rec)

    def summ(rr):
        if not rr:
            return None
        return {k: dict(rms_z_without=float(np.sqrt(np.mean([q[k]['z_without']**2 for q in rr]))),
                        rms_z_with=float(np.sqrt(np.mean([q[k]['z_with']**2 for q in rr]))),
                        rms_rel_error=float(np.sqrt(np.mean([((q[k]['pred'] - q[k]['truth'])/q[k]['truth'])**2 for q in rr]))),
                        rms_rel_band=float(np.sqrt(np.mean([(q[k]['learn']/q[k]['truth'])**2 for q in rr]))),
                        n_beyond2_with=int(sum(abs(q[k]['z_with']) > 2 for q in rr)),
                        joint_band_ratio=[float(min(q[k]['learn_joint']/q[k]['learn'] for q in rr)), float(max(q[k]['learn_joint']/q[k]['learn'] for q in rr))])
                for k in KS}
    out = dict(name=nm, members=labels, E=E, data=os.path.realpath(DATA), n_points=len(rows),
               coverage=dict(all=summ(rows), **{g: summ([q for q in rows if q['gen'] == g]) for g in GEN}), points=rows, seconds=time.time() - ts)
    json.dump(out, open(f'{NC}/out/{TAG}/{nm}.json', 'w'), indent=1)
    cv = out['coverage']
    log(f'[{nm}] rms z with the band, mean of 5: ' + ', '.join(f'{g} {np.mean([cv[g][k]["rms_z_with"] for k in KS]):.2f}' for g in GEN if cv[g])
        + f'; all without {np.mean([cv["all"][k]["rms_z_without"] for k in KS]):.2f}')
log('done')
