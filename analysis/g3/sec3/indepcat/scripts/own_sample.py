#!/usr/bin/env python3
"""Sec. 2.3: weights exp[f_g(theta) - f_g0(theta_0)] that start from ONE run of one generator, no combined reference.
Source of each generator: its independent point nearest to the default tune (no default-tune run with particles exists), five
runs, 4e5 events that no network has seen. Targets: 14 other independent points per generator inside the prior ranges, and
the source points of the other two generators (near-default). Networks G3X9s0-2, T = 1. Observables, bins (combined
reference and target together), pulls and width: the scorer's own functions, taken from pythia/run/r2_ladder.py; report
half and runs k1..k4 as in Table 2, width x sqrt((B-1)/B). Control: the combined reference against indf320_G3X9s<k>.
    python own_sample.py <net 0|1|2>   ->  own/net<k>.json"""
import ast, csv, json, math, multiprocessing as mp, os, sys, time
K = int(sys.argv[1]); sys.argv = ['x', '1']; os.environ.update(BEAM_PHOTONS='remove')
R = '/mnt/beegfs/bassi/reweighting'; LL = R + '/lmx_runs'; sys.path.insert(0, LL + '/sec5_checks'); sys.path.insert(0, LL + '/g3sec3/indepcat/scripts')
import numpy as np
import direct
from s5common import L
RUN = LL + '/pythia/run'; sys.path.insert(0, RUN)
import score_obs as SO
IC = LL + '/g3sec3/indepcat'; MOD = RUN + '/output/models'; NW = int(os.environ.get('SLURM_CPUS_PER_TASK', 16)); t0 = time.time()
OBS = ['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy', 'nbaryon', 'strange']; GEN = ('sherpa', 'herwig', 'pythia')
log = lambda *a: print(f'{time.time()-t0:5.0f}s', *a, flush=True)
# ---- the scorer's functions
src = open(RUN + '/r2_ladder.py').read(); tree = ast.parse(src); want = {'make_bins', 'hist_dens', 'pulls', 'width_of'}; names = {'DISCRETE', 'MIN_BIN_FRAC', 'NBIN', 'MIN_COUNT', 'FAST_HIST', '_HBLOCK', '_SORTED'}
NS = {'np': np, 'os': os}
for n in tree.body:
    if (isinstance(n, ast.FunctionDef) and n.name in want) or (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) in names for t in n.targets)):
        exec(compile(ast.Module([n], []), 'r2_ladder', 'exec'), NS)
make_bins, pulls, width_of = NS['make_bins'], NS['pulls'], NS['width_of']; print({k: NS[k] for k in ('DISCRETE', 'NBIN', 'MIN_COUNT', 'MIN_BIN_FRAC', 'FAST_HIST')})
# ---- points
e = np.load(LL + '/figs_new/data119/envelope_test_G3X9s0_full_lin.npz'); T = direct.points(); D0 = {g: t for n, g, t in T if n.startswith('default')}
box = {g: (e['lo'][8*i:8*i + 8], e['hi'][8*i:8*i + 8]) for i, g in enumerate(GEN)}; PT = {n: (g, t) for n, g, t in T if not n.startswith('default')}
inside = {g: [n for n, q, t in T if q == g and n in PT and np.all((t >= box[g][0] - 1e-9) & (t <= box[g][1] + 1e-9))] for g in GEN}
dist = lambda n: float(np.sqrt(np.mean(((PT[n][1] - D0[PT[n][0]])/(box[PT[n][0]][1] - box[PT[n][0]][0]))**2)))
SRC = {g: min(inside[g], key=dist) for g in GEN}; TGT = {g: [n for n in inside[g] if n != SRC[g]][:14] for g in GEN}
assert all(len(TGT[g]) == 14 for g in GEN); log('sources', {g: (SRC[g], round(dist(SRC[g]), 3)) for g in GEN})
FR, IP = LL + '/fresh/data_stagePURE17_v3fresh_h400_nb', LL + '/g3sec3/indep/merged_nb'; where = lambda n: IP if PT[n][0] == 'pythia' else FR


def observables(a):
    n, keep = a; d = where(n); f = f'{d}/shapes_run_{int(n):04d}.csv'; h = open(f).readline().strip().split(',')
    c = np.loadtxt(f, delimiter=',', skiprows=1, usecols=[h.index(o) for o in OBS[:4]]); z = np.load(f'{d}/particles_full_{int(n):04d}.npz')
    P, M = z['particles'], z['mask'].astype(bool); nb = np.concatenate([SO.n_beam(P[i:i + 20000], M[i:i + 20000]) for i in range(0, len(P), 20000)])
    o = {k: c[:, i] for i, k in enumerate(OBS[:4])}; o['mult_total'] = SO.mult_total(o['mult_total'], P, M, where=n, nb=nb)
    o['nbaryon'] = z['nbaryon'].astype(np.float32); o['strange'] = SO.strange_frac(P, M, nb=nb).astype(np.float32); assert len(P) == 400000
    if keep: return n, {k: v.astype(np.float64) for k, v in o.items()}, None
    q = 80000 + np.random.default_rng(1000 + int(n)).permutation(320000)[160000:]             # runs k1..k4, the report half
    return n, {k: v[q] for k, v in o.items()}, None


def network():
    import torch
    s = torch.load(f'{MOD}/MIXG3X9s{K}_trunk.pt', map_location='cpu', weights_only=False); z = np.load(f'{MOD}/MIXG3X9s{K}_cond.npz')
    lay = lambda m, p: [(m[f'{p}.{i}.weight'].float(), m[f'{p}.{i}.bias'].float()) for i in sorted(int(k.split('.')[1]) for k in m if k.startswith(p + '.') and k.endswith('.weight'))]
    t = lambda k: torch.as_tensor(z[k]).float().reshape(-1)
    return [(lay(m, 'phi'), lay(m, 'A'), float(c)) for m, c in zip(s['models'], z['emb_scale_used'])], t('feat_mu'), t('feat_sd')


from mixture_vs_single import event_functions                       # the event network on particle arrays, as for Fig. 4


def emb(i):
    import torch
    torch.set_num_threads(1); return event_functions(G['P'][i], G['M'][i], G['net']).astype(np.float32)


def score(n):
    g, th = PT[n]; o = G['tgt'][n]; b = G['mix'].heads[g].bcat(th)/G['mix'].ENS; ref = G['ref']; bins = {k: make_bins(np.r_[ref[k], o[k]], k) for k in OBS}; out = {}
    def one(x, f):
        w = np.exp(f - f.max()); w /= w.sum(); uni = np.full(len(w), 1/len(w)); r = {'neff': float(1/np.sum(w*w)), 'n': len(w)}
        for lab, v in (('width', w), ('uniform', uni)):
            p = {k: pulls(x[k], v, o[k], bins[k]) for k in OBS}; r[lab] = {k: width_of(p[k][0])*math.sqrt((p[k][1] - 1)/p[k][1]) for k in OBS}; r[lab + '_raw'] = {k: width_of(p[k][0]) for k in OBS}; r['B_' + lab] = {k: p[k][1] for k in OBS}
            r['dmean_' + lab] = {k: float(v @ x[k]/o[k].mean() - 1) for k in OBS}
        return r
    f = (G['A'] @ b.astype(np.float32)).astype(np.float64); out['combined'] = one(ref, f)
    s = G['sub']; out['combined_4e5'] = one({k: v[s] for k, v in ref.items()}, f[s])
    for g0 in GEN:
        if SRC[g0] == n: continue
        b0 = G['mix'].heads[g0].bcat(PT[SRC[g0]][1])/G['mix'].ENS; out['own_' + g0] = one(G['src'][g0][0], G['src'][g0][1].astype(np.float64) @ (b - b0))
    return n, out


G = {}
if __name__ == '__main__':
    ctx = mp.get_context('fork'); G['mix'] = L.Mixture(f'{MOD}/MIXG3X9s{K}_cond.npz'); assert G['mix'].T == 1.0 or print('export temperature', G['mix'].T, '-> 1 used')is None
    ALL = [n for g in GEN for n in TGT[g] + [SRC[g]]]
    with ctx.Pool(min(NW, 12), maxtasksperchild=1) as p: G['tgt'] = {n: o for n, o, _ in p.imap_unordered(observables, [(n, 0) for n in ALL], chunksize=1)}
    log('target observables', len(G['tgt'])); G['net'] = network()
    z = np.load(f'{MOD}/MIXG3X9s{K}_ref.npz'); G['ref'] = {k: z[k] for k in OBS}; G['P'] = z['particles'][:20000]; G['M'] = z['mask'][:20000]
    AE = np.load(f'{MOD}/MIXG3X9s{K}_cond.npz')['AE']; G['A'] = AE.transpose(1, 0, 2).reshape(AE.shape[1], -1); del AE
    ch = [slice(i, i + 5000) for i in range(0, 400000, 5000)]
    with ctx.Pool(NW) as p: a = np.concatenate(p.map(emb, ch[:4]))
    ctl = float(np.abs(a - G['A'][:20000]).max()); log('CONTROL event functions against the stored ones, largest difference', ctl, 'of', float(np.abs(G['A'][:20000]).max()))
    G['src'] = {}
    for g in GEN:
        n = SRC[g]; z = np.load(f'{where(n)}/particles_full_{int(n):04d}.npz'); G['P'], G['M'] = z['particles'], z['mask'].astype(bool); o = observables((n, 1))[1]
        with ctx.Pool(NW) as p: G['src'][g] = (o, np.concatenate(p.map(emb, ch)))
        log('source', g, n, G['src'][g][1].shape)
    G['P'] = G['M'] = None; G['sub'] = np.sort(np.random.default_rng(5).choice(len(G['A']), 400000, replace=False))
    with ctx.Pool(min(NW, 15), maxtasksperchild=2) as p: res = dict(p.imap_unordered(score, ALL, chunksize=1))
    J = json.load(open(f'{LL}/g3sec3/indepall/run_g3/output/score_indf320_G3X9s{K}.json')); J = J if 'per_point' in J else list(J.values())[0]; d = []
    for n in ALL:
        g, t = PT[n]; i = 8*GEN.index(g); m = [v for k, v in J['per_point'].items() if np.allclose(np.array(ast.literal_eval(k))[i:i + 8], t, rtol=0, atol=1e-6)]; assert len(m) == 1, (n, len(m))
        d.append(max(abs(m[0][k] - res[n]['combined']['width_raw'][k]) for k in OBS))
    log('CONTROL combined reference against the published independent scores: largest difference of a width', max(d))
    os.makedirs(IC + '/own', exist_ok=True); json.dump(dict(net=K, src=SRC, src_dist={g: dist(SRC[g]) for g in GEN}, tgt=TGT, control_emb=ctl, control_width=max(d), res=res), open(f'{IC}/own/net{K}.json', 'w')); log('DONE')
