#!/usr/bin/env python3
"""NCONV3: the learning band of three-generator members (G3X9 recipe) pooled across ensembles.

G = 3 version of lmx_runs/nconv (nconv_embed.py + nconv_analyze.py + nconv_fresh.py) in one job, with the G = 3
protocol of pythia/app (wifi_embed_g3.py, wifi_fit_g3.py, wifi_coverage_g3.py):
 1. the WiFi fit-set events (every training run of data_g3_nb, rng(90000 + rid).choice(its fit split, 4000)) are
    embedded with every member any spec needs, a_i(Phi), held in memory (nothing written);
 2. for every spec {"name", "members", "loss": mlc|bce, "pair": all|own}: the fit of w_0 + sum_ij w_ij f_ij by
    Newton and its sandwich covariance C (wifi_fit_g3.py, denominator rows summed per event), the closure of the
    ensemble average and of the fit on the 72 held-out runs (comparison halves of the original runs, 4e4 events,
    the basis file's photon-free observables), the coverage of the five means at the 72 strict held-out points
    (data_g3_f320_nb, truth as wifi_coverage_G3X9s0.json) and, with FRESH_TRUTH, at independent points.
    PAIR=own pairs every run with fit-set events of its own generator and adds the variants on the own-generator
    reference ("_ownref"), as nconv_analyze.py.
cwd pythia/run (read only). Writes OUTDIR/<name>.json and OUTDIR/<name>_fit.npz; skips specs already done.
    python nconv3_analyze.py SPECS.jsonl OUTDIR
NCONV_TEST=n: n runs per generator and 3 points per generator (quick check)."""
import os, sys, json, time, glob
import numpy as np
from concurrent.futures import ThreadPoolExecutor
NC = '/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3'
PR = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run'
APP = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app'
SPECF, OUTD = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.makedirs(OUTD, exist_ok=True)
os.chdir(PR); sys.path[:0] = [PR, APP]
assert os.environ.get('BEAM_PHOTONS') == 'remove'
t0 = time.time()
def log(s): print(f'{s} [{time.time()-t0:.0f} s]', flush=True)

specs = [json.loads(l) for l in open(SPECF) if l.strip() and not l.lstrip().startswith('#')]
if os.environ.get('SKIP_DONE', '1') == '1':
    specs = [s for s in specs if not os.path.exists(f"{OUTD}/{s['name']}.json")]
TEST = int(os.environ.get('NCONV_TEST', '0'))
FRESH = os.environ.get('FRESH_TRUTH')
if not specs:
    log('nothing to do'); sys.exit(0)
allm = {}
for f in sorted(glob.glob(f'{NC}/members_*.json')):
    for m in json.load(open(f)):
        allm[m['label']] = m
need = sorted({l for s in specs for l in s['members']}, key=lambda l: (allm[l]['export'], allm[l]['index']))
c0 = np.load(allm[need[0]]['export'], mmap_mode='r')
os.environ['LADDER_HEAD_KIND'] = str(c0['head_kind']); assert str(c0['head_kind']) == 'geometric3'
os.environ.setdefault('LADDER_ACT', str(c0['act'])); os.environ.setdefault('LADDER_EMB_SCALE', str(c0['emb_scale']))
os.environ.setdefault('LADDER_K', str(int(c0['K_bilinear'])))
NS, NH, NPY = c0['B0_W0'].shape[1], c0['BH0_W0'].shape[1], c0['BP0_W0'].shape[1]
os.environ['LADDER_MIX_SPLIT'] = f'{NS},{NH}'; os.environ['LADDER_MIX_SPLIT3'] = f'{NS},{NH},{NPY}'
os.environ['DM_DATA'] = 'data_g3_nb'
import torch
import r2_ladder as R
from r2_ladder import build_feats, apply_feature_norm, make_model, emb_all, make_bins, pulls, width_of
from mixture_cfg_g3 import mixture_cfg
cfg, _ = mixture_cfg('data_g3_nb'); DATA = cfg['data']
DEV = R.DEV
NT, KB = int(c0['ntheta']), int(c0['K_bilinear'])
SPLIT = np.load(f'{PR}/output/models/MIXG3X9s0_fitsplit.npz')
rids_all = [int(r) for r in SPLIT['rids']]
def gen_of(th):
    xh, xp = float(th[-2]), float(th[-1])
    return 1 if xh > 0.5 else (2 if xp > 0.5 else 0)
GEN = ['sherpa', 'herwig', 'pythia']
theta_all = np.array([cfg['train'][r] for r in rids_all], np.float64)
gen_all = np.array([gen_of(t) for t in theta_all])
use = np.arange(len(rids_all))
if TEST:
    use = np.concatenate([np.where(gen_all == g)[0][:TEST] for g in range(3)])
rids = [rids_all[k] for k in use]; theta = theta_all[use]; gen_run = gen_all[use]
NFIT = NDEN = 4000
ACT = {'relu': lambda z: np.maximum(z, 0.0), 'silu': lambda z: z/(1 + np.exp(-z))}


class Member:
    def __init__(self, m):
        c = np.load(m['export'], mmap_mode='r'); i = int(m['index'])
        self.label, self.export, self.index, self.trunk = m['label'], m['export'], i, m['trunk']
        self.norm = np.asarray(c['norm'], np.float64); self.L = int(c['nlayers']); self.act = ACT[str(c['act'])]
        self.T = float(c['temperature']); assert str(c['head_kind']) == 'geometric3' and self.T == 1.0
        self.W = {p: [(np.asarray(c[f'{p}{i}_W{l}']), np.asarray(c[f'{p}{i}_b{l}'])) for l in range(self.L)] for p in ('B', 'BH', 'BP')}
        self.K = int(c['K']); self.emb_scale = float(c['emb_scale_used'][i])
        assert np.allclose(self.norm, np.asarray(c0['norm'])) and self.K == KB

    def b(self, th):
        """btilde() of wifi_fit_g3.py for this member"""
        x = ((np.asarray(th, np.float64) - self.norm[:, 0])/self.norm[:, 1]).reshape(1, -1)
        xh, xp = (float(np.clip(v, 0, 1)) for v in np.asarray(th, np.float64)[-2:])
        def net(p, x):
            for l, (W, bb) in enumerate(self.W[p]):
                x = x @ W.T + bb
                if l < self.L - 1:
                    x = self.act(x)
            return x.ravel()
        return ((1 - xh - xp)*net('B', x[:, :NS]) + xh*net('BH', x[:, NS:NS + NH])
                + xp*net('BP', x[:, NS + NH:NS + NH + NPY]))


MEM = {l: Member(allm[l]) for l in need}
ID = {l: e for e, l in enumerate(need)}; EA = len(need)
for l in need:                     # every member's training must have the same fit split
    fs = MEM[l].export.replace('_cond.npz', '_fitsplit.npz')
    if os.path.exists(fs) and fs != f'{PR}/output/models/MIXG3X9s0_fitsplit.npz':
        z = np.load(fs)
        assert sorted(int(r) for r in z['rids']) == sorted(rids_all) and int(z['nref_per']) == int(SPLIT['nref_per']), fs
        assert all(np.array_equal(z[f'fit_{r}'], SPLIT[f'fit_{r}']) for r in rids_all), fs
log(f'{len(specs)} specs, {EA} members ({", ".join(need)}), {len(rids)} runs, device {DEV}')

# ---- 1. the fit-set event functions of every member ---------------------------------------------
nets, groups, trunks = [], {}, {}
for l in need:
    m = MEM[l]
    if m.trunk not in trunks:
        trunks = {m.trunk: torch.load(m.trunk, map_location='cpu', weights_only=False)}
    t = trunks[m.trunk]
    net = make_model(len(t['feat_mu']), NT, KB).to(DEV); net.load_state_dict(t['models'][m.index])
    net.emb_scale = m.emb_scale; net.emb_auto = False; net.eval(); nets.append(net)
    key = (np.asarray(t['feat_mu']).tobytes(), np.asarray(t['feat_sd']).tobytes())
    groups.setdefault(key, (t['feat_mu'], t['feat_sd'], []))[2].append(ID[l])
del trunks
log(f'{len(groups)} distinct feature normalizations')
nper = []
for r in rids:
    nper.append(min(NFIT, len(SPLIT[f'fit_{r}'])))
nper = np.array(nper); off = np.r_[0, np.cumsum(nper)]; NP = int(off[-1])
A = np.empty((NP, EA, KB), np.float32)


def load(rid):
    d = np.load(f'{DATA}/particles_full_{rid:04d}.npz'); fit = SPLIT[f'fit_{rid}']
    sub = np.sort(np.random.default_rng(90000 + rid).choice(fit, min(NFIT, len(fit)), replace=False))
    return d['particles'][sub], d['mask'][sub]


with ThreadPoolExecutor(4) as ex:
    futs = [ex.submit(load, r) for r in rids[:4]]
    for j, rid in enumerate(rids):
        part, msk = futs[j].result()
        if j + 4 < len(rids):
            futs.append(ex.submit(load, rids[j + 4]))
        futs[j] = None
        for fmu, fsd, idx in groups.values():
            f, mk = build_feats(part, msk, cfg['flavor']); f = apply_feature_norm(f, mk, fmu, fsd)
            f, mk = f.to(DEV), mk.to(DEV)
            with torch.no_grad():
                for e in idx:
                    E = emb_all(nets[e], f, mk)
                    A[off[j]:off[j + 1], e] = torch.cat([nets[e].A(E[i:i + 10000]) for i in range(0, len(E), 10000)]).cpu().numpy()
        if j % 60 == 0:
            log(f'  run {rid} ({j+1}/{len(rids)}) embedded')
del nets
if DEV != 'cpu':
    torch.cuda.empty_cache()
log(f'fit set: {NP} events x {EA} members')
# check against the published basis: the products of G3X9s0's members on the first run
if all(f'X0_{i}' in ID for i in range(4)) and not TEST:
    Bz = np.load(f'{APP}/output/wifi_G3X9s0_basis.npz'); nf = Bz['num_f'][:int(nper[0])]
    Bt = np.stack([MEM[f'X0_{i}'].b(theta[0]) for i in range(4)])
    pr = np.matmul(A[:int(nper[0]), [ID[f'X0_{i}'] for i in range(4)]].astype(np.float64), Bt.T).reshape(-1, 16)
    log(f'check: products of X0 on run {rids[0]} against wifi_G3X9s0_basis num_f: max |diff| {np.abs(pr - nf).max():.2e} (scale {np.abs(nf).max():.1f})')
    del Bz, nf

# ---- the reference sample, held-out observables, truths ----------------------------------------
REFF = f'{APP}/inputs/reference_G3X9s0.npz'
rz = np.load(REFF)
OBS = ['1_minus_thrust', 'mult_total', 'B_total', 'rho_heavy', 'nbaryon', 'strange']
robs = {o: np.asarray(rz[o], np.float64) for o in OBS}
COBS = {'thrust': '1_minus_thrust', 'B_total': 'B_total', 'rho_heavy': 'rho_heavy', 'nch': 'nch', 'nbaryon': 'nbaryon'}
KS = list(COBS); X5 = np.stack([np.asarray(rz[v], np.float64) for v in COBS.values()], 1); Nref = len(X5)
# the reference is the draw rng(50000 + rid).choice(n, nref_per) of every training run, in the order of cfg['train']
# (r2_ladder.py); checked on the baryon count of one run of each generator
ref_order = [int(r) for r in cfg['train']]; assert ref_order == rids_all
nref_per = int(SPLIT['nref_per']); assert nref_per*len(ref_order) == Nref, (nref_per, Nref)
ref_gen = np.repeat([gen_of(cfg['train'][r]) for r in ref_order], nref_per)
for g in range(3):
    k = next(i for i, r in enumerate(ref_order) if gen_of(cfg['train'][r]) == g); r = ref_order[k]
    dz = np.load(f'{DATA}/particles_full_{r:04d}.npz'); n = len(dz['mask'])
    ix = np.random.default_rng(50000 + r).choice(n, min(nref_per, n), replace=False)
    assert np.array_equal(dz['nbaryon'][ix].astype(np.float64), X5[k*nref_per:(k + 1)*nref_per, 4]), f'reference block of run {r}'
log('reference: ' + ', '.join(f'{GEN[g]} {(ref_gen == g).sum()} events, <n_b> {X5[ref_gen == g, 4].mean():.3f}' for g in range(3)))
AEm = np.empty((Nref, EA, KB), np.float32)
cache = {}
for l in need:
    m = MEM[l]
    if m.export not in cache:
        cache = {m.export: np.load(m.export)['AE']}
        assert cache[m.export].shape[1] == Nref, (m.export, cache[m.export].shape)
    AEm[:, ID[l]] = cache[m.export][m.index]
del cache
Bh = np.load(f'{APP}/output/wifi_G3X9s0_basis.npz')
assert [str(o) for o in Bh['obs']] == OBS, list(Bh['obs'])
HELD = [int(r) for r in Bh['held_rids']]; HTH = np.asarray(Bh['held_theta'], np.float64)
HOBS = {(r, o): np.asarray(Bh[f'held_{o}_{r}'], np.float64) for r in HELD for o in OBS}
del Bh
cov0 = json.load(open(f'{APP}/output/wifi_coverage_G3X9s0.json'))
TRUTH = {int(p['rid']): p for p in cov0['points']}
assert sorted(TRUTH) == sorted(HELD)
FR = json.load(open(FRESH)) if FRESH else []
if TEST:
    keep = [i for g in range(3) for i in [k for k, th in enumerate(HTH) if gen_of(th) == g][:3]]
    HELD, HTH = [HELD[i] for i in keep], HTH[keep]
    FR = [p for g in range(3) for p in [q for q in FR if gen_of(q['theta']) == g][:3]]
BINS = {}
for r in HELD:
    n = len(HOBS[(r, OBS[0])]); rep = np.random.default_rng(1000 + r).permutation(n)[n//2:]
    for o in OBS:
        tv = HOBS[(r, o)][rep]; HOBS[(r, o)] = tv; BINS[(r, o)] = make_bins(np.r_[robs[o], tv], o)
AEt = torch.from_numpy(AEm).to(DEV); del AEm
X5t = torch.from_numpy(X5).to(DEV)
log(f'reference {Nref} events, {len(HELD)} held-out points, {len(FR)} independent points')


def tens(x, dt=torch.float64):
    return torch.as_tensor(x, dtype=dt, device=DEV)


def coeffs(z, side, loss):
    if loss == 'mlc':
        if side == 'num':
            e = torch.exp(-z); return -z + e - 1, -(1 + e), e
        e = torch.exp(z); return z + e - 1, 1 + e, e
    if side == 'num':
        s = torch.sigmoid(-z); return torch.nn.functional.softplus(-z), -s, s*(1 - s)
    s = torch.sigmoid(z); return torch.nn.functional.softplus(z), s, s*(1 - s)


CH = 250000
for spec in sorted(specs, key=lambda s: len(s['members'])):
    ts = time.time(); name = spec['name']; labels = spec['members']; LOSS = spec.get('loss', 'mlc'); PAIR = spec.get('pair', 'all')
    idx = [ID[l] for l in labels]; E = len(idx); M2 = E*E; P = M2 + 1
    mems = [MEM[l] for l in labels]
    Bt_of = lambda th: np.stack([m.b(th) for m in mems])                       # (E, K)
    BT = np.stack([Bt_of(th) for th in theta])
    pools = {g: np.where(np.repeat(gen_run, nper) == g)[0] for g in range(3)}
    Xn = torch.empty((NP, M2), dtype=torch.float32, device=DEV)
    sels = []
    for j, rid in enumerate(rids):
        a = torch.from_numpy(A[off[j]:off[j + 1]][:, idx]).to(DEV).double()
        Xn[off[j]:off[j + 1]] = torch.matmul(a, tens(BT[j]).T).reshape(len(a), M2).float()
        if PAIR == 'all':
            sels.append(np.sort(np.random.default_rng(95000 + rid).choice(NP, min(NDEN, NP), replace=False)))
        else:
            p = pools[gen_run[j]]
            sels.append(p[np.sort(np.random.default_rng(95000 + rid).choice(len(p), min(NDEN, len(p)), replace=False))])
    den_eid = np.concatenate(sels)
    Xd = torch.empty((len(den_eid), M2), dtype=torch.float32, device=DEV); pos = 0
    for j, s in enumerate(sels):
        a = torch.from_numpy(A[s][:, idx]).to(DEV).double()
        Xd[pos:pos + len(s)] = torch.matmul(a, tens(BT[j]).T).reshape(len(s), M2).float(); pos += len(s)
    Nn, Nd = len(Xn), len(Xd)

    def lgh(w, need_h=True):
        L = torch.zeros((), dtype=torch.float64, device=DEV); g = torch.zeros(P, dtype=torch.float64, device=DEV)
        H = torch.zeros((P, P), dtype=torch.float64, device=DEV) if need_h else None
        for X, side, NN in ((Xn, 'num', Nn), (Xd, 'den', Nd)):
            for i in range(0, len(X), CH):
                Xc = X[i:i + CH].double(); z = w[0] + Xc @ w[1:]
                l, c, h = coeffs(z, side, LOSS)
                L += l.sum()/NN; g[0] += c.sum()/NN; g[1:] += (Xc.T @ c)/NN
                if need_h:
                    Xh = Xc*h[:, None]
                    H[0, 0] += h.sum()/NN; H[0, 1:] += Xh.sum(0)/NN; H[1:, 1:] += (Xh.T @ Xc)/NN
        if need_h:
            H[1:, 0] = H[0, 1:]
        return L, g, H
    w_pub = torch.zeros(P, dtype=torch.float64, device=DEV); w_pub[1:] = tens(np.eye(E).ravel()/E)
    w = w_pub.clone(); L0 = float(lgh(w, False)[0])
    for it in range(60):
        L, g, H = lgh(w)
        step = torch.linalg.solve(H + 1e-12*torch.eye(P, dtype=torch.float64, device=DEV), g)
        s = 1.0
        while s > 1e-6:
            wt = w - s*step
            if float(lgh(wt, False)[0]) <= float(L) - 1e-4*s*float(g @ step):
                break
            s *= 0.5
        w = wt
        if float(torch.linalg.norm(g)) < 1e-9:
            break
    L, g, V = lgh(w)
    # the sandwich, denominator contributions summed per event first (wifi_fit_g3.py)
    SS = torch.zeros((P, P), dtype=torch.float64, device=DEV); S1 = torch.zeros(P, dtype=torch.float64, device=DEV)
    for i in range(0, Nn, CH):
        Xc = Xn[i:i + CH].double(); z = w[0] + Xc @ w[1:]
        an = torch.cat([torch.ones((len(Xc), 1), dtype=torch.float64, device=DEV), Xc], 1)*(coeffs(z, 'num', LOSS)[1]/Nn)[:, None]
        SS += an.T @ an; S1 += an.sum(0)
    U = SS - torch.outer(S1, S1)/Nn
    SSn, S1n = SS.clone(), S1.clone()
    order = np.argsort(den_eid, kind='stable'); eids = den_eid[order]
    starts = np.r_[0, np.flatnonzero(np.diff(eids)) + 1]; NU = len(starts)
    SS.zero_(); S1.zero_(); GCH = CH//2
    XC = torch.zeros((P, P), dtype=torch.float64, device=DEV)    # sum over events of (numerator row) x (its denominator sum)
    for gi in range(0, NU, GCH):
        a0 = starts[gi]; a1 = starts[gi + GCH] if gi + GCH < NU else len(eids)
        rows = torch.from_numpy(order[a0:a1]).to(DEV); Xc = Xd[rows].double(); z = w[0] + Xc @ w[1:]
        bd = torch.cat([torch.ones((len(Xc), 1), dtype=torch.float64, device=DEV), Xc], 1)*(coeffs(z, 'den', LOSS)[1]/Nd)[:, None]
        grp = torch.from_numpy(np.repeat(np.arange(min(GCH, NU - gi)), np.diff(np.r_[starts[gi:gi + GCH], a1]) )).to(DEV)
        S = torch.zeros((min(GCH, NU - gi), P), dtype=torch.float64, device=DEV).index_add_(0, grp, bd)
        SS += S.T @ S; S1 += S.sum(0)
        ge = torch.from_numpy(eids[starts[gi:gi + GCH]]).to(DEV); Xg = Xn[ge].double(); zg = w[0] + Xg @ w[1:]
        ag = torch.cat([torch.ones((len(Xg), 1), dtype=torch.float64, device=DEV), Xg], 1)*(coeffs(zg, 'num', LOSS)[1]/Nn)[:, None]
        XC += ag.T @ S
    U += SS - torch.outer(S1, S1)/NU
    # review item: the numerator and denominator contributions of one event joined, s_e = a_e + sum of its den rows,
    # covariance over all Nn pooled events (an event never drawn for the denominator has no den part)
    tot = S1n + S1
    U_joint = SSn + SS + XC + XC.T - torch.outer(tot, tot)/Nn
    Vi = torch.linalg.inv(V); C = Vi @ U @ Vi; Cj = Vi @ U_joint @ Vi
    del Xn, Xd
    w_np, C_np, wp_np = w.cpu().numpy(), C.cpu().numpy(), w_pub.cpu().numpy(); Cj_np = Cj.cpu().numpy()
    np.savez(f'{OUTD}/{name}_fit.npz', w=w_np, C=C_np, V=V.cpu().numpy(), U=U.cpu().numpy(), w_published=wp_np,
             C_joint=Cj_np, U_joint=U_joint.cpu().numpy(), members=np.array(labels), loss=LOSS, pair=PAIR)
    try:                                   # the range of g^T C_joint g / g^T C g over g, on the w_ij block
        Lc = np.linalg.cholesky(C_np[1:, 1:]); Li = np.linalg.inv(Lc); ev = np.linalg.eigvalsh(Li @ Cj_np[1:, 1:] @ Li.T)
        geig = dict(min=float(ev.min()), max=float(ev.max()), median=float(np.median(ev)))
    except np.linalg.LinAlgError as e:
        geig = dict(error=str(e))
    log(f'[{name}] {E} members, {LOSS}/{PAIR}: Newton {it+1} it, loss {L0:.6f} -> {float(L):.6f}, |grad| {float(torch.linalg.norm(g)):.1e}, {NU} distinct den events; C_joint/C {geig}')
    out = dict(name=name, members=labels, E=E, loss=LOSS, pair=PAIR, n_runs=len(rids), test=TEST, newton_iterations=int(it + 1),
               loss_fit_average=L0, loss_fit_fitted=float(L), w=w_np.tolist(), w_err=np.sqrt(np.clip(np.diag(C_np), 0, None)).tolist(),
               joint_gen_eig=geig)
    idx_t = torch.as_tensor(idx, device=DEV)
    AEs = AEt.index_select(1, idx_t)                                            # (Nref, E, K)

    def fref(th):
        return torch.matmul(AEs, tens(Bt_of(th), torch.float32).T).reshape(Nref, M2)

    def weights(F, wv, mask=None):
        z = wv[0] + (F @ wv[1:].float()).double()
        if mask is not None:
            z = torch.where(tens(mask, torch.bool), z, torch.full_like(z, -np.inf))
        p = torch.exp(z - z.max()); return p/p.sum()

    def cover(F, p, tr):
        preds = p @ X5t; RES = p[:, None]*(X5t - preds[None, :])
        G = torch.zeros((M2, len(KS)), dtype=torch.float64, device=DEV)
        for i in range(0, Nref, CH):
            G += F[i:i + CH].double().T @ RES[i:i + CH]
        stat = torch.sqrt(((p**2)[:, None]*(X5t - preds[None, :])**2).sum(0))
        r = {}
        for ki, k in enumerate(KS):
            gv = torch.cat([torch.zeros(1, dtype=torch.float64, device=DEV), G[:, ki]])
            learn = float(torch.sqrt(torch.clamp(gv @ C @ gv, min=0.0)))
            learn_j = float(torch.sqrt(torch.clamp(gv @ Cj @ gv, min=0.0)))
            pred, sp = float(preds[ki]), float(stat[ki]); t_, st = float(tr[k]['truth']), float(tr[k]['stat_truth'])
            s0 = np.hypot(sp, st)
            r[k] = dict(pred=pred, learn=learn, stat_pred=sp, truth=t_, stat_truth=st,
                        z_without=(pred - t_)/s0, z_with=(pred - t_)/np.sqrt(s0**2 + learn**2), learn_joint=learn_j)
        return r
    W = {'average': w_pub, 'fit': w}
    variants = [(nm, wv, None) for nm, wv in W.items()]
    per, rows = {}, []
    for rid, th in zip(HELD, HTH):
        gg = gen_of(th); F = fref(th)
        vv = list(variants) + ([(nm + '_ownref', wv, ref_gen == gg) for nm, wv in W.items()] if PAIR == 'own' else [])
        rec = dict(rid=rid, gen=GEN[gg])
        for nm, wv, mask in vv:
            p = weights(F, wv, mask); pn = p.cpu().numpy()
            for o in OBS:
                if mask is None:
                    pp, nb = pulls(robs[o], pn, HOBS[(rid, o)], BINS[(rid, o)])
                else:
                    ro = robs[o][mask]; bb = make_bins(np.r_[ro, HOBS[(rid, o)]], o); pp, nb = pulls(ro, pn[mask], HOBS[(rid, o)], bb)
                wd = width_of(pp); nbu = len(pp)
                # the width divided by B instead of B - 1 (the paper's convention since the stats review), with the
                # number of bins this comparison kept
                per.setdefault(nm, {})[(rid, o)] = (wd, gg, wd*np.sqrt((nbu - 1)/nbu) if nbu > 1 else wd, nbu)
            rec[nm] = cover(F, p, TRUTH[rid])
        rows.append(rec); del F
    clos = {}
    for nm, d in per.items():
        vals = list(d.items())
        clos[nm] = dict(master=float(np.mean([v[0] for _, v in vals])),
                        master_B=float(np.mean([v[2] for _, v in vals])),
                        per_obs={o: float(np.mean([v[0] for (r, oo), v in vals if oo == o])) for o in OBS},
                        per_obs_B={o: float(np.mean([v[2] for (r, oo), v in vals if oo == o])) for o in OBS},
                        nbins_used={o: float(np.mean([v[3] for (r, oo), v in vals if oo == o])) for o in OBS},
                        per_gen={GEN[g]: float(np.mean([v[0] for _, v in vals if v[1] == g])) for g in range(3) if any(v[1] == g for _, v in vals)},
                        per_gen_B={GEN[g]: float(np.mean([v[2] for _, v in vals if v[1] == g])) for g in range(3) if any(v[1] == g for _, v in vals)},
                        per_run_obs={str(r): {o: float(d[(r, o)][0]) for o in OBS} for r in HELD},
                        per_run_nbins={str(r): {o: int(d[(r, o)][3]) for o in OBS} for r in HELD})
    out['closure'] = clos

    def summ(rr, nm):
        if not rr:
            return None
        return {k: dict(rms_z_without=float(np.sqrt(np.mean([q[nm][k]['z_without']**2 for q in rr]))),
                        rms_z_with=float(np.sqrt(np.mean([q[nm][k]['z_with']**2 for q in rr]))),
                        median_learn_over_stat=float(np.median([q[nm][k]['learn']/np.hypot(q[nm][k]['stat_pred'], q[nm][k]['stat_truth']) for q in rr])),
                        rms_rel_error=float(np.sqrt(np.mean([((q[nm][k]['pred'] - q[nm][k]['truth'])/q[nm][k]['truth'])**2 for q in rr]))),
                        rms_rel_band=float(np.sqrt(np.mean([(q[nm][k]['learn']/q[nm][k]['truth'])**2 for q in rr]))),
                        n_beyond2_with=int(sum(abs(q[nm][k]['z_with']) > 2 for q in rr)),
                        joint_band_ratio=[float(min(q[nm][k]['learn_joint']/q[nm][k]['learn'] for q in rr)),
                                          float(max(q[nm][k]['learn_joint']/q[nm][k]['learn'] for q in rr))])
                for k in KS}
    names = [nm for nm in rows[0] if nm not in ('rid', 'gen')]
    out['coverage'] = {nm: dict(all=summ(rows, nm), **{GEN[g]: summ([q for q in rows if q['gen'] == GEN[g]], nm) for g in range(3)}) for nm in names}
    out['points'] = rows
    if FR:
        frows = []
        for q in FR:
            th = np.asarray(q['theta'], np.float64); F = fref(th)
            frows.append(dict(rid=int(q['rid']), gen=GEN[gen_of(th)], average=cover(F, weights(F, w_pub), q))); del F
        out['fresh'] = dict(truth=FRESH, n_points=len(frows),
                            coverage={'average': dict(all=summ(frows, 'average'), **{GEN[g]: summ([q for q in frows if q['gen'] == GEN[g]], 'average') for g in range(3)})},
                            points=frows)
    out['seconds'] = time.time() - ts
    json.dump(out, open(f'{OUTD}/{name}.json', 'w'), indent=1)
    a = out['coverage']['average']['all']
    log(f'[{name}] closure avg {clos["average"]["master"]:.4f} fit {clos["fit"]["master"]:.3f}; rms z with band '
        + ' '.join(f'{k} {a[k]["rms_z_with"]:.2f}' for k in KS) + ' | band % ' + ' '.join(f'{100*a[k]["rms_rel_band"]:.3f}' for k in KS)
        + (f' | fresh rms z with ' + ' '.join(f'{k} {out["fresh"]["coverage"]["average"]["all"][k]["rms_z_with"]:.2f}' for k in KS) if FR else ''))
    del AEs
    if DEV != 'cpu':
        torch.cuda.empty_cache()
log('all specs done')
