#!/usr/bin/env python3
"""The data of Fig. 4: one mixture of three generators against the three models trained on one generator each.

    python mixture_vs_single.py single <sherpa|herwig|pythia>   the model of one generator, on its own reference sample
    python mixture_vs_single.py mixture <i> <n>                 the mixture on the reserved events of every n-th training run
    python mixture_vs_single.py merge                           both into mixture_vs_single.npz

Every step histograms three observables (thrust, baryon count, ratio of the light to the heavy hemisphere mass) with the
weights of all parameter points of one generator: its default tune and its 24 independent points. The reserved events are
the fifth of each training run that no network has seen, 16,000 per run, 1.728e7 in all. They are read run by run and only
histograms are kept. `figs_paper.py generators` draws the figure. Paths are those of the paper's run on Symmetry."""
import json, multiprocessing as mp, os, sys, time
sys.path.insert(0, '/mnt/beegfs/bassi/reweighting/lmx_runs/sec5_checks')      # analysis/g3/app/sec5_checks
ARG, sys.argv = sys.argv[1:], ['x', '1']
import numpy as np
import direct                                                               # the parameter points of the independent runs
from s5common import R, EXPORT, L, bands
from gentune import head as single_head
RUN = R + '/lmx_runs/pythia/run'; sys.path.insert(0, RUN); import beam_photons

GEN = ('sherpa', 'herwig', 'pythia'); MODELS = RUN + '/output/models'
OLD, NEW = R + '/lmx_phaseB/accel/new/maxent_code/output/models', R + '/lmx_runs/maxent_code/output/models'
SINGLE = dict(sherpa=(OLD + '/E_P2v3fullfac0_cond.npz', NEW + '/E_P2v3fullfac0_ref.npz'),      # network, reference sample
              herwig=(OLD + '/F_P2v3fullfac0_cond.npz', NEW + '/F_P2v3fullfac0_ref.npz'),
              pythia=(MODELS + '/P_PS9s0_cond.npz', MODELS + '/P_PS9s0_ref.npz'))
DATA = RUN + '/data_g3_f320_nb'                                             # the 1080 training runs
PRIOR = R + '/lmx_runs/figs_new/data119/envelope_test_G3X9s0_full_lin.npz'  # lo, hi: the prior ranges
OUT = os.environ.get('OUT', R + '/lmx_runs/figs_new/plan/mixture_vs_single'); NW = int(os.environ.get('SLURM_CPUS_PER_TASK', 8))

# ---- observables and histograms ----
LO, HI = bands.PAPER_THRUST_BINS; NB = np.array([-.5, 1.5, 3.5, 5.5, 1e9]); NE = (len(LO) + 1, 4, 10)      # thrust: last column outside


def mass_ratio(P, M):
    """rho_L/rho_H without the beam photons, about the thrust axis refined on the remaining particles."""
    M = M & ~beam_photons.beam_photon_mask(P, M); E = P[..., 0]*M; E = E/E.sum(1, keepdims=True)
    p = np.sqrt(np.maximum(E*E - M*(10**P[..., 3]/91.2)**2, 0)); c = np.clip(P[..., 1], -1, 1); s = np.sqrt(1 - c*c)
    v = np.stack([p*s*np.cos(P[..., 2]), p*s*np.sin(P[..., 2]), p*c], -1); n = np.tile([0., 0, 1], (len(P), 1))
    for _ in range(8):
        m = np.einsum('ni,nij->nj', np.sign(np.einsum('nij,nj->ni', v, n)), v); n = m/np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-30)
    up = np.einsum('nij,nj->ni', v, n) > 0
    a, b = (np.maximum((E*k).sum(1)**2 - ((v*k[..., None]).sum(1)**2).sum(1), 0) for k in (up, ~up))
    return np.minimum(a, b)/np.maximum(np.maximum(a, b), 1e-30)


def bins(tau, nb, r):
    b = bands.bin_index(tau, LO, HI); return np.where(b >= 0, b, len(LO)), np.digitize(nb, NB) - 1, np.clip((r*10).astype(int), 0, 9)


def sums(ix, w):
    """Sums of w and of w^2 per bin, for every parameter point (column of w), and the totals."""
    f = lambda x: np.stack([np.concatenate([np.bincount(i, x[:, t], n) for i, n in zip(ix, NE)]) for t in range(x.shape[1])])
    return f(w), f(w*w), w.sum(0), (w*w).sum(0)


def fractions(s1, s2, W, W2):
    """Fraction of the events in each bin and its variance, for weights normalized to one."""
    y = s1/W[:, None]; return y, s2/W[:, None]**2*(1 - 2*y) + y*y*(W2/W**2)[:, None]


def points():
    """(name, generator, parameters): the three default tunes, then the 24 independent points of each generator."""
    return sorted(direct.points(), key=lambda t: not t[0].startswith('default_'))


def chunks(n, k=5000): return [slice(i, i + k) for i in range(0, n, k)]


# ---- the model of one generator ----
def _ratio(i): return mass_ratio(G['P'][i].astype(np.float64), G['M'][i])


def single(g):
    P = [t for t in points() if t[1] == g]; net, ref = SINGLE[g]; z = np.load(ref); G.update(P=z['particles'], M=z['mask'])
    with mp.get_context('fork').Pool(NW) as pool: r = np.concatenate(pool.map(_ratio, chunks(len(G['M']))))
    ix = bins(z['1_minus_thrust'], z['nbaryon'].astype(float), r); hd = single_head.load_head(net); A = hd.pack(np.load(net)['AE'])
    B = np.stack([hd.bcat(t[2]) for t in P], 1)/hd.ENS/hd.T; f = np.concatenate([A[i].astype(np.float64) @ B for i in chunks(len(A), 200000)])
    y, v = fractions(*sums(ix, np.exp(f - f.max(0)))); np.savez(f'{OUT}/single_{g}.npz', name=[t[0] for t in P], y=y, v=v, n=len(A)); print(g, len(A), 'events')


# ---- the mixture on the reserved events ----
def network():
    """The event network of the four members: per-particle layers, event layers, scale of the sum, and the input scaling."""
    import torch
    s = torch.load(MODELS + '/MIXG3X9s0_trunk.pt', map_location='cpu', weights_only=False); z = np.load(EXPORT)
    lay = lambda m, p: [(m[f'{p}.{i}.weight'].float(), m[f'{p}.{i}.bias'].float()) for i in sorted(int(k.split('.')[1]) for k in m if k.startswith(p + '.') and k.endswith('.weight'))]
    t = lambda k: torch.as_tensor(z[k]).float().reshape(-1)
    return [(lay(m, 'phi'), lay(m, 'A'), float(c)) for m, c in zip(s['models'], z['emb_scale_used'])], t('feat_mu'), t('feat_sd')


def event_functions(P, M, net):
    """a(Phi) of the four members side by side."""
    import torch
    act = torch.nn.functional.silu; members, mu, sd = net; out = []; c, x = P[..., 1], P[..., 0]
    F = np.stack([c, P[..., 2], np.log(np.clip(x, 1e-6, None)), np.log(np.clip(1 - c**2 + 1e-6, 1e-6, None)), P[..., 3], P[..., 4], P[..., 5]], -1)
    F = (F*M[..., None]).astype(np.float32).astype(np.float16).astype(np.float32)          # the precision of the training inputs
    with torch.no_grad():
        for i in chunks(len(P), 2000):
            m = M[i]; f = (torch.from_numpy(F[i][m]) - mu)/sd; ev = torch.from_numpy(np.nonzero(m)[0]); r = []
            for phi, A, scale in members:
                h = f
                for W, b in phi: h = act(h @ W.T + b)
                h = torch.zeros(len(m), h.shape[1]).index_add_(0, ev, h)/scale
                for j, (W, b) in enumerate(A): h = h @ W.T + b; h = act(h) if j < len(A) - 1 else h
                r.append(h)
            out.append(torch.cat(r, 1).numpy())
    return np.concatenate(out).astype(np.float64)


def one_run(rid):
    import torch
    torch.set_num_threads(1); q = G['split'][f'fit_{rid}']; f = f'{DATA}/shapes_run_{rid:04d}.csv'; assert len(q) == 16000
    tau = np.loadtxt(f, delimiter=',', skiprows=1, usecols=open(f).readline().strip().split(',').index('1_minus_thrust'))[q]
    z = np.load(f'{DATA}/particles_full_{rid:04d}.npz'); P, M = z['particles'][q], z['mask'][q].astype(bool)
    r = np.concatenate([mass_ratio(P[i].astype(np.float64), M[i]) for i in chunks(len(P))])
    return sums(bins(tau, z['nbaryon'][q].astype(float), r), np.exp(event_functions(P, M, G['net']) @ G['B']))


def mixture(i, n):
    mix = L.Mixture(EXPORT); runs = [m['rid'] for m in json.load(open(DATA + '/meta.json'))['train']]; assert len(runs) == 1080
    G.update(net=network(), split=dict(np.load(MODELS + '/MIXG3X9s0_fitsplit.npz')), B=np.stack([mix.heads[g].bcat(t) for _, g, t in points()], 1)/mix.ENS/mix.T)
    with mp.get_context('fork').Pool(NW, maxtasksperchild=8) as pool: s = pool.map(one_run, runs[i::n], chunksize=1)
    np.savez(f'{OUT}/mixture_{i}.npz', of=n, runs=runs[i::n], **{k: sum(a[j] for a in s) for j, k in enumerate(('s1', 's2', 'W', 'W2'))}); print(len(s), 'runs')


def merge():
    P = points(); s = {g: np.load(f'{OUT}/single_{g}.npz') for g in GEN}; n = int(np.load(OUT + '/mixture_0.npz')['of'])
    m = [np.load(f'{OUT}/mixture_{i}.npz') for i in range(n)]; assert len(set(np.concatenate([a['runs'] for a in m]).tolist())) == 1080
    row = {str(k): (s[g]['y'][i], s[g]['v'][i]) for g in GEN for i, k in enumerate(s[g]['name'])}; e = np.load(PRIOR)
    lo, hi = ({g: e[k][8*i:8*i + 8] for i, g in enumerate(GEN)} for k in ('lo', 'hi')); y, v = fractions(*(sum(a[k] for a in m) for k in ('s1', 's2', 'W', 'W2')))
    np.savez(OUT + '/mixture_vs_single.npz', name=[t[0] for t in P], gen=[t[1] for t in P], theta=np.array([t[2] for t in P]),
             inside=[bool(np.all((t[2] >= lo[t[1]] - 1e-9) & (t[2] <= hi[t[1]] + 1e-9))) for t in P], single_y=np.array([row[t[0]][0] for t in P]),
             single_v=np.array([row[t[0]][1] for t in P]), mix_y=y, mix_v=v, mix_n=1080*16000, thr_lo=LO, thr_hi=HI, NE=NE)
    print('wrote', OUT + '/mixture_vs_single.npz')
    if os.environ.get('CHECK'):
        a, b = np.load(OUT + '/mixture_vs_single.npz'), np.load(os.environ['CHECK'])
        assert all((a[k] == b[k]).all() for k in ('name', 'gen', 'inside', 'NE')); print('largest difference from', os.environ['CHECK'], {k: float(np.abs(a[k] - b[k]).max()) for k in ('single_y', 'single_v', 'mix_y', 'mix_v')})


G = {}
if __name__ == '__main__':
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); step = dict(single=single, mixture=lambda i, n: mixture(int(i), int(n)), merge=merge)[ARG[0]]; step(*ARG[1:]); print('DONE', round(time.time() - t0), 's')
