#!/usr/bin/env python3
"""Cost of the generator weights at a new parameter point (Sec. 3.6, Fig. cost) at THREE generators: the G3X9 mixture
(Sherpa, Herwig, Pythia; 26 parameters) on its reference sample of 1.72M events (REF_TOTAL 1.725e6). g3sec3/dctr
version of lmx_runs/maxent_code/bench_cost_final.py (md5 4cb598d0, BENCH_MIX=linear), the same sections, timings and
output keys, for G = 3:

The linear mixture sum_g xi_g <O>_g(theta_g), xi = (1 - x_H - x_P, x_H, x_P): a point needs every generator's weights
at its own parameters, each normalized and, in a fit step, tilted on its own; the derivatives of one prediction are
one backward pass from the cotangents of all three (the shares enter only through the mixing of the predictions).
Each design is an ensemble of four networks:

  factorized     l_g = <a(Phi), b_g(theta_g)>: a(Phi) computed once and stored, three inner products per event (the
                 G3X9s0 export, evaluated by directlib3.Model3 as in a fit)
  concatenation  labelled DCTR (r2_ladder.ConcatGeo3Mixture): one network g sees each generator's own parameters,
                 zero-padded to the largest block, with a three-label one-hot, appended to every particle, so every
                 new theta needs the whole network on every particle, once per generator
  separate       separate DCTR: one ConcatPFN per generator on its own parameters, no label; the same passes
  late           concat_baseline.LatePFN with the padded block and label (r2_ladder.LateGeo3Mixture): the pooled
                 features computed once and stored, the downstream network on every event, once per generator

Timed as the median over BENCH_REPS repeats after one warm-up (the two DCTR designs: BENCH_EARLY_REPS, BENCH_EARLY_WARMUP):
  (c) the one-time pass that fills each design's store, and the memory each design keeps;
  (a) the weights of every reference event at a new theta (all three generators);
  (n) the network part of a fit step: the logits and their gradient for fixed random cotangents (one per generator);
  (g) on the GPU, a gradient check of each design against central finite differences in float64, with the labelled
      gradient missing one network as a control the check must reject;
  (b) on the CPU, one fit step (directlib3.Model3.chi2_lin3_at: each generator tilted to the windowed thrust moments,
      the chi^2 of the mixture to ALEPH, DELPHI, OPAL and the L3 multiplicity, and its gradient in the 26 parameters)
      for the factorized and late designs, and the part that is the same for every design (logits fixed).
The DCTR networks are timed in their fastest form (particles packed, pooled features kept for the gradient). The DCTR
and late networks have untrained weights drawn with a fixed seed (the cost does not depend on them). Writes
output/bench_final_<device>_<threads>_lin.json (the names figs_r8.py cost() reads with BENCH_DIR) after every section,
with generators = 3.

    BENCH_DEVICE=cpu BENCH_THREADS=4 BENCH_EARLY_REPS=1 BENCH_EARLY_WARMUP=0 python bench_cost_g3.py
    BENCH_DEVICE=cuda BENCH_THREADS=12 python bench_cost_g3.py
BENCH_EXPORT, BENCH_REF (observables) and BENCH_PARTICLES override the files; BENCH_NEV (tests only) keeps the first
BENCH_NEV reference events; BENCH_SKIP takes c, early (both DCTR designs), separate, b, b_early.
"""
import os, sys, json, time, copy
os.environ.setdefault('LADDER_ACT', 'silu')            # the activation the networks are trained with
import numpy as np, torch
sys.path.insert(0, '.')
from directlib3 import Model, at_corner                # sets the default dtype to float64, as in the fit
from r2_ladder import build_feats, CondPFN, ConcatPFN
from concat_baseline import LatePFN

G = 3
DEV = os.environ.get('BENCH_DEVICE', 'cpu'); THREADS = int(os.environ.get('BENCH_THREADS', '4'))
REPS = int(os.environ.get('BENCH_REPS', '5')); CHUNK = int(os.environ.get('BENCH_CHUNK', '2000000'))
SKIP = set(os.environ.get('BENCH_SKIP', '').split(',')) | {'b_early'}
EARLY_REPS = int(os.environ.get('BENCH_EARLY_REPS', str(max(1, REPS - 2) if DEV == 'cpu' else REPS)))
EARLY_WARM = os.environ.get('BENCH_EARLY_WARMUP', '1') == '1'
GRADCHECK = os.environ.get('BENCH_GRADCHECK', '1' if DEV == 'cuda' else '0') == '1'
MODELS = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run/output/models'
TAG = os.environ.get('BENCH_TAG', 'MIXG3X9s0')
EXPORT = os.environ.get('BENCH_EXPORT', f'{MODELS}/{TAG}_cond.npz')
REF = os.environ.get('BENCH_REF', '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/inputs/reference_G3X9s0.npz')
PART = os.environ.get('BENCH_PARTICLES', f'{MODELS}/{TAG}_ref.npz')
GRID = os.environ.get('TARGETS_GRID', 'output/thrust_targets_nlo_point.npz')
torch.set_num_threads(THREADS)
torch.manual_seed(int(os.environ.get('BENCH_SEED', '0')))      # the untrained weights, for a reproducible record
f32 = torch.float32
OUT = os.environ.get('BENCH_OUT', f'output/bench_final_{DEV}_{THREADS}_lin.json')
NEV = int(os.environ.get('BENCH_NEV', '0'))
res = dict(mix='linear', generators=G, device=DEV, threads=THREADS, reps=REPS, early_reps=EARLY_REPS,
           early_warmup=EARLY_WARM, host=os.uname().nodename, model=TAG, export=EXPORT, ref=REF, particles=PART,
           grid=GRID, skip=sorted(x for x in SKIP if x), torch=torch.__version__)
if DEV == 'cuda':
    res['gpu'] = torch.cuda.get_device_name(0)
else:
    try:
        res['cpu'] = [l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]
    except Exception:
        pass
def save():
    json.dump(res, open(OUT, 'w'), indent=1)

def timed(fn, reps=REPS, warm=True):
    """median wall time of fn() over reps calls, after one warm-up call unless warm is False"""
    sync = DEV == 'cuda'
    if warm:
        fn()
    if sync: torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn()
        if sync: torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), [float(x) for x in ts]

# ---- the reference sample, the fit model and the networks -----------------------------------------
M = Model('MIX', export=EXPORT, ref=REF, first_bin=0.05, floor_rel=0.002, a0_stride=1, ae_dtype='float32', grid=GRID)
assert M.kind == 'mixture3' and M.mix_form == 'geometric', (M.kind, M.mix_form)
if NEV:                                         # tests only: the first NEV events, every per-event array cut the same way
    M.AE = M.AE[:, :NEV].contiguous(); M.N = NEV
    M.thr, M.nch = M.thr[:NEV], M.nch[:NEV]; M.extra = {k: v[:NEV] for k, v in M.extra.items()}
    M.inwin = M.inwin[:NEV]; M.IW = torch.from_numpy(np.where(M.inwin)[0]); M.MW = torch.from_numpy(M.funs(M.thr[M.inwin]))
    M.NCHT = torch.from_numpy(M.nch); M.THRT = torch.from_numpy(M.thr)
    for x_ in M.exp:
        ins = x_['ins'].numpy(); k_ = ins < NEV
        x_['ins'] = torch.from_numpy(ins[k_]); x_['idx'] = x_['idx'][torch.from_numpy(k_)]
    res['n_events_test'] = NEV
assert np.allclose(M.NORM[-2:], [[0.5, 0.5], [0.5, 0.5]]), M.NORM[-2:]   # the shares x = 0.5 + 0.5 u
N, NT, ENS, T = M.N, M.NT, M.ENS, M.T
SIZES = (M.NS, M.NH, M.NP); OFF = (0, M.NS, M.NS + M.NH); NETS = (M.NET_S, M.NET_H, M.NET_P)
c = np.load(EXPORT)
mu, sd = torch.tensor(c['feat_mu'], dtype=f32), torch.tensor(c['feat_sd'], dtype=f32)
r = np.load(PART)
t0 = time.perf_counter()
feats, mask = build_feats(r['particles'][:NEV or None], r['mask'][:NEV or None], True)     # (N, 100, 7), (N, 100)
assert len(mask) == N, (len(mask), N)
real = mask.bool(); EV = torch.nonzero(real, as_tuple=True)[0]            # event index of every real particle
FP = ((feats[real] - mu)/sd).to(f32)                                      # packed, standardized particles
del feats, r
res['n_events'], res['n_particles'] = int(N), int(len(FP)); res['prep_seconds'] = time.perf_counter() - t0
print(f'{N} events, {len(FP)} particles ({len(FP)/N:.1f} per event), d={NT} ({"+".join(map(str, SIZES))}+2), '
      f'K={M.K}, device {DEV}, {THREADS} threads', flush=True)
FPd, EVd = FP.to(DEV), EV.to(DEV)
NPAD = max(SIZES); NARG = NPAD + G                       # a generator's parameters, zero-padded, and its label

def frozen(m):
    m.eval(); m.emb_auto = False; m.emb_scale = 1.0     # a fixed constant, as after training
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(DEV)

def args(u):
    """the inputs of each generator at standardized parameters u: its own block, zero-padded, with its label (as
    ConcatGeo3Mixture), and the shares"""
    out = []
    for g in range(G):
        lab = u.new_zeros(G); lab[g] = 1
        out.append(torch.cat([u[OFF[g]:OFF[g] + SIZES[g]], u.new_zeros(NPAD - SIZES[g]), lab]))
    xH, xP = (0.5 + 0.5*u[-2]).clamp(0.0, 1.0), (0.5 + 0.5*u[-1]).clamp(0.0, 1.0)
    return out, (1 - xH - xP, xH, xP)

def args_sep(u):
    """separate networks: each generator's own block alone"""
    return [u[OFF[g]:OFF[g] + SIZES[g]] for g in range(G)], None

# ---- the DCTR networks: the whole network on every particle, once per generator --------------------
class Concat:
    """A DCTR design on the packed particles X. members[i][g] is member i's network for generator g (the same network
    for every g in the labelled design). The logits at u keep the pooled features of every network and generator, and
    the gradient starts from them: the head directly, then one pass of the per-particle network with its derivative,
    chunked over particles so that no graph over all particles is kept."""
    def __init__(s, members, X, argf):
        s.members, s.X, s.argf, s.keep, s.u = members, X, argf, {}, None

    def pooled(s, m, a):
        E = torch.zeros(N, m.head[0].in_features, dtype=s.X.dtype, device=DEV)
        for i in range(0, len(s.X), CHUNK):
            x = s.X[i:i+CHUNK]
            E.index_add_(0, EVd[i:i+CHUNK], m.phi(torch.cat([x, a.expand(len(x), len(a))], 1)))
        return E

    def logit_lin(s, u):
        """every generator's logits (l_S, l_H, l_P)"""
        u = u.to(s.X.dtype); A, _ = s.argf(u)
        s.keep.clear(); out = [0]*G
        with torch.no_grad():
            for i, nets in enumerate(s.members):
                Es = [s.pooled(nets[g], A[g]) for g in range(G)]
                s.keep[i] = Es
                for g in range(G):
                    out[g] = out[g] + nets[g].head(Es[g]).squeeze(-1)
        s.u = u.detach().clone()
        return [o/ENS/T for o in out]

    def vjp(s, u, gs, members=None):
        """d/du of sum_g sum_e gs[g]_e l_g,e (members: the networks to include, all by default)"""
        u = u.to(s.X.dtype); gs = [x.to(s.X.dtype) for x in gs]
        if s.u is None or not torch.equal(s.u, u):
            s.logit_lin(u)
        with torch.enable_grad():
            A, _ = s.argf(u)
            gu = torch.zeros(NT, dtype=s.X.dtype, device=DEV)
            for i in (range(len(s.members)) if members is None else members):
                nets = s.members[i]
                Es = [E.detach().requires_grad_(True) for E in s.keep[i]]
                tot = sum(nets[g].head(Es[g]).squeeze(-1) @ gs[g] for g in range(G))
                gE = torch.autograd.grad(tot, Es)
                for g in range(G):
                    a = A[g]; ga = torch.zeros(len(a), dtype=s.X.dtype, device=DEV)
                    for j in range(0, len(s.X), CHUNK):
                        x = s.X[j:j+CHUNK]; aa = a.detach().clone().requires_grad_(True)
                        h = nets[g].phi(torch.cat([x, aa.expand(len(x), len(a))], 1))
                        ga += torch.autograd.grad((h*gE[g][EVd[j:j+CHUNK]]).sum(), [aa])[0]
                    gu[OFF[g]:OFF[g] + SIZES[g]] += ga[:SIZES[g]]
            return gu/ENS/T

    def release(s):
        s.keep.clear(); s.u = None

lab_nets = [frozen(ConcatPFN(FP.shape[1], NARG).to(f32)) for _ in range(ENS)]
early = Concat([[m]*G for m in lab_nets], FPd, args)
sep = Concat([[frozen(ConcatPFN(FP.shape[1], SIZES[g]).to(f32)) for g in range(G)] for _ in range(ENS)], FPd, args_sep)
late = [frozen(LatePFN(FP.shape[1], NARG).to(f32)) for _ in range(ENS)]
nw = lambda m: sum(p.numel() for p in m.parameters())
res['weights_per_network'] = dict(concatenation=nw(lab_nets[0]), late=nw(late[0]),
                                  separate=[nw(m) for m in sep.members[0]])

# ---- the late network: the pooled features once, the downstream network on every event ----------
def pooled_once(m):
    E = torch.zeros(N, m.head[0].in_features - NARG, dtype=f32, device=DEV)
    with torch.no_grad():
        for i in range(0, len(FPd), CHUNK):
            E.index_add_(0, EVd[i:i+CHUNK], m.phi(FPd[i:i+CHUNK]))
    return E

def late_logit_lin(u, P, members=None, only=None):
    """every generator's logits, or the one generator g = only"""
    A, _ = args(u); nets = late if members is None else members
    one = lambda a: sum(m.head(torch.cat([p, a.expand(N, NARG)], 1)).squeeze(-1) for m, p in zip(nets, P))/ENS/T
    return one(A[only]) if only is not None else [one(a) for a in A]

# ---- the factorized network on the device, the arithmetic of directlib3.Model.logit ---------------
AEd = M.AE.to(DEV) if DEV != 'cpu' else M.AE
def fact_logit_lin(theta, AE=None):
    """every generator's logits, one inner product per event and generator"""
    AE = AEd if AE is None else AE
    tn = (theta - M.CEN.to(theta))/M.HW.to(theta); out = [0]*G
    for m in range(ENS):
        for g in range(G):
            bg = M._mlp([(W.to(theta), b.to(theta)) for W, b in NETS[g][m]], tn[OFF[g]:OFF[g] + SIZES[g]])
            out[g] = out[g] + (AE[m] @ bg.to(AE.dtype)).double()
    return [o/ENS/T for o in out]

# ---- (c) one-time passes and memory ---------------------------------------------------------------
gb = lambda x: x.numel()*x.element_size()/1e9
store = {}
if 'c' not in SKIP:
    trunk = [CondPFN(FP.shape[1], NT, K=M.K).to(f32).to(DEV).eval() for _ in range(ENS)]
    def fill_factorized():
        with torch.no_grad():
            for m in trunk:
                E = torch.zeros(N, m.latent, dtype=f32, device=DEV)
                for i in range(0, len(FPd), CHUNK):
                    E.index_add_(0, EVd[i:i+CHUNK], m.phi(FPd[i:i+CHUNK]))
                m.A(E)
    t_fact, _ = timed(fill_factorized, reps=1)
    del trunk
    t_late, _ = timed(lambda: store.__setitem__('P', [pooled_once(m) for m in late]), reps=1)
    res['one_time_seconds'] = dict(factorized=t_fact, late=t_late, concatenation=0.0, separate=0.0)
P = store.get('P') or [pooled_once(m) for m in late]
res['store_GB'] = dict(factorized=gb(M.AE), late=sum(gb(p) for p in P), concatenation_particles=gb(FP) + gb(EV),
                       concatenation_kept_features=G*ENS*N*lab_nets[0].head[0].in_features*4/1e9)
print('one-time [s] and memory [GB]:', res.get('one_time_seconds'), res['store_GB'], flush=True)
save()

# ---- (a) the weights at a new parameter point ------------------------------------------------------
rng = np.random.default_rng(1)
u_np = rng.uniform(-0.8, 0.8, NT)
u_np[-2:] = -0.5                                  # inside the simplex: shares (1/2, 1/4, 1/4)
th = torch.tensor(M.CEN.numpy() + M.HW.numpy()*u_np); u = torch.tensor(u_np, dtype=f32, device=DEV)
a = {}
# on the CPU the fit's own code (directlib3.Model.logit at each corner), on the GPU the same arithmetic on the device
a['factorized'] = (timed(lambda: [M.logit(at_corner(th, g)) for g in range(G)]) if DEV == 'cpu'
                   else timed(lambda: fact_logit_lin(th.to(DEV))))
with torch.no_grad():
    a['late'] = timed(lambda: late_logit_lin(u, P))
if 'early' not in SKIP:
    a['concatenation'] = timed(lambda: early.logit_lin(u), reps=EARLY_REPS, warm=EARLY_WARM); early.release()
    if 'separate' not in SKIP:
        a['separate'] = timed(lambda: sep.logit_lin(u), reps=EARLY_REPS, warm=EARLY_WARM); sep.release()
res['a_weights_seconds'] = {k: v[0] for k, v in a.items()}; res['a_all'] = {k: v[1] for k, v in a.items()}
print('(a) weights at a new point [s]:', res['a_weights_seconds'], flush=True)
save()

# ---- (n) the network part of a fit step: the logits and their gradient for given cotangents -------
gs = [torch.tensor(rng.normal(size=N), dtype=f32, device=DEV) for _ in range(G)]   # the cotangent of each l_g
def n_fact():
    t = th.to(DEV).clone().requires_grad_(True)
    sum(l.to(f32) @ gg for l, gg in zip(fact_logit_lin(t), gs)).backward()
def n_late():
    uu = u.clone().requires_grad_(True)
    sum(l @ gg for l, gg in zip(late_logit_lin(uu, P), gs)).backward()
def n_dctr(D):
    def f():
        D.logit_lin(u); D.vjp(u, gs)
    return f
n = {'factorized': timed(n_fact), 'late': timed(n_late)}
if 'early' not in SKIP:
    n['concatenation'] = timed(n_dctr(early), reps=EARLY_REPS, warm=EARLY_WARM); early.release()
    if 'separate' not in SKIP:
        n['separate'] = timed(n_dctr(sep), reps=EARLY_REPS, warm=EARLY_WARM); sep.release()
res['n_network_step_seconds'] = {k: v[0] for k, v in n.items()}; res['n_all'] = {k: v[1] for k, v in n.items()}
print('(n) logits and gradient [s]:', res['n_network_step_seconds'], flush=True)
save()

# ---- (g) gradient check against central finite differences ----------------------------------------
def gradcheck():
    """each design's gradient code against a finite difference along a random direction, on float64 copies of the
    networks and stores (Richardson combination of central differences at EPS and EPS/2), as bench_cost_final.py"""
    v = torch.tensor(rng.normal(size=NT), dtype=torch.float64, device=DEV); v[-2:] = 0; v /= v.norm(); EPS = 1e-3
    gsd = [x.double() for x in gs]; u64 = u.double()
    def fd(F):
        with torch.no_grad():
            D = lambda h: float((F(u64 + h*v) - F(u64 - h*v))/(2*h))
            return (4*D(EPS/2) - D(EPS))/3
    chk = {}
    dot = lambda ls: sum(l @ gg for l, gg in zip(ls, gsd))
    AE64 = AEd.double(); CEN, HW = M.CEN.to(DEV), M.HW.to(DEV)
    th_of = lambda x: CEN + HW*x
    t = th_of(u64).clone().requires_grad_(True); dot(fact_logit_lin(t, AE64)).backward()
    chk['factorized'] = (float(t.grad @ (HW*v)), fd(lambda x: dot(fact_logit_lin(th_of(x), AE64))))
    del AE64
    late64 = [copy.deepcopy(m).double() for m in late]; P64 = [p.double() for p in P]
    uu = u64.clone().requires_grad_(True); dot(late_logit_lin(uu, P64, late64)).backward()
    chk['late'] = (float(uu.grad @ v), fd(lambda x: dot(late_logit_lin(x, P64, late64))))
    del late64, P64
    if 'early' not in SKIP:
        X64 = FPd.double()
        cat64 = Concat([[copy.deepcopy(m).double()]*G for m in lab_nets], X64, args)
        fe = fd(lambda x: dot(cat64.logit_lin(x)))
        chk['concatenation'] = (float(cat64.vjp(u64, gsd) @ v), fe)
        chk['control_concatenation_one_network_left_out'] = (float(cat64.vjp(u64, gsd, members=range(ENS - 1)) @ v), fe)
        del cat64
        if 'separate' not in SKIP:
            sep64 = Concat([[copy.deepcopy(m).double() for m in nets] for nets in sep.members], X64, args_sep)
            chk['separate'] = (float(sep64.vjp(u64, gsd) @ v), fd(lambda x: dot(sep64.logit_lin(x))))
            del sep64
        del X64
    res['gradcheck'] = {k: dict(gradient=x, finite_difference=y, rel_diff=abs(x - y)/max(abs(y), 1e-12),
                                passes=abs(x - y)/max(abs(y), 1e-12) < 1e-3) for k, (x, y) in chk.items()}
    ctrl = res['gradcheck'].get('control_concatenation_one_network_left_out')
    res['gradcheck_ok'] = (all(x['passes'] for k, x in res['gradcheck'].items() if not k.startswith('control'))
                           and (ctrl is None or not ctrl['passes']))
    print('(g) gradient check (float64):', {k: f"{x['rel_diff']:.1e}" for k, x in res['gradcheck'].items()},
          'OK' if res['gradcheck_ok'] else 'FAILED', flush=True)
if GRADCHECK:
    try:                                       # a failure here must not cost the fit-step timing below
        gradcheck()
    except Exception as e:
        res['gradcheck_error'] = repr(e); print('(g) gradient check raised', repr(e), flush=True)
    save()

# ---- (b) one fit step through directlib3, CPU only: the chi^2 and its gradient, moments imposed ---
if DEV == 'cpu' and 'b' not in SKIP:
    u0 = rng.uniform(-0.5, 0.5, NT); u0[-2:] = -0.5
    step = M.chi2_lin3_at                                          # every generator tilted, the mixture's chi^2
    b = {'factorized': timed(lambda: step(u0, 0, 0, None, grad=True))}
    def with_logit(fn):
        orig = M.logit; M.logit = fn
        try:
            return timed(lambda: step(u0, 0, 0, None, grad=True))
        finally:
            M.logit = orig
    def gen_of(theta):                                             # the corner the head is called at (at_corner)
        xH, xP = float(theta[-2]), float(theta[-1])
        return 1 if xH > 0.5 else 2 if xP > 0.5 else 0
    b['late'] = with_logit(lambda theta: late_logit_lin(((theta - M.CEN)/M.HW).to(f32), P, only=gen_of(theta)).double())
    res['b_fit_step_seconds'] = {k: v[0] for k, v in b.items()}; res['b_all'] = {k: v[1] for k, v in b.items()}
    th0 = torch.tensor(M.CEN.numpy() + M.HW.numpy()*u0)
    lg = [x_.detach() for x_ in fact_logit_lin(th0)]
    def rest():
        orig = M.logit
        M.logit = lambda theta: lg[gen_of(theta)].clone() + 0*theta.sum()   # no network, gradient defined
        try:
            step(u0, 0, 0, None, grad=True)
        finally:
            M.logit = orig
    res['b_tilt_and_chi2_seconds'] = timed(rest)[0]
    print('(b) fit step [s]:', res['b_fit_step_seconds'], ' tilt and chi2 alone:', res['b_tilt_and_chi2_seconds'], flush=True)

save(); print('wrote', OUT)
