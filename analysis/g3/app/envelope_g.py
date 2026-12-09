#!/usr/bin/env python3
"""The envelope tests of App. C (prior only: generator parameters and learning) for a mixture of G generators:
maxent_code/envelope_test.py (MIX=linear) written for G generators in numpy on gentune (lmx_pythia, app/).

The prediction at theta is the linear mixture sum_g xi_g y_g(theta_g), each generator from its own network at its
own parameters (g3lib.Mixture), the 69 predictions of envelope_test.py before the calculation is imposed: the seven
means, DELPHI's thrust distribution (fractions of all events over the bin width), the charged multiplicity and the
heavy-jet mass. The calculation is not imposed here: the paper's application is the rate-and-shape prescription
(rate_shape_g.py), and the envelope numbers of the paper (App. C, \\Env*) are all prior only. The files keep the keys
of envelope_test.py for that side (the 'before/...' comparisons; no 'after/...').

BOX (g3lib.box): full (every generator over its trained box), tune (a third of each width around the default tunes),
each with the shares drawn from the prior (g3lib.fold); <box>_<generator> one generator alone (its corner). At the centre m of the
box (the defaults for tune, the box centre for full; the shares at the centre of the simplex) each generator's
predictions y_g, their slopes J_g in its own parameters (the network differentiated exactly, g3lib.GenHead.bjac) and
in the learning weights (the WiFi basis), and
  lin_flat  sum_gh Cov(xi_g, xi_h) y_g y_h^T + sum_g E[xi_g^2] J_g diag((hi - lo)^2/12) J_g^T
  lin_z     the same with every flat variance replaced by ((hi - lo) phi(0))^2, i.e. times 6/pi, the shares too
  learn     sum_gh E[xi_g xi_h] J_g^omega C J_h^omega^T;  learn_mid the same with xi at the centre
with the moments of the prior (g3lib.dirichlet, total concentration two), which are directlib.mix_cov's at G = 2. The draws are exact: every
generator reweighted at each draw (with the drawn learning weights omega = w_at + N(0, C)) and mixed. Draw sets:
joint (theta and omega), theta, omega (theta and xi at the centre). NREF more joint draws on request. The random
stream is envelope_test.py's (the calculation draws are taken and not used), so at G = 2 the draws are the published
ones. Bootstrap SEs, correlation and generalized-eigenvalue comparisons as envelope_test.compare.

    python envelope_g.py --export E --reference R [--ae A] --wifi W --targets T --box full --nref 1000 --out PREFIX
Writes PREFIX.json and PREFIX.npz.
"""
import argparse, json, multiprocessing as mp, os, sys, time, resource
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g3lib as L
from gentune.maxent import load_targets, logsumexp

STATE = {}


def node_draws(mix, central, box, n, seed, ncalc=5, scale=1/3, gen=None):
    """The draws of a box as envelope_test.draws (theta and the learning-weight normals; the calculation normals
    taken from the stream and dropped): dict(U, TH, ZW, lo, hi) plus the state to continue the stream."""
    kind, _, g = box.partition('_')
    lo, hi = L.box(mix, central, kind, g or None, scale)
    rng = np.random.default_rng(seed)
    U = L.lhs(rng, n, mix.nt); TH = L.fold(lo + (hi - lo)*U, mix)
    ZW = rng.standard_normal((n, mix.ENS**2 + 1)); rng.standard_normal((n, ncalc))
    return dict(U=U, TH=TH, ZW=ZW, lo=lo, hi=hi, rng=rng)


def predict_at(g, th_g, om):
    """y_g at its own parameters with learning weights om (log w = om_0 + sum_ij om_ij <a_i, b_j>)."""
    mix, ref = STATE['mix'], STATE['ref']; hd = mix.heads[g]
    Bv = hd.bcat(th_g).reshape(hd.ENS, hd.K); W = om[1:].reshape(hd.ENS, hd.ENS)
    acc = np.full(ref.N, om[0])
    for i in range(hd.ENS):
        acc += ref.A[:, i*hd.K:(i + 1)*hd.K] @ (W[i] @ Bv)
    return ref.predict(np.exp(acc - logsumexp(acc)))


def evaluate(th, om):
    mix = STATE['mix']; x = mix.xi(th); ys = {}
    for k, g in enumerate(mix.gens):
        if x[k] != 0:
            ys[g] = predict_at(g, mix.part(th, g), om)
    return ys, sum(x[k]*ys[g] for k, g in enumerate(mix.gens) if g in ys)


def worker(job):
    i, th, om = job
    ys, y = evaluate(th, om)
    return i, y, ys


def jac(g, th_g, wat):
    """(y_g, J_theta (69, n_g), J_omega (69, 1 + ENS^2)) of one generator at its own parameters, published weights."""
    mix, ref = STATE['mix'], STATE['ref']; hd = mix.heads[g]
    f = np.zeros(ref.N); dF = np.zeros((ref.N, hd.nt))
    for m in range(hd.ENS):
        b, Db = hd.bjac(m, th_g); Am = ref.A[:, m*hd.K:(m + 1)*hd.K]
        f += Am @ b; dF += Am @ Db
    f, dF = f/hd.ENS/hd.T, dF/hd.ENS/hd.T
    w = np.exp(f - logsumexp(f)); y = ref.predict(w)
    X = ref.all_columns(); r = X - y[None, :]
    r[:, 0] = np.where(ref.inwin, ref.tau - y[0], 0.0)/w[ref.inwin].sum()
    u = w[:, None]*r
    Fb = hd.wifi_basis(ref.A, th_g, check_box=False)
    return y, u.T @ dF, u.T @ Fb


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--export', required=True); p.add_argument('--reference', required=True); p.add_argument('--ae')
    p.add_argument('--wifi', required=True); p.add_argument('--targets', required=True)
    p.add_argument('--box', default='full'); p.add_argument('--central')
    p.add_argument('--ndraw', type=int, default=2000); p.add_argument('--nref', type=int, default=0)
    p.add_argument('--seed', type=int, default=11); p.add_argument('--tune-scale', type=float, default=1/3)
    p.add_argument('--nboot', type=int, default=300); p.add_argument('--draw-limit', type=int, default=0)
    p.add_argument('--workers', type=int, default=8); p.add_argument('--out', required=True)
    a = p.parse_args(); t0 = time.time()
    mix = L.Mixture(a.export); calc = load_targets(a.targets)
    ref = L.Reference(a.reference, a.ae or a.reference, mix.heads[mix.gens[0]], calc)
    STATE.update(mix=mix, ref=ref)
    if a.central:
        central = np.array([float(v) for v in a.central.split(',')], np.float64)
    else:
        from gentune import axes
        central = axes.default('MIX17')
    W = np.load(a.wifi); C = np.asarray(W['C'], np.float64)
    WAT = np.zeros(mix.ENS**2 + 1); WAT[1:] = np.eye(mix.ENS).ravel()/(mix.ENS*mix.T)      # directlib.wifi_point
    NEVAL = min(a.ndraw, a.draw_limit) if a.draw_limit else a.ndraw
    LAB = L.labels(); NO = len(LAB)
    GROUPS = dict(means=np.arange(7), thrust=np.arange(7, 27), nch=np.arange(27, 51), rho=np.arange(51, NO))
    DR = node_draws(mix, central, a.box, a.ndraw, a.seed, scale=a.tune_scale)
    lo, hi = DR['lo'], DR['hi']; R = hi - lo
    xbar, XE, XC = L.xi_prior(mix, lo, hi)
    simplex = np.any(XC != 0)
    m = (lo + hi)/2
    if simplex:
        m[mix.fr] = xbar[1:]
    ACTIVE = [g for k, g in enumerate(mix.gens) if XE[k, k] > 0]
    print(f'[{a.box}] {ref.N} events, G={mix.G} {mix.gens}, active {ACTIVE}, d={mix.nt}, {NO} predictions; centre '
          f'{np.round(m, 6).tolist()} [{time.time()-t0:.0f} s]', flush=True)
    res = dict(tag=os.path.basename(a.export), mix='linear', box=a.box, tune_scale=a.tune_scale, ndraw=NEVAL,
               nref=a.nref, seed=a.seed, xi_nodes=0, labels=LAB, groups={k: v.tolist() for k, v in GROUPS.items()},
               lo=lo.tolist(), hi=hi.tolist(), centre=m.tolist(), generators=list(mix.gens),
               nch_edges=[float(e) if np.isfinite(e) else None for e in L.NCH_EDGES], rho_edges=L.RHO_EDGES.tolist(),
               thrust_edges=list(map(float, ref.lo)) + [float(ref.hi[-1])], timings={}, expansion_point=m.tolist(),
               learning_point='the published network at the export temperature (directlib.wifi_point)',
               sides=['before'], note='prior only; the calculation is imposed by rate_shape_g.py (rate and shape)')
    if NEVAL < a.ndraw:
        res['draws_generated'] = a.ndraw
    tick = [time.time()]
    clean = lambda o: ({k: clean(v) for k, v in o.items()} if isinstance(o, dict) else [clean(v) for v in o]
                       if isinstance(o, (list, tuple)) else (None if not np.isfinite(o) else float(o))
                       if isinstance(o, (float, np.floating)) else int(o) if isinstance(o, np.integer) else o)

    def done(stage):
        res['timings'][stage] = round(time.time() - tick[0], 1); tick[0] = time.time()
        res['peak_rss_gb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2)
        json.dump(clean(res), open(a.out + '.json', 'w'), indent=1, allow_nan=False)
        print(f'[{a.box}] {stage} done in {res["timings"][stage]:.0f} s [{time.time()-t0:.0f} s]', flush=True)

    # ---- linear at the centre ----
    YG0, JT, JW = {}, {}, {}
    for g in ACTIVE:
        YG0[g], JT[g], JW[g] = jac(g, mix.part(m, g), WAT)
        print(f'  slopes of {g} at the centre [{time.time()-t0:.0f} s]', flush=True)
    ys = [YG0.get(g, np.zeros(NO)) for g in mix.gens]
    yc = sum(xbar[k]*YG0[g] for k, g in enumerate(mix.gens) if g in YG0)
    VFLAT = R**2/12; VZ = (R*L.PHI0)**2
    own = lambda V: [((JT[g], V[mix.own[g]]) if g in JT else (None, None)) for g in mix.gens]
    shared = [([JW.get(g) for g in mix.gens], C)]
    XMID = np.outer(xbar, xbar)
    LIN = dict(lin_flat=L.mix_cov(XE, XC, ys, own(VFLAT)), lin_z=L.mix_cov(XE, XC*6/np.pi, ys, own(VZ)),
               learn=L.mix_cov(XE, XC, None, (), shared), learn_mid=L.mix_cov(XMID, XC, None, (), shared))
    res['xi'] = dict(E=XE.tolist(), cov=XC.tolist(), mean=xbar.tolist(), generators=ACTIVE)
    per = lambda v: {l: float(x) for l, x in zip(LAB, np.asarray(v, float))}
    res['central_generators'] = {g: dict(before=per(YG0[g])) for g in ACTIVE}
    res['central'] = dict(before=per(yc))
    done('linear')
    # ---- the draws ----
    ew, Vw = np.linalg.eigh(C); BW = Vw*np.sqrt(np.maximum(ew, 0))
    OM = WAT + DR['ZW'] @ BW.T; TH = DR['TH']
    SETS = dict(joint=(True, True), theta=(True, False), omega=(False, True))
    Y, YG = {}, {}
    with mp.get_context('fork').Pool(a.workers) as pool:
        for name, (vt, vo) in SETS.items():
            jobs = [(i, TH[i] if vt else m, OM[i] if vo else WAT) for i in range(NEVAL)]
            rows = [None]*NEVAL; rg = [None]*NEVAL
            for i, y, ysd in pool.imap_unordered(worker, jobs, chunksize=4):
                rows[i], rg[i] = y, ysd
            Y[name] = np.array(rows)
            YG[name] = {g: np.array([r[g] for r in rg]) for g in ACTIVE if all(g in r for r in rg)}
            print(f'  {name}: {NEVAL} draws [{time.time()-t0:.0f} s]', flush=True)
        done('draws')
        if a.nref:
            rr = DR['rng']; Ur = L.lhs(rr, a.nref, mix.nt); THr = L.fold(lo + R*Ur, mix)
            ZWr = rr.standard_normal((a.nref, mix.ENS**2 + 1)); rr.standard_normal((a.nref, 5))
            OMr = WAT + ZWr @ BW.T
            rows = [None]*a.nref
            for i, y, _ in pool.imap_unordered(worker, [(i, THr[i], OMr[i]) for i in range(a.nref)], chunksize=4):
                rows[i] = y
            Y['ref'] = np.array(rows)
    # ---- comparisons (envelope_test.compare, one side) ----
    BOOT = {}
    boots = lambda n: BOOT.setdefault(n, np.random.default_rng(a.seed + n).integers(0, n, (a.nboot, n)))
    sd = lambda Yv: np.asarray(Yv).std(0, ddof=1)
    dg = lambda A: np.sqrt(np.maximum(np.diag(A), 0))
    rat = lambda x, y: np.asarray(x, float)/np.where(np.asarray(y) == 0, np.nan, np.asarray(y, float))
    corr = lambda A: np.nan_to_num(A/np.outer(dg(A), dg(A)))

    def compare(A, Yd):
        Ce = np.cov(Yd, rowvar=False); se, sm = dg(Ce), dg(A); boot = boots(len(Yd))
        sb = np.array([sd(Yd[b]) for b in boot]); r = rat(sm, se); rse = r*rat(sb.std(0, ddof=1), se)
        o = dict(sd_exact=per(se), sd_model=per(sm), ratio=per(r), ratio_se=per(rse))
        for gname, idx in GROUPS.items():
            ok = idx[(se[idx] > 0) & np.isfinite(se[idx])]
            if len(ok) < 2:
                continue
            dc = corr(A[np.ix_(ok, ok)]) - corr(Ce[np.ix_(ok, ok)]); iu = np.triu_indices(len(ok), 1)
            cb = np.array([corr(np.cov(Yd[b][:, ok], rowvar=False))[iu] for b in boot[:100]])
            Sn = 1/se[ok]; Ce_n, A_n = Ce[np.ix_(ok, ok)]*np.outer(Sn, Sn), A[np.ix_(ok, ok)]*np.outer(Sn, Sn)
            ev, V = np.linalg.eigh(Ce_n); keep = np.argsort(ev)[::-1]; cum = np.cumsum(ev[keep])/ev.sum()
            k = int(np.searchsorted(cum, 0.999) + 1); Vk = V[:, keep[:k]]*(1/np.sqrt(ev[keep[:k]]))
            gev = np.linalg.eigvalsh(Vk.T @ A_n @ Vk)
            o[f'corr_{gname}'] = dict(max_abs_diff=float(np.abs(dc[iu]).max()), rms_diff=float(np.sqrt((dc[iu]**2).mean())),
                                      corr_se_median=float(np.median(cb.std(0, ddof=1))), n=int(len(ok)),
                                      gen_eig_min=float(gev.min()), gen_eig_max=float(gev.max()), gen_eig_k=k)
        return o

    res['compare'] = {}
    for setname in ('joint', 'theta', 'omega'):
        for mname in ('lin_z', 'lin_flat'):
            if setname == 'omega' and mname != 'lin_flat':
                continue
            kl = 'learn_mid' if setname == 'omega' else 'learn'
            Cm = (LIN[mname] if setname in ('joint', 'theta') else 0) + (LIN[kl] if setname in ('joint', 'omega') else 0)
            res['compare'][f'before/{setname}/{mname}'] = compare(Cm, Y[setname])
    if a.nref:
        res['compare'][f'before/draws{NEVAL}_vs_ref'] = compare(np.cov(Y['joint'], rowvar=False), Y['ref'])
    for mname in ('lin_z', 'lin_flat'):
        c = res['compare'][f'before/joint/{mname}']; r = np.array([v for v in c['ratio'].values() if v is not None and np.isfinite(v)])
        print(f'  before joint {mname}: SD ratio {np.nanmin(r):.2f} to {np.nanmax(r):.2f}; ' + ', '.join(
            f'{gn} corr max diff {c[f"corr_{gn}"]["max_abs_diff"]:.2f}' for gn in GROUPS if f'corr_{gn}' in c), flush=True)
    done('compare')
    tag = {'sherpa': 'S', 'herwig': 'H', 'pythia': 'P'}
    extra = {**{f'y_central_{tag[g]}': YG0[g] for g in ACTIVE}, **{f'J_theta_{tag[g]}': JT[g] for g in ACTIVE},
             **{f'J_omega_{tag[g]}': JW[g] for g in ACTIVE},
             **{f'Y_joint_{tag[g]}': YG['joint'][g].astype(np.float32) for g in ACTIVE if g in YG['joint']},
             'xi_E': XE, 'xi_cov': XC, 'xi_mean': xbar, 'xi_E_mid': XMID, 'OM': OM, 'w_at': WAT}
    np.savez_compressed(a.out + '.npz', labels=np.array(LAB), lo=lo, hi=hi, centre=m, y_central=yc,
                        **{f'Y_{k}': v for k, v in Y.items()}, **{f'C_{k}': v for k, v in LIN.items()},
                        U=DR['U'], TH=TH, thrust_edges=np.array(res['thrust_edges']), nch_edges=L.NCH_EDGES,
                        rho_edges=L.RHO_EDGES, expansion_point=m, mix=np.array('linear'), gens=np.array(mix.gens), **extra)
    print(f'ENVELOPE {a.box} DONE [{time.time()-t0:.0f} s]', flush=True)


if __name__ == '__main__':
    main()
