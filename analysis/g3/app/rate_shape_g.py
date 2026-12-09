#!/usr/bin/env python3
"""The rate-and-shape predictions of Sec. 5 for a mixture of G generators: BDistcrete/analysis/rate_matching_paper.py
written for G generators (lmx_pythia, app/). At G = 2 on the released MIX17 inputs it is that script, step for step;
at G = 3 the same prescription with the third generator.

Per generator g, at its own parameters, its weights from its own network, the conditional shape fit and the exact
window rate imposed on it alone (gentune.mixture.impose with the rate-and-shape targets), the factors of the
measurements applied (D8), then the linear mixture sum_g xi_g y_g. At the central point (the default tunes, xi at the
centre of the simplex: 1/2 each at G = 2, 1/3 each at G = 3):
  learning     sum_gh E[xi_g xi_h] g_g C g_h^T, g_g the full sequential response of generator g (shape fit with the
               prefactor response, exact rate match), C the WiFi covariance of the export; E of the prior (g3lib.dirichlet)
  statistical  the shared-event influence functions sum_g xibar_g u_g (u_g with the same response), squared and summed
  theory       each variation of the calculation imposed on each generator alone; the square of the band of
               sum_g xi_g d_g averaged over the prior (G = 2 exactly, G = 3 on g3lib.prior_grid)
  generator    the standard deviation over the 2000 nodes: the paired draws of every generator's parameters and xi
plus, for the figures of the generators alone, the same quantities before the calculation is imposed (the "before"
arrays of three_bands_<tag>_lin: the draws, the learning band of the plain weighted means and the statistical error).

    python rate_shape_g.py --export MIX17_head.npz --reference reference_MIX17.npz --wifi MIX17_wifi.npz \\
        --targets targets_thrust_rate_shape.npz --factors convention_factors.json --nodes <envelope full npz> --output DIR
    python rate_shape_g.py --export <MIXG3S9s0_cond.npz> --reference <reference_G3S9s0.npz> --ae <MIXG3S9s0_cond.npz> \\
        --wifi <wifi_G3S9s0_fit.npz> --targets ... --factors factors_g3.json --central <26 values> --output DIR

--nodes: an npz with TH (the paper's 2000 points, at G = 2 the published envelope_test_MIXGEOV3S9_full_lin.npz);
without it the nodes are drawn here as envelope_g.py draws its full box (g3lib.draws, seed 11), so they are that
box's TH. --limit (development) computes at most this many unfinished nodes. Writes OUTPUT/rate_shape.npz and
rate_shape.json in the format of analysis/output/rate_shape, with the generators in the export's order, and
OUTPUT/generator_draws.npz (checkpoint).
"""
import argparse, hashlib, json, multiprocessing as mp, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g3lib as L
from gentune import bands, mixture
from gentune.maxent import load_targets, _Response

STATE = {}


def serial(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=serial, allow_nan=False) + '\n')


def evaluate(theta, which='central', gens=None):
    mix, ref, calc = (STATE[k] for k in ('mix', 'ref', 'calc'))
    w0 = mix.weights(ref.A, theta, gens)
    w, info = mixture.impose(w0, ref.inwin, ref.F, calc, which=which)
    if not all(i['converged'] for i in info.values()):
        raise RuntimeError('shape solve did not converge')
    return {g: ref.predict(w[g]) for g in w}, w0, w, info


def worker(index):
    rows, w0, _, info = evaluate(STATE['nodes'][index])
    ref = STATE['ref']
    return (index, np.stack([rows[g] for g in STATE['mix'].gens]),
            np.stack([ref.predict(w0[g]) for g in STATE['mix'].gens]), max(i['residual'] for i in info.values()))


def central_response(theta, w, info, wifi, E, xibar):
    """rate_matching_paper.central_response for G generators: the full learning covariance (E = E[xi xi^T]) and the
    shared-reference statistical covariance (the influence of each generator weighted by its share xibar)."""
    ref, mix = STATE['ref'], STATE['mix']; gs = mix.gens
    R = {g: _Response(w[g], (ref.inwin, ref.F, info[g])) for g in gs}
    basis = {g: mix.heads[g].wifi_basis(ref.A, mix.part(theta, g), check_box=False) for g in gs}
    Y = {g: ref.predict(w[g])[:51] for g in gs}
    nb = basis[gs[0]].shape[1]
    gradients = {g: np.zeros((51, nb)) for g in gs}
    influence = np.zeros((ref.N, 51))
    own_stat = {g: np.zeros(51) for g in gs}
    for j0 in range(0, 51, 4):
        j1 = min(j0 + 4, 51); X = ref.columns(j0, j1)
        combined = 0.
        for k, g in enumerate(gs):
            residual = X - Y[g][None, j0:j1]
            if j0 == 0:
                residual[:, 0] = np.where(ref.inwin, ref.tau - Y[g][0], 0)/w[g][ref.inwin].sum()
            r, _ = R[g].remove(residual, prefactor_response=True)
            u = w[g][:, None]*r
            if j0 <= 1 < j1:
                u[:, 1 - j0] = 0.             # the full-window fraction is an exact input
            gradients[g][j0:j1] = u.T @ basis[g]
            own_stat[g][j0:j1] = np.sqrt(np.sum(u*u, axis=0))
            combined = combined + xibar[k]*u
        influence[:, j0:j1] = combined
    C = wifi['C']
    covariance = sum(E[a, b]*(gradients[ga] @ C @ gradients[gb].T) for a, ga in enumerate(gs) for b, gb in enumerate(gs))
    return gradients, covariance, influence.T @ influence, own_stat, basis


def before_response(theta, w0, basis, wifi, E, xibar):
    """The same before the calculation is imposed (the generators alone, three_bands' learn_hist_before and
    stat_hist_before): the plain weighted means, g_g = Cov_w0(O, f), u_g = w0 (O - <O>), over the 51 predictions."""
    ref, mix = STATE['ref'], STATE['mix']; gs = mix.gens
    Y = {g: ref.predict(w0[g])[:51] for g in gs}
    grad = {g: np.zeros((51, basis[gs[0]].shape[1])) for g in gs}
    infl = np.zeros((ref.N, 51))
    for j0 in range(0, 51, 4):
        j1 = min(j0 + 4, 51); X = ref.columns(j0, j1); combined = 0.
        for k, g in enumerate(gs):
            r = X - Y[g][None, j0:j1]
            if j0 == 0:
                r[:, 0] = np.where(ref.inwin, ref.tau - Y[g][0], 0)/w0[g][ref.inwin].sum()
            u = w0[g][:, None]*r
            grad[g][j0:j1] = u.T @ basis[g]
            combined = combined + xibar[k]*u
        infl[:, j0:j1] = combined
    C = wifi['C']
    CL = sum(E[a, b]*(grad[ga] @ C @ grad[gb].T) for a, ga in enumerate(gs) for b, gb in enumerate(gs))
    return grad, CL, infl


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--export', required=True); p.add_argument('--reference', required=True)
    p.add_argument('--ae', help='the file holding AE (default: the reference)')
    p.add_argument('--wifi', required=True); p.add_argument('--targets', required=True)
    p.add_argument('--factors', required=True); p.add_argument('--nodes')
    p.add_argument('--central', help='the central point, comma separated (default at G = 2: gentune.axes MIX17)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4); p.add_argument('--limit', type=int)
    p.add_argument('--grid', type=int, default=300, help='cells per side of the triangle for the G = 3 theory band')
    args = p.parse_args(); out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    mix = L.Mixture(args.export); gs = mix.gens; G = mix.G
    calc = load_targets(args.targets); assert calc.rate is not None
    ref = L.Reference(args.reference, args.ae or args.reference, mix.heads[gs[0]], calc)
    if args.central:
        theta = np.array([float(v) for v in args.central.split(',')], np.float64)
    else:
        from gentune import axes
        theta = axes.default('MIX17')
    assert len(theta) == mix.nt and np.allclose(mix.xi(theta), 1/G), ('central point', theta)
    if args.nodes:
        original = np.load(args.nodes); nodes = original['TH'].copy(); box_lo, box_hi = original['lo'], original['hi']
    else:
        import envelope_g
        nd = envelope_g.node_draws(mix, theta, 'full', 2000, 11); nodes, box_lo, box_hi = nd['TH'], nd['lo'], nd['hi']
    assert nodes.shape == (2000, mix.nt)
    labels = np.array(L.labels())
    STATE.update(mix=mix, calc=calc, ref=ref, nodes=nodes)
    print(f'{ref.N:,} events, {G} generators {gs}; target {calc.rate:.12f}; {time.monotonic()-start:.1f}s', flush=True)
    checkpoint = out/'generator_draws.npz'
    fp = hashlib.sha256()
    for path in (args.export, args.targets):
        fp.update(Path(path).read_bytes())
    fp.update(nodes.tobytes())
    digest = fp.hexdigest()
    if checkpoint.exists():
        z = np.load(checkpoint)
        if str(z['input_digest']) != digest:
            raise ValueError('Checkpoint inputs changed; use a new output directory or remove the checkpoint.')
        Y, Y0, done = z['after'].copy(), z['before'].copy(), z['done'].copy()
    else:
        Y, Y0, done = np.zeros((2000, G, 69)), np.zeros((2000, G, 69)), np.zeros(2000, bool)
    todo = np.flatnonzero(~done)
    if args.limit is not None:
        todo = todo[:args.limit]

    def save():
        np.savez_compressed(checkpoint, after=Y, before=Y0, done=done, nodes=nodes, target=calc.rate,
                            gens=np.array(gs), input_digest=np.array(digest))

    if len(todo):
        with mp.get_context('fork').Pool(args.workers) as pool:
            for index, ya, yb, residual in pool.imap_unordered(worker, todo, chunksize=1):
                Y[index], Y0[index], done[index] = ya, yb, True
                if done.sum() % 50 == 0 or done.all():
                    save(); print(f'{done.sum()}/2000 points, {time.monotonic()-start:.1f}s, residual {residual:.2g}', flush=True)
        save()
    xibar, E, Cxi = L.dirichlet(G)
    print('central point', flush=True)
    parts, w0, w, info = evaluate(theta)
    before = {g: ref.predict(w0[g]) for g in gs}
    factors = L.factor_vectors(args.factors, gs)
    wifi = np.load(args.wifi)
    assert int(wifi['ens']) == mix.ENS and int(wifi['K']) == mix.K and str(wifi['kind']) == mix.kind, 'wifi file'
    print('central learning and statistical responses', flush=True)
    gradients, CL, CS, stat_own, basis = central_response(theta, w, info, wifi, E, xibar)
    Gc = {g: gradients[g]*factors[g][:51, None] for g in gs}
    CLconv = sum(E[a, b]*(Gc[ga] @ wifi['C'] @ Gc[gb].T) for a, ga in enumerate(gs) for b, gb in enumerate(gs))
    stat_conv = np.zeros(51)
    responses = {g: _Response(w[g], (ref.inwin, ref.F, info[g])) for g in gs}
    for j0 in range(0, 51, 4):
        j1 = min(j0 + 4, 51); X = ref.columns(j0, j1); total = 0.
        for k, g in enumerate(gs):
            r = X - parts[g][None, j0:j1]
            if j0 == 0:
                r[:, 0] = np.where(ref.inwin, ref.tau - parts[g][0], 0)/calc.rate
            r = responses[g].remove(r, prefactor_response=True)[0]
            u = w[g][:, None]*r
            if j0 <= 1 < j1:
                u[:, 1 - j0] = 0.
            total = total + xibar[k]*factors[g][None, j0:j1]*u
        stat_conv[j0:j1] = np.sqrt(np.sum(total*total, axis=0))
    print('before: learning and statistical', flush=True)
    g0, CL0, infl0 = before_response(theta, w0, basis, wifi, E, xibar)
    G0c = {g: g0[g]*factors[g][:51, None] for g in gs}
    CL0conv = sum(E[a, b]*(G0c[ga] @ wifi['C'] @ G0c[gb].T) for a, ga in enumerate(gs) for b, gb in enumerate(gs))
    st0 = np.sqrt(np.sum(infl0*infl0, axis=0))
    infl0c = np.zeros_like(infl0)
    for k, g in enumerate(gs):        # with the factors: each generator's share of the influence times its factor
        Y0g = ref.predict(w0[g])[:51]
        for j0 in range(0, 51, 4):
            j1 = min(j0 + 4, 51); X = ref.columns(j0, j1); r = X - Y0g[None, j0:j1]
            if j0 == 0:
                r[:, 0] = np.where(ref.inwin, ref.tau - Y0g[0], 0)/w0[g][ref.inwin].sum()
            infl0c[:, j0:j1] += xibar[k]*factors[g][None, j0:j1]*w0[g][:, None]*r
    st0c = np.sqrt(np.sum(infl0c*infl0c, axis=0))
    del infl0, infl0c
    print('theory variations', flush=True)
    deltas = {g: {} for g in gs}
    for label in calc.variations:
        rows, _, _, _ = evaluate(theta, label)
        for g in gs:
            deltas[g][label] = rows[g] - parts[g]
    raw_mix = sum(xibar[k]*parts[g] for k, g in enumerate(gs))
    conv_mix = sum(xibar[k]*parts[g]*factors[g] for k, g in enumerate(gs))
    before_mix = sum(xibar[k]*before[g] for k, g in enumerate(gs))
    before_conv = sum(xibar[k]*before[g]*factors[g] for k, g in enumerate(gs))
    XI = np.stack([mix.xi(t) for t in nodes])                                    # (2000, G)
    draws = np.einsum('ng,ngi->ni', XI, Y)
    draws_conv = np.einsum('ng,ngi->ni', XI, Y*np.stack([factors[g] for g in gs])[None])
    draws0 = np.einsum('ng,ngi->ni', XI, Y0)
    draws0_conv = np.einsum('ng,ngi->ni', XI, Y0*np.stack([factors[g] for g in gs])[None])
    dconv = {g: {k: v*factors[g] for k, v in deltas[g].items()} for g in gs}
    up = L.theory_band_mix([deltas[g] for g in gs], True, args.grid)
    dn = L.theory_band_mix([deltas[g] for g in gs], False, args.grid)
    upc = L.theory_band_mix([dconv[g] for g in gs], True, args.grid)
    dnc = L.theory_band_mix([dconv[g] for g in gs], False, args.grid)
    arrays = dict(labels=labels, theta=theta, nodes=nodes, before=before_mix, after=raw_mix, before_conv=before_conv,
                  after_conv=conv_mix, draws=draws, draws_conv=draws_conv, generator=draws.std(0, ddof=1),
                  generator_conv=draws_conv.std(0, ddof=1), theory_up=up, theory_down=dn,
                  theory_up_conv=upc, theory_down_conv=dnc, C_learn=CL, C_stat=CS,
                  C_learn_conv=CLconv, stat_conv=stat_conv,
                  lo=ref.lo, hi=ref.hi, nch_edges=L.NCH_EDGES, rho_edges=L.RHO_EDGES, mix=np.array('linear'),
                  gens=np.array(gs), xi_E=E, xi_mean=xibar, box_lo=box_lo, box_hi=box_hi,
                  draws_before=draws0, draws_before_conv=draws0_conv, generator_before=draws0.std(0, ddof=1),
                  generator_before_conv=draws0_conv.std(0, ddof=1), C_learn_before=CL0, C_learn_before_conv=CL0conv,
                  stat_before=st0, stat_before_conv=st0c)
    for k, g in enumerate(gs):
        arrays['pure_draws_' + g] = Y[:, k]; arrays['pure_draws_before_' + g] = Y0[:, k]
        arrays[g + '_before'] = before[g]; arrays[g + '_after'] = parts[g]
        arrays[g + '_J_omega'] = gradients[g]; arrays[g + '_J_omega_before'] = g0[g]; arrays[g + '_stat'] = stat_own[g]
        arrays[g + '_theory_up'] = bands.theory_band(deltas[g], True)
        arrays[g + '_theory_down'] = bands.theory_band(deltas[g], False)
        for lab, v in deltas[g].items():
            arrays[g + '_delta_' + lab] = v
    np.savez_compressed(out/'rate_shape.npz', **arrays)
    central = {g: dict(predictions=dict(zip(L.OBS, parts[g][:7])), shape_fraction=info[g]['pwin_shape'],
                       n_eff=info[g]['n_eff'], max_weight_over_mean=float(ref.N*w[g].max()),
                       residual=info[g]['residual']) for g in gs}
    mixed_weights = sum(xibar[k]*w[g] for k, g in enumerate(gs))
    central['mixture'] = dict(predictions=dict(zip(L.OBS, raw_mix[:7])), n_eff=float(1/np.sum(mixed_weights**2)),
                              max_weight_over_mean=float(ref.N*mixed_weights.max()))
    report = dict(prescription='Sequential conditional-moment fit followed by exact QCD window-rate matching.',
                  calculation=dict(window=calc.window, pwin=calc.rate, alpha_s=calc.meta.get('alpha_s'),
                                   alpha_0=calc.meta.get('alpha_0')),
                  generators=list(gs), xi_prior=dict(kind='Dirichlet, total concentration 2', E=E, mean=xibar),
                  theory_average='exact (gentune.bands.theory_band_mix)' if G == 2 else f'{args.grid}^2 points of g3lib.prior_grid',
                  n_events=ref.N, nodes=2000, nodes_done=int(done.sum()), central=central, export=os.path.realpath(args.export),
                  reference=os.path.realpath(args.reference), wifi=os.path.realpath(args.wifi),
                  factors=os.path.realpath(args.factors), seconds=time.monotonic() - start)
    dump(out/'rate_shape.json', report)
    print('Wrote complete rate_shape.npz/json', flush=True)


if __name__ == '__main__':
    main()
