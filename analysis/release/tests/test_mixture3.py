"""Checks of the three-generator mixture MIX26 that need nothing but numpy.

Each check states a property the code must have and tests it on the 2000 reference events of
models/MIX26_selftest.npz, or on made-up numbers: the parameter table of MIX26 and its presets;
the shares of a point lie on the triangle and a corner is one generator alone; at a corner the
head does not read the other generators' parameters; each generator's weights are the head at its
corner, normalized, and a generator whose share is zero is left out; theta_from must be one
generator alone; a mixed mean is the sum over generators of share times mean, written out event by
event; the numpy inverse of the incomplete beta function agrees with its closed forms and inverts
the function; the paper's points for three generators are those of its code
(envelope_g.node_draws with the box 'full' and Herwig's shower coupling up to 0.119), whose shares
were taken from scipy for four of them, and a prior range outside the box is refused;
the grid of the prior on the shares has the moments of Dirichlet(2/3, 2/3, 2/3); the theory band of
three generators is the average over that prior it claims to be; the learning band at a corner is
that of one generator; reproduce_paper.py takes the factors of all three generators from
examples/data/convention_factors_MIX26.json; the beam-photon rule flags, in the features gentune
builds from the Pythia example file, exactly the photons that travel along the beam.

    python tests/test_mixture3.py

It prints PASS or FAIL for each check and exits 1 if any fails.
"""
import json, os, sys, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from gentune import load_head, axes, bands, mixture, beam_photons, features, GeometricFractionWarning

MODELS = os.path.join(ROOT, 'models')
FAILED = []


def check(name, ok, detail=''):
    print(f'{"PASS" if ok else "FAIL"}  {name}  {detail}')
    if not ok:
        FAILED.append(name)


def close(a, b, tol):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = float(np.max(np.abs(a - b)/np.maximum(np.abs(b), 1e-300)))
    return d <= tol, f'(largest relative difference {d:.1e})'


def refused(f, *args, **kw):
    """True if f(*args, **kw) raises ValueError."""
    try:
        f(*args, **kw)
    except ValueError:
        return True
    return False


def main(argv):
    if len(argv) > 1:
        print(__doc__ if argv[1] in ('-h', '--help') else 'usage: python tests/test_mixture3.py')
        return 0 if argv[1] in ('-h', '--help') else 2
    head = load_head(os.path.join(MODELS, 'MIX26_head.npz'))
    sb = np.load(os.path.join(MODELS, 'MIX26_selftest.npz'))
    A, P, M = sb['AE'], sb['particles'], sb['mask'].astype(bool)
    obs = bands.observables(P, M)
    tau = np.clip(obs['1-T'], 1e-6, 0.4999)
    O = np.column_stack(list(obs.values()))

    # -- the parameters -------------------------------------------------------------------------
    nm = axes.names('MIX26', head.nt)
    check('MIX26 has 26 parameters: Sherpa, Herwig and Pythia, 8 each, then the shares of Herwig and Pythia',
          len(nm) == 26 and nm[-2:] == ('fraction_herwig', 'fraction_pythia')
          and [axes.generator_of(n) for n in nm[:24]] == ['sherpa']*8 + ['herwig']*8 + ['pythia']*8)
    check('a name two generators share must say which', refused(axes.find, nm, 'ptmin')
          and axes.find(nm, 'P:ptmin') == 17)
    theta = axes.default('MIX26')
    py = axes.point('MIX26', ['pythia-default'], 26)
    check('the default point has a third of each generator, pythia-default is Pythia alone at Monash',
          np.allclose(theta[-2:], 1/3) and head.corner(py) == 'pythia'
          and np.array_equal(py[16:24], [0.1365, 0.5, 0.68, 0.98, 0.335, 0.217, 0.081, 0.5]))
    check('the shares of a point: (1 - x_H - x_P, x_H, x_P), refused off the triangle',
          np.allclose([mixture.shares(theta)[g] for g in mixture.GENERATORS3], 1/3, rtol=0, atol=1e-15)
          and refused(mixture.shares, mixture.at_fraction(theta, (0.7, 0.4)))
          and refused(mixture.shares, mixture.at_fraction(theta, (-0.1, 0.5))))
    check('a corner is one generator alone, and an interior point none',
          [head.corner(mixture.corner(theta, g)) for g in mixture.GENERATORS3] == list(mixture.GENERATORS3)
          and head.corner(theta) is None)

    # -- the head at a corner -------------------------------------------------------------------
    rng = np.random.default_rng(5)
    lo, hi = head.centre - head.norm[:, 1], head.centre + head.norm[:, 1]
    same = []
    for g in mixture.GENERATORS3:
        t1 = mixture.corner(theta, g)
        t2 = t1.copy()
        for h in head.generators:
            if h != g:
                b = head.blocks[h]
                t2[b] = lo[b] + (hi[b] - lo[b])*rng.random(len(t2[b]))
        same.append(np.array_equal(head.logit(A, t1), head.logit(A, t2)))
    check("at a corner the head does not read the other generators' parameters", all(same))

    # -- each generator's weights ---------------------------------------------------------------
    w = mixture.weights(head, A, theta)
    with warnings.catch_warnings():
        warnings.simplefilter('error', GeometricFractionWarning)       # none at the corners
        ok = [close(w[g], head.weights(A, mixture.corner(theta, g)), 1e-12)[0] for g in mixture.GENERATORS3]
    check('each generator is the head at its corner, and each set of weights sums to one',
          all(ok) and sorted(w) == sorted(mixture.GENERATORS3)
          and all(abs(v.sum() - 1) < 1e-12 for v in w.values()))
    t0 = mixture.at_fraction(theta, (0.6, 0.0))
    check('a generator whose share is zero is left out', sorted(mixture.weights(head, A, t0)) == ['herwig', 'sherpa'])
    src = mixture.corner(theta, 'pythia')
    lr = mixture.log_weights(head, A, theta, theta_from=src)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', GeometricFractionWarning)
        ok = [close(np.exp(lr[g]), head.ratio_weights(A, mixture.corner(theta, g), src), 1e-12)[0]
              for g in mixture.GENERATORS3]
    check('with theta_from, the weights of ratio_weights', all(ok))
    check('theta_from inside the triangle is refused, as a sample no generator makes',
          refused(mixture.weights, head, A, theta, theta_from=theta))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        head.weights(A, theta)
        head.weights(A, theta)
    check('the network inside the triangle warns, once',
          sum(issubclass(x.category, GeometricFractionWarning) for x in rec) == 1)

    # -- a mixed mean ---------------------------------------------------------------------------
    a = mixture.shares(theta)
    by_hand = sum(a[g]*np.einsum('i,ij->j', w[g], O) for g in mixture.GENERATORS3)
    check('a mixed mean is sum_g x_g <O>_g, each generator normalized over all events',
          *close(mixture.mean(w, O, theta), by_hand, 1e-12))
    check('event_weights: the sum of the three, whose weighted mean is the mixed mean',
          close(mixture.event_weights(w, theta) @ O, by_hand, 1e-12)[0]
          and abs(mixture.event_weights(w, theta).sum() - 1) < 1e-12)

    # -- the inverse incomplete beta function -----------------------------------------------------
    u = np.linspace(0, 1, 1001)
    forms = [(1.0, 1.0, u), (1.0, 2.5, 1 - (1 - u)**(1/2.5)), (0.7, 1.0, u**(1/0.7))]
    check('betaincinv: its closed forms at a = 1 or b = 1',
          all(np.max(np.abs(bands._betaincinv(p, q, u) - x)) < 1e-14 for p, q, x in forms))
    ui = u[1:-1]
    rt = [np.max(np.abs(bands._betainc(p, q, bands._betaincinv(p, q, ui)) - ui)) for p, q in ((2/3, 4/3), (2/3, 2/3))]
    check('betaincinv inverts betainc for the parameters of the prior', max(rt) < 1e-14, f'({max(rt):.1e})')

    # -- the paper's points ---------------------------------------------------------------------
    nodes = bands.lhs_nodes(head)
    r = np.random.default_rng(11)
    U = (np.argsort(r.random((2000, 26)), axis=0) + r.random((2000, 26)))/2000
    def by_hand_nodes(cen, hw):
        h = np.maximum(np.minimum(hw, np.minimum(cen - (cen - hw), (cen + hw) - cen)), 0.0)
        c = cen.copy()
        c[-2:], h[-2:] = 0.5, 0.5
        return (c - h) + ((c + h) - (c - h))*U
    box = by_hand_nodes(head.norm[:, 0], head.norm[:, 1])
    cen, hw = head.norm[:, 0].copy(), head.norm[:, 1].copy()
    cen[8], hw[8] = (0.1005 + 0.119)/2, (0.119 - 0.1005)/2         # Herwig's shower coupling
    TH = by_hand_nodes(cen, hw)
    # the shares of four points from the paper's code, which uses scipy.special.betaincinv
    paper = {0: (0.21682016706853086, 0.6657121567617629), 1: (0.5779966561978453, 0.4152870644116145),
             999: (0.11987943289262011, 0.8716076456626473), 1999: (0.40990024021554344, 0.052927258038771886)}
    check("the paper's points: 2000, seed 11, the parameters of its code to the last digit",
          nodes.shape == (2000, 26) and np.array_equal(nodes[:, :-2], TH[:, :-2]))
    check("... Herwig's shower coupling between 0.1005 and 0.119, and nothing else moved from the box",
          0.1005 <= nodes[:, 8].min() < 0.1006 and 0.1189 < nodes[:, 8].max() <= 0.119
          and np.array_equal(np.delete(nodes[:, :-2], 8, 1), np.delete(box[:, :-2], 8, 1)))
    check('... prior={} draws every parameter over the box, and a range outside the box is refused',
          np.array_equal(bands.lhs_nodes(head, prior={})[:, :-2], box[:, :-2])
          and refused(bands.lhs_nodes, head, prior={'H:alpha_fsr': (0.1005, 0.14)}))
    d = max(abs(nodes[i, -2] - x) + abs(nodes[i, -1] - y) for i, (x, y) in paper.items())
    check("... and the shares of its code to 1e-15, all on the triangle",
          d < 1e-15 and nodes[:, -2:].min() >= 0 and (nodes[:, -2:].sum(1) <= 1).all(), f'({d:.1e})')
    sq = bands.shares_from_unit(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    check('the corners of the unit square go to the corners of the triangle',
          np.array_equal(sq, [[0, 0], [1, 0], [0, 1], [1, 0]]))

    # -- the prior on the shares ----------------------------------------------------------------
    X = bands.prior_grid(3, 300)
    E2 = X.T @ X/len(X)
    check('the share moments of the paper: 5/27 on the diagonal, 2/27 off it',
          np.allclose(mixture.share_moments(3), (np.full((3, 3), 2/27) + np.eye(3)/9), rtol=0, atol=1e-16))
    check('the grid of the prior: 90000 points on the triangle, its moments those of the prior',
          X.shape == (90000, 3) and np.allclose(X.sum(1), 1) and np.allclose(X.mean(0), 1/3, atol=1e-4)
          and np.allclose(E2, mixture.share_moments(3), atol=1e-4))

    # -- the theory band ------------------------------------------------------------------------
    labs = [l for p in bands.SCALE_PAIRS for l in p] + [bands.SCHEME] + list(bands.DISPERSIVE)
    r = np.random.default_rng(7)
    dS, dH, dP = ({l: r.normal(0, 1, 5) for l in labs} for _ in range(3))
    Xmc = r.dirichlet([2/3]*3, 400000)
    for up in (True, False):
        Dx = {l: Xmc[:, :1]*dS[l] + Xmc[:, 1:2]*dH[l] + Xmc[:, 2:]*dP[l] for l in labs}
        mc = np.sqrt((bands.theory_band(Dx, up)**2).mean(0))
        check(f'theory band of three generators ({"up" if up else "down"}): the average over the prior of the '
              f'square, against 400000 Dirichlet draws', *close(bands.theory_band_mix(dS, dH, up, dP=dP), mc, 1e-2))
        check(f'theory band of three generators ({"up" if up else "down"}) of one generator thrice is its own',
              *close(bands.theory_band_mix(dS, dS, up, dP=dS), bands.theory_band(dS, up), 1e-12))
    check('... and a fixed fraction is refused with three', refused(bands.theory_band_mix, dS, dH, lo=0.3, hi=0.3, dP=dP))

    # -- the learning band ----------------------------------------------------------------------
    wifi = os.path.join(MODELS, 'MIX26_wifi.npz')
    if os.path.isfile(wifi):
        for g in mixture.GENERATORS3:
            t = mixture.corner(theta, g)
            bg = mixture.learning_band(head, A, t, tau, wifi, xi_prior=None)
            check(f'the learning band at the shares of the corner of {g} is the band of that generator alone',
                  *close(bg, head.learning_band(A, t, tau, wifi), 1e-10))
        bp = mixture.learning_band(head, A, theta, tau, wifi)
        E3 = mixture.share_moments(3)
        Gs = []
        for g in mixture.GENERATORS3:
            t = mixture.corner(theta, g)
            w_g = head.weights(A, t)
            Bg = head.wifi_basis(A, t)
            Gs.append(w_g @ (Bg*(tau - w_g @ tau)[:, None]))
        Cw = np.load(wifi)['C']
        bm = np.sqrt(sum(E3[i, j]*Gs[i] @ Cw @ Gs[j] for i in range(3) for j in range(3)))
        check('the learning band averaged over the prior on the shares, sum E[x_g x_h] g_g C g_h, '
              'from the derivatives of the three generators', *close(bp, bm, 1e-8))
    else:
        print(f'SKIP  the learning band, {wifi} does not exist')

    # -- the factors of the measurements --------------------------------------------------------
    sys.path.insert(0, os.path.join(ROOT, 'examples'))
    import reproduce_paper as rp
    with open(rp.FACTORS['MIX26']) as f:
        fd = json.load(f)
    V, meta = rp.factor_vectors(rp.FACTORS['MIX26'], mixture.GENERATORS3)
    th = rp.OBS.index('thrust')
    ok = all(np.array_equal(V[g][rp.NM:], fd[g]['delphi_y02']['c_over_a'])
             and V[g][th] == fd[g]['means']['one_minus_thrust']['cnu_over_a']
             and all(V[g][j] == 1.0 for j in range(rp.NM) if j != th) for g in mixture.GENERATORS3)
    check('reproduce_paper.py takes, for each of the three generators, the DELPHI factor of every bin and the '
          'OPAL factor of <1-T>', ok and meta == fd['meta'])

    # -- the beam photons of the Pythia example -------------------------------------------------
    ev = features.parse_hepmc(os.path.join(ROOT, 'examples', 'data', 'pythia_default.hepmc.gz'))
    Fx, Mx, _ = features.features_from_events(ev)
    along = np.array([int(((e[:, 4] == 22) & (np.hypot(e[:, 1], e[:, 2]) < 1e-6*e[:, 0])).sum()) for e in ev])
    check('pythia_default.hepmc.gz: the rule flags, in the features gentune builds, the photons along the beam',
          np.array_equal(beam_photons.n_beam(Fx, Mx), along) and along.sum() > 0,
          f'({int(along.sum())} photons in {len(ev)} events)')

    print(f'\n{"FAILED: " + ", ".join(FAILED) if FAILED else "all checks pass"}')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
