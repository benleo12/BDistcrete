"""The G-generator pieces of the thrust application (lmx_pythia, app/), numpy only, on gentune (a copy of
BDistcrete/analysis/release/gentune). Used by rate_shape_g.py (Sec. 5, the rate-and-shape prescription of
analysis/rate_matching_paper.py) and envelope_g.py (App. C, the envelope tests of maxent_code/envelope_test.py).

Heads. A mixture export holds one parameter network per generator on one shared event map a(Phi): B (Sherpa), BH
(Herwig) and, in the three-generator head (head_kind geometric3), BP (Pythia). At a corner of the simplex (a pure
run, the only classifier targets) the head is that generator alone. GenHead is that generator as a single-generator
head: its own network, its own rows of norm, the shared a(Phi) and temperature. Its logit sums the members in the
order of gentune's MixtureHead.logit at a fraction of 0 or 1, and weights() normalizes as gentune.mixture.log_weights,
so at G = 2 the weights are the published ones to the last bit.

Parameters. theta = (theta_1, ..., theta_G, fractions). G = 2 (head_kind geometric): one fraction xi, the share of
Herwig, xi = (1 - xi, xi). G = 3 (geometric3): two, (x_H, x_P), xi = (1 - x_H - x_P, x_H, x_P). The prior is flat:
each generator's parameters uniform in their ranges, the shares from the paper's prior (eq:dirichlet): Dirichlet
with parameters 2 xi_bar_g, xi_bar_g = 1/G (total concentration two), for which E[xi_g xi_h] = (2 xi_bar_g xi_bar_h
+ delta_gh xi_bar_g)/3: 1/3 and 1/6 at G = 2 (the flat prior on [0, 1]), 5/27 and 2/27 at G = 3 (dirichlet()).
(Until 2026-12-06 the shares at G = 3 were flat on the triangle, Dirichlet(1, 1, 1): not the paper's prior.)

Draws (draws()), as envelope_test.py: a Latin hypercube U in all NT coordinates from default_rng(seed), theta =
lo + (hi - lo) U. At G = 2 the fraction is U itself (flat on [0, 1], the prior). At G = 3 the pair (u_1, u_2) of
the two fraction coordinates is mapped by stick breaking with inverse Beta distribution functions (shares_from_unit),
x_H = I^-1(u_1; a, 2a), x_P = (1 - x_H) I^-1(u_2; a, a), a = 2/3, so (1 - x_H - x_P, x_H, x_P) ~ Dirichlet(a, a, a)
and the Latin-hypercube strata are kept; the corners of the unit square map to the corners of the simplex.
"""
import json, os
import numpy as np
from gentune import bands, maxent
from gentune.head import Head, sigm

GENS = ('sherpa', 'herwig', 'pythia')
PREFIX = dict(sherpa='B', herwig='BH', pythia='BP')
OBS = ('tau_win', 'pwin', 'thrust', 'B_total', 'rho_heavy', 'nch', 'nbaryon')
NCH_EDGES = np.r_[np.arange(0, 48, 2), np.inf]                    # [0,2), ..., [44,46), [46, inf)
RHO_EDGES = np.r_[np.arange(0, 0.1, 0.01), 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.4]
PHI0 = 1/np.sqrt(2*np.pi)
# Prior ranges narrower than the trained box, {index in theta: [lo, hi]}, from the environment variable G3_PRIOR (json);
# unset: the trained box for every parameter. The paper caps Herwig's AlphaIn, index 8 (chain_rate.sbatch, chain_env.sbatch).
PRIOR = {int(i): v for i, v in json.loads(os.environ.get('G3_PRIOR') or '{}').items()}


# ---- heads ---------------------------------------------------------------------------------------------------
class GenHead(Head):
    """One generator of a mixture export, as a single-generator head on its own parameters."""

    def __init__(self, path, gen, rows, kind):
        c = np.load(path)
        self.path, self.gen, self.kind = f'{path}[{gen}]', gen, kind      # kind: the export's, as its WiFi file
        self.mtime = os.path.getmtime(path)
        self.K = int(c['K']); self.K_bilinear = int(c.get('K_bilinear', c['K']))
        self.ENS = int(c['ens']); self.T = float(c['temperature'])
        self.norm = c['norm'].astype(np.float64)[rows]; self.nt = len(self.norm)
        self.act = str(c['act']); L = int(c['nlayers']); p = PREFIX[gen]
        self.W = [[c[f'{p}{m}_W{l}'].astype(np.float64) for l in range(L)] for m in range(self.ENS)]
        self.b = [[c[f'{p}{m}_b{l}'].astype(np.float64) for l in range(L)] for m in range(self.ENS)]
        assert self.W[0][0].shape[1] == self.nt, (gen, self.W[0][0].shape, self.nt)
        self.feat_mu = c['feat_mu'].astype(np.float32) if 'feat_mu' in c.files else None
        self.feat_sd = c['feat_sd'].astype(np.float32) if 'feat_sd' in c.files else None
        self.AE = None; self.checksum = None; self.checksum_theta = None; self.theta_train = None; self._spacing = None

    def logit(self, A, theta, check_box=True):
        """f(Phi; theta_g) per event, before temperature: the members summed in turn, as MixtureHead.logit at a corner."""
        if check_box and not self.in_box(theta):
            raise self._box_error(theta)
        Ap = self.pack(A); t = self.tn(theta); acc = np.zeros(Ap.shape[0])
        for m in range(self.ENS):
            acc += Ap[:, m*self.K:(m + 1)*self.K] @ self._bvec(m, t)
        return acc/self.ENS

    def bjac(self, m, theta):
        """(b_m, db_m/dtheta) of member m at physical theta: (K,), (K, nt)."""
        x = self.tn(theta); D = np.diag(1.0/self.norm[:, 1]); L = len(self.W[m])
        for l in range(L):
            z = self.W[m][l] @ x + self.b[m][l]; D = self.W[m][l] @ D
            if l < L - 1:
                s = sigm(z)
                if self.act == 'silu':
                    x, d = z*s, s*(1.0 + z*(1.0 - s))
                else:
                    x, d = np.maximum(z, 0.0), (z > 0).astype(np.float64)
                D = d[:, None]*D
            else:
                x = z
        return x, D


class Mixture:
    """The generators of a mixture export: heads[g], the slice of each generator's parameters in theta, the
    fraction coordinates, and the corner of each generator."""

    def __init__(self, path):
        c = np.load(path)
        self.path, self.kind = path, str(c['head_kind'])
        nt = int(c['ntheta']); sizes = []
        for g in GENS:
            if f'{PREFIX[g]}0_W0' in c.files:
                sizes.append((g, int(c[f'{PREFIX[g]}0_W0'].shape[1])))
        self.gens = tuple(g for g, _ in sizes); self.G = len(self.gens)
        assert (self.kind, self.G) in (('geometric', 2), ('geometric3', 3)), (self.kind, self.G)
        assert sum(n for _, n in sizes) + self.G - 1 == nt, (sizes, nt)
        self.nt = nt; self.norm = c['norm'].astype(np.float64)
        self.own, i = {}, 0
        for g, n in sizes:
            self.own[g] = np.arange(i, i + n); i += n
        self.fr = np.arange(i, nt)                                   # the G - 1 fraction coordinates
        assert np.allclose(self.norm[self.fr], [[0.5, 0.5]]*(self.G - 1)), self.norm[self.fr]
        self.heads = {g: GenHead(path, g, self.own[g], self.kind) for g in self.gens}
        self.T = float(c['temperature']); self.ENS = int(c['ens']); self.K = int(c['K'])
        self.corner = {g: np.eye(self.G)[k][1:] for k, g in enumerate(self.gens)}   # the fraction coordinates of g

    def xi(self, theta):
        """The shares (xi_1, ..., xi_G) of a point."""
        f = np.asarray(theta, np.float64)[self.fr]
        return np.r_[1.0 - f.sum(), f]

    def part(self, theta, g):
        return np.asarray(theta, np.float64)[self.own[g]]

    def log_weights(self, A, theta, gens=None):
        """{g: log w_g}, each generator's log weights at its own parameters, normalized over the events of A, as
        gentune.mixture.log_weights."""
        out = {}
        for g in (gens or self.gens):
            f = self.heads[g].logit(A, self.part(theta, g), False)/self.T
            out[g] = f - maxent.logsumexp(f)
        return out

    def weights(self, A, theta, gens=None):
        return {g: np.exp(l) for g, l in self.log_weights(A, theta, gens).items()}


CONC = 2.0     # total concentration of the prior on the shares (paper, eq:dirichlet)


def dirichlet(G):
    """(E[xi], E[xi xi^T], Cov[xi]) of the paper's prior on the shares: Dirichlet with parameters CONC xi_bar_g,
    xi_bar_g = 1/G, so E[xi_g xi_h] = (CONC xi_bar_g xi_bar_h + delta_gh xi_bar_g)/(CONC + 1). At G = 2 these are
    the flat prior's 1/3 and 1/6, to the last bit."""
    m = np.full(G, 1.0/G)
    e2 = (CONC*np.outer(m, m) + np.diag(m))/(CONC + 1)
    return m, e2, e2 - np.outer(m, m)


def shares_from_unit(u, a=CONC/3):
    """(x_H, x_P) from points u of the unit square: stick breaking with the inverse Beta distribution functions,
    x_H = I^-1(u_1; a, 2a), x_P = (1 - x_H) I^-1(u_2; a, a). Uniform u gives (1 - x_H - x_P, x_H, x_P) ~
    Dirichlet(a, a, a), the prior at G = 3 (a = CONC/3)."""
    from scipy.special import betaincinv
    u = np.asarray(u, np.float64)
    xh = betaincinv(a, 2*a, u[:, 0])
    xp = (1.0 - xh)*betaincinv(a, a, u[:, 1])
    return np.column_stack([xh, xp])


# ---- the reference sample ------------------------------------------------------------------------------------
class Reference:
    """gentune's Reference (release/examples/reproduce_paper.py) with the event vectors from any file holding AE (the
    released reference_MIX17.npz, or a mixture export) and the observables from the reference bundle; plus the
    multiplicity and heavy-jet-mass bins of the rate-and-shape outputs (rate_matching_paper.py)."""

    def __init__(self, obs_path, ae_path, head, calc):
        r = np.load(obs_path)
        obs = bands.reference_observables(r)
        self.tau = obs['1-T']
        self.X = np.column_stack([obs[k] for k in ('1-T', 'B_T', 'rho_H', 'n_ch', 'n_baryon')])
        self.N = len(self.tau)
        AE = np.load(ae_path, mmap_mode='r')['AE'] if ae_path != obs_path else r['AE']
        assert AE.shape[1] == self.N, (AE.shape, self.N)
        self.A = head.pack(AE, np.float64)
        self.inwin, self.F = calc.functions(self.tau)
        self.iw = np.flatnonzero(self.inwin)
        self.lo, self.hi = bands.PAPER_THRUST_BINS
        self.width = self.hi - self.lo
        self.b = bands.bin_index(self.tau, self.lo, self.hi)
        self.ok = self.b >= 0
        self.nch_bins = np.searchsorted(NCH_EDGES, self.X[:, 3], side='right') - 1
        self.rho_bins = np.searchsorted(RHO_EDGES, self.X[:, 2], side='right') - 1
        self.rho_ok = (self.rho_bins >= 0) & (self.rho_bins < len(RHO_EDGES) - 1)

    def predictions(self, w):
        win = w[self.iw]; pw = win.sum()
        means = np.r_[win @ self.tau[self.iw]/pw, pw, w @ self.X]
        hist = np.bincount(self.b[self.ok], weights=w[self.ok], minlength=len(self.width))/self.width
        return np.r_[means, hist]

    def predict(self, w):
        """The 69 predictions: 7 means, 20 DELPHI bins, 24 multiplicity bins, 18 heavy-jet-mass bins."""
        nch = np.bincount(self.nch_bins, weights=w, minlength=len(NCH_EDGES) - 1)
        rho = np.bincount(self.rho_bins[self.rho_ok], weights=w[self.rho_ok], minlength=len(RHO_EDGES) - 1)
        return np.r_[self.predictions(w), nch, rho/np.diff(RHO_EDGES)]

    def columns(self, j0, j1):
        """Per-event functions of the predictions j0 .. j1 - 1 of the first 51 (rate_matching_paper.columns)."""
        X = np.zeros((self.N, j1 - j0))
        for k in range(j0, j1):
            if k == 0:
                X[:, k - j0] = self.tau
            elif k == 1:
                X[:, k - j0] = self.inwin
            elif k < 7:
                X[:, k - j0] = self.X[:, k - 2]
            elif k < 27:
                X[:, k - j0] = (self.b == k - 7)/self.width[k - 7]
            else:
                X[:, k - j0] = self.nch_bins == k - 27
        return X

    def all_columns(self):
        """(N, 69): the per-event function of every prediction (tau_win as tau, its window handled by the caller)."""
        X = np.zeros((self.N, 69))
        X[:, :51] = self.columns(0, 51)
        X[self.rho_ok, 51 + self.rho_bins[self.rho_ok]] = 1.0/np.diff(RHO_EDGES)[self.rho_bins[self.rho_ok]]
        return X


def labels():
    lo, hi = bands.PAPER_THRUST_BINS
    return (list(OBS) + [f'thr_{a:.3f}_{b:.3f}' for a, b in zip(lo, hi)]
            + [f'nch_{int(NCH_EDGES[i])}_{"inf" if np.isinf(NCH_EDGES[i + 1]) else int(NCH_EDGES[i + 1])}'
               for i in range(len(NCH_EDGES) - 1)]
            + [f'rho_{RHO_EDGES[i]:.2f}_{RHO_EDGES[i + 1]:.2f}' for i in range(len(RHO_EDGES) - 1)])


def factor_vectors(path, gens, n=69):
    """{g: one factor per prediction}: DELPHI c_over_a per bin, OPAL <1-T> cnu_over_a, 1 elsewhere (D8), as
    reproduce_paper.factor_vectors padded with ones to the n predictions."""
    d = json.load(open(path)); lo, hi = bands.PAPER_THRUST_BINS; out = {}
    for g in gens:
        T = d[g]['delphi_y02']
        assert np.allclose(T['lo'], lo, atol=1e-6) and np.allclose(T['hi'], hi, atol=1e-6), g
        means = [float(d[g]['means']['one_minus_thrust']['cnu_over_a']) if k == 'thrust' else 1.0 for k in OBS]
        v = np.r_[means, np.asarray(T['c_over_a'], np.float64)]
        assert np.all(np.isfinite(v) & (v > 0)), g
        out[g] = np.r_[v, np.ones(n - len(v))]
    return out


# ---- boxes and draws -----------------------------------------------------------------------------------------
def box(mix, central, kind, gen=None, scale=1/3):
    """(lo, hi) of the flat prior, as directlib.lin_box for G generators. kind 'full': each generator's parameters
    over the trained box, or over its range in PRIOR; 'tune': scale of each trained width, centred on the defaults in
    central and cut symmetrically where the box edge is nearer. The fraction coordinates span [0, 1] (the draws fold
    them onto the simplex); with gen, that generator alone: the fractions at its corner, every other generator's
    parameters fixed where they are."""
    cen, hw = mix.norm[:, 0].copy(), mix.norm[:, 1].copy()
    for i, (a, b) in PRIOR.items() if kind == 'full' else ():
        assert cen[i] - hw[i] <= a + 1e-9 and b <= cen[i] + hw[i] + 1e-9, (i, a, b)
        cen[i], hw[i] = (a + b)/2, (b - a)/2
    P = (np.asarray(central, np.float64) if kind == 'tune' else cen).copy()
    h = hw*(scale if kind == 'tune' else 1.0)
    h = np.maximum(np.minimum(h, np.minimum(P - (cen - hw), (cen + hw) - P)), 0.0)
    P[mix.fr], h[mix.fr] = 0.5, 0.5
    if gen:
        own = np.zeros(mix.nt, bool); own[mix.own[gen]] = True
        h = np.where(own, h, 0.0); P[mix.fr] = mix.corner[gen]
    return P - h, P + h


def fold(TH, mix):
    """The fraction coordinates of draws (rows of TH, uniform in [0, 1]) mapped to shares drawn from the prior
    (G = 3, shares_from_unit; nothing at G = 2, where the flat fraction is the prior). Fixed corners stay."""
    if mix.G == 3:
        TH[:, mix.fr] = shares_from_unit(TH[:, mix.fr])
    return TH


def lhs(rng, n, d):
    return (np.argsort(rng.random((n, d)), axis=0) + rng.random((n, d)))/n


def xi_prior(mix, lo, hi):
    """(xi at the centre, E[xi xi^T], Cov[xi]) of the box: the flat simplex, or a corner when the fractions are
    fixed."""
    if np.all(hi[mix.fr] > lo[mix.fr]):
        assert np.allclose(lo[mix.fr], 0) and np.allclose(hi[mix.fr], 1)
        return dirichlet(mix.G)
    assert np.all(hi[mix.fr] == lo[mix.fr])
    x = mix.xi(lo)
    return x, np.outer(x, x), np.zeros((mix.G, mix.G))


def mix_cov(Exx, Cxx, ys=None, own=(), shared=()):
    """Covariance of y = sum_g xi_g y_g, xi independent of the inputs of each y_g (pythia/scripts/mixg.mix_cov_g):
    sum_gh Cov(xi_g, xi_h) y_g y_h^T + sum_g E[xi_g^2] J_g V_g J_g^T + sum_gh E[xi_g xi_h] J_g C J_h^T.
    ys: y_g at the centre (None or a zero Cov leaves the first term out); own: (J_g, V_g) per generator, V a vector;
    shared: (list of J_g, C), one slope per generator in a shared input."""
    out = 0.0
    G = len(Exx)
    if ys is not None and np.any(Cxx != 0):
        Y = np.asarray(ys, np.float64)
        out = out + np.einsum('gh,gi,hj->ij', Cxx, Y, Y)
    for g, (J, V) in enumerate(own):
        if J is not None and Exx[g, g] != 0:
            out = out + Exx[g, g]*((J*np.asarray(V, np.float64)) @ J.T)
    for Js, C in shared:
        for g in range(G):
            for h in range(G):
                if Exx[g, h] != 0 and Js[g] is not None and Js[h] is not None:
                    out = out + Exx[g, h]*(Js[g] @ C @ Js[h].T)
    return out


# ---- the theory band of the mixture ---------------------------------------------------------------------------
def simplex_grid(G, n):
    """Points on the simplex with equal weights: at G = 2 the midpoints of n intervals of [0, 1], at G = 3 the
    centroids of the n^2 cells of a uniform triangulation."""
    if G == 2:
        x = (np.arange(n) + 0.5)/n
        return np.stack([1 - x, x], 1)
    pts = []
    for i in range(n):
        for j in range(n - i):
            pts.append(((i + 1/3)/n, (j + 1/3)/n))
            if i + j < n - 1:
                pts.append(((i + 2/3)/n, (j + 2/3)/n))
    p = np.array(pts)
    return np.column_stack([1 - p.sum(1), p])


def prior_grid(G, n):
    """Points with equal weights whose average is the average over the prior on the shares: at G = 2 the midpoints
    of n intervals of [0, 1] (flat), at G = 3 the n^2 midpoints of the unit square mapped by shares_from_unit."""
    if G == 2:
        return simplex_grid(2, n)
    u = (np.arange(n) + 0.5)/n
    x = shares_from_unit(np.stack(np.meshgrid(u, u, indexing='ij'), -1).reshape(-1, 2))
    return np.column_stack([1 - x.sum(1), x])


def theory_band_mix(ds, up, n=300, chunk=2000):
    """sigma_+ (up) or sigma_- of the mixture: gentune.bands.theory_band of the displacement sum_g xi_g d_g, its
    square averaged over the prior on the shares. ds = [{label: array} per generator]. G = 2:
    gentune.bands.theory_band_mix, exact (Simpson between the kinks); G = 3: the n^2 points of prior_grid."""
    if len(ds) == 2:
        return bands.theory_band_mix(ds[0], ds[1], up)
    labs = list(ds[0]); X = prior_grid(len(ds), n)
    D = np.stack([np.stack([np.asarray(d[l], np.float64) for l in labs]) for d in ds])     # (G, L, n_pred)
    acc = 0.0
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        Dx = np.einsum('pg,gli->lpi', x, D)                                               # (L, p, n_pred)
        s = bands.theory_band({l: Dx[k] for k, l in enumerate(labs)}, up)
        acc = acc + (s**2).sum(0)
    return np.sqrt(acc/len(X))
