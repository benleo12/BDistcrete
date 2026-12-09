"""The G-generator pieces the thrust application (three_bands.py, directlib.py) needs for the three-generator
mixture, written for G generators and checked against the two-generator functions of directlib.py at G = 2.

Superseded by app/g3lib.py, which the paper's chain uses. The paper's prior on the shares is Dirichlet with total
concentration two (parameters 2/G each, flat at G = 2; g3lib.dirichlet, gentune.mixture.share_moments). This
first version took the flat distribution on the simplex instead, Dirichlet(1, ..., 1), which at G = 3 is not the
paper's; its defaults below are that flat prior.

The flat prior on the fractions is the Dirichlet(1, ..., 1) distribution on the simplex
xi_1 + ... + xi_G = 1. Its moments, for Dirichlet(alpha) with alpha_0 = sum alpha:
    E[xi_g]        = alpha_g / alpha_0
    E[xi_g xi_h]   = alpha_g (alpha_h + delta_gh) / (alpha_0 (alpha_0 + 1))
so for the flat prior E[xi_g xi_h] = (1 + delta_gh) / (G (G + 1)): 1/3 and 1/6 at G = 2 (directlib.xi_moments(0, 1)),
1/6 and 1/12 at G = 3. The linear mixture y = sum_g xi_g y_g then has mean sum_g E[xi_g] y_g and covariance
    sum_gh Cov(xi_g, xi_h) y_g y_h^T + sum_g E[xi_g^2] J_g V_g J_g^T + sum_gh E[xi_g xi_h] J_g C J_h^T,
which is directlib.mix_cov at G = 2 (Cov = Var(xi) [[1, -1], [-1, 1]] gives Var(xi) delta delta^T).
The theory band (D9) averages sigma_pm^2 of the displacement sum_g xi_g d_g over the prior; at G = 3 this is a
two-dimensional average over the triangle, done here on the centroids of a uniform triangulation (n^2 equal
cells; the second moments of the prior are reproduced to 2e-5 at n = 300, checked below).
In the three-generator head the fractions are (x_H, x_P) = theta[-2:], Sherpa is (0, 0), Herwig (1, 0), Pythia (0, 1).
    python mixg.py          (self-test)
"""
import numpy as np


def dirichlet_moments(G, alpha=None):
    """(E[xi], E[xi xi^T], Cov[xi]) of Dirichlet(alpha), flat (alpha = 1) by default."""
    a = np.ones(G) if alpha is None else np.asarray(alpha, np.float64)
    a0 = a.sum()
    m = a / a0
    e2 = (np.outer(a, a) + np.diag(a)) / (a0 * (a0 + 1))
    return m, e2, e2 - np.outer(m, m)


GEN3 = (('S', (0.0, 0.0)), ('H', (1.0, 0.0)), ('P', (0.0, 1.0)))


def at_fraction3(theta, gen):
    """theta of the three-generator head with the fractions set to generator gen ('S', 'H' or 'P')."""
    t = np.array(theta, np.float64)
    t[-2:] = dict(GEN3)[gen]
    return t


def mix_cov_g(Exx, Cxx, ys=None, own=(), shared=()):
    """Covariance of y = sum_g xi_g y_g, xi independent of the inputs of each y_g.
    ys: list of y_g at the central point (the generator band), own: list of (J_g, V_g) (V a vector or a matrix),
    shared: list of (J_list, C), one slope per generator in a shared input of covariance C."""
    out = 0.0
    G = len(Exx)
    if ys is not None:
        Y = np.asarray(ys, np.float64)
        out = out + np.einsum('gh,gi,hj->ij', Cxx, Y, Y)
    for g, (J, V) in enumerate(own):
        if J is None or Exx[g, g] == 0:
            continue
        V = np.asarray(V, np.float64)
        out = out + Exx[g, g] * (J @ (np.diag(V) if V.ndim == 1 else V) @ J.T)
    for Js, C in shared:
        for g in range(G):
            for h in range(G):
                if Js[g] is None or Js[h] is None or Exx[g, h] == 0:
                    continue
                out = out + Exx[g, h] * (Js[g] @ C @ Js[h].T)
    return out


def simplex_grid(G, n=200):
    """Barycentric points of a uniform grid on the simplex (the cell centroids at G = 3) and equal weights;
    at G = 2 the midpoints of n intervals of [0, 1]."""
    if G == 2:
        x = (np.arange(n) + 0.5) / n
        return np.stack([1 - x, x], 1), np.full(n, 1.0 / n)
    assert G == 3
    pts = []
    for i in range(n):
        for j in range(n - i):
            pts.append(((i + 1/3) / n, (j + 1/3) / n))           # upward cell centroid
            if i + j < n - 1:
                pts.append(((i + 2/3) / n, (j + 2/3) / n))       # downward cell centroid
    p = np.array(pts)
    X = np.column_stack([1 - p.sum(1), p])
    return X, np.full(len(X), 1.0 / len(X))


def thband_mix_g(ds, sigma2_of, n=200):
    """The theory band of the G-generator linear mixture: sigma^2 of the displacement sum_g xi_g d_g averaged over
    the flat prior. ds = list of {label: array} per generator; sigma2_of({label: array}) -> sigma^2 (array), e.g.
    lambda d: directlib.thband(...)**2 for sigma_+ or sigma_-. Returns sqrt of the average."""
    X, w = simplex_grid(len(ds), n)
    labs = list(ds[0])
    acc = 0.0
    for x, wt in zip(X, w):
        d = {l: sum(x[g] * np.asarray(ds[g][l], np.float64) for g in range(len(ds))) for l in labs}
        acc = acc + wt * np.asarray(sigma2_of(d), np.float64)
    return np.sqrt(acc)


if __name__ == '__main__':
    m2, e2, c2 = dirichlet_moments(2)
    assert np.allclose(e2, [[1/3, 1/6], [1/6, 1/3]]) and np.allclose(c2, np.array([[1, -1], [-1, 1]]) / 12)
    m3, e3, c3 = dirichlet_moments(3)
    assert np.allclose(m3, 1/3) and np.allclose(np.diag(e3), 1/6) and np.allclose(e3[0, 1], 1/12)
    assert np.allclose(np.diag(c3), 1/18) and np.allclose(c3[0, 1], -1/36) and np.allclose(c3.sum(1), 0)
    # generator band at G = 2 equals Var(xi) delta delta^T
    rng = np.random.default_rng(1)
    yS, yH = rng.normal(size=4), rng.normal(size=4)
    assert np.allclose(mix_cov_g(e2, c2, ys=[yS, yH]), np.outer(yH - yS, yH - yS) / 12)
    # the grids reproduce the second moments of the flat prior
    for G, E in ((2, e2), (3, e3)):
        X, w = simplex_grid(G, 300)
        assert np.allclose(np.einsum('n,ng,nh->gh', w, X, X), E, atol=2e-5), G
    # theory band: a quadratic sigma^2 averages exactly to the moments
    ds = [{'a': np.array([1.0])}, {'a': np.array([-2.0])}, {'a': np.array([0.5])}]
    v = np.array([1.0, -2.0, 0.5])
    assert np.isclose(thband_mix_g(ds, lambda d: d['a']**2, n=300)[0]**2, v @ e3 @ v, rtol=1e-4)
    t = at_fraction3(np.zeros(26), 'P')
    assert tuple(t[-2:]) == (0.0, 1.0)
    print('mixg self-test OK: flat Dirichlet E[xi_g xi_h] =', np.round(e3, 4).tolist())
