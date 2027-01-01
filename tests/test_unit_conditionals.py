"""Axis 1, sampler output: every exact Gibbs draw against its full conditional.

Each test fixes all conditioning variables, derives the full conditional from
the model (here or in ``_harness``, never by calling the function under test),
draws many times, and compares mean and variance in Monte Carlo standard
errors (TESTING.md Section 4.1).  Notebook 10 is the inspectable form.
"""
import numpy as np
import pytest
from scipy import stats
from scipy.special import ndtr

import irtree.gibbs_samplers as gs
import tests._harness as h

N = 8000
P, I = 40, 4


def _repeat(fn, n=N, seed=0):
    """n independent draws from one generator (the inputs never change)."""
    rng = np.random.default_rng(seed)
    return np.array([fn(rng) for _ in range(n)], dtype=float)


@pytest.fixture
def node():
    """Fixed inputs of one binary node: 2PL, covariate offset, missing cells."""
    rng = np.random.default_rng(3)
    theta, b = rng.normal(size=P), rng.normal(size=I)
    a = np.array([0.6, 1.0, 1.4, 1.8])
    offset = rng.normal(0, 0.6, (P, I))
    T = h.random_relevance(P, I, 0.25, rng)
    Z = h.simulate_augmented_Z(h.simulate_probit_cell_means(theta, b, a, offset), rng)
    row, col = h.relevant_index(T)
    return dict(theta=theta, b=b, a=a, offset=offset, T=T, Z=Z, row=row, col=col)


# ---------------------------------------------------------------------------
# Latent responses and guessing indicators
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("slopes, covariates", [(False, False), (True, False), (True, True)])
def test_sample_Z(node, slopes, covariates):
    """Normal with mean a(theta - b + offset), truncated by the response."""
    a, off = node["a"] if slopes else None, node["offset"] if covariates else None
    Y = (np.random.default_rng(4).random((P, I)) < 0.5).astype(float)
    eta = h.simulate_probit_cell_means(node["theta"], node["b"], a, off)
    row, col = node["row"], node["col"]
    draws = _repeat(lambda r: gs.sample_Z(Y, node["theta"], node["b"], node["T"], row, col, r,
                                          a=a, offset=off)[row, col])
    y = Y[row, col]
    assert np.all((draws > 0) == (y == 1))
    target = [h.truncnorm_moments(m, 1.0, lower=0.0 if k else None, upper=None if k else 0.0)
              for m, k in zip(eta[row, col], y, strict=True)]
    h.assert_moments(draws, *np.transpose(target), label="Z")


@pytest.mark.parametrize("slopes", [False, True])
def test_sample_Z_grm(node, slopes):
    """Normal with mean a(theta + offset) between the cut points a tau."""
    tau = np.sort(np.random.default_rng(5).normal(size=(I, 2)), axis=1)
    a = node["a"] if slopes else np.ones(I)
    Y = np.random.default_rng(6).integers(0, 3, (P, I)).astype(float)
    row, col = node["row"], node["col"]
    draws = _repeat(lambda r: gs.sample_Z_grm(
        Y, node["theta"], tau, node["T"], row, col, 3, r, offset=node["offset"],
        a=a if slopes else None)[row, col])
    cuts = np.column_stack([np.full(I, -np.inf), a[:, None] * tau, np.full(I, np.inf)])
    y = Y[row, col].astype(int)
    lo, hi = cuts[col, y], cuts[col, y + 1]
    assert np.all((draws >= lo) & (draws <= hi))
    mean = (a * (node["theta"][:, None] + node["offset"]))[row, col]
    target = [h.truncnorm_moments(m, 1.0, l_, u_) for m, l_, u_ in zip(mean, lo, hi, strict=True)]
    h.assert_moments(draws, *np.transpose(target), label="Z (GRM)")


def test_sample_U_3pl(node):
    """Bayes' rule: Pr(guessed | correct) = c / [c + (1 - c) Phi(eta)]; an
    incorrect response was never a guess."""
    c = np.array([0.1, 0.2, 0.3, 0.4])
    Y = (np.random.default_rng(7).random((P, I)) < 0.6).astype(float)
    row, col = node["row"], node["col"]
    draws = _repeat(lambda r: gs.sample_U_3pl(Y, node["theta"], node["b"], node["a"], c, node["T"],
                                              row, col, r, offset=node["offset"]))
    assert not draws[:, (Y == 0) | ~node["T"]].any()
    ability = ndtr(h.simulate_probit_cell_means(node["theta"], node["b"], node["a"], node["offset"]))
    p = c / (c + (1 - c) * ability)
    right = (Y == 1) & node["T"]
    # Binomial standard error under the model: rare guesses have few successes.
    z = (draws[:, right].mean(axis=0) - p[right]) / np.sqrt(p[right] * (1 - p[right]) / N)
    assert np.abs(z).max() < 4.5


# ---------------------------------------------------------------------------
# Item parameters
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("slopes", [False, True])
def test_gibbs_b(node, slopes):
    """Normal regression of a theta - Z on a, with a prior mean that is not 0."""
    a, tau2, mu = node["a"] if slopes else None, 0.7, 1.2
    draws = _repeat(lambda r: gs.gibbs_b(node["Z"], node["theta"], tau2, node["T"], node["row"],
                                         node["col"], r, a=a, prior_mean=mu))
    target = []
    for i in range(I):
        t = node["T"][:, i]
        design = np.full((t.sum(), 1), -1.0 if a is None else -a[i])
        y = node["Z"][t, i] + design[0, 0] * node["theta"][t]      # Z = a theta - a b + e
        m, V = h.analytic_normal_normal(design, y, tau2, mu0=[mu])
        target.append((m[0], V[0, 0]))
    h.assert_moments(draws, *np.transpose(target), label="b")


def test_gibbs_b_with_bounds(node):
    """The same Normal, truncated to the bounds of the prior (the last item lies
    more than 10 standard deviations below them)."""
    draws = _repeat(lambda r: gs.gibbs_b(node["Z"], node["theta"], 2.0, node["T"], node["row"],
                                         node["col"], r, a=node["a"], prior_lower=-0.4,
                                         prior_upper=0.5))
    assert draws.min() >= -0.4 and draws.max() <= 0.5
    target = []
    for i in range(I):
        m, v = h.analytic_b_scalar(node["Z"][:, i], node["theta"], node["T"][:, i], 2.0, node["a"][i])
        lo, hi = (-0.4 - m) / np.sqrt(v), (0.5 - m) / np.sqrt(v)
        target.append(stats.truncnorm.stats(lo, hi, loc=m, scale=np.sqrt(v)))
    h.assert_moments(draws, *np.transpose(target), label="b, bounded")


@pytest.mark.parametrize("common", [False, True])
def test_gibbs_a(node, common):
    """Regression of Z on theta - b + offset, truncated to the prior's bounds."""
    mean, var, lo, hi = 1.0, 0.3, 0.2, 1.5
    draws = _repeat(lambda r: gs.gibbs_a(
        node["Z"], node["theta"], node["b"], node["row"], node["col"], mean, var, lo, r,
        n_items=I, offset=node["offset"], common=common, upper=hi))
    assert draws.min() > lo and draws.max() < hi
    x = np.where(node["T"], node["theta"][:, None] - node["b"] + node["offset"], 0.0)
    sxx, sxz = (x ** 2).sum(axis=0), (x * node["Z"]).sum(axis=0)
    if common:
        assert np.all(draws == draws[:, :1])
        sxx, sxz = np.full(I, sxx.sum()), np.full(I, sxz.sum())
    v = 1.0 / (1.0 / var + sxx)
    target = [h.truncnorm_moments(v_ * (mean / var + s), np.sqrt(v_), lo, hi)
              for v_, s in zip(v, sxz, strict=True)]
    h.assert_moments(draws, *np.transpose(target), label="a")


def test_gibbs_c_3pl(node):
    """Beta: every relevant cell is a trial, and U = 1 counts as a success."""
    U = (np.random.default_rng(8).random((P, I)) < [0.1, 0.2, 0.3, 0.4]).astype(np.int8)
    Y = np.maximum(U, np.random.default_rng(9).random((P, I)) < 0.4).astype(float)
    draws = _repeat(lambda r: gs.gibbs_c_3pl(U, Y, node["row"], node["col"], 5.0, 17.0, I, r))
    al, be = np.transpose([h.analytic_beta_conjugate(U[node["T"][:, i], i].sum(),
                                                     node["T"][:, i].sum(), 5.0, 17.0)
                           for i in range(I)])
    h.assert_moments(draws, al / (al + be), al * be / ((al + be) ** 2 * (al + be + 1)), label="c")


@pytest.mark.parametrize("slopes", [False, True])
def test_gibbs_thresholds_grm(slopes):
    """The prior of each threshold, truncated by its neighbours and by the
    latent responses on either side.  With two thresholds the second is drawn
    given the new first one, so its moments are averaged over those draws."""
    n, mu0, tau2 = 9, 0.3, 1.5
    a = np.array([0.7, 1.6]) if slopes else np.ones(2)
    Y = np.tile(np.repeat([0.0, 1.0, 2.0], 3)[:, None], (1, 2))
    # latent responses on the scale of the thresholds: sparse, so bounds are wide
    z = np.column_stack([np.r_[-2.1, -1.2, -0.8, -0.1, 0.1, 0.3, 1.1, 1.6, 2.4],
                         np.r_[-1.5, -0.9, -0.6, 0.0, 0.2, 0.4, 0.9, 1.3, 1.9]])
    T = np.ones((n, 2), bool)
    T[2, 0] = False                       # a cell that must not bound the first threshold
    row, col = np.where(T)
    old = np.array([[-0.5, 0.7], [-0.3, 0.6]])
    draws = _repeat(lambda r: gs.gibbs_thresholds_grm(z * a, Y, T, row, col, 3, r, old_thresholds=old,
                                                      mu_0=mu0, tau2=tau2, a=a if slopes else None))
    sd = np.sqrt(tau2)
    lower = np.array([-1.2, -0.6])        # largest relevant z in category 0
    first = [h.truncnorm_moments(mu0, sd, lo, hi) for lo, hi in zip(lower, (-0.1, 0.0), strict=True)]
    h.assert_moments(draws[:, :, 0], *np.transpose(first), label="tau 1")
    # category 1 ends at 0.3 / 0.4, above every possible tau 1, so tau 2 does not depend on it
    second = [h.truncnorm_moments(mu0, sd, lo, hi) for lo, hi in ((0.3, 1.1), (0.4, 0.9))]
    h.assert_moments(draws[:, :, 1], *np.transpose(second), label="tau 2")


def test_gibbs_thresholds_grm_with_an_empty_category():
    """Nobody used category 1 and no response bounds tau 1 from above: only the
    order does.  tau 2 is the prior truncated to (max(tau 1, z in 1), z in 2)."""
    Y = np.array([[0.0], [0.0], [2.0]])
    z = np.array([[-1.0], [-0.4], [0.8]])
    row, col = np.where(np.ones((3, 1), bool))
    draws = _repeat(lambda r: gs.gibbs_thresholds_grm(z, Y, np.ones((3, 1), bool), row, col, 3, r,
                                                      old_thresholds=np.array([[0.0, 0.5]]),
                                                      mu_0=0.0, tau2=1.0)[0])
    h.assert_moments(draws[:, 0], *h.truncnorm_moments(0.0, 1.0, -0.4, 0.5), label="tau 1")
    cond = np.array([h.truncnorm_moments(0.0, 1.0, t, 0.8) for t in draws[:, 0]])
    z2 = (draws[:, 1] - cond[:, 0]) / np.sqrt(cond[:, 1])       # mean 0, variance 1
    h.assert_moments(z2, 0.0, 1.0, label="tau 2 given tau 1")


# ---------------------------------------------------------------------------
# Variances
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("draw", [gs.gibbs_sigma2, gs.gibbs_b_variance, gs.gibbs_variance_invgamma])
def test_variance_draws(draw):
    """Inverse gamma with shape alpha + n/2 and scale beta + sum(x^2)/2."""
    x = np.random.default_rng(11).normal(0, 1.4, 30)
    draws = _repeat(lambda r: draw(x, 3.0, 2.0, r))
    h.assert_moments(draws, *h.invgamma_moments(*h.analytic_invgamma(x, 3.0, 2.0)), label=draw.__name__)


def test_variance_draw_around_a_mean():
    x = np.random.default_rng(12).normal(2.0, 1.0, 30)
    draws = _repeat(lambda r: gs.gibbs_variance_invgamma(x, 3.0, 2.0, r, mean=1.5))
    target = h.invgamma_moments(*h.analytic_invgamma(x, 3.0, 2.0, mean=1.5))
    h.assert_moments(draws, *target, label="variance around a mean")


def test_gibbs_Sigma_invwishart():
    """Inverse Wishart with scale Psi0 + S and nu0 + n degrees of freedom."""
    rng = np.random.default_rng(13)
    n, mu0, nu0 = 25, np.array([0.5, -0.2]), 5
    x = rng.multivariate_normal(mu0, [[1.0, 0.5], [0.5, 2.0]], n)
    Psi0 = np.array([[1.0, 0.2], [0.2, 1.5]])
    draws = _repeat(lambda r: gs.gibbs_Sigma_invwishart(x, mu0, Psi0, nu0, r))
    Psi, nu, G = Psi0 + (x - mu0).T @ (x - mu0), nu0 + n, 2
    d = np.diag(Psi)
    var = (((nu - G + 1) * Psi ** 2 + (nu - G - 1) * np.outer(d, d))
           / ((nu - G) * (nu - G - 1) ** 2 * (nu - G - 3)))
    h.assert_moments(draws, Psi / (nu - G - 1), var, label="Sigma")


# ---------------------------------------------------------------------------
# Traits
# ---------------------------------------------------------------------------

def _joint_draws_match(draws, mean, V, label):
    """Means, variances, and the covariances through whitened draws."""
    h.assert_moments(draws, mean, np.diagonal(V, axis1=-2, axis2=-1), label=label)
    L = np.linalg.inv(np.linalg.cholesky(V))
    w = np.einsum("...ab,n...b->n...a", L, draws - mean)
    if w.shape[-1] == 1:
        return
    a, b = np.triu_indices(w.shape[-1], 1)
    prod = w[..., a] * w[..., b]                     # mean 0, variance 1 when V is right
    h.assert_mean(prod, 0.0, n_se=4.5, label=f"{label}, covariance")


def _trait_problem():
    """Three nodes on three traits: Rasch, 2PL, graded response (theta only)."""
    rng = np.random.default_rng(14)
    n_p, n_i = 6, 5
    Sigma = np.array([[1.0, 0.5, 0.2], [0.5, 1.5, -0.3], [0.2, -0.3, 0.8]])
    b = [rng.normal(size=n_i) for _ in range(3)]
    a = [None, np.array([0.5, 0.8, 1.1, 1.4, 1.7]), None]
    T = [h.random_relevance(n_p, n_i, 0.3, rng) for _ in range(3)]
    Z = [rng.normal(size=(n_p, n_i)) for _ in range(3)]
    idx = [h.relevant_index(t) for t in T]
    S, n = gs.compute_suff_stats(Z, b, T, [k[0] for k in idx], [k[1] for k in idx],
                                 [False, False, True], a_list=a)
    # the same posterior from the stacked regression Z = a theta - a b + e
    means, covs = [], []
    for p in range(n_p):
        prec, rhs = np.linalg.inv(Sigma), np.zeros(3)
        for r in range(3):
            for i in np.flatnonzero(T[r][p]):
                slope = 1.0 if a[r] is None else a[r][i]
                shift = 0.0 if r == 2 else slope * b[r][i]
                prec[r, r] += slope ** 2
                rhs[r] += slope * (Z[r][p, i] + shift)
        covs.append(np.linalg.inv(prec))
        means.append(covs[-1] @ rhs)
    return S, n, Sigma, np.array(means), np.array(covs)


def test_gibbs_theta_correlated():
    S, n, Sigma, mean, V = _trait_problem()
    _joint_draws_match(_repeat(lambda r: gs.gibbs_theta_correlated(S, n, Sigma, r)), mean, V, "theta")


def test_gibbs_theta_given():
    """Traits 1 and 3 given trait 2: the conditional of the joint posterior."""
    S, n, Sigma, mean, V = _trait_problem()
    theta = np.random.default_rng(15).normal(size=mean.shape)
    draws = _repeat(lambda r: gs.gibbs_theta_given(S, n, Sigma, theta, [0, 2], r))
    g = np.array([0, 2])
    B = V[:, g, 1] / V[:, 1, 1][:, None]
    cond = mean[:, g] + B * (theta[:, 1] - mean[:, 1])[:, None]
    cov = V[:, g][:, :, g] - np.einsum("pa,pb->pab", B, V[:, 1, g])
    _joint_draws_match(draws, cond, cov, "theta given")


def test_gibbs_theta_correlated_with_bounds():
    """Independent traits, element-wise bounds, posteriors on both sides of them."""
    S = np.array([[0.5, 14.0], [-3.0, 90.0], [-60.0, 1.0]])
    n, sigma2 = np.full((3, 2), 6.0), np.array([1.0, 2.0])
    draws = _repeat(lambda r: gs.gibbs_theta_correlated(S, n, np.diag(sigma2), r, prior_lower=-0.5,
                                                        prior_upper=1.0))
    assert draws.min() >= -0.5 and draws.max() <= 1.0
    v = 1.0 / (1.0 / sigma2 + n)
    lo, hi = (-0.5 - v * S) / np.sqrt(v), (1.0 - v * S) / np.sqrt(v)
    mean, var = stats.truncnorm.stats(lo, hi, loc=v * S, scale=np.sqrt(v))
    h.assert_moments(draws, mean, var, label="theta, bounded")


def test_correlated_traits_stay_inside_their_bounds_far_from_them():
    """The fallback for posteriors that rejection cannot reach."""
    Sigma = np.array([[1.0, 0.5], [0.5, 1.0]])
    draw = gs.gibbs_theta_correlated(np.array([[-200.0, 300.0]]), np.full((1, 2), 10.0), Sigma,
                                     np.random.default_rng(20), prior_lower=-0.5, prior_upper=1.0)
    assert np.all((draw >= -0.5) & (draw <= 1.0))


def test_nodes_on_one_trait_add_their_statistics():
    S, n, *_ = _trait_problem()
    S2, n2 = gs.reduce_suff_stats_to_dims(S, n, [[0, 2], [1]])
    np.testing.assert_allclose(S2, np.column_stack([S[:, 0] + S[:, 2], S[:, 1]]))
    np.testing.assert_allclose(n2, np.column_stack([n[:, 0] + n[:, 2], n[:, 1]]))


def test_build_sigma():
    R = np.array([[1.0, 0.4], [0.4, 1.0]])
    np.testing.assert_allclose(gs.build_sigma(np.array([4.0, 9.0]), R), [[4.0, 2.4], [2.4, 9.0]])


# ---------------------------------------------------------------------------
# Locations correlated across nodes
# ---------------------------------------------------------------------------

def _correlated_b_problem():
    rng = np.random.default_rng(16)
    Sigma = np.array([[1.2, 0.6], [0.6, 0.9]])
    theta = [rng.normal(size=12) for _ in range(2)]
    T = [h.random_relevance(12, 3, 0.3, rng) for _ in range(2)]
    a = [None, np.array([0.6, 1.0, 1.5])]
    Z = [rng.normal(size=(12, 3)) for _ in range(2)]
    S, N_, mean, V = np.zeros((3, 2)), np.zeros((3, 2)), [], []
    for i in range(3):
        for g in range(2):
            t, s = T[g][:, i], 1.0 if a[g] is None else a[g][i]
            N_[i, g] = t.sum() * s ** 2                          # Z = s theta - s b + e
            S[i, g] = s * np.sum(s * theta[g][t] - Z[g][t, i])
        V.append(np.linalg.inv(np.linalg.inv(Sigma) + np.diag(N_[i])))
        mean.append(V[-1] @ S[i])
    return Sigma, theta, T, a, Z, S, N_, np.array(mean), np.array(V)


def test_gibbs_b_correlated_from_stats():
    Sigma, *_, S, N_, mean, V = _correlated_b_problem()
    draws = _repeat(lambda r: np.column_stack(gs.gibbs_b_correlated_from_stats(S, N_, Sigma, r)))
    _joint_draws_match(draws, mean, V, "correlated b")


def test_gibbs_b_correlated_rng():
    Sigma, theta, T, a, Z, _S, _N, mean, V = _correlated_b_problem()
    idx = [h.relevant_index(t) for t in T]
    draws = _repeat(lambda r: np.column_stack(gs.gibbs_b_correlated_rng(
        Z, theta, [np.zeros(3)] * 2, T, [k[0] for k in idx], [k[1] for k in idx], a, Sigma, r)))
    _joint_draws_match(draws, mean, V, "correlated b (from Z)")


# ---------------------------------------------------------------------------
# Covariate coefficients and missing covariate values
# ---------------------------------------------------------------------------

def _latent_residuals(rng, n_p=12, n_i=5):
    """Two nodes with their own masks; the second has discriminations."""
    E = [rng.normal(size=(n_p, n_i)) for _ in range(2)]
    M = [h.random_relevance(n_p, n_i, 0.3, rng) for _ in range(2)]
    return E, M, [None, rng.uniform(0.5, 1.8, n_i)]


@pytest.mark.parametrize("kind", ["x", "q", "w"])
def test_gibbs_coef_pooled(kind):
    """The regression with one row per relevant cell, stacked over both nodes."""
    rng = np.random.default_rng(17)
    E, M, a = _latent_residuals(rng)
    design = rng.normal(size={"x": (12, 2), "q": (5, 2), "w": (12, 5, 2)}[kind])
    mu0 = np.array([0.5, -1.0])
    draws = _repeat(lambda r: gs.gibbs_coef_pooled(kind, [0, 1], E, M, a, design, 0.8, r, prior_mean=mu0))
    rows, y = [], []
    for r in range(2):
        for p, i in zip(*np.where(M[r]), strict=True):
            d = design[p] if kind == "x" else design[i] if kind == "q" else design[p, i]
            rows.append(d * (1.0 if a[r] is None else a[r][i]))
            y.append(E[r][p, i])
    mean, V = h.analytic_normal_normal(np.array(rows), y, 0.8, mu0=mu0)
    _joint_draws_match(draws, mean, V, f"coefficient {kind}")


@pytest.mark.parametrize("kind", ["x", "q", "w"])
def test_missing_covariate_draws(kind):
    """The missing features of a unit are regression coefficients, with the
    nodes' own coefficients as the design; the observed ones stay fixed."""
    rng = np.random.default_rng(18)
    E, M, a = _latent_residuals(rng)
    coef = [np.array([0.8, -0.5, 0.3]), np.array([0.4, 0.9, -0.7])]
    shape = {"x": (12, 3), "q": (5, 3), "w": (12, 5, 3)}[kind]
    values, observed = rng.normal(size=shape), np.ones(shape, bool)
    units = np.array([[2, 1], [7, 3]]) if kind == "w" else np.array([1, 3])
    at = [tuple(u) if kind == "w" else (u,) for u in units]
    if kind == "w":
        M[0][2, 1] = M[1][2, 1] = True
        M[0][7, 3] = M[1][7, 3] = False             # no response: the prior comes back
    observed[at[0]] = [False, True, False]          # two missing features
    observed[at[1]] = [True, False, True]           # one missing feature
    fn = {"x": gs.gibbs_X_missing, "q": gs.gibbs_Q_missing, "w": gs.gibbs_W_missing}[kind]
    m0, v0 = 0.4, 1.3
    draws = _repeat(lambda r: fn(units, E, M, a, coef, values.copy(), observed, m0, v0, r))
    keep = np.ones(shape, bool)
    for u in at:
        miss = np.flatnonzero(~observed[u])
        keep[u][miss] = False
        rows, y = [np.zeros(len(miss))], [0.0]
        for r in range(2):
            for p, i in zip(*np.where(M[r]), strict=True):
                if (p, i) != u if kind == "w" else (p if kind == "x" else i) != u[0]:
                    continue
                s = 1.0 if a[r] is None else a[r][i]
                rows.append(s * coef[r][miss])
                y.append(E[r][p, i] - s * values[u][observed[u]] @ coef[r][observed[u]])
        mean, V = h.analytic_normal_normal(np.array(rows), y, v0, mu0=np.full(len(miss), m0))
        _joint_draws_match(draws[(slice(None), *u)][:, miss], mean, V, f"missing {kind}")
    assert np.all(draws[:, keep] == values[keep])


# ---------------------------------------------------------------------------
# The truncated normal under all of them
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mu, lo, hi", [(0.0, -1.0, 0.5), (3.0, -np.inf, 0.0), (-9.0, 0.0, np.inf),
                                        (0.0, 12.0, 13.0), (0.0, -np.inf, np.inf)])
def test_truncnorm_draw(mu, lo, hi):
    """The distribution function of the draws, also far in a tail."""
    x = gs.truncnorm_draw(np.full(20_000, mu), 1.0, lo, hi, np.random.default_rng(19))
    assert x.min() >= lo and x.max() <= hi
    dist = stats.truncnorm(lo - mu, hi - mu, loc=mu)
    assert stats.kstest(x, dist.cdf).pvalue > 1e-4
