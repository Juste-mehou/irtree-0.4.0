"""Truncation constant of correlated discriminations (two groups).

The discriminations of a correlation group are a joint normal N(mu, Sigma)
truncated to the positive orthant, so the likelihood of Sigma carries
C(Sigma)^(-I), C = Pr(a > 0 in every coordinate).  With two groups C is a
bivariate normal probability (_log_orthant2, exact) and every update of
Sigma includes it; with three or more it is left out and run_chain warns
(issue #23).

Checks:
  * _log_orthant2 against SciPy's multivariate normal CDF;
  * the variance update and the rho update reproduce grid posteriors that
    include the constant (and differ from the ones that leave it out);
  * the inverse-Wishart correction (conjugate draw as an independence
    proposal) reproduces an importance-sampling posterior;
  * wiring: the acceptance key of the correction, and the warning for three
    groups.
"""
import math
import warnings

import numpy as np
import pytest
from scipy.stats import multivariate_normal

import irtree
from irtree import gibbs_samplers as gs
from irtree import mcmc_sampler as ms
from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.diagnostics import ess
from irtree.priors import InverseWishartPrior, InvGammaPrior, LKJPrior

MU = np.array([1.0, 1.0])


def _truncated_slopes(rng, n, var, rho):
    """n draws from N(MU, D R D) restricted to the positive quadrant."""
    sd = np.sqrt(var)
    S = np.diag(sd) @ np.array([[1.0, rho], [rho, 1.0]]) @ np.diag(sd)
    out = np.empty((0, 2))
    while out.shape[0] < n:
        x = rng.multivariate_normal(MU, S, size=4 * n)
        out = np.vstack([out, x[(x > 0).all(axis=1)]])
    return out[:n]


@pytest.mark.fast
def test_log_orthant2_matches_scipy():
    rng = np.random.default_rng(0)
    for _ in range(200):
        mu = rng.uniform(-1.0, 2.0, 2)
        var = rng.uniform(0.05, 2.0, 2)
        r = rng.uniform(-0.95, 0.95)
        sd = np.sqrt(var)
        S = np.diag(sd) @ np.array([[1.0, r], [r, 1.0]]) @ np.diag(sd)
        ref = multivariate_normal(mean=-mu, cov=S).cdf(np.zeros(2))
        assert abs(math.exp(ms._log_orthant2(mu, var, r)) - ref) < 1e-10


def _grid_stats(grid, logp):
    w = np.exp(logp - logp.max())
    w /= w.sum()
    m = float(np.sum(w * grid))
    return m, float(np.sqrt(np.sum(w * (grid - m) ** 2)))


@pytest.mark.fast
def test_variance_update_targets_the_truncated_posterior():
    rng = np.random.default_rng(1)
    var_true, rho = np.array([0.5, 0.4]), 0.5
    A = _truncated_slopes(rng, 40, var_true, rho)
    A_c, R = A - MU, np.array([[1.0, rho], [rho, 1.0]])
    n, vp = A.shape[0], InvGammaPrior(alpha=3.0, beta=1.0)
    Lam = np.linalg.inv(R)

    def logp(v1, with_C=True):
        v = np.array([v1, var_true[1]])
        Y = A_c / np.sqrt(v)
        out = (-0.5 * n * math.log(v1) - 0.5 * np.sum((Y @ Lam) * Y)
               + ms._log_variance_hyperprior(v1, vp))
        return out - n * ms._log_orthant2(MU, v, rho) if with_C else out

    grid = np.linspace(0.08, 2.5, 3000)
    m_C, sd_C = _grid_stats(grid, np.array([logp(g) for g in grid]))
    m_noC, _ = _grid_stats(grid, np.array([logp(g, False) for g in grid]))
    assert m_C > m_noC + 0.5 * sd_C          # the constant matters here

    def extra(v):
        return -n * ms._log_orthant2(MU, v, rho)

    vv, draws = var_true.copy(), []
    for _ in range(20000):
        vv, _ = ms._mh_dr_variance(A_c, R, vv, 0, vp, 0.5, rng, extra=extra)
        draws.append(vv[0])
    d = np.array(draws[2000:])
    assert abs(d.mean() - m_C) < 4.0 * sd_C / math.sqrt(ess(d)[0])
    assert abs(d.std() / sd_C - 1.0) < 0.08


@pytest.mark.fast
def test_rho_update_targets_the_truncated_posterior():
    rng = np.random.default_rng(2)
    var, rho_true = np.array([0.5, 0.5]), 0.3
    A = _truncated_slopes(rng, 40, var, rho_true)
    A_c, n = A - MU, A.shape[0]
    lp_prior = ms._corr_log_prior_fn(LKJPrior(eta=1.0))
    def prior_C(r):
        return lp_prior(r) - n * ms._log_orthant2(MU, var, r)

    def loglik(r):
        sd = np.sqrt(var)
        S = np.diag(sd) @ np.array([[1.0, r], [r, 1.0]]) @ np.diag(sd)
        return float(np.sum(multivariate_normal(np.zeros(2), S).logpdf(A_c)))

    grid = np.linspace(-0.95, 0.95, 1500)
    m_C, sd_C = _grid_stats(grid, np.array([loglik(r) + prior_C(r) for r in grid]))

    r, draws = 0.0, []
    for _ in range(20000):
        r, _ = ms._mh_rho_fisher_z(A_c, list(var), r, prior_C, 0.4, rng)
        draws.append(r)
    d = np.array(draws[2000:])
    assert abs(d.mean() - m_C) < 4.0 * sd_C / math.sqrt(ess(d)[0])
    assert abs(d.std() / sd_C - 1.0) < 0.08


@pytest.mark.fast
def test_inverse_wishart_correction_matches_importance_sampling():
    rng = np.random.default_rng(3)
    A = _truncated_slopes(rng, 30, np.array([0.5, 0.5]), 0.4)
    n = A.shape[0]
    Psi0, nu0 = InverseWishartPrior().resolved_params(2)

    def log_C(S):
        sd = np.sqrt(np.diag(S))
        return ms._log_orthant2(MU, np.diag(S), S[0, 1] / (sd[0] * sd[1]))

    # reference: conjugate draws weighted by C^(-I)
    props = [gs.gibbs_Sigma_invwishart(A, MU, Psi0, nu0, rng) for _ in range(40000)]
    lw = np.array([-n * log_C(S) for S in props])
    w = np.exp(lw - lw.max())
    w /= w.sum()
    ref = float(np.sum(w * np.array([S[0, 0] for S in props])))

    # the correction used in run_chain
    S, draws = props[0], []
    for _ in range(40000):
        Sp = gs.gibbs_Sigma_invwishart(A, MU, Psi0, nu0, rng)
        if math.log(rng.uniform()) < -n * (log_C(Sp) - log_C(S)):
            S = Sp
        draws.append(S[0, 0])
    d = np.array(draws)
    sd = d.std()
    assert abs(d.mean() - ref) < 4.0 * sd / math.sqrt(ess(d)[0]) + 0.01 * sd
    # and the plain conjugate mean is lower (the constant pushes variances up)
    plain = float(np.mean([S_[0, 0] for S_ in props]))
    assert ref > plain


def _two_or_three_node_data(R_nodes, seed=0, P=120, I=6):
    rng = np.random.default_rng(seed)
    if R_nodes == 2:
        mapping = np.array([[0., np.nan], [1., 0.], [1., 1.]])
    else:
        mapping = np.array([[0., np.nan, np.nan], [1., 0., np.nan], [1., 1., 0.], [1., 1., 1.]])
    spec = irtree.IRTreeSpec(mapping=mapping)
    Y = rng.integers(0, mapping.shape[0], size=(P, I))
    return spec, expand_data(Y + 1, spec, categories_start=1)


@pytest.mark.fast
def test_two_group_inverse_wishart_reports_the_correction():
    spec, d = _two_or_three_node_data(2)
    nodes = [irtree.ProbitTwoPLNode(), irtree.ProbitTwoPLNode()]
    pr = irtree.build_default_priors(spec, nodes)
    pr.set("a.correlation", InverseWishartPrior())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = irtree.run_chain(d, nodes, pr, n_iter=200, n_warmup=50, warmup_mode="fixed",
                               seed=1, spec=spec, progress=False,
                               constraints=Constraints(a_corr=[[1, 2]]))
    assert 0.0 < res.accept_rates["a.cov_mh_0"] <= 1.0


@pytest.mark.fast
def test_three_groups_warn_and_two_do_not():
    for R_nodes, expect in ((3, True), (2, False)):
        spec, d = _two_or_three_node_data(R_nodes)
        nodes = [irtree.ProbitTwoPLNode() for _ in range(R_nodes)]
        pr = irtree.build_default_priors(spec, nodes)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            irtree.run_chain(d, nodes, pr, n_iter=20, n_warmup=5, warmup_mode="fixed", seed=1,
                             spec=spec, progress=False,
                             constraints=Constraints(a_corr=[list(range(1, R_nodes + 1))]))
        hit = any("issues/23" in str(w.message) for w in rec)
        assert hit is expect
