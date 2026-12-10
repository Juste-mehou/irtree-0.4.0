"""Variances of correlated populations: Sigma = D R D with R != I.

The full conditional of a variance v_k then involves R:

    p(v_k | X, R, v_-k)  ∝  prod_i N(x_i; 0, D R D) * p(v_k),

whose exponent has a term in 1/s_k AND a term in 1/s_k^2 (s_k = sqrt v_k),
so it is not inverse-gamma under any prior.  The inverse-gamma draw from one
dimension's values alone, used before, is the posterior given that
dimension only; it ignores what the other dimensions say through R.

Checks:
  * the MH kernel reproduces the grid posterior of v_k with R != I, and the
    former one-dimension inverse-gamma draw does not (fast);
  * with R = I the kernel reproduces the exact inverse-gamma posterior (fast);
  * correlated trait dimensions and correlated b-groups take the MH update,
    independent ones keep the exact draw (fast).
"""
import math
import warnings

import numpy as np
import pytest

import irtree
from irtree import mcmc_sampler as ms
from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.diagnostics import ess
from irtree.priors import FixedCorrelation, InvGammaPrior, LKJPrior, NormalPrior

ALPHA, BETA = 3.0, 2.0


def _sample_x(rng, n, v, rho):
    Rm = np.array([[1.0, rho], [rho, 1.0]])
    Dm = np.diag(np.sqrt(v))
    return rng.multivariate_normal(np.zeros(2), Dm @ Rm @ Dm, size=n), Rm


def _grid_posterior(X, Rm, v, k, grid):
    Lam = np.linalg.inv(Rm)
    lp = np.empty_like(grid)
    for j, g in enumerate(grid):
        vv = np.array(v, float)
        vv[k] = g
        Y = X / np.sqrt(vv)[None, :]
        lp[j] = (-0.5 * X.shape[0] * math.log(g) - 0.5 * np.sum((Y @ Lam) * Y)
                 - (ALPHA + 1.0) * math.log(g) - BETA / g)
    w = np.exp(lp - lp.max())
    w /= w.sum()
    m = float(np.sum(w * grid))
    return m, float(np.sqrt(np.sum(w * (grid - m) ** 2)))


def _run_kernel(X, Rm, v, k, n, seed):
    rng = np.random.default_rng(seed)
    vp = InvGammaPrior(alpha=ALPHA, beta=BETA)
    vv = np.array(v, float)
    out = np.empty(n)
    for t in range(n):
        vv, _ = ms._mh_dr_variance(X, Rm, vv, k, vp, 0.25, rng)
        out[t] = vv[k]
    return out[n // 10:]


@pytest.mark.fast
def test_kernel_matches_grid_posterior_with_correlation():
    rng = np.random.default_rng(0)
    v_true = np.array([1.5, 0.7])
    X, Rm = _sample_x(rng, 300, v_true, 0.8)
    grid = np.linspace(0.6, 3.0, 4000)
    m_grid, sd_grid = _grid_posterior(X, Rm, v_true, 0, grid)

    draws = _run_kernel(X, Rm, v_true, 0, 40000, 1)
    e = ess(draws)[0]
    assert abs(draws.mean() - m_grid) < 4.0 * sd_grid / math.sqrt(e)
    assert abs(draws.std() / sd_grid - 1.0) < 0.06

    # The former update: InvGamma(alpha + n/2, beta + sum x_1^2 / 2), i.e. the
    # posterior given dimension 1 alone.  Here it is far too wide.
    a_ = ALPHA + X.shape[0] / 2
    b_ = BETA + 0.5 * float(np.sum(X[:, 0] ** 2))
    sd_old = b_ / ((a_ - 1.0) * math.sqrt(a_ - 2.0))
    assert sd_old / sd_grid > 1.3


@pytest.mark.fast
def test_kernel_reduces_to_inverse_gamma_without_correlation():
    rng = np.random.default_rng(2)
    X, _ = _sample_x(rng, 200, np.array([0.9, 1.3]), 0.0)
    draws = _run_kernel(X, np.eye(2), [0.9, 1.3], 1, 40000, 3)
    a_ = ALPHA + X.shape[0] / 2
    b_ = BETA + 0.5 * float(np.sum(X[:, 1] ** 2))
    m_ig, sd_ig = b_ / (a_ - 1.0), b_ / ((a_ - 1.0) * math.sqrt(a_ - 2.0))
    e = ess(draws)[0]
    assert abs(draws.mean() - m_ig) < 4.0 * sd_ig / math.sqrt(e)
    assert abs(draws.std() / sd_ig - 1.0) < 0.06


def _two_dim_data(seed, P=150, I=6):
    rng = np.random.default_rng(seed)
    spec = irtree.IRTreeSpec(mapping=np.array([[0., np.nan], [1., 0.], [1., 1.]]))
    Y = rng.integers(0, 3, size=(P, I))
    return spec, expand_data(Y + 1, spec, categories_start=1)


def _fit(spec, d, pr, nodes, **kw):
    warnings.filterwarnings("ignore")
    return irtree.run_chain(d, nodes, pr, n_iter=300, n_warmup=100, warmup_mode="fixed",
                            seed=1, spec=spec, progress=False, **kw)


@pytest.mark.fast
def test_correlated_trait_dimensions_take_the_mh_update():
    spec, d = _two_dim_data(0)
    nodes = [irtree.ProbitRaschNode(), irtree.ProbitRaschNode()]
    pr = irtree.build_default_priors(spec, nodes)          # LKJ trait correlation
    res = _fit(spec, d, pr, nodes)
    assert {"sigma2_mh_0", "sigma2_mh_1"} <= set(res.accept_rates)

    pr.set("theta.correlation", FixedCorrelation(rho=0.6))
    res = _fit(spec, d, pr, nodes)
    assert {"sigma2_mh_0", "sigma2_mh_1"} <= set(res.accept_rates)

    pr.set("theta.correlation", FixedCorrelation(rho=0.0))  # independent: exact draw
    res = _fit(spec, d, pr, nodes)
    assert not any(k.startswith("sigma2_mh") for k in res.accept_rates)


@pytest.mark.fast
def test_correlated_b_groups_take_the_mh_update():
    spec, d = _two_dim_data(1)
    nodes = [irtree.ProbitRaschNode(), irtree.ProbitRaschNode()]
    pr = irtree.build_default_priors(spec, nodes)
    pr.set("b", NormalPrior(mean=0.0, variance=InvGammaPrior(alpha=3.0, beta=2.0)))
    pr.set("b.correlation", LKJPrior(eta=1.0))
    res = _fit(spec, d, pr, nodes, constraints=Constraints(b_corr=[[1, 2]]))
    assert {"b.variance_mh_0", "b.variance_mh_1"} <= set(res.accept_rates)
    res = _fit(spec, d, pr, nodes)                          # no b correlation
    assert not any(k.startswith("b.variance_mh") for k in res.accept_rates)
