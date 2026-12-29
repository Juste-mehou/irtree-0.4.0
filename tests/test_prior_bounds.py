"""Prior bounds are applied by the sampler, or refused.

Without responses the posterior equals the prior, so each accepted bound is checked against the
truncated prior itself.
"""
import warnings

import numpy as np
import pytest
from scipy import stats

import irtree
from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.priors import (
    BetaPrior,
    HalfNormalPrior,
    InvGammaPrior,
    LKJPrior,
    LogNormalPrior,
    NormalPrior,
    TruncNormalPrior,
)
from tests import _harness as h

NAN = np.nan
ONE = irtree.IRTreeSpec(mapping=np.array([[0.0], [1.0]]))
TWO = irtree.IRTreeSpec(mapping=np.array([[0.0, NAN], [1.0, 0.0], [1.0, 1.0]]))
THREE = irtree.IRTreeSpec(mapping=np.array([[0.0, NAN, NAN], [1.0, 0.0, NAN], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]]))


def _prior_draws(spec, kinds, param, prior, prefix, con=None, n_iter=3000, shape=(2, 4), node_kw=None):
    nodes = [irtree.make_node(k, **(node_kw or {})) for k in kinds]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = irtree.build_default_priors(spec, nodes)
        pr.set(param, prior)
        d = expand_data(np.full(shape, NAN), spec, categories_start=0)
        res = irtree.run_chain(d, nodes, pr, spec=spec, constraints=con, n_iter=n_iter, n_warmup=500,
                               warmup_mode="fixed", seed=5, progress=False)
    return res.chain[:, [k for k, n in enumerate(res.param_names) if n.startswith(prefix)]].astype(float)


@pytest.mark.fast
@pytest.mark.parametrize("kinds, spec, con, kw", [
    (["2pl"], ONE, None, None),
    (["3pl"], ONE, None, None),
    (["2pl"], ONE, None, {"common_discrimination": True}),
    (["2pl", "2pl"], TWO, Constraints(a_shared=[[1, 2]]), None),
])
@pytest.mark.parametrize("lo, hi", [(0.5, 1.0), (0.2, 0.6), (1.5, 2.0)])
def test_probit_slopes_follow_both_bounds(kinds, spec, con, kw, lo, hi):
    a = _prior_draws(spec, kinds, "a", TruncNormalPrior(1, 0.5, lower=lo, upper=hi), "a_", con, node_kw=kw)
    assert np.all((a >= lo) & (a <= hi))
    m, v = h.truncnorm_moments(1.0, np.sqrt(0.5), lower=lo, upper=hi)
    h.assert_mean(a[:, :1], [m], label="bounded slope mean")          # exact draws: independent
    h.assert_var(a[:, :1], [v], label="bounded slope var")


@pytest.mark.fast
@pytest.mark.parametrize("lo, hi", [(0.2, 0.6), (1.5, 2.0)])
def test_logit_slopes_start_and_stay_inside_bounds_without_one(lo, hi):
    a = _prior_draws(ONE, ["logit-2pl"], "a", TruncNormalPrior(1, 0.5, lower=lo, upper=hi), "a_", n_iter=4000)
    assert np.all((a >= lo) & (a <= hi))
    assert np.all(a.std(axis=0) > 0)
    m, v = h.truncnorm_moments(1.0, np.sqrt(0.5), lower=lo, upper=hi)
    assert abs(a.mean() - m) < 0.15 * np.sqrt(v)


@pytest.mark.fast
@pytest.mark.parametrize("param, kinds, con, prefix", [
    ("theta.correlation", ["rasch", "rasch"], None, "rho"),
    ("b.correlation", ["rasch", "rasch"], Constraints(b_corr=[[1, 2]]), "b.rho"),
    ("a.correlation", ["2pl", "2pl"], Constraints(a_corr=[[1, 2]]), "a.rho"),
])
@pytest.mark.parametrize("lo, hi", [(0.5, 0.9), (None, -0.2)])
def test_lkj_bounds_on_one_correlation(param, kinds, con, prefix, lo, hi):
    rho = _prior_draws(TWO, kinds, param, LKJPrior(1.0, lower=lo, upper=hi), prefix, con, n_iter=5000)
    a, b = -1.0 if lo is None else lo, 1.0 if hi is None else hi
    assert rho.shape[1] == 1 and np.all((rho > a) & (rho < b))
    u = (rho[:, 0] - a) / (b - a)                                     # uniform on (0, 1) under eta = 1
    batch = u[:len(u) // 20 * 20].reshape(20, -1).mean(axis=1)
    assert abs(u.mean() - 0.5) < 4.5 * batch.std(ddof=1) / np.sqrt(20) + 1e-3
    assert abs(u.std() - 1 / np.sqrt(12)) < 0.06


@pytest.mark.fast
def test_lkj_bounds_with_eta_above_one():
    rho = _prior_draws(TWO, ["rasch", "rasch"], "theta.correlation", LKJPrior(4.0, lower=0.0), "rho", n_iter=8000)
    x = np.linspace(0, 1, 20001)
    w = (1 - x ** 2) ** 3
    assert abs(rho.mean() - np.sum(w * x) / np.sum(w)) < 0.03


def _set(param, prior, spec=TWO, kinds=("2pl", "2pl"), **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = irtree.build_default_priors(spec, [irtree.make_node(k) for k in kinds])
        pr.set(param, prior, **kw)
    return pr


@pytest.mark.fast
@pytest.mark.parametrize("param, prior", [
    ("theta", NormalPrior(0, InvGammaPrior(1, 1, upper=2))),
    ("theta", NormalPrior(0, HalfNormalPrior(1, lower=2))),
    ("b", NormalPrior(0, InvGammaPrior(1, 1, lower=0.1))),
    ("a", LogNormalPrior(0, InvGammaPrior(1, 1, upper=2))),
])
def test_bounds_on_a_variance_prior_are_refused(param, prior):
    for force in (False, True):
        with pytest.raises(NotImplementedError, match="estimated variance"):
            _set(param, prior, force=force)


@pytest.mark.fast
def test_harmless_bounds_are_still_accepted():
    _set("theta", NormalPrior(0, HalfNormalPrior(1, lower=0)))
    _set("theta.correlation", LKJPrior(1, lower=-1, upper=1), THREE, ("rasch",) * 3)


@pytest.mark.fast
def test_correlation_bounds_that_cannot_be_applied_are_refused():
    with pytest.raises(NotImplementedError, match="G == 2"):
        _set("theta.correlation", LKJPrior(1, lower=0), THREE, ("rasch",) * 3)
    for prior in (LKJPrior(1, lower=1.0), NormalPrior(0, 1, lower=-3, upper=-1), BetaPrior(2, 2, lower=1, upper=2)):
        with pytest.raises(ValueError, match="leave out every"):
            _set("theta.correlation", prior)
    with pytest.raises(NotImplementedError, match="G == 2"):           # the group size is known at the fit
        _prior_draws(THREE, ["rasch"] * 3, "b.correlation", LKJPrior(1, lower=0), "b.rho",
                     Constraints(b_corr=[[1, 2, 3]]), n_iter=600)


@pytest.mark.fast
@pytest.mark.parametrize("prior", [TruncNormalPrior(1, 0.5, lower=0, upper=2), NormalPrior(1, 0.5, lower=0.5)])
def test_slope_bounds_in_a_correlated_group_are_refused(prior):
    with pytest.raises(NotImplementedError, match="a_corr"):
        _prior_draws(TWO, ["2pl", "2pl"], "a", prior, "a_", Constraints(a_corr=[[1, 2]]), n_iter=600)


@pytest.mark.fast
def test_bounded_slope_with_data_matches_the_truncated_posterior():
    """One item, known scale: the bounded posterior is the unbounded one cut at the bound."""
    rng = np.random.default_rng(8)
    y = (rng.normal(size=(300, 6)) < 1.5 * rng.normal(size=(300, 1))).astype(float)
    nodes = [irtree.make_node("2pl")]
    d = expand_data(y, ONE, categories_start=0)

    def draws(prior):
        pr = irtree.build_default_priors(ONE, nodes)
        pr.set("a", prior)
        r = irtree.run_chain(d, nodes, pr, spec=ONE, n_iter=6000, n_warmup=1000, warmup_mode="fixed", seed=2,
                             progress=False)
        return r.chain[:, [k for k, n in enumerate(r.param_names) if n.startswith("a_")]].astype(float)
    free, cut = draws(TruncNormalPrior(1, 0.5, lower=0)), draws(TruncNormalPrior(1, 0.5, lower=0, upper=1.6))
    kept = free[np.all(free <= 1.6, axis=1)]
    assert np.all(cut <= 1.6) and len(kept) > 200
    ess = 40.0                                                        # conservative for both chains
    se = np.sqrt((kept.var(axis=0) + cut.var(axis=0)) / ess)
    assert np.all(np.abs(kept.mean(axis=0) - cut.mean(axis=0)) < stats.norm.isf(1e-4) * se)
