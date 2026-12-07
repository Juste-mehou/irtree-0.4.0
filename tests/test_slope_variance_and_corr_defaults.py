"""Combinations the checks accepted but the sampler mishandled (fixed).

1. An estimated slope variance (a hierarchical variance in the a prior, set
   with force=True) crashed the sampler at a probit 3PL node with its own
   slopes, in a slope-sharing group of probit nodes that includes a probit 2PL
   (a binary GRM with slopes is one), and with a LogNormal slope prior at a
   probit node: those paths read the prior's variance slot as a number.
2. The slope-variance update scored the slopes with a Normal density on a
   whatever the family; under a LogNormal prior the slopes are Normal on
   log a, so the variance was pulled toward E[a^2] instead of Var(log a).
3. A declared b or a correlation block without a correlation prior stayed at
   0 (the package default FixedCorrelation) with no chain column and no
   warning; it is now estimated with LKJ(1), as declared trait blocks are.
"""
import contextlib
import io

import numpy as np
import pytest

import irtree
from irtree import (
    Constraints,
    FixedCorrelation,
    HalfNormalPrior,
    InvGammaPrior,
    LKJPrior,
    LogNormalPrior,
    TruncNormalPrior,
)
from irtree import mcmc_sampler as _ms

pytestmark = pytest.mark.fast

RUN = dict(n_iter=60, n_warmup=30, warmup_mode="fixed", n_chains=1, progress=False, seed=3)

# root with 3 outcomes; node 2 binary; node 3 binary
SPEC3 = irtree.IRTreeSpec(mapping=[[0, None, None], [1, 0, None], [1, 1, None],
                                   [2, None, 0], [2, None, 1]])


def _data(spec, K, seed=0):
    rng = np.random.default_rng(seed)
    Y = rng.integers(1, K + 1, (80, 8)).astype(float)
    Y[:K, :] = np.arange(1, K + 1)[:, None]
    return irtree.expand_data(Y, spec, categories_start=1)


def _node(kind):
    if kind == "bin-grm-slopes":
        return irtree.make_node("grm", n_outcomes=2, discrimination=True)
    return irtree.make_node(kind)


def _fit(spec, data, nodes, a_prior, node=None, constraints=None):
    pr = irtree.build_default_priors(spec, nodes)
    pr.set("a", a_prior, node=node, force=True)
    with contextlib.redirect_stdout(io.StringIO()):
        return irtree.irtree_fit(data, spec, nodes, priors=pr, constraints=constraints, **RUN)


def _column(fit, start):
    arr, names = fit.draws_array()
    cols = [i for i, n in enumerate(names) if n.startswith(start)]
    assert cols, f"no {start} column in {names[:40]}"
    return arr[..., cols[0]].ravel()


TRUNC = TruncNormalPrior(mean=1.0, variance=InvGammaPrior(), lower=0.0)
TRUNC_HN = TruncNormalPrior(mean=1.0, variance=HalfNormalPrior(scale=1.0), lower=0.0)
LOGN = LogNormalPrior(mean=0.0, variance=InvGammaPrior())


@pytest.mark.parametrize("a_prior", [TRUNC, TRUNC_HN, LOGN], ids=["trunc-ig", "trunc-hn", "lognormal"])
def test_probit_3pl_with_its_own_slopes(a_prior):
    spec = irtree.disengagement_tree()
    fit = _fit(spec, _data(spec, 3), [irtree.make_node("rasch"), irtree.make_node("3pl")], a_prior, node=2)
    v = _column(fit, "a.variance")
    assert np.all(np.isfinite(v)) and np.all(v > 0) and np.unique(v).size > 1


@pytest.mark.parametrize("pair", [("2pl", "2pl"), ("2pl", "3pl"), ("bin-grm-slopes", "2pl"),
                                  ("bin-grm-slopes", "bin-grm-slopes")])
@pytest.mark.parametrize("a_prior", [TRUNC, LOGN], ids=["trunc-ig", "lognormal"])
def test_shared_probit_slopes(pair, a_prior):
    nodes = [irtree.make_node("grm", n_outcomes=3), _node(pair[0]), _node(pair[1])]
    fit = _fit(SPEC3, _data(SPEC3, 5), nodes, a_prior, constraints=Constraints(a_shared=[[2, 3]]))
    v = _column(fit, "a.variance")
    assert np.all(np.isfinite(v)) and np.all(v > 0) and np.unique(v).size > 1


@pytest.mark.parametrize("kind", ["2pl", "3pl"])
def test_lognormal_with_estimated_variance_at_a_probit_node(kind):
    spec = irtree.disengagement_tree()
    fit = _fit(spec, _data(spec, 3), [irtree.make_node("rasch"), irtree.make_node(kind)], LOGN, node=2)
    a = _column(fit, "a_2")
    assert np.all(a > 0)


def test_lognormal_slope_density_is_normal_on_log_a():
    rng = np.random.default_rng(0)
    a = np.exp(rng.normal(0.0, np.sqrt(0.25), 4000))     # Var(log a) = 0.25, E[a^2] ~ 1.6
    grid = np.linspace(0.05, 2.0, 400)
    lp = [_ms._log_slope_density(a, LogNormalPrior(mean=0.0, variance=InvGammaPrior()), v) for v in grid]
    assert grid[int(np.argmax(lp))] == pytest.approx(0.25, abs=0.03)
    # a truncated Normal prior is still scored on the a scale
    b = np.abs(rng.normal(1.0, 0.5, 4000))
    lp = [_ms._log_slope_density(b, TruncNormalPrior(mean=1.0, variance=InvGammaPrior(), lower=0.0), v)
          for v in grid]
    assert grid[int(np.argmax(lp))] == pytest.approx(0.25, abs=0.05)


# ---------------------------------------------------------------------------
# correlation blocks without a prior
# ---------------------------------------------------------------------------
def _corr_fit(constraints, nodes, prior=None):
    pr = irtree.build_default_priors(irtree.distractor_tree(), nodes)
    if prior is not None:
        pr.set(*prior)
    with contextlib.redirect_stdout(io.StringIO()):
        return irtree.irtree_fit(_data(irtree.distractor_tree(), 4), irtree.distractor_tree(), nodes,
                                 priors=pr, constraints=constraints, **RUN)


def _names(fit):
    return list(fit.draws_array()[1])


def test_b_correlation_block_without_prior_is_estimated():
    nodes = [irtree.make_node("rasch") for _ in range(3)]
    fit = _corr_fit(Constraints(b_corr=[[2, 3]]), nodes)
    rho = [n for n in _names(fit) if n.startswith("b.rho")]
    assert rho, "the declared b block has no correlation column"
    assert np.unique(_column(fit, rho[0])).size > 1


def test_a_correlation_block_without_prior_is_estimated():
    nodes = [irtree.make_node("rasch"), irtree.make_node("2pl"), irtree.make_node("2pl")]
    fit = _corr_fit(Constraints(a_corr=[[2, 3]]), nodes)
    assert any(n.startswith("a.rho") for n in _names(fit))


def test_explicit_fixed_correlation_is_kept():
    nodes = [irtree.make_node("rasch") for _ in range(3)]
    fit = _corr_fit(Constraints(b_corr=[[2, 3]]), nodes, ("b.correlation", FixedCorrelation(rho=0.0)))
    assert not any(n.startswith("b.rho") for n in _names(fit))
    fit = _corr_fit(Constraints(b_corr=[[2, 3]]), nodes, ("b.correlation", LKJPrior(eta=4.0)))
    assert any(n.startswith("b.rho") for n in _names(fit))
