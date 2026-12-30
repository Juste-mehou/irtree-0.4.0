"""Slopes use every node that shares them, and the current value of an estimated variance."""
import warnings

import numpy as np
import pytest
from scipy.special import expit, ndtr

import irtree
from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.mcmc_sampler import _a_logprior_natural
from irtree.priors import (
    BetaPrior,
    HalfNormalPrior,
    InvGammaPrior,
    LogNormalPrior,
    TruncNormalPrior,
)

NAN = np.nan
ONE = irtree.IRTreeSpec(mapping=np.array([[0.0], [1.0]]))
POLY = irtree.IRTreeSpec(mapping=np.array([[0.0], [1.0], [2.0]]))
TWO = irtree.IRTreeSpec(mapping=np.array([[0.0, NAN], [1.0, 0.0], [1.0, 1.0]]))
NO_GUESSING = ("c", BetaPrior(1, 2000), {})
SHARED = Constraints(a_shared=[[1, 2]])


def _node(kind):
    kw = {"gpcm": {"n_outcomes": 3}, "logit-grm": {"n_outcomes": 3, "discrimination": True}}.get(kind, {})
    return irtree.make_node(kind, **kw)


def _fit(Y, spec, kinds, *sets, con=None, n_iter=2500, n_warmup=800):
    nodes = [_node(k) for k in kinds]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = irtree.build_default_priors(spec, nodes)
        for name, prior, kw in sets:
            pr.set(name, prior, **kw)
        d = expand_data(Y, spec, categories_start=0)
        res = irtree.run_chain(d, nodes, pr, spec=spec, constraints=con, n_iter=n_iter, n_warmup=n_warmup,
                               warmup_mode="fixed", seed=6, progress=False)
    return lambda prefix: res.chain[:, [k for k, n in enumerate(res.param_names) if n.startswith(prefix)]].astype(float)


@pytest.fixture(scope="module")
def responses():
    """Slope 1.5 at both nodes; the first node is a little easier."""
    rng = np.random.default_rng(8)
    th = rng.normal(size=(300, 2))
    y1 = rng.normal(size=(300, 6)) < 1.5 * (th[:, [0]] + 0.3)
    y2 = rng.normal(size=(300, 6)) < 1.5 * th[:, [1]]
    return np.where(y1, 1.0 + y2, 0.0)


@pytest.fixture(scope="module")
def two_2pl_nodes(responses):
    return _fit(responses, TWO, ("2pl", "2pl"), con=SHARED)("a_")


@pytest.mark.fast
@pytest.mark.parametrize("kinds, sets", [
    (("3pl", "2pl"), ()), (("2pl", "3pl"), ()), (("3pl", "3pl"), ()),
    (("3pl", "2pl"), (("a", LogNormalPrior(0.0, 0.3), {}),)),
])
def test_shared_slopes_use_the_3pl_node(responses, two_2pl_nodes, kinds, sets):
    """With guessing held near 0, a 3PL node carries the same information as a 2PL node."""
    a = _fit(responses, TWO, kinds, NO_GUESSING, *sets, con=SHARED)("a_")
    assert np.all(a.std(axis=0) > 0)
    assert 0.75 < a.std(axis=0).mean() / two_2pl_nodes.std(axis=0).mean() < 1.25
    assert np.all(np.abs(a.mean(axis=0) - two_2pl_nodes.mean(axis=0)) < two_2pl_nodes.std(axis=0))


@pytest.mark.fast
def test_shared_slopes_use_a_3pl_node_next_to_a_logit_node():
    rng = np.random.default_rng(9)
    th = rng.normal(size=(300, 2))
    y1 = rng.random((300, 5)) < ndtr(1.5 * (th[:, [0]] - 1.0))        # few persons reach the logit node
    y2 = rng.random((300, 5)) < expit(1.5 * th[:, [1]])
    Y = np.where(y1, 1.0 + y2, 0.0)
    shared = _fit(Y, TWO, ("3pl", "logit-2pl"), NO_GUESSING, con=SHARED)("a_")
    alone = _fit(Y, TWO, ("3pl", "logit-2pl"), NO_GUESSING)("a_2_")
    assert shared.std(axis=0).mean() < 0.75 * alone.std(axis=0).mean()


@pytest.mark.fast
@pytest.mark.parametrize("spec, kinds, con", [
    (ONE, ("2pl",), None), (ONE, ("logit-2pl",), None), (ONE, ("logit-3pl",), None),
    (POLY, ("gpcm",), None), (POLY, ("logit-grm",), None), (TWO, ("logit-2pl", "logit-2pl"), SHARED),
])
@pytest.mark.parametrize("prior, scale", [
    (LogNormalPrior(0, InvGammaPrior(200, 0.2)), np.log),
    (TruncNormalPrior(1, InvGammaPrior(200, 0.2), lower=0), np.asarray),
])
def test_estimated_slope_variance_reaches_the_slopes(spec, kinds, con, prior, scale):
    """No responses: the posterior of the slopes is their prior, whose variance is about 0.001."""
    x = _fit(np.full((3, 6), NAN), spec, kinds, ("a", prior, {"force": True}), con=con)
    assert abs(scale(x("a_")).std() - np.sqrt(0.001)) < 0.006
    assert abs(np.median(x("a.variance")) - 0.001) < 0.0002


@pytest.mark.fast
def test_the_slope_prior_density_never_guesses_a_variance():
    with pytest.raises(TypeError, match="current value"):
        _a_logprior_natural(np.ones(2), TruncNormalPrior(1, HalfNormalPrior(1.0), lower=0))
