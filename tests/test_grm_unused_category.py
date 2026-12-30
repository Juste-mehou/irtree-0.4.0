"""Graded response thresholds stay ordered when an item has an unused category.

The likelihood of the observed responses does not see a category nobody used, so it cannot keep
the thresholds around it in order.  The order comes from the prior (a normal restricted to
increasing thresholds), and the posterior is compared with direct integration.
"""
import warnings

import numpy as np
import pytest
from scipy.special import expit, ndtr

import irtree
from irtree.data_prep import expand_data
from irtree.priors import NormalPrior

THREE = irtree.IRTreeSpec(mapping=np.array([[0.0], [1.0], [2.0]]))
FOUR = irtree.IRTreeSpec(mapping=np.arange(4.0)[:, None])


def _chain(Y, spec, node, n_iter=6000, sets=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = irtree.build_default_priors(spec, [node])
        for name, prior in (sets or {"theta": NormalPrior(0, 1.0), "b": NormalPrior(0, 1.0)}).items():
            pr.set(name, prior)
        d = expand_data(np.asarray(Y, float), spec, categories_start=0)
        res = irtree.run_chain(d, [node], pr, spec=spec, n_iter=n_iter, n_warmup=1000, warmup_mode="fixed", seed=4,
                               progress=False)
    return res


def _of_item(res, item=1):
    cols = [k for k, n in enumerate(res.param_names)
            if n.startswith((f"b_1_{item}_thresh", f"b_1_{item}_tau"))]
    return res.chain[:, cols].astype(float)


def _exact(y, cdf):
    """Posterior means of (tau_1, tau_2) for one item, theta ~ N(0, 1), tau ~ N(0, 1) ordered."""
    x, w = np.polynomial.hermite_e.hermegauss(41)
    w = w / w.sum()
    g = np.linspace(-4, 4, 321)
    F = cdf(x[:, None] - g[None, :])                                  # [nodes, grid]
    n0, n1, n2 = (np.sum(y == k) for k in range(3))
    p0, p2 = w @ (1 - F), w @ F                                       # functions of tau_1 and tau_2
    p1 = np.clip(p0[None, :] - p0[:, None], 1e-300, None)             # P(tau_1 < Z < tau_2)
    lp = n0 * np.log(p0)[:, None] + n2 * np.log(p2)[None, :] + n1 * np.log(p1) - 0.5 * (g[:, None] ** 2 + g[None, :] ** 2)
    lp = np.where(g[:, None] < g[None, :], lp, -np.inf)
    post = np.exp(lp - lp.max())
    post /= post.sum()
    return np.array([np.sum(post * g[:, None]), np.sum(post * g[None, :])])


@pytest.mark.fast
@pytest.mark.parametrize("link, cdf", [("probit", ndtr), ("logit", expit)])
def test_unused_middle_category_matches_exact_integration(link, cdf):
    y = np.array([0] * 22 + [2] * 18)
    t = _of_item(_chain(y[:, None], THREE, irtree.GRMNode(3, link=link), n_iter=13000))
    assert np.all(t[:, 0] < t[:, 1])
    batch = t[:len(t) // 30 * 30].reshape(30, -1, 2).mean(axis=1)
    se = batch.std(axis=0, ddof=1) / np.sqrt(30)
    assert np.all(np.abs(t.mean(axis=0) - _exact(y, cdf)) < 4.5 * se + 0.01)     # 0.01: grid spacing


@pytest.mark.fast
@pytest.mark.parametrize("make", [
    lambda: irtree.GRMNode(4, link="logit"),
    lambda: irtree.GRMNode(4, link="logit", discrimination=True),
    lambda: irtree.GRMNode(pseudo_item_outcomes=[4, 4, 2, 2], link="logit"),
    lambda: irtree.GRMNode(pseudo_item_outcomes=[4, 4, 2, 2], discrimination=True),
])
def test_thresholds_are_ordered_with_an_unused_or_empty_item(make):
    rng = np.random.default_rng(3)
    th = rng.normal(size=(60, 1))
    Y = (th + rng.normal(size=(60, 4)) > np.array([-1.0, 0.0, 1.0])[:, None, None]).sum(axis=0).astype(float)
    Y[Y[:, 0] == 2, 0] = 3                                            # item 1: category 2 unused
    Y[:, 1] = np.nan                                                  # item 2: no response at all
    Y[:, 2:] = np.minimum(Y[:, 2:], 1)
    chain = _chain(Y, FOUR, make(), n_iter=5000, sets={"b": NormalPrior(0, 1.0)})
    for item in (1, 2):
        t = _of_item(chain, item)
        assert t.shape[1] == 3 and np.all(np.diff(t, axis=1) > 0)
    # item 2 has no data: its thresholds follow the prior, the order statistics of three N(0, 1)
    assert np.all(np.abs(t.mean(axis=0) - np.array([-0.846, 0.0, 0.846])) < 0.2)


@pytest.mark.fast
@pytest.mark.parametrize("link", ["probit", "logit"])
def test_log_prob_of_disordered_thresholds(link):
    node = irtree.GRMNode(3, link=link)
    theta = np.linspace(-2, 2, 5)
    b = np.array([[-0.5, 0.5], [0.5, -0.5], [0.2, 0.2]])              # ordered, disordered, tied
    lp = np.stack([node.log_prob(np.full((5, 3), float(k)), theta, b) for k in range(3)])
    assert np.all(np.isneginf(lp[:, :, 1]))                           # whichever category was observed
    assert np.allclose(np.exp(lp[:, :, 0]).sum(axis=0), 1.0)
    assert np.all(np.isfinite(lp[[0, 2]][:, :, 2]))                   # a tie is an empty category
    assert np.allclose(np.exp(lp[:, :, 2]).sum(axis=0), 1.0)


@pytest.mark.fast
def test_steps_of_a_partial_credit_node_may_cross():
    """Only graded response thresholds are ordered; GPCM steps keep their unrestricted prior."""
    t = _of_item(_chain(np.full((3, 2), np.nan), THREE, irtree.GPCMNode(3, discrimination=False)))
    assert 0.35 < np.mean(t[:, 0] > t[:, 1]) < 0.65
