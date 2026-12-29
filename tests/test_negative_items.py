"""Items that relate negatively to their node's trait: slope draws stay positive, and the fit warns.

The full conditional of a slope is a normal truncated to a > 0.  When the data favour a negative
slope its untruncated mean lies many sd below 0, where a linear-space inverse CDF returns values
below the bound.  The setup warning is computed from the data alone (item-rest correlations).
"""
import warnings

import numpy as np
import pytest

import irtree
from irtree import gibbs_samplers as gs
from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.mcmc_sampler import _item_rest_z
from tests import _harness as h

START = "Some items relate negatively"


def _tail_moments(mu, sd):
    """Mean and variance of N(mu, sd^2) on (0, inf) by integration of the tail (mu far below 0)."""
    x = np.linspace(0.0, 40 * sd * sd / abs(mu), 400001)
    w = np.exp(-(x ** 2 - 2 * mu * x) / (2 * sd * sd))
    w /= w.sum()
    m = np.sum(w * x)
    return m, np.sum(w * (x - m) ** 2)


def _data(P=1000, I=10, slope=-1.0, seed=0, link="probit"):
    rng = np.random.default_rng(seed)
    t = rng.normal(size=(P, 2))
    s = np.ones(I)
    s[0] = slope
    noise = rng.normal(size=(P, I)) if link == "probit" else rng.logistic(size=(P, I)) / 1.7
    Y = np.where(rng.normal(size=(P, I)) < t[:, [0]] + 1, np.where(noise < s * t[:, [1]], 3, 2), 1)
    spec = irtree.disengagement_tree()
    return spec, expand_data(Y, spec, categories_start=1)


def _run(spec, d, nodes, con=None, n_iter=700, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = irtree.run_chain(d, nodes, irtree.build_default_priors(spec, nodes), spec=spec, constraints=con,
                               n_iter=n_iter, n_warmup=200, warmup_mode="fixed", seed=1, progress=False, **kw)
    return res, [str(w.message) for w in rec if str(w.message).startswith(START)]


@pytest.mark.fast
@pytest.mark.parametrize("mu, sd", [(-0.5, 0.05), (-1.0, 0.03), (-30.0, 0.1)])
def test_slope_draw_far_below_the_bound(mu, sd):
    x = gs.draw_slope(np.full(100000, mu), sd, 0.0, np.random.default_rng(3))
    m, v = _tail_moments(mu, sd)
    assert np.all(x > 0)
    h.assert_mean(x[:, None], [m], label="far-tail slope mean")
    h.assert_var(x[:, None], [v], label="far-tail slope var")


@pytest.mark.fast
@pytest.mark.parametrize("common", [False, True])
def test_gibbs_a_matches_the_truncated_normal_for_a_negative_slope(common):
    rng = np.random.default_rng(1)
    P, I = 400, 2
    theta, b = rng.normal(size=P), np.zeros(I)
    Z = rng.normal(-1.0 * theta[:, None], 1.0, size=(P, I))
    ri, ci = np.where(np.ones((P, I), bool))
    draws = h.draw_many(lambda r: gs.gibbs_a(Z, theta, b, ri, ci, 1.0, 0.5, 0.0, r, n_items=I, common=common), 20000)
    d2, dz = np.full(I, np.sum(theta ** 2)), theta @ Z
    if common:
        d2, dz = np.full(I, d2.sum()), np.full(I, dz.sum())
    prec = 2.0 + d2
    mu, sd = (2.0 + dz) / prec, 1 / np.sqrt(prec)
    assert np.all(mu / sd < -7.7)                      # the region where the old draw failed
    assert np.all(draws > 0)
    h.assert_mean(draws, [_tail_moments(m, s)[0] for m, s in zip(mu, sd, strict=True)], label="a mean")


@pytest.mark.fast
def test_latent_response_keeps_its_sign_far_in_the_tail():
    n = 20000
    y = np.r_[np.ones(n), np.zeros(n)][:, None]
    theta = np.r_[np.full(n, -9.0), np.full(n, 9.0)]
    Z = gs.sample_Z(y, theta, np.zeros(1), None, np.arange(2 * n), np.zeros(2 * n, int),
                    np.random.default_rng(2))[:, 0]
    assert np.all(Z[:n] >= 0) and np.all(Z[n:] <= 0)
    m, _ = _tail_moments(-9.0, 1.0)
    h.assert_mean(Z[:n, None], [m], label="Z mean, y=1")
    h.assert_mean(-Z[n:, None], [m], label="Z mean, y=0")


@pytest.mark.fast
@pytest.mark.parametrize("kind", ["2pl", "3pl"])
def test_fit_keeps_slopes_positive_and_warns(kind):
    spec, d = _data()
    res, msgs = _run(spec, d, [irtree.make_node("rasch"), irtree.make_node(kind)])
    a = res.chain[:, [k for k, n in enumerate(res.param_names) if n.startswith("a_2_")]]
    assert np.all(a > 0)
    assert a[:, 0].mean() < 0.1 < a[:, 1:].mean(axis=0).min()
    assert len(msgs) == 1
    assert "item 1 at node 2" in msgs[0] and msgs[0].count(" at node ") == 1


@pytest.mark.fast
def test_shared_slopes_stay_positive():
    rng = np.random.default_rng(4)
    t = rng.normal(size=(1000, 2))
    s = 2.0 * np.r_[-1.0, np.ones(7)]                  # steep enough to reach the failing region
    Y = np.where(rng.normal(size=(1000, 8)) < s * t[:, [0]] + 0.5,
                 np.where(rng.normal(size=(1000, 8)) < s * t[:, [1]], 3, 2), 1)
    spec = irtree.disengagement_tree()
    res, msgs = _run(spec, expand_data(Y, spec, categories_start=1), [irtree.make_node("2pl")] * 2,
                     con=Constraints(a_shared=[[1, 2]]))
    a = res.chain[:, [k for k, n in enumerate(res.param_names) if n.startswith("a_")]]
    assert np.all(a > 0) and a[:, 0].mean() < 0.1
    assert "item 1 at node 1" in msgs[0] and "item 1 at node 2" in msgs[0]


@pytest.mark.fast
def test_warning_covers_logit_nodes_and_only_item_specific_slopes():
    spec, d = _data()
    for node, n in ((irtree.make_node("logit-2pl"), 1), (irtree.make_node("rasch"), 0),
                    (irtree.make_node("2pl", common_discrimination=True), 0)):
        assert len(_run(spec, d, [irtree.make_node("rasch"), node], _setup_only=True)[1]) == n


@pytest.mark.fast
def test_no_warning_for_positive_or_weak_items():
    nodes = [irtree.make_node("rasch"), irtree.make_node("2pl")]
    for slope in (1.0, 0.0):
        flagged = sum(len(_run(*_data(P=400, slope=slope, seed=s), nodes, _setup_only=True)[1]) for s in range(40))
        assert flagged <= 1                            # about 0.05 expected for a flat item, 0 otherwise


@pytest.mark.fast
def test_item_rest_correlation_by_hand_with_missing_and_polytomous_cells():
    rng = np.random.default_rng(6)
    P, I = 80, 5
    reach = rng.random((P, I)) < 0.7
    y = np.where(reach, rng.integers(0, 4, (P, I)).astype(float), np.nan)
    r, z = _item_rest_z(y, reach)
    means = np.nanmean(y, axis=0)
    for i in range(I):
        a, b = [], []
        for p in range(P):
            oth = [j for j in range(I) if j != i and reach[p, j]]
            if reach[p, i] and len(oth) >= 2:
                a.append(y[p, i])
                b.append(np.mean([y[p, j] - means[j] for j in oth]))
        want = np.corrcoef(a, b)[0, 1]
        assert np.isclose(r[i], want)
        assert np.isclose(z[i], np.arctanh(want) * np.sqrt(len(a) - 3))


@pytest.mark.fast
def test_too_little_information_gives_no_correlation():
    y = np.random.default_rng(0).integers(0, 2, (20, 5)).astype(float)
    assert np.all(np.isnan(_item_rest_z(y, np.ones((20, 5), bool))[0]))                      # few persons
    y = np.random.default_rng(0).integers(0, 2, (100, 2)).astype(float)
    assert np.all(np.isnan(_item_rest_z(y, np.ones((100, 2), bool))[0]))                     # one other item
    assert np.all(np.isnan(_item_rest_z(np.ones((100, 5)), np.ones((100, 5), bool))[0]))     # no variation
