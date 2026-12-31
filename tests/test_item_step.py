"""The item step of binary probit nodes, with Z (and U) integrated out."""
import inspect
import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.special import expit, log_expit, log_ndtr, ndtr

import irtree
import irtree.mcmc_sampler as ms
from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.priors import (
    BetaPrior,
    InverseWishartPrior,
    LKJPrior,
    LogNormalPrior,
    TruncNormalPrior,
)

NAN = np.nan
ONE = irtree.IRTreeSpec(mapping=np.array([[0.0], [1.0]]))
POLY = irtree.IRTreeSpec(mapping=np.array([[0.0], [1.0], [2.0]]))
TWO = irtree.IRTreeSpec(mapping=np.array([[0.0, NAN], [1.0, 0.0], [1.0, 1.0]]))
THREE = irtree.IRTreeSpec(mapping=np.array(
    [[0, NAN, NAN], [1, 0, NAN], [1, 1, 0], [1, 1, 1.0]]))


def _step(y, rows, cols, theta, offset, a, b, c, *, a_prior, b_mean, b_var, c_prior, free_a, rng):
    """The step for a single node, with its parameters as plain arrays."""
    guessing = c is not None
    node = ms._ItemCells(y, rows, cols, theta, offset, 0 if free_a else a, 0, 0 if guessing else None)
    a_new, b_new, c_new, accepted = ms._mh_items_collapsed(
        [node], [a] if free_a else [], [b], [c] if guessing else [],
        a_prior=[(isinstance(a_prior, LogNormalPrior), a_prior.mean, a_prior.variance,
                  a_prior.lower, a_prior.upper)] if free_a else [],
        b_prior=[(b_mean, b_var)], c_prior=[(c_prior.alpha, c_prior.beta)] if guessing else [], rng=rng)
    return a_new[0] if free_a else a, b_new[0], c_new[0] if guessing else None, accepted


# ---------------------------------------------------------------------------
# The step alone, against the exact posterior of one item computed on a grid
# ---------------------------------------------------------------------------

def _grid(logpost, lower, upper, n):
    """Points, probabilities and cell widths of a posterior, on a midpoint grid
    that is then narrowed to the region holding the mass."""
    lo, hi = np.array(lower, float), np.array(upper, float)
    for _ in range(2):
        width = (hi - lo) / n
        axes = [lo[k] + (np.arange(n[k]) + 0.5) * width[k] for k in range(len(n))]
        pts = np.stack([m.ravel() for m in np.meshgrid(*axes, indexing="ij")], axis=1)
        lp = np.concatenate([logpost(pts[j:j + 4000]) for j in range(0, len(pts), 4000)])
        w = np.exp(lp - lp.max())
        w /= w.sum()
        mean = w @ pts
        sd = np.sqrt(w @ (pts - mean) ** 2)
        lo = np.maximum(lower, mean - 7 * sd)
        hi = np.minimum(upper, mean + 7 * sd)
    return pts, w, width


# name: persons, true slope, true location, guessing, slope prior, fixed slope,
#       covariate offset and missing responses
CASES = {
    "steep_easy": dict(n=150, a=1.5, b=-1.8),
    "bounded": dict(n=60, a=1.2, b=0.3, prior=TruncNormalPrior(1.0, 0.25, lower=0.7, upper=1.6)),
    "lognormal": dict(n=60, a=1.2, b=0.3, prior=LogNormalPrior(0.2, 0.25)),
    "rasch": dict(n=60, a=1.0, b=0.8, fixed=None),
    "common_slope": dict(n=60, a=1.7, b=-0.5, fixed=1.7),
    "guessing": dict(n=150, a=1.4, b=0.4, c=0.2),
    "offset_and_missing": dict(n=120, a=1.2, b=-0.2, offset=True),
}


@pytest.mark.parametrize("name", CASES)
def test_item_step_keeps_the_exact_posterior(name):
    case = CASES[name]
    rng = np.random.default_rng(11)
    n, a_true, b_true = case["n"], case["a"], case["b"]
    free_a = "fixed" not in case
    a_fixed = case.get("fixed")
    guessing = "c" in case
    prior = case.get("prior", TruncNormalPrior(1.0, 0.5, lower=0.0))
    b_mean, b_var, c_prior = 0.5, 0.5, BetaPrior(5, 17)

    theta = rng.normal(size=n)
    off = rng.normal(0.3, 0.7, size=n) if case.get("offset") else np.zeros(n)
    seen = rng.random(n) < 0.7 if case.get("offset") else np.ones(n, bool)
    p = case.get("c", 0.0) + (1 - case.get("c", 0.0)) * np.exp(log_ndtr(a_true * (theta - b_true + off)))
    y = (rng.random(n) < p).astype(float)

    s = np.where(y[seen] == 1, 1.0, -1.0)

    def logpost(q):          # q columns: log a (if free), b, logit c (if guessing)
        j = 0
        if free_a:
            a, j = np.exp(q[:, 0]), 1
        else:
            a = np.full(len(q), 1.0 if a_fixed is None else a_fixed)
        b = q[:, j]
        lp = log_ndtr(s[:, None] * a * (theta[seen, None] - b + off[seen, None]))
        if guessing:
            lc, l1c = log_expit(q[:, j + 1]), log_expit(-q[:, j + 1])
            lp = np.where(s[:, None] > 0, np.logaddexp(lc, l1c + lp), l1c + lp)
        out = lp.sum(axis=0) - 0.5 * (b - b_mean) ** 2 / b_var
        if guessing:
            out += c_prior.alpha * lc + c_prior.beta * l1c
        if free_a and isinstance(prior, LogNormalPrior):
            out += -0.5 * (q[:, 0] - prior.mean) ** 2 / prior.variance
        elif free_a:
            out += -0.5 * (a - prior.mean) ** 2 / prior.variance + q[:, 0]
        return out

    lower = ([-6.0] if free_a else []) + [-7.0] + ([-6.0] if guessing else [])
    upper = ([2.0] if free_a else []) + [7.0] + ([1.0] if guessing else [])
    if free_a and prior.lower:
        lower[0] = np.log(prior.lower)
    if free_a and getattr(prior, "upper", None):
        upper[0] = np.log(prior.upper)
    size = {1: [400], 2: [90, 90], 3: [45, 45, 35]}[len(lower)]
    pts, w, width = _grid(logpost, lower, upper, np.array(size))
    mean = w @ pts
    sd = np.sqrt(w @ (pts - mean) ** 2)

    # C copies of the item, each started from an exact posterior draw
    C = 2000
    start = pts[rng.choice(len(w), C, p=w)] + (rng.random((C, len(lower))) - 0.5) * width
    j = 1 if free_a else 0
    a = np.exp(start[:, 0]) if free_a else None if a_fixed is None else np.full(C, a_fixed)
    b = start[:, j]
    c = expit(start[:, j + 1]) if guessing else None
    Y = np.repeat(y[:, None], C, axis=1)
    rows, cols = np.nonzero(np.repeat(seen[:, None], C, axis=1))
    offset = np.repeat(off[:, None], C, axis=1) if case.get("offset") else None

    for _ in range(12):
        a, b, c, _accepted = _step(
            Y, rows, cols, theta, offset, a, b, c, a_prior=prior, b_mean=b_mean,
            b_var=b_var, c_prior=c_prior, free_a=free_a, rng=rng)

    end = ([np.log(a)] if free_a else []) + [b] + ([np.log(c / (1 - c))] if guessing else [])
    end = np.stack(end, axis=1)
    # the target is kept ...
    np.testing.assert_array_less(np.abs(end.mean(axis=0) - mean) / (sd / np.sqrt(C)), 4.5)
    np.testing.assert_allclose(end.std(axis=0) / sd, 1.0, atol=0.08)
    # ... and the draws actually move: after 12 steps they forget the start
    for k in range(end.shape[1]):
        assert abs(np.corrcoef(start[:, k], end[:, k])[0, 1]) < 0.25
    if free_a:
        assert np.all(a >= (prior.lower or 0.0))
        assert getattr(prior, "upper", None) is None or np.all(a <= prior.upper)


def test_item_step_leaves_a_slope_of_zero_to_the_other_draws():
    """log a does not exist at a = 0, the edge of the default prior's support."""
    rng = np.random.default_rng(3)
    theta = rng.normal(size=50)
    y = (rng.random((50, 2)) < 0.5).astype(float)
    rows, cols = np.nonzero(np.ones((50, 2), bool))
    a0, b0 = np.array([0.0, 0.9]), np.array([0.2, -0.1])
    a, b = a0, b0
    for _ in range(20):
        a, b, _c, _acc = _step(
            y, rows, cols, theta, None, a, b, None, a_prior=TruncNormalPrior(1.0, 0.5, lower=0.0),
            b_mean=0.0, b_var=1.0, c_prior=None, free_a=True, rng=rng)
        assert a[0] == a0[0] and b[0] == b0[0]
        assert a[1] > 0
    assert a[1] != a0[1]


# ---------------------------------------------------------------------------
# Nodes whose items are linked
# ---------------------------------------------------------------------------

# Two nodes each: the entry of a, b and c that each node uses (slope None: 1),
# and the prior correlation of the two slopes or the two locations.
LINKED = {
    "shared location": dict(a=(0, 1), b=(0, 0)),
    "shared slope": dict(a=(0, 0), b=(0, 1)),
    "Rasch and 2PL, shared location": dict(a=(None, 0), b=(0, 0)),
    "all shared, guessing": dict(a=(0, 0), b=(0, 0), c=(0, 0)),
    "shared guessing": dict(a=(0, 1), b=(0, 1), c=(0, 0)),
    "shared item, guessing at one node": dict(a=(0, 0), b=(0, 0), c=(None, 0)),
    "shared location, correlated slopes": dict(a=(0, 1), b=(0, 0), rho_a=0.7),
    "shared slope, correlated locations": dict(a=(0, 0), b=(0, 1), rho_b=-0.8),
}


@pytest.mark.parametrize("name", LINKED)
def test_step_for_linked_nodes_keeps_the_joint_distribution(name):
    """Parameters from the prior, responses given them, then the step: the
    parameters must still follow the prior, with the same joint moments."""
    case = LINKED[name]
    rng = np.random.default_rng(8)
    I, P = 6000, 40
    n_a = len({j for j in case["a"] if j is not None})
    n_b = len(set(case["b"]))
    n_c = len({j for j in case.get("c", ()) if j is not None})
    S_a = 0.4 * np.array([[1, case.get("rho_a", 0)], [case.get("rho_a", 0), 1]])
    S_b = np.array([[0.8, case.get("rho_b", 0) * 1.2], [case.get("rho_b", 0) * 1.2, 1.8]])
    m_a, m_b = np.array([1.0, 1.3]), np.array([0.3, -0.6])

    a = rng.multivariate_normal(m_a, S_a, size=4 * I)
    a = a[(a > 0).all(axis=1)][:I, :n_a].T                      # truncated jointly above 0
    b = rng.multivariate_normal(m_b, S_b, size=I)[:, :n_b].T
    c = rng.beta(4.0, 12.0, size=(n_c, I))
    if n_a == 2:
        prec = np.linalg.inv(S_a)
        a_prior, a_cross = [(False, m_a[j], 1 / prec[j, j], 0.0, None) for j in (0, 1)], [(0, 1, prec[0, 1])]
    else:                                                       # the first slope alone, cut at 0
        a = np.maximum(a, 0) if n_a == 0 else stats.truncnorm.rvs(
            -m_a[0] / 0.4 ** 0.5, np.inf, m_a[0], 0.4 ** 0.5, size=(1, I), random_state=rng)
        a_prior, a_cross = [(False, m_a[0], 0.4, 0.0, None)][:n_a], ()
    prec = np.linalg.inv(S_b if n_b == 2 else S_b[:1, :1])
    b_prior = [(m_b[j], 1 / prec[j, j]) for j in range(n_b)]
    b_cross = [(0, 1, prec[0, 1])] if n_b == 2 else ()

    nodes = []
    rows, cols = np.nonzero(np.ones((P, I), bool))
    for r in (0, 1):
        theta, offset = rng.normal(size=P), rng.normal(0.2, 0.3, size=(P, I))
        ja, jb, jc = case["a"][r], case["b"][r], case.get("c", (None, None))[r]
        pr = ndtr((1.0 if ja is None else a[ja]) * (theta[:, None] - b[jb] + offset))
        pr = pr if jc is None else c[jc] + (1 - c[jc]) * pr
        keep = rng.random(P * I) < (1.0 if r == 0 else 0.6)     # fewer responses at the second node
        nodes.append(ms._ItemCells((rng.random((P, I)) < pr).astype(float), rows[keep], cols[keep],
                                   theta, offset, ja, jb, jc))
    now, moved = (list(a), list(b), list(c)), np.zeros(I)
    for _ in range(10):
        *now, accepted = ms._mh_items_collapsed(
            nodes, *now, a_prior=a_prior, b_prior=b_prior, c_prior=[(4.0, 12.0)] * n_c,
            a_cross=a_cross, b_cross=b_cross, rng=rng)
        moved += accepted
    assert moved.mean() > 3                                     # of 10 steps

    def coordinates(a, b, c):
        return np.array([*np.log(a), *b, *(np.log(x / (1 - x)) for x in c)])
    before, after = coordinates(a, b, c), coordinates(*now)
    assert len(before) == n_a + n_b + n_c
    centre = before.mean(axis=1, keepdims=True)
    before, after = before - centre, after - centre
    changes = [y - x for x, y in zip(before, after, strict=True)]
    changes += [after[j] * after[k] - before[j] * before[k]
                for j in range(len(before)) for k in range(j + 1)]
    for v in changes:
        assert abs(v.mean()) < 4.5 * v.std() / np.sqrt(I)


def test_prior_of_some_groups_given_the_others():
    rng = np.random.default_rng(2)
    M = rng.normal(size=(4, 4))
    cov, mean, x = M @ M.T + np.eye(4), rng.normal(size=4), rng.normal(size=(5, 4))
    own, rest = [2, 0], [1, 3]
    got, precision = ms._normal_given_rest(mean, cov, own, x[:, rest])
    W = cov[np.ix_(own, rest)] @ np.linalg.inv(cov[np.ix_(rest, rest)])
    np.testing.assert_allclose(got, mean[own] + (x[:, rest] - mean[rest]) @ W.T)
    np.testing.assert_allclose(np.linalg.inv(precision), cov[np.ix_(own, own)] - W @ cov[np.ix_(rest, own)])
    got, precision = ms._normal_given_rest(mean, cov, [0, 1, 2, 3], np.empty((5, 0)))
    np.testing.assert_allclose(got, np.tile(mean, (5, 1)))
    np.testing.assert_allclose(np.linalg.inv(precision), cov)


def test_linked_sets():
    assert ms._linked_sets(5, []) == [[0], [1], [2], [3], [4]]
    assert ms._linked_sets(5, [[0], [3, 1], [4, 3]]) == [[0], [1, 3, 4], [2]]
    assert ms._linked_sets(4, [[2, 3], [0, 1], [1, 2]]) == [[0, 1, 2, 3]]


# ---------------------------------------------------------------------------
# Where the sampler uses it
# ---------------------------------------------------------------------------

def _run(spec, kinds, *sets, con=None, n_iter=30, n_warmup=10, Y=None, X=None, node_kw=None):
    rng = np.random.default_rng(5)
    if Y is None:
        Y = rng.integers(0, len(spec.mapping), size=(40, 4)).astype(float)
    node_kw = node_kw or [{} for _ in kinds]
    nodes = [irtree.make_node(k, **kw) for k, kw in zip(kinds, node_kw, strict=True)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = irtree.build_default_priors(spec, nodes)
        for name, prior, kw in sets:
            pr.set(name, prior, **kw)
        d = expand_data(Y, spec, categories_start=0, X=X)
        return irtree.run_chain(d, nodes, pr, spec=spec, constraints=con, n_iter=n_iter,
                                n_warmup=n_warmup, warmup_mode="fixed", seed=6, progress=False)


@pytest.fixture
def steps(monkeypatch):
    """(slopes given, slopes free, guessing) of every node, per call of the item step."""
    calls = []
    real = ms._mh_items_collapsed

    def spy(nodes, *args, **kw):
        calls.append(tuple((v.a is not None, isinstance(v.a, int), v.c is not None) for v in nodes))
        return real(nodes, *args, **kw)

    monkeypatch.setattr(ms, "_mh_items_collapsed", spy)
    return calls


RASCH, TWOPL, THREEPL = (False, False, False), (True, True, False), (True, True, True)


@pytest.mark.parametrize("kinds, expected", [
    (("rasch", "2pl"), {RASCH, TWOPL}),
    (("2pl", "3pl"), {TWOPL, THREEPL}),
    (("logit-2pl", "2pl"), {TWOPL}),
])
def test_item_step_runs_at_each_binary_probit_node(steps, kinds, expected):
    _run(TWO, kinds)
    assert set(steps) == {(kind,) for kind in expected}
    assert len(steps) == 30 * len(expected)


@pytest.mark.parametrize("kinds, con, expected", [
    # nodes that share a parameter move together, correlated ones in turn
    (("2pl", "2pl"), Constraints(a_shared=[[1, 2]]), [(TWOPL, TWOPL)]),
    (("rasch", "2pl"), Constraints(b_shared=[[1, 2]]), [(RASCH, TWOPL)]),
    (("3pl", "3pl"), Constraints(c_shared=[[1, 2]]), [(THREEPL, THREEPL)]),
    (("2pl", "2pl"), Constraints(b_corr=[[1, 2]], a_corr=[[1, 2]]), [(TWOPL,), (TWOPL,)]),
    # a location shared with a logit node is left to the pooled draws, one
    # that is only correlated with it is not
    (("logit-2pl", "2pl"), Constraints(b_shared=[[1, 2]]), []),
    (("logit-2pl", "2pl"), Constraints(b_corr=[[1, 2]]), [(TWOPL,)]),
])
def test_item_step_with_shared_and_correlated_items(steps, kinds, con, expected):
    _run(TWO, kinds, con=con)
    assert steps == expected * 30


@pytest.mark.parametrize("slopes, places", [(LKJPrior(2.0), InverseWishartPrior()),
                                            (InverseWishartPrior(), LKJPrior(2.0))])
def test_item_step_uses_the_joint_prior_of_correlated_items(monkeypatch, slopes, places):
    """Nodes 1 and 2 share their locations, which are correlated with node 3's;
    the slopes of all three are correlated.  The prior the step receives must
    change with its own parameters like the joint density does, with the values
    of the other nodes held at their current state."""
    real, seen = ms._mh_items_collapsed, []

    def joint(x, mean, cov):
        return stats.multivariate_normal(mean, cov).logpdf(np.column_stack(x))

    def spy(nodes, a, b, c, **kw):
        run_chain = inspect.currentframe().f_back.f_back.f_locals
        q = run_chain["params"]
        own_a, own_b = ((0, 1), (0,)) if len(nodes) == 2 else ((2,), (1,))
        assert [v.a for v in nodes] == list(range(len(nodes))) and {v.b for v in nodes} == {0}
        R_a, R_b = q["a.corr_matrix"][0], q["b.corr_matrix"][0]
        if isinstance(slopes, LKJPrior):
            R_a = R_a * np.sqrt(np.outer(q["a.variance"], q["a.variance"]))
        else:
            R_b = R_b * np.sqrt(np.outer(*[[v["b"] for v in q["b.variance"]]] * 2))
        rng = np.random.default_rng(len(seen))
        change, want = 0.0, 0.0
        for own, given, all_, mean, cov, prior, cross in (
                (own_a, a, q["a"], np.ones(3), R_a, kw["a_prior"], kw["a_cross"]),
                (own_b, b, q["b"], np.array([m["b"] for m in q["b.mean"]]), R_b, kw["b_prior"], kw["b_cross"])):
            new = list(all_)
            for j, g in enumerate(own):
                np.testing.assert_array_equal(given[j], all_[g])
                new[g] = given[j] + rng.normal(size=len(given[j]))
            want += joint(new, mean, cov) - joint(all_, mean, cov)
            for sign, at in ((1, new), (-1, all_)):
                x = [at[g] - p[-4 if len(p) == 5 else 0] for g, p in zip(own, prior, strict=True)]
                var = [p[-3 if len(p) == 5 else 1] for p in prior]
                change += sign * (sum(-0.5 * v ** 2 / w for v, w in zip(x, var, strict=True))
                                  - sum(p * x[j] * x[k] for j, k, p in cross))
        np.testing.assert_allclose(change, want, rtol=1e-6)
        seen.append(len(nodes))
        return real(nodes, a, b, c, **kw)

    monkeypatch.setattr(ms, "_mh_items_collapsed", spy)
    _run(THREE, ("2pl",) * 3, ("a.correlation", slopes, {}), ("b.correlation", places, {}),
         con=Constraints(b_shared=[[1, 2]], b_corr=[[1, 3]], a_corr=[[1, 2, 3]]))
    assert seen == [2, 1] * 30


def test_item_step_holds_a_common_slope(steps):
    _run(ONE, ("2pl",), node_kw=[{"common_discrimination": True}])
    assert set(steps) == {((True, False, False),)}


def test_item_step_is_not_used_for_ordered_categories(steps):
    _run(POLY, ("grm",), node_kw=[{"n_outcomes": 3}])
    assert steps == []


def test_item_step_comes_before_z_and_the_covariate_residual(monkeypatch):
    """Z must be redrawn after the step, and the residual handed to the b draw
    must use the slopes the step left, not the ones before it."""
    events = []
    real_step, real_z, real_b = ms._mh_items_collapsed, ms._gibbs.sample_Z, ms._gibbs.gibbs_b

    def step(*args, **kw):
        out = real_step(*args, **kw)
        events.append(("step", out[0][0].copy()))
        return out

    def z(*args, **kw):
        out = real_z(*args, **kw)
        events.append(("z", kw["a"].copy(), out.copy(), kw["offset"].copy()))
        return out

    def b(resid, *args, **kw):
        events.append(("b", resid.copy()))
        return real_b(resid, *args, **kw)

    monkeypatch.setattr(ms, "_mh_items_collapsed", step)
    monkeypatch.setattr(ms._gibbs, "sample_Z", z)
    monkeypatch.setattr(ms._gibbs, "gibbs_b", b)
    X = np.random.default_rng(1).normal(size=(40, 1))
    _run(ONE, ("2pl",), X=X, node_kw=[{"person_covariates": True}])

    assert [e[0] for e in events] == ["step", "z", "b"] * 30
    for k in range(0, len(events), 3):
        _, a_step = events[k]
        _, a_z, Z, offset = events[k + 1]
        np.testing.assert_array_equal(a_z, a_step)
        np.testing.assert_allclose(events[k + 2][1], Z - a_step[None, :] * offset)


def test_every_node_of_a_set_redraws_z_after_the_step(monkeypatch):
    events, real_step, real_z = [], ms._mh_items_collapsed, ms._gibbs.sample_Z

    def step(*args, **kw):
        out = real_step(*args, **kw)
        events.append(("step", *out[:2]))
        return out

    def z(y, theta, b, *args, **kw):
        events.append(("z", kw["a"], b))
        return real_z(y, theta, b, *args, **kw)

    monkeypatch.setattr(ms, "_mh_items_collapsed", step)
    monkeypatch.setattr(ms._gibbs, "sample_Z", z)
    _run(TWO, ("2pl", "2pl"), con=Constraints(b_shared=[[1, 2]]))
    assert [e[0] for e in events] == ["step", "z", "z"] * 30
    for k in range(0, len(events), 3):
        _, a, (b,) = events[k]
        for r in (0, 1):
            np.testing.assert_array_equal(events[k + 1 + r][1], a[r])
            np.testing.assert_array_equal(events[k + 1 + r][2], b)


@pytest.mark.parametrize("con", [Constraints(b_corr=[[1, 2]]), Constraints(b_shared=[[1, 2]]),
                                 Constraints(a_shared=[[1, 2]])], ids=["correlated", "same b", "same a"])
def test_linked_steep_items_mix(con):
    """Item 8 is steep and easy at both nodes; with the pooled draws alone its
    slope was worth a few draws."""
    rng = np.random.default_rng(1)
    theta = rng.normal(size=(300, 2))
    a = np.r_[np.ones(7), 1.6]
    b = np.r_[np.linspace(-1, 1, 7), -2.0]
    first, second = (rng.normal(size=(300, 8)) < a * (theta[:, [d]] - b) for d in (0, 1))
    res = _run(TWO, ("2pl", "2pl"), Y=np.where(first, 1.0 + second, 0.0), con=con, n_iter=1200, n_warmup=200)
    for name in res.param_names:
        if name.startswith(("a_", "b_")) and name.endswith("_8"):
            x = res.chain[:, res.param_names.index(name)].astype(float)
            assert abs(np.corrcoef(x[:-20], x[20:])[0, 1]) < 0.35, name


def test_steep_item_that_few_fail_mixes():
    """With Z kept in every draw, this item's chain barely moved."""
    rng = np.random.default_rng(1)
    theta = rng.normal(size=300)
    a = np.r_[np.ones(7), 1.6]
    b = np.r_[np.linspace(-1, 1, 7), -2.0]
    Y = (rng.normal(size=(300, 8)) < a * (theta[:, None] - b)).astype(float)
    res = _run(ONE, ("2pl",), Y=Y, n_iter=1500, n_warmup=300)
    for name in ("a_1_8", "b_1_8"):
        x = res.chain[:, res.param_names.index(name)].astype(float)
        assert abs(np.corrcoef(x[:-20], x[20:])[0, 1]) < 0.3
