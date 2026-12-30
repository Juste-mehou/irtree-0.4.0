"""The item step of binary probit nodes, with Z (and U) integrated out."""
import warnings

import numpy as np
import pytest
from scipy.special import expit, log_expit, log_ndtr

import irtree
import irtree.mcmc_sampler as ms
from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.priors import BetaPrior, LogNormalPrior, TruncNormalPrior

NAN = np.nan
ONE = irtree.IRTreeSpec(mapping=np.array([[0.0], [1.0]]))
POLY = irtree.IRTreeSpec(mapping=np.array([[0.0], [1.0], [2.0]]))
TWO = irtree.IRTreeSpec(mapping=np.array([[0.0, NAN], [1.0, 0.0], [1.0, 1.0]]))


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
        a, b, c, _accepted = ms._mh_items_collapsed(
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
        a, b, _c, _acc = ms._mh_items_collapsed(
            y, rows, cols, theta, None, a, b, None, a_prior=TruncNormalPrior(1.0, 0.5, lower=0.0),
            b_mean=0.0, b_var=1.0, c_prior=None, free_a=True, rng=rng)
        assert a[0] == a0[0] and b[0] == b0[0]
        assert a[1] > 0
    assert a[1] != a0[1]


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
    """(a given, slope free, guessing) of every call of the item step."""
    calls = []
    real = ms._mh_items_collapsed

    def spy(*args, **kw):
        calls.append((args[5] is not None, kw["free_a"], args[7] is not None))
        return real(*args, **kw)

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
    assert set(steps) == expected
    assert len(steps) == 30 * len(expected)


@pytest.mark.parametrize("kinds, con", [
    (("2pl", "2pl"), Constraints(a_shared=[[1, 2]])),
    (("2pl", "2pl"), Constraints(b_shared=[[1, 2]])),
    (("2pl", "2pl"), Constraints(a_corr=[[1, 2]])),
    (("2pl", "2pl"), Constraints(b_corr=[[1, 2]])),
])
def test_item_step_skips_items_shared_or_correlated_across_nodes(steps, kinds, con):
    _run(TWO, kinds, con=con)
    assert steps == []


def test_item_step_holds_a_common_slope(steps):
    _run(ONE, ("2pl",), node_kw=[{"common_discrimination": True}])
    assert set(steps) == {(True, False, False)}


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
        events.append(("step", out[0].copy()))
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
