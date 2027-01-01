"""The scale move: traits, locations and coefficients times c, slopes over c."""
import copy
import inspect
import math
import warnings

import numpy as np
import pytest
from scipy import stats

import irtree
import irtree.mcmc_sampler as ms
from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.diagnostics import ess
from irtree.node_models import CustomNode
from irtree.priors import (
    FixedCorrelation,
    HalfNormalPrior,
    InverseWishartPrior,
    InvGammaPrior,
    LKJPrior,
    LogNormalPrior,
    NormalPrior,
    TruncNormalPrior,
)

NAN = np.nan
ONE = irtree.IRTreeSpec(mapping=np.array([[0.0], [1.0]]))
TWO = irtree.IRTreeSpec(mapping=np.array([[0.0, NAN], [1.0, 0.0], [1.0, 1.0]]))
US = np.array([-0.4, -0.05, 0.02, 0.3])


# ---------------------------------------------------------------------------
# The density of log c, against the priors themselves
# ---------------------------------------------------------------------------

def _agrees(terms, log_density):
    """terms(u) - terms(0) equals the change of the log prior plus the log
    Jacobian, computed from scratch by log_density(u)."""
    got = [terms(u) - terms(0.0) for u in US]
    np.testing.assert_allclose(got, [log_density(u) - log_density(0.0) for u in US], atol=1e-8)


@pytest.mark.parametrize("mean_moves", [False, True])
@pytest.mark.parametrize("var_moves", [False, True])
def test_density_of_moved_values_and_their_hyperparameters(mean_moves, var_moves):
    x, mean, var = np.array([0.3, -1.2, 2.0, 0.9]), 0.7, 1.6
    terms = ms._ScaleTerms()
    terms.normal(x, mean, var, mean_moves, var_moves)
    if mean_moves:
        terms.normal(mean, 0.4, 2.5, False, False)
    if var_moves:
        terms.inverse_gamma(var, 3.0, 2.0)

    def log_density(u):
        c = math.exp(u)
        m, v = mean * (c if mean_moves else 1), var * (c * c if var_moves else 1)
        out = stats.norm.logpdf(c * x, m, np.sqrt(v)).sum() + x.size * u
        if mean_moves:
            out += stats.norm.logpdf(m, 0.4, np.sqrt(2.5)) + u
        if var_moves:
            out += stats.invgamma.logpdf(v, 3.0, scale=2.0) + 2 * u
        return out
    _agrees(terms, log_density)


def test_density_of_a_standard_deviation_with_a_half_normal_prior():
    terms = ms._ScaleTerms()
    terms.half_normal_sd(1.3 ** 2, 0.8)
    _agrees(terms, lambda u: stats.halfnorm.logpdf(1.3 * math.exp(u), scale=0.8) + u)


def test_density_of_correlated_traits():
    """Two of three traits move; the third, correlated with both, does not."""
    rng = np.random.default_rng(1)
    S = np.array([[1.0, 0.5, -0.3], [0.5, 2.0, 0.4], [-0.3, 0.4, 1.5]])
    L = np.linalg.inv(S)
    th = rng.normal(size=(7, 3))
    terms = ms._ScaleTerms()
    terms.gaussian(np.sum((th[:, :2] @ L[:2, :2]) * th[:, :2]),
                   -np.sum((th[:, :2] @ L[:2, 2:]) * th[:, 2:]), 14)
    _agrees(terms, lambda u: stats.multivariate_normal.logpdf(
        th * np.array([math.exp(u), math.exp(u), 1.0]), np.zeros(3), S).sum() + 14 * u)


@pytest.mark.parametrize("own", [[0, 2], [0, 1, 2]], ids=["one group stays", "all move"])
@pytest.mark.parametrize("free", [[True, True, True], [False, False, False], [True, False, False]])
@pytest.mark.parametrize("var_moves", [False, True])
def test_density_of_correlated_locations(own, free, var_moves):
    rng = np.random.default_rng(2)
    S = np.array([[1.0, 0.5, -0.3], [0.5, 2.0, 0.4], [-0.3, 0.4, 1.5]])
    mean, x = np.array([0.4, -0.7, 1.1]), rng.normal(size=(6, 3))
    free = [free[k] for k in own]
    terms = ms._ScaleTerms()
    terms.correlated(x, mean, S, own, free, var_moves)

    def log_density(u):
        c = np.ones(3)
        c[own] = math.exp(u)
        m = mean.copy()
        for k, moves in zip(own, free, strict=True):
            m[k] *= c[k] if moves else 1.0
        cov = S * np.outer(c, c) if var_moves else S
        return stats.multivariate_normal.logpdf(x * c, m, cov).sum() + 6 * len(own) * u
    _agrees(terms, log_density)


@pytest.mark.parametrize("own", [[1], [0, 2], [0, 1, 2]])
def test_density_of_correlated_slopes(own):
    rng = np.random.default_rng(2)
    S = np.array([[0.5, 0.2, 0.1], [0.2, 0.4, -0.1], [0.1, -0.1, 0.3]])
    mean, a = np.array([1.0, 1.2, 0.9]), rng.uniform(0.5, 1.8, size=(6, 3))
    terms = ms._ScaleTerms()
    terms.correlated_slopes(a, mean, S, own)

    def log_density(u):
        c = np.ones(3)
        c[own] = math.exp(-u)
        return stats.multivariate_normal.logpdf(a * c, mean, S).sum() - 6 * len(own) * u
    _agrees(terms, log_density)


@pytest.mark.parametrize("prior, logpdf", [
    (TruncNormalPrior(1.0, 0.5, lower=0.0), lambda a: stats.norm.logpdf(a, 1.0, np.sqrt(0.5))),
    (LogNormalPrior(0.2, 0.3), lambda a: stats.norm.logpdf(np.log(a), 0.2, np.sqrt(0.3)) - np.log(a)),
])
def test_density_of_the_slopes(prior, logpdf):
    a = np.array([0.6, 1.1, 1.9])
    terms = ms._ScaleTerms()
    terms.slopes(a, prior)
    _agrees(terms, lambda u: logpdf(a * math.exp(-u)).sum() - a.size * u)


def test_slope_bounds_limit_the_move():
    terms = ms._ScaleTerms()
    terms.slopes(np.array([0.8, 1.5]), TruncNormalPrior(1.0, 0.5, lower=0.5, upper=2.0))
    assert terms.hi == pytest.approx(math.log(0.8 / 0.5))      # smallest slope at its lower bound
    assert terms.lo == pytest.approx(math.log(1.5 / 2.0))      # largest slope at its upper bound
    assert terms(terms.hi + 1e-9) == terms(terms.lo - 1e-9) == -math.inf


@pytest.mark.parametrize("smallest", [0.5, 0.5 - 1e-16])
def test_slope_on_its_bound_does_not_stall_the_move(smallest):
    """At its lower bound, or rounded just below it, a slope leaves only
    c <= 1; the update must end and must not push the slope out."""
    rng = np.random.default_rng(1)
    terms = ms._ScaleTerms()
    terms.slopes(np.array([smallest, 1.5]), TruncNormalPrior(1.0, 0.5, lower=0.5))
    terms.gaussian(30.0, 0.0, 30)
    assert all(ms._slice_from_zero(terms, 0.5, rng) <= 0.0 for _ in range(200))


@pytest.mark.parametrize("width", [0.05, 1.0, 20.0])
def test_slice_update_keeps_its_target(width):
    """x + u with u from the update has the distribution of x: here log c for
    a Gamma variable, a skewed target."""
    rng = np.random.default_rng(4)
    x = np.log(rng.gamma(2.0, size=4000))

    def target(v):
        return 2.0 * v - math.exp(v)
    y = np.array([v + ms._slice_from_zero(lambda u, v=v: target(v + u), width, rng) for v in x])
    assert stats.kstest(np.exp(y), "gamma", args=(2.0,)).pvalue > 1e-3
    assert abs(np.corrcoef(x, y)[0, 1]) < 0.6


# ---------------------------------------------------------------------------
# Where the move applies
# ---------------------------------------------------------------------------

def test_sets_of_dimensions_that_can_move():
    node = irtree.make_node
    sets = ms._scale_move_sets
    two, rasch, grm = node("2pl"), node("rasch"), node("grm", n_outcomes=3)
    logit = node("logit-2pl")

    class Mine(CustomNode):
        has_discrimination = True

    each = [[0], [1], [2]]
    assert sets([two, logit, two], each, []) == [[0], [1], [2]]
    assert sets([two, rasch, grm], each, []) == [[0]]                 # no slope to absorb it
    assert sets([two, Mine(), two], each, []) == [[0], [2]]
    assert sets([two, two, two], each, [[0, 2]]) == [[0, 2], [1]]     # shared: move together
    assert sets([two, rasch, two], each, [[0, 1]]) == [[2]]
    assert sets([two, rasch, two], [[0, 1], [2]], []) == [[1]]        # a Rasch node on trait 1


def _run(spec, nodes, *sets, Y=None, con=None, n_iter=30, n_warmup=10, seed=6, **data):
    if Y is None:
        Y = np.random.default_rng(5).integers(0, len(spec.mapping), size=(40, 5)).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = irtree.build_default_priors(spec, nodes)
        for name, prior, where in sets:
            pr.set(name, prior, **where)
        d = expand_data(Y, spec, categories_start=0, **data)
        return d, irtree.run_chain(d, nodes, pr, spec=spec, constraints=con, n_iter=n_iter,
                                   n_warmup=n_warmup, warmup_mode="fixed", seed=seed, progress=False)


# One model that uses every prior option at once.  Trait 1: probit 2PL with one
# common slope.  Trait 2: mixed logit graded response with slopes.
FORMATS = np.array([2, 3, 3, 2, 3])
FOUR = irtree.IRTreeSpec(mapping=np.array([[0, NAN], [1, 0], [1, 1], [1, 2.0]]))
THETA = {"fixed": NormalPrior(0.0, 1.0),
         "inverse gamma": NormalPrior(0.0, InvGammaPrior(6.0, 5.0)),
         "half-normal": NormalPrior(0.0, HalfNormalPrior(0.9))}


def _full_model(theta, rho):
    """(nodes, prior settings, data) of the model above."""
    nodes = [irtree.make_node("2pl", common_discrimination=True, person_covariates=True,
                              item_covariates=True),
             irtree.make_node("logit-grm", pseudo_item_outcomes=FORMATS, discrimination=True,
                              person_covariates=True, item_covariates=True, pi_covariates=True)]
    sets = [("theta", THETA[theta], {}), ("theta.correlation", FixedCorrelation(rho), {}),
            ("a", LogNormalPrior(0.2, 0.3), {"node": 1}),
            ("a", TruncNormalPrior(1.1, 0.4, lower=0.0), {"node": 2}),
            ("b", NormalPrior(NormalPrior(0.5, 0.6), InvGammaPrior(6.0, 4.0)), {"node": 1}),
            ("b.binary", NormalPrior(NormalPrior(-0.2, 0.7), 1.3), {"node": 2}),
            ("b.poly", NormalPrior(0.3, InvGammaPrior(5.0, 3.0)), {"node": 2}),
            ("beta", NormalPrior(0.3, 0.5), {}),
            ("kappa", NormalPrior(0.0, InvGammaPrior(6.0, 3.0)), {}),
            ("gamma", NormalPrior(0.2, InvGammaPrior(4.0, 3.0)), {})]
    rng = np.random.default_rng(3)
    Y = rng.integers(0, 4, size=(30, 5)).astype(float)
    Y[(Y == 3) & (FORMATS == 2)] = 2.0
    data = dict(X=rng.normal(size=(30, 2)), Q=rng.normal(size=(5, 1)), W=rng.normal(size=(30, 5, 1)))
    return nodes, sets, Y, data


def _log_prior(q, theta, rho):
    """Log prior density of everything the move touches, from scratch."""
    norm, invgamma = stats.norm.logpdf, stats.invgamma.logpdf
    sd = np.sqrt(q["sigma2"])
    S = np.array([[1.0, rho], [rho, 1.0]]) * np.outer(sd, sd)
    out = stats.multivariate_normal.logpdf(np.column_stack(q["theta"]), np.zeros(2), S).sum()
    if theta == "inverse gamma":
        out += invgamma(q["sigma2"], 6.0, scale=5.0).sum()
    elif theta == "half-normal":                              # density of the SD
        out += stats.halfnorm.logpdf(sd, scale=0.9).sum()
    m, v, b2 = q["b.mean"], q["b.variance"], q["b"][1]
    out += norm(q["b"][0], m[0]["b"], np.sqrt(v[0]["b"])).sum() + norm(m[0]["b"], 0.5, np.sqrt(0.6))
    out += invgamma(v[0]["b"], 6.0, scale=4.0)
    out += norm(b2.b_binary, m[1]["b.binary"], np.sqrt(1.3)).sum()
    out += norm(m[1]["b.binary"], -0.2, np.sqrt(0.7))
    out += norm(b2.b_poly, 0.3, np.sqrt(v[1]["b.poly"])).sum() + invgamma(v[1]["b.poly"], 5.0, scale=3.0)
    out += sum(norm(x, 0.3, np.sqrt(0.5)).sum() for x in q["beta"])
    for kind, mean, (al, be) in (("kappa", 0.0, (6.0, 3.0)), ("gamma", 0.2, (4.0, 3.0))):
        for x, w in zip(q[kind], q[f"{kind}.variance"], strict=True):
            out += norm(x, mean, np.sqrt(w)).sum() + invgamma(w, al, scale=be)
    log_a1 = np.log(q["a"][0][0])                             # one common slope
    out += norm(log_a1, 0.2, np.sqrt(0.3)) - log_a1
    return out + norm(q["a"][1], 1.1, np.sqrt(0.4)).sum()


def _moved(params, d, u, theta):
    """The state after trait d moved by c = e^u, and the log Jacobian."""
    q, c = copy.deepcopy(params), math.exp(u)
    q["theta"][d] = q["theta"][d] * c
    power = len(q["theta"][d])
    if theta != "fixed":
        q["sigma2"][d] *= c * c
        power += 2 if theta == "inverse gamma" else 1
    if d == 0:
        q["b"][0] = q["b"][0] * c
        q["b.mean"][0]["b"] *= c
        q["b.variance"][0]["b"] *= c * c
        power += 5 + 1 + 2 - 1                                # locations, mean, variance, slope
    else:
        q["b"][1].b_binary = q["b"][1].b_binary * c
        q["b"][1].b_poly = q["b"][1].b_poly * c
        q["b.mean"][1]["b.binary"] *= c
        q["b.variance"][1]["b.poly"] *= c * c
        power += 2 + 6 + 1 + 2 - 5
    q["a"][d] = q["a"][d] / c
    q["beta"][d] = q["beta"][d] * c
    q["kappa"][d] = q["kappa"][d] * c
    q["kappa.variance"][d] *= c * c
    power += 2 + 1 + 2
    if d == 1:
        q["gamma"][0] = q["gamma"][0] * c
        q["gamma.variance"][0] *= c * c
        power += 1 + 2
    return q, power * u


@pytest.mark.parametrize("rho", [0.0, 0.4])
@pytest.mark.parametrize("theta", list(THETA))
def test_sampler_uses_the_priors_as_set(monkeypatch, theta, rho):
    """The density of log c the sampler builds is the log prior of the moved
    state plus the log Jacobian, for every parameter and hyperparameter; and the
    state it leaves is the moved one."""
    seen = []

    def spy(terms, width, rng):
        frame = inspect.currentframe().f_back
        seen.append((terms, copy.deepcopy(frame.f_locals["params"]), frame.f_locals["params"]))
        return 0.3

    monkeypatch.setattr(ms, "_slice_from_zero", spy)
    nodes, sets, Y, data = _full_model(theta, rho)
    _run(FOUR, nodes, *sets, Y=Y, n_iter=3, n_warmup=1, **data)
    assert len(seen) == 6
    for k, (terms, before, _live) in enumerate(seen):
        d = k % 2
        base = _log_prior(before, theta, rho)

        def log_density(u, before=before, d=d, base=base):
            q, log_jacobian = _moved(before, d, u, theta)
            return _log_prior(q, theta, rho) - base + log_jacobian
        _agrees(terms, log_density)
        if d == 0:                                            # trait 1 was moved before trait 2 is
            want, got = _moved(before, 0, 0.3, theta)[0], seen[k + 1][1]
            for key in ("theta", "a", "b", "beta", "kappa", "kappa.variance", "sigma2"):
                np.testing.assert_allclose(got[key][0], want[key][0], err_msg=key)
            for key in ("b.mean", "b.variance"):
                assert got[key][0]["b"] == pytest.approx(want[key][0]["b"])
            if theta == "half-normal":
                assert got["log_sigma"][0] == pytest.approx(0.5 * math.log(got["sigma2"][0]))


def _predictors(params, data):
    """a (theta - b + offset) of both nodes, per response boundary."""
    out = []
    for r in (0, 1):
        eta = (params["theta"][r] + data["X"] @ params["beta"][r])[:, None] \
            + (data["Q"] @ params["kappa"][r])[None, :]
        if r == 0:
            out.append(params["a"][0] * (eta - params["b"][0]))
        else:
            eta, a, b = eta + data["W"] @ params["gamma"][0], params["a"][1], params["b"][1]
            out.append(a[b.bin_idx] * (eta[:, b.bin_idx] - b.b_binary))
            out += [a[b.poly_idx] * (eta[:, b.poly_idx] - b.b_poly[:, k]) for k in (0, 1)]
    return out


def test_move_leaves_every_linear_predictor_unchanged(monkeypatch):
    before, after = [], []

    def fixed_step(terms, width, rng):
        before.append(copy.deepcopy(inspect.currentframe().f_back.f_locals["params"]))
        return 0.7 if len(before) % 2 else -0.4

    real = ms._mh_dr_variance

    def next_update(*args, **kw):                             # first call after the move
        if len(after) < len(before) // 2:
            after.append(copy.deepcopy(inspect.currentframe().f_back.f_locals["params"]))
        return real(*args, **kw)

    monkeypatch.setattr(ms, "_slice_from_zero", fixed_step)
    monkeypatch.setattr(ms, "_mh_dr_variance", next_update)
    nodes, sets, Y, data = _full_model("inverse gamma", 0.4)
    _run(FOUR, nodes, *sets, Y=Y, n_iter=4, n_warmup=1, **data)
    assert len(before) == 8 and len(after) == 4
    for k, new in enumerate(after):
        old = before[2 * k]                                   # before either trait moved
        for d, u in ((0, 0.7), (1, -0.4)):
            np.testing.assert_allclose(new["a"][d], old["a"][d] * math.exp(-u))
        b2, m2 = new["b"][1], old["b"][1]
        np.testing.assert_allclose(b2.b_poly, m2.b_poly * math.exp(-0.4))
        assert new["b.variance"][1]["b.poly"] == pytest.approx(
            old["b.variance"][1]["b.poly"] * math.exp(-0.8))
        assert new["gamma.variance"][0] == pytest.approx(old["gamma.variance"][0] * math.exp(-0.8))
        for x, y in zip(_predictors(old, data), _predictors(new, data), strict=True):
            np.testing.assert_allclose(y, x, atol=1e-9)


@pytest.mark.slow
@pytest.mark.parametrize("theta", list(THETA))
def test_everything_returns_to_its_prior_without_data(theta):
    """No responses: every parameter must follow its prior."""
    nodes, sets, _Y, data = _full_model(theta, 0.4)
    data = {"X": data["X"][:6], "Q": data["Q"], "W": data["W"][:6]}
    _d, res = _run(FOUR, nodes, *sets, Y=np.full((6, 5), NAN), n_iter=20000, n_warmup=1000, **data)
    norm, invgamma = stats.norm, stats.invgamma
    sd = np.sqrt(0.4)
    checks = {"beta_1_1": norm(0.3, np.sqrt(0.5)), "b.mean_1": norm(0.5, np.sqrt(0.6)),
              "b.variance_1": invgamma(6.0, scale=4.0), "a_1_1": stats.lognorm(np.sqrt(0.3), scale=np.exp(0.2)),
              "a_2_1": stats.truncnorm(-1.1 / sd, np.inf, 1.1, sd),
              "b.mean.binary_2": norm(-0.2, np.sqrt(0.7)), "b.variance.poly_2": invgamma(5.0, scale=3.0),
              "gamma.variance_2": invgamma(4.0, scale=3.0), "kappa.variance_2": invgamma(6.0, scale=3.0)}
    if theta == "fixed":
        checks["theta_1_1"] = checks["theta_2_1"] = norm(0, 1)
    for d in (1, 2):
        if theta == "inverse gamma":
            checks[f"sigma2_{d}"] = invgamma(6.0, scale=5.0)
    for name, prior in checks.items():
        u = prior.cdf(res.chain[:, res.param_names.index(name)].astype(float))
        for v, mean, var in ((u, 0.5, 1 / 12), ((u - 0.5) ** 2, 1 / 12, 1 / 180)):
            n = ess(v)[0]
            assert n > 300, name
            assert abs(v.mean() - mean) < 4.5 * np.sqrt(var / n), name


def test_scale_mixes_when_the_trait_variance_is_estimated():
    """Trait variance and slopes both free: only the priors set the scale."""
    rng = np.random.default_rng(9)
    Y = (rng.normal(size=(200, 10)) < 1.3 * (rng.normal(size=(200, 1)) - rng.normal(size=10))).astype(float)
    _d, res = _run(ONE, [irtree.make_node("2pl")], ("theta", NormalPrior(0.0, InvGammaPrior(3.0, 3.0)), {}),
                   Y=Y, n_iter=1500, n_warmup=300)
    x = np.log(res.chain[:, res.param_names.index("sigma2_1")].astype(float))
    assert np.corrcoef(x[:-10], x[10:])[0, 1] < 0.4


def test_shared_slopes_of_two_traits_move_together():
    nodes = [irtree.make_node("2pl"), irtree.make_node("2pl")]
    seen = []
    real = ms._slice_from_zero

    def spy(terms, width, rng):
        if isinstance(terms, ms._ScaleTerms):                 # not the draw of a correlation
            seen.append(width)
        return real(terms, width, rng)

    ms._slice_from_zero = spy
    try:
        _run(TWO, nodes, con=Constraints(a_shared=[[1, 2]]))
        assert len(seen) == 30
        seen.clear()
        _run(TWO, nodes)
        assert len(seen) == 60
        seen.clear()
        # correlated locations do not tie the traits together
        _run(TWO, nodes, con=Constraints(b_corr=[[1, 2]]))
        assert len(seen) == 60
        seen.clear()
        # one estimated and one fixed variance: both move, or the trait stays
        half = ("b", NormalPrior(NormalPrior(0.0, 5.0), 1.0), {"node": 2})
        _run(TWO, nodes, half, con=Constraints(b_corr=[[1, 2]]))
        assert len(seen) == 60
        seen.clear()
        same_trait = irtree.IRTreeSpec(mapping=TWO.mapping, node_to_latent=(1, 1))
        _run(same_trait, nodes, half, con=Constraints(b_corr=[[1, 2]]))
        assert seen == []
    finally:
        ms._slice_from_zero = real


# ---------------------------------------------------------------------------
# Slopes and locations correlated across nodes
# ---------------------------------------------------------------------------

THREE = irtree.IRTreeSpec(mapping=np.array([[0, NAN, NAN], [1, 0, NAN], [1, 1, 0], [1, 1, 1.0]]),
                          node_to_latent=(1, 2, 2))
CORRELATIONS = {"lkj": LKJPrior(2.0), "inverse Wishart": InverseWishartPrior()}


@pytest.mark.parametrize("slopes", list(CORRELATIONS))
@pytest.mark.parametrize("places", list(CORRELATIONS))
def test_sampler_uses_the_joint_prior_of_correlated_items(monkeypatch, slopes, places):
    """All three nodes are correlated and trait 2 drives two of them: each
    trait moves given the values that stay at the nodes of the other."""
    seen = []
    real = ms._slice_from_zero

    def spy(terms, width, rng):
        if not isinstance(terms, ms._ScaleTerms):
            return real(terms, width, rng)
        live = inspect.currentframe().f_back.f_locals["params"]
        seen.append((terms, copy.deepcopy(live), live))
        return 0.3

    monkeypatch.setattr(ms, "_slice_from_zero", spy)
    nodes = [irtree.make_node("2pl") for _ in range(3)]
    _run(THREE, nodes, ("a.correlation", CORRELATIONS[slopes], {}), ("b.correlation", CORRELATIONS[places], {}),
         ("theta.correlation", FixedCorrelation(0.4), {}),
         ("b", NormalPrior(NormalPrior(0.5, 0.6), InvGammaPrior(6.0, 4.0)), {}),
         con=Constraints(a_corr=[[1, 2, 3]], b_corr=[[1, 2, 3]]), n_iter=4, n_warmup=1)
    assert len(seen) == 8

    def moved(q, d, u):
        q, c, own = copy.deepcopy(q), math.exp(u), [[0], [1, 2]][d]
        q["theta"][d] = q["theta"][d] * c
        for g in own:
            q["a"][g], q["b"][g] = q["a"][g] / c, q["b"][g] * c
            q["b.mean"][g]["b"] *= c
            if places == "lkj":
                q["b.variance"][g]["b"] *= c * c
        return q, u * (40 + len(own) * (-5 + 5 + 1 + 2 * (places == "lkj")))

    def log_prior(q):
        mvn = stats.multivariate_normal.logpdf
        out = mvn(np.column_stack(q["theta"]), np.zeros(2), [[1, 0.4], [0.4, 1]]).sum()
        S = q["a.corr_matrix"][0]
        if slopes == "lkj":
            S = S * np.sqrt(np.outer(q["a.variance"], q["a.variance"]))
        out += mvn(np.column_stack(q["a"]), np.ones(3), S).sum()
        S, v = q["b.corr_matrix"][0], np.array([w["b"] for w in q["b.variance"]])
        m = np.array([w["b"] for w in q["b.mean"]])
        if places == "lkj":
            S = S * np.sqrt(np.outer(v, v))
            out += stats.invgamma.logpdf(v, 6.0, scale=4.0).sum()
        return out + mvn(np.column_stack(q["b"]), m, S).sum() + stats.norm.logpdf(m, 0.5, np.sqrt(0.6)).sum()

    for k, (terms, before, _live) in enumerate(seen):
        base = log_prior(before)

        def log_density(u, before=before, d=k % 2, base=base):
            q, log_jacobian = moved(before, d, u)
            return log_prior(q) - base + log_jacobian
        _agrees(terms, log_density)
        if k % 2 == 0:
            want, got = moved(before, 0, 0.3)[0], seen[k + 1][1]
            for key in ("theta", "a", "b"):
                np.testing.assert_allclose(got[key], want[key], err_msg=key)
            for key in ("b.mean", "b.variance"):
                assert got[key][0]["b"] == pytest.approx(want[key][0]["b"])


@pytest.mark.slow
def test_correlated_items_return_to_their_prior_without_data():
    """No responses, item covariates at every node: the scale move, the item
    coefficient step and the other draws together must leave the prior."""
    nodes = [irtree.make_node("2pl", item_covariates=True) for _ in range(3)]
    Q = np.array([2.0, 3.0, 1.0, 4.0, 2.5])[:, None]
    _d, res = _run(THREE, nodes, ("kappa", NormalPrior(0.4, 0.3), {}), ("b.correlation", FixedCorrelation(0.6), {}),
                   ("a.correlation", FixedCorrelation(0.5), {}), ("a", TruncNormalPrior(1.0, 0.1, lower=0.0), {}),
                   ("b", NormalPrior(NormalPrior(0.5, 0.6), InvGammaPrior(6.0, 4.0)), {}),
                   Y=np.full((6, 5), NAN), Q=Q, con=Constraints(a_corr=[[1, 2, 3]], b_corr=[[1, 2, 3]]),
                   n_iter=20000, n_warmup=1000)
    checks = {}
    for r in (1, 2, 3):
        checks |= {f"kappa_{r}_1": stats.norm(0.4, np.sqrt(0.3)), f"b.mean_{r}": stats.norm(0.5, np.sqrt(0.6)),
                   f"b.variance_{r}": stats.invgamma(6.0, scale=4.0)}
    checks["theta_1_1"] = checks["theta_2&3_1"] = stats.norm(0, 1)
    for name, prior in checks.items():
        u = prior.cdf(res.chain[:, res.param_names.index(name)].astype(float))
        for v, mean, var in ((u, 0.5, 1 / 12), ((u - 0.5) ** 2, 1 / 12, 1 / 180)):
            n = ess(v)[0]
            assert n > 300, name
            assert abs(v.mean() - mean) < 4.5 * np.sqrt(var / n), name
