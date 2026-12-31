"""Correlations are drawn by slice sampling, and the burn-in rule that follows."""
import inspect
import warnings

import numpy as np
import pytest
from scipy import stats

import irtree
import irtree.mcmc_sampler as ms
from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.diagnostics import ess
from irtree.priors import (
    BetaPrior,
    FixedCorrelation,
    InverseWishartPrior,
    InvGammaPrior,
    LKJPrior,
    NormalPrior,
)

NAN = np.nan
TWO = irtree.IRTreeSpec(mapping=np.array([[0.0, NAN], [1.0, 0.0], [1.0, 1.0]]))
THREE = irtree.IRTreeSpec(mapping=np.array(
    [[0, NAN, NAN], [1, 0, NAN], [1, 1, 0], [1, 1, 1.0]]))


def _rows(rng, n, C, sd):
    return rng.normal(size=(n, len(sd))) @ np.linalg.cholesky(C).T * sd


# ---------------------------------------------------------------------------
# The draws, against numerical integration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [3, 60, 1500])
@pytest.mark.parametrize("prior, density", [
    (LKJPrior(1.0), lambda r: 0 * r),
    (LKJPrior(4.0), lambda r: 3 * np.log1p(-r ** 2)),
    (LKJPrior(2.0, lower=-0.3, upper=0.5), lambda r: np.log1p(-r ** 2) + np.log((r > -0.3) & (r < 0.5))),
    (NormalPrior(0.1, 0.04, lower=-1, upper=1), lambda r: -0.5 * (r - 0.1) ** 2 / 0.04),
    (BetaPrior(3.0, 5.0, lower=-1, upper=1), lambda r: 2 * np.log1p(r) + 4 * np.log1p(-r)),
])
def test_draws_follow_the_conditional_of_a_correlation(n, prior, density):
    rng = np.random.default_rng(1)
    sd = np.array([0.7, 1.8])
    x = _rows(rng, n, np.array([[1.0, -0.6], [-0.6, 1.0]]), sd)
    grid = np.linspace(-1, 1, 400001)[1:-1]
    with np.errstate(divide="ignore"):
        y = x / sd
        quad = (y[:, 0] ** 2).sum() + (y[:, 1] ** 2).sum() - 2 * grid * (y[:, 0] * y[:, 1]).sum()
        logp = -0.5 * n * np.log1p(-grid ** 2) - 0.5 * quad / (1 - grid ** 2) + density(grid)
    p = np.exp(logp - logp.max())
    cdf = np.cumsum(p) / p.sum()

    log_prior = ms._corr_log_prior_fn(prior)
    rho = 0.0
    draws = np.empty(5050)
    for t in range(len(draws)):
        rho = ms._slice_correlation(x, sd ** 2, rho, log_prior, rng)
        draws[t] = rho
    draws = draws[50:]                                       # the way in from 0
    u = np.interp(draws, grid, cdf)                          # uniform when the draws are right
    for v, mean, var in ((u, 0.5, 1 / 12), ((u - 0.5) ** 2, 1 / 12, 1 / 180)):
        assert abs(v.mean() - mean) < 4.5 * np.sqrt(var / ess(v)[0])
    # Each draw forgets the last one, unless the data (rho = -0.6) push the
    # density against a bound of the prior: half is kept at such an edge.
    at_edge = n > 3 and prior.lower is not None and prior.lower > -0.6
    assert abs(np.corrcoef(draws[:-1], draws[1:])[0, 1]) < (0.6 if at_edge else 0.1)
    assert ess(draws)[0] > (1000 if at_edge else 3000)


@pytest.mark.parametrize("G, eta", [(3, 1.0), (4, 2.5)])
def test_matrix_draws_without_rows_follow_the_lkj_prior(G, eta):
    """Every correlation of an LKJ(eta) matrix is a Beta(eta - 1 + G/2, same) on (-1, 1)."""
    rng = np.random.default_rng(2)
    C = np.eye(G)
    draws = np.empty((4000, G * (G - 1) // 2))
    at = np.triu_indices(G, 1)
    for t in range(len(draws)):
        C = ms._slice_correlation_matrix(np.empty((0, G)), np.ones(G), C, eta, rng)
        draws[t] = C[at]
        assert C.diagonal().tolist() == [1.0] * G
    shape = eta - 1 + G / 2
    u = stats.beta(shape, shape).cdf((draws + 1) / 2)
    for k in range(u.shape[1]):
        for v, mean, var in ((u[:, k], 0.5, 1 / 12), ((u[:, k] - 0.5) ** 2, 1 / 12, 1 / 180)):
            assert abs(v.mean() - mean) < 4.5 * np.sqrt(var / ess(v)[0])


@pytest.mark.parametrize("n, eta", [(12, 1.0), (150, 3.0)])
def test_matrix_draws_follow_their_conditional(n, eta):
    """Three members, against a grid over the valid matrices."""
    rng = np.random.default_rng(3)
    sd = np.array([1.0, 0.5, 2.0])
    true = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.1], [-0.3, 0.1, 1.0]])
    x = _rows(rng, n, true, sd)
    S = (x / sd).T @ (x / sd)
    g = np.linspace(-1, 1, 142)[1:-1]
    a, b, c = (v.ravel() for v in np.meshgrid(g, g, g, indexing="ij"))
    det = 1 + 2 * a * b * c - a ** 2 - b ** 2 - c ** 2
    ok = det > 1e-9
    a, b, c, det = a[ok], b[ok], c[ok], det[ok]
    # tr(C^-1 S) from the adjugate of C
    trace = ((1 - c ** 2) * S[0, 0] + (1 - b ** 2) * S[1, 1] + (1 - a ** 2) * S[2, 2]
             + 2 * ((b * c - a) * S[0, 1] + (a * c - b) * S[0, 2] + (a * b - c) * S[1, 2])) / det
    logp = (eta - 1 - 0.5 * n) * np.log(det) - 0.5 * trace
    w = np.exp(logp - logp.max())
    w /= w.sum()
    grid = np.stack([a, b, c])

    C = np.eye(3)
    draws = np.empty((8000, 3))
    for t in range(len(draws)):
        C = ms._slice_correlation_matrix(x, sd ** 2, C, eta, rng)
        draws[t] = C[0, 1], C[0, 2], C[1, 2]
    for f in (lambda v: v, lambda v: v ** 2, lambda v: v * np.roll(v, 1, axis=0)):
        exact = f(grid) @ w
        got = f(draws.T)
        for k in range(3):
            se = got[k].std() / np.sqrt(ess(got[k])[0])
            assert abs(got[k].mean() - exact[k]) < 4.5 * se + 2e-4
    assert min(ess(draws[:, k])[0] for k in range(3)) > 2000


@pytest.mark.parametrize("start", [1.0, -1.0, 0.99999999])
def test_draws_leave_an_extreme_start(start):
    rng = np.random.default_rng(4)
    x = _rows(rng, 200, np.eye(2), np.ones(2))
    rho = start
    for _ in range(50):
        rho = ms._slice_correlation(x, np.ones(2), rho, ms._corr_log_prior_fn(LKJPrior(1.0)), rng)
        assert -1 < rho < 1
    assert abs(rho) < 0.4


def test_nearly_equal_traits_stay_invertible():
    """Two columns that agree to ten digits: the density has no maximum below
    1, and the draw must stop at the edge of the working range."""
    rng = np.random.default_rng(5)
    z = rng.normal(size=100)
    x = np.column_stack([z, z + 1e-10 * rng.normal(size=100)])
    rho = 0.5
    for _ in range(30):
        rho = ms._slice_correlation(x, np.ones(2), rho, ms._corr_log_prior_fn(LKJPrior(1.0)), rng)
    assert 0.99 < rho < 1
    np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    C = np.eye(4)                                            # the same with four equal columns
    for _ in range(60):
        C = ms._slice_correlation_matrix(np.repeat(z[:, None], 4, axis=1), np.ones(4), C, 1.0, rng)
        np.linalg.cholesky(C)
    assert C.min() > 0.99


# ---------------------------------------------------------------------------
# In the sampler
# ---------------------------------------------------------------------------

def _run(spec, kinds, *sets, Y=None, con=None, n_iter=1700, seed=2, **kw):
    if Y is None:
        Y = np.random.default_rng(5).integers(0, len(spec.mapping), size=(60, 6)).astype(float)
    nodes = [irtree.make_node(k) for k in kinds]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = irtree.build_default_priors(spec, nodes)
        for name, prior in sets:
            pr.set(name, prior)
        d = expand_data(Y, spec, categories_start=0)
        return irtree.run_chain(d, nodes, pr, spec=spec, constraints=con, n_iter=n_iter,
                                seed=seed, progress=False, **{"min_keep": 200, **kw})


@pytest.mark.parametrize("spec", [TWO, THREE], ids=["pairs", "triples"])
def test_sampler_passes_rows_variances_and_priors(monkeypatch, spec):
    """Traits, locations and slopes: the rows are centred, the variances are the
    current ones, the prior is the one set (with the truncation constant for
    two slopes), and the draw is what the chain stores and starts from next."""
    G, n_items, etas = len(spec.mapping[0]), 6, (2.0, 3.0, 4.0)
    calls = []

    def spy(rows, variances, current, prior, rng):
        params = inspect.currentframe().f_back.f_locals["params"]
        want = {0: (params["theta"], 0.0, params["sigma2"]),
                1: (params["b"], [m["b"] for m in params["b.mean"]], [v["b"] for v in params["b.variance"]]),
                2: (params["a"], 1.0, params["a.variance"])}[len(calls) % 3]
        np.testing.assert_array_equal(rows, np.column_stack(want[0]) - want[1])
        np.testing.assert_array_equal(variances, want[2])
        eta = etas[len(calls) % 3]
        if G == 2:
            change = (eta - 1) * np.log((1 - 0.2 ** 2) / (1 - 0.6 ** 2))
            if len(calls) % 3 == 2:                          # Pr(both slopes > 0) at each rho
                sd = np.sqrt(want[2])
                inside = [stats.multivariate_normal(np.zeros(2), [[1, r], [r, 1]]).cdf(1 / sd)
                          for r in (0.2, 0.6)]
                change -= n_items * np.log(inside[0] / inside[1])
            assert prior(0.2) - prior(0.6) == pytest.approx(change, rel=1e-4)
        else:
            assert prior == eta
        if len(calls) >= 3:
            np.testing.assert_array_equal(current, calls[-3])
        calls.append(0.1 + 0.03 * len(calls))                # what this call returns
        if G == 3:
            calls[-1] = np.where(np.eye(G) == 1, 1.0, calls[-1])
        return calls[-1]

    name = "_slice_correlation" if G == 2 else "_slice_correlation_matrix"
    monkeypatch.setattr(ms, name, spy)
    group = [list(range(1, G + 1))]
    res = _run(spec, ("2pl",) * G, ("theta", NormalPrior(0.0, InvGammaPrior(3.0, 2.0))),
               *[(f"{k}.correlation", LKJPrior(eta)) for k, eta in zip(("theta", "b", "a"), etas, strict=True)],
               con=Constraints(b_corr=group, a_corr=group), n_iter=5, warmup_mode="fixed", n_warmup=1)
    assert len(calls) == 15 and 1.0 not in res.final_params["sigma2"]
    for k, prefix in enumerate(("", "b.", "a.")):
        columns = [c for c in res.param_names if c.startswith(f"{prefix}rho_")]
        assert len(columns) == G * (G - 1) // 2
        for c in columns:
            np.testing.assert_allclose(res.chain[:, res.param_names.index(c)],
                                       [np.min(v) for v in calls[3 + k::3]], rtol=1e-6)


def test_a_model_with_nothing_to_tune_gets_the_fixed_burn_in():
    """Two probit 2PL nodes with an estimated correlation have no step size."""
    res = _run(TWO, ("2pl", "2pl"))
    assert res.accept_rates == {} and res.frozen_at == {}
    assert res.effective_warmup == 600 and len(res.chain) == 1100
    assert _run(TWO, ("2pl", "2pl"), n_warmup=900).effective_warmup == 900


def test_draws_are_kept_once_the_tuned_blocks_have_settled():
    """The variances of correlated Rasch traits are tuned.  They are registered
    after most other blocks, and the burn-in must still wait for them."""
    for kw in ({}, {"sets": [("theta.correlation", FixedCorrelation(0.5))]}):
        res = _run(TWO, ("rasch", "rasch"), *kw.get("sets", ()))
        assert set(res.frozen_at) == {"sigma2_mh_0", "sigma2_mh_1"}
        assert res.effective_warmup == max(res.frozen_at.values()) + 1


def test_a_block_without_a_step_size_does_not_hold_up_the_run():
    """The inverse-Wishart proposal for correlated slopes reports how often it
    is accepted, but there is nothing to tune."""
    res = _run(TWO, ("2pl", "2pl"), ("a.correlation", InverseWishartPrior()),
               con=Constraints(a_corr=[[1, 2]]))
    assert set(res.accept_rates) == {"a.cov_mh_0"} and res.frozen_at == {}
    assert res.effective_warmup == 600


def test_every_correlation_of_three_nodes_is_drawn():
    """Traits and locations, three members each."""
    res = _run(THREE, ("rasch",) * 3, con=Constraints(b_corr=[[1, 2, 3]]), n_iter=900,
               warmup_mode="fixed", n_warmup=100)
    for name in ("rho_1_2", "rho_1_3", "rho_2_3", "b.rho_1_2", "b.rho_1_3", "b.rho_2_3"):
        x = res.chain[:, res.param_names.index(name)].astype(float)
        assert np.all(np.abs(x) < 1) and np.mean(np.diff(x) != 0) == 1.0


def test_trait_correlation_mixes():
    """With one small random step per iteration this lag-2 correlation was 0.7;
    what is left comes from the traits."""
    rng = np.random.default_rng(6)
    th = rng.multivariate_normal([0, 0], [[1, -0.5], [-0.5, 1]], size=300)
    easy = rng.normal(size=(300, 20)) < 1.5 * th[:, [0]] - np.linspace(-1, 1, 20)
    right = rng.normal(size=(300, 20)) < 1.5 * th[:, [1]] - np.linspace(-1, 1, 20)
    res = _run(TWO, ("2pl", "2pl"), Y=np.where(easy, 1.0 + right, 0.0), n_iter=1000,
               warmup_mode="fixed", n_warmup=200)
    x = res.chain[:, res.param_names.index("rho_1_2")].astype(float)
    assert np.corrcoef(x[:-2], x[2:])[0, 1] < 0.5
