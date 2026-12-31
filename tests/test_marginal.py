"""The marginal log-likelihood table against integrals computed the slow way.

irtree.marginal integrates each person's traits out by adaptive
Gauss-Hermite quadrature.  Here the same integral is computed on a fixed,
fine, evenly spaced grid that covers the whole population (and, for a missing
person covariate, on a grid over its value too), with nothing adapted to the
person.  The two must agree for every person.
"""
import warnings

import numpy as np
import pytest
from scipy.special import logsumexp, ndtr

import irtree
from irtree import marginal as mg
from irtree._chain_reader import ChainReader
from irtree.constraints import Constraints
from irtree.priors import FixedCorrelation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _fit(Y, spec, nodes, n_iter=260, constraints=None, priors=None, **data_kw):
    # starts="same": these chains are too short to leave spread starts, and a
    # draw with a correlation near 1 needs more points than the 2e-5 checked here
    data = irtree.expand_data(Y, spec, categories_start=1, **data_kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return irtree.irtree_fit(data, spec, nodes, priors=priors, constraints=constraints,
                                 n_iter=n_iter, n_warmup=160, warmup_mode="fixed",
                                 n_chains=2, seed=3, starts="same", progress=False)


def _table(fit, **kw):
    return mg.marginal_log_lik(fit.results, fit.data, fit.node_models, spec=fit.spec,
                               constraints=fit.constraints, priors=fit.priors, **kw)


def _disengagement(P=60, I=8, seed=0):
    rng = np.random.default_rng(seed)
    th = rng.multivariate_normal([0, 0], [[1.0, 0.5], [0.5, 1.2]], P)
    b1, b2 = rng.normal(1.0, 0.6, I), rng.normal(0.0, 0.9, I)
    rapid = rng.random((P, I)) < ndtr(th[:, [0]] - b1)
    right = rng.random((P, I)) < ndtr(th[:, [1]] - b2)
    return np.where(rapid, 1, np.where(right, 3, 2))


def _grid_reference(fit, row, persons, n=121, half=8.0, nx=61):
    """log ∫ p(y_p | theta, psi) N(theta; 0, Sigma) d theta on a fixed grid.

    A missing person covariate value x of the person, with prior N(m, V), is
    integrated on its own grid: the traits are shifted by beta * x.
    """
    d = fit.data
    rd = ChainReader(fit.results[0].param_names, d, fit.node_models, spec=fit.spec,
                     constraints=fit.constraints, priors=fit.priors)
    D, Sigma = rd.D, rd.sigma(row)
    sd = np.sqrt(np.diag(Sigma))
    axes = [np.linspace(-half * sd[k], half * sd[k], n) for k in range(D)]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, D)
    A = np.linalg.inv(Sigma)
    log_prior = (-0.5 * np.einsum("ni,ij,nj->n", mesh, A, mesh)
                 - 0.5 * (D * np.log(2 * np.pi) + np.linalg.slogdet(Sigma)[1]))
    log_cell = sum(np.log(a[1] - a[0]) for a in axes)
    m_x, v_x = rd.x_missing_prior()
    params = rd.cov_params(row, impute_X=False)
    ci = rd.cov_index

    def loglik_at(p, shift):
        """log p(y_p | theta) on the mesh, traits shifted by ``shift`` [D]."""
        total = np.zeros(mesh.shape[0])
        for r, nm in enumerate(fit.node_models):
            k = rd.node_to_dim[r]
            b_r, a_r, c_r = rd.node_params(row, r)
            off = rd.offset(r, params)
            theta = axes[k] + shift[k]
            y = np.repeat(np.asarray(d.Y_star[r])[[p]], n, axis=0)
            lp = nm.log_prob(y, theta, b_r, a_r=a_r, c_r=c_r,
                             offset=None if off is None else np.repeat(off[[p]], n, axis=0))
            lk = np.where(np.asarray(d.T[r])[[p]], lp, 0.0).sum(axis=1)      # [n]
            shape = [1] * D
            shape[k] = n
            total = total + np.broadcast_to(lk.reshape(shape), [n] * D).reshape(-1)
        return total

    out = []
    for p in persons:
        miss = [] if d.X is None else np.where(~d.X_feature_observed[p])[0].tolist()
        if not miss:
            out.append(logsumexp(loglik_at(p, np.zeros(D)) + log_prior) + log_cell)
            continue
        assert len(miss) == 1, "the reference handles one missing value per person"
        beta = np.zeros(D)
        for k in range(D):
            g = ci.x_node_to_group[rd.dim_to_nodes[k][0]]
            if g is not None and miss[0] in list(ci.x_idx[g]):
                beta[k] = row[rd.coef_cols["beta"][g]][list(ci.x_idx[g]).index(miss[0])]
        xs = m_x + np.sqrt(v_x) * np.linspace(-7, 7, nx)
        log_px = -0.5 * (xs - m_x) ** 2 / v_x - 0.5 * np.log(2 * np.pi * v_x)
        inner = [logsumexp(loglik_at(p, beta * x) + log_prior) + log_cell for x in xs]
        out.append(logsumexp(np.asarray(inner) + log_px) + np.log(xs[1] - xs[0]))
    return np.asarray(out)


def _check_against_grid(fit, persons, points=31, atol=2e-5, **ref_kw):
    ml = _table(fit, points=points)
    for c, s in ((0, 0), (1, ml.log_lik.shape[1] - 1)):
        row = fit.results[c].chain[-ml.log_lik.shape[1]:][s].astype(np.float64)
        ref = _grid_reference(fit, row, persons, **ref_kw)
        np.testing.assert_allclose(ml.log_lik[c, s, persons], ref, rtol=0, atol=atol)
    return ml


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_correlated_dimensions_match_fixed_grid():
    """Two correlated dimensions (the default LKJ prior): one block of two."""
    Y = _disengagement()
    spec = irtree.disengagement_tree(binary=True)
    fit = _fit(Y, spec, [irtree.make_node("rasch"), irtree.make_node("2pl")])
    ml = _check_against_grid(fit, np.arange(Y.shape[0]))
    assert ml.blocks == [[0, 1]]
    assert ml.log_lik.shape == (2, 100, Y.shape[0])
    # the row at the posterior means is the table's function at one more point
    mean_row = np.mean([r.chain.mean(axis=0, dtype=np.float64) for r in fit.results], axis=0)
    ref = _grid_reference(fit, mean_row, np.arange(5))
    np.testing.assert_allclose(ml.at_mean[:5], ref, rtol=0, atol=2e-5)


def test_points_are_chosen_and_reported():
    Y = _disengagement()
    spec = irtree.disengagement_tree(binary=True)
    nodes = [irtree.make_node("rasch"), irtree.make_node("rasch")]
    # A fixed correlation: a single draw near 1 would need more points than the
    # largest number tried, and whether a short chain holds one is luck.
    priors = irtree.build_default_priors(spec, nodes)
    priors.set("theta.correlation", FixedCorrelation(0.5))
    fit = _fit(Y, spec, nodes, priors=priors)
    auto, fine = _table(fit), _table(fit, points=31)
    assert auto.points in mg.GH_STEPS and auto.change < mg.TOL
    assert np.isnan(fine.change) and fine.points == 31
    # the chosen number of points reproduces the criteria's sums within the tolerance
    assert mg._table_change(auto.table, fine.table) < 2 * mg.TOL
    # the conditional table (sampled traits) is a different quantity
    from irtree.posterior import _pointwise_log_lik_fast
    chain = np.concatenate([r.chain for r in fit.results]).astype(np.float64)
    cond = _pointwise_log_lik_fast(chain, fit.results[0].param_names, fit.data,
                                   fit.node_models, spec=fit.spec)
    assert cond.mean() > auto.table.mean() + 0.1


def test_independent_dimensions_are_integrated_one_at_a_time():
    Y = _disengagement(seed=1)
    spec = irtree.disengagement_tree(binary=True)
    nodes = [irtree.make_node("logit-rasch"), irtree.make_node("logit-2pl")]
    pri = irtree.build_default_priors(spec, nodes)
    pri.set("theta.correlation", irtree.FixedCorrelation(rho=0.0))
    fit = _fit(Y, spec, nodes, priors=pri)
    ml = _check_against_grid(fit, np.arange(Y.shape[0]))
    assert ml.blocks == [[0], [1]]


def test_fixed_nonzero_correlation_is_read_from_the_prior():
    Y = _disengagement(seed=2)
    spec = irtree.disengagement_tree(binary=True)
    nodes = [irtree.make_node("rasch"), irtree.make_node("rasch")]
    pri = irtree.build_default_priors(spec, nodes)
    pri.set("theta.correlation", irtree.FixedCorrelation(rho=0.4))
    fit = _fit(Y, spec, nodes, priors=pri)
    rd = ChainReader(fit.results[0].param_names, fit.data, nodes, spec=spec, priors=pri)
    S = rd.sigma(fit.results[0].chain[-1].astype(np.float64))
    assert S[0, 1] == pytest.approx(0.4 * np.sqrt(S[0, 0] * S[1, 1]))
    assert _table(fit, points=11).blocks == [[0, 1]]


def test_sigma_is_the_samplers_covariance():
    """ChainReader.sigma at the last draw equals the sampler's final state."""
    from irtree.gibbs_samplers import build_sigma
    Y = _disengagement(seed=3)
    spec = irtree.disengagement_tree(binary=True)
    nodes = [irtree.make_node("rasch"), irtree.make_node("rasch")]
    for prior in (None, irtree.InverseWishartPrior.vague(2)):
        pri = irtree.build_default_priors(spec, nodes)
        if prior is not None:
            pri.set("theta.correlation", prior)
        fit = _fit(Y, spec, nodes, priors=pri, n_iter=200)
        res = fit.results[0]
        rd = ChainReader(res.param_names, fit.data, nodes, spec=spec, priors=pri)
        got = rd.sigma(res.chain[-1].astype(np.float64))
        fp = res.final_params
        want = (np.asarray(fp["corr_matrix"], float) if prior is not None
                else build_sigma(fp["sigma2"], fp["corr_matrix"]))
        np.testing.assert_allclose(got, want, rtol=1e-5)


def test_shared_dimension_and_graded_node():
    """Three nodes on two dimensions, one node with three ordered outcomes."""
    rng = np.random.default_rng(4)
    P, I = 50, 7
    nan = np.nan
    # categories 1..6: node 1 splits {1,2,3} from {4,5,6}; node 2 (three
    # outcomes) orders 1,2,3; node 3 (three outcomes) orders 4,5,6.
    spec = irtree.IRTreeSpec(
        mapping=np.array([[0, 0, nan], [0, 1, nan], [0, 2, nan],
                          [1, nan, 0], [1, nan, 1], [1, nan, 2]], float),
        node_to_latent=(1, 2, 2))
    Y = rng.integers(1, 7, size=(P, I))
    Y[rng.random((P, I)) < 0.05] = 99                       # some missing responses
    nodes = [irtree.make_node("2pl"), irtree.make_node("grm", n_outcomes=3),
             irtree.make_node("grm", n_outcomes=3)]
    fit = _fit(Y, spec, nodes)
    ml = _check_against_grid(fit, np.arange(P))
    assert ml.blocks == [[0, 1]]


def test_missing_person_covariate_is_integrated_out():
    """A missing person covariate value widens the person's trait distribution
    exactly as a second integral over its value does."""
    rng = np.random.default_rng(5)
    Y = _disengagement(P=50, seed=5)
    P, I = Y.shape
    X = rng.normal(size=(P, 2))
    X[:6, 0] = np.nan                                       # missing, used by both nodes
    X[6:9, 1] = np.nan                                      # missing, used by node 2 only
    Q = rng.normal(size=(I, 1))
    Q[0, 0] = np.nan                                        # a missing item covariate
    spec = irtree.disengagement_tree(binary=True)
    nodes = [irtree.make_node("rasch", person_covariates=["x1"]),
             irtree.make_node("2pl", person_covariates=["x1", "x2"], item_covariates=True)]
    pri = irtree.build_default_priors(spec, nodes)
    pri.set("theta.correlation", irtree.FixedCorrelation(rho=0.0))
    fit = _fit(Y, spec, nodes, priors=pri, X=X, Q=Q, X_names=["x1", "x2"], Q_names=["q1"])
    persons = np.arange(12)                                 # 9 with a missing value, 3 without
    ml = _check_against_grid(fit, persons, n=81, half=7.0, atol=1e-4)
    assert ml.n_persons_missing_x == 9
    # x1 is shared by the two dimensions, so it correlates them for those
    # persons only; the others keep one integral per dimension
    integ = mg._Integrator(
        ChainReader(fit.results[0].param_names, fit.data, nodes, spec=spec, priors=pri),
        [r.chain for r in fit.results], mg.MAX_CORR_DIMS)
    by_pattern = {g["pattern"]: g["blocks"] for g in integ.groups}
    assert by_pattern == {(): [[0], [1]], (0,): [[0, 1]], (1,): [[0], [1]]}
    # plugging the sampled values in, as for an observed covariate, is not the same number
    rd = integ.reader
    row = fit.results[0].chain[-1].astype(np.float64)
    plugged = rd.cov_params(row, impute_X=True)["X_working"]
    assert np.all(plugged[:6, 0] != 0.0) and np.all(fit.data.X[:6, 0] == 0.0)


def test_unsupported_cases_raise():
    rng = np.random.default_rng(6)
    Y = _disengagement(P=30, seed=6)
    P, I = Y.shape
    spec = irtree.disengagement_tree(binary=True)

    # a missing person-by-item covariate value
    W = rng.normal(size=(P, I, 1))
    W[0, 0, 0] = np.nan
    nodes = [irtree.make_node("rasch", pi_covariates=True), irtree.make_node("rasch")]
    fit = _fit(Y, spec, nodes, W=W, n_iter=180)
    with pytest.raises(NotImplementedError, match="person-by-item"):
        _table(fit)

    # more correlated dimensions than the grid supports
    fit2 = _fit(Y, spec, [irtree.make_node("rasch"), irtree.make_node("rasch")], n_iter=180)
    with pytest.raises(NotImplementedError, match="correlated dimensions"):
        _table(fit2, max_corr_dims=1)
    con = Constraints(theta_corr=[[1, 2]])
    fit3 = _fit(Y, spec, [irtree.make_node("rasch"), irtree.make_node("rasch")],
                constraints=con, n_iter=180)
    assert _table(fit3, points=7).blocks == [[0, 1]]


def test_parallel_chains_give_the_same_table():
    Y = _disengagement(P=30, seed=7)
    spec = irtree.disengagement_tree(binary=True)
    fit = _fit(Y, spec, [irtree.make_node("rasch"), irtree.make_node("rasch")], n_iter=180)
    one, two = _table(fit, points=7, workers=1), _table(fit, points=7, workers=2)
    np.testing.assert_array_equal(one.log_lik, two.log_lik)
