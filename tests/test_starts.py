"""Starting values of the chains after the first (irtree.starts)."""
import warnings

import numpy as np
import pytest

import irtree
from irtree import data_prep as dp
from irtree import mcmc_sampler as ms
from irtree.constraints import NO_CONSTRAINTS, Constraints
from irtree.starts import spread_starts

pytestmark = pytest.mark.fast

BINARY = irtree.IRTreeSpec(mapping=np.array([[1, np.nan], [0, 0], [0, 1]]))
GRADED = irtree.IRTreeSpec(mapping=np.array([[1, np.nan], [0, 0], [0, 1], [0, 2]]))
P, I = 80, 12


def _data(spec, K, missing=False):
    rng = np.random.default_rng(0)
    X = rng.normal(50.0, 10.0, (P, 1))              # far from centered, on its own unit
    if missing:
        X[:5] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return irtree.expand_data(rng.integers(0, K, (P, I)), spec, categories_start=0,
                                  X=X, X_names=["x"], Q=rng.normal(3, 1, (I, 1)), Q_names=["q"])


def _starts(spec, nodes, seed=None, constraints=None, K=3, missing=False, **prior):
    """(starting values of chain 1, spread ones or None, data, priors)."""
    data = _data(spec, K, missing)
    priors = irtree.build_default_priors(spec, nodes)
    for name, pr in prior.items():
        priors.set(name.replace("__", "."), pr, force=True)
    con = constraints or NO_CONSTRAINTS
    ci = dp.resolve_covariate_indices(nodes, data, spec=spec, constraints=constraints)
    params = ms._init_params(data, nodes, priors, True, np.random.default_rng(1), spec=spec,
                             constraints=constraints, cov_index=ci)
    if seed is not None:
        spread_starts(params, data, nodes, priors, con, spec.dim_to_nodes, ci,
                      np.random.default_rng(seed))
    return params, data


N = irtree.node


def test_every_estimated_shared_parameter_differs_and_fixed_ones_do_not():
    nodes = [N("rasch", person_cov=["x"]), N("2pl", item_cov=["q"])]
    a, _ = _starts(BINARY, nodes)
    b, _ = _starts(BINARY, nodes, seed=1)
    c, _ = _starts(BINARY, nodes, seed=2)
    for key in ("theta", "b", "beta", "kappa"):
        for g in range(len(a[key])):
            assert not np.allclose(a[key][g], b[key][g])
            assert not np.allclose(b[key][g], c[key][g])
    assert a["sigma2"][0] != b["sigma2"][0]                     # Rasch: estimated
    assert a["sigma2"][1] == b["sigma2"][1] == 1.0              # 2PL: fixed at 1
    assert a["corr_matrix"][0, 1] == 0.0 != b["corr_matrix"][0, 1]
    assert not np.allclose(a["a"][1], b["a"][1]) and np.all(b["a"][1] > 0)
    assert b["b.mean"][0]["b"] == pytest.approx(np.mean(b["b"][0]))


def test_uncentered_covariate_does_not_move_the_level_of_the_node():
    nodes = [N("rasch", person_cov=["x"]), N("rasch", item_cov=["q"])]
    base, data = _starts(BINARY, nodes)
    level0 = [-np.mean(b) for b in base["b"]]
    for seed in range(20):
        s, _ = _starts(BINARY, nodes, seed=seed)
        lev = [np.mean(data.X @ s["beta"][0]) - np.mean(s["b"][0]),
               np.mean(data.Q @ s["kappa"][0]) - np.mean(s["b"][1])]
        assert np.all(np.abs(np.subtract(lev, level0)) < 2.5)   # 5 SD of the shift
        assert abs(s["beta"][0][0]) < 2.5 / np.std(data.X)      # per unit of x


def test_thresholds_stay_ordered_and_correlations_positive_definite():
    nodes = [N("rasch"), N("grm", n_outcomes=3, discrimination=True)]
    for seed in range(20):
        s, _ = _starts(GRADED, nodes, seed=seed, K=4)
        assert np.all(np.diff(s["b"][1], axis=1) > 0)
        assert np.linalg.eigvalsh(s["corr_matrix"])[0] > 0


def test_bounds_and_fixed_values_are_respected():
    nodes = [N("2pl"), N("2pl")]
    kw = dict(a=irtree.TruncNormalPrior(1.0, 0.5, lower=0.9, upper=1.1),
              b=irtree.NormalPrior(0.0, 4.0),
              theta__correlation=irtree.LKJPrior(1.0, lower=0.6, upper=0.9))
    for seed in range(20):
        s, _ = _starts(BINARY, nodes, seed=seed, **kw)
        assert all(np.all((a > 0.9) & (a < 1.1)) for a in s["a"])
        assert 0.6 < s["corr_matrix"][0, 1] < 0.9
        assert s["b.mean"][0]["b"] == 0.0 and s["b.variance"] == [{"b": 4.0}, {"b": 4.0}]
    s, _ = _starts(BINARY, nodes, seed=1, theta__correlation=irtree.FixedCorrelation(rho=0.3))
    assert s["corr_matrix"][0, 1] == pytest.approx(0.3)


@pytest.mark.parametrize("cls", [irtree.GRMNode, irtree.GPCMNode])
def test_each_estimated_location_variance_of_a_mixed_node_is_moved(cls):
    spec = irtree.IRTreeSpec(mapping=np.array([[0.0], [1.0], [2.0]]))
    nodes = [cls(pseudo_item_outcomes=[2] * 6 + [3] * 6)]
    s, data = _starts(spec, nodes, seed=1)
    v = s["b.variance"][0]
    assert set(v) == {"b.binary", "b.poly"} and 1.0 not in v.values()
    assert v["b.binary"] != v["b.poly"]                         # one draw each
    s, _ = _starts(spec, nodes, seed=1, b__binary=irtree.NormalPrior(0.0, 4.0))
    assert s["b.variance"][0]["b.binary"] == 4.0 and s["b.variance"][0]["b.poly"] != 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = irtree.run_chain(data, nodes, irtree.build_default_priors(spec, nodes), spec=spec,
                               n_iter=30, n_warmup=10, warmup_mode="fixed", seed=1,
                               spread_starts=True, progress=False)
    assert np.isfinite(res.chain).all()


def test_common_discrimination_stays_common_and_asymptotes_are_probabilities():
    s, _ = _starts(BINARY, [N("2pl", common_discrimination=True), N("3pl")], seed=1)
    assert np.ptp(s["a"][0]) == 0 and s["a"][0][0] != 1.0
    assert np.ptp(s["c"][1]) > 0 and np.all((s["c"][1] > 0) & (s["c"][1] < 1))


def test_only_missing_covariate_values_are_drawn():
    nodes = [N("rasch", person_cov=["x"]), N("rasch")]
    s, data = _starts(BINARY, nodes, seed=1, missing=True)
    obs = data.X_feature_observed
    np.testing.assert_array_equal(s["X_working"][obs], data.X[obs])
    assert np.all(s["X_working"][~obs] != 0.0)


@pytest.mark.parametrize("prior", [None, irtree.InverseWishartPrior()])
@pytest.mark.parametrize("kind", ["theta", "b", "a"])
def test_correlated_groups_run_from_spread_starts(kind, prior):
    nodes = [N("2pl"), N("2pl")] if kind == "a" else [N("rasch"), N("rasch")]
    con = None if kind == "theta" else Constraints(**{f"{kind}_corr": [[1, 2]]})
    priors = irtree.build_default_priors(BINARY, nodes)
    if prior is not None:
        priors.set(f"{kind}.correlation", prior, force=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = irtree.run_chain(_data(BINARY, 3), nodes, priors, n_iter=30, n_warmup=10,
                               warmup_mode="fixed", seed=1, spec=BINARY, constraints=con,
                               spread_starts=True, progress=False)
    assert np.isfinite(res.chain).all()


def _fit(chains, starts):
    data = _data(BINARY, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return irtree.irtree_fit(data, BINARY, [N("rasch"), N("2pl")], n_iter=6, n_warmup=1,
                                 warmup_mode="fixed", n_chains=chains, seed=3, starts=starts,
                                 progress=False)


def test_first_chain_is_unchanged_and_the_option_is_checked():
    one, same, spread = _fit(1, "spread"), _fit(2, "same"), _fit(2, "spread")
    np.testing.assert_array_equal(one.results[0].chain, spread.results[0].chain)
    np.testing.assert_array_equal(same.results[0].chain, spread.results[0].chain)
    assert not np.allclose(same.results[1].chain, spread.results[1].chain)
    with pytest.raises(ValueError, match="starts must be"):
        _fit(2, "random")
