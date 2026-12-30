"""Posterior predictive checks: the simulator, the statistics, and what they detect.

* The simulator is compared with the test harness's independent simulator
  (tests/_harness.simulate_irtree) at one posterior draw.
* Each statistic is compared with a direct loop over persons and items.
* The checks are run on data whose defect is known because the data are
  simulated: none (the fitted model itself), unequal discriminations, two
  blocks of items at a node fitted with one dimension, a trait that is not
  normal, and a correlation between dimensions fixed at the wrong value.
"""
import warnings

import numpy as np
import pytest
from scipy.special import ndtr

import irtree
from irtree import predictive as pp
from irtree._chain_reader import ChainReader
from tests._harness import simulate_irtree


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _fit(Y, spec=None, kinds=("rasch", "rasch"), n_iter=520, priors=None, seed=2, **data_kw):
    spec = spec or irtree.disengagement_tree(binary=True)
    nodes = [k if not isinstance(k, str) else irtree.make_node(k) for k in kinds]
    data = irtree.expand_data(Y, spec, categories_start=1, **data_kw)
    if priors is not None:
        priors = priors(spec, nodes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return irtree.irtree_fit(data, spec, nodes, priors=priors, n_iter=n_iter,
                                 n_warmup=220, warmup_mode="fixed", n_chains=2, seed=seed,
                                 progress=False)


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def _data(kind="correct", P=400, I=10, seed=0, rapid=1.0):
    """Disengagement-tree responses (1 rapid, 2 incorrect, 3 correct) with one known defect."""
    rng = np.random.default_rng(seed)
    rho = 0.8 if kind == "correlated" else 0.4
    th = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], P)
    if kind == "two_groups":                    # the disengagement trait is not normal
        g = rng.random(P) < 0.3
        th[:, 0] = np.where(g, rng.normal(1.8, 0.4, P), rng.normal(-0.77, 0.4, P))
    b1, b2 = rng.normal(rapid, 0.5, I), rng.normal(0.0, 0.8, I)
    eta2 = th[:, [1]] - b2
    if kind == "two_blocks":                    # items 1-5 and 6-10 each share an extra trait
        extra = rng.normal(0, 1, (P, 2))
        eta2 = 0.75 * th[:, [1]] + 0.9 * extra[:, np.repeat([0, 1], I // 2)] - b2
    if kind == "discriminations":
        eta2 = np.linspace(0.4, 2.0, I) * (th[:, [1]] - b2)
    is_rapid = rng.random((P, I)) < ndtr(th[:, [0]] - b1)
    right = rng.random((P, I)) < ndtr(eta2)
    return np.where(is_rapid, 1, np.where(right, 3, 2)).astype(float)


@pytest.fixture(scope="module")
def correct():
    Y = _data("correct")
    Y[np.random.default_rng(9).random(Y.shape) < 0.04] = np.nan
    return Y, _fit(Y)


# ---------------------------------------------------------------------------
# 1. The simulator
# ---------------------------------------------------------------------------
def test_simulated_data_keep_the_design(correct):
    Y, fit = correct
    sims = _quiet(fit.simulate, 50)
    assert len(sims) == 50 and sims.array.shape == (50,) + Y.shape
    assert sims.categories_start == 1 and fit.data.categories_start == 1
    # the real data, in the layout of a simulated dataset
    np.testing.assert_array_equal(np.nan_to_num(sims.observed, nan=-9), np.nan_to_num(Y, nan=-9))
    for j in (0, 49):
        y = sims[j]
        np.testing.assert_array_equal(np.isnan(y), np.isnan(Y))        # same missing responses
        assert set(np.unique(y[~np.isnan(y)])) <= {1.0, 2.0, 3.0}       # the user's codes
        # a simulated dataset goes back through the data step as it is
        d = irtree.expand_data(y, fit.spec, categories_start=1)
        np.testing.assert_array_equal(d.observed, fit.data.observed)
    assert (sims.array[:, np.isnan(Y)] == sims.missing_code).all()
    # node outcomes: node 2 is reached only when the response is not rapid
    n2 = sims.node(2)
    np.testing.assert_array_equal(np.isnan(n2[0]), np.isnan(Y) | (sims[0] == 1))
    np.testing.assert_array_equal(np.nan_to_num(sims.node(1, observed=True), nan=-1),
                                  np.where(np.isnan(Y), -1, (Y == 1)))
    # long table: one row per dataset and observed response
    df = sims.frame(datasets=[0, 3])
    assert list(df.columns) == ["dataset", "person", "item", "response"]
    assert len(df) == 2 * int((~np.isnan(Y)).sum()) and set(df["dataset"]) == {1, 4}
    # same seed, same datasets; one dataset per draw
    np.testing.assert_array_equal(_quiet(fit.simulate, 50).array, sims.array)
    assert not np.array_equal(_quiet(fit.simulate, 50, seed=7).array, sims.array)
    with pytest.warns(UserWarning, match="one dataset per draw"):
        assert len(fit.simulate(10_000)) == 600


def test_new_traits_are_drawn_not_the_sampled_ones(correct):
    """Changing every sampled trait in the chain leaves the simulated data unchanged."""
    _Y, fit = correct
    import copy
    other = copy.copy(fit)
    names = fit.results[0].param_names
    theta = [j for j, n in enumerate(names) if n.startswith("theta_")]
    other.results = []
    for r in fit.results:
        chain = r.chain.copy()
        chain[:, theta] = 5.0
        other.results.append(type(r)(**{**vars(r), "chain": chain}))
    other._diagnostic_report = fit._diagnostic_report
    np.testing.assert_array_equal(_quiet(pp.simulate, other, 20).array,
                                  _quiet(pp.simulate, fit, 20).array)


def test_simulator_matches_the_harness_simulator():
    """Category frequencies at one draw: irtree.predictive against tests/_harness,
    with a 2PL node, a graded node on a shared dimension, and a covariate."""
    rng = np.random.default_rng(1)
    P, I = 300, 6
    nan = np.nan
    spec = irtree.IRTreeSpec(
        mapping=np.array([[0, 0, nan], [0, 1, nan], [0, 2, nan],
                          [1, nan, 0], [1, nan, 1], [1, nan, 2]], float),
        node_to_latent=(1, 2, 2))
    Y = rng.integers(1, 7, size=(P, I)).astype(float)
    X = rng.normal(size=(P, 1))
    nodes = [irtree.make_node("2pl", person_covariates=["x"]),
             irtree.make_node("grm", n_outcomes=3), irtree.make_node("grm", n_outcomes=3)]
    fit = _fit(Y, spec, nodes, n_iter=300, X=X, X_names=["x"])
    sim = pp._Simulator(fit)
    rd = ChainReader(fit.results[0].param_names, fit.data, nodes, spec=spec, priors=fit.priors)
    row = sim.chains[0][-1].astype(np.float64)
    c, s = 0, sim.S - 1
    got = np.zeros((6, I))
    want = np.zeros((6, I))
    n_rep = 150
    Sigma = rd.sigma(row)
    params = rd.cov_params(row)
    for _ in range(n_rep):
        cat = sim.categories(c, s, rng)
        got += np.stack([(cat == k).mean(axis=0) for k in range(6)])
        th = rng.multivariate_normal(np.zeros(2), Sigma, P)
        node_params = []
        for r in range(3):
            b_r, a_r, _c = rd.node_params(row, r)
            node_params.append({"theta": th[:, rd.node_to_dim[r]], "b": b_r, "a": a_r,
                                "offset": rd.offset(r, params)})
        ref = simulate_irtree(spec, node_params, P, I, rng,
                              node_types=["binary", "grm", "grm"]) - 1
        want += np.stack([(ref == k).mean(axis=0) for k in range(6)])
    # 45,000 responses per item on each side: SE of a difference below 0.004
    np.testing.assert_allclose(got / n_rep, want / n_rep, atol=0.015)


def test_outcome_probabilities_are_the_node_likelihood():
    rng = np.random.default_rng(2)
    P, I = 5, 4
    th, b = rng.normal(size=P), rng.normal(size=I)
    a, c = np.array([0.6, 1.0, 1.4, 0.9]), np.full(I, 0.2)
    thr = np.sort(rng.normal(size=(I, 2)), axis=1)
    cases = [("rasch", b, 2, {}), ("logit-2pl", b, 2, dict(a_r=a)), ("3pl", b, 2, dict(a_r=a, c_r=c)),
             ("grm", thr, 3, {}), ("gpcm", thr, 3, dict(a_r=a))]
    for kind, b_r, M, kw in cases:
        nm = irtree.make_node(kind, **({"n_outcomes": 3} if M == 3 else {}))
        probs = pp._outcome_probs(nm, th, b_r, kw.get("a_r"), kw.get("c_r"), None, P, I)
        np.testing.assert_allclose(probs.sum(axis=0), 1.0, atol=1e-12)
        for m in range(M):
            want = np.exp(nm.log_prob(np.full((P, I), float(m)), th, b_r, **kw))
            np.testing.assert_allclose(probs[m], want, atol=1e-10, err_msg=f"{kind}, outcome {m}")
    # a mixed node: items 1 and 3 have two outcomes, items 2 and 4 three
    mixed = irtree.GRMNode(pseudo_item_outcomes=np.array([2, 3, 2, 3]))
    from irtree.node_models import NodeBParams
    bm = NodeBParams(b_binary=b[[0, 2]], b_poly=thr[[1, 3]], bin_idx=mixed.bin_idx,
                     poly_idx=mixed.poly_idx, M_poly=mixed.M_poly)
    probs = pp._outcome_probs(mixed, th, bm, None, None, None, P, I)
    np.testing.assert_allclose(probs.sum(axis=0), 1.0, atol=1e-12)
    assert (probs[2][:, [0, 2]] == 0).all() and (probs[2][:, [1, 3]] > 0).all()


def test_missing_covariate_values_are_drawn_from_their_prior():
    rng = np.random.default_rng(3)
    Y = _data("correct", P=120, I=6, seed=3)
    P, I = Y.shape
    X = rng.normal(size=(P, 1))
    X[:10, 0] = np.nan
    Q = rng.normal(size=(I, 1))
    Q[0, 0] = np.nan
    W = rng.normal(size=(P, I, 1))
    W[5, 2, 0] = np.nan
    nodes = [irtree.make_node("rasch", person_covariates=True, pi_covariates=True),
             irtree.make_node("rasch", item_covariates=True)]
    fit = _fit(Y, kinds=nodes, n_iter=300, X=X, Q=Q, W=W)
    sim = pp._Simulator(fit)
    seen = []
    orig = sim.reader.offset

    def spy(r, params):
        seen.append(params["X_working"][:10, 0].copy())
        return orig(r, params)

    sim.reader.offset = spy
    for s in (0, 1):
        sim.categories(0, s, np.random.default_rng(s))
    drawn = np.concatenate(seen[::2])                          # node 1 of each dataset
    assert np.all(drawn != 0.0) and len(np.unique(np.round(drawn, 8))) == 20
    assert abs(drawn.mean()) < 1.0 and 0.4 < drawn.std() < 1.8  # N(0, 1), 20 draws
    assert _quiet(fit.ppmc, 20, statistics=["category_counts"]).n == 20


# ---------------------------------------------------------------------------
# 2. The statistics, against direct loops
# ---------------------------------------------------------------------------
def _random_node(P=60, I=7, seed=4):
    rng = np.random.default_rng(seed)
    reach = rng.random((P, I)) < 0.8
    reach[:3] = False                                          # persons who never reach the node
    y1 = (rng.random((P, I)) < rng.uniform(0.3, 0.7, I)) & reach
    return y1.astype(float), (reach & ~y1).astype(float), reach.astype(float)


def test_odds_ratio_and_mantel_haenszel_against_loops():
    y1, y0, reach = _random_node()
    P, I = y1.shape
    bins, min_items = 4, 2
    iu = np.triu_indices(I, 1)
    got_or = pp._odds_ratio(y1, y0, y1, y0)[iu]
    got_mh = pp._mantel_haenszel(y1, reach, iu, bins, min_items)
    for e, (i, j) in enumerate(zip(*iu, strict=True)):
        n = np.zeros((2, 2))
        strata = np.zeros((bins, 2, 2))
        for p in range(P):
            if not (reach[p, i] and reach[p, j]):
                continue
            a, b = int(y1[p, i]), int(y1[p, j])
            n[a, b] += 1
            others = [k for k in range(I) if k not in (i, j) and reach[p, k]]
            if len(others) < min_items:
                continue
            share = sum(y1[p, k] for k in others) / len(others)
            strata[min(int(share * bins), bins - 1), a, b] += 1
        want = (n[1, 1] + 0.5) * (n[0, 0] + 0.5) / ((n[1, 0] + 0.5) * (n[0, 1] + 0.5))
        assert got_or[e] == pytest.approx(want)
        tot = strata.sum(axis=(1, 2))
        ok = tot > 0
        num = (strata[ok, 1, 1] * strata[ok, 0, 0] / tot[ok]).sum()
        den = (strata[ok, 1, 0] * strata[ok, 0, 1] / tot[ok]).sum()
        if den > 0:
            assert got_mh[e] == pytest.approx(num / den)
        else:
            assert np.isnan(got_mh[e])
    # the documented example: no dependence within groups, 4.5 when groups are mixed
    low, high = [(1, 1)] * 4 + [(1, 0)] * 16 + [(0, 1)] * 16 + [(0, 0)] * 64, \
                [(1, 1)] * 64 + [(1, 0)] * 16 + [(0, 1)] * 16 + [(0, 0)] * 4
    pair = np.array(low + high, float)
    rest = np.vstack([np.zeros((100, 6)), np.ones((100, 6))])       # rest score 0 or 1
    ya = np.hstack([pair, rest])
    r = np.ones_like(ya)
    assert pp._odds_ratio(ya, r - ya, ya, r - ya)[0, 1] == pytest.approx(
        68.5 * 68.5 / (32.5 * 32.5))
    assert pp._mantel_haenszel(ya, r, (np.array([0]), np.array([1])), 5, 5)[0] == pytest.approx(1.0)


def test_biserial_and_category_counts_against_loops():
    from scipy.stats import norm
    y1, _y0, reach = _random_node(seed=5)
    P, I = y1.shape
    got = pp._biserial(y1, reach, min_items=3)
    for i in range(I):
        ys, rest = [], []
        for p in range(P):
            others = [k for k in range(I) if k != i and reach[p, k]]
            if reach[p, i] and len(others) >= 3:
                ys.append(y1[p, i])
                rest.append(sum(y1[p, k] for k in others) / len(others))
        ys, rest = np.array(ys), np.array(rest)
        p1 = ys.mean()
        r_pb = np.corrcoef(ys, rest)[0, 1]
        assert got[i] == pytest.approx(r_pb * np.sqrt(p1 * (1 - p1)) / norm.pdf(norm.ppf(p1)))
    cat = np.array([[0, 0, 2, -1], [1, 1, 1, 1], [2, 0, -1, -1]])
    counts = pp._category_counts(cat, 3)
    # category 0 is used 2, 0 and 1 times by the three persons
    np.testing.assert_array_equal(counts[0], [1, 1, 1, 0, 0])
    np.testing.assert_array_equal(counts[1], [2, 0, 0, 0, 1])
    np.testing.assert_array_equal(counts[2], [1, 2, 0, 0, 0])


def test_difference_and_sd_of_the_replicated_values():
    reps = np.array([[0.0, 1.0, 1.0, 2.0, 5.0], [1.0, 2.0, 1.0, 2.0, 5.0],
                     [2.0, 3.0, 1.0, 2.0, np.nan], [3.0, np.nan, 1.0, 2.0, np.nan],
                     [4.0, np.nan, 1.0, 2.0, np.nan]])
    st = pp._Stat("x", {"element": np.arange(5)}, np.array([0.5, 2.0, np.nan, 2.0, 5.0]), reps)
    mean, sd = st.moments()
    np.testing.assert_allclose(mean, [2.0, 2.0, np.nan, 2.0, np.nan])   # last: too few values
    np.testing.assert_allclose(sd, [np.std([0, 1, 2, 3, 4], ddof=1), 1.0, np.nan, 0.0, np.nan])
    np.testing.assert_allclose(st.in_sd(), [1.5 / sd[0], 0.0, np.nan, 0.0, np.nan])
    st.observed = np.array([0.5, 2.0, 1.0, 3.0, 5.0])                   # never reproduced
    assert st.in_sd()[3] == -np.inf


# ---------------------------------------------------------------------------
# 3. What the checks detect
# ---------------------------------------------------------------------------
def _in_sd(table):
    """Replicated mean minus observed value, in SDs of the replicated values."""
    return table["difference"] / table["rep_sd"]


def test_correct_model_shows_no_pattern(correct):
    _Y, fit = correct
    chk = _quiet(fit.ppmc, 300, progress=False)
    assert chk.names == list(pp.STATISTICS) and chk.n == 300 and chk.not_checked == []
    for name in ("biserial", "odds_ratio", "mantel_haenszel", "odds_ratio_between"):
        z = _in_sd(chk.table(name)).dropna()
        assert (z.abs() > 3).sum() <= max(1, 0.05 * len(z)), name    # at most a stray one
    assert (_in_sd(chk.table("biserial_sd")).abs() < 2).all()
    assert (_in_sd(chk.table("category_counts_chisq")).abs() < 2.5).all()


def test_unequal_discriminations_show_in_the_spread_of_biserials():
    fit = _fit(_data("discriminations", seed=11))
    chk = _quiet(fit.ppmc, 300, statistics=["biserial", "biserial_sd"], progress=False)
    sd = chk.table("biserial_sd").set_index("node")
    assert _in_sd(sd)[2] < -3 and sd.loc[2, "observed"] > sd.loc[2, "rep_hi"]
    assert abs(_in_sd(sd)[1]) < 2                               # the other node is fine
    # the low-discrimination items sit below the model, the high ones above
    bis = chk.table("biserial", node=2)
    assert _in_sd(bis).iloc[0] > 1.6 and _in_sd(bis).iloc[-1] < -1.6


def test_two_blocks_of_items_show_in_mantel_haenszel():
    fit = _fit(_data("two_blocks", seed=12))
    chk = _quiet(fit.ppmc, 300, statistics=["odds_ratio", "mantel_haenszel"], progress=False)
    mh = chk.table("mantel_haenszel", node=2)
    same = (mh["item_a"] <= 5) == (mh["item_b"] <= 5)
    # pairs within a block go together more than the model allows, pairs across less
    assert (_in_sd(mh)[same] < -1.6).mean() > 0.6
    assert (_in_sd(mh)[~same] > 1.6).mean() > 0.5
    odds = _in_sd(chk.table("odds_ratio", node=2))
    assert (_in_sd(mh)[same] < -1.6).mean() >= (odds[same.to_numpy()] < -1.6).mean() - 0.05
    text = chk.summary()
    assert "items most often in pairs" in text and "mostly above" in text


def test_a_trait_that_is_not_normal_shows_in_the_category_counts():
    fit = _fit(_data("two_groups", seed=13))
    chk = _quiet(fit.ppmc, 300, statistics=["category_counts", "category_counts_chisq"],
                 progress=False)
    chi = chk.table("category_counts_chisq").set_index("category")
    assert _in_sd(chi)["rapid"] < -3
    counts = chk.table("category_counts")
    assert set(counts.columns) >= {"category", "times_used", "observed", "difference"}
    assert counts.groupby("category")["observed"].sum().eq(400).all()   # every person counted once


def test_a_wrong_correlation_shows_between_nodes():
    def independent(spec, nodes):
        pri = irtree.build_default_priors(spec, nodes)
        pri.set("theta.correlation", irtree.FixedCorrelation(rho=0.0))
        return pri

    fit = _fit(_data("correlated", seed=14), priors=independent)
    chk = _quiet(fit.ppmc, 300, statistics=["odds_ratio_between", "odds_ratio"], progress=False)
    between = chk.table("odds_ratio_between")
    assert len(between) == 10 * 9 and (between["item_a"] != between["item_b"]).all()
    assert (_in_sd(between) < -1.6).mean() > 0.5                 # observed above the model
    within = _in_sd(chk.table("odds_ratio"))
    assert (within.abs() > 1.6).mean() < 0.3     # each node is fine by itself


# ---------------------------------------------------------------------------
# 4. Interface
# ---------------------------------------------------------------------------
def test_custom_statistics_and_given_simulations(correct):
    Y, fit = correct
    sims = _quiet(fit.simulate, 40)

    def rapid_share(y):
        return np.nanmean(y == 1)

    chk = _quiet(fit.ppmc, sims=sims, statistics=[],
                 statistic={"rapid_share": rapid_share,
                            "rapid_by_person_sd": lambda y: np.nanmean(y == 1, axis=1).std()})
    assert chk.names == ["rapid_share", "rapid_by_person_sd"] and chk.n == 40
    t = chk.table("rapid_share")
    assert t["observed"].iloc[0] == pytest.approx(np.nanmean(Y == 1))
    reps = np.array([np.nanmean(sims[j] == 1) for j in range(40)])
    assert t["rep_mean"].iloc[0] == pytest.approx(reps.mean())
    assert t["rep_sd"].iloc[0] == pytest.approx(reps.std(ddof=1))
    assert t["difference"].iloc[0] == pytest.approx(reps.mean() - np.nanmean(Y == 1))
    observed, replicated = chk.replicated("rapid_share")
    np.testing.assert_allclose(observed, [np.nanmean(Y == 1)])
    np.testing.assert_allclose(replicated[:, 0], reps)
    assert _quiet(fit.ppmc, 20, statistics=[], statistic=rapid_share).names == ["rapid_share"]

    with pytest.raises(ValueError, match="same number"):
        _quiet(fit.ppmc, sims=sims, statistics=[],
               statistic=lambda y: np.arange(int(np.nansum(y == 1)) % 5 + 1.0))
    with pytest.raises(ValueError, match="unknown statistics"):
        fit.ppmc(statistics=["outfit"])
    with pytest.raises(ValueError, match="nothing to compute"):
        fit.ppmc(statistics=[])
    with pytest.raises(KeyError, match="no statistic named"):
        chk.table("odds_ratio")


def test_nodes_with_more_than_two_outcomes_are_simulated_but_not_checked():
    rng = np.random.default_rng(6)
    nan = np.nan
    spec = irtree.IRTreeSpec(mapping=np.array([[1, nan], [0, 0], [0, 1], [0, 2]], float))
    Y = rng.integers(1, 5, size=(150, 6)).astype(float)
    fit = _fit(Y, spec, ("rasch", irtree.make_node("grm", n_outcomes=3)), n_iter=300)
    chk = _quiet(fit.ppmc, 30)
    assert len(chk.not_checked) == 1 and "Node(s) 2" in chk.not_checked[0]
    assert "odds_ratio_between" not in chk.names               # needs two two-outcome nodes
    assert set(chk.table("odds_ratio")["node"]) == {1}
    assert len(chk.table("category_counts")) == 4 * 7          # every category is covered
    assert "more than two outcomes" in chk.summary()


def test_tables_summary_and_plots(correct):
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt
    _Y, fit = correct
    chk = _quiet(fit.ppmc, 60, statistic=lambda y: np.nanmean(y == 3, axis=0), progress=False)
    t = chk.table("mantel_haenszel", node=2)
    assert list(t.columns) == ["node", "item_a", "item_b", "observed", "rep_mean",
                               "rep_sd", "difference", "rep_lo", "rep_hi"]
    assert len(t) == 45 and (t["node"] == 2).all() and "not a test" in t.attrs["note"]
    assert len(chk.table("odds_ratio_between", node=1)) == 90
    from irtree.model_comparison import observed_categories
    v = pp._node_views(observed_categories(fit.data, fit.spec), np.asarray(fit.spec.mapping), 0)
    ratio = pp._odds_ratio(v[0], v[1], v[0], v[1])[np.triu_indices(10, 1)]
    np.testing.assert_allclose(chk.table("odds_ratio", node=1)["observed"], np.log(ratio))
    assert len(chk.table("biserial")) == 20
    with pytest.raises(ValueError, match="no node"):
        chk.table("category_counts", node=1)
    text = str(chk)
    assert "1,000" not in text and "60 replicated datasets" in text
    assert "biserial_sd, node 1" in text and "not a test" in text
    assert "pass" not in text.lower() and "fail" not in text.lower()
    for name in chk.names:
        fig = chk.plot(name)
        assert fig.axes, name
        plt.close(fig)
    plt.close(chk.plot("biserial", node=2))
    with pytest.raises(ValueError, match="no element at node"):
        chk.plot("biserial", node=3)
