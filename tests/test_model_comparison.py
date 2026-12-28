"""LOO, WAIC, DIC, stacking and compare(), each against a known answer.

Three kinds of reference:

* ArviZ 1.4.0 (values stored below): Pareto smoothing, k, the relative
  efficiency of the draws, and stacking weights, on tables built from a seed;
* a normal model in which the exact leave-one-out density, the exact DIC
  penalty and the true Monte Carlo error are known in closed form or by
  replication;
* generalized Pareto samples with a known shape.

The earlier versions of loo() and waic() were tested only for being finite,
and gave wrong numbers; nothing here checks finiteness alone.
"""
import warnings

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import multivariate_normal

import irtree
from irtree import model_comparison as mc
from irtree.marginal import MarginalLogLik, _lse


def _ml(ll, at_mean=None):
    ll = np.asarray(ll, float)
    return MarginalLogLik(log_lik=ll, points=0, change=float("nan"),
                          at_mean=ll.mean(axis=(0, 1)) if at_mean is None else at_mean)


# ===========================================================================
# 1. Against ArviZ
# ===========================================================================
def _ar_table(seed=7, C=2, S=400, P=6):
    """Autocorrelated columns whose importance ratios go from light to heavy tails."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(C, S, P))
    for t in range(1, S):
        z[:, t] = 0.5 * z[:, t - 1] + np.sqrt(0.75) * z[:, t]
    return -4.0 + z * np.linspace(0.3, 2.4, P)


# arviz_stats.base.array_stats.psislw(table, r_eff=0.6), ArviZ 1.4.0
_AZ_K = [-0.027254159474, 0.282074078549, 0.484793716942,
         0.535771633762, 0.630369493653, 0.731068926587]
_AZ_ELPD_I = [-4.038758605937, -4.321181505354, -4.641290801747,
              -5.572990309063, -5.705178612923, -6.4512892456]
_AZ_MAX_LW = [-5.900975551547, -4.51626460318, -3.786474468494,
              -3.397034267687, -2.540624003333, -2.30877430463]
# array_stats.ess(exp(table), method="mean", relative=True) per column
_AZ_R_EFF = [0.360684746846, 0.454569780668, 0.510545985337,
             0.54999947388, 0.494202313104, 0.617996449621]


def test_psis_matches_arviz():
    ll = _ar_table().reshape(-1, 6)
    lw, k = mc.psis(-ll, 0.6)
    np.testing.assert_allclose(k, _AZ_K, atol=1e-9)
    np.testing.assert_allclose(_lse(lw + ll, 0), _AZ_ELPD_I, atol=1e-9)
    np.testing.assert_allclose(lw.max(axis=0), _AZ_MAX_LW, atol=1e-9)
    np.testing.assert_allclose(np.exp(lw).sum(axis=0), 1.0, atol=1e-12)


def test_relative_efficiency_matches_arviz_and_loo_is_built_from_the_parts():
    ll3 = _ar_table()
    res = mc.loo(_ml(ll3))
    np.testing.assert_allclose(res.r_eff, _AZ_R_EFF, rtol=1e-9)
    ll = ll3.reshape(-1, 6)
    lw, k = mc.psis(-ll, res.r_eff)
    np.testing.assert_allclose(res.pointwise, _lse(lw + ll, 0), atol=1e-12)
    np.testing.assert_allclose(res.k, k)
    assert res.elpd_loo == pytest.approx(res.pointwise.sum())
    assert res.se == pytest.approx(np.sqrt(6 * np.var(res.pointwise, ddof=1)))
    assert res.k_threshold == pytest.approx(min(1 - 1 / np.log10(800), 0.7))
    assert res.n_high_k == int(np.sum(res.k > res.k_threshold)) >= 1
    assert res.looic == pytest.approx(-2 * res.elpd_loo)


def _iid_table(seed, C=2, S=400, P=30, shift=0.0):
    rng = np.random.default_rng(seed)
    return -4.0 + shift * np.sin(np.arange(P)) + rng.normal(size=(C, S, P)) * np.linspace(0.3, 1.2, P)


def test_loo_and_stacking_match_arviz():
    """az.loo(reff=1.0) and az.compare(method='stacking') on three tables."""
    tabs = {"a": _iid_table(1), "b": _iid_table(2, shift=0.4), "c": _iid_table(3, shift=-0.3)}
    az_elpd = {"a": -129.53132038595447, "b": -128.87132044379612, "c": -129.68833688410425}
    az_se = {"a": 1.1396888441569746, "b": 1.9741736133297232, "c": 1.6243782796159156}
    az_p = {"a": 18.690039117744444, "b": 18.915093715735804, "c": 18.723919419703634}
    pw = {}
    for n, ll3 in tabs.items():
        ll = ll3.reshape(-1, ll3.shape[2])
        lw, _k = mc.psis(-ll, 1.0)
        pw[n] = _lse(lw + ll, 0)
        assert pw[n].sum() == pytest.approx(az_elpd[n], abs=1e-9)
        assert np.sqrt(30 * np.var(pw[n], ddof=1)) == pytest.approx(az_se[n], abs=1e-9)
        assert (_lse(ll, 0) - np.log(800)).sum() - pw[n].sum() == pytest.approx(az_p[n], abs=1e-9)
    w = mc.stacking_weights(np.column_stack([pw[n] for n in "abc"]))
    np.testing.assert_allclose(w, [0.0, 0.62, 0.38], atol=0.005)      # ArviZ: a 0.00, b 0.62, c 0.38
    # ArviZ's paired differences from the best model (b): a -0.66 (dse 1.6), c -0.82 (dse 2.7)
    for n, diff, dse in (("a", -0.66, 1.6), ("c", -0.82, 2.7)):
        d = pw[n] - pw["b"]
        assert d.sum() == pytest.approx(diff, abs=0.005)
        assert np.sqrt(30 * np.var(d, ddof=1)) == pytest.approx(dse, abs=0.05)


# ===========================================================================
# 2. The Pareto shape
# ===========================================================================
@pytest.mark.parametrize("k_true", [0.2, 0.7, 1.2])
def test_k_estimate_recovers_the_shape(k_true):
    """The old estimate could not exceed 0.5, so the warning at 0.7 never fired."""
    rng = np.random.default_rng(0)
    ks = []
    for _ in range(40):
        x = np.sort(((1 - rng.random(600)) ** (-k_true) - 1) / k_true)
        ks.append(mc._gpd_fit(x)[0])
    assert np.mean(ks) == pytest.approx(k_true, abs=0.06)


# ===========================================================================
# 3. A model with exact answers
# ===========================================================================
class _NormalModel:
    """y_p = mu + theta_p + e_p in R^J, theta_p ~ N(0, s2), e ~ N(0, I), mu ~ N(0, 100).

    Marginally over the trait, y_p ~ N(mu 1, V) with V = s2 11' + I.  The
    posterior of mu, and the posterior without person p, are normal in closed
    form, so the leave-one-out predictive density is exact.
    """

    def __init__(self, P=40, J=6, s2=1.5, seed=0):
        rng = np.random.default_rng(seed)
        self.P, self.J, self.s2 = P, J, s2
        self.V = s2 * np.ones((J, J)) + np.eye(J)
        self.y = 0.4 + rng.normal(0, np.sqrt(s2), (P, 1)) + rng.normal(size=(P, J))
        Vi = np.linalg.inv(self.V)
        self.c = float(np.ones(J) @ Vi @ np.ones(J))            # information on mu per person
        self.t = self.y @ Vi @ np.ones(J)                       # each person's 1'V^{-1}y
        self.prec0 = 1.0 / 100.0

    def posterior(self, leave_out=None):
        n = self.P - (leave_out is not None)
        tot = self.t.sum() - (0.0 if leave_out is None else self.t[leave_out])
        v = 1.0 / (self.prec0 + n * self.c)
        return v * tot, v

    def exact_loo(self):
        out = np.empty(self.P)
        for p in range(self.P):
            m, v = self.posterior(leave_out=p)
            out[p] = multivariate_normal(m * np.ones(self.J),
                                         self.V + v * np.ones((self.J, self.J))).logpdf(self.y[p])
        return out

    def table(self, rng, C=4, S=1000):
        """Marginal table [C, S, P] from independent posterior draws of mu."""
        m, v = self.posterior()
        mu = rng.normal(m, np.sqrt(v), size=(C, S))
        dev = self.y[None, None] - mu[:, :, None, None]                      # [C, S, P, J]
        quad = np.einsum("cspj,jk,cspk->csp", dev, np.linalg.inv(self.V), dev)
        return -0.5 * (quad + self.J * np.log(2 * np.pi) + np.linalg.slogdet(self.V)[1]), mu

    def loglik_at(self, mu):
        return multivariate_normal(mu * np.ones(self.J), self.V).logpdf(self.y)

    def conditional_table(self, rng, mu):
        """The table given a trait sampled for each person (what irtree used before)."""
        prec = self.J + 1.0 / self.s2
        mean = (self.y.sum(axis=1)[None, None] - self.J * mu[:, :, None]) / prec
        theta = mean + rng.normal(size=mean.shape) / np.sqrt(prec)
        dev = self.y[None, None] - mu[:, :, None, None] - theta[..., None]
        return -0.5 * (dev ** 2).sum(axis=3) - 0.5 * self.J * np.log(2 * np.pi)


def test_loo_waic_dic_recover_the_exact_values():
    mod = _NormalModel()
    exact = mod.exact_loo()
    ll, _mu = mod.table(np.random.default_rng(1))
    res = mc.loo(_ml(ll))
    assert res.n_high_k == 0 and res.k.max() < 0.5
    assert res.mcse < 0.05
    assert abs(res.elpd_loo - exact.sum()) < 4 * res.mcse + 1e-3
    np.testing.assert_allclose(res.pointwise, exact, atol=0.02)
    m, v = mod.posterior()
    exact_lppd = multivariate_normal(m * np.ones(mod.J),
                                     mod.V + v * np.ones((mod.J, mod.J))).logpdf(mod.y).sum()
    assert res.p_loo == pytest.approx(exact_lppd - exact.sum(), abs=0.02)
    assert 0.3 < res.p_loo < 2.0                                # one shared parameter, not 40

    w = mc.waic(_ml(ll))
    assert abs(w.elpd_waic - exact.sum()) < 0.1                 # WAIC approximates LOO
    assert w.n_high_var == 0 and w.waic == pytest.approx(-2 * w.elpd_waic)
    assert w.p_waic == pytest.approx(np.var(ll.reshape(-1, mod.P), axis=0, ddof=1).sum())

    # DIC: D(mu) is quadratic, so p_d = P c v exactly in expectation
    d = mc.dic(_ml(ll, at_mean=mod.loglik_at(m)))
    assert d.p_d == pytest.approx(mod.P * mod.c * v, abs=3 * d.mcse / 2 + 1e-3)
    assert d.deviance_at_mean == pytest.approx(-2 * mod.loglik_at(m).sum())
    assert d.dic == pytest.approx(d.deviance_at_mean + 2 * d.p_d)
    assert "marginal" in d.note and "Merkle" in d.note and "Spiegelhalter" in d.note


def test_the_conditional_table_fails_and_k_says_so():
    """Leaving a person out with the likelihood given the person's sampled
    trait is what irtree did.  The estimate is far too optimistic, and the
    Pareto k now reports it."""
    mod = _NormalModel()
    exact = mod.exact_loo().sum()
    rng = np.random.default_rng(2)
    ll, mu = mod.table(rng)
    cond = mc.loo(_ml(mod.conditional_table(rng, mu)))
    assert cond.elpd_loo > exact + 10                           # optimistic by far
    assert cond.n_high_k > 0.5 * mod.P                          # and flagged
    assert mc.loo(_ml(ll)).n_high_k == 0


def test_monte_carlo_error_is_calibrated():
    """Across independent runs, LOO and WAIC vary by about their reported mcse."""
    mod = _NormalModel(P=25)
    rng = np.random.default_rng(3)
    loo_v, loo_m, waic_v, waic_m, dic_v, dic_m = [], [], [], [], [], []
    m, _v = mod.posterior()
    for _ in range(120):
        ll, _mu = mod.table(rng, C=2, S=250)
        a, b = mc.loo(_ml(ll)), mc.waic(_ml(ll))
        d = mc.dic(_ml(ll, at_mean=mod.loglik_at(m)))
        loo_v.append(a.elpd_loo)
        loo_m.append(a.mcse)
        waic_v.append(b.elpd_waic)
        waic_m.append(b.mcse)
        dic_v.append(d.dic)
        dic_m.append(d.mcse)
    for values, mcse in ((loo_v, loo_m), (waic_v, waic_m), (dic_v, dic_m)):
        assert np.std(values, ddof=1) / np.mean(mcse) == pytest.approx(1.0, abs=0.3)


# ===========================================================================
# 4. Stacking
# ===========================================================================
def test_stacking_weights_limits():
    rng = np.random.default_rng(4)
    base = rng.normal(-5, 1, 60)
    np.testing.assert_allclose(mc.stacking_weights(np.column_stack([base, base - 0.5])),
                               [1.0, 0.0], atol=1e-6)           # one model always better
    np.testing.assert_allclose(mc.stacking_weights(np.column_stack([base, base])), [0.5, 0.5])
    # each model better for half of the persons: both are kept
    flip = np.where(np.arange(60) % 2 == 0, 1.0, -1.0)
    w = mc.stacking_weights(np.column_stack([base + flip, base - flip]))
    np.testing.assert_allclose(w, [0.5, 0.5], atol=1e-6)
    assert mc.stacking_weights(base[:, None]).tolist() == [1.0]


# ===========================================================================
# 5. compare() and the fit methods, on small fits
# ===========================================================================
def _responses(P=70, I=8, seed=0):
    rng = np.random.default_rng(seed)
    th = rng.multivariate_normal([0, 0], [[1.0, 0.4], [0.4, 1.0]], P)
    b1, b2 = rng.normal(1.0, 0.6, I), rng.normal(0.0, 0.9, I)
    rapid = rng.random((P, I)) < ndtr(th[:, [0]] - b1)
    right = rng.random((P, I)) < ndtr(th[:, [1]] - b2)
    return np.where(rapid, 1, np.where(right, 3, 2))


def _fit(Y, kinds=("rasch", "rasch"), spec=None, seed=5, missing_codes=(99,)):
    spec = spec or irtree.disengagement_tree(binary=True)
    data = irtree.expand_data(Y, spec, categories_start=1, missing_codes=missing_codes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return irtree.irtree_fit(data, spec, [irtree.make_node(k) for k in kinds],
                                 n_iter=360, n_warmup=160, warmup_mode="fixed",
                                 n_chains=2, seed=seed, progress=False)


@pytest.fixture(scope="module")
def fits():
    Y = _responses()
    return Y, _fit(Y), _fit(Y, ("rasch", "2pl"))


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def test_fit_methods_use_one_marginal_table(fits):
    _Y, rasch, _two = fits
    ml = _quiet(rasch.marginal_log_lik, progress=False)
    assert _quiet(rasch.marginal_log_lik) is ml                 # cached
    lo, wa, di = _quiet(rasch.loo), _quiet(rasch.waic), _quiet(rasch.dic)
    assert _quiet(rasch.loo) is lo and lo.points == ml.points
    np.testing.assert_allclose(lo.pointwise, mc.loo(ml).pointwise)
    assert lo.elpd_loo < (_lse(ml.table, 0) - np.log(ml.table.shape[0])).sum()   # below the in-sample fit
    assert abs(lo.elpd_loo - wa.elpd_waic) < 3.0
    # the traits are not parameters: far fewer effective parameters than persons
    P, I = rasch.data.n_persons, rasch.data.n_items
    assert 0 < di.p_d < 2 * I + 6 < P
    assert 0 < lo.p_loo < 2 * I + 6
    assert di.dic == pytest.approx(-2 * ml.at_mean.sum() + 2 * di.p_d)


def test_fit_warns_when_chains_have_not_converged(fits):
    Y, _rasch, _two = fits
    short = _fit(Y, seed=9)                                    # 100 draws per chain: FAIL
    assert short.diagnostics().summary_status == "FAIL"
    with pytest.warns(UserWarning, match="converged"):
        short.marginal_log_lik(progress=False)


def test_compare_orders_pairs_and_weights(fits):
    _Y, rasch, two = fits
    cmp = _quiet(irtree.compare, {"Rasch": rasch, "2PL": two})
    best, other = cmp.names
    assert cmp.loo[best].elpd_loo >= cmp.loo[other].elpd_loo
    d = cmp.loo[other].pointwise - cmp.loo[best].pointwise
    assert cmp.elpd_diff[best] == 0.0 and cmp.elpd_diff[other] == pytest.approx(d.sum())
    assert cmp.elpd_diff[other] <= 0.0
    assert cmp.se_diff[other] == pytest.approx(np.sqrt(len(d) * np.var(d, ddof=1)))
    # pairing matters: persons hard for one model are hard for the other
    assert cmp.se_diff[other] < 0.5 * np.hypot(cmp.loo[best].se, cmp.loo[other].se)
    assert cmp.mcse_diff[other] == pytest.approx(np.hypot(cmp.loo[best].mcse, cmp.loo[other].mcse))
    assert sum(cmp.weights.values()) == pytest.approx(1.0)

    df = cmp.table()
    assert list(df.index) == cmp.names
    assert list(df.columns) == ["elpd_loo", "se", "elpd_diff", "se_diff", "mcse_diff",
                                "weight", "p_loo", "high_k"]
    full = cmp.table(criteria="all")
    assert list(full.columns) == ["looic", "p_loo", "waic", "p_waic", "dic", "p_d"]
    assert full.loc[best, "looic"] == pytest.approx(-2 * cmp.loo[best].elpd_loo)
    assert "marginal" in full.attrs["dic_note"]
    text = str(cmp)
    assert "PSIS-LOO" in text and "standard errors" in text and "DIC" not in text
    n_notes = sum(note.startswith(("Within", "Beyond")) for note in cmp.notes)
    assert n_notes == 1 and other in "".join(cmp.notes)
    assert "marginal" in cmp.summary("all") and "Spiegelhalter" in cmp.summary("all")
    # a list of fits is named by position
    assert _quiet(irtree.compare, [rasch, two]).names[0] in ("model 1", "model 2")
    with pytest.raises(ValueError, match="at least two"):
        irtree.compare({"Rasch": rasch})


def test_compare_refuses_models_fitted_to_different_data(fits):
    Y, rasch, _two = fits
    # fewer persons
    with pytest.raises(ValueError, match="different data"):
        irtree.compare({"all": rasch, "subset": _fit(Y[:60])})
    # the same persons, one response made missing
    Y_miss = Y.copy()
    Y_miss[0, 0] = 99
    with pytest.raises(ValueError, match="missing"):
        irtree.compare({"all": rasch, "one missing": _fit(Y_miss)})
    # the same cells observed, one response changed
    Y_other = Y.copy()
    Y_other[0, 0] = 1 if Y[0, 0] != 1 else 2
    with pytest.raises(ValueError, match="different responses"):
        irtree.compare({"all": rasch, "changed": _fit(Y_other)})
    # a tree that merges two categories predicts different data
    merged = irtree.IRTreeSpec(mapping=np.array([[1.0], [0.0]]))
    with pytest.raises(ValueError, match="categories"):
        irtree.compare({"three": rasch, "two": _fit(np.where(Y == 1, 1, 2), ("rasch",), merged)})


def test_observed_categories_are_rebuilt_from_the_pseudo_responses(fits):
    Y, rasch, _two = fits
    np.testing.assert_array_equal(mc.observed_categories(rasch.data, rasch.spec), Y - 1)
    Y_miss = Y.copy()
    Y_miss[3, 2] = 99
    d = irtree.expand_data(Y_miss, rasch.spec, categories_start=1)
    cat = mc.observed_categories(d, rasch.spec)
    assert cat[3, 2] == -1 and (cat >= 0).sum() == Y.size - 1


def test_one_chain_and_unequal_chains(fits):
    """One chain has no between-chain information but still gives every number;
    chains of unequal length are cut to their last common draws."""
    Y, _rasch, _two = fits
    data = irtree.expand_data(Y, irtree.disengagement_tree(binary=True), categories_start=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one = irtree.irtree_fit(data, irtree.disengagement_tree(binary=True),
                                [irtree.make_node("rasch"), irtree.make_node("rasch")],
                                n_iter=360, n_warmup=160, warmup_mode="fixed",
                                n_chains=1, seed=5, progress=False)
        lo, wa, di = one.loo(), one.waic(), one.dic()
    assert one.marginal_log_lik().log_lik.shape == (1, 200, Y.shape[0])
    assert np.isfinite([lo.mcse, wa.mcse, di.mcse]).all() and lo.mcse > 0
    assert lo.looic == pytest.approx(wa.waic, abs=6.0)

    from irtree.marginal import marginal_log_lik
    short = _rasch.results[1]
    cut = type(short)(**{**vars(short), "chain": short.chain[50:]})
    ml = marginal_log_lik([_rasch.results[0], cut], _rasch.data, _rasch.node_models,
                          spec=_rasch.spec, priors=_rasch.priors, points=7)
    assert ml.log_lik.shape[:2] == (2, 150)


def test_report_shows_model_fit_only_when_it_was_computed(fits, tmp_path):
    pytest.importorskip("matplotlib").use("Agg")
    Y, _rasch, _two = fits
    fit = _fit(Y[:40], seed=3)
    assert fit._marginal is None
    fit.report(str(tmp_path / "before.html"), plot_params=2)
    assert "Model Fit" not in (tmp_path / "before.html").read_text(encoding="utf-8")
    assert fit._marginal is None                    # the report did not start the integration
    _quiet(fit.loo)
    fit.report(str(tmp_path / "after.html"), plot_params=2)
    html = (tmp_path / "after.html").read_text(encoding="utf-8")
    assert "7. Model Fit" in html and "DIC (marginal)" in html and "Merkle" in html
