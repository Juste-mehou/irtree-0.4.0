"""Convergence diagnostics against reference values and constructed failures.

REFERENCE was computed with arviz-stats 1.x (rhat method "rank", ess methods
"bulk" and "tail", mcse method "mean") on the chains of ``cases()``.
"""
import contextlib
import io
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import lfilter

import irtree
import irtree.diagnostics as dg
from irtree.fit import _build_reason_text, _convergence_html, _diagnostic_table_html

pytestmark = pytest.mark.fast



def _ar1(S, C, rho, seed):
    """C stationary AR(1) chains [S, C] with unit variance (frozen random stream)."""
    e = np.random.RandomState(seed).normal(size=(S + 300, C)) * np.sqrt(1 - rho ** 2)
    return lfilter([1.0], [1.0, -rho], e, axis=0)[300:]


def cases():
    good = _ar1(1000, 4, 0.5, 1)
    wide, shifted, stuck = good.copy(), good.copy(), good.copy()
    wide[:, 0] *= 3
    shifted[:, 0] += 1
    stuck[:, 0] = 0.3
    one = _ar1(2001, 1, 0.9, 2)
    return {"good": good, "one chain wider": wide, "one chain shifted": shifted,
            "one chain stuck": stuck, "skewed": np.exp(_ar1(1000, 4, 0.9, 3)),
            "antithetic": _ar1(1000, 4, -0.7, 4), "single chain": one,
            "single chain drifting": one + np.linspace(0, 2, 2001)[:, None]}


#               R-hat, bulk ESS, tail ESS, MCSE of the mean
REFERENCE = {
    "good": (1.002166, 1360.7279, 2687.1244, 0.02755035),
    "one chain wider": (1.148467, 1378.1606, 33.3421, 0.04848095),
    "one chain shifted": (1.096098, 28.9641, 97.3098, 0.20678977),
    "one chain stuck": (1.524988, 1177.8232, 1455.0286, 0.02703288),
    "skewed": (1.008919, 239.3528, 544.9230, 0.09289004),
    "antithetic": (1.000053, 14408.2400, 2989.8039, 0.00824798),
    "single chain": (None, 55.3596, 112.9667, 0.13583113),
    "single chain drifting": (None, 3.1141, 48.1779, 0.68458290),
}


@pytest.mark.parametrize("name", list(REFERENCE))
def test_matches_the_reference(name):
    X, (r, bulk, tail, mcse) = cases()[name], REFERENCE[name]
    np.testing.assert_allclose(dg.ess(X), (bulk, tail), rtol=1e-4)
    np.testing.assert_allclose(dg.mcse(X)[0], mcse, rtol=1e-5)
    if r is not None:
        np.testing.assert_allclose(dg.rhat(X), r, rtol=1e-5)


def test_batches_equal_one_parameter_at_a_time():
    X = np.stack(list(cases().values())[:5], axis=2)
    b = dg._batch_diagnostics(X)
    for j in range(X.shape[2]):
        np.testing.assert_allclose((b["ess_bulk"][j], b["ess_tail"][j]), dg.ess(X[:, :, j]))
        np.testing.assert_allclose(b["rhat"][j], dg.rhat(X[:, :, j]))


def test_mcse_is_the_error_of_the_mean_of_a_skewed_parameter():
    X = [np.exp(_ar1(500, 4, 0.8, s)) for s in range(300)]
    true = np.std([x.mean() for x in X])
    assert np.mean([dg.mcse(x)[0] for x in X]) == pytest.approx(true, rel=0.12)


def test_chains_that_never_move():
    stuck = np.tile([1.0, 2.0, 3.0, 4.0], (500, 1))
    assert dg.rhat(stuck) == np.inf
    assert dg.ess(stuck)[0] < 10
    assert np.isnan(dg.rhat(np.full((500, 4), 0.1)))
    assert np.isnan(dg.ess(np.full((500, 1), 0.1))).all()


def _report(X, names, fixed=(), **kw):
    """Report on the draws X [S, C, d]."""
    return irtree.convergence_report(
        [SimpleNamespace(chain=X[:, c], param_names=names, n_iter=X.shape[0],
                         fixed_params=fixed) for c in range(X.shape[1])], **kw)


@pytest.mark.parametrize("C", [1, 4])
def test_stuck_fails_and_fixed_is_not_assessed(C, capsys):
    X = np.stack([_ar1(3000, C, 0.3, 5), np.full((3000, C), 0.7), np.ones((3000, C))], axis=2)
    rep = _report(X, ["b_1_1", "b_1_2", "sigma2_1"], fixed=("sigma2_1",))
    assert rep.status == {"b_1_1": "PASS", "b_1_2": "FAIL", "sigma2_1": "FIXED"}
    assert (rep.n_pass, rep.n_fail, rep.n_fixed) == (1, 1, 1)
    assert rep.flagged_params == ["b_1_2"] == list(rep.flagged.index)
    assert rep.flagged["reason"].iloc[0] == "the draws never change"
    assert "never change" in _build_reason_text("b_1_2", rep)
    dg.console_summary(rep)
    out = capsys.readouterr().out
    assert "1 parameter(s) never changed  [b_1_2]" in out and "1 more fixed" in out


def test_several_chains_use_rhat_and_not_the_single_chain_tests(capsys):
    X = np.stack([_ar1(3000, 4, 0.3, 6), _ar1(3000, 4, 0.3, 7)], axis=2)
    X[:, 0, 1] += 3 * np.exp(-np.arange(3000) / 200)          # chain 1 starts far away
    rep = _report(X, ["b_1_1", "b_1_2"])
    assert rep.status["b_1_1"] == "PASS" and rep.status["b_1_2"] != "PASS"
    assert not rep.geweke_z and not rep.geweke_status and not rep.hw_passed
    assert not [c for c in rep.params.columns if c.startswith(("geweke", "hw_"))]
    dg.console_summary(rep)
    text = (capsys.readouterr().out.split("status key:")[1].split("FIXED")[1]
            + _build_reason_text("b_1_2", rep) + _diagnostic_table_html(rep))
    assert "Geweke" not in text and "HW" not in text and "R-hat" in text


def test_one_chain_uses_both_tests_and_the_chosen_level(capsys):
    X = np.stack([_ar1(3000, 1, 0.3, 8), _ar1(3000, 1, 0.3, 9)], axis=2)
    X[:, 0, 1] += np.linspace(0, 3, 3000)
    rep = _report(X, ["b_1_1", "b_1_2"])
    assert rep.status == {"b_1_1": "PASS", "b_1_2": "FAIL"}
    assert {"geweke_z", "hw_passed"} <= set(rep.params.columns)
    dg.console_summary(rep)
    assert "Geweke" in capsys.readouterr().out
    z = abs(rep.geweke_z["b_1_1"])
    strict = _report(X, ["b_1_1", "b_1_2"], geweke_alpha=float(2 * (1 - dg._stats.norm.cdf(z * 0.9))))
    assert strict.geweke_status["b_1_1"] != "converged"


def test_a_pass_after_a_discard_is_reported_and_sets_no_status(capsys):
    X = np.stack([_ar1(3000, 1, 0.3, 11), _ar1(3000, 1, 0.3, 9)], axis=2)
    X[:450, 0, 1] += 2                                        # a late warm-up: first 15%
    rep = _report(X, ["b_1_1", "b_1_2"])
    assert rep.hw_n_discarded == {"b_1_1": 0, "b_1_2": 600}
    dg.console_summary(rep)
    out = capsys.readouterr().out
    assert rep.geweke_status["b_1_2"] == "converged_after_burnin"
    # the shift also lowers the ESS and raises the MCSE, the only reasons left
    assert rep.status == {"b_1_1": "PASS", "b_1_2": "WARN"}
    reason = rep.flagged["reason"].iloc[0]
    assert "ESS" in reason and "Geweke" not in reason and "Heidelberger" not in reason
    for text in (out, _convergence_html(rep)):
        for test in ("Geweke", "Heidelberger-Welch"):
            assert f"{test}: 1 of 2 parameters passed only after early draws" in text
    assert _build_reason_text("b_1_2", rep).count("only after discarding the first") == 2
    assert "only after" not in _build_reason_text("b_1_1", rep)


def test_status_from_the_two_stationarity_tests():
    ok = dict(rhat_val=None, ess_b=1000, ess_t=1000, mcse_sd=0.01)
    for geweke, hw, status in (("converged", True, "PASS"),
                               ("converged_after_burnin", True, "PASS"),
                               ("converged_after_burnin", False, "WARN"),
                               ("not_converged", True, "WARN"),
                               ("not_converged", False, "FAIL")):
        assert dg._classify_param(**ok, geweke_status=geweke, hw_passed_v=hw) == status


def test_heidelberger_welch_tests_the_mean_only():
    x = _ar1(4000, 1, 0.3, 8)[:, 0]
    spread, shift = x.copy(), x.copy()
    spread[2000:] *= 3                                        # same mean, larger spread
    shift[2000:] += 1
    assert dg.heidelberger_welch(spread) == (True, 0)
    assert dg.heidelberger_welch(shift)[1] != 0


def test_autocorrelation_does_not_set_the_status():
    """A slow chain that ran long enough passes."""
    X = _ar1(40000, 4, 0.98, 10)[:, :, None]
    rep = _report(X, ["b_1_1"])
    assert rep.acf_values["b_1_1"][50] > 0.3 and min(rep.ess_bulk["b_1_1"], rep.ess_tail["b_1_1"]) > 400
    assert rep.status["b_1_1"] == "PASS"


def test_low_tail_ess_is_explained(capsys):
    """Bulk ESS is fine and tail ESS low: every surface says why."""
    X = _ar1(2000, 4, 0.0, 11)
    slow = _ar1(2000, 4, 0.985, 12) > 1.6                      # rare, long visits to the tail
    X = np.where(slow, 4 + 0.1 * X, X)[:, :, None]
    rep = _report(X, ["b_1_1"])
    assert rep.ess_bulk["b_1_1"] > 400 > rep.ess_tail["b_1_1"]
    assert "tail ESS" in rep.flagged["reason"].iloc[0]
    assert "<b>ESS (tail)</b>: WARN" in _build_reason_text("b_1_1", rep)
    assert "Min ESS (tail)" in _convergence_html(rep)
    dg.console_summary(rep)
    assert "1 parameters with bulk or tail ESS < 400" in capsys.readouterr().out


@pytest.mark.parametrize("kind, theta_prior, fixed", [
    ("2pl", None, True), ("rasch", None, False),
    ("2pl", irtree.InverseWishartPrior(), False),             # its diagonal is drawn
])
def test_fixed_trait_variances_are_recorded(kind, theta_prior, fixed):
    warnings.simplefilter("ignore")
    Y = np.random.default_rng(0).integers(0, 3, size=(50, 5))
    spec = irtree.disengagement_tree(binary=True)
    nodes = [irtree.node(kind), irtree.node(kind)]
    priors = irtree.build_default_priors(spec, nodes)
    if theta_prior is not None:
        priors.set("theta.correlation", theta_prior)
    with contextlib.redirect_stdout(io.StringIO()):
        fit = irtree.irtree_fit(irtree.expand_data(Y, spec, categories_start=0), spec, nodes,
                                priors=priors, n_iter=160, n_warmup=40, warmup_mode="fixed",
                                n_chains=2, seed=1, progress=False)
    res = fit.results[0]
    constant = {n for n, c in zip(res.param_names, res.chain.T, strict=True) if np.ptp(c) == 0}
    assert set(res.fixed_params) == constant == ({"sigma2_1", "sigma2_2"} if fixed else set())
    assert fit.diagnostics().n_fixed == len(constant)
