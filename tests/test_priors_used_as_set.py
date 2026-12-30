"""Every accepted prior is the one the sampler uses.

Without responses the posterior equals the prior, so tight priors far from the defaults show which
prior was used.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

import irtree
from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.diagnostics import parse_param_name
from irtree.priors import (
    BetaPrior,
    FixedCorrelation,
    HalfNormalPrior,
    InvGammaPrior,
    LKJPrior,
    LogNormalPrior,
    NormalPrior,
    TruncNormalPrior,
)

NAN = np.nan
ONE = irtree.IRTreeSpec(mapping=np.array([[0.0], [1.0]]))
POLY = irtree.IRTreeSpec(mapping=np.array([[0.0], [1.0], [2.0]]))
TWO = irtree.IRTreeSpec(mapping=np.array([[0.0, NAN], [1.0, 0.0], [1.0, 1.0]]))
MIXED = [2, 2, 2, 2, 3, 3]
TIGHT = InvGammaPrior(200, 0.2)                    # variance near 0.001
WIDE = InvGammaPrior(200, 2000)                    # variance near 10


def _priors(spec, nodes, *sets):
    pr = irtree.build_default_priors(spec, nodes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, prior, kw in sets:
            pr.set(name, prior, **kw)
    return pr


def _run(spec, nodes, *sets, con=None, shape=(3, 6), n_iter=1500, **cov):
    pr = _priors(spec, nodes, *sets)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = expand_data(np.full(shape, NAN), spec, categories_start=0, **cov)
        res = irtree.run_chain(d, nodes, pr, spec=spec, constraints=con, n_iter=n_iter, n_warmup=500,
                               warmup_mode="fixed", seed=11, progress=False)
    return lambda prefix: res.chain[:, [k for k, n in enumerate(res.param_names) if n.startswith(prefix)]].astype(float)


# ------------------------------------------------------------------ location variances per slot (H-011)

@pytest.mark.fast
@pytest.mark.parametrize("make", [
    lambda: irtree.GRMNode(3), lambda: irtree.GRMNode(3, discrimination=True),
    lambda: irtree.GRMNode(3, link="logit"), lambda: irtree.GPCMNode(3)])
@pytest.mark.parametrize("base", [None, NormalPrior(0, 1.0)])
def test_threshold_variance_prior_is_used(make, base):
    sets = [("b", base, {})] if base else []
    x = _run(POLY, [make()], *sets, ("b.poly", NormalPrior(0, TIGHT), {}))
    assert x("b.variance_").shape[1] == 1
    assert abs(np.median(x("b.variance_")) - 0.001) < 0.0003


@pytest.mark.fast
@pytest.mark.parametrize("cls", [irtree.GRMNode, irtree.GPCMNode])
def test_mixed_node_has_two_variances(cls):
    x = _run(POLY, [cls(pseudo_item_outcomes=MIXED)], ("b.binary", NormalPrior(0, WIDE), {}),
             ("b.poly", NormalPrior(0, TIGHT), {}), n_iter=3000)
    vb, vp = x("b.variance.binary_1"), x("b.variance.poly_1")
    assert vb.shape[1] == vp.shape[1] == 1 and x("b.variance_").shape[1] == 0
    assert abs(np.median(vb) - 10) < 0.5 and abs(np.median(vp) - 0.001) < 0.0002
    b = x("b_1_")
    assert 2.7 < b[:, :4].std() < 3.6              # sd sqrt(10); the location means are fixed at 0


@pytest.mark.fast
def test_fixed_variance_of_one_part_leaves_the_other_alone():
    v = NormalPrior(0, InvGammaPrior(20, 2.0))     # prior mean 2 / 19
    x = _run(POLY, [irtree.GRMNode(pseudo_item_outcomes=MIXED)], ("b", v, {}),
             ("b.binary", NormalPrior(0, 100.0), {}), n_iter=4000)
    assert x("b.variance.binary").shape[1] == 0    # fixed: no column
    assert abs(x("b.variance.poly_1").mean() - 2 / 19) < 0.01
    assert 8 < x("b_1_")[:, :4].std() < 12


@pytest.mark.fast
def test_fixed_threshold_variance_has_no_column():
    x = _run(POLY, [irtree.GRMNode(3)], ("b.poly", NormalPrior(0, 0.01), {}))
    assert x("b.variance").shape[1] == 0


@pytest.mark.fast
def test_names_of_the_two_variances():
    node = [irtree.GRMNode(pseudo_item_outcomes=MIXED)]
    pr = _priors(POLY, node)
    assert {"b.variance.binary_1", "b.variance.poly_1"} <= set(pr.free_params())
    assert parse_param_name("b.variance.poly_2&3")["kind"] == "b.variance.poly"
    assert parse_param_name("b.variance.poly_2&3")["node"] == "2&3"


@pytest.mark.fast
def test_summary_shows_the_threshold_prior_in_force(capsys):
    pr = _priors(POLY, [irtree.GRMNode(3)], ("b.poly", NormalPrior(0, 0.37), {}))
    pr.summary()
    assert "Normal(0, 0.37)" in capsys.readouterr().out


# ------------------------------------------------------------------ one prior per shared parameter (H-014)

def _cov(kind):
    return {"X": np.linspace(-1, 1, 3)[:, None]} if kind == "X" else (
        {"Q": np.linspace(-1, 1, 6)[:, None]} if kind == "Q" else {"W": np.random.default_rng(0).normal(size=(3, 6, 1))})


@pytest.mark.fast
@pytest.mark.parametrize("order", [[1, 2], [2, 1]])
@pytest.mark.parametrize("node", [1, 2])
@pytest.mark.parametrize("name, kinds, prior, prefix, want, share, kw", [
    ("b", ["rasch"] * 2, NormalPrior(3, 1e-4), "b_", 3, "b_shared", {}),
    ("a", ["2pl"] * 2, TruncNormalPrior(3, 1e-4, lower=0), "a_", 3, "a_shared", {}),
    ("c", ["3pl"] * 2, BetaPrior(7000, 3000), "c_", 0.7, "c_shared", {}),
    ("kappa", ["rasch"] * 2, NormalPrior(3, 1e-4), "kappa_", 3, "b_shared", {"item_covariates": True}),
    ("gamma", ["rasch"] * 2, NormalPrior(3, 1e-4), "gamma_", 3, "gamma_shared", {"pi_covariates": True}),
])
def test_prior_on_any_member_applies_to_the_group(name, kinds, prior, prefix, want, share, kw, node, order):
    nodes = [irtree.make_node(k, **kw) for k in kinds]
    cov = _cov("Q") if name == "kappa" else _cov("W") if name == "gamma" else {}
    x = _run(TWO, nodes, (name, prior, {"node": node}), con=Constraints(**{share: [order]}), n_iter=700, **cov)
    assert abs(x(prefix).mean() - want) < 0.05


@pytest.mark.fast
@pytest.mark.parametrize("node", [2, 3])
def test_prior_on_any_node_of_a_shared_trait(node):
    spec = irtree.ers_tree()                       # nodes 2 and 3 share a trait
    nodes = [irtree.make_node("rasch", person_covariates=True) for _ in range(3)]
    x = _run(spec, nodes, ("theta", NormalPrior(0, 9.0), {"node": node}),
             ("beta", NormalPrior(3, 1e-4), {"node": node}), n_iter=700, **_cov("X"))
    assert np.allclose(x("sigma2_2&3"), 9.0) and abs(x("beta_2&3").mean() - 3) < 0.05
    # it replaces the automatic variance of 1 as well
    x = _run(spec, [irtree.make_node("2pl")] * 3, ("theta", NormalPrior(0, 9.0), {"node": node}), n_iter=600)
    assert np.allclose(x("sigma2_2&3"), 9.0)


@pytest.mark.fast
def test_different_priors_on_one_shared_parameter_are_refused():
    nodes, con = [irtree.make_node("rasch")] * 2, Constraints(b_shared=[[1, 2]])
    sets = (("b", NormalPrior(0, 1.0), {"node": 1}), ("b", NormalPrior(0, 2.0), {"node": 2}))
    with pytest.raises(ValueError, match="share one 'b' parameter"):
        _run(TWO, nodes, *sets, con=con, n_iter=600)
    _run(TWO, nodes, *sets, n_iter=600)                                       # not shared: two priors
    _run(TWO, nodes, sets[0], ("b", NormalPrior(0, 1.0), {"node": 2}), con=con, n_iter=600)   # equal


@pytest.mark.fast
def test_the_users_priors_object_is_not_changed():
    nodes = [irtree.make_node("rasch")] * 2
    pr = _priors(TWO, nodes, ("b", NormalPrior(3, 1.0), {"node": 2}))
    before = dict(pr.node_level)
    d = expand_data(np.full((3, 4), NAN), TWO, categories_start=0)
    irtree.run_chain(d, nodes, pr, spec=TWO, constraints=Constraints(b_shared=[[1, 2]]), n_iter=60, n_warmup=10,
                     warmup_mode="fixed", seed=1, progress=False)
    assert pr.node_level == before


@pytest.mark.fast
@pytest.mark.parametrize("name, prior, node, exc", [
    ("beta", NormalPrior(0, 1.0), 1, ValueError), ("kappa", NormalPrior(0, 1.0), 1, ValueError),
    ("b.poly", NormalPrior(0, 1.0), 1, ValueError), ("b.binary", NormalPrior(0, 1.0), 1, ValueError),
    ("X_missing", NormalPrior(0, 1.0), 1, TypeError), ("b", NormalPrior(0, 1.0), 1.5, TypeError),
])
def test_priors_without_a_place_are_refused(name, prior, node, exc):
    pr = _priors(TWO, [irtree.make_node("rasch")] * 2)
    with pytest.raises(exc):
        pr.set(name, prior, node=node)
    pr.set("b", NormalPrior(0, 1.0), node=np.int64(2))                        # NumPy integers are fine
    assert ("b", 1) in pr.node_level


@pytest.mark.fast
def test_model_validate_reports_the_conflict_before_the_fit():
    rng = np.random.default_rng(0)
    Y = pd.DataFrame(rng.integers(1, 4, (30, 5)), columns=list("abcde")).assign(person_id=np.arange(30))
    m = (irtree.IRTree().tree(irtree.disengagement_tree()).data(Y, categories_start=1)
         .nodes([irtree.make_node("rasch")] * 2).share(b=[1, 2])
         .prior("b", NormalPrior(0, 1.0), node=1).prior("b", NormalPrior(0, 2.0), node=2))
    with pytest.raises(ValueError, match="share one 'b' parameter"):
        m.validate()


# ------------------------------------------------------------------ correlated slopes (H-013)

@pytest.mark.fast
@pytest.mark.parametrize("kind", ["2pl", "logit-2pl"])
def test_lognormal_prior_on_correlated_slopes_is_refused(kind):
    con = Constraints(a_corr=[[1, 2]])
    for kw in ({}, {"node": 2}):
        with pytest.raises(NotImplementedError, match="a_corr"):
            _run(TWO, [irtree.make_node(kind)] * 2, ("a", LogNormalPrior(1, 0.01), kw), con=con, n_iter=600)


@pytest.mark.fast
def test_a_fixed_slope_variance_the_user_chose_is_kept():
    con, nodes = Constraints(a_corr=[[1, 2]]), [irtree.make_node("2pl")] * 2
    same_as_default = TruncNormalPrior(1.0, 0.5, lower=0.0)
    assert _run(TWO, nodes, con=con, n_iter=600)("a.variance").shape[1] == 2                 # default: estimated
    assert _run(TWO, nodes, ("a", same_as_default, {}), con=con, n_iter=600)("a.variance").shape[1] == 0
    assert _run(TWO, nodes, ("a", same_as_default, {"node": 1}), con=con, n_iter=600)("a.variance").shape[1] == 1


# ------------------------------------------------------------------ numbers (H-015)

@pytest.mark.fast
@pytest.mark.parametrize("nine", [9, 9.0, np.int64(9), np.float32(9), np.float64(9), np.array(9)])
def test_numpy_numbers_are_used_as_given(nine):
    x = _run(ONE, [irtree.make_node("rasch")], ("theta", NormalPrior(0, nine), {}), n_iter=600)
    assert np.allclose(x("sigma2_1"), 9.0)
    assert type(NormalPrior(nine, nine).mean) in (int, float)


@pytest.mark.fast
def test_numpy_variance_of_a_logit_slope():
    prior = TruncNormalPrior(1, np.float32(1e-4), lower=0)
    assert _run(ONE, [irtree.make_node("logit-2pl")], ("a", prior, {}), n_iter=3000)("a_").std() < 0.02


@pytest.mark.fast
@pytest.mark.parametrize("kind", ["rasch", "logit-rasch"])
def test_truncnormal_without_bounds_on_locations_keeps_its_variance(kind):
    x = _run(ONE, [irtree.make_node(kind)], ("b", TruncNormalPrior(3, 1e-4), {}), n_iter=2500)
    assert abs(x("b_").mean() - 3) < 0.01 and 0.005 < x("b_").std() < 0.02


@pytest.mark.fast
def test_slots_that_are_not_numbers_are_refused():
    for build in (lambda: NormalPrior(0, "1"), lambda: NormalPrior(0, [1.0]), lambda: InvGammaPrior(np.ones(2), 1),
                  lambda: LKJPrior(eta="2"), lambda: HalfNormalPrior("1"), lambda: BetaPrior(True, 2)):
        with pytest.raises(TypeError, match="must be a number"):
            build()
    with pytest.raises(ValueError):
        FixedCorrelation(np.float32(1.5))


# ------------------------------------------------------------------ conflicts across "b" and "b.poly" (H-030)

SHARED_POLY = irtree.IRTreeSpec(mapping=np.array([[0, NAN], [1, NAN], [2, 0], [2, 1], [2, 2.0]]))


@pytest.mark.fast
@pytest.mark.parametrize("make", [lambda: irtree.GRMNode(3), lambda: irtree.GPCMNode(3),
                                  lambda: irtree.GRMNode(pseudo_item_outcomes=MIXED)])
@pytest.mark.parametrize("first, second", [("b", "b.poly"), ("b.poly", "b"), ("b.poly", "b.poly"), ("b", "b")])
def test_conflicts_are_found_whichever_key_was_used(first, second, make):
    con, nodes = Constraints(b_shared=[[1, 2]]), [make(), make()]
    up, down = NormalPrior(3, 0.01), NormalPrior(-3, 0.01)
    with pytest.raises(ValueError, match="share one"):
        _run(SHARED_POLY, nodes, (first, up, {"node": 1}), (second, down, {"node": 2}), con=con, n_iter=600)
    x = _run(SHARED_POLY, nodes, (first, up, {"node": 1}), (second, up, {"node": 2}), con=con, n_iter=700)
    b = x("b_1&2_")
    assert abs((b[:, 4:] if nodes[0].is_mixed else b).mean() - 3) < 0.1


@pytest.mark.fast
def test_separate_priors_for_the_two_parts_of_shared_mixed_nodes():
    """b.binary set on one node and b.poly on the other do not contradict each other."""
    con, nodes = Constraints(b_shared=[[1, 2]]), [irtree.GRMNode(pseudo_item_outcomes=MIXED) for _ in range(2)]
    x = _run(SHARED_POLY, nodes, ("b.binary", NormalPrior(3, 0.01), {"node": 1}),
             ("b.poly", NormalPrior(-3, 0.01), {"node": 2}), con=con, n_iter=700)("b_1&2_")
    assert abs(x[:, :4].mean() - 3) < 0.1 and abs(x[:, 4:].mean() + 3) < 0.1


# ------------------------------------------------------------------ the summary shows the priors in force (H-031)

def _summary(capsys, pr, con=None):
    capsys.readouterr()
    pr.summary(con)
    return capsys.readouterr().out


def _row(text, name):
    return next(ln for ln in text.splitlines() if ln.startswith(name))


@pytest.mark.fast
def test_summary_shows_the_shared_prior_at_every_node(capsys):
    pr = _priors(TWO, [irtree.make_node("rasch")] * 2, ("b", NormalPrior(3, 1e-4), {"node": 2}))
    assert _row(_summary(capsys, pr, Constraints(b_shared=[[1, 2]])), "b ").count("Normal(3, 0.0001) [3]") == 2
    text = _summary(capsys, pr, Constraints(b_shared=[[1, 2]]))
    assert "b.variance" not in text                               # it is fixed at both nodes
    assert _row(_summary(capsys, pr), "b ").count("Normal(3, 0.0001)") == 1      # not shared: node 2 only


@pytest.mark.fast
def test_summary_knows_the_shared_traits_of_the_tree(capsys):
    pr = _priors(irtree.ers_tree(), [irtree.make_node("rasch")] * 3, ("theta", NormalPrior(0, 9.0), {"node": 3}))
    assert _row(_summary(capsys, pr), "theta ").count("Normal(0, 9.0) [3]") == 2
    pr.set("theta", NormalPrior(0, 4.0), node=2)
    with pytest.raises(ValueError, match="share one 'theta'"):
        pr.summary()


@pytest.mark.fast
def test_summary_shows_the_estimated_variance_of_correlated_slopes(capsys):
    pr = _priors(TWO, [irtree.make_node("2pl")] * 2)
    assert "a.variance_1" in _summary(capsys, pr, Constraints(a_corr=[[1, 2]]))
    assert "[estimated] a.variance" in _row(_summary(capsys, pr, Constraints(a_corr=[[1, 2]])), "a ")
