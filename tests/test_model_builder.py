"""The IRTree model object is a faithful facade over the functional API.

Two equivalence guarantees are locked in here:

1. statement style and chained style are the same object, so they give
   identical draws;
2. the facade gives identical draws to the hand-assembled functional calls
   (load_data -> make_node -> build_default_priors / set -> Constraints ->
   irtree_fit), so it adds no behavior of its own.

The remaining tests cover the line-local validation and the data path through
load_data (joins by id, categories_start required).
"""
import numpy as np
import pandas as pd
import pytest

import irtree
from irtree import IRTree, LKJPrior, NormalPrior, node

pytestmark = pytest.mark.fast

RUN = dict(iters=60, warmup=20, chains=1, seed=7, progress=False)
FN_RUN = dict(n_iter=60, n_warmup=20, warmup_mode="fixed", n_chains=1, seed=7, progress=False)


@pytest.fixture(scope="module")
def tables():
    rng = np.random.default_rng(0)
    P, I = 40, 5
    ids = [f"p{p}" for p in range(P)]
    Y = pd.DataFrame(rng.integers(1, 4, (P, I)), columns=[f"i{j}" for j in range(I)])
    Y.insert(0, "person_id", ids)
    X = pd.DataFrame({"person_id": ids, "female": rng.integers(0, 2, P),
                      "escs": rng.normal(0, 1, P)})
    return Y, X


def _draws(fit):
    arr, names = fit.draws_array()
    return arr, list(names)


def _assert_same_draws(f1, f2):
    a1, n1 = _draws(f1)
    a2, n2 = _draws(f2)
    assert n1 == n2
    np.testing.assert_array_equal(a1, a2)


def _model(Y, X):
    return (IRTree()
            .tree(irtree.disengagement_tree())
            .nodes([node("rasch", person_cov=["female", "escs"]), node("2pl")])
            .data(Y, categories_start=1, person_covariates=X, verbose=False)
            .prior("b", NormalPrior(mean=0.5, variance=1.0), node=1)
            .share(b=[1, 2]))


def test_statement_and_chained_styles_give_identical_draws(tables):
    Y, X = tables
    chained = _model(Y, X).fit(**RUN)
    m = IRTree(tree=irtree.disengagement_tree(),
               nodes=[node("rasch", person_cov=["female", "escs"]), node("2pl")])
    m.data(Y, categories_start=1, person_covariates=X, verbose=False)
    m.prior("b", NormalPrior(mean=0.5, variance=1.0), node=1)
    m.share(b=[1, 2])
    statement = m.fit(**RUN)
    _assert_same_draws(chained, statement)


def test_facade_matches_hand_assembled_functional_calls(tables):
    Y, X = tables
    via_facade = _model(Y, X).fit(**RUN)

    spec = irtree.disengagement_tree()
    data = irtree.load_data(Y, spec=spec, categories_start=1, person_covariates=X, verbose=False)
    nodes = [irtree.make_node("rasch", person_covariates=["female", "escs"]),
             irtree.make_node("2pl")]
    priors = irtree.build_default_priors(spec, nodes)
    priors.set("b", NormalPrior(mean=0.5, variance=1.0), node=1)
    cons = irtree.Constraints(b_shared=[[1, 2]])
    by_hand = irtree.irtree_fit(data, spec, nodes, priors=priors, constraints=cons, **FN_RUN)
    _assert_same_draws(via_facade, by_hand)


def test_covariates_join_by_id_not_row_order(tables):
    Y, X = tables
    a = _model(Y, X).build()["data"]
    b = _model(Y, X.sample(frac=1.0, random_state=3)).build()["data"]   # rows shuffled
    np.testing.assert_array_equal(a.X, b.X)


def test_data_requires_categories_start(tables):
    Y, X = tables
    m = IRTree(tree=irtree.disengagement_tree())
    with pytest.raises(TypeError, match="categories_start is required"):
        m.data(Y, person_covariates=X, verbose=False)


def test_prepared_data_escape_hatch(tables):
    Y, _ = tables
    spec = irtree.disengagement_tree()
    prepared = irtree.load_data(Y, spec=spec, categories_start=1, verbose=False)
    m = IRTree(tree=spec, nodes=[node("rasch"), node("rasch")]).data(prepared)
    assert m.build()["data"] is prepared
    with pytest.raises(TypeError, match="already expanded"):
        IRTree(tree=spec).data(prepared, categories_start=1)
    with pytest.raises(ValueError, match="node"):
        IRTree(tree=irtree.ers_tree()).data(prepared)          # 3-node tree, 2-node data


def test_unknown_covariate_name_raises_on_the_line_that_causes_it(tables):
    Y, X = tables
    m = IRTree(tree=irtree.disengagement_tree(),
               nodes=[node("rasch", person_cov=["femle"]), node("2pl")])   # typo
    with pytest.raises(ValueError, match=r"femle.*not found in the data"):
        m.data(Y, categories_start=1, person_covariates=X, verbose=False)


@pytest.mark.parametrize("matrix, attr, param", [("X", "person_covariates", "beta"),
                                                 ("Q", "item_covariates", "kappa"),
                                                 ("W", "pi_covariates", "gamma")])
@pytest.mark.parametrize("named", [True, False], ids=["named", "no names"])
def test_every_covariate_or_an_index_gives_the_functional_draws(matrix, attr, param, named):
    """True (every column) and column indices, for lists and arrays, whichever
    of data and nodes comes first; arrays given to expand_data need no names."""
    rng = np.random.default_rng(1)
    P, I, spec = 30, 5, irtree.disengagement_tree()
    Y = rng.integers(1, 4, (P, I)).astype(float)
    shape = {"X": (P, 2), "Q": (I, 2), "W": (P, I, 2)}[matrix]
    cov = {matrix: rng.normal(size=shape), **({f"{matrix}_names": ["u", "v"]} if named else {})}
    data = irtree.expand_data(Y, spec, categories_start=1, **cov)
    for use, n_coef in ((True, 2), ([1], 1), (np.array([0, 1]), 2)):
        nodes = [irtree.make_node("rasch", **{attr: use}), irtree.make_node("rasch")]
        want, names = _draws(irtree.irtree_fit(data, spec, nodes, **FN_RUN))
        assert sum(n.startswith(f"{param}_1_") for n in names) == n_coef
        for m in (IRTree(spec, nodes).data(data), IRTree(spec).data(data).nodes(nodes)):
            np.testing.assert_array_equal(_draws(m.fit(**RUN))[0], want)


def test_covariates_the_data_do_not_have_are_refused(tables):
    Y, X = tables
    spec = irtree.disengagement_tree()
    bare = IRTree(spec).data(Y, categories_start=1, verbose=False)
    with pytest.raises(ValueError, match="uses every person covariate.*have none"):
        bare.nodes([node("rasch", person_cov=True), node("rasch")])
    m = IRTree(spec).data(Y, categories_start=1, person_covariates=X, verbose=False)
    with pytest.raises(ValueError, match=r"index\(es\) \[2\] but only 2 person"):
        m.nodes([node("rasch", person_cov=[0, 2]), node("rasch")])
    m.nodes([node("rasch", person_cov=True), node("rasch", person_cov=False)]).validate()


def test_structural_checks():
    spec = irtree.disengagement_tree()
    with pytest.raises(ValueError, match="2 node"):
        IRTree(tree=spec, nodes=[node("rasch")])
    m = IRTree(tree=spec, nodes=[node("rasch"), node("2pl")])
    with pytest.raises(ValueError, match="out of range"):
        m.share(b=[1, 3])
    with pytest.raises(ValueError, match="at least two"):
        m.share(b=[1])
    with pytest.raises(ValueError, match="latent"):
        m.correlate(theta=[1, 3])
    with pytest.raises(RuntimeError, match="before .data"):
        IRTree().data("x.csv", categories_start=1)
    with pytest.raises(RuntimeError, match="no data set"):
        m.validate()
    m.prior("theta.correlation", LKJPrior(eta=2.0))
    with pytest.raises(RuntimeError, match="pick one"):
        m.priors(irtree.build_default_priors(spec, m.node_models))


def test_new_tree_discards_old_data(tables):
    Y, _ = tables
    m = IRTree(tree=irtree.disengagement_tree()).data(Y, categories_start=1, verbose=False)
    m.tree(irtree.disengagement_tree())                          # a different spec object
    with pytest.raises(RuntimeError, match="no "):
        m.validate()


def test_fit_arguments_reach_irtree_fit(tables, monkeypatch):
    Y, X = tables
    seen = {}
    monkeypatch.setattr(irtree.fit, "irtree_fit", lambda *a, **k: seen.update(k) or "fit")
    m = _model(Y, X)
    assert m.fit(iters=3000, chains=2, n_warmup=400, min_keep=1500, thin=2,
                 chain_dtype="float64", workers=1, progress=False) == "fit"
    assert seen["warmup_mode"] == "evidence" and seen["n_warmup"] == 400
    assert (seen["n_iter"], seen["n_chains"], seen["thin_by"]) == (3000, 2, 2)
    assert (seen["min_keep"], seen["chain_dtype"], seen["max_workers"]) == (1500, "float64", 1)
    m.fit(warmup=300, progress=False)
    assert (seen["warmup_mode"], seen["n_warmup"]) == ("fixed", 300)
    with pytest.raises(ValueError, match="once"):
        m.fit(warmup=300, n_warmup=100)
    with pytest.raises(TypeError, match="n_iter -> iters="):
        m.fit(n_iter=100)
