"""Covariate missing codes are looked for in the tables as given, before formulas and centering."""
import numpy as np
import pandas as pd
import pytest

import irtree

SPEC = irtree.disengagement_tree()
KW = dict(spec=SPEC, categories_start=1, verbose=False)
R = pd.DataFrame({"person_id": [1, 2, 3, 99], "i1": [1, 2, 3, 1], "i2": [2, 1, 3, 2]})


@pytest.mark.fast
def test_a_centered_value_equal_to_the_code_stays_observed():
    X = pd.DataFrame({"person_id": [1, 2, 3, 99], "rt": [599.0, 401, 480, 520]})
    for kw in ({"center": True}, {"center": {"X": ["rt"]}, "scale": {"X": False}}):
        d = irtree.load_data(R, person_covariates=X, **kw, **KW)
        assert d.X_observed.all() and np.allclose(d.X[:, 0], X.rt - 500)
    d = irtree.load_data(R, person_covariates=X.assign(rt=[11.0, 9, 3, 4]), formulas={"X": "I(rt * 9)"}, **KW)
    assert d.X_observed.all() and d.X[0, 0] == 99


@pytest.mark.fast
@pytest.mark.parametrize("formula", ["np.log(g)", "g + I(g ** 2)", "g"])
def test_a_code_is_missing_inside_a_numeric_formula(formula):
    X = pd.DataFrame({"person_id": [1, 2, 3, 99], "g": [1, 99, 4, 2]})        # person 99 is an id, not a code
    d = irtree.load_data(R, person_covariates=X, formulas={"X": formula}, **KW)
    assert d.X_observed.tolist() == [True, False, True, True]
    assert d.n_missing_X >= 1


@pytest.mark.fast
@pytest.mark.parametrize("g", [[1, 99, 1, 2], [1, np.nan, 1, 2], ["a", None, "b", "a"], ["a", 99, "b", "a"]])
def test_a_missing_category_is_refused_not_coded(g):
    X = pd.DataFrame({"person_id": [1, 2, 3, 99], "g": g})
    with pytest.raises(ValueError, match="A missing category cannot be coded"):
        irtree.load_data(R, person_covariates=X, formulas={"X": "C(g)"}, **KW)
    ok = X.assign(g=["a", "unknown", "b", "a"])
    d = irtree.load_data(R, person_covariates=ok, formulas={"X": "C(g)"}, **KW)
    assert d.X.shape == (4, 2) and d.X_observed.all()


@pytest.mark.fast
def test_codes_in_item_cell_and_single_tables():
    Q = pd.DataFrame({"item_id": ["i1", "i2"], "q": [99, 3.0]})
    W = pd.DataFrame([(p, i, w) for p, row in zip(R.person_id, [[1, 99], [2, 3], [4, 5], [6, 98]], strict=True)
                      for i, w in zip(["i1", "i2"], row, strict=True)], columns=["person_id", "item_id", "w"])
    d = irtree.load_data(R, item_covariates=Q, cell_covariates=W, formulas={"W": "I(w + 1)"}, **KW)
    assert d.Q_observed.tolist() == [False, True]
    assert d.W_observed.sum() == 7 and not d.W_observed[0, 1]
    assert d.W[3, 1, 0] == 99 and d.W_observed[3, 1]                         # 98 + 1 is a value
    long = R.melt(id_vars="person_id", var_name="item_id", value_name="response")
    long["x"] = long.person_id.map({1: 5, 2: 99, 3: 7, 99: 104})
    long.loc[(long.person_id == 1) & (long.item_id == "i2"), "x"] = 99       # recorded once, missing once
    d = irtree.load_data(long, roles={"X": ["x"]}, center=False, **KW)
    assert d.X_observed.tolist() == [True, False, True, True] and d.X[0, 0] == 5


@pytest.mark.fast
def test_other_codes_and_the_callers_table():
    X = pd.DataFrame({"person_id": [1, 2, 3, 99], "g": [1, -9, 4, 99]})
    before = X.copy()
    d = irtree.load_data(R, person_covariates=X, covariate_missing_codes=(-9,), **KW)
    assert d.X_observed.tolist() == [True, False, True, True] and d.X[3, 0] == 99
    d = irtree.load_data(R, person_covariates=X, covariate_missing_codes=(), **KW)
    assert d.X_observed.all()
    pd.testing.assert_frame_equal(X, before)
