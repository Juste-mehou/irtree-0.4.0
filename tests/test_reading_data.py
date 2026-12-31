"""How tables and arrays are read: missing codes and numbers stored as text,
pandas' nullable types, responses that are not whole numbers, and formula
functions that use a whole column."""
import numpy as np
import pandas as pd
import pytest

import irtree
from irtree import center_covariates, expand_data, load_data

NAN = np.nan
SPEC = irtree.disengagement_tree()
KW = dict(spec=SPEC, categories_start=1, verbose=False)
R = pd.DataFrame({"person_id": [1, 2, 3, 4], "i1": [1, 2, 3, 1], "i2": [3, 1, 2, 2]})


def _read(x, **kw):
    """(values, observed) of one person covariate."""
    d = load_data(R, person_covariates=pd.DataFrame({"person_id": [1, 2, 3, 4], "x": x}), **{**KW, **kw})
    return d.X[:, 0].tolist(), d.X_observed.tolist()


# ---------------------------------------------------------------------------
# Missing codes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("x", [
    [0, 99, 1.5, 2],
    ["0", "99", "1.5", "2"],
    ["0", " 99.0", "1.5 ", "2"],
    [0, "99", 1.5, 2],
    pd.array(["0", "99", "1.5", "2"], dtype="string"),
    pd.Categorical([0, 99, 1.5, 2]),
    pd.Categorical(["0", "99", "1.5", "2"]),
    ["0", "", "1.5", "2"],                       # an empty cell of a text column
    ["0", "nan", "1.5", "2"],                    # what astype(str) makes of a missing number
    ["0", None, "1.5", "2"],
], ids=["numbers", "text", "text with spaces", "mixed", "string type", "category", "category of text",
        "empty text", "nan as text", "None"])
def test_a_missing_covariate_value_is_found_however_it_is_stored(x):
    """Read as text, the code 99 was taken for the value 99."""
    assert _read(x) == ([0.0, 0.0, 1.5, 2.0], [True, False, True, True])


@pytest.mark.parametrize("codes", [(-9, 99), ("-9", "99"), (-9.0, 99.0), ("NA", "-9", 99)])
@pytest.mark.parametrize("x", [[1, -9, 99, 2], ["1", "-9", "99", "2"]])
def test_a_code_may_be_given_as_a_number_or_as_text(x, codes):
    assert _read(x, covariate_missing_codes=codes) == ([1.0, 0.0, 0.0, 2.0], [True, False, False, True])


def test_a_code_must_match_the_whole_value():
    assert _read(["99.5", "990", "9", "1"]) == ([99.5, 990.0, 9.0, 1.0], [True] * 4)
    assert _read(["1", "99", "2", "3"], covariate_missing_codes=()) == ([1.0, 99.0, 2.0, 3.0], [True] * 4)


def test_a_code_stored_as_text_in_every_kind_of_table():
    Q = pd.DataFrame({"item_id": ["i1", "i2"], "q": ["99", "3"]})
    W = pd.DataFrame({"person_id": [1, 2, 3, 4] * 2, "item_id": ["i1"] * 4 + ["i2"] * 4,
                      "w": ["1", "2", "99", "4", "5", "6", "7", "8"]})
    d = load_data(R, item_covariates=Q, cell_covariates=W, **KW)
    assert d.Q_observed.tolist() == [False, True]
    assert np.argwhere(~d.W_observed).tolist() == [[2, 0]] and d.W[3, 1, 0] == 8
    long = R.melt(id_vars="person_id", var_name="item_id", value_name="response")
    long = long.assign(x=long.person_id.map({1: "5", 2: "99", 3: "7", 4: "8"}), response=long.response.astype(str))
    long.loc[0, "response"] = "99"                              # person 1, item i1
    d = load_data(long, roles={"X": ["x"]}, **KW)
    assert d.X_observed.tolist() == [True, False, True, True] and d.X[2, 0] == 7
    assert np.argwhere(~d.T[0]).tolist() == [[0, 0]]
    with pytest.raises(ValueError, match="A missing category cannot be coded"):
        _read(["a", "99", "b", "a"], formulas={"X": "C(x)"})


def test_words_are_refused_with_the_name_of_the_column():
    with pytest.raises(ValueError, match=r"person_covariates: column 'x' must hold numbers.*low.*C\(name\)"):
        _read(["1", "low", "2", "3"])
    with pytest.raises(ValueError, match="responses: column 'i2' must hold numbers.*missing_codes"):
        load_data(R.assign(i2=["1", "2", "no answer", "3"]), **KW)
    d = load_data(R.assign(i2=["1", "2", "no answer", "3"]), missing_codes=("no answer", 99), **KW)
    assert d.T[0].tolist() == [[True, True], [True, True], [True, False], [True, True]]


def test_arrays_follow_the_same_rule():
    X = np.array([["1"], ["99"], ["-9"], ["2"]])
    for codes in ((99, -9), ("99", "-9.0")):
        d = expand_data(R[["i1", "i2"]].to_numpy(), SPEC, categories_start=1, X=X, X_missing_codes=codes)
        assert d.X_observed.tolist() == [True, False, False, True]
        c = center_covariates(X, missing_codes=codes, verbose=False)
        np.testing.assert_array_equal(c.values[:, 0], [-0.5, NAN, NAN, 0.5])
        d = expand_data([["1", "99"], ["-9", "3"]], SPEC, categories_start=1, missing_codes=codes)
        assert d.T[0].tolist() == [[True, False], [False, True]]


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", ["Int64", "Float64", "string", object, float])
def test_responses_of_every_type_with_missing_values(dtype):
    """pandas' nullable types were refused as soon as one value was missing."""
    want = expand_data([[1, 3], [2, 1], [NAN, 2], [1, NAN]], SPEC, categories_start=1)
    wide = pd.DataFrame({"person_id": [1, 2, 3, 4], "i1": pd.array([1, 2, None, 1]), "i2": pd.array([3, 1, 2, None])})
    if dtype is float:
        cells = wide[["i1", "i2"]].astype(object).where(wide[["i1", "i2"]].notna(), NAN).astype(float)
    else:
        cells = wide[["i1", "i2"]].astype(dtype)
    wide = pd.concat([wide[["person_id"]], cells], axis=1)
    long = wide.melt(id_vars="person_id", var_name="item_id", value_name="response")
    for d in (load_data(wide, **KW), load_data(long, **KW), expand_data(cells, SPEC, categories_start=1)):
        for r in range(2):
            np.testing.assert_array_equal(d.Y_star[r], want.Y_star[r])
            np.testing.assert_array_equal(d.T[r], want.T[r])


def test_a_response_that_is_not_whole_is_refused():
    """2.5 used to be cut to 2, and 3 - 1e-9 too."""
    for Y in ([[1, 2.5, 3]], [[1, np.inf, 3]], [[1, 2.001, 3]]):
        with pytest.raises(ValueError, match=r"must be whole; found (2.5|inf|2.001) in 1 cell"):
            expand_data(Y, SPEC, categories_start=1)
    with pytest.raises(ValueError, match="found 1.5, 2.5 in 2 cell"):
        load_data(R.assign(i1=[1.5, 2.5, 3, 1]), **KW)
    d = expand_data([[1 - 5e-7, 3 - 5e-7, 1 + 1e-9, 3 + 5e-7]], SPEC, categories_start=1)
    want = expand_data([[1, 3, 1, 3]], SPEC, categories_start=1)
    for r in range(2):
        np.testing.assert_array_equal(d.Y_star[r], want.Y_star[r])
    d = expand_data([[1, 2.5, 3]], SPEC, categories_start=1, missing_codes=(2.5,))       # a code of its own
    assert d.T[0].tolist() == [[True, False, True]]


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("term", ["center(x)", "standardize(x)", "bs(x, df=3)", "cr(x, df=3)", "np.log(center(x) + 9)"])
def test_functions_of_a_whole_column_name_the_missing_values(term):
    """One missing value made the whole column missing, which was then reported
    as a covariate without any value."""
    T = pd.DataFrame({"person_id": range(8), "i1": [1, 2, 3, 1, 2, 3, 1, 2]})
    x = [0.5, 99, 1, 2, 3, 4, 5, 6]
    X = pd.DataFrame({"person_id": range(8), "x": x, "x2": 1.0, "z": [1, 2, NAN, 3, 4, 5, 6, 7]})
    with pytest.raises(ValueError, match=r"has no value in any row.*here: 'x' \(1 of 8\)\).*center= and scale="):
        load_data(T, person_covariates=X, formulas={"X": f"{term} + x2"}, **KW)
    d = load_data(T, person_covariates=X.assign(x=np.arange(8.0)), formulas={"X": term}, **KW)
    assert d.X_observed.all()


def test_formulas_that_work_value_by_value_are_unchanged():
    assert _read([0, 99, 1, 2], formulas={"X": "np.log(x + 1)"})[1] == [True, False, True, True]
    with pytest.raises(ValueError, match="entirely missing"):
        _read([99, NAN, 99, 99], formulas={"X": "center(x)"})


def test_the_tables_given_are_not_changed():
    wide = R.assign(i1=["1", "99", "3", "1"])
    X = pd.DataFrame({"person_id": [1, 2, 3, 4], "x": ["1", "99", "", "2"]})
    before = wide.copy(), X.copy()
    load_data(wide, person_covariates=X, **KW)
    pd.testing.assert_frame_equal(wide, before[0])
    pd.testing.assert_frame_equal(X, before[1])
