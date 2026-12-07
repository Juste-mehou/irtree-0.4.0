"""categories_start has no default in expand_data, load_data and irtree_fit.

A wrong value is caught only when it pushes an observed code out of range.
When the lowest or highest category never occurs in the data, both settings
are accepted and every response is read one category off, so the value must
be stated.
"""
import numpy as np
import pandas as pd
import pytest

import irtree

pytestmark = pytest.mark.fast

SPEC = irtree.disengagement_tree(binary=True)          # 3 categories


def _wide(Y):
    df = pd.DataFrame(Y, columns=[f"i{j}" for j in range(Y.shape[1])])
    df.insert(0, "person_id", range(Y.shape[0]))
    return df


def test_why_it_is_required_both_settings_accepted_when_top_category_absent():
    # Codes 1 and 2 only: valid as 1-based (categories 1, 2) and as 0-based
    # (categories 2, 3).  Neither raises, yet they are different data.
    Y = np.array([[1, 2, 2], [2, 1, 1]], dtype=float)
    one = irtree.expand_data(Y, SPEC, categories_start=1)
    zero = irtree.expand_data(Y, SPEC, categories_start=0)
    assert not np.array_equal(one.Y_star[0], zero.Y_star[0])


def test_expand_data_requires_it():
    Y = np.array([[1, 2, 3], [3, 2, 1]], dtype=float)
    with pytest.raises(TypeError, match="categories_start is required"):
        irtree.expand_data(Y, SPEC)
    irtree.expand_data(Y, SPEC, categories_start=1)        # explicit value works
    irtree.expand_data(Y - 1, SPEC, 0)                     # positional still works


def test_load_data_requires_it_before_reading():
    with pytest.raises(TypeError, match="categories_start is required"):
        # The path does not exist: the argument check must come first.
        irtree.load_data("no_such_file.csv", spec=SPEC)
    df = _wide(np.array([[1, 2, 3], [3, 2, 1]]))
    d = irtree.load_data(df, spec=SPEC, categories_start=1, verbose=False)
    assert d.Y_star[0].shape == (2, 3)


def test_irtree_fit_requires_it_for_a_raw_matrix_only():
    Y = np.array([[1, 2, 3], [3, 2, 1]], dtype=float)
    nodes = [irtree.make_node("rasch"), irtree.make_node("rasch")]
    with pytest.raises(TypeError, match="categories_start is required"):
        irtree.irtree_fit(Y, SPEC, nodes, n_iter=5, n_chains=1)
    # A PreparedData already carries the expansion; no argument needed.
    data = irtree.expand_data(Y, SPEC, categories_start=1)
    fit = irtree.irtree_fit(data, SPEC, nodes, n_iter=60, n_warmup=20,
                            warmup_mode="fixed", n_chains=1, progress=False)
    assert fit is not None


def test_bad_value_still_rejected():
    Y = np.array([[1, 2, 3]], dtype=float)
    with pytest.raises(ValueError, match="must be 0 or 1"):
        irtree.expand_data(Y, SPEC, categories_start=2)
