"""Correlation groups do not overlap, and a fixed correlation fits its block."""
import warnings

import numpy as np
import pytest

import irtree
from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.priors import FixedCorrelation, NormalPrior

NAN = np.nan
FOUR = irtree.IRTreeSpec(mapping=np.array([
    [0, NAN, NAN, NAN], [1, 0, NAN, NAN], [1, 1, 0, NAN], [1, 1, 1, 0], [1, 1, 1, 1.0]]))
THREE = irtree.IRTreeSpec(mapping=np.array([[0, NAN, NAN], [1, 0, NAN], [1, 1, 0], [1, 1, 1.0]]))


def _nodes(kind, R):
    return [irtree.make_node(kind) for _ in range(R)]


@pytest.mark.fast
@pytest.mark.parametrize("name, kind", [("b_corr", "rasch"), ("a_corr", "2pl")])
@pytest.mark.parametrize("groups, share", [
    ([[1, 2], [2, 3]], None), ([[1, 2], [1, 2]], None), ([[1, 2], [3, 4]], [[2, 3]]),
])
def test_overlapping_groups_are_refused(name, kind, groups, share):
    kw = {name: groups}
    if share:
        kw[name[0] + "_shared"] = share                       # nodes 2 and 3 are one parameter
    with pytest.raises(ValueError, match="must not overlap"):
        Constraints(**kw).validate(FOUR, _nodes(kind, 4))


@pytest.mark.fast
def test_separate_groups_are_accepted_and_give_their_correlations():
    con = Constraints(b_corr=[[1, 3], [2, 4]])
    nodes = _nodes("rasch", 4)
    con.validate(FOUR, nodes)
    pr = irtree.build_default_priors(FOUR, nodes)
    pr.set("b", NormalPrior(0, 1.0))
    pr.set("b.correlation", FixedCorrelation(0.8))
    res = _run(FOUR, nodes, pr, con, shape=(3, 8), n_iter=3000)
    b = [res.chain[:, [k for k, n in enumerate(res.param_names) if n.startswith(f"b_{r}_")]].ravel() for r in (1, 2, 3, 4)]
    C = np.corrcoef(b)
    assert abs(C[0, 2] - 0.8) < 0.05 and abs(C[1, 3] - 0.8) < 0.05
    assert abs(C[0, 1]) < 0.05 and abs(C[2, 3]) < 0.05


def _run(spec, nodes, pr, con=None, shape=(3, 4), n_iter=600):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = expand_data(np.full(shape, NAN), spec, categories_start=0)
        return irtree.run_chain(d, nodes, pr, spec=spec, constraints=con, n_iter=n_iter, n_warmup=100,
                                warmup_mode="fixed", seed=2, progress=False)


@pytest.mark.fast
def test_scalar_correlation_must_fit_the_size_of_the_block():
    nodes = _nodes("rasch", 3)
    pr = irtree.build_default_priors(THREE, nodes)
    pr.set("theta.correlation", FixedCorrelation(-0.6))
    with pytest.raises(ValueError, match="greater than -0.5"):
        _run(THREE, nodes, pr)
    _run(THREE, nodes, pr, Constraints(theta_corr=[[1, 2]]))                  # possible for two traits
    pr = irtree.build_default_priors(THREE, nodes)
    pr.set("b.correlation", FixedCorrelation(-0.6))
    with pytest.raises(ValueError, match="greater than -0.5"):
        _run(THREE, nodes, pr, Constraints(b_corr=[[1, 2, 3]]))
    _run(THREE, nodes, pr, Constraints(b_corr=[[1, 2]]))


@pytest.mark.fast
def test_fixed_matrix_must_fit_its_block():
    nodes = _nodes("rasch", 3)
    pr = irtree.build_default_priors(THREE, nodes)
    two, three = [[1, 0.5], [0.5, 1]], np.full((3, 3), 0.8) + 0.2 * np.eye(3)
    with pytest.raises(ValueError, match="3 x 3"):
        pr.set("theta.correlation", FixedCorrelation(two))
    with pytest.raises(ValueError, match="positive definite|positive-definite"):
        FixedCorrelation([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])     # a nested list is checked too
    pr.set("theta.correlation", FixedCorrelation(three))
    _run(THREE, nodes, pr)                                                    # all traits in one block
    with pytest.raises(ValueError, match="not in the same theta_corr block"):
        _run(THREE, nodes, pr, Constraints(theta_corr=[[1, 2]]))
    block = np.array([[1, 0.8, 0], [0.8, 1, 0], [0, 0, 1.0]])
    pr.set("theta.correlation", FixedCorrelation(block))
    _run(THREE, nodes, pr, Constraints(theta_corr=[[1, 2]]))
    pr.set("b.correlation", FixedCorrelation(three))
    with pytest.raises(ValueError, match="2 x 2"):
        _run(THREE, nodes, pr, Constraints(b_corr=[[1, 2]]))
