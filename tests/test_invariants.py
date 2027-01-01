"""Axis 1, invariants: rules that hold for any data and need no known answer.

Finite likelihoods, NaN only where a cell is irrelevant, a consistent cache,
Metropolis-Hastings blocks that move, polytomous nodes that run, and chains
that repeat with their seed (TESTING.md Section 2).  Notebook 20 is the
inspectable form.
"""
import warnings

import numpy as np
import pytest

import irtree
import irtree.gibbs_samplers as gs
import irtree.likelihood as lk
import tests._harness as h
from irtree.data_prep import expand_data

P, I = 60, 8


def _data(binary=True, seed=0):
    """Two-node disengagement data; the second node has 2 or 3 outcomes."""
    rng = np.random.default_rng(seed)
    spec = irtree.disengagement_tree(binary=binary)
    b2 = rng.normal(size=I) if binary else np.sort(rng.normal(size=(I, 2)), axis=1)
    Y = h.simulate_irtree(spec, [dict(theta=rng.normal(size=P), b=rng.normal(0.5, 0.7, I)),
                                 dict(theta=rng.normal(size=P), b=b2)], P, I, rng,
                          node_types=["binary", "binary" if binary else "grm"])
    return expand_data(Y, spec, categories_start=1), spec


def _chain(data, spec, kinds, seed=1, n_iter=40, n_warmup=10):
    nodes = [irtree.make_node(k) if isinstance(k, str) else k for k in kinds]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return irtree.run_chain(data, nodes, irtree.build_default_priors(spec, nodes), spec=spec,
                                n_iter=n_iter, n_warmup=n_warmup, warmup_mode="fixed", seed=seed,
                                progress=False)


BINARY = ["rasch", "2pl", "3pl", "logit-rasch", "logit-2pl", "logit-3pl"]


def _parameters(node, n_out=2):
    b = np.zeros(I) if n_out == 2 else np.tile([-0.5, 0.5], (I, 1))
    return b, np.ones(I) if node.has_discrimination else None, \
        np.full(I, 0.2) if node.has_guessing else None


@pytest.mark.parametrize("kind", BINARY)
def test_log_prob_is_finite_in_every_relevant_cell(kind):
    """An irrelevant cell may be NaN: its response is NaN."""
    data, _ = _data()
    node = irtree.make_node(kind)
    lp = node.log_prob(data.Y_star[1], np.zeros(P), *_parameters(node))
    assert not data.T[1].all()
    h.assert_finite(lp[data.T[1]], kind)


@pytest.mark.parametrize("kind", BINARY)
def test_node_likelihood_selects_the_relevant_cells(kind):
    """The mask selects cells.  Multiplying by it would give 0 * NaN = NaN."""
    data, _ = _data()
    node = irtree.make_node(kind)
    b, a, c = _parameters(node)
    total = lk.log_node_lik(data.Y_star[1], data.T[1], np.zeros(P), b, node, a_r=a, c_r=c)
    lp = node.log_prob(data.Y_star[1], np.zeros(P), b, a, c)
    assert np.isclose(total, lp[data.T[1]].sum())


@pytest.mark.parametrize("node", [irtree.GRMNode(3), irtree.GRMNode(3, link="logit"),
                                  irtree.GPCMNode(3), irtree.PCMNode(3)], ids=lambda n: repr(n)[:30])
def test_polytomous_nodes_run(node):
    """int(NaN) as an index into the category probabilities used to crash."""
    data, spec = _data(binary=False)
    res = _chain(data, spec, ["rasch", node])
    assert res.chain.shape[0] == 30
    h.assert_finite(res.chain, "chain")
    h.assert_finite(res.log_lik_trace, "log-likelihood")


@pytest.mark.parametrize("kind", BINARY)
def test_binary_chains_are_finite(kind):
    data, spec = _data()
    res = _chain(data, spec, ["rasch", kind])
    h.assert_finite(res.chain, "chain")
    h.assert_finite(res.log_lik_trace, "log-likelihood")


def test_cache_total_is_the_sum_and_recompute_is_local():
    data, _ = _data()
    nodes = [irtree.make_node("rasch")] * 2
    theta, b = [np.zeros(P)] * 2, [np.zeros(I)] * 2
    cache = lk.init_cache(data, theta, b, nodes)
    before = cache.node_logliks.copy()
    assert np.isclose(cache.total, before.sum())
    lk.recompute_node(cache, 1, data, np.full(P, 0.7), b[1], nodes[1])
    assert cache.node_logliks[0] == before[0]
    assert cache.node_logliks[1] != before[1]
    assert np.isclose(cache.total, cache.node_logliks.sum())


def test_every_metropolis_block_moves():
    """A block stuck at 0% acceptance returns numbers that never change."""
    data, spec = _data(seed=2)
    res = _chain(data, spec, ["rasch", "logit-3pl"], n_iter=400, n_warmup=200)
    assert {k.split("_mh")[0] for k in res.accept_rates} >= {"theta", "b", "a", "c"}
    assert all(0.0 < rate <= 1.0 for rate in res.accept_rates.values()), res.accept_rates


def test_chain_repeats_with_its_seed_and_changes_with_another():
    data, spec = _data(seed=3)
    one, same, other = (_chain(data, spec, ["2pl", "logit-2pl"], seed=s) for s in (5, 5, 6))
    h.assert_bitwise(one.chain, same.chain, "same seed")
    assert not np.array_equal(one.chain, other.chain)


def test_no_slope_equals_a_slope_of_one():
    rng = np.random.default_rng(4)
    theta, b, Z = rng.normal(size=P), rng.normal(size=I), rng.normal(size=(P, I))
    T = h.random_relevance(P, I, 0.2, rng)
    row, col = h.relevant_index(T)
    Y = (Z > 0).astype(float)

    def pair(fn):
        return [fn(a, np.random.default_rng(9)) for a in (None, np.ones(I))]

    h.assert_close_roundoff(*pair(lambda a, r: gs.gibbs_b(Z, theta, 2.0, T, row, col, r, a=a)), label="b")
    h.assert_close_roundoff(*pair(lambda a, r: gs.sample_Z(Y, theta, b, T, row, col, r, a=a)[row, col]),
                            label="Z")
