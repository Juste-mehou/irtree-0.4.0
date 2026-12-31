"""Identifiability probes: a covariate effect and the parameter on its axis.

When a coefficient does not recover, the draw can be wrong, the model may not
separate it from its partner, or the sampler may not mix.  The probes tell
these apart (TESTING.md Section 5): hold the partner at the truth, then free
it, and compare with the exact posterior derived from the model.  Notebook 30
is the inspectable form.
"""
import warnings

import numpy as np
import pytest

import irtree
import irtree.gibbs_samplers as gs
import tests._harness as h
from irtree.data_prep import expand_data

TRUE = np.array([0.5, -0.4])


def _item_data(P=400, I=30, seed=1):
    rng = np.random.default_rng(seed)
    theta, b, Q = rng.normal(size=P), rng.normal(0, 0.7, I), rng.normal(size=(I, 2))
    Z = rng.normal(theta[:, None] - b + Q @ TRUE, 1.0)
    return theta, b, Q, Z, np.ones((P, I), bool)


def _alternate_kappa(data, tau2_b, start=(0.0, 0.0), fix_b=False, n_iter=500, burn=200, seed=7):
    """Posterior mean of kappa from the plain two-block sampler: b | kappa, kappa | b."""
    theta, b, Q, Z, T = data
    row, col = h.relevant_index(T)
    rng, kappa, kept = np.random.default_rng(seed), np.array(start, float), []
    for it in range(n_iter):
        if not fix_b:
            b = gs.gibbs_b(Z - Q @ kappa, theta, tau2_b, T, row, col, rng)
        kappa = gs.gibbs_coef_pooled("q", [0], [Z - (theta[:, None] - b)], [T], [None], Q, 4.0, rng)
        if it >= burn:
            kept.append(kappa)
    return np.mean(kept, axis=0)


def _exact_kappa(data, tau2_b):
    theta, _b, Q, Z, T = data
    mean, V = h.analytic_kappa_marginal(Z, theta, T, Q, tau2_b=tau2_b, tau2_kappa=4.0)
    return mean, np.sqrt(np.diag(V))


def test_kappa_recovers_when_the_locations_are_known():
    assert np.abs(_alternate_kappa(_item_data(), 4.0, fix_b=True) - TRUE).max() < 0.05


def test_kappa_is_identified_but_the_plain_sampler_does_not_mix():
    """The exact posterior sits near the truth, while the two-block sampler
    stays where it starts: a mixing failure, not a missing identification."""
    data = _item_data(P=1500, seed=2)
    mean, sd = _exact_kappa(data, 4.0)
    assert np.all(np.abs(mean - TRUE) < 3 * sd)
    low, high = (_alternate_kappa(data, 4.0, start=s) for s in ((0.0, 0.0), (2.0, 2.0)))
    assert np.abs(low - high).max() > 1.0


def test_plain_sampler_reaches_the_exact_answer_under_a_tight_location_prior():
    """A short ridge is crossed quickly, so both methods agree."""
    data = _item_data(P=100, seed=3)
    mean, sd = _exact_kappa(data, 0.02)
    assert np.abs(_alternate_kappa(data, 0.02, n_iter=3000) - mean).max() < 0.35 * sd.min()


def test_beta_recovers_with_the_traits_known_and_free():
    """beta has P persons behind it, so theta cannot absorb it."""
    rng = np.random.default_rng(4)
    P, I = 500, 8
    X = rng.normal(size=(P, 2))
    theta0, b = rng.normal(size=P), rng.normal(0, 0.7, I)
    Z = rng.normal((theta0 + X @ TRUE)[:, None] - b, 1.0)
    T = np.ones((P, I), bool)
    # exact: person means of Z + b regressed on X, with theta integrated out
    w = 1.0 / (1.0 + 1.0 / I)
    V = np.linalg.inv(np.eye(2) / 4.0 + w * X.T @ X)
    exact = V @ (w * X.T @ (Z + b).mean(axis=1))
    for free in (False, True):
        beta, theta, kept = np.zeros(2), theta0, []
        for it in range(4000 if free else 300):
            if free:
                S = (Z + b).sum(axis=1) - I * (X @ beta)
                theta = gs.gibbs_theta_correlated(S[:, None], np.full((P, 1), float(I)), np.eye(1), rng)[:, 0]
            beta = gs.gibbs_coef_pooled("x", [0], [Z - (theta[:, None] - b)], [T], [None], X, 4.0, rng)
            if it >= 100:
                kept.append(beta)
        est = np.mean(kept, axis=0)
        assert np.abs(est - TRUE).max() < 0.12
        if free:
            assert np.abs(est - exact).max() < 0.5 * np.sqrt(np.diag(V)).min()


def test_gamma_recovers_with_traits_and_locations_known_and_free():
    """gamma varies within persons and within items, so neither absorbs it."""
    rng = np.random.default_rng(5)
    P, I = 400, 20
    W = rng.normal(size=(P, I, 2))
    theta0, b0 = rng.normal(size=P), rng.normal(0, 0.7, I)
    Z = rng.normal(theta0[:, None] - b0 + W @ TRUE, 1.0)
    T = np.ones((P, I), bool)
    row, col = h.relevant_index(T)
    for free in (False, True):
        gamma, theta, b, kept = np.zeros(2), theta0, b0, []
        for it in range(400):
            if free:
                R = Z - W @ gamma
                b = gs.gibbs_b(R, theta, 1.0, T, row, col, rng)
                theta = gs.gibbs_theta_correlated((R + b).sum(axis=1)[:, None], np.full((P, 1), float(I)),
                                                  np.eye(1), rng)[:, 0]
            gamma = gs.gibbs_coef_pooled("w", [0], [Z - (theta[:, None] - b)], [T], [None], W, 4.0, rng)
            if it >= 100:
                kept.append(gamma)
        assert np.abs(np.mean(kept, axis=0) - TRUE).max() < 0.05


@pytest.mark.slow
def test_wider_location_priors_stall_the_plain_sampler():
    """The gap to the exact posterior closes as the ridge shortens."""
    data = _item_data(P=2000, I=40, seed=3)
    gaps = [np.abs(_alternate_kappa(data, t, n_iter=1200, burn=400, seed=11) - _exact_kappa(data, t)[0]).max()
            for t in (4.0, 0.05)]
    assert gaps[0] > 0.2 and gaps[1] < 0.05


@pytest.mark.slow
def test_run_chain_recovers_kappa_with_free_locations():
    """Interweaving moves kappa and b together, so the package's sampler finds
    what the plain one cannot: the regression of the item shifts on Q."""
    rng = np.random.default_rng(12)
    P, I = 500, 30
    Q, b1 = rng.normal(size=(I, 2)), rng.normal(0, 0.7, I)
    spec = irtree.disengagement_tree(binary=True)
    Y = h.simulate_irtree(spec, [dict(theta=rng.normal(size=P), b=b1, offset=np.tile(Q @ TRUE, (P, 1))),
                                 dict(theta=rng.normal(size=P), b=rng.normal(size=I))], P, I, rng)
    nodes = [irtree.ProbitRaschNode(item_covariates=True), irtree.ProbitRaschNode()]
    means = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in (1, 2):
            res = irtree.run_chain(expand_data(Y, spec, categories_start=1, Q=Q), nodes,
                                   irtree.build_default_priors(spec, nodes), n_iter=2500, seed=seed,
                                   spec=spec, progress=False)
            draws = res.chain[:, [n.startswith("kappa_") for n in res.param_names]].astype(float)
            lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
            assert np.all((lo <= TRUE) & (TRUE <= hi))
            means.append(draws.mean(axis=0))
    target = np.linalg.lstsq(np.column_stack([np.ones(I), Q]), Q @ TRUE - b1, rcond=None)[0][1:]
    assert np.abs(means[0] - means[1]).max() < 0.05
    assert np.abs(means[0] - target).max() < 0.15
