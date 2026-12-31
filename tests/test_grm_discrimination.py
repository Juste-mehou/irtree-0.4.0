"""Polytomous probit GRM with discriminations: the joint Cowles step.

With discriminations the cut points of the latent response are a_i tau_ik,
so given Z the discrimination and the thresholds pin each other.  The node is
still augmented: (a_i, tau_i) move by Metropolis-Hastings with Z integrated
out, Z is redrawn from N(a_i(theta + offset), 1) truncated to
(a_i tau_m, a_i tau_m+1], and the thresholds are drawn exactly given Z / a_i.
theta and the coefficients keep their exact latent-regression updates.

Checks:
  * the latent responses and the exact threshold draw use a_i tau as cut
    points (fast);
  * a or thresholds shared / correlated across nodes stay on the MH path,
    on run-local copies (fast);
  * the composite kernel reproduces p(a, tau | Y, theta) on a grid (slow);
  * whole-model posteriors agree with the MH path within Monte-Carlo error,
    with an item covariate (interweaving and location move active) (slow);
  * a common discrimination is recovered (slow).
"""
import warnings

import numpy as np
import pytest
from scipy.stats import chi2, norm

import irtree
from irtree import gibbs_samplers as gs
from irtree import mcmc_sampler as ms
from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.diagnostics import ess
from irtree.priors import TruncNormalPrior


def _simulate(seed, P=400, I=5, M=4, q_effect=None, common_a=None):
    rng = np.random.default_rng(seed)
    spec = irtree.IRTreeSpec(mapping=np.arange(M, dtype=float)[:, None])
    th = rng.normal(size=P)
    a = np.full(I, common_a) if common_a is not None else rng.uniform(0.6, 2.0, I)
    tau = np.sort(rng.normal(0, 0.8, (I, M - 1)), axis=1) + np.linspace(-0.6, 0.6, M - 1)
    q = rng.normal(size=(I, 1)) if q_effect is not None else None
    s = q[:, 0] * q_effect if q_effect is not None else np.zeros(I)
    Z = a[None] * (th[:, None] + s[None]) + rng.normal(size=(P, I))
    Y = (Z[:, :, None] > (a[:, None] * tau)[None]).sum(-1)
    d = expand_data(Y + 1, spec, categories_start=1, Q=q)
    return spec, d, a, tau


# --------------------------------------------------------------------------
# Fast: the cut points carry a
# --------------------------------------------------------------------------

@pytest.mark.fast
def test_latent_responses_use_scaled_cut_points():
    rng = np.random.default_rng(0)
    P, I, M = 400, 3, 4
    theta = rng.normal(size=P)
    a = np.array([0.5, 1.0, 2.5])
    tau = np.array([[-1.0, 0.0, 1.0], [-0.5, 0.2, 0.9], [-1.2, -0.1, 0.4]])
    Y = rng.integers(0, M, size=(P, I))
    T = np.ones((P, I), bool)
    ri, ci = np.where(T)
    Z = gs.sample_Z_grm(Y, theta, tau, T, ri, ci, M, rng, a=a)
    cuts = np.concatenate([np.full((I, 1), -np.inf), a[:, None] * tau,
                           np.full((I, 1), np.inf)], axis=1)
    lo = cuts[np.arange(I)[None, :], Y]
    hi = cuts[np.arange(I)[None, :], Y + 1]
    assert np.all((Z > lo) & (Z <= hi))
    # a = 1 reproduces the draw without a (same stream, same values).
    Z1 = gs.sample_Z_grm(Y, theta, tau, T, ri, ci, M, np.random.default_rng(5),
                         a=np.ones(I))
    Z0 = gs.sample_Z_grm(Y, theta, tau, T, ri, ci, M, np.random.default_rng(5))
    np.testing.assert_allclose(Z1, Z0)


@pytest.mark.fast
def test_exact_threshold_draw_is_bounded_by_z_over_a():
    rng = np.random.default_rng(1)
    P, I, M = 300, 2, 3
    a = np.array([0.7, 1.8])
    tau = np.array([[-0.4, 0.6], [-0.8, 0.3]])
    theta = rng.normal(size=P)
    Y = rng.integers(0, M, size=(P, I))
    T = np.ones((P, I), bool)
    ri, ci = np.where(T)
    Z = gs.sample_Z_grm(Y, theta, tau, T, ri, ci, M, rng, a=a)
    for _ in range(50):
        new = gs.gibbs_thresholds_grm(Z, Y, T, ri, ci, M, rng, old_thresholds=tau,
                                      mu_0=0.0, tau2=4.0, a=a)
        for i in range(I):
            zi = Z[:, i] / a[i]
            for k in range(M - 1):
                assert zi[Y[:, i] == k].max() <= new[i, k] < zi[Y[:, i] == k + 1].min()
        tau = new


@pytest.mark.fast
def test_shared_or_correlated_discriminating_grm_stays_on_mh():
    spec = irtree.IRTreeSpec(mapping=np.array(
        [[0., np.nan], [1., 0.], [2., 0.], [3., 1.], [3., 2.]]))
    def nodes():
        return [irtree.GRMNode(n_outcomes=3, discrimination=True),
                irtree.GRMNode(n_outcomes=3, discrimination=True)]
    own = ms._route_grm_discrimination(nodes(), None, 2)
    assert all(nm.augmentable for nm in own)
    for con in (Constraints(a_shared=[[1, 2]]), Constraints(b_shared=[[1, 2]])):
        orig = nodes()
        routed = ms._route_grm_discrimination(orig, con, 2)
        assert not any(nm.augmentable for nm in routed)
        assert all(nm.augmentable for nm in orig)       # caller's objects untouched
    mixed = irtree.GRMNode(pseudo_item_outcomes=np.array([2, 3, 3]), discrimination=True)
    assert not mixed.augmentable
    assert not irtree.GRMNode(n_outcomes=3, discrimination=True, link="logit").augmentable
    del spec


# --------------------------------------------------------------------------
# Slow: the kernel targets p(a, tau | Y, theta)
# --------------------------------------------------------------------------

@pytest.mark.slow
def test_joint_cowles_kernel_targets_the_posterior():
    """theta fixed, one item: Cowles step for tau, MH for a (Z integrated
    out), Z given (a, tau), exact tau given Z / a, against a 3-D grid."""
    rng = np.random.default_rng(3)
    P, M = 20, 3
    theta = rng.normal(0, 1, P)
    a_true, tau_true = 1.5, np.array([-0.4, 0.5])
    Zt = a_true * theta + rng.normal(size=P)
    Y = (Zt[:, None] > a_true * tau_true[None]).sum(1)[:, None].astype(float)
    T = np.ones_like(Y, bool)
    ri, ci = np.where(T)
    nm = irtree.GRMNode(n_outcomes=M, discrimination=True)
    mu0, tau2 = 0.0, 1.5
    prior_a = TruncNormalPrior(mean=1.0, variance=0.5, lower=0.0)
    sc = ms._threshold_proposal_scale([Y], [T], M - 1)

    a = np.array([1.0])
    tau = np.array([[-0.5, 0.5]])
    n = 50000
    draws = np.empty((n, 3))
    for t in range(n):
        def col_ll(Tm, a=a):
            return nm.log_prob(Y, theta, Tm, a_r=a).sum(axis=0)
        tau, _ = ms._mh_ordered_thresholds(tau, col_ll, mu0, tau2, 1.0, rng, scale=sc)
        a, _ = ms._mh_logit_discrimination(nm, Y, T, theta, tau, a, None, None,
                                           prior_a, 0.6, rng)
        Z = gs.sample_Z_grm(Y, theta, tau, T, ri, ci, M, rng, a=a)
        tau = gs.gibbs_thresholds_grm(Z, Y, T, ri, ci, M, rng, old_thresholds=tau,
                                      mu_0=mu0, tau2=tau2, a=a)
        draws[t] = (a[0], tau[0, 0], tau[0, 1])
    draws = draws[2000:]

    ga = np.linspace(0.02, 4.0, 100)
    gt = np.linspace(-4.0, 4.0, 161)
    A, T0, T1 = np.meshgrid(ga, gt, gt, indexing="ij")
    logp = (-0.5 * (A - 1.0) ** 2 / 0.5
            + norm.logpdf(T0, mu0, np.sqrt(tau2)) + norm.logpdf(T1, mu0, np.sqrt(tau2)))
    for p in range(P):
        F0 = norm.cdf(A * (theta[p] - T0))
        F1 = norm.cdf(A * (theta[p] - T1))
        pr = {0: 1 - F0, 1: F0 - F1, 2: F1}[int(Y[p, 0])]
        logp = logp + np.log(np.clip(pr, 1e-300, None))
    logp = np.where(T0 < T1, logp, -np.inf)
    w = np.exp(logp - logp.max())
    w /= w.sum()
    grid = np.stack([A, T0, T1])
    m = np.array([np.sum(w * g) for g in grid])
    sd = np.sqrt([np.sum(w * (g - mm) ** 2) for g, mm in zip(grid, m, strict=True)])

    e = np.array([ess(draws[:, j])[0] for j in range(3)])
    mcse = draws.std(0) / np.sqrt(e)
    assert np.all(np.abs(draws.mean(0) - m) < 4 * mcse + 0.01), (draws.mean(0), m, mcse)
    np.testing.assert_allclose(draws.std(0), sd, rtol=0.08)


# --------------------------------------------------------------------------
# Slow: whole model, against the MH path
# --------------------------------------------------------------------------

def _run(spec, d, joint, seeds, n_iter, **nkw):
    warnings.filterwarnings("ignore")
    nm = irtree.GRMNode(n_outcomes=4, discrimination=True, **nkw)
    if not joint:
        nm._joint_cowles = False                 # the former MH path
    pr = irtree.build_default_priors(spec, [nm])
    res = [irtree.run_chain(d, [nm], pr, n_iter=n_iter, seed=s, spec=spec,
                            progress=False) for s in seeds]
    return res


def _pooled(res):
    chs = [r.chain.astype(float) for r in res]
    ch = np.concatenate(chs)
    e = np.array([sum(ess(c[:, j])[0] for c in chs) for j in range(ch.shape[1])])
    return ch.mean(0), ch.std(0) / np.sqrt(np.maximum(e, 1.0)), e


@pytest.mark.slow
def test_joint_path_agrees_with_the_mh_path():
    spec, d, a, tau = _simulate(3, q_effect=0.5)
    rj = _run(spec, d, True, (1, 2), 5000, item_covariates=True)
    rm = _run(spec, d, False, (1, 2), 5000, item_covariates=True)
    names = rj[0].param_names
    assert names == rm[0].param_names
    mj, sj, ej = _pooled(rj)
    mm, sm, em = _pooled(rm)
    z = (mj - mm) / np.sqrt(sj ** 2 + sm ** 2)
    for prefix in ("a_", "b_", "kappa_", "theta_"):
        idx = [i for i, n in enumerate(names) if n.startswith(prefix)]
        # Two correct samplers exceed this limit once in 10,000 runs.  A fixed 1.6
        # is exceeded in 2% of them with 5 slopes.
        limit = max(1.6, np.sqrt(chi2.ppf(0.9999, len(idx)) / len(idx)))
        assert np.sqrt(np.mean(z[idx] ** 2)) < limit, (prefix, z[idx])
        assert np.max(np.abs(z[idx])) < 4.5, (prefix, z[idx])
    # theta is exact on the joint path and MH on the other.
    assert "theta_mh_0" not in rj[0].accept_rates
    assert "theta_mh_0" in rm[0].accept_rates
    assert 0.2 < rj[0].accept_rates["a_mh_0"] < 0.7
    th = [i for i, n in enumerate(names) if n.startswith("theta_")]
    assert np.median(ej[th]) > np.median(em[th])
    # and the slopes are recovered
    ac = [i for i, n in enumerate(names) if n.startswith("a_")]
    assert np.sqrt(np.mean((mj[ac] - a) ** 2)) < 0.25


@pytest.mark.slow
def test_shared_discrimination_runs_on_the_mh_path():
    """a shared by two discriminating GRM nodes: run_chain routes both nodes
    to the MH path, and the shared a is updated there."""
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(5)
    P, I = 500, 6
    spec = irtree.IRTreeSpec(mapping=np.array(
        [[0., np.nan], [1., np.nan], [2., 0.], [2., 1.], [2., 2.]]))
    a = rng.uniform(0.8, 1.8, I)
    tau = np.sort(rng.normal(0, 0.6, (I, 2)), axis=1) + np.array([-0.4, 0.4])

    def grm(th):
        Z = a[None] * th[:, None] + rng.normal(size=(P, I))
        return (Z[:, :, None] > (a[:, None] * tau)[None]).sum(-1)

    y1 = grm(rng.normal(size=P))
    Y = np.where(y1 < 2, y1, 2 + grm(rng.normal(size=P))) + 1
    d = expand_data(Y, spec, categories_start=1)
    nodes = [irtree.GRMNode(n_outcomes=3, discrimination=True),
             irtree.GRMNode(n_outcomes=3, discrimination=True)]
    pr = irtree.build_default_priors(spec, nodes)
    res = irtree.run_chain(d, nodes, pr, n_iter=2000, seed=1, spec=spec, progress=False,
                           constraints=Constraints(a_shared=[[1, 2]]))
    assert all(nm.augmentable for nm in nodes)           # caller's nodes untouched
    assert "theta_mh_0" in res.accept_rates               # MH path
    ac = [i for i, n in enumerate(res.param_names) if n.startswith("a_")]
    A = res.chain[:, ac].astype(float)
    assert np.all(A.std(0) > 0)
    assert np.sqrt(np.mean((A.mean(0) - a) ** 2)) < 0.3


@pytest.mark.slow
def test_common_discrimination_is_recovered():
    spec, d, a, tau = _simulate(4, P=600, common_a=1.6)
    res = _run(spec, d, True, (1,), 3000, common_discrimination=True)[0]
    ac = [i for i, n in enumerate(res.param_names) if n.startswith("a_")]
    A = res.chain[:, ac].astype(float)
    assert np.allclose(A, A[:, :1])                      # one slope, stored per item
    assert abs(A[:, 0].mean() - 1.6) < 0.15
