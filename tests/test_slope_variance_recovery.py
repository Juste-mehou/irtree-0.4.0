"""Recovery of an estimated slope variance under a LogNormal slope prior (slow).

Before the fix, the slope-variance update scored LogNormal slopes with a
Normal density on a, so the variance went to about E[a^2] (1.76 here, 95%
interval 0.99-3.27, for a true Var(log a) of 0.24). Scored on log a, it
recovers the truth.
"""
import contextlib
import io

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import norm

import irtree
from irtree import InvGammaPrior, LogNormalPrior

pytestmark = pytest.mark.slow


def test_lognormal_slope_variance_is_recovered():
    rng = np.random.default_rng(11)
    P, I = 1500, 40
    theta1, theta2 = rng.normal(0, 1, P), rng.normal(0, 1, P)
    a = np.exp(rng.normal(0, 0.5, I))
    truth = float(np.var(np.log(a)))
    b1, b2 = rng.normal(1.5, 0.5, I), rng.normal(0, 1, I)
    engaged = rng.random((P, I)) < norm.cdf(theta1[:, None] - b1)
    correct = rng.random((P, I)) < expit(a * (theta2[:, None] - b2))
    Y = np.where(~engaged, 1, np.where(correct, 3, 2)).astype(float)
    spec = irtree.disengagement_tree()
    nodes = [irtree.make_node("rasch"), irtree.make_node("logit-2pl")]
    pr = irtree.build_default_priors(spec, nodes)
    pr.set("a", LogNormalPrior(mean=0.0, variance=InvGammaPrior(2.0, 0.5)), node=2, force=True)
    with contextlib.redirect_stdout(io.StringIO()):
        fit = irtree.irtree_fit(irtree.expand_data(Y, spec, categories_start=1), spec, nodes,
                                priors=pr, n_iter=1500, n_warmup=500, warmup_mode="fixed",
                                n_chains=2, progress=False, seed=5)
    arr, names = fit.draws_array()
    v = arr[..., next(i for i, n in enumerate(names) if n.startswith("a.variance"))].ravel()
    lo, hi = np.quantile(v, [0.025, 0.975])
    assert lo < truth < hi
    assert hi < 0.9                     # the old target sat near 1.8
