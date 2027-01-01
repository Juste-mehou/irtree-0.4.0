"""Item coefficients at mixed nodes: the interweaving step for kappa and the
locations covers the binary and the polytomous items (issue #30)."""
import warnings

import numpy as np
import pytest

import irtree
import irtree.mcmc_sampler as ms
from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.diagnostics import ess
from irtree.priors import (
    FixedCorrelation,
    InverseWishartPrior,
    LKJPrior,
    NormalPrior,
    TruncNormalPrior,
)

THREE = irtree.IRTreeSpec(mapping=np.array([[0.0], [1.0], [2.0]]))
NINE = irtree.IRTreeSpec(mapping=np.array([[k // 3, k % 3] for k in range(9)], float))


def _run(Y, Q, nodes, sets=(), spec=THREE, con=None, n_iter=900, n_warmup=300, seed=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = irtree.build_default_priors(spec, nodes)
        for name, prior in sets:
            pr.set(name, prior)
        d = expand_data(Y, spec, categories_start=0, Q=Q)
        res = irtree.run_chain(d, nodes, pr, spec=spec, constraints=con, n_iter=n_iter,
                               n_warmup=n_warmup, warmup_mode="fixed", seed=seed, progress=False)
    return res, lambda name: res.chain[:, res.param_names.index(name)].astype(float)


def _responses(rng, P, formats, q, kappa):
    """Latent responses of a Rasch-type node, scored in two or three categories."""
    I = len(formats)
    z = (rng.normal(size=(P, 1)) - rng.normal(0, 0.7, I) + kappa * (q - q.mean())
         + rng.normal(size=(P, I)))
    return np.where(formats == 3, (z > -0.6) + 1.0 * (z > 0.6), z > 0).astype(float)


@pytest.mark.parametrize("kind, kw, extra", [
    ("grm", {}, ()),
    ("pcm", {}, ()),
    ("grm", {"discrimination": True}, [("a", TruncNormalPrior(1.0, 0.1, lower=0.0))]),
])
def test_item_coefficient_mixes_at_a_mixed_node(kind, kw, extra):
    """The covariate is far from centred, so kappa, the locations and their two
    means form a long ridge.  Without the step its chain drifted."""
    rng = np.random.default_rng(4)
    formats = np.array([2, 3] * 6)
    q = rng.normal(3, 1, 12)
    Y = _responses(rng, 200, formats, q, 1.0)
    node = irtree.node(kind, item_cov=True, pseudo_item_outcomes=formats, **kw)
    _res, draws = _run(Y, q[:, None], [node], extra)
    assert ess(draws("kappa_1_1"))[0] > 100


def test_item_coefficient_mixes_when_mixed_nodes_share_their_locations():
    rng = np.random.default_rng(5)
    formats = np.array([2, 3] * 6)
    q = rng.normal(3, 1, 12)
    b = rng.normal(0, 0.7, 12) - (q - 3)

    def scored():
        z = rng.normal(size=(200, 1)) - b + rng.normal(size=(200, 12))
        return np.where(formats == 3, (z > -0.6) + 1.0 * (z > 0.6), z > 0)

    nodes = [irtree.node("grm", item_cov=True, pseudo_item_outcomes=formats) for _ in range(2)]
    _res, draws = _run(3 * scored() + scored(), q[:, None], nodes, spec=NINE,
                       con=Constraints(b_shared=[[1, 2]]))
    assert ess(draws("kappa_1&2_1"))[0] > 100


@pytest.mark.parametrize("poly_mean_free", [True, False])
def test_mixed_node_without_data_returns_the_priors(poly_mean_free):
    """No responses: the posterior is the prior, for kappa, for both location
    means, and for the mean location of an item of each kind."""
    formats = np.array([2, 2, 3, 3, 3])
    q = np.array([2.0, 3.0, 1.0, 4.0, 2.5])
    node = irtree.node("grm", item_cov=True, pseudo_item_outcomes=formats)
    poly_mean = NormalPrior(1.0, 0.5) if poly_mean_free else 1.0
    _res, draws = _run(np.full((3, 5), np.nan), q[:, None], [node],
                       [("kappa", NormalPrior(0.4, 0.3)),
                        ("b.binary", NormalPrior(NormalPrior(-0.5, 0.8), 0.6)),
                        ("b.poly", NormalPrior(poly_mean, 1.5))], n_iter=6000)
    poly = 0.5 * (draws("b_1_4_tau1") + draws("b_1_4_tau2"))
    v_poly = 1.5 / 2 + (0.5 if poly_mean_free else 0.0)
    checks = [(draws("kappa_1_1"), 0.4, 0.3), (draws("b.mean.binary_1"), -0.5, 0.8),
              (draws("b_1_1"), -0.5, 1.4), (poly, 1.0, v_poly)]
    if poly_mean_free:
        checks.append((draws("b.mean.poly_1"), 1.0, 0.5))
    for x, mean, var in checks:
        n = ess(x)[0]
        assert n > 500
        assert abs(x.mean() - mean) < 4.5 * np.sqrt(var / n)
        n2 = ess((x - mean) ** 2)[0]
        assert abs(((x - mean) ** 2).mean() / var - 1) < 4.5 * np.sqrt(2 / n2)
    # a priori kappa is independent of everything else
    for x, _m, _v in checks[1:]:
        assert abs(np.corrcoef(draws("kappa_1_1"), x)[0, 1]) < 0.1


def test_latent_responses_follow_the_moved_thresholds(monkeypatch):
    """The step moves kappa with the locations.  What is left of Z once theta,
    the location and kappa are taken out must not change: missing covariates
    are drawn from it in the same iteration."""
    rng = np.random.default_rng(6)
    formats = np.array([2, 3, 2, 3, 3, 2])
    q = rng.normal(2, 1, 6)
    Y = _responses(rng, 40, formats, q, 0.8)
    q_seen = q.copy()
    q_seen[1] = np.nan
    before, after = [], []
    real_coef, real_stats = ms._gibbs.gibbs_coef_pooled, ms._gibbs.missing_unit_stats
    real_terms = ms._gibbs.missing_terms

    def coef(code, nodes, resid, masks, a, design, *args, **kw):
        out = real_coef(code, nodes, resid, masks, a, design, *args, **kw)
        before.append(resid[0] - (design @ out)[None, :])
        after.append([design[:, 0].copy()])
        return out

    def stats(code, units, resid, *args):
        if code == "q":
            after[-1].append(resid[0].copy())
        return real_stats(code, units, resid, *args)

    def terms(n, S, coef_full, *args):
        after[-1].append(float(coef_full[0][0]))
        return real_terms(n, S, coef_full, *args)

    monkeypatch.setattr(ms._gibbs, "gibbs_coef_pooled", coef)
    monkeypatch.setattr(ms._gibbs, "missing_unit_stats", stats)
    monkeypatch.setattr(ms._gibbs, "missing_terms", terms)
    node = irtree.node("grm", item_cov=True, pseudo_item_outcomes=formats)
    _run(Y, q_seen[:, None], [node], n_iter=30, n_warmup=10)
    assert len(before) == 30
    for rest, (design, resid, kappa) in zip(before, after, strict=True):
        np.testing.assert_allclose(resid - (design * kappa)[None, :], rest, atol=1e-9)


# ---------------------------------------------------------------------------
# Locations correlated across nodes
# ---------------------------------------------------------------------------

FOUR = irtree.IRTreeSpec(mapping=np.array([[k // 2, k % 2] for k in range(4)], float))


@pytest.mark.parametrize("prior", [LKJPrior(1.0), InverseWishartPrior()], ids=["lkj", "inverse Wishart"])
@pytest.mark.parametrize("kind", ["rasch", "logit-rasch"])
def test_item_coefficient_mixes_when_locations_are_correlated(kind, prior):
    """Without the step, a few effective draws in any chain of usual length."""
    rng = np.random.default_rng(7)
    q = rng.normal(3, 1, 12)
    z = rng.multivariate_normal([0, 0], [[0.5, 0.3], [0.3, 0.5]], 12)
    first, second = (rng.normal(size=(300, 1)) - z[:, r] + (q - 3) + rng.normal(size=(300, 12)) > 0
                     for r in (0, 1))
    _res, draws = _run(2.0 * first + second, q[:, None], [irtree.node(kind, item_cov=True) for _ in range(2)],
                       [("b.correlation", prior)], spec=FOUR, con=Constraints(b_corr=[[1, 2]]))
    for r in (1, 2):
        assert ess(draws(f"kappa_{r}_1"))[0] > 100


@pytest.mark.parametrize("free", [True, False], ids=["mean estimated", "mean fixed"])
def test_correlated_locations_without_data_return_the_priors(free):
    q = np.array([2.0, 3.0, 1.0, 4.0, 2.5])
    nodes = [irtree.node("rasch", item_cov=True) for _ in range(2)]
    mean = NormalPrior(-0.5, 0.8) if free else -0.5
    _res, draws = _run(np.full((3, 5), np.nan), q[:, None], nodes,
                       [("kappa", NormalPrior(0.4, 0.3)), ("b", NormalPrior(mean, 0.6)),
                        ("b.correlation", FixedCorrelation(0.7))],
                       spec=FOUR, con=Constraints(b_corr=[[1, 2]]), n_iter=6000)
    total = 0.6 + (0.8 if free else 0.0)
    checks = [(draws(f"kappa_{r}_1"), 0.4, 0.3) for r in (1, 2)] + [(draws(f"b_{r}_2"), -0.5, total) for r in (1, 2)]
    # the sum and the difference of an item's two locations carry their correlation
    b1, b2 = draws("b_1_3"), draws("b_2_3")
    checks += [(b1 + b2, -1.0, 2 * 0.6 * 1.7 + (1.6 if free else 0.0)),
               (b1 - b2, 0.0, 2 * 0.6 * 0.3 + (1.6 if free else 0.0))]
    for x, m, var in checks:
        n = ess(x)[0]
        assert n > 500
        assert abs(x.mean() - m) < 4.5 * np.sqrt(var / n)
        n2 = ess((x - m) ** 2)[0]
        assert abs(((x - m) ** 2).mean() / var - 1) < 4.5 * np.sqrt(2 / n2)
