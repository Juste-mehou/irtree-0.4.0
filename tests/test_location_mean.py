"""The estimated location mean (b.mean): default prior, draws, moves, warnings, rescaling (issue #31).

The trait mean fixes the origin of a dimension, so the average location of a b-group is identified and
estimated by default.  Calibration of the sampler steps was checked separately by simulation-based
calibration (see the pull request); here: recovery without an intercept or centering, and the interface.
"""
import warnings

import numpy as np
import pytest

import irtree
from irtree import InvGammaPrior, LKJPrior, LogNormalPrior, NormalPrior

REDUNDANT = "A constant covariate repeats the estimated location mean"


def _fit(m, **kw):
    kw = {"chains": 1, "iters": 60, "warmup": 20, "seed": 1, "progress": False, **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m.fit(**kw)


def _simulate(P=500, I=20, gap=(1.8, -0.7), beta=0.5, kappa=0.4, seed=4):
    """Disengagement tree; covariates far from centred, no intercept."""
    rng = np.random.default_rng(seed)
    x, q = rng.normal(5, 1, P), rng.normal(5, 1, I)
    ys = []
    for g in gap:
        b = g + beta * 5 + kappa * 5 + rng.normal(0, 0.5, I)
        eta = rng.normal(0, 1, P)[:, None] + beta * x[:, None] - b + kappa * q
        ys.append((eta + rng.normal(size=(P, I)) > 0).astype(int))
    M = np.asarray(irtree.disengagement_tree().mapping, float)
    Y = np.zeros((P, I), int)
    for c, row in enumerate(M):
        ok = np.ones((P, I), bool)
        for r in range(2):
            if not np.isnan(row[r]):
                ok &= ys[r] == row[r]
        Y[ok] = c + 1
    return Y, x[:, None], q[:, None]


def _model(Y, X, Q, spec=None, x_names=("x",), q_names=("q",)):
    spec = spec or irtree.disengagement_tree()
    data = irtree.expand_data(Y, spec, X=X, Q=Q, X_names=x_names, Q_names=q_names,
                              categories_start=1)
    return irtree.IRTree(tree=spec).data(data)


@pytest.mark.fast
def test_recovery_and_mixing_without_intercept_or_centering():
    Y, X, Q = _simulate()
    m = _model(Y, X, Q).nodes([irtree.node("rasch", person_cov=["x"], item_cov=["q"])] * 2)
    s = _fit(m, iters=2500, warmup=500).summary_df()
    for node in (1, 2):
        for name, true in ((f"beta_{node}_x", 0.5), (f"kappa_{node}_q", 0.4)):
            assert abs(s.loc[name, "mean"] - true) < 4 * s.loc[name, "sd"]
        true_mean = {1: 1.8, 2: -0.7}[node] + 4.5
        assert abs(s.loc[f"b.mean_{node}", "mean"] - true_mean) < 4 * s.loc[f"b.mean_{node}", "sd"]
        # A fixed mean of 0 would push the gap of about 5 into the variance (true 0.25).
        assert s.loc[f"b.variance_{node}", "mean"] < 1.0


@pytest.mark.fast
def test_columns_at_mixed_shared_and_fixed_groups():
    rng = np.random.default_rng(0)
    spec = irtree.disengagement_tree(binary=False)
    Y = rng.integers(1, 5, (60, 6))
    Y[:, :3] = rng.integers(1, 4, (60, 3))
    m = (irtree.IRTree(tree=spec).data(irtree.expand_data(Y, spec, categories_start=1))
         .nodes([irtree.node("rasch"), irtree.node("grm", pseudo_item_outcomes=[2] * 3 + [3] * 3)])
         .prior("b", NormalPrior(1.5, InvGammaPrior(1, 1)), node=1))
    fit = _fit(m)
    names = [n for n in fit.results[0].param_names if n.startswith("b.mean")]
    assert names == ["b.mean.binary_2", "b.mean.poly_2"]
    info = irtree.param_info(names) if hasattr(irtree, "param_info") else None
    if info is not None:
        assert list(info["node"]) == ["2", "2"]

    spec = irtree.ers_tree()
    data = irtree.expand_data(rng.integers(1, 5, (60, 6)), spec, categories_start=1)
    m = irtree.IRTree(tree=spec).data(data).nodes([irtree.node("rasch")] * 3)
    shared = _fit(m.share(b=[2, 3])).results[0]
    assert {n for n in shared.param_names if n.startswith("b.mean")} == {"b.mean_1", "b.mean_2&3"}


@pytest.mark.fast
def test_correlated_groups_move_their_means():
    rng = np.random.default_rng(1)
    spec = irtree.ers_tree()
    data = irtree.expand_data(rng.integers(1, 5, (80, 8)), spec, categories_start=1)
    m = (irtree.IRTree(tree=spec).data(data).nodes([irtree.node("rasch")] * 3).correlate(b=[2, 3])
         .prior("b", NormalPrior(0.5, 1.0), node=3))      # one mean estimated, one fixed
    res = _fit(m).results[0]
    names = [n for n in res.param_names if n.startswith("b.mean")]
    assert names == ["b.mean_1", "b.mean_2"]
    assert np.ptp(res.chain[:, res.param_names.index("b.mean_2")]) > 0


@pytest.mark.fast
def test_to_logit_rescales_the_mean_with_its_locations():
    Y, X, Q = _simulate(P=80, I=6)
    fit = _fit(_model(Y, X, Q).nodes([irtree.node("rasch"), irtree.node("2pl")]))
    probit, logit = fit.summary_df(), fit.to_logit()
    for node in (1, 2):
        ratio = {k: logit.loc[k, "mean"] / probit.loc[k, "mean"] for k in (f"b.mean_{node}", f"b_{node}_1")}
        assert ratio[f"b.mean_{node}"] == pytest.approx(ratio[f"b_{node}_1"], rel=1e-4)


@pytest.mark.fast
@pytest.mark.parametrize("kind", ["item", "person"])
def test_redundant_intercept_warns_only_when_the_mean_is_estimated(kind):
    Y, X, Q = _simulate(P=60, I=6)
    names = ("one", "z")
    X, Q = (np.column_stack([np.ones(len(M)), M]) for M in (X, Q))
    cov = {"item_cov": list(names)} if kind == "item" else {"person_cov": list(names)}

    def model():
        return _model(Y, X, Q, x_names=names, q_names=names).nodes(
            [irtree.node("rasch", **cov), irtree.node("rasch")])

    kw = dict(chains=1, iters=20, warmup=5, seed=1, progress=False)
    with pytest.warns(UserWarning, match=REDUNDANT + r".*'one' at node\(s\) 1"):
        model().fit(**kw)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=REDUNDANT)
        model().prior("b", NormalPrior(0, InvGammaPrior(1, 1))).fit(**kw)


@pytest.mark.fast
def test_set_accepts_only_what_the_sampler_estimates():
    spec = irtree.disengagement_tree()
    pr = irtree.build_default_priors(spec, [irtree.node("rasch"), irtree.node("2pl")])
    assert pr.resolve("b", 0).mean == NormalPrior(0.0, 5.0)
    assert "b.mean_1" in pr.free_params()
    pr.set("b", NormalPrior(NormalPrior(1, 0.5), 2.0))
    with pytest.raises(NotImplementedError, match="estimated mean for 'theta'"):
        pr.set("theta", NormalPrior(NormalPrior(0, 1), 1.0))
    for hyper in (NormalPrior(0, InvGammaPrior()), NormalPrior(0, 1, lower=0), NormalPrior(0, 0),
                  LogNormalPrior(0, 1), LKJPrior(1.0)):
        with pytest.raises(TypeError, match="hyperprior on the mean of 'b'"):
            pr.set("b", NormalPrior(hyper, 1.0))
