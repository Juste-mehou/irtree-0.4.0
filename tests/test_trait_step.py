"""The trait step of probit nodes, with Z (and U) integrated out."""
import warnings

import numpy as np
import pytest

import irtree
import irtree.mcmc_sampler as ms
from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.node_models import NodeBParams
from irtree.priors import FixedCorrelation, NormalPrior

NAN = np.nan
ONE = irtree.IRTreeSpec(mapping=np.array([[0.0], [1.0]]))
TWO = irtree.IRTreeSpec(mapping=np.array([[0.0, NAN], [1.0, 0.0], [1.0, 1.0]]))
FORMATS = np.array([2, 3, 2, 3, 3, 2, 2, 3])


# ---------------------------------------------------------------------------
# The step alone, against the exact posterior of one person on a grid
# ---------------------------------------------------------------------------

def _node(kind, rng, n_items=8):
    """A node model with item parameters: (model, a, b, c)."""
    a = np.exp(0.3 * rng.normal(size=n_items) + 0.2)
    loc = rng.normal(size=n_items)
    cuts = np.sort(rng.normal(size=(n_items, 3)), axis=1)
    if kind == "rasch":
        return irtree.make_node("rasch"), None, loc, None
    if kind == "2pl":
        return irtree.make_node("2pl"), a, loc, None
    if kind == "3pl":
        return irtree.make_node("3pl"), a, loc, np.full(n_items, 0.2)
    if kind == "grm":
        return irtree.make_node("grm", n_outcomes=4), None, cuts, None
    if kind == "grm-slopes":
        return irtree.make_node("grm", n_outcomes=4, discrimination=True), a, cuts, None
    model = irtree.make_node("grm", pseudo_item_outcomes=FORMATS)
    b = NodeBParams(b_binary=loc[FORMATS == 2], b_poly=cuts[FORMATS == 3, :2],
                    bin_idx=model.bin_idx, poly_idx=model.poly_idx, M_poly=3)
    return model, None, b, None


def _respond(node, theta, offset, rng):
    """One response per item, drawn from the node model's own probabilities."""
    model, a, b, c = node
    n_items = len(offset)
    top = np.where(FORMATS == 3, 3, 2) if isinstance(b, NodeBParams) else np.full(
        n_items, np.shape(b)[1] + 1 if np.ndim(b) == 2 else 2)
    p = np.zeros((top.max(), n_items))
    for m in range(top.max()):
        y = np.minimum(m, top - 1)[None, :].astype(float)
        p[m] = np.exp(model.log_prob(y, np.array([theta]), b, a, c, offset[None, :]))[0] * (m < top)
    return (rng.random(n_items) > np.cumsum(p, axis=0)).sum(axis=0).clip(max=top - 1).astype(float)


def _check(nodes, ys, offsets, seen, prec, lin, rng, start_far, steps=14, C=3000):
    """Run C copies of one person and compare with the grid posterior."""
    G = len(nodes)
    axis = -7 + (np.arange(280) + 0.5) * 14 / 280
    width = axis[1] - axis[0]
    loglik = []
    for (model, a, b, c), y, off, ok in zip(nodes, ys, offsets, seen, strict=True):
        lp = model.log_prob(np.tile(y, (len(axis), 1)), axis, b, a, c, np.tile(off, (len(axis), 1)))
        loglik.append(lp[:, ok].sum(axis=1))
    if G == 1:
        logp = loglik[0] - 0.5 * prec[0, 0] * axis ** 2 + lin[0] * axis
    else:
        t1, t2 = axis[:, None], axis[None, :]
        logp = (loglik[0][:, None] + loglik[1][None, :] + lin[0] * t1 + lin[1] * t2
                - 0.5 * (prec[0, 0] * t1 ** 2 + 2 * prec[0, 1] * t1 * t2 + prec[1, 1] * t2 ** 2))
    w = np.exp(logp - logp.max())
    w /= w.sum()
    at = np.unravel_index(rng.choice(w.size, C, p=w.ravel()), w.shape)
    exact = np.stack([axis[k] for k in at], axis=1) + (rng.random((C, G)) - 0.5) * width
    start = rng.normal(0, 2.5, size=(C, G)) if start_far else exact

    cells = []
    for k, ((model, a, b, c), y, off, ok) in enumerate(zip(nodes, ys, offsets, seen, strict=True)):
        rows, cols = np.nonzero(np.tile(ok, (C, 1)))
        cells += ms._trait_cells(k, model, np.tile(y, (C, 1)), rows, cols, a, b, c,
                                 np.tile(off, (C, 1)))
    theta = start
    for _ in range(steps):
        theta, _acc = ms._mh_traits_collapsed(theta, prec, np.tile(lin, (C, 1)), cells, rng)
    for k in range(G):
        marginal = w if G == 1 else w.sum(axis=1 - k)
        mean = marginal @ axis
        sd = np.sqrt(marginal @ (axis - mean) ** 2)
        assert abs(theta[:, k].mean() - mean) < 4.5 * sd / np.sqrt(C)
        assert abs(theta[:, k].std() / sd - 1) < 0.08
        assert abs(np.corrcoef(start[:, k], theta[:, k])[0, 1]) < 0.15     # and it moves


@pytest.mark.parametrize("start_far", [False, True])
@pytest.mark.parametrize("kind", ["rasch", "2pl", "3pl", "grm", "grm-slopes", "mixed"])
def test_trait_step_keeps_the_exact_posterior(kind, start_far):
    rng = np.random.default_rng(21)
    node = _node(kind, rng)
    offset = rng.normal(0.2, 0.5, size=8)
    y = _respond(node, 0.8, offset, rng)
    seen = np.array([True] * 6 + [False, True])
    _check([node], [y], [offset], [seen], np.array([[1.0]]), np.array([0.0]), rng, start_far)


def test_trait_step_when_every_answer_is_the_same():
    """No rapid guess on 8 items that rarely attract one: little information."""
    rng = np.random.default_rng(22)
    model = irtree.make_node("2pl")
    node = (model, np.full(8, 1.3), np.linspace(1.5, 3.0, 8), None)
    _check([node], [np.zeros(8)], [np.zeros(8)], [np.ones(8, bool)], np.array([[1.0]]),
           np.array([0.0]), rng, True)


@pytest.mark.parametrize("start_far", [False, True])
def test_trait_step_with_two_correlated_traits_given_a_third(start_far):
    """``lin`` carries the traits the step conditions on (logit nodes)."""
    rng = np.random.default_rng(23)
    nodes = [_node("2pl", rng), _node("grm-slopes", rng)]
    zero = np.zeros(8)
    ys = [np.zeros(8), _respond(nodes[1], -0.5, zero, rng)]
    R = np.array([[1.0, -0.6, 0.5], [-0.6, 1.0, 0.1], [0.5, 0.1, 1.0]])
    prec = np.linalg.inv(R)
    given = 1.4
    _check(nodes, ys, [zero, zero], [np.ones(8, bool)] * 2, prec[:2, :2],
           -prec[:2, 2] * given, rng, start_far, steps=20)


# ---------------------------------------------------------------------------
# Where the sampler uses it
# ---------------------------------------------------------------------------

def test_blocks_follow_the_prior_correlations():
    blocks = ms._trait_step_blocks
    eye = np.eye(4)
    assert blocks([0, 1, 2, 3], 4, [], eye) == [([0], []), ([1], []), ([2], []), ([3], [])]
    assert blocks([0, 1, 3], 4, [[0, 1, 2, 3]], eye) == [([0, 1, 3], [2])]
    assert blocks([0, 1, 2, 3], 4, [[0, 2]], eye) == [([0, 2], []), ([1], []), ([3], [])]
    fixed = eye.copy()
    fixed[0, 3] = fixed[3, 0] = 0.4
    assert blocks([0, 1, 2], 4, [], fixed) == [([0], [3]), ([1], []), ([2], [])]
    assert blocks([], 2, [[0, 1]], np.eye(2)) == []


def _run(spec, kinds, *sets, con=None, n_iter=30, n_warmup=10, Y=None, node_kw=None, **data):
    rng = np.random.default_rng(5)
    if Y is None:
        Y = rng.integers(0, len(spec.mapping), size=(40, 4)).astype(float)
    node_kw = node_kw or [{} for _ in kinds]
    nodes = [irtree.make_node(k, **kw) for k, kw in zip(kinds, node_kw, strict=True)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = irtree.build_default_priors(spec, nodes)
        for name, prior, kw in sets:
            pr.set(name, prior, **kw)
        d = expand_data(Y, spec, categories_start=0, **data)
        return irtree.run_chain(d, nodes, pr, spec=spec, constraints=con, n_iter=n_iter,
                                n_warmup=n_warmup, warmup_mode="fixed", seed=6, progress=False)


@pytest.mark.parametrize("kinds, dims", [
    (("2pl", "3pl"), [2]),               # one block of two correlated traits
    (("logit-2pl", "rasch"), [1]),       # the logit trait is conditioned on
    (("logit-2pl", "logit-2pl"), []),
])
def test_trait_step_runs_once_per_block_of_probit_traits(monkeypatch, kinds, dims):
    calls = []
    real = ms._mh_traits_collapsed

    def spy(theta, prec, lin, cells, rng):
        calls.append((theta.shape[1], lin is not None))
        return real(theta, prec, lin, cells, rng)

    monkeypatch.setattr(ms, "_mh_traits_collapsed", spy)
    _run(TWO, kinds)
    assert [n for n, _ in calls] == dims * 30
    assert all(given == ("logit-2pl" in kinds) for _, given in calls)


def test_every_node_redraws_z_from_the_moved_traits(monkeypatch):
    """Z does not follow the step, so each node must redraw it from the new
    traits before anything reads it."""
    events = []
    real_step, real_z = ms._mh_traits_collapsed, ms._gibbs.sample_Z
    real_coef = ms._gibbs.gibbs_coef_pooled

    def step(*args, **kw):
        out = real_step(*args, **kw)
        events.append(("step", out[0].copy()))
        return out

    def z(y, theta, *args, **kw):
        events.append(("z", theta.copy()))
        return real_z(y, theta, *args, **kw)

    def coef(*args, **kw):
        events.append(("coef",))
        return real_coef(*args, **kw)

    monkeypatch.setattr(ms, "_mh_traits_collapsed", step)
    monkeypatch.setattr(ms._gibbs, "sample_Z", z)
    monkeypatch.setattr(ms._gibbs, "gibbs_coef_pooled", coef)
    X = np.random.default_rng(1).normal(size=(40, 1))
    _run(TWO, ("2pl", "2pl"), X=X, node_kw=[{"person_covariates": True}] * 2)
    assert [e[0] for e in events] == ["step", "z", "z", "coef", "coef"] * 30
    for k in range(0, len(events), 5):
        for node in (0, 1):
            np.testing.assert_array_equal(events[k + 1 + node][1], events[k][1][:, node])


def test_step_conditions_on_the_current_logit_trait(monkeypatch):
    """Trait 2 (probit) given trait 1 (logit), correlation 0.7 and variances 1
    and 1: precision 1 / 0.51 and linear term 0.7 theta_1 / 0.51."""
    seen = []
    real = ms._mh_traits_collapsed

    def spy(theta, prec, lin, *args):
        seen.append((float(prec[0, 0]), lin[:, 0].copy()))
        return real(theta, prec, lin, *args)

    monkeypatch.setattr(ms, "_mh_traits_collapsed", spy)
    res = _run(TWO, ("logit-rasch", "rasch"), ("theta.correlation", FixedCorrelation(0.7), {}),
               ("theta", NormalPrior(0.0, 1.0), {}), n_iter=12, n_warmup=2)
    col = [k for k, n in enumerate(res.param_names) if n.startswith("theta_1_")]
    for t in range(3, 12):                        # the draw stored before iteration t
        prec, lin = seen[t]
        assert prec == pytest.approx(1 / 0.51)
        np.testing.assert_allclose(lin, 0.7 * res.chain[t - 3, col] / 0.51, atol=1e-5)


def test_trait_of_a_person_who_never_guesses_mixes():
    """A rare first outcome (rapid guessing): most persons never show it.  With
    Z kept in every draw their traits barely moved."""
    rng = np.random.default_rng(2)
    th = rng.normal(size=(200, 2))
    guess = rng.normal(size=(200, 20)) < 1.2 * (th[:, [0]] - 2.6)
    right = rng.normal(size=(200, 20)) < th[:, [1]] - np.linspace(-1, 1, 20)
    never = np.flatnonzero(~guess.any(axis=1))
    assert len(never) > 60
    spec = irtree.disengagement_tree()
    Y = np.where(guess, 0.0, np.where(right, 2.0, 1.0))
    res = _run(spec, ("2pl", "2pl"), Y=Y, n_iter=1500, n_warmup=300)
    col = [res.param_names.index(f"theta_1_{p + 1}") for p in never]
    x = res.chain[:, col].astype(float)
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    assert np.mean(x[:-10] * x[10:]) < 0.15          # 0.6 with the exact draw alone


def test_constraint_blocks_reach_the_step(monkeypatch):
    """Only traits 1 and 3 are correlated, so trait 2 is accepted on its own."""
    sizes = []
    real = ms._mh_traits_collapsed

    def spy(theta, *args):
        sizes.append(theta.shape[1])
        return real(theta, *args)

    monkeypatch.setattr(ms, "_mh_traits_collapsed", spy)
    spec = irtree.IRTreeSpec(mapping=np.array(
        [[0, NAN, NAN], [1, 0, NAN], [1, 1, 0], [1, 1, 1.0]]))
    _run(spec, ("rasch",) * 3, con=Constraints(theta_corr=[[1, 3]]))
    assert sizes == [2, 1] * 30
