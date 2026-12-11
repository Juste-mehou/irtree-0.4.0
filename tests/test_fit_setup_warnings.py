"""irtree_fit raises the chains' setup warnings once, in the calling process, before any chain starts.

run_chain raises its warnings during setup, before the first iteration, and they depend only on the
inputs, never on the seed.  With several chains, irtree_fit runs the setup alone in the calling process,
raises each distinct warning there (so the caller's filters apply, and an "error" filter stops the fit
before any chain starts), and the chains ignore exactly those warnings.
"""
import warnings

import numpy as np
import pytest

import irtree
from irtree import fit as fit_mod
from irtree.constraints import Constraints
from irtree.data_prep import expand_data

THREE_GROUPS = "A discrimination correlation group has three or more groups"


def _three_node_case(P=60, I=5, seed=0):
    rng = np.random.default_rng(seed)
    mapping = np.array([[0., np.nan, np.nan], [1., 0., np.nan], [1., 1., 0.], [1., 1., 1.]])
    spec = irtree.IRTreeSpec(mapping=mapping)
    Y = rng.integers(0, mapping.shape[0], size=(P, I))
    data = expand_data(Y + 1, spec, categories_start=1)
    nodes = [irtree.ProbitTwoPLNode() for _ in range(3)]
    return spec, data, nodes


def _fit(spec, data, nodes, **kw):
    return irtree.irtree_fit(data, spec, nodes, n_iter=20, n_warmup=5, warmup_mode="fixed",
                             constraints=Constraints(a_corr=[[1, 2, 3]]), progress=False, **kw)


@pytest.mark.fast
def test_parallel_fit_warns_once_at_the_callers_line():
    spec, data, nodes = _three_node_case()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _fit(spec, data, nodes, n_chains=2)
    hits = [w for w in rec if str(w.message).startswith(THREE_GROUPS)]
    assert len(hits) == 1
    assert hits[0].filename == __file__


@pytest.mark.fast
def test_error_filter_stops_the_fit_before_any_chain(monkeypatch):
    started = []

    class _NoPool:
        def __init__(self, *a, **k):
            started.append("pool")
            raise AssertionError("a worker pool was started")

    monkeypatch.setattr(fit_mod, "ProcessPoolExecutor", _NoPool)
    monkeypatch.setattr(fit_mod, "_chain_worker", lambda args: started.append("chain"))
    spec, data, nodes = _three_node_case()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=THREE_GROUPS)
        with pytest.raises(UserWarning, match=THREE_GROUPS):
            _fit(spec, data, nodes, n_chains=2)
    assert started == []


@pytest.mark.fast
def test_chain_worker_ignores_only_the_warnings_already_raised():
    spec, data, nodes = _three_node_case()
    args = dict(data=data, node_models=nodes, priors=irtree.build_default_priors(spec, nodes),
                n_iter=20, n_warmup=5, warmup_mode="fixed", seed=1, spec=spec, progress=False,
                constraints=Constraints(a_corr=[[1, 2, 3]]), _setup_only=True)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        shown = fit_mod._raise_setup_warnings(args)
    assert any(text.startswith(THREE_GROUPS) for _, text in shown)
    assert sum(str(w.message).startswith(THREE_GROUPS) for w in rec) == 1

    def raised(shown_list):
        with warnings.catch_warnings(record=True) as rec_:
            warnings.simplefilter("always")
            fit_mod._chain_worker({**args, "_shown_warnings": shown_list})
        return [str(w.message) for w in rec_]

    assert not any(m.startswith(THREE_GROUPS) for m in raised(shown))
    assert any(m.startswith(THREE_GROUPS) for m in raised([(UserWarning, "an unrelated warning")]))


@pytest.mark.fast
def test_setup_only_returns_before_any_iteration():
    spec, data, nodes = _three_node_case()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = irtree.run_chain(data, nodes, irtree.build_default_priors(spec, nodes), n_iter=20,
                               n_warmup=5, warmup_mode="fixed", seed=1, spec=spec, progress=False,
                               constraints=Constraints(a_corr=[[1, 2, 3]]), _setup_only=True)
    assert out is None
