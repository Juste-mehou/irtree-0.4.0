"""One link per latent dimension, and the warning for an unidentified scale."""
import warnings

import numpy as np
import pytest

import irtree
from irtree.constraints import check_dimension_links


def _ers_data(P=40, I=6, seed=1):
    return np.random.default_rng(seed).integers(1, 5, size=(P, I))


def _run(spec, nodes, priors=None, **kw):
    data = irtree.expand_data(_ers_data(), spec, categories_start=1)
    return irtree.irtree_fit(data, spec, nodes, priors=priors, n_iter=20, n_warmup=10,
                             warmup_mode="fixed", n_chains=1, progress=False, **kw)


MIXED = [
    ["2pl", "2pl", "logit-2pl"],       # free slopes at both nodes: still refused
    ["rasch", "rasch", "logit-2pl"],
    ["rasch", "logit-rasch", "rasch"],
]


@pytest.mark.fast
@pytest.mark.parametrize("names", MIXED)
def test_probit_and_logit_on_one_dimension_refused(names):
    spec = irtree.ers_tree()                       # nodes 2 and 3 share dimension 2
    nodes = [irtree.node(n) for n in names]
    with pytest.raises(NotImplementedError, match="latent dimension 2 .*1.7"):
        check_dimension_links(spec, nodes)
    with pytest.raises(NotImplementedError, match="latent dimension 2"):
        _run(spec, nodes)                          # functional interface
    data = irtree.expand_data(_ers_data(), spec, categories_start=1)
    m = irtree.IRTree(tree=spec).data(data).nodes(nodes)
    with pytest.raises(NotImplementedError, match="latent dimension 2"):
        m.build()                                  # model object, before sampling


@pytest.mark.fast
@pytest.mark.parametrize("names", [["logit-rasch", "2pl", "2pl"], ["rasch", "logit-2pl", "gpcm"]])
def test_different_links_on_different_dimensions_allowed(names):
    check_dimension_links(irtree.ers_tree(), [irtree.node(n, n_outcomes=2) if n == "gpcm"
                                              else irtree.node(n) for n in names])


def _scale_warnings(prior_edit):
    spec = irtree.ers_tree()
    nodes = [irtree.node("rasch"), irtree.node("2pl"), irtree.node("2pl")]
    pr = irtree.build_default_priors(spec, nodes)
    prior_edit(pr)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _run(spec, nodes, priors=pr)
    return [str(x.message) for x in w if "identified only by the a prior" in str(x.message)]


@pytest.mark.fast
def test_scale_warning_for_any_estimated_theta_variance():
    ig = irtree.NormalPrior(0, irtree.InvGammaPrior(1, 1))
    iw = irtree.InverseWishartPrior(df=4, scale=np.eye(2))
    for edit in (lambda p: p.set("theta", ig), lambda p: p.set("theta.correlation", iw)):
        msgs = _scale_warnings(edit)
        assert msgs and all("dimension(s) [2]" in m for m in msgs)


@pytest.mark.fast
def test_no_scale_warning_with_the_default_priors():
    assert _scale_warnings(lambda p: None) == []
