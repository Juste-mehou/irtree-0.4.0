"""Every Python block of docs/user_guide.md runs, in order, in one namespace."""
import re
import warnings
from pathlib import Path

import pytest

import irtree
from irtree.priors import build_default_priors

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "user_guide.md"
TEXT = GUIDE.read_text(encoding="utf-8")


def test_user_guide_examples_run(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib").use("Agg")
    full_fit = irtree.IRTree.fit

    def short_fit(self, **kw):                 # same model, a few iterations
        return full_fit(self, chains=min(kw.get("chains", 4), 2), iters=60, warmup=20,
                        seed=kw.get("seed", 1), progress=False, workers=1)

    monkeypatch.setattr(irtree.IRTree, "fit", short_fit)
    monkeypatch.chdir(tmp_path)
    ns = {"__name__": "user_guide"}
    blocks = re.findall(r"```python\n(.*?)```", TEXT, re.S)
    assert len(blocks) > 15
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k, code in enumerate(blocks, start=1):
            exec(compile(code, f"user_guide.md, block {k}", "exec"), ns)
    assert (tmp_path / "model.html").exists()
    names = set(ns["fit"].coef())
    for name in ("theta_1_25", "b_1_4", "a_2_4", "sigma2_1", "b.mean_1", "b.variance_1",
                 "rho_1_2", "beta_1_escs", "kappa_2_words", "beta.variance_1"):
        assert name in names, name


@pytest.mark.fast
def test_user_guide_names_exist():
    """Short names, prior keys and fit() arguments in the guide are the package's."""
    from inspect import signature

    from irtree.node_models import NODE_TYPES
    table = TEXT.split("## 4. Node models")[1].split("### Options")[0]
    for name in re.findall(r'"([a-z0-9-]+)"', table):
        assert name in NODE_TYPES or name == "logit", name    # GRMNode(link="logit")
    spec = irtree.disengagement_tree()
    pr = build_default_priors(spec, [irtree.node("3pl"), irtree.node("3pl")])
    keys = TEXT.split("### Parameter names and defaults")[1].split("### Fixed")[0]
    for name in re.findall(r'^\| ("[^|]+) \|', keys.replace("`", ""), re.M):
        for key in re.findall(r'"([^"]+)"', name):
            assert key in pr.type_level or key in ("b.binary", "b.poly"), key
    args = signature(irtree.IRTree.fit).parameters
    run = TEXT.split("## 7. Running")[1].split("**Adaptive")[0]
    for row in re.findall(r"^\| (`[^|]+) \|", run, re.M):
        for name in re.findall(r"`(\w+)`", row):
            assert name in args, name
