"""Random walks through the questionnaire, for the "every path compiles" test.

``random_path(seed)`` answers every question asked with a random valid choice
(generating synthetic data that matches the tree when the data questions come
up), confirms the review, and returns the form.  ``run_path`` then either gets
errors from ``form.problems()`` (the form refused the combination before the
run) or builds the model and fits it with a tiny run.
"""
from __future__ import annotations

import contextlib
import io
import random

import numpy as np
import pandas as pd

from irtree.questionnaire import AnswerError, Form, parse_text
from irtree.questionnaire.examples import _tunes_a_step

CUSTOM_TREES = [
    # (K, R, outcomes, mapping, node_to_latent choices)
    (3, 2, [2, 2], [[0, None], [1, 0], [1, 1]], [None]),
    (4, 2, [2, 3], [[0, None], [1, 0], [1, 1], [1, 2]], [None]),
    (4, 3, [2, 2, 2], [[0, 1, None], [0, 0, None], [1, None, 0], [1, None, 1]], [None, [1, 2, 2]]),
]
P, I = 60, 8
FAST_RUN = {"Q5.1": 40, "Q5.2": "fixed", "Q5.2a": 15, "Q5.3": 1}


def _safe_categories(spec):
    """Categories whose path never takes outcome >= 2 (usable by binary items of mixed nodes)."""
    M = spec.mapping
    return [k for k in range(M.shape[0]) if all(np.isnan(x) or x < 2 for x in M[k])]


def make_tables(spec, start: int, rng) -> dict:
    """Responses (wide, with ids), person / item / cell covariate tables and one long table."""
    K = spec.n_categories
    safe = _safe_categories(spec)
    Y = np.empty((P, I), dtype=int)
    for j in range(I):
        cats = safe if (j < I // 2 and len(safe) >= 2) else list(range(K))
        Y[:, j] = rng.choice(cats, P)
        Y[: len(cats), j] = cats                      # every allowed category occurs
    pid = [f"p{i}" for i in range(P)]
    iid = [f"i{j}" for j in range(I)]
    resp = pd.DataFrame(Y + start, columns=iid)
    resp.insert(0, "person_id", pid)
    female = rng.integers(0, 2, P).astype(float)
    escs = rng.normal(0, 1, P)
    escs[rng.choice(P, 3, replace=False)] = 99           # a few missing values
    persons = pd.DataFrame({"person_id": pid, "female": female, "escs": escs}).sample(frac=1, random_state=1)
    items = pd.DataFrame({"item_id": iid, "load": rng.normal(0, 1, I)})
    long = resp.melt(id_vars="person_id", var_name="item_id", value_name="response")
    cells = long[["person_id", "item_id"]].copy()
    cells["position"] = rng.normal(0, 1, len(cells))
    long["female"] = long["person_id"].map(dict(zip(pid, female, strict=True)))
    long["load"] = long["item_id"].map(dict(zip(iid, items["load"], strict=True)))
    long["position"] = cells["position"].values
    return {"responses": resp, "persons": persons, "items": items, "cells": cells, "longtab": long}


def _choose(inst, form, rng: random.Random):
    """A random answer for one question (falls back to the default)."""
    k, key = inst.kind, inst.key
    if key in FAST_RUN:
        return FAST_RUN[key]
    if key == "Q0.3a":
        return form._plan[0]
    if key == "Q0.3b":
        return form._plan[1]
    if key == "Q0.3c":
        return form._plan[2]
    if key == "Q0.3d":
        return form._plan[3]
    if key == "Q0.3e":
        return form._plan[4] or inst.default
    if key.startswith("Q0.4a"):
        size = (form._spec_size[0] if key.endswith("nodes") else form._spec_size[1])
        prefix = "n" if key.endswith("nodes") else "c"
        return [f"{prefix}{i}" for i in range(1, size + 1)]
    if key == "Q1.2.table":
        return "responses"
    if key == "Q1.4.table":
        return "longtab"
    if key == "Q1.2.layout":
        return rng.choice(["auto", "wide"])
    if key == "Q1.2.categories_start":
        return form._start
    if key.startswith("Q1.3["):
        return rng.choice([None, {"X": "persons", "Q": "items", "W": "cells"}[inst.index]])
    if key.startswith("Q1.4.roles["):
        col = {"X": "female", "Q": "load", "W": "position"}[inst.index]
        return rng.choice([[], [col]])
    if key.startswith("Q1.6["):
        return None
    if key.startswith("Q2.2b.counts"):
        m = form._ctx_outcomes(inst.index)
        return [2] * (I // 2) + [m] * (I - I // 2)
    if key in ("Q5.4",):
        return 42
    if k == "single":
        return rng.choice(inst.options).key
    if k == "multi":
        keys = [o.key for o in inst.options]
        return [x for x in keys if rng.random() < 0.4]
    if k == "bool":
        return rng.random() < 0.5
    if k == "groups":
        R = form._ctx_R()
        cands = [[], [[1, 2]], [[2, 3]], [[1, 3]], [[1, 2, 3]]]
        return rng.choice([c for c in cands if all(m <= R for g in c for m in g)] or [[]])
    if k == "number":
        d = 0.3 if inst.required else float(inst.default)
        return d if rng.random() < 0.6 else (d * rng.choice([0.5, 2.0]) if d else 0.3)
    return inst.default


def check_example(form, inst, seen: set) -> None:
    """Answer the question with its example if it is literal; it must be accepted."""
    ex = inst.example
    if ex is None:
        return
    assert ex.text.strip(), inst.key
    if not ex.literal:
        return
    value = parse_text(inst, ex.text)
    try:
        form.answer(inst.key, value)               # every literal example is a valid answer
    except AnswerError as e:
        raise AssertionError(f"{inst.key}: example {ex.text!r} refused: {e}") from None
    seen.add(inst.id)


def random_path(seed: int, on_question=None) -> Form:
    """``on_question(form, inst)`` is called before each question is answered."""
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    form = Form(tables={})
    form._start = rng.choice([0, 1])
    plan = rng.choice(CUSTOM_TREES)
    form._plan = (plan[0], plan[1], plan[2], plan[3], rng.choice(plan[4]))
    form._spec_size = (0, 0)
    form._ctx_R = lambda: form._walk()[1].R
    form._ctx_outcomes = lambda r: form._walk()[1].outcomes(r)
    for _ in range(400):
        inst = form.next()
        if inst is None:
            break
        if inst.key == "Q1.0":                          # the tree is known: make data for it
            spec = form._walk()[1].spec
            form.tables.update(make_tables(spec, form._start, nrng))
        if inst.key.startswith("Q0.4a"):
            ctx = form._walk()[1]
            form._spec_size = (ctx.R_planned, ctx.K_planned)
        if on_question is not None:
            on_question(form, inst)
        if inst.key == "Q6.1":
            form.answer("Q6.1", True)
            continue
        value = _choose(inst, form, rng)
        try:
            form.answer(inst.key, value)
        except AnswerError:
            if not inst.required:
                form.answer(inst.key, inst.default)
            elif inst.kind == "number":
                form.answer(inst.key, 0.3)
            elif inst.kind == "groups":                 # find any valid grouping
                R = form._ctx_R()
                pairs = [[[a, b]] for a in range(1, R + 1) for b in range(a + 1, R + 1)]
                for cand in pairs:
                    try:
                        form.answer(inst.key, cand)
                        break
                    except AnswerError:
                        continue
                else:
                    raise
            else:
                raise
    return form


def check_tuning(form: Form, fit) -> bool:
    """The form says which models have a step size to tune (else the burn-in is
    fixed); the blocks of the sampler must agree.  The inverse-Wishart proposal
    of correlated slopes only reports how often it is accepted."""
    tuned = {k for k in fit.results[0].accept_rates if not k.startswith("a.cov_mh_")}
    assert _tunes_a_step(form._walk()[1]) == bool(tuned), tuned
    return bool(tuned)


def mixed_link_refusal(kind, info) -> bool:
    """The one refusal a random path may meet: probit and logit nodes on one
    dimension (#33), named at review before the run."""
    return kind == "refused" and len(info) == 1 and "is driven through a probit link" in info[0].message


def run_path(form: Form):
    """('refused', problems) or ('fitted', fit); raises on anything else."""
    problems = [p for p in form.problems() if p.level == "error"]
    if problems:
        return "refused", problems
    from irtree.questionnaire.compile import run
    with contextlib.redirect_stdout(io.StringIO()):
        ns = run(form._program()[0].text(upto_section=5), form.tables)
    return "fitted", ns["fit"]
