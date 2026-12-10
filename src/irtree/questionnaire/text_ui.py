"""
Interface A: the questionnaire as text prompts (notebook, VS Code or terminal).

    result = irtree.wizard(tables={"responses": df})
    fit = result.fit()            # or copy result.code into a cell

At every question: Enter keeps the shown default, ``back`` returns to the
previous question, ``?`` explains the question, ``goto <id>`` jumps to a
question, ``summary`` lists the answers, ``exit`` saves and leaves (call
``irtree.wizard()`` again to resume).
"""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field

from irtree.questionnaire import compile as C
from irtree.questionnaire.form import Form
from irtree.questionnaire.parse import parse_text, show_value
from irtree.questionnaire.schema import AnswerError, Instance

SECTIONS = {0: "Section 0: the tree", 1: "Section 1: the data", 2: "Section 2: node models",
            3: "Section 3: priors and correlations", 4: "Section 4: sharing across nodes",
            5: "Section 5: run settings", 6: "Section 6: review"}

QUICK_REFERENCE = """\
Quick reference (the IRTree model object; see the README for the functions)
  import irtree
  from irtree import IRTree, node, NormalPrior, LKJPrior
  model = IRTree(tree=irtree.disengagement_tree(binary=True))   # or ers_tree(), distractor_tree(),
                                                                 # irtree.IRTreeSpec(mapping=...)
  model.data("responses.csv", categories_start=1, person_id="id",
             person_covariates="persons.csv")                   # load_data's arguments
  model.nodes([node("rasch", person_cov=["escs"]), node("2pl")])
  model.share(b=[1, 2])                                          # sharing across nodes
  model.prior("b", NormalPrior(mean=0.0, variance=2.0), node=1)  # any prior
  model.correlate(theta=[1, 2]); model.prior("theta.correlation", LKJPrior(eta=2.0))
  fit = model.fit(iters=2000, chains=4, seed=42)
  fit.summary(); fit.diagnostics()
Run irtree.wizard() again whenever you want the guided questions.
"""

HELP = ("Enter = keep the shown default · back · ? = explain · goto <id> · summary · exit = save and leave")


@dataclass
class WizardResult:
    """What the wizard hands back: the model object, its program and the answers."""

    model: object
    code: str
    form: Form
    tables: dict = field(default_factory=dict)

    def fit(self):
        """Run the compiled program (run settings and outputs included); return the fit."""
        return C.run(self.code, self.tables)["fit"]


def _render(inst: Instance, out: Callable) -> None:
    out("")
    out(f"[{inst.key}] {inst.prompt}")
    if inst.options:
        for n, o in enumerate(inst.options, 1):
            out(f"   {n}. {o.label}")
    if inst.example is not None:
        out(f"   e.g. {inst.example}")
    if inst.answered:
        out(f"   current answer: {show_value(inst, inst.value)} (Enter keeps it)")
    elif not inst.required:
        out(f"   default: {show_value(inst, inst.default)} (Enter keeps it)")
    else:
        out("   (required)")


def _explain(inst: Instance, question: str, explain: Callable | None, form: Form, out: Callable) -> None:
    if inst.description:
        out(f"   {inst.description}")
    if inst.maps_to:
        out(f"   In the code: {inst.maps_to}")
    if explain is not None:
        out("   " + explain(inst, question, form))
    elif question:
        out("   (The language-model helper is not connected yet; the text above is the built-in help.)")


def _review(form: Form, out: Callable) -> list:
    out("")
    out("=" * 72)
    out("Review")
    out("=" * 72)
    out(form.summary())
    problems = form.problems()
    errors = [p for p in problems if p.level == "error"]
    if not errors:
        out("")
        out("The compiled program:")
        out("-" * 72)
        out(form.code().rstrip())
        out("-" * 72)
    for p in problems:
        where = f" (go to {p.key})" if p.key else ""
        out(f"{p.level.upper()}{where}: {p.message}")
    return errors


def wizard(tables: dict | None = None, *, resume: bool = True, path: str = ".irtree_session.json",
           explain: Callable | None = None, input: Callable = input, print: Callable = print):
    """Walk through the questionnaire as text prompts; return a ``WizardResult``.

    ``tables`` maps names to pandas DataFrames you already have in memory;
    answer a table question with that name (the program then refers to it by
    name).  File paths work without it.  Answers are saved to ``path`` when
    you type ``exit`` and when you finish, so a later call resumes.
    ``explain(instance, question, form) -> str`` plugs in a helper for ``?``.
    """
    out = print
    tables = dict(tables or {})
    form = None
    if resume and os.path.exists(path):
        try:
            saved = Form.load(path, tables=tables)
        except ValueError as e:
            out(f"Could not resume from {path}: {e}")
        else:
            n = len(saved.answers)
            out(f"A saved session with {n} answer(s) was found in {path}.")
            choice = input("   1. resume   2. start over\n> ").strip().lower()
            form = saved if choice in ("", "1", "resume") else None
            if saved.cleared:
                out(f"   (answers that no longer apply were dropped: {', '.join(saved.cleared)})")
    if form is None:
        out("Welcome to the irtree specification wizard.")
        choice = input("Do you want to be guided through the specification?\n"
                       "   1. yes, walk me through it\n   2. no, show me the quick reference\n> ").strip().lower()
        if choice in ("2", "no", "n"):
            out(QUICK_REFERENCE)
            return None
        form = Form(tables=tables)
    out(HELP)

    history: list[str] = []
    forced: str | None = None
    section = None
    while True:
        if forced is not None:
            try:
                inst = form.instance(forced)
            except KeyError:
                out(f"{forced} is not asked with the current answers.")
                forced, inst = None, form.next()
        else:
            inst = form.next()
        if inst is None:                         # everything answered
            if form.is_complete():
                break
            forced = "Q6.1"                      # the review was not confirmed: ask again
            continue
        if inst.section != section:
            section = inst.section
            out("")
            out(f"--- {SECTIONS[section]} ---")
        if inst.key == "Q6.1":
            errors = _review(form, out)
        _render(inst, out)
        raw = input("> ")
        text = raw.strip()
        low = text.lower()
        if low in ("exit", "quit"):
            form.save(path)
            out(f"Saved to {path}. Call irtree.wizard() to resume.")
            return None
        if low in ("back", "b"):
            if history:
                forced = history.pop()
            else:
                out("This is the first question.")
            continue
        if low == "summary":
            out(form.summary())
            continue
        if low.startswith("goto "):
            forced = text[5:].strip()
            continue
        if low.startswith("?"):
            _explain(inst, text[1:].strip(), explain, form, out)
            continue
        try:
            if not text:
                if inst.answered:
                    value = inst.value
                elif inst.required:
                    out("   This question needs an answer.")
                    continue
                else:
                    value = inst.default
            else:
                value = parse_text(inst, text)
            if inst.key == "Q6.1" and value is True and errors:
                out("   Fix the errors listed above first (goto <id>), then confirm.")
                continue
            cleared = form.answer(inst.key, value)
        except AnswerError as e:
            out(f"   {e}")
            continue
        if cleared:
            out(f"   Cleared because they no longer apply: {', '.join(cleared)}")
        if inst.key == "Q6.1" and value is False:
            out("   Type goto <id> to change an answer (ids are shown in the review).")
            forced = None
            history.append(inst.key)
            continue
        history.append(inst.key)
        forced = None

    form.save(path)
    model = form.build()
    code = form.code()
    out("")
    out(f"Done. Answers saved to {path}.")
    out("Run it with   fit = result.fit()   or copy   print(result.code)   into a cell.")
    return WizardResult(model=model, code=code, form=form, tables=tables)
