"""
Interface A: the questionnaire as text prompts (notebook, VS Code or terminal).

    result = irtree.wizard(tables={"responses": df})
    fit = result.fit()            # or copy result.code into a cell

Every session, new or resumed, starts with where it stands (the file, the
answers saved, what comes next) and the commands (``COMMANDS``): Enter keeps
the shown default, ``back`` returns to the previous question, ``?`` explains
the question (with an example), ``summary`` lists the answers with numbers,
``goto <id or number>`` jumps to a question, ``exit`` saves and leaves (call
``irtree.wizard()`` again to resume or change answers), ``forget`` deletes the
saved answers and leaves, ``help`` shows the block again.

What is shown where (``_placement``): a question always shows what is needed
to answer it (the prompt, how to answer when it is not obvious, the choices,
the default or current answer).  An example goes under it only if it fits on
one line (``EXAMPLE_WIDTH``) and says something the screen does not already
show (its answer is not the default).  A longer example (a mapping matrix
laid out as a table) is marked ``(? shows an example)``.  ``?`` shows
everything: the meaning, the example in full with where it comes from, and
the code the answer maps to.
"""
from __future__ import annotations

import os
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field

from irtree.questionnaire import compile as C
from irtree.questionnaire.form import Form, MissingTablesError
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

COMMANDS = """\
At any question:
  Enter    keep the default or current answer
  ?        explain this question, with an example
  back     previous question
  summary  your answers, numbered
  goto 12  change answer 12 of the summary (or goto Q5.1)
  exit     save and leave        forget  delete the saved answers and leave
  help     show this again

In Python:
  irtree.wizard()                          resume, or change answers later
  irtree.wizard(tables={"responses": df})  use tables you have in memory
  result.fit(), print(result.code)         run the model, see its code"""


def _status(form: Form, path: str) -> str:
    """Where the session stands: new, or how many answers are saved and what comes next."""
    if not form.answers:
        return f"Session: new; answers are saved to {path} when you exit or finish"
    nxt = form.next()
    where = SECTIONS[nxt.section] if nxt is not None else "nothing left to answer"
    n = len(form.answers)
    return f"Session: {path}, {n} answer{'s' if n != 1 else ''} saved; next: {where}"


def _start_block(form: Form, path: str) -> str:
    """Shown at the start of every session and by ``help``."""
    return f"{_status(form, path)}\n\n{COMMANDS}"

#: An example longer than this (the whole line) moves from under the question to ``?``.
EXAMPLE_WIDTH = 100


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


def _repeats_the_screen(inst: Instance) -> bool:
    """True if the example's answer is the one already shown (the default or current answer)."""
    try:
        typed = parse_text(inst, inst.example.text)
    except AnswerError:
        return False
    shown = inst.value if inst.answered else (None if inst.required else inst.default)
    return shown is not None and show_value(inst, typed) == show_value(inst, shown)


def _placement(inst: Instance) -> str:
    """Where the example goes: "inline" (one line that adds something), "hint" (too long:
    the question is marked and ? shows it), or "help" (it repeats the screen: ? only)."""
    ex = inst.example
    if ex is None:
        return "none"
    if not ex.one_line or len(f"   e.g. {ex}") > EXAMPLE_WIDTH:
        return "hint"
    return "help" if _repeats_the_screen(inst) else "inline"


def _render(inst: Instance, out: Callable) -> None:
    out("")
    where = _placement(inst)
    how = "   (any number: e.g. 1, 3)" if inst.kind == "multi" and len(inst.options) > 1 else ""
    hint = "   (? shows an example)" if where == "hint" else ""
    out(f"[{inst.key}] {inst.prompt}{how}{hint}")
    if inst.options:
        for n, o in enumerate(inst.options, 1):
            out(f"   {n}. {o.label}")
    if where == "inline":
        out(f"   e.g. {inst.example}")
    if inst.answered:
        out(f"   current answer: {show_value(inst, inst.value)} (Enter keeps it)")
    elif not inst.required:
        out(f"   default: {show_value(inst, inst.default)} (Enter keeps it)")
    else:
        out("   (required)")


def _wrap(text: str, indent: str = "   ") -> str:
    return textwrap.fill(text, width=EXAMPLE_WIDTH, initial_indent=indent, subsequent_indent=indent)


def _explain(inst: Instance, question: str, explain: Callable | None, form: Form, out: Callable) -> None:
    if inst.description:
        out(_wrap(inst.description))
    ex = inst.example
    if ex is not None and ex.display:
        out(_wrap(f"Example: {ex.note}" if ex.note else "Example:"))
        for line in ex.display.splitlines():
            out(f"      {line}" if line else "")
    elif ex is not None:
        out(_wrap(f"Example: {ex}"))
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


def _delete(path: str, out: Callable) -> None:
    if os.path.exists(path):
        os.remove(path)
        out(f"Deleted {path}. Call irtree.wizard() to start again.")
    else:
        out(f"There were no saved answers in {path}.")


def _open_saved(path: str, tables: dict, input: Callable, out: Callable):
    """(form or None, leave?) for a saved session: resume, review, start over or delete."""
    menu = "   1. {first}   2. start over   3. delete the saved answers\n> "
    try:
        saved = Form.load(path, tables=tables)
    except MissingTablesError as e:
        names = ", ".join(f'"{n}": ...' for n in e.names)
        out(f"The saved answers in {path} use the table(s) {e.names} that you supplied last time.")
        out(f"To resume, call irtree.wizard(tables={{{names}}}) with the same tables.")
        choice = input(menu.format(first="stop here (keep the saved answers)")).strip().lower()
        if choice in ("", "1", "stop"):
            return None, True
        if choice in ("3", "delete"):
            _delete(path, out)
            return None, True
        out("   Starting over; the saved answers are replaced when you exit or finish.")
        return None, False
    except ValueError as e:
        out(f"Could not resume from {path}: {e}")
        return None, False
    finished = saved.is_complete()
    n = len(saved.answers)
    if finished:
        out(f"A finished session ({n} answers) was found in {path}.")
        first = "open the review to change answers"
    else:
        out(f"A saved session with {n} answer(s) was found in {path}.")
        first = "resume"
    if saved.cleared:
        out(f"   (answers that no longer apply were dropped: {', '.join(saved.cleared)})")
    choice = input(menu.format(first=first)).strip().lower()
    if choice in ("3", "delete"):
        _delete(path, out)
        return None, True
    if choice in ("2", "start over"):
        out("   Starting over; the saved answers are replaced when you exit or finish.")
        return None, False
    if finished:
        saved.clear("Q6.1")                  # back to the review, where goto changes any answer
    return saved, False


def wizard(tables: dict | None = None, *, resume: bool = True, path: str = ".irtree_session.json",
           explain: Callable | None = None, input: Callable = input, print: Callable = print):
    """Walk through the questionnaire as text prompts; return a ``WizardResult``.

    ``tables`` maps names to pandas DataFrames you already have in memory;
    answer a table question with that name (the program then refers to it by
    name).  File paths work without it.  Answers are saved to ``path`` when
    you type ``exit`` and when you finish; a later call resumes (a finished
    session opens at the review, where ``goto`` changes any answer), starts
    over, or deletes them.  ``forget`` at any question deletes them too.
    ``explain(instance, question, form) -> str`` plugs in a helper for ``?``.
    """
    out = print
    tables = dict(tables or {})
    form = None
    if resume and os.path.exists(path):
        form, leave = _open_saved(path, tables, input, out)
        if leave:
            return None
    if form is None:
        out("Welcome to the irtree specification wizard.")
        choice = input("Do you want to be guided through the specification?\n"
                       "   1. yes, walk me through it\n   2. no, show me the quick reference\n> ").strip().lower()
        if choice in ("2", "no", "n"):
            out(QUICK_REFERENCE)
            return None
        form = Form(tables=tables)
    out("")
    out(_start_block(form, path))

    history = form.history                      # saved with the answers, so back works after a resume
    forced: str | None = None
    section = None
    errors: list = []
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
            out(f"Saved to {path}. Call irtree.wizard() to resume or to change answers.")
            return None
        if low in ("forget", "delete"):
            sure = input(f"   Delete the saved answers in {path} and leave? (y/n)\n> ").strip().lower()
            if sure in ("y", "yes"):
                _delete(path, out)
                return None
            continue
        if low in ("back", "b"):
            asked = {i.key for i in form.instances()}
            while history and history[-1] not in asked:
                history.pop()                    # answers that no longer apply
            if history:
                forced = history.pop()
            else:
                out("This is the first question.")
            continue
        if low == "summary":
            out(form.summary())
            continue
        if low == "help":
            out(_start_block(form, path))
            continue
        if low.startswith("goto"):
            ref = text[4:].strip()
            keys = form.find(ref) if ref else []
            if len(keys) == 1:
                forced = keys[0]
            elif keys:
                out(f"   {ref} is asked {len(keys)} times; type one of: "
                    + ", ".join(f"goto {k}" for k in keys))
            else:
                out(f"   {ref or 'goto'}: not a question asked now; type summary to see the ids and numbers.")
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
            out("   Type goto <id or summary number> to change an answer.")
            forced = None
            continue
        if inst.key != "Q6.1":
            history.append(inst.key)
        forced = None

    form.save(path)
    model = form.build()
    code = form.code()
    out("")
    out(f"Done. Answers saved to {path}.")
    out("Run it with   fit = result.fit()   or copy   print(result.code)   into a cell.")
    return WizardResult(model=model, code=code, form=form, tables=tables)
