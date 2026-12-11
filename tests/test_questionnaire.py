"""The questionnaire core (irtree.questionnaire) and interface A (text prompts).

The core is the shared engine of every interface, so its guarantees are tested
here once: questions asked in the documented order and only when they apply,
answers checked, answers that no longer apply cleared, the compiled program
equal to hand-written wrapper code, save/resume, and the "100%" check that
random complete forms either are refused before the run or fit.
"""
import contextlib
import io
import json
import os

import numpy as np
import pytest

import irtree
from irtree.questionnaire import AnswerError, Form, parse_text, wizard
from irtree.questionnaire.compile import run
from tests._questionnaire_paths import check_example, make_tables, random_path, run_path

pytestmark = pytest.mark.fast

FAST = {"Q5.1": 60, "Q5.2": "fixed", "Q5.2a": 20, "Q5.3": 1}


def _tables(spec=None, start=1, seed=0):
    return make_tables(spec or irtree.disengagement_tree(), start, np.random.default_rng(seed))


def fill(form, script, confirm=True):
    """Answer every question asked: from ``script`` if given, else its default."""
    for _ in range(300):
        q = form.next()
        if q is None:
            return form
        if q.key == "Q6.1":
            if not confirm:
                return form
            form.answer("Q6.1", True)
            continue
        form.answer(q.key, script[q.key] if q.key in script else q.default)
    raise AssertionError("the form did not finish")


def _draws(code, tables):
    with contextlib.redirect_stdout(io.StringIO()):
        fit = run(code, tables)["fit"]
    arr, names = fit.draws_array()
    return arr, list(names)


# ---------------------------------------------------------------------------
# order, reachability, compiled program
# ---------------------------------------------------------------------------
def test_default_builtin_path_compiles_to_the_wrapper_program():
    form = fill(Form(tables=_tables()), {
        "Q0.1": "builtin", "Q0.2": "linear_2node_binary", "Q1.0": False,
        "Q1.2.table": "responses", "Q1.2.categories_start": 1, **FAST})
    asked = [i.key for i in form.instances()]
    assert asked[:4] == ["Q0.1", "Q0.2", "Q0.2a", "Q1.0"]
    assert asked[-2:] == ["Q6.2", "Q6.1"]                       # confirmation last
    assert "Q1.1" not in asked and "Q0.3a" not in asked         # not applicable
    assert form.is_complete() and form.problems() == []
    code = form.code()
    assert "model = IRTree(tree=irtree.disengagement_tree(binary=True))" in code
    assert "    responses,\n    categories_start=1," in code
    assert 'node("rasch"),  # Q2.1-Q2.3a: node 1 (disengagement)' in code
    assert 'fit = model.fit(iters=60, chains=1, seed=42, warmup="fixed", n_warmup=20)' in code
    assert isinstance(form.build(), irtree.IRTree)


def test_custom_tree_with_names_and_shared_trait():
    spec = irtree.ers_tree()
    form = fill(Form(tables=_tables(spec)), {
        "Q0.1": "custom", "Q0.3a": 4, "Q0.3b": 3, "Q0.3c": [2, 2, 2],
        "Q0.3d": [[0, 1, None], [0, 0, None], [1, None, 0], [1, None, 1]],
        "Q0.3e": [1, 2, 2], "Q0.4": True,
        "Q0.4a.nodes": ["direction", "ext_neg", "ext_pos"],
        "Q0.4a.categories": ["SD", "D", "A", "SA"],
        "Q1.0": False, "Q1.2.table": "responses", "Q1.2.categories_start": 1, **FAST})
    built = form.build()
    assert built.spec.node_to_latent == (0, 1, 1) and built.spec.node_names[1] == "ext_neg"
    code = form.code()
    assert "mapping=[[0, 1, None], [0, 0, None], [1, None, 0], [1, None, 1]]," in code
    assert "node_to_latent=(1, 2, 2)," in code


def test_compiled_covariate_model_matches_hand_written_wrapper_code():
    t = _tables()
    form = fill(Form(tables=t), {
        "Q0.1": "builtin", "Q0.2": "linear_2node_binary",
        "Q1.0": True, "Q1.1": "separate", "Q1.2.table": "responses",
        "Q1.3[X]": "persons", "Q1.3[Q]": "items", "Q1.2.categories_start": 1,
        "Q1.7[X]": "standardize", "Q1.7.columns[X]": ["escs"],
        "Q2.1[1]": "rasch", "Q2.1[2]": "2pl",
        "Q4.0": True, "Q4.1": [[1, 2]],
        "Q2.3[1]": ["X", "Q"], "Q2.3a.X[1]": ["female", "escs"], "Q2.3a.Q[1]": ["load"],
        "Q3.0": False, "Q3.1": ["b", "a"], "Q3.2.scope[b]": "node1", "Q3.2.mean[b]": 0.5,
        "Q3.2.variance[b]": "fixed", "Q3.2.value[b]": 2.0,
        "Q3.3": True, "Q3.3a": ["theta"], "Q3.3c.prior[theta]": "lkj", "Q3.3c.eta[theta]": 2.0,
        **FAST})
    assert [p for p in form.problems() if p.level == "error"] == []
    hand = '''
import irtree
from irtree import IRTree, node, LKJPrior, NormalPrior, TruncNormalPrior
model = IRTree(tree=irtree.disengagement_tree(binary=True))
model.data(responses, categories_start=1, person_covariates=persons, item_covariates=items,
           center={"X": ["escs"]}, scale={"X": ["escs"]})
model.nodes([node("rasch", person_cov=["female", "escs"], item_cov=["load"]),
             node("2pl", item_cov=["load"])])          # item covariates follow the b-sharing group
model.share(b=[1, 2])
model.prior("b", NormalPrior(mean=0.5, variance=2.0), node=1)
model.prior("a", TruncNormalPrior(mean=1.0, variance=0.5, lower=0.0))
model.prior("theta.correlation", LKJPrior(eta=2.0))
fit = model.fit(iters=60, chains=1, seed=42, warmup="fixed", n_warmup=20)
'''
    a1, n1 = _draws(form._program()[0].text(upto_section=5), t)
    a2, n2 = _draws(hand, t)
    assert n1 == n2
    np.testing.assert_array_equal(a1, a2)


def test_long_table_mode():
    t = _tables()
    form = fill(Form(tables=t), {
        "Q0.1": "builtin", "Q0.2": "linear_2node_binary",
        "Q1.0": True, "Q1.1": "long_table", "Q1.4.table": "longtab",
        "Q1.4.roles[X]": ["female"], "Q1.4.roles[W]": ["position"], "Q1.2.categories_start": 1,
        "Q2.3[2]": ["W"], **FAST})
    code = form.code()
    assert 'roles={"X": ["female"], "W": ["position"]},' in code
    assert 'node("rasch", pi_cov=["position"])' in code
    assert form.problems() == [] or all(p.level == "warning" for p in form.problems())


# ---------------------------------------------------------------------------
# answers: checks, clearing, required codes
# ---------------------------------------------------------------------------
def test_bad_answers_are_refused_with_reasons():
    form = Form()
    form.answer("Q0.1", "custom")
    form.answer("Q0.3a", 3)
    form.answer("Q0.3b", 2)
    form.answer("Q0.3c", [2, 2])
    with pytest.raises(AnswerError, match="never reached"):
        form.answer("Q0.3d", [[0, None], [1, None], [None, None]])
    with pytest.raises(AnswerError, match="same row"):
        form.answer("Q0.3d", [[1, 0], [1, 0], [0, 1]])
    form.answer("Q0.3d", [[0, None], [1, 0], [1, 1]])
    with pytest.raises(AnswerError, match="no gaps"):
        form.answer("Q0.3e", [1, 3])
    with pytest.raises(AnswerError, match="choose one of"):
        form.answer("Q0.1", "something")
    with pytest.raises(KeyError):
        form.answer("Q2.1[1]", "rasch")                        # not asked yet


def test_categories_start_has_no_default():
    form = Form(tables=_tables())
    for k, v in (("Q0.1", "builtin"), ("Q0.2", "linear_2node_binary"), ("Q1.0", False),
                 ("Q1.2.table", "responses")):
        form.answer(k, v)
    q = form.instance("Q1.2.categories_start")
    assert q.required
    assert any(p.key == "Q1.2.categories_start" for p in form.problems())


def test_changing_the_tree_clears_answers_that_depend_on_it():
    form = fill(Form(tables=_tables()), {
        "Q0.1": "builtin", "Q0.2": "linear_2node_binary", "Q1.0": False,
        "Q1.2.table": "responses", "Q1.2.categories_start": 1, "Q2.1[2]": "2pl", **FAST})
    form.tables.update(_tables(irtree.ers_tree()))
    cleared = form.answer("Q0.2", "nested_3node_shared_trait")
    assert "Q2.1[2]" in cleared and "Q6.1" not in form.answers
    assert form.next().key.startswith(("Q2", "Q4", "Q3", "Q5", "Q6"))
    assert "Q1.2.table" in form.answers                         # the data answers stay


def test_covariates_announced_but_none_given_is_flagged():
    form = fill(Form(tables=_tables()), {
        "Q0.1": "builtin", "Q0.2": "linear_2node_binary", "Q1.0": True, "Q1.1": "separate",
        "Q1.2.table": "responses", "Q1.2.categories_start": 1, **FAST}, confirm=False)
    assert "Q2.3[1]" not in [i.key for i in form.instances()]     # nothing to choose from
    errs = [p for p in form.problems() if p.level == "error"]
    assert errs and errs[0].key == "Q1.3[X]" and "no covariate table" in errs[0].message


def test_correlation_families_offered_only_when_a_block_is_possible():
    t = _tables(irtree.distractor_tree())
    form = fill(Form(tables=t), {
        "Q0.1": "builtin", "Q0.2": "nested_3node", "Q1.0": False, "Q1.2.table": "responses",
        "Q1.2.categories_start": 1, "Q4.0": True, "Q4.1": [[1, 2, 3]], "Q3.3": True, **FAST},
        confirm=False)
    fams = [o.key for o in form.instance("Q3.3a").options]
    assert "b" not in fams                                     # every binary node shares b


def test_estimated_slope_variance_needs_per_item_slopes():
    # Since #19 every node with per-item slopes takes an estimated slope
    # variance (probit 3PL and shared probit groups included); a node with one
    # common slope does not (the sampler rejects it).
    spec = irtree.disengagement_tree()
    form = fill(Form(tables=_tables(spec)), {
        "Q0.1": "builtin", "Q0.2": "linear_2node_binary", "Q1.0": False, "Q1.2.table": "responses",
        "Q1.2.categories_start": 1, "Q2.1[1]": "2pl", "Q2.2a[1]": "common", "Q2.1[2]": "3pl",
        "Q3.0": False, "Q3.1": ["a.variance", "a"], "Q3.2.family[a]": "lognormal", **FAST}, confirm=False)
    assert [o.key for o in form.instance("Q3.2.scope[a]").options] == ["node2"]   # no "all", not node 1
    assert 'model.prior("a", LogNormalPrior(mean=0.0, variance=InvGammaPrior(alpha=1.0, beta=1.0)), '\
           'node=2, force=True)' in form.code()
    assert [p for p in form.problems() if p.level == "error"] == []


def test_package_notes_are_shown_at_review():
    form = fill(Form(tables=_tables()), {
        "Q0.1": "builtin", "Q0.2": "linear_2node_binary", "Q1.0": False, "Q1.2.table": "responses",
        "Q1.2.categories_start": 1, "Q2.1[2]": "2pl", "Q3.0": False, "Q3.1": ["a.variance"], **FAST},
        confirm=False)
    notes = [p for p in form.problems() if p.level == "warning"]
    assert any("Metropolis-Hastings" in p.message for p in notes)


def test_evidence_mode_iteration_floor_is_checked():
    form = fill(Form(tables=_tables()), {
        "Q0.1": "builtin", "Q0.2": "linear_2node_binary", "Q1.0": False, "Q1.2.table": "responses",
        "Q1.2.categories_start": 1, "Q5.1": 1000, "Q5.3": 1}, confirm=False)
    errs = [p for p in form.problems() if p.level == "error"]
    assert errs and errs[0].key == "Q5.1" and "1600" in errs[0].message


# ---------------------------------------------------------------------------
# saving, parsing
# ---------------------------------------------------------------------------
def test_save_and_resume(tmp_path):
    t = _tables()
    form = fill(Form(tables=t), {
        "Q0.1": "builtin", "Q0.2": "linear_2node_binary", "Q1.0": False,
        "Q1.2.table": "responses", "Q1.2.categories_start": 1, **FAST}, confirm=False)
    path = form.save(str(tmp_path / "s.json"))
    with open(path) as fh:
        assert json.load(fh)["tables"] == ["responses"]     # only the tables the answers use
    with pytest.raises(ValueError, match="pass them in tables="):
        Form.load(path)
    back = Form.load(path, tables={"responses": t["responses"]})
    assert back.answers == form.answers and back.code() == form.code()


def test_parse_text():
    form = Form()
    q = form.next()                                            # Q0.1 single
    assert parse_text(q, "2") == "custom" and parse_text(q, "builtin") == "builtin"
    form.answer("Q0.1", "custom")
    form.answer("Q0.3a", 3)
    form.answer("Q0.3b", 2)
    assert parse_text(form.instance("Q0.3c"), "2, 3") == [2, 3]
    assert parse_text(form.instance("Q0.3d"), "0 -; 1 0; 1 1") == [[0, None], [1, 0], [1, 1]]
    with pytest.raises(AnswerError):
        parse_text(form.instance("Q0.3c"), "two")


# ---------------------------------------------------------------------------
# interface A
# ---------------------------------------------------------------------------
class Script:
    """Answers the wizard by question key; commands are given per question in order."""

    def __init__(self, by_key, entry="1"):
        self.by_key = {k: list(v) for k, v in by_key.items()}
        self.entry, self.out = entry, []

    def input(self, prompt=""):
        self.out.append(prompt)
        if "guided" in prompt or "start over" in prompt or "(y/n)" in prompt:
            return self.entry
        key = next(line[1:line.index("] ")] for line in reversed(self.out) if line.startswith("["))
        queue = self.by_key.get(key)
        return queue.pop(0) if queue else ""

    def print(self, *a):
        self.out.append(" ".join(str(x) for x in a))


def test_text_wizard_back_help_exit_and_resume(tmp_path):
    path = str(tmp_path / "session.json")
    t = _tables()
    s = Script({"Q0.1": ["1"], "Q0.2": ["1"],
                "Q0.2a": ["?", "", ""],               # explain, keep default; kept again after back
                "Q1.0": ["back", "no"],               # back to Q0.2a, then answer
                "Q1.2.table": ["nope.csv", "responses"],   # missing file refused
                "Q1.2.layout": ["exit"]})
    assert wizard(t, path=path, input=s.input, print=s.print) is None
    text = "\n".join(s.out)
    assert "Names only" in text and "no file 'nope.csv'" in text and "Saved to" in text

    s2 = Script({"Q1.2.categories_start": ["1"], "Q5.1": ["60"], "Q5.2": ["2"],
                 "Q5.2a": ["20"], "Q5.3": ["1"], "Q6.1": ["yes"]})
    res = wizard(t, path=path, input=s2.input, print=s2.print)
    assert res is not None and isinstance(res.model, irtree.IRTree)
    assert "categories_start=1" in res.code and 'warmup="fixed"' in res.code
    assert any("Review" in line for line in s2.out)
    with contextlib.redirect_stdout(io.StringIO()):
        assert res.fit() is not None


@pytest.mark.parametrize("seed", range(12))
def test_examples_are_accepted(seed):
    seen = set()
    random_path(seed, on_question=lambda form, inst: check_example(form, inst, seen))
    assert seen                                    # examples were shown and accepted


def _answer(form, answers):
    """Answer the given questions in order, leaving the others unanswered."""
    for k, v in answers.items():
        form.answer(k, v)
    return form


def test_examples_are_tailored_to_the_data():
    spec = irtree.disengagement_tree()
    tables = _tables(spec, start=0)
    tables["responses"].iloc[0, 1] = 99            # one missing code in the data
    form = Form(tables=tables)
    _answer(form, {"Q0.1": "builtin", "Q0.2": "linear_2node_binary", "Q1.0": False, "Q1.2.table": "responses"})
    assert form.instance("Q1.2.person_id").example.text == "person_id"
    assert form.instance("Q1.2.categories_start").example.text == "0"     # the codes start at 0
    form.answer("Q1.2.categories_start", 0)
    assert form.instance("Q1.5.responses").example.text == "99"
    _answer(form, {"Q1.5.responses": [99], "Q2.1[1]": "2pl", "Q2.1[2]": "logit-2pl", "Q4.0": True})
    assert form.instance("Q4.1").example.text == "1 2"
    assert form.instance("Q4.2").example.text == "1 2"
    _answer(form, {"Q4.1": [], "Q4.2": [], "Q3.0": True, "Q5.1": 2600, "Q5.2": "evidence", "Q5.2b": 1000})
    assert form.instance("Q5.5").example.text == "2"                  # 600 + 1000 x 2 <= 2600


def test_examples_for_a_custom_tree():
    form = Form()
    _answer(form, {"Q0.1": "custom", "Q0.3a": 5})
    ex = form.instance("Q0.3b").example
    assert ex.text == "3" and "midpoint, direction, extremity" in ex.note and "4: a chain" in ex.note
    _answer(form, {"Q0.3b": 3})
    assert form.instance("Q0.3c").example.text == "2, 2, 2"
    form.answer("Q0.3c", [2, 2, 2])
    ex = form.instance("Q0.3d").example
    assert ex.text == "0 0 1; 0 0 0; 1 - -; 0 1 0; 0 1 1"          # midpoint, direction, extremity
    assert "category 3     1       -       -" in ex.display
    form.answer("Q0.3d", parse_text(form.instance("Q0.3d"), ex.text))   # the package accepts the tree
    assert form.instance("Q0.3e").example.text == "1, 2, 2"
    form.answer("Q0.4", True)
    assert form.instance("Q0.4a.nodes").example.text == "midpoint, direction, extremity"


@pytest.mark.parametrize("K, outs", [(3, [2, 2]), (4, [2, 2]), (4, [2, 3]), (5, [2, 2, 2]), (6, [2, 3]),
                                     (8, [2, 2, 2]), (9, [2, 2, 2, 2]), (5, [2, 2, 2, 2])])
def test_matrix_examples_are_valid_trees(K, outs):
    form = _answer(Form(), {"Q0.1": "custom", "Q0.3a": K, "Q0.3b": len(outs), "Q0.3c": outs})
    ex = form.instance("Q0.3d").example
    form.answer("Q0.3d", parse_text(form.instance("Q0.3d"), ex.text))
    assert "typed:" in ex.display


def test_examples_go_under_the_question_only_when_one_line():
    from irtree.questionnaire.text_ui import _explain, _render
    form = _answer(Form(), {"Q0.1": "custom", "Q0.3a": 3})
    lines = []
    _render(form.instance("Q0.3b"), lines.append)                  # one line, new: under it
    assert any(line.startswith("   e.g. 2    (a chain") for line in lines)
    form.answer("Q0.3b", 2)
    lines = []
    _render(form.instance("Q0.3c"), lines.append)                  # "2, 2" is the default: ? only
    assert not any("e.g." in line or "? shows" in line for line in lines)
    lines = []
    _explain(form.instance("Q0.3c"), "", None, form, lines.append)
    assert any(line.startswith("   Example: 2, 2") for line in lines)
    lines = []
    _render(form.instance("Q0.3d"), lines.append)                  # a matrix: marked, not shown
    text = "\n".join(lines)
    assert "(? shows an example)" in text and "e.g." not in text
    lines = []
    _explain(form.instance("Q0.3d"), "", None, form, lines.append)  # ? lays it out
    text = "\n".join(lines)
    assert "node 1  node 2" in text and "typed: 0 -; 1 0; 1 1" in text and "midpoint first" in text


def test_value_times_count_shorthand():
    form = Form()
    _answer(form, {"Q0.1": "custom", "Q0.3a": 4, "Q0.3b": 3})
    assert parse_text(form.instance("Q0.3c"), "2*3") == [2, 2, 2]
    with pytest.raises(AnswerError):
        parse_text(form.instance("Q0.3c"), "2*x")


def _finished_session(path, t):
    s = Script({"Q0.1": ["1"], "Q0.2": ["1"], "Q1.0": ["no"], "Q1.2.table": ["responses"],
                "Q1.2.categories_start": ["1"], "Q5.1": ["60"], "Q5.2": ["2"], "Q5.2a": ["20"],
                "Q5.3": ["1"], "Q6.1": ["yes"]})
    assert wizard(t, path=path, input=s.input, print=s.print) is not None


def test_wizard_reopens_a_finished_session_at_the_review(tmp_path):
    path, t = str(tmp_path / "s.json"), _tables()
    _finished_session(path, t)
    s = Script({"Q6.1": ["goto Q2.1", "goto Q5.1", "yes"], "Q5.1": ["80"]}, entry="1")
    res = wizard(t, path=path, input=s.input, print=s.print)
    text = "\n".join(s.out)
    assert "A finished session" in text and "Review" in text
    assert "goto Q2.1[1], goto Q2.1[2]" in text                   # a bare id asked per node
    assert "iters=80" in res.code


def test_wizard_goto_a_summary_line(tmp_path):
    path, t = str(tmp_path / "s.json"), _tables()
    _finished_session(path, t)
    form = Form.load(path, tables=t)
    n = next(k for k, line in enumerate(form.summary().splitlines()) if "Q5.3 " in line)
    number = form.summary().splitlines()[n].split(".")[0].strip()
    assert form.find(number) == ["Q5.3"] and form.find("q5.3") == ["Q5.3"]
    s = Script({"Q6.1": [f"goto {number}", "yes"], "Q5.3": ["2"]}, entry="1")
    assert "chains=2" in wizard(t, path=path, input=s.input, print=s.print).code


def test_wizard_deletes_saved_answers(tmp_path):
    path, t = str(tmp_path / "s.json"), _tables()
    _finished_session(path, t)
    s = Script({}, entry="3")                                      # the resume menu: delete
    assert wizard(t, path=path, input=s.input, print=s.print) is None
    assert not os.path.exists(path) and "Deleted" in "\n".join(s.out)

    s = Script({"Q0.1": ["1"], "Q0.2": ["exit"]})
    assert wizard(t, path=path, input=s.input, print=s.print) is None
    assert os.path.exists(path)
    s = Script({"Q0.2": ["forget"]}, entry="y")                    # resume, then forget at a question
    assert wizard(t, path=path, input=s.input, print=s.print) is None
    assert not os.path.exists(path)


def test_wizard_does_not_overwrite_when_tables_are_missing(tmp_path):
    path, t = str(tmp_path / "s.json"), _tables()
    _finished_session(path, t)
    before = open(path).read()
    s = Script({}, entry="")                                       # Enter: stop here
    assert wizard({}, path=path, input=s.input, print=s.print) is None
    assert open(path).read() == before
    assert 'irtree.wizard(tables={"responses": ...})' in "\n".join(s.out)
    s = Script({"Q6.1": ["yes"]}, entry="1")                       # unused tables are not needed
    assert wizard({"responses": t["responses"]}, path=path, input=s.input, print=s.print) is not None


def test_wizard_back_works_after_resume(tmp_path):
    path, t = str(tmp_path / "s.json"), _tables()
    s = Script({"Q0.1": ["1"], "Q0.2": ["1"], "Q0.2a": [""], "Q1.0": ["exit"]})
    wizard(t, path=path, input=s.input, print=s.print)
    s = Script({"Q1.0": ["back", "exit"], "Q0.2a": [""]}, entry="1")
    wizard(t, path=path, input=s.input, print=s.print)
    after = "\n".join(s.out)
    assert "This is the first question." not in after and "[Q0.2a]" in after


def test_every_session_starts_with_status_and_commands(tmp_path):
    path, t = str(tmp_path / "s.json"), _tables()
    s = Script({"Q0.1": ["1"], "Q0.2": ["help", "exit"]})
    wizard(t, path=path, input=s.input, print=s.print)
    first = "\n".join(s.out)
    assert f"Session: new; answers are saved to {path}" in first
    assert first.count("forget  delete the saved answers") == 2          # at the start and on help
    s = Script({"Q0.2": ["exit"]}, entry="1")
    wizard(t, path=path, input=s.input, print=s.print)
    again = "\n".join(s.out)
    assert f"Session: {path}, 1 answer saved; next: Section 0: the tree" in again
    assert "result.fit(), print(result.code)" in again


def test_text_wizard_quick_reference():
    s = Script({}, entry="2")
    assert wizard(input=s.input, print=s.print, resume=False) is None
    assert any("Quick reference" in line for line in s.out)


# ---------------------------------------------------------------------------
# the "100%" check: random complete forms are refused before the run, or fit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(12))
def test_random_paths_fit_or_are_refused(seed):
    kind, info = run_path(random_path(seed))
    assert kind == "fitted", [p.message for p in info]
