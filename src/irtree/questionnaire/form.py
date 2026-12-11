"""
The questionnaire engine: answers in, checked program out.

A ``Form`` stores the answers given so far.  Every call walks the question
bank in asking order and works out which questions are asked now (their
``asked`` rule), what each one's options and default are, and which required
questions are still open.  This is the single source of truth for every
interface (text prompts, notebook form, web page, AI interviewer):

    form = Form(tables={"responses": df})
    q = form.next()                      # the next question to ask
    form.answer(q.key, value)            # validated; returns cleared keys
    form.problems()                      # errors and warnings for review
    print(form.code())                   # the compiled program
    model = form.build()                 # the IRTree object, built by that program

An answer is kept only while its question is still asked and the answer is
still valid; changing the tree clears the answers that depend on it.
"""
from __future__ import annotations

import contextlib
import io
import json
import keyword
import math
import os
import warnings
from typing import Any

from irtree.questionnaire import compile as C
from irtree.questionnaire.parse import show_value
from irtree.questionnaire.questions import (
    BY_ID,
    QUESTIONS,
    SLOPE_MODELS,
    TOPOLOGIES,
)
from irtree.questionnaire.schema import REQUIRED, AnswerError, Instance, Problem

FORMAT = "irtree-questionnaire"
_TABLE_KEYS = ("Q1.2.table", "Q1.4.table", "Q1.3[X]", "Q1.3[Q]", "Q1.3[W]")


class MissingTablesError(ValueError):
    """Saved answers refer to supplied tables that were not supplied again."""

    def __init__(self, names: list[str]):
        self.names = names
        super().__init__(f"the saved answers use the table(s) {names}; pass them in tables=.")
_RESERVED = {"irtree", "IRTree", "node", "model", "tree", "fit", "diagnostics", "draws", "waic", "loo"}


def _sig(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# Context: what the rules may read while the bank is walked
# ---------------------------------------------------------------------------
class Ctx:
    """Read-only view of the effective values of the questions walked so far."""

    def __init__(self, form: Form, values: dict):
        self._f = form
        self._v = values

    # -- raw values ---------------------------------------------------------
    def v(self, key: str, default=None):
        val = self._v.get(key, default)
        return default if val is REQUIRED else val

    # -- tables (for examples) -------------------------------------------------
    @property
    def tables(self) -> dict:
        """The tables the user supplied, by name."""
        return self._f.tables

    def table(self, name):
        """A supplied table or a CSV/TSV file as a DataFrame, or None."""
        return self._f._table(name)

    def columns(self, name) -> list[str]:
        return self._f._columns(name)

    def cached(self, key, make):
        return self._f._cached(key, make)

    # -- the tree -----------------------------------------------------------
    @property
    def plain_spec(self):
        """The built-in tree as the factory makes it (labels ignored)."""
        topo = self.v("Q0.2")
        if self.v("Q0.1") != "builtin" or topo is None:
            return None
        return self._f._cached(("factory", topo), lambda: C.run(
            f"import irtree\nspec = {TOPOLOGIES[topo][1]}", {})["spec"])

    @property
    def spec(self):
        keys = {k: val for k, val in self._v.items() if k.startswith("Q0.")}
        code = C.partial_program(self._v, self, self._f.tables, with_data=False)
        if code is None:
            return None
        return self._f._cached(("spec", _sig(keys)), lambda: C.run(code, self._f.tables)["model"].spec)

    @property
    def R(self) -> int:
        s = self.spec
        return s.n_nodes if s is not None else 0

    @property
    def D(self) -> int:
        s = self.spec
        return s.n_latent_dims if s is not None else 0

    @property
    def R_planned(self) -> int | None:
        return self.plain_spec.n_nodes if self.plain_spec is not None else self.v("Q0.3b")

    @property
    def K_planned(self) -> int | None:
        return self.plain_spec.n_categories if self.plain_spec is not None else self.v("Q0.3a")

    def outcomes(self, r: int) -> int:
        return int(self.spec.outcomes_per_node[r - 1])

    def node_label(self, r: int) -> str:
        names = self.spec.node_names if self.spec is not None else None
        return f"node {r} ({names[r - 1]})" if names else f"node {r}"

    def trait_of(self, r: int) -> int:
        n2l = self.spec.node_to_latent
        return (n2l[r - 1] if n2l is not None else r - 1) + 1

    def first_of_trait(self, r: int) -> bool:
        return r == min(q for q in range(1, self.R + 1) if self.trait_of(q) == self.trait_of(r))

    # -- the data -----------------------------------------------------------
    def _load(self, scaling: bool):
        keys = {k: val for k, val in self._v.items() if k.startswith(("Q0.", "Q1."))}
        if not scaling:
            keys = {k: val for k, val in keys.items() if not k.startswith("Q1.7")}
        code = C.partial_program(self._v, self, self._f.tables, with_data=True, scaling=scaling)
        if code is None:
            return None
        ids = sorted((n, id(t)) for n, t in self._f.tables.items())

        def load():
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    data = C.run(code, self._f.tables)["model"]._data
                return {"data": data, "error": None, "notes": buf.getvalue().strip()}
            except Exception as e:                      # reported at review, not raised
                return {"data": None, "error": f"{type(e).__name__}: {e}", "notes": buf.getvalue().strip()}
        return self._f._cached(("data", scaling, _sig(keys), _sig(ids)), load)

    @property
    def data(self):
        got = self._load(scaling=True)
        return got["data"] if got else None

    @property
    def data_error(self) -> str | None:
        got = self._load(scaling=True)
        return got["error"] if got else None

    def names(self, kind: str, centered: bool = True) -> list[str]:
        got = self._load(scaling=centered)
        d = got["data"] if got else None
        if d is None:
            return []
        return list(getattr(d, f"{kind}_names") or [])

    def available_kinds(self) -> list[str]:
        return [k for k in "XQW" if self.names(k)]

    def declared_kinds(self) -> list[str]:
        if self.v("Q1.0") is not True:
            return []
        if self.v("Q1.1") == "long_table":
            return [k for k in "XQW" if self.v(f"Q1.4.roles[{k}]")]
        return [k for k in "XQW" if self.v(f"Q1.3[{k}]")]

    def covariate_candidates(self) -> list[str]:
        cols = self._f._columns(self.v("Q1.4.table"))
        skip = {self.v("Q1.2.person_id", "person_id"), self.v("Q1.2.item_id", "item_id"),
                self.v("Q1.2.response_col", "response")}
        return [c for c in cols if c not in skip]

    def covariate_matrix(self, kind: str):
        """(names, rows x columns array) of the unscaled covariates of a kind, or None."""
        got = self._load(scaling=False)
        d = got["data"] if got else None
        arr = getattr(d, kind, None) if d is not None else None
        if arr is None:
            return None
        return list(getattr(d, f"{kind}_names") or []), arr.reshape(-1, arr.shape[-1])

    @property
    def n_items(self) -> int:
        return int(self.data.n_items) if self.data is not None else 0

    def n_missing(self, kind: str) -> int:
        d = self.data
        if d is None:
            return 0
        n = getattr(d, f"n_missing_{kind}", 0)
        try:
            return int(sum(n)) if hasattr(n, "__len__") else int(n or 0)
        except TypeError:
            return 0

    # -- node models ----------------------------------------------------------
    def _src(self, r: int) -> int:
        return 1 if self.v("Q2.0") else r

    def model(self, r: int):
        return self.v(f"Q2.1[{self._src(r)}]")

    def slope_mode(self, r: int):
        return self.v(f"Q2.2a[{self._src(r)}]") if self.model(r) in SLOPE_MODELS else None

    def counts(self, r: int):
        s = self._src(r)
        return self.v(f"Q2.2b.counts[{s}]") if self.v(f"Q2.2b[{s}]") == "mixed" else None

    def is_mixed(self, r: int) -> bool:
        return self.counts(r) is not None

    def has_slopes(self, r: int) -> bool:
        return self.model(r) in SLOPE_MODELS

    def per_item_slope_nodes(self) -> list[int]:
        return [r for r in range(1, self.R + 1) if self.has_slopes(r) and self.slope_mode(r) != "common"]

    def binary_nodes(self) -> list[int]:
        return [r for r in range(1, self.R + 1) if self.outcomes(r) == 2]

    def correlatable(self, fam: str) -> bool:
        """At least two eligible nodes in different sharing groups (a block needs them)."""
        members = self.binary_nodes() if fam == "b" else self.per_item_slope_nodes()
        groups = self.share_groups("Q4.1" if fam == "b" else "Q4.2")
        units = {next((tuple(g) for g in groups if r in g), (r,)) for r in members}
        return len(units) >= 2

    # -- sharing and covariates -------------------------------------------------
    def share_groups(self, qid: str) -> list[list[int]]:
        return [list(g) for g in (self.v(qid) or [])]

    def first_of_bgroup(self, r: int) -> bool:
        for g in self.share_groups("Q4.1"):
            if r in g:
                return r == min(g)
        return True

    def node_cov(self, r: int, kind: str) -> list[str]:
        if kind == "X":
            src = min(q for q in range(1, self.R + 1) if self.trait_of(q) == self.trait_of(r))
        elif kind == "Q":
            src = next((min(g) for g in self.share_groups("Q4.1") if r in g), r)
        else:
            src = r
        if kind not in (self.v(f"Q2.3[{src}]") or []):
            return []
        return list(self.v(f"Q2.3a.{kind}[{src}]") or [])

    def nodes_with(self, p: str) -> list[int]:
        rs = range(1, self.R + 1)
        if p in ("theta", "b"):
            return list(rs)
        if p in ("b.binary", "b.poly"):
            return [r for r in rs if self.is_mixed(r)]
        if p == "a":
            return [r for r in rs if self.has_slopes(r)]
        if p == "a.variance":       # not a node with one common slope (the sampler rejects it)
            return self.per_item_slope_nodes()
        if p == "c":
            return [r for r in rs if self.model(r) in ("3pl", "logit-3pl")]
        kind = {"beta": "X", "kappa": "Q", "gamma": "W"}.get(p)
        return [r for r in rs if kind and self.node_cov(r, kind)]


# ---------------------------------------------------------------------------
# Answer validation
# ---------------------------------------------------------------------------
def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) or (
        isinstance(x, float) and math.isfinite(x) and x == int(x))


def _bounds(q, x, what="value"):
    if q.lo is not None and x < q.lo:
        raise AnswerError(f"the {what} must be at least {q.lo:g}.")
    if q.hi is not None and x > q.hi:
        raise AnswerError(f"the {what} must be at most {q.hi:g}.")


def normalize(inst: Instance, value, ctx: Ctx, tables: dict):
    """Check an answer against its question; return it in canonical form."""
    q, kind = inst.question, inst.kind
    empty = value is None or value == "" or (isinstance(value, (list, tuple)) and len(value) == 0)
    if empty and kind not in ("bool", "multi", "groups"):
        if q.optional:
            return None if kind in ("table", "text") else ([] if kind.endswith("list") else None)
        raise AnswerError("an answer is required.")

    if kind == "single":
        for o in inst.options:
            if value == o.key or str(value) == str(o.key):
                out = o.key
                break
        else:
            raise AnswerError(f"choose one of: {', '.join(str(o.key) for o in inst.options)}.")
    elif kind == "multi":
        keys = [o.key for o in inst.options]
        vals = list(value or [])
        bad = [x for x in vals if not any(x == k or str(x) == str(k) for k in keys)]
        if bad:
            raise AnswerError(f"{bad} not among the options: {keys}.")
        out = [k for k in keys if any(x == k or str(x) == str(k) for x in vals)]
        if not out and not q.optional:
            raise AnswerError("choose at least one option.")
    elif kind == "bool":
        if not isinstance(value, bool) and type(value).__name__ != "bool_":
            raise AnswerError("answer yes or no.")
        out = bool(value)
    elif kind == "int":
        if not _is_int(value):
            raise AnswerError("a whole number is required.")
        out = int(value)
        _bounds(q, out)
    elif kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise AnswerError("a number is required.")
        out = float(value)
        _bounds(q, out)
    elif kind == "text":
        if not isinstance(value, str) or not value.strip():
            raise AnswerError("a text answer is required.")
        out = value.strip()
    elif kind in ("text_list", "int_list", "number_list"):
        vals = list(value)
        if kind == "text_list":
            if any(not isinstance(x, str) or not x.strip() for x in vals):
                raise AnswerError("every entry must be non-empty text.")
            out = [x.strip() for x in vals]
            if len(set(out)) != len(out):
                raise AnswerError("names must be different from each other.")
        elif kind == "int_list":
            if any(not _is_int(x) for x in vals):
                raise AnswerError("every entry must be a whole number.")
            out = [int(x) for x in vals]
            for x in out:
                _bounds(q, x, "entries")
        else:
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in vals):
                raise AnswerError("every entry must be a number.")
            out = [float(x) for x in vals]
        n = q.length(ctx, inst.index) if q.length else None
        if n is not None and len(out) != n:
            raise AnswerError(f"give exactly {n} entries; got {len(out)}.")
    elif kind == "matrix":
        try:
            out = [[None if c is None else int(c) for c in row] for row in value]
        except (TypeError, ValueError):
            raise AnswerError("matrix cells must be whole numbers or '-'.") from None
    elif kind == "groups":
        try:
            out = [[int(x) for x in g] for g in (value or [])]
        except (TypeError, ValueError):
            raise AnswerError("groups are lists of whole numbers.") from None
    elif kind == "table":
        if not isinstance(value, str):
            raise AnswerError("give a file path, or the name of a table you supplied.")
        out = value.strip()
        if out not in tables and not os.path.isfile(out):
            known = f" Supplied tables: {sorted(tables)}." if tables else ""
            raise AnswerError(f"no file {out!r} and no supplied table of that name.{known}")
    else:                                               # pragma: no cover
        raise AnswerError(f"unknown question kind {kind}")

    if q.check is not None and out is not None:
        q.check(out, ctx, inst.index)
    return out


# ---------------------------------------------------------------------------
# The form
# ---------------------------------------------------------------------------
class Form:
    """Answers to the questionnaire, with everything derived from them."""

    def __init__(self, tables: dict | None = None, answers: dict | None = None):
        self.tables = dict(tables or {})
        for name in self.tables:
            if not name.isidentifier() or keyword.iskeyword(name) or name in _RESERVED:
                raise ValueError(
                    f"table name {name!r} must be a plain Python name and not one of {sorted(_RESERVED)}; "
                    f"the compiled program refers to the table by that name.")
        self.answers: dict[str, Any] = {}
        self._cache: dict = {}
        self.cleared: list[str] = []
        self.history: list[str] = []            # keys in the order they were answered (for back)
        if answers:
            self.answers.update(answers)
            self.cleared = self._prune(tree_before=None)

    # -- caching ------------------------------------------------------------
    def _cached(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def _table(self, table):
        """A supplied or CSV/TSV table as a DataFrame (cached), or None."""
        if table is None:
            return None
        if table in self.tables:
            return self.tables[table]
        if not os.path.isfile(table):
            return None

        def read():
            import pandas as pd
            sep = "\t" if str(table).endswith((".tsv", ".tab")) else ","
            try:
                return pd.read_csv(table, sep=sep)
            except Exception:
                return None
        return self._cached(("table", table, os.path.getmtime(table)), read)

    def _columns(self, table) -> list[str]:
        if table is None:
            return []
        if table in self.tables:
            return [str(c) for c in self.tables[table].columns]

        def read():
            import pandas as pd
            sep = "\t" if str(table).endswith((".tsv", ".tab")) else ","
            try:
                return [str(c) for c in pd.read_csv(table, sep=sep, nrows=0).columns]
            except Exception:
                return []
        return self._cached(("columns", table, os.path.getmtime(table) if os.path.isfile(table) else 0), read)

    # -- walking the bank -------------------------------------------------------
    def _walk(self):
        values: dict = {}
        ctx = Ctx(self, values)
        out: list[Instance] = []

        def visit(q, idx):
            try:
                asked = q.asked(ctx, idx)
            except Exception:
                asked = False
            if not asked:
                return
            key = q.key(idx)
            default = q.default_for(ctx, idx)
            inst = Instance(q, idx, key, self._prompt(q, ctx, idx), q.options_for(ctx, idx), default)
            if q.example is not None:               # built only when an interface shows it
                snap, opts = dict(values), inst.options
                inst.example_source = lambda: q.example_for(Ctx(self, snap), idx, opts)
            if key in self.answers:
                inst.value, inst.answered = self.answers[key], True
            else:
                inst.value = None if default is REQUIRED else default
            values[key] = inst.value
            out.append(inst)

        i = 0
        while i < len(QUESTIONS):
            q = QUESTIONS[i]
            if q.group is None:
                for idx in (list(q.indices(ctx)) if q.per else [None]):
                    visit(q, idx)
                i += 1
                continue
            # a group: every question of the group for the first index, then the next
            j = i
            while j < len(QUESTIONS) and QUESTIONS[j].group == q.group:
                j += 1
            members = QUESTIONS[i:j]
            order = list(members[0].indices(ctx))
            for idx in order:
                for m in members:
                    if idx in m.indices(ctx):
                        visit(m, idx)
            for m in members:                       # indices only later members have
                for idx in m.indices(ctx):
                    if idx not in order:
                        visit(m, idx)
            i = j
        return out, ctx

    @staticmethod
    def _prompt(q, ctx, idx) -> str:
        if q.per is None:
            return q.prompt
        label = {"node": lambda: ctx.node_label(idx),
                 "kind": lambda: {"X": "person (X)", "Q": "item (Q)", "W": "person x item (W)"}[idx],
                 "param": lambda: str(idx), "family": lambda: str(idx)}[q.per]()
        return q.prompt.format(node=label, kind=label, param=label, family=label)

    # -- public queries -----------------------------------------------------------
    def instances(self) -> list[Instance]:
        """Every question asked now, in asking order, with its current value."""
        return self._walk()[0]

    def instance(self, key: str) -> Instance:
        for inst in self.instances():
            if inst.key == key:
                return inst
        raise KeyError(f"{key} is not asked with the current answers.")

    def next(self) -> Instance | None:
        """The first question asked now that has no answer yet."""
        return next((i for i in self.instances() if not i.answered), None)

    def missing(self) -> list[Instance]:
        """Required questions without an answer."""
        return [i for i in self.instances() if i.missing]

    def value(self, key: str):
        return self.instance(key).value

    def is_complete(self) -> bool:
        """Everything required is answered and the review was confirmed."""
        return not self.missing() and self.answers.get("Q6.1") is True

    # -- answering ------------------------------------------------------------------
    def _tree_sig(self):
        try:
            _, ctx = self._walk()
            s = ctx.spec
        except Exception:
            return None
        return None if s is None else _sig([s.mapping.tolist(), s.node_to_latent])

    def answer(self, key: str, value) -> list[str]:
        """Record an answer (validated); return the keys of answers it cleared."""
        insts, ctx = self._walk()
        inst = next((i for i in insts if i.key == key), None)
        if inst is None:
            raise KeyError(f"{key} is not asked with the current answers.")
        val = normalize(inst, value, ctx, self.tables)
        tree_before = self._tree_sig()
        self.answers[key] = val
        if key != "Q6.1":
            self.answers.pop("Q6.1", None)          # any change needs a new confirmation
        cleared = self._prune(tree_before)
        self.cleared = cleared
        return cleared

    def accept_default(self, key: str) -> list[str]:
        inst = self.instance(key)
        if inst.required:
            raise AnswerError("this question has no default; an answer is required.")
        return self.answer(key, inst.default)

    def clear(self, key: str) -> list[str]:
        """Remove an answer (the question falls back to its default)."""
        tree_before = self._tree_sig()
        self.answers.pop(key, None)
        self.answers.pop("Q6.1", None)
        return [key] + self._prune(tree_before)

    def _prune(self, tree_before) -> list[str]:
        cleared: list[str] = []
        tree_after = self._tree_sig()
        if tree_before is not None and tree_after != tree_before:
            for k in list(self.answers):
                if BY_ID[k.split("[")[0]].tree_dependent:
                    cleared.append(k)
                    del self.answers[k]
        for _ in range(len(QUESTIONS) + 5):           # until stable
            insts, ctx = self._walk()
            asked = {i.key: i for i in insts}
            dropped = []
            for k in list(self.answers):
                inst = asked.get(k)
                if inst is None:
                    dropped.append(k)
                    continue
                try:
                    self.answers[k] = normalize(inst, self.answers[k], ctx, self.tables)
                except AnswerError:
                    dropped.append(k)
            for k in dropped:
                del self.answers[k]
            cleared += dropped
            if not dropped:
                break
        return cleared

    # -- compiling and checking ------------------------------------------------------
    def _program(self):
        insts, ctx = self._walk()
        values = {i.key: i.value for i in insts}
        return C.program(values, ctx, self.tables), ctx

    def code(self) -> str:
        """The compiled program (requires Sections 0-2 to be complete)."""
        return self._program()[0].text()

    def build(self):
        """The ``IRTree`` object, built by running the compiled program up to the run."""
        prog, _ = self._program()
        return C.run(prog.text(upto_section=4), self.tables)["model"]

    def problems(self) -> list[Problem]:
        """Errors (block the run) and warnings (shown at review)."""
        insts, ctx = self._walk()
        out = [Problem("error", i.key, "required, not answered yet")
               for i in insts if i.missing and i.key != "Q6.1"]
        if ctx.data_error:
            key = "Q1.4.table" if ctx.v("Q1.1") == "long_table" else "Q1.2.table"
            out.append(Problem("error", key, f"the data could not be loaded: {ctx.data_error}"))
        if ctx.v("Q1.0") is True and ctx.v("Q1.2.categories_start") is not None and not ctx.declared_kinds():
            long_mode = ctx.v("Q1.1") == "long_table"
            out.append(Problem("error", "Q1.4.roles[X]" if long_mode else "Q1.3[X]",
                               "you answered that you have covariates (Q1.0), but no covariate "
                               + ("column was named" if long_mode else "table was given")
                               + "; give one, or answer no at Q1.0."))
        if out:
            return out
        try:
            prog, ctx = self._program()
        except AnswerError as e:
            return [Problem("error", None, str(e))]
        code = prog.text(upto_section=4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    C.run(code, self.tables)["model"].validate()
            except Exception as e:
                out.append(Problem("error", C.blame(e, code), f"{type(e).__name__}: {e}"))
        seen = set()
        for w in caught:                      # the package's own notes, shown at review
            msg = str(w.message)
            if issubclass(w.category, UserWarning) and msg not in seen:
                seen.add(msg)
                out.append(Problem("warning", None, msg))
        v = {i.key: i.value for i in insts}
        out += _rules(v, ctx)
        return out

    # -- review text ----------------------------------------------------------------
    def summary(self) -> str:
        """The answers, one numbered line per question asked, by section."""
        lines, section = [], None
        names = {0: "Tree", 1: "Data", 2: "Node models", 3: "Priors and correlations",
                 4: "Sharing", 5: "Run", 6: "Review"}
        for n, i in enumerate(self.instances(), 1):
            if i.section != section:
                section = i.section
                lines.append(f"{names[section]}:")
            shown = "(not answered)" if i.missing else show_value(i, i.value)
            tag = "" if i.answered or i.missing else "  [default]"
            lines.append(f"{n:>4}. {i.key:<22} {i.prompt[:56]:<56} {shown}{tag}")
        return "\n".join(lines)

    def find(self, ref: str) -> list[str]:
        """Keys of the questions asked now that ``ref`` names: a line number of
        ``summary()``, a key (``Q2.1[2]``) or an id asked several times
        (``Q2.1`` gives every node's key).  Case is ignored."""
        insts = self.instances()
        ref = ref.strip()
        if ref.isdigit():
            n = int(ref)
            return [insts[n - 1].key] if 1 <= n <= len(insts) else []
        low = ref.lower()
        exact = [i.key for i in insts if i.key.lower() == low]
        return exact or [i.key for i in insts if i.id.lower() == low]

    # -- saving ---------------------------------------------------------------------
    def used_tables(self) -> list[str]:
        """Names of supplied tables that the answers refer to."""
        return sorted({self.answers[k] for k in _TABLE_KEYS if self.answers.get(k) in self.tables})

    def to_dict(self) -> dict:
        import irtree
        return {"format": FORMAT, "version": 1, "irtree_version": getattr(irtree, "__version__", "?"),
                "answers": self.answers, "tables": self.used_tables(), "history": self.history}

    def save(self, path: str = ".irtree_session.json") -> str:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1)
        return path

    @classmethod
    def load(cls, path: str = ".irtree_session.json", tables: dict | None = None) -> Form:
        """Restore saved answers; supply the same in-memory tables by name."""
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("format") != FORMAT:
            raise ValueError(f"{path} is not a saved irtree questionnaire.")
        answers = d.get("answers", {})
        saved = set(d.get("tables", []))             # older files list every table supplied
        used = {answers[k] for k in _TABLE_KEYS if answers.get(k) in saved}
        missing = sorted(t for t in used if t not in (tables or {}))
        if missing:
            raise MissingTablesError(missing)
        form = cls(tables=tables, answers=answers)
        form.history = [k for k in d.get("history", []) if k in form.answers]
        return form


# ---------------------------------------------------------------------------
# Rules that need several answers together (beyond the package's own checks)
# ---------------------------------------------------------------------------
def _rules(v: dict, ctx: Ctx) -> list[Problem]:
    out = []
    mode = v.get("Q5.2", "evidence")
    iters, thin = int(v.get("Q5.1", 2000)), int(v.get("Q5.5") or 1)
    if mode == "evidence":
        need = 600 + int(v.get("Q5.2b") or 1000) * thin
        if iters < need:
            out.append(Problem("error", "Q5.1",
                               f"evidence-mode warm-up needs at least {need} iterations "
                               f"(a 600-iteration burn-in floor plus {int(v.get('Q5.2b') or 1000)} kept draws x "
                               f"thinning {thin}); raise the iterations, or use fixed warm-up for a short run."))
    elif iters <= int(v.get("Q5.2a") or 0):
        out.append(Problem("error", "Q5.1", "the iterations must exceed the fixed warm-up length."))

    for k in ctx.declared_kinds():
        if ctx.n_missing(k) and v.get(f"Q1.7[{k}]", "as_given") != "standardize" \
                and f"{k}_missing" not in (v.get("Q3.1") or []):
            out.append(Problem("warning", f"Q1.7[{k}]",
                               f"the {k} covariates have missing values and are not standardized, while the "
                               f"missing-value prior stays N(0, 1), which assumes standardized covariates."))

    sel = v.get("Q3.1") or [] if v.get("Q3.0") is False else []
    if "a.variance" in sel:
        scope_key = "Q3.2.scope[a]" if "a" in sel else "Q3.2.scope[a.variance]"
        scope = v.get(scope_key, "all")
        nodes = range(1, ctx.R + 1) if scope == "all" else [int(scope[4:])]
        bad = [r for r in nodes if ctx.has_slopes(r) and r not in ctx.nodes_with("a.variance")]
        if bad:
            out.append(Problem("error", scope_key,
                               f"node(s) {bad} have one slope for the whole node, so there is no spread "
                               f"of slopes to estimate there; apply the a variance to a node with per-item "
                               f"slopes, or give the a prior a fixed variance."))

    if v.get("Q3.0") is False and "theta" in (v.get("Q3.1") or []):
        scope = v.get("Q3.2.scope[theta]", "all")
        nodes = range(1, ctx.R + 1) if scope == "all" else [int(scope[4:])]
        dims = {ctx.trait_of(r) for r in nodes}
        free = [d for d in dims
                if all(ctx.has_slopes(q) for q in range(1, ctx.R + 1) if ctx.trait_of(q) == d)]
        if free:
            out.append(Problem("warning", "Q3.2.scope[theta]",
                               f"trait(s) {sorted(free)} are measured only by nodes with free slopes; changing "
                               f"the theta variance there removes the identification default (variance 1)."))
    return out
