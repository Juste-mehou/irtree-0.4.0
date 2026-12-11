"""
Building blocks of the questionnaire: questions, options and answer kinds.

A ``Question`` is a template.  Questions asked once per node, per covariate
kind, per selected prior parameter or per correlation family carry a ``per``
label and an ``indices`` function; each index gives one *instance* whose key
is ``"<id>[<index>]"`` (e.g. ``"Q2.1[2]"``, ``"Q1.7[X]"``).  Every instance
holds exactly one value, so compound questions of ``docs/questionnaire.md``
(e.g. Q1.2, Q3.2) are split into sub-questions with dotted ids
(``"Q1.2.table"``, ``"Q3.2.mean[b]"``).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any


class _Required:
    """Sentinel: the question has no default and must be answered."""

    def __repr__(self) -> str:   # pragma: no cover - display only
        return "REQUIRED"


REQUIRED = _Required()

#: Answer kinds and the Python value each holds.
KINDS = {
    "single": "one option key",
    "multi": "list of option keys",
    "bool": "True / False",
    "int": "integer",
    "number": "number",
    "text": "text",
    "text_list": "list of texts",
    "int_list": "list of integers",
    "number_list": "list of numbers",
    "matrix": "rows of integers or None",
    "groups": "list of groups of integers",
    "table": "file path or the name of a table you supplied",
}


@dataclass(frozen=True)
class Option:
    """One choice of a single/multi question: a stable key and a label."""

    key: Any
    label: str


class AnswerError(ValueError):
    """An answer that the question does not accept; the message says why."""


@dataclass(frozen=True)
class Example:
    """A sample answer built from the user's own tree and data.

    ``text`` is typed as is; ``note`` says where it comes from; ``display``
    is an optional multi-line rendering (a mapping matrix laid out as a
    table).  ``literal`` is False for an illustration that may not apply as
    typed (a file name when no file was found); every literal example is an
    answer the form accepts.  Where an example is shown is up to each
    interface (the text wizard: under the question if it fits on one line,
    otherwise on ``?``).
    """

    text: str
    note: str = ""
    literal: bool = True
    display: str = ""

    def __str__(self) -> str:
        return f"{self.text}    ({self.note})" if self.note else self.text

    @property
    def one_line(self) -> bool:
        return not self.display and "\n" not in str(self)


@dataclass(frozen=True)
class Question:
    """A question template (see module docstring)."""

    id: str
    section: int
    prompt: str
    kind: str
    description: str = ""
    maps_to: str = ""
    per: str | None = None                      # "node" | "kind" | "param" | "family"
    indices: Callable | None = None             # ctx -> list of indices
    options: Any = None                         # list[Option] | (ctx, idx) -> list[Option]
    default: Any = REQUIRED                     # value | (ctx, idx) -> value
    asked: Callable = lambda ctx, idx: True     # reachability rule
    check: Callable | None = None               # (value, ctx, idx) -> None, raises AnswerError
    lo: float | None = None                     # bounds for int / number / list entries
    hi: float | None = None
    length: Callable | None = None              # (ctx, idx) -> required list length
    optional: bool = False                      # None / empty accepted
    tree_dependent: bool = False                # cleared when the tree changes
    group: str | None = None                    # consecutive questions of a group are asked
                                                # index by index (all of node 1, then node 2)
    example: Any = None                         # Example | (ctx, idx, options) -> Example | None

    def example_for(self, ctx, idx, options) -> Example | None:
        ex = self.example
        try:
            got = ex(ctx, idx, options) if callable(ex) else ex
        except Exception:                       # an example must never break the form
            return None
        return Example(got) if isinstance(got, str) else got

    def key(self, idx) -> str:
        return self.id if idx is None else f"{self.id}[{idx}]"

    def options_for(self, ctx, idx) -> list[Option]:
        if self.options is None:
            return []
        return list(self.options(ctx, idx)) if callable(self.options) else list(self.options)

    def default_for(self, ctx, idx):
        d = self.default
        return d(ctx, idx) if callable(d) and not isinstance(d, _Required) else d


@dataclass
class Instance:
    """A question as asked now: the template, its index and the context."""

    question: Question
    index: Any
    key: str
    prompt: str
    options: list
    default: Any
    value: Any = None
    answered: bool = False
    example_source: Callable | None = field(default=None, repr=False, compare=False)

    @cached_property
    def example(self) -> Example | None:
        """A sample answer for this question, built on first use (or None)."""
        return self.example_source() if self.example_source is not None else None

    @property
    def id(self) -> str:
        return self.question.id

    @property
    def kind(self) -> str:
        return self.question.kind

    @property
    def section(self) -> int:
        return self.question.section

    @property
    def required(self) -> bool:
        return self.default is REQUIRED

    @property
    def description(self) -> str:
        return self.question.description

    @property
    def maps_to(self) -> str:
        return self.question.maps_to

    @property
    def missing(self) -> bool:
        """Required and not answered."""
        return self.required and not self.answered


@dataclass(frozen=True)
class Problem:
    """A check result shown at review: an error blocks, a warning informs."""

    level: str          # "error" | "warning"
    key: str | None     # the question to go back to, if any
    message: str
