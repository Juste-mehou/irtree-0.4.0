"""
Turn typed text into an answer value for a question.

Shared by every text-based interface (the text prompts, an AI interviewer), so
the same words mean the same answer everywhere.  ``Form.answer`` then checks
the value.
"""
from __future__ import annotations

import re

from irtree.questionnaire.schema import AnswerError, Instance

_NONE = {"none", "no", "-", "—", "na", "n/a", "empty"}
_YES = {"y", "yes", "true", "1", "oui"}
_NO = {"n", "no", "false", "0", "non"}
_SPLIT = re.compile(r"[,\s]+")


def _tokens(text: str) -> list[str]:
    return [t for t in _SPLIT.split(text.strip()) if t]


def _repeat(tokens: list[str]) -> list[str]:
    """Expand ``value*count`` shorthand: ``2*3`` is ``2, 2, 2``."""
    out = []
    for t in tokens:
        if "*" in t:
            v, _, n = t.partition("*")
            if not n.isdigit():
                raise AnswerError(f"{t!r}: write value*count, e.g. 2*12.")
            out += [v] * int(n)
        else:
            out.append(t)
    return out


def _option(inst: Instance, token: str):
    t = token.strip()
    for o in inst.options:                       # an option key first (e.g. "2pl", or 0 / 1)
        if t.lower() == str(o.key).lower():
            return o.key
    if t.isdigit() and 1 <= int(t) <= len(inst.options):   # then its number in the list
        return inst.options[int(t) - 1].key
    starts = [o.key for o in inst.options if o.label.lower().startswith(t.lower())]  # a unique label start
    if len(starts) == 1:
        return starts[0]
    raise AnswerError(f"{token!r} is not one of the choices; type its number.")


def _number(t: str) -> float:
    try:
        return float(t)
    except ValueError:
        raise AnswerError(f"{t!r} is not a number.") from None


def _int(t: str) -> int:
    x = _number(t)
    if x != int(x):
        raise AnswerError(f"{t!r} is not a whole number.")
    return int(x)


def parse_text(inst: Instance, text: str):
    """The value meant by ``text`` for this question (not yet validated)."""
    s = text.strip()
    kind = inst.kind
    if kind == "single":
        return _option(inst, s)
    if kind == "multi":
        if s.lower() in _NONE:
            return []
        return [_option(inst, t) for t in _tokens(s)]
    if kind == "bool":
        if s.lower() in _YES:
            return True
        if s.lower() in _NO:
            return False
        raise AnswerError("answer yes or no.")
    if kind == "int":
        return _int(s)
    if kind == "number":
        return _number(s)
    if kind in ("text", "table"):
        return None if s.lower() in ("none", "-") else s
    if kind == "text_list":
        if s.lower() in _NONE:
            return []
        return [t.strip() for t in s.split(",") if t.strip()]
    if kind == "int_list":
        return [] if s.lower() in _NONE else [_int(t) for t in _repeat(_tokens(s))]
    if kind == "number_list":
        return [] if s.lower() in _NONE else [_number(t) for t in _repeat(_tokens(s))]
    if kind == "matrix":
        rows = [r for r in re.split(r"[;\n]", s) if r.strip()]
        return [[None if c.lower() in _NONE else _int(c) for c in _tokens(r)] for r in rows]
    if kind == "groups":
        if s.lower() in _NONE:
            return []
        return [[_int(t) for t in _tokens(g)] for g in s.split(";") if g.strip()]
    raise AnswerError(f"cannot read an answer of kind {kind}")


def show_value(inst: Instance, value) -> str:
    """A value written the way it would be typed."""
    if value is None:
        return "none"
    k = inst.kind
    if k == "single":
        return next((o.label for o in inst.options if o.key == value), str(value))
    if k == "multi":
        labels = {o.key: o.label for o in inst.options}
        return ", ".join(labels.get(x, str(x)) for x in value) or "none"
    if k == "bool":
        return "yes" if value else "no"
    if k == "matrix":
        return "; ".join(" ".join("-" if c is None else str(c) for c in row) for row in value)
    if k == "groups":
        return "; ".join(" ".join(str(x) for x in g) for g in value) or "none"
    if k in ("text_list", "int_list", "number_list"):
        return ", ".join(f"{x:g}" if isinstance(x, float) else str(x) for x in value) or "none"
    if k == "number":
        return f"{value:g}"
    return str(value)
