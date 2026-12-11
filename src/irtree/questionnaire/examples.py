"""
Sample answers, built from the user's own tree and data.

Every question that takes typed input (or whose answer the data can suggest)
gets an example: the tables the user supplied or the CSV files next to the
notebook, the columns of those tables, the response codes found in them, the
node numbers that can really be grouped, the number of items.  Interfaces
show it as ``e.g. <text>    (<note>)``; the text is typed exactly as shown.

Each function takes ``(ctx, idx, options)`` and returns an ``Example`` or
None.  A question gets an example only if it can be built from the user's
data or other answers, or shows a format that is not obvious (a matrix,
groups, lists); an example that would only repeat the listed choices is not
written.  Every example marked literal is
an answer the form accepts; the test ``test_examples_are_accepted`` walks
random paths and checks that.
"""
from __future__ import annotations

import math
import os

from irtree.questionnaire.schema import Example

_DATA_EXT = (".csv", ".tsv", ".tab")
_ID_NAMES = ("person_id", "id", "pid", "person", "subject", "respondent", "student", "participant",
             "child", "case")
_RESPONSE_NAMES = ("response", "resp", "y", "answer", "score", "value", "rating", "category")
_KIND_WORDS = {"X": ("person", "pers", "student", "respondent", "subject", "people", "child"),
               "Q": ("item",),
               "W": ("cell", "person_item", "pi_", "latency", "time")}
_KIND_AVOID = {"X": "item", "Q": "person", "W": None}
_MISSING_GUESSES = (-999, -99, -9, 99, 999)
_MH_MODELS = {"logit-rasch", "logit-2pl", "logit-3pl", "grm-slopes", "logit-grm", "logit-grm-slopes",
              "gpcm", "pcm"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _fmt(xs, n: int = 5) -> str:
    xs = [str(x) for x in xs]
    return ", ".join(xs[:n]) + (f", ... ({len(xs)} in all)" if len(xs) > n else "")


def _num(x) -> str:
    return f"{x:g}"


def _data_files() -> list[str]:
    """CSV/TSV files in the working folder and its data/ folder."""
    out = []
    for folder in ("", "data"):
        try:
            names = sorted(os.listdir(folder or "."))
        except OSError:
            continue
        out += [os.path.join(folder, n) if folder else n for n in names if n.lower().endswith(_DATA_EXT)]
    return out[:30]


def _id_like(col: str) -> bool:
    c = col.lower()
    return c in _ID_NAMES or c.endswith("_id") or c.startswith("id_") or c == "item"


def _pick(candidates: list[str], words) -> str | None:
    low = [c.lower() for c in candidates]
    for w in words:                                  # an exact name first, then a part of one
        if w in low:
            return candidates[low.index(w)]
    for w in words:
        for c, lc in zip(candidates, low, strict=True):
            if w in lc:
                return c
    return None


def _responses_name(ctx) -> str | None:
    """The responses table: the one answered, else the supplied one that looks like it."""
    name = ctx.v("Q1.2.table") or ctx.v("Q1.4.table")
    if name:
        return name
    t = list(ctx.tables)
    if not t:
        return None
    return _pick(t, ("responses", "resp", "data", "long")) or (t[0] if len(t) == 1 else None)


def _looks_long(df) -> bool:
    cols = [str(c) for c in df.columns]
    return _pick(cols, _RESPONSE_NAMES) is not None and any("item" in c.lower() for c in cols)


def _response_codes(ctx):
    """(table name, sorted distinct numeric codes, or the distinct text answers) or None."""
    name = _responses_name(ctx)
    df = ctx.table(name)
    if df is None:
        return None
    long = (ctx.v("Q1.1") == "long_table" or ctx.v("Q1.2.layout") == "long"
            or (ctx.v("Q1.2.layout") in (None, "auto") and _looks_long(df)))

    def codes():
        import numpy as np
        import pandas as pd
        if long:
            col = ctx.v("Q1.2.response_col") or _pick([str(c) for c in df.columns], _RESPONSE_NAMES)
            if col not in df:
                return None
            raw = df[[col]]
        else:
            pid = ctx.v("Q1.2.person_id")
            raw = df[ctx.v("Q1.2.item_columns") or [c for c in df.columns
                                                     if str(c) != pid and not _id_like(str(c))]]
        num = raw.apply(pd.to_numeric, errors="coerce")
        text = raw.to_numpy(dtype=object)[(num.isna() & raw.notna()).to_numpy()]
        if len(text):                                    # text answers: the package needs codes
            labels = list(dict.fromkeys(str(x).strip() for x in text))
            return labels if len(labels) <= 15 else None
        vals = num.to_numpy(dtype=float).ravel()
        vals = np.unique(vals[np.isfinite(vals)])
        if len(vals) == 0 or len(vals) > 15 or np.any(vals != np.round(vals)):
            return None
        return [int(v) for v in vals]
    got = ctx.cached(("ex-codes", name, id(df), long, ctx.v("Q1.2.person_id"),
                      tuple(ctx.v("Q1.2.item_columns") or ()), ctx.v("Q1.2.response_col")), codes)
    return (name, got) if got else None


def _main_run(codes: list[int]) -> list[int]:
    """The consecutive codes from the smallest non-negative one (the categories)."""
    pos = [c for c in codes if c >= 0]
    if not pos:
        return []
    run = [pos[0]]
    for c in pos[1:]:
        if c != run[-1] + 1:
            break
        run.append(c)
    return run


def _rle(values: list[int]) -> str:
    """[2, 2, 3] -> '2*2, 3' (the value*count shorthand)."""
    parts, i = [], 0
    while i < len(values):
        j = i
        while j < len(values) and values[j] == values[i]:
            j += 1
        n = j - i
        parts.append(f"{values[i]}*{n}" if n > 1 else str(values[i]))
        i = j
    return ", ".join(parts)


def _pair_by_trait(ctx, nodes: list[int]) -> list[int]:
    """Two of the nodes, preferring two that share a trait."""
    for r in nodes:
        same = [q for q in nodes if q != r and ctx.trait_of(q) == ctx.trait_of(r)]
        if same:
            return [r, same[0]]
    return nodes[:2]


# ---------------------------------------------------------------------------
# Section 0: the tree
# ---------------------------------------------------------------------------
def _k_from_data(ctx, idx, options):
    got = _response_codes(ctx)
    if got is None:
        return Example("3", "no / perhaps / yes")
    name, codes = got
    if isinstance(codes[0], str):
        return Example(str(len(codes)), f"{name!r} has the text answers {_fmt(codes, 8)}; recode them "
                                        f"to numbers before Section 1")
    run = _main_run(codes)
    if len(run) < 2:
        return None
    other = [c for c in codes if c not in run]
    extra = (f"; {_fmt(other)} {'looks like a missing code' if len(other) == 1 else 'look like missing codes'}"
             if other else "")
    return Example(str(len(run)), f"{name!r} uses the codes {_fmt(run, 8)}{extra}")


# Tree shapes the package accepts, tried in this order for a given K and
# outcomes per node.  A node may sit on one branch only (a chain) or on
# several branches (midpoint-first and crossed trees), so the outcome counts
# alone do not fix K.
def _crossed_rows(outs: list[int]) -> list[list[int]]:
    """Every node on every path; the first node's lowest outcome lists the rest
    in reverse, so the rows run like a rating scale (extreme, ..., extreme)."""
    rest = [[]]
    for m in outs[1:]:
        rest = [r + [o] for r in rest for o in range(m)]
    rows = []
    for o in range(outs[0]):
        rows += [[o] + r for r in (rest[::-1] if o == 0 else rest)]
    return rows


def _designs(K: int, outs: list[int]) -> list[tuple[str, str, list, tuple]]:
    """(name, how it works, mapping rows, node names) of each shape that fits."""
    R, found = len(outs), []
    if sum(m - 1 for m in outs) == K - 1:
        rows = []
        for r, m in enumerate(outs):
            for o in (range(m) if r == R - 1 else range(m - 1)):
                rows.append([outs[q] - 1 for q in range(r)] + [o] + [None] * (R - r - 1))
        names = {2: ("engagement", "accuracy")}.get(R, tuple(f"step{r}" for r in range(1, R + 1)))
        found.append(("a chain", "each node ends the response at its lower outcomes or passes it to "
                                 "the next node", rows, names))
    if R >= 2 and outs[0] == 2 and K == 1 + math.prod(outs[1:]):
        rest = _crossed_rows(outs[1:])
        half = len(rest) // 2
        rows = [[0] + r for r in rest[:half]] + [[1] + [None] * (R - 1)] + [[0] + r for r in rest[half:]]
        names = ("midpoint", "direction", "extremity") if outs == [2, 2, 2] else \
            ("midpoint",) + tuple(f"node{r}" for r in range(2, R + 1))
        found.append(("midpoint first" + (", then direction and extremity" if outs == [2, 2, 2] else ""),
                      "node 1 picks the middle category; the other nodes apply on both sides of it",
                      rows, names))
    if R >= 2 and K == math.prod(outs):
        names = ("direction", "extremity") if R == 2 else tuple(f"node{r}" for r in range(1, R + 1))
        found.append(("crossed" + (": direction, then extremity" if R == 2 else ""),
                      "every node applies on every path (node 2 on both sides of node 1)",
                      _crossed_rows(outs), names))
    return found


def _typed(rows) -> str:
    return "; ".join(" ".join("-" if c is None else str(c) for c in row) for row in rows)


def _laid_out(rows, R: int) -> str:
    head = "            " + "".join(f"node {r:<3}" for r in range(1, R + 1))
    body = [f"category {k:<3}" + "".join(f"{'-' if c is None else c:^8}" for c in row)
            for k, row in enumerate(rows, 1)]
    return "\n".join(line.rstrip() for line in [head] + body)


def _r_from_k(ctx, idx, options):
    K = ctx.v("Q0.3a")
    if not K or K < 2:
        return None
    if K == 2:
        return Example("1", "one binary node")
    options = [(K - 1, "a chain of binary nodes")]
    if (K - 1) & (K - 2) == 0:                             # K - 1 a power of two
        options.append(((K - 1).bit_length(), "midpoint, direction, extremity" if K == 5
                        else "midpoint first, the rest crossed"))
    if K & (K - 1) == 0:                                   # K a power of two
        options.append((K.bit_length() - 1, "direction, then extremity" if K == 4 else "crossed binary nodes"))
    options.sort(key=lambda o: o[0])
    best = options[0]
    others = "; ".join(f"{n}: {what}" for n, what in options[1:])
    return Example(str(best[0]), f"{best[1]}" + (f"; or {others}" if others else ""))


def _outcomes(ctx, idx, options):
    K, R = ctx.v("Q0.3a"), ctx.v("Q0.3b")
    if not K or not R:
        return None
    if _designs(K, [2] * R):
        name = _designs(K, [2] * R)[0][0]
        return Example(", ".join(["2"] * R), f"all binary: {name}")
    last = K - R + 1
    if last >= 2:
        return Example(", ".join(["2"] * (R - 1) + [str(last)]), f"a chain whose last node has {last} outcomes")
    if R == 2 and K % 2 == 0:
        return Example(f"2, {K // 2}", "node 2 crossed with node 1")
    return None


def _matrix(ctx, idx, options):
    K, R = ctx.v("Q0.3a"), ctx.v("Q0.3b")
    if not K or not R:
        return None
    outs = list(ctx.v("Q0.3c") or [2] * R)
    designs = _designs(K, outs)
    if not designs:
        return None
    blocks = [f"{name}\n({how})\n{_laid_out(rows, R)}\ntyped: {_typed(rows)}" for name, how, rows, _ in designs[:2]]
    shapes = f"{len(blocks)} tree shapes fit" if len(blocks) > 1 else "a tree shape that fits"
    return Example(_typed(designs[0][2]), f"{shapes} {K} categories with outcomes {', '.join(map(str, outs))}",
                   display="\n\n".join(blocks))


def _design_names(ctx):
    """Node names of the shape the answered matrix has, if it is one of ours."""
    M, outs = ctx.v("Q0.3d"), ctx.v("Q0.3c") or [2] * (ctx.v("Q0.3b") or 0)
    if not M:
        return None
    for _, _, rows, names in _designs(len(M), list(outs)):
        if rows == M:
            return names
    return None


def _traits(ctx, idx, options):
    R = ctx.v("Q0.3b") or 0
    if R < 2:
        return None
    if R == 2:
        return Example("1, 1", "both nodes measure one trait")
    return Example(", ".join(["1"] + ["2"] * (R - 1)), f"nodes 2-{R} share trait 2")


_NODE_NAMES = {1: ["decision"], 2: ["engagement", "accuracy"], 3: ["midpoint", "direction", "extremity"]}
_CAT_NAMES = {2: ["no", "yes"], 3: ["no", "perhaps", "yes"],
              4: ["strongly disagree", "disagree", "agree", "strongly agree"],
              5: ["strongly disagree", "disagree", "neutral", "agree", "strongly agree"]}


def _node_names(ctx, idx, options):
    s = ctx.plain_spec
    if s is not None and s.node_names:
        return Example(", ".join(s.node_names), "the built-in names; type your own")
    R = ctx.R_planned
    if not R:
        return None
    names = _design_names(ctx) or _NODE_NAMES.get(R, [f"step{r}" for r in range(1, R + 1)])
    return Example(", ".join(names), "one name per node, in node order")


def _category_names(ctx, idx, options):
    s = ctx.plain_spec
    if s is not None and s.category_names:
        return Example(", ".join(s.category_names), "the built-in names; type your own")
    K = ctx.K_planned
    if not K:
        return None
    return Example(", ".join(_CAT_NAMES.get(K, [f"cat{k}" for k in range(1, K + 1)])),
                   "one name per category, in code order")


# ---------------------------------------------------------------------------
# Section 1: the data
# ---------------------------------------------------------------------------
def _table_example(words):
    def ex(ctx, idx, options):
        t = list(ctx.tables)
        if t:
            name = _pick(t, words) or t[0]
            return Example(name, f"a table you supplied; yours: {_fmt(t)}")
        files = _data_files()
        if files:
            name = _pick(files, words) or files[0]
            return Example(name, f"a file in this folder; found: {_fmt(files)}")
        return Example("data/responses.csv", "the path to your CSV or TSV file", literal=False)
    return ex


def _columns_note(name, cols) -> str:
    return f"columns of {name!r}: {_fmt(cols, 6)}"


def _person_id(ctx, idx, options):
    name = _responses_name(ctx)
    cols = ctx.columns(name)
    if not cols:
        return None
    col = _pick(cols, _ID_NAMES) or cols[0]
    return Example(col, _columns_note(name, cols))


def _item_id(ctx, idx, options):
    name = _responses_name(ctx)
    cols = [c for c in ctx.columns(name) if c != ctx.v("Q1.2.person_id")]
    if not cols:
        return None
    col = _pick(cols, ("item_id", "item", "question", "variable")) or cols[0]
    return Example(col, _columns_note(name, ctx.columns(name)))


def _response_col(ctx, idx, options):
    name = _responses_name(ctx)
    taken = {ctx.v("Q1.2.person_id"), ctx.v("Q1.2.item_id")}
    cols = [c for c in ctx.columns(name) if c not in taken]
    if not cols:
        return None
    col = _pick(cols, _RESPONSE_NAMES) or cols[0]
    return Example(col, _columns_note(name, ctx.columns(name)))


def _item_columns(ctx, idx, options):
    name = ctx.v("Q1.2.table")
    pid = ctx.v("Q1.2.person_id")
    items = [c for c in ctx.columns(name) if c != pid]
    if len(items) < 2:
        return None
    some = items[:3] if len(items) > 3 else items[:-1]
    return Example(", ".join(some), f"{len(items)} columns besides {pid!r}; leave empty to use them all")


def _covariate_table(ctx, kind, options):
    resp, avoid = ctx.v("Q1.2.table"), _KIND_AVOID[kind]

    def fits(n):
        return n != resp and not (avoid and avoid in n.lower() and kind != "W")
    t = [n for n in ctx.tables if fits(n)]
    if t:
        name = _pick(t, _KIND_WORDS[kind])
        return Example(name, "a table you supplied; leave empty if none") if name else None
    files = [f for f in _data_files() if fits(f)]
    name = _pick(files, _KIND_WORDS[kind])
    return Example(name, "a file in this folder; leave empty if none") if name else None


def _role_guess(ctx) -> dict:
    """Covariate columns of the long table by what they are constant within."""
    name = ctx.v("Q1.4.table")
    df = ctx.table(name)
    pid, iid = ctx.v("Q1.2.person_id", "person_id"), ctx.v("Q1.2.item_id", "item_id")
    if df is None or pid not in df or iid not in df:
        return {}

    def guess():
        out = {"X": [], "Q": [], "W": []}
        for c in ctx.covariate_candidates():
            if c not in df:
                continue
            by_p = df.groupby(pid)[c].nunique(dropna=True).max() <= 1
            by_i = df.groupby(iid)[c].nunique(dropna=True).max() <= 1
            if by_p and by_i:
                continue                                   # constant: no role
            out["X" if by_p else "Q" if by_i else "W"].append(c)
        return out
    return ctx.cached(("ex-roles", name, id(df), pid, iid), guess)


_ROLE_NOTES = {"X": "constant within each person", "Q": "constant within each item",
               "W": "varying across both persons and items"}


def _roles(ctx, kind, options):
    guess = _role_guess(ctx)
    if not guess:
        return None
    cols, name = guess.get(kind) or [], ctx.v("Q1.4.table")
    if not cols:
        return Example("none", f"no column of {name!r} is {_ROLE_NOTES[kind]}")
    return Example(", ".join(cols), f"{_ROLE_NOTES[kind]} in {name!r}")


def _categories_start(ctx, idx, options):
    got = _response_codes(ctx)
    if got is None:
        return None
    name, codes = got
    if isinstance(codes[0], str):
        return Example("1", f"{name!r} holds text ({_fmt(codes, 4)}): recode it to 1..K (or 0..K-1) "
                            f"first, e.g. df[col].map({{{codes[0]!r}: 1, ...}})")
    run = _main_run(codes)
    if not run or run[0] not in (0, 1):
        return None
    return Example(str(run[0]), f"the categories in {name!r} run from {run[0]} to {run[-1]}")


def _missing_responses(ctx, idx, options):
    got = _response_codes(ctx)
    K, cs = ctx.K_planned, ctx.v("Q1.2.categories_start")
    if got is None or not K or cs is None:
        return Example("99, -9", "your own codes for a skipped or invalid answer", literal=False)
    name, codes = got
    if isinstance(codes[0], str):
        return None
    other = [c for c in codes if not cs <= c < cs + K]
    if other:
        return Example(", ".join(map(str, other)), f"codes in {name!r} outside the categories {cs}..{cs + K - 1}")
    return Example("none", f"every code in {name!r} is a category ({cs}..{cs + K - 1})")


def _missing_covariates(ctx, idx, options):
    import numpy as np
    found = set()
    for kind in "XQW":
        got = ctx.covariate_matrix(kind)
        if got is not None:
            arr = got[1]
            found |= {c for c in _MISSING_GUESSES if np.any(arr == c)}
    if found:
        return Example(", ".join(map(str, sorted(found))), "found in your covariates; keep only real missing codes")
    if any(ctx.covariate_matrix(k) is not None for k in "XQW"):
        return Example("none", "no 99, 999, -9, -99 or -999 in your covariates")
    return None


def _source_columns(ctx, kind) -> tuple[list[str], object]:
    """The raw columns declared for a covariate kind, and their table."""
    if ctx.v("Q1.1") == "long_table":
        return list(ctx.v(f"Q1.4.roles[{kind}]") or []), ctx.table(ctx.v("Q1.4.table"))
    name = ctx.v(f"Q1.3[{kind}]")
    df = ctx.table(name)
    if df is None:
        return [], None
    skip = {ctx.v("Q1.2.person_id", "person_id"), ctx.v("Q1.2.item_id", "item_id")}
    return [str(c) for c in df.columns if str(c) not in skip and not _id_like(str(c))], df


def _formula(ctx, kind, options):
    cols, df = _source_columns(ctx, kind)
    cols = [c for c in cols if c.isidentifier()]
    if not cols or df is None:
        return None
    import pandas as pd

    def categorical(c):
        s = df[c]
        return not pd.api.types.is_numeric_dtype(s) or 3 <= s.nunique(dropna=True) <= 5
    terms = [f"C({c})" if categorical(c) else c for c in cols[:2]]
    note = "C() treats a column as categorical" if any(t.startswith("C(") for t in terms) else \
        "a * b would add their interaction"
    return Example(" + ".join(terms), f"{note}; columns: {_fmt(cols)}")


def _center_columns(ctx, kind, options):
    got = ctx.covariate_matrix(kind)
    if got is None or len(options) < 2:
        return None
    import numpy as np
    names, arr = got
    keys = {str(o.key) for o in options}
    cont = [n for j, n in enumerate(names) if n in keys
            and len(np.unique(arr[:, j][np.isfinite(arr[:, j])])) > 2]
    if cont and len(cont) < len(names):
        binary = [n for n in names if n not in cont]
        return Example(", ".join(cont), f"the continuous ones; {_fmt(binary, 3)} take two values only")
    return Example(str(options[0].key), f"only this one; leave empty for all {len(options)}")


# ---------------------------------------------------------------------------
# Section 2 and 4: node models, sharing
# ---------------------------------------------------------------------------
def _counts(ctx, r, options):
    d = ctx.data
    n, m = ctx.n_items, ctx.outcomes(r)
    if d is None or n < 2:
        return None
    import numpy as np
    order = f"items in order: {_fmt(d.item_ids or [], 4)}" if d.item_ids else f"{n} items in order"
    y, t = np.asarray(d.Y_star[r - 1]), np.asarray(d.T[r - 1], dtype=bool)
    seen = []
    for i in range(n):
        col = y[t[:, i], i]
        seen.append(len(np.unique(col[np.isfinite(col)])))
    guess = [m if s > 2 else 2 for s in seen]
    if 2 in guess and m in guess:
        return Example(_rle(guess), f"items with only two outcomes observed at this node are binary; {order}")
    half = n // 2
    return Example(_rle([2] * half + [m] * (n - half)), f"value*count; {order}")


def _share_b(ctx, idx, options):
    buckets: dict = {}
    for r in range(1, ctx.R + 1):
        buckets.setdefault((ctx.outcomes(r), tuple(ctx.counts(r) or ())), []).append(r)
    groups = [g for g in buckets.values() if len(g) >= 2]
    if not groups:
        return Example("none", "no two nodes have the same outcomes, so none can share b")
    g = _pair_by_trait(ctx, groups[0])
    same = ctx.trait_of(g[0]) == ctx.trait_of(g[1])
    return Example(" ".join(map(str, g)), f"nodes {g[0]} and {g[1]} have the same outcomes"
                   + (" and share a trait" if same else "") + "; separate groups with ';'")


def _share_a(ctx, idx, options):
    nodes = ctx.per_item_slope_nodes()
    if len(nodes) < 2:
        return None
    g = _pair_by_trait(ctx, nodes)
    return Example(" ".join(map(str, g)), f"nodes with per-item slopes: {_fmt(nodes)}")


def _share_c(ctx, idx, options):
    nodes = [r for r in range(1, ctx.R + 1) if ctx.model(r) == "3pl"]
    if len(nodes) < 2:
        return None
    return Example(" ".join(map(str, nodes[:2])), f"probit 3PL nodes: {_fmt(nodes)}")


def _share_gamma(ctx, idx, options):
    buckets: dict = {}
    for r in range(1, ctx.R + 1):
        cols = tuple(ctx.node_cov(r, "W"))
        if cols:
            buckets.setdefault(cols, []).append(r)
    groups = [g for g in buckets.values() if len(g) >= 2]
    if not groups:
        return Example("none", "no two nodes declare the same person x item columns")
    return Example(" ".join(map(str, groups[0][:2])), "they declare the same person x item columns")


# ---------------------------------------------------------------------------
# Section 3: priors and correlations
# ---------------------------------------------------------------------------
def _prior_mean(ctx, p, options):
    if p == "a":
        if ctx.v("Q3.2.family[a]") == "lognormal":
            return Example("0", "on the log scale: a median slope of exp(0) = 1")
        return Example("1", "slopes near 1")
    if p in ("X_missing", "Q_missing", "W_missing"):
        return Example("0", "the covariate's own scale; 0 if you centered it")
    return Example("0", "the middle of the probit scale")


_FIXED_VALUE = {"theta": ("1", "variance 1 fixes the trait scale"),
                "a": ("0.25", "SD 0.5 around the prior mean"),
                "beta": ("1", "SD 1 per unit of the covariate"),
                "kappa": ("1", "SD 1 per unit of the covariate"),
                "gamma": ("1", "SD 1 per unit of the covariate")}


def _fixed_value(ctx, p, options):
    text, note = _FIXED_VALUE.get(p, ("4", "SD 2 on the probit scale: weakly informative"))
    if p.endswith("_missing"):
        text, note = "1", "SD 1 around the prior mean of the missing values"
    return Example(text, note)


def _ig_alpha(ctx, p, options):
    return Example("2", "with beta = 1 the prior mean of the variance, beta / (alpha - 1), is 1")


def _ig_beta(ctx, p, options):
    a = ctx.v(f"Q3.2.alpha[{p}]")
    if a is None:
        return None
    if a > 1:
        return Example(_num(a - 1), f"with alpha = {_num(a)} the prior mean beta / (alpha - 1) is 1")
    return Example("1", f"alpha = {_num(a)} has no prior mean; the mode beta / (alpha + 1) is "
                        f"{_num(1 / (a + 1))}")


def _hn_scale(ctx, p, options):
    return Example("1", "on the SD: about 68% of the prior below 1")


def _c_alpha(ctx, idx, options):
    return Example("5", "with beta = 15 the prior mean guessing is 0.25, as for four answer options")


def _c_beta(ctx, idx, options):
    a = ctx.v("Q3.2.c_alpha")
    if a is None:
        return None
    return Example(_num(3 * a), f"prior mean alpha / (alpha + beta) = 0.25 for four options; "
                                f"{_num(4 * a)} gives 0.2 for five")


def _corr_blocks(ctx, fam, options):
    if fam == "theta":
        if ctx.D < 2:
            return None
        if ctx.D == 2:
            return Example("1 2", "traits 1 and 2; leaving it empty means the same")
        return Example("1 2", f"traits 1 and 2 only; empty = all {ctx.D} traits in one block")
    members = ctx.binary_nodes() if fam == "b" else ctx.per_item_slope_nodes()
    share = ctx.share_groups("Q4.1" if fam == "b" else "Q4.2")
    units, seen = [], set()
    for r in members:
        g = next((tuple(g) for g in share if r in g), (r,))
        if g not in seen:
            seen.add(g)
            units.append(r)
    if len(units) < 2:
        return None
    note = "one node per sharing group" if share else f"eligible nodes: {_fmt(members)}"
    return Example(" ".join(map(str, units[:2])), note + "; separate blocks with ';'")


def _eta(ctx, fam, options):
    return Example("2", "above 1 pulls the correlations toward 0")


def _rho(ctx, fam, options):
    return Example("0.3", "a moderate positive correlation")


# ---------------------------------------------------------------------------
# Section 5 and 6: run settings, outputs
# ---------------------------------------------------------------------------
def _mh_nodes(ctx) -> bool:
    """A node whose item parameters are moved by MH (a probit GRM's Cowles step is not an MH block)."""
    return any(ctx.model(r) in _MH_MODELS for r in range(1, ctx.R + 1))


def _uses_mh(ctx) -> bool:
    """Any MH block at all: MH nodes, an estimated correlation, or an MH-updated variance or slope."""
    if _mh_nodes(ctx):
        return True
    correlated = ctx.v("Q3.3")
    if correlated is None:
        correlated = ctx.D >= 2                          # the default: LKJ(1) on the traits
    if correlated:
        fams = ctx.v("Q3.3a") or (["theta"] if ctx.D >= 2 else [])
        if any((ctx.v(f"Q3.3c.prior[{f}]") or "lkj") in ("lkj", "normal2", "beta2") for f in fams):
            return True
    sel = ctx.v("Q3.1") or []
    return ("a.variance" in sel or ctx.v("Q3.2.family[a]") == "lognormal"
            or any(ctx.v(f"Q3.2.variance[{p}]") == "halfnormal" for p in sel))


def _iters(ctx, idx, options):
    if _mh_nodes(ctx):
        return Example("4000", "logit, GPCM or GRM-with-slopes nodes are updated by MH and mix more slowly")
    return Example("2000", "a 600-iteration burn-in plus 1000 kept draws needs at least 1600")


def _n_warmup(ctx, idx, options):
    iters = ctx.v("Q5.1") or 2000
    if ctx.v("Q5.2") == "fixed":
        n = max(1, min(500, iters // 4))
        return Example(str(n), f"adapt for {n} of the {iters} iterations, keep the rest")
    if not _uses_mh(ctx):
        return Example("0", "no MH step in this model: 0 gives the 600-iteration burn-in")
    return Example(str(max(1, iters // 2)), f"cap the MH warm-up at half of the {iters} iterations; 0 = automatic")


def _min_keep(ctx, idx, options):
    iters = ctx.v("Q5.1") or 2000
    room = iters - 600
    if room < 1:
        return None
    keep = min(2000, room) if _mh_nodes(ctx) else min(1000, room)
    return Example(str(keep), f"{iters} iterations leave room for {room} kept draws after the burn-in")


def _thin(ctx, idx, options):
    iters = ctx.v("Q5.1") or 2000
    if ctx.v("Q5.2") == "fixed":
        warm = ctx.v("Q5.2a") or 0
        return Example("2", f"keeps {max(0, iters - warm) // 2} of the {iters - warm} draws after warm-up")
    keep = ctx.v("Q5.2b") or 1000
    t = (iters - 600) // keep
    if t >= 2:
        return Example(str(t), f"the most {iters} iterations allow: 600 + {keep} x {t} <= {iters}")
    return Example("1", f"{iters} iterations leave no room to thin: 600 + {keep} x 2 > {iters}")


EXAMPLES = {
    "Q0.3a": _k_from_data, "Q0.3b": _r_from_k, "Q0.3c": _outcomes, "Q0.3d": _matrix,
    "Q0.3e": _traits, "Q0.4a.nodes": _node_names, "Q0.4a.categories": _category_names,
    "Q1.2.table": _table_example(("responses", "resp", "data")), "Q1.2.person_id": _person_id,
    "Q1.2.item_id": _item_id, "Q1.2.response_col": _response_col, "Q1.2.item_columns": _item_columns,
    "Q1.3": _covariate_table, "Q1.4.table": _table_example(("long", "data", "responses")),
    "Q1.4.roles": _roles, "Q1.2.categories_start": _categories_start,
    "Q1.5.responses": _missing_responses, "Q1.5.covariates": _missing_covariates,
    "Q1.6": _formula, "Q1.7.columns": _center_columns,
    "Q2.2b.counts": _counts, "Q4.1": _share_b, "Q4.2": _share_a, "Q4.3": _share_c,
    "Q4.4": _share_gamma, "Q3.2.mean": _prior_mean, "Q3.2.value": _fixed_value,
    "Q3.2.alpha": _ig_alpha, "Q3.2.beta": _ig_beta, "Q3.2.scale": _hn_scale,
    "Q3.2.c_alpha": _c_alpha, "Q3.2.c_beta": _c_beta,
    "Q3.3b": _corr_blocks, "Q3.3c.eta": _eta, "Q3.3c.rho": _rho,
    "Q5.1": _iters, "Q5.2a": _n_warmup, "Q5.2b": _min_keep, "Q5.5": _thin,
}
