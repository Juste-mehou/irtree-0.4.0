"""
Compile questionnaire answers into an ``irtree`` program.

The program uses the ``IRTree`` model object (``irtree.model``), one block per
section, each line tagged with the question ids it comes from.  The objects
are built by *running that same program* (``build``), so the code a user
reviews and the objects the wizard returns cannot differ.

Every function here reads the effective values ``v`` (answers, or defaults for
questions not answered) produced by ``Form`` for the questions asked.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

from irtree.questionnaire.questions import (
    MISSING_PARAMS,
    MODELS,
    POLY_MODELS,
    PRIOR_PARAMS,
    TOPOLOGIES,
)
from irtree.questionnaire.schema import AnswerError

PROGRAM_FILE = "<irtree-questionnaire>"
_TAG = re.compile(r"#\s*(Q[0-9][0-9A-Za-z.\[\]_,\- ]*)$")


# ---------------------------------------------------------------------------
# Literals
# ---------------------------------------------------------------------------
def lit(x) -> str:
    """A Python literal for a JSON-like value (double-quoted strings)."""
    if x is None:
        return "None"
    if isinstance(x, bool):
        return "True" if x else "False"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if math.isfinite(x) and x == int(x) and abs(x) < 1e15:
            return f"{x:.1f}"
        return repr(x)
    if isinstance(x, str):
        return json.dumps(x)
    if isinstance(x, tuple):
        inner = ", ".join(lit(e) for e in x)
        return f"({inner},)" if len(x) == 1 else f"({inner})"
    if isinstance(x, (list,)):
        return "[" + ", ".join(lit(e) for e in x) + "]"
    if isinstance(x, dict):
        return "{" + ", ".join(f"{lit(k)}: {lit(val)}" for k, val in x.items()) + "}"
    raise TypeError(f"cannot write {type(x).__name__} as a literal")


def _num(x) -> str:
    """Numbers as written by a person: integral codes as ints."""
    return str(int(x)) if float(x) == int(x) else repr(float(x))


def _codes(xs) -> str:
    return "(" + ", ".join(_num(x) for x in xs) + ("," if len(xs) == 1 else "") + ")"


@dataclass
class Program:
    """Lines of the compiled program, grouped by section, plus imports."""

    imports: set = field(default_factory=lambda: {"IRTree"})
    blocks: list = field(default_factory=list)       # [(section, title, [lines])]

    def add(self, section: int, title: str, lines: list[str]) -> None:
        if lines:
            self.blocks.append((section, title, lines))

    def text(self, upto_section: int | None = None) -> str:
        names = ", ".join(sorted(self.imports, key=lambda n: (n != "IRTree", n != "node", n)))
        out = ["import irtree", f"from irtree import {names}", ""]
        for section, title, lines in self.blocks:
            if upto_section is not None and section in (5, 6) and upto_section < section:
                continue
            out.append(f"# {title}")
            out.extend(lines)
            out.append("")
        return "\n".join(out).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Section 0: the tree
# ---------------------------------------------------------------------------
def _matrix_rows(mapping) -> list:
    rows = []
    for row in mapping:
        rows.append([None if (isinstance(c, float) and math.isnan(c)) or c is None else int(c) for c in row])
    return rows


def tree_lines(v, ctx) -> list[str] | None:
    """Lines that build ``model = IRTree(tree=...)``, or None if incomplete."""
    how = v.get("Q0.1")
    if how == "builtin":
        topo = v.get("Q0.2")
        if topo is None:
            return None
        factory = TOPOLOGIES[topo][1]
        labels = v.get("Q0.2a", "application")
        if labels == "application":
            return [f"model = IRTree(tree={factory})  # Q0.2"]
        plain = ctx.plain_spec
        mapping = _matrix_rows(plain.mapping.tolist())
        n2l = None if plain.node_to_latent is None else tuple(d + 1 for d in plain.node_to_latent)
        if labels == "custom":
            nodes, cats = v.get("Q0.4a.nodes"), v.get("Q0.4a.categories")
            if nodes is None or cats is None:
                return None
            names = (tuple(nodes), tuple(cats))
        else:
            names = (None, None)
        comment = f"{factory.replace('irtree.', '')} with {'your' if labels == 'custom' else 'generic'} labels"
        return _spec_lines(mapping, n2l, names, f"# Q0.2, Q0.2a: {comment}")
    if how == "custom":
        M, outs = v.get("Q0.3d"), v.get("Q0.3c")
        if M is None or outs is None:
            return None
        R = len(M[0])
        n2l = v.get("Q0.3e")
        n2l = None if n2l is None or list(n2l) == list(range(1, R + 1)) else tuple(n2l)
        names = (None, None)
        if v.get("Q0.4") is True:
            nodes, cats = v.get("Q0.4a.nodes"), v.get("Q0.4a.categories")
            if nodes is None or cats is None:
                return None
            names = (tuple(nodes), tuple(cats))
        return _spec_lines(M, n2l, names, "# Q0.3a-Q0.4a: custom tree")
    return None


def _spec_lines(mapping, n2l, names, comment) -> list[str]:
    lines = [f"tree = irtree.IRTreeSpec(  {comment}",
             f"    mapping={lit(mapping)},"]
    if n2l is not None:
        lines.append(f"    node_to_latent={lit(n2l)},")
    if names[0] is not None:
        lines.append(f"    node_names={lit(names[0])},")
        lines.append(f"    category_names={lit(names[1])},")
    lines += [")", "model = IRTree(tree=tree)"]
    return lines


# ---------------------------------------------------------------------------
# Section 1: the data
# ---------------------------------------------------------------------------
def table_expr(value, tables) -> str:
    """A supplied table is referenced by its name; anything else is a path."""
    return value if value in tables else lit(value)


def data_lines(v, ctx, tables, scaling: bool = True) -> list[str] | None:
    """Lines of ``model.data(...)``, or None if Section 1 is incomplete."""
    start = v.get("Q1.2.categories_start")
    if start is None:
        return None
    long_mode = v.get("Q1.0") is True and v.get("Q1.1") == "long_table"
    table = v.get("Q1.4.table") if long_mode else v.get("Q1.2.table")
    if table is None:
        return None
    args = [f"    {table_expr(table, tables)},", f"    categories_start={start},  # Q1.2"]
    if not long_mode:
        if v.get("Q1.2.layout", "auto") != "auto":
            args.append(f"    responses_layout={lit(v['Q1.2.layout'])},")
        if v.get("Q1.2.item_columns"):
            args.append(f"    item_columns={lit(list(v['Q1.2.item_columns']))},")
    for key, arg, default in (("Q1.2.person_id", "person_id", "person_id"),
                              ("Q1.2.item_id", "item_id", "item_id"),
                              ("Q1.2.response_col", "response_col", "response")):
        if v.get(key) not in (None, default):
            args.append(f"    {arg}={lit(v[key])},")
    if v.get("Q1.0") is True:
        if long_mode:
            roles = {k: list(v.get(f"Q1.4.roles[{k}]") or []) for k in "XQW"}
            roles = {k: cols for k, cols in roles.items() if cols}
            args.append(f"    roles={lit(roles)},  # Q1.4")
        else:
            for k, arg in (("X", "person_covariates"), ("Q", "item_covariates"), ("W", "cell_covariates")):
                t = v.get(f"Q1.3[{k}]")
                if t:
                    args.append(f"    {arg}={table_expr(t, tables)},  # Q1.3")
        formulas = {k: v[f"Q1.6[{k}]"] for k in ctx.declared_kinds() if v.get(f"Q1.6[{k}]")}
        if formulas:
            args.append(f"    formulas={lit(formulas)},  # Q1.6")
    miss = v.get("Q1.5.responses")
    if miss is not None and list(miss) != [99]:
        args.append(f"    missing_codes={_codes(miss)},  # Q1.5")
    cmiss = v.get("Q1.5.covariates")
    if v.get("Q1.0") is True and cmiss is not None and list(cmiss) != [99]:
        args.append(f"    covariate_missing_codes={_codes(cmiss)},  # Q1.5")
    if scaling and v.get("Q1.0") is True:
        center, scale = {}, {}
        for k in ctx.declared_kinds():
            mode = v.get(f"Q1.7[{k}]", "as_given")
            cols = list(v.get(f"Q1.7.columns[{k}]") or []) or True
            if mode in ("center", "standardize"):
                center[k] = cols
            if mode in ("scale", "standardize"):
                scale[k] = cols
        if center:
            args.append(f"    center={lit(center)},  # Q1.7")
        if scale:
            args.append(f"    scale={lit(scale)},  # Q1.7")
    return ["model.data("] + args + [")"]


# ---------------------------------------------------------------------------
# Section 2: node models
# ---------------------------------------------------------------------------
def node_lines(v, ctx, prog: Program) -> list[str] | None:
    lines = ["model.nodes(["]
    for r in range(1, ctx.R + 1):
        key = ctx.model(r)
        if key is None:
            return None
        _, kind, extra, _ = MODELS[key]
        kw = [f"{k}={lit(val)}" for k, val in extra.items()]
        if key in POLY_MODELS:
            counts = ctx.counts(r)
            kw.append(f"pseudo_item_outcomes={lit(list(counts))}" if counts else f"n_outcomes={ctx.outcomes(r)}")
        if ctx.slope_mode(r) == "common":
            kw.append("common_discrimination=True")
        for k, arg in (("X", "person_cov"), ("Q", "item_cov"), ("W", "pi_cov")):
            cols = ctx.node_cov(r, k)
            if cols:
                kw.append(f"{arg}={lit(list(cols))}")
        call = ", ".join([lit(kind)] + kw)
        lines.append(f"    node({call}),  # Q2.1-Q2.3a: {ctx.node_label(r)}")
    prog.imports.add("node")
    return lines + ["])"]


# ---------------------------------------------------------------------------
# Section 4: sharing
# ---------------------------------------------------------------------------
def share_lines(v) -> list[str]:
    lines = []
    for qid, arg in (("Q4.1", "b"), ("Q4.2", "a"), ("Q4.3", "c"), ("Q4.4", "gamma")):
        for g in v.get(qid) or []:
            lines.append(f"model.share({arg}={lit(list(g))})  # {qid}")
    return lines


# ---------------------------------------------------------------------------
# Section 3: priors and correlations
# ---------------------------------------------------------------------------
def _variance_expr(v, p, prog: Program) -> str | None:
    mode = v.get(f"Q3.2.variance[{p}]")
    if mode == "invgamma":
        prog.imports.add("InvGammaPrior")
        return f"InvGammaPrior(alpha={lit(float(v[f'Q3.2.alpha[{p}]']))}, beta={lit(float(v[f'Q3.2.beta[{p}]']))})"
    if mode == "halfnormal":
        prog.imports.add("HalfNormalPrior")
        return f"HalfNormalPrior(scale={lit(float(v[f'Q3.2.scale[{p}]']))})"
    return None


def _node_arg(v, p) -> str:
    scope = v.get(f"Q3.2.scope[{p}]", "all")
    return "" if scope in (None, "all") else f", node={int(scope[4:])}"


def prior_lines(v, ctx, prog: Program) -> list[str]:
    lines = []
    sel = list(v.get("Q3.1") or []) if v.get("Q3.0") is False else []
    for p in sel:
        if p in ("a", "a.variance"):
            continue
        key = PRIOR_PARAMS[p][1]
        if p == "theta":
            var = _variance_expr(v, p, prog) or lit(float(v[f"Q3.2.value[{p}]"]))
            prog.imports.add("NormalPrior")
            spec = f"NormalPrior(mean=0.0, variance={var})"
        elif p == "c":
            prog.imports.add("BetaPrior")
            spec = f"BetaPrior(alpha={lit(float(v['Q3.2.c_alpha']))}, beta={lit(float(v['Q3.2.c_beta']))})"
        elif p in MISSING_PARAMS:
            prog.imports.add("NormalPrior")
            spec = (f"NormalPrior(mean={lit(float(v[f'Q3.2.mean[{p}]']))}, "
                    f"variance={lit(float(v[f'Q3.2.value[{p}]']))})")
        else:                                    # locations and coefficients
            var = _variance_expr(v, p, prog) or lit(float(v[f"Q3.2.value[{p}]"]))
            prog.imports.add("NormalPrior")
            mean = lit(float(v[f"Q3.2.mean[{p}]"]))
            if v.get(f"Q3.2.mean_mode[{p}]") == "estimated":
                mean_var = lit(float(v[f"Q3.2.mean_variance[{p}]"]))
                mean = f"NormalPrior(mean={mean}, variance={mean_var})"
            spec = f"NormalPrior(mean={mean}, variance={var})"
        node = "" if p in MISSING_PARAMS else _node_arg(v, p)
        lines.append(f"model.prior({lit(key)}, {spec}{node})  # Q3.2")

    if "a" in sel or "a.variance" in sel:
        family = v.get("Q3.2.family[a]", "truncnormal") if "a" in sel else "truncnormal"
        mean = float(v["Q3.2.mean[a]"]) if "a" in sel else 1.0
        if "a.variance" in sel:
            var, force = _variance_expr(v, "a.variance", prog), True
        else:
            var, force = lit(float(v["Q3.2.value[a]"])), False
        if family == "truncnormal":
            prog.imports.add("TruncNormalPrior")
            spec = f"TruncNormalPrior(mean={lit(mean)}, variance={var}, lower=0.0)"
        else:
            prog.imports.add("LogNormalPrior")
            spec = f"LogNormalPrior(mean={lit(mean)}, variance={var})"
        node = _node_arg(v, "a" if "a" in sel else "a.variance")
        lines.append(f"model.prior(\"a\", {spec}{node}{', force=True' if force else ''})  # Q3.2")

    # correlations
    fams = list(v.get("Q3.3a") or []) if v.get("Q3.3") is True else []
    if ctx.D >= 2 and "theta" not in fams:
        prog.imports.add("FixedCorrelation")
        lines.append('model.prior("theta.correlation", FixedCorrelation(rho=0.0))  # Q3.3: independent traits')
    for f in fams:
        for block in v.get(f"Q3.3b[{f}]") or []:
            lines.append(f"model.correlate({f}={lit(list(block))})  # Q3.3b")
        kind = v.get(f"Q3.3c.prior[{f}]", "lkj")
        if kind == "lkj":
            eta = float(v.get(f"Q3.3c.eta[{f}]", 1.0))
            if f == "theta" and eta == 1.0:
                continue                         # the package default
            prog.imports.add("LKJPrior")
            spec = f"LKJPrior(eta={lit(eta)})"
        elif kind == "fixed":
            prog.imports.add("FixedCorrelation")
            spec = f"FixedCorrelation(rho={lit(float(v[f'Q3.3c.rho[{f}]']))})"
        elif kind == "invwishart":
            prog.imports.add("InverseWishartPrior")
            spec = "InverseWishartPrior()"
        elif kind == "normal2":
            prog.imports.add("NormalPrior")
            spec = (f"NormalPrior(mean={lit(float(v[f'Q3.3c.mean[{f}]']))}, "
                    f"variance={lit(float(v[f'Q3.3c.variance[{f}]']))}, lower=-1.0, upper=1.0)")
        else:
            prog.imports.add("BetaPrior")
            spec = (f"BetaPrior(alpha={lit(float(v[f'Q3.3c.alpha[{f}]']))}, "
                    f"beta={lit(float(v[f'Q3.3c.beta[{f}]']))}, lower=-1.0, upper=1.0)")
        lines.append(f"model.prior({lit(f + '.correlation')}, {spec})  # Q3.3c")
    return lines


# ---------------------------------------------------------------------------
# Sections 5 and 6: run and outputs
# ---------------------------------------------------------------------------
def fit_lines(v) -> list[str]:
    args = [f"iters={int(v.get('Q5.1', 2000))}", f"chains={int(v.get('Q5.3', 4))}", f"seed={int(v.get('Q5.4', 42))}"]
    if v.get("Q5.2") == "fixed":
        args += ['warmup="fixed"', f"n_warmup={int(v['Q5.2a'])}"]
    elif int(v.get("Q5.2a") or 0) > 0:
        args.append(f"n_warmup={int(v['Q5.2a'])}")
    if v.get("Q5.2") == "evidence" and int(v.get("Q5.2b") or 1000) != 1000:
        args.append(f"min_keep={int(v['Q5.2b'])}")
    if int(v.get("Q5.5") or 1) != 1:
        args.append(f"thin={int(v['Q5.5'])}")
    if v.get("Q5.6", "float32") != "float32":
        args.append(f"chain_dtype={lit(v['Q5.6'])}")
    if v.get("Q5.7") is False:
        args.append("warm_start=False")
    return [f"fit = model.fit({', '.join(args)})  # Q5.1-Q5.7"]


OUTPUT_LINES = {
    "summary": ["fit.summary()"],
    "diagnostics": ["diagnostics = fit.diagnostics()"],
    "report": ['fit.report("irtree_report.html")'],
    "draws": ["draws = fit.draws()"],
    "to_logit": ["fit.to_logit()"],
    "waic_loo": ["loo = fit.loo()", "waic = fit.waic()", "dic = fit.dic()"],
}


def output_lines(v) -> list[str]:
    out = []
    for k in v.get("Q6.2") or []:
        out += [f"{line}  # Q6.2" for line in OUTPUT_LINES[k]]
    return out


# ---------------------------------------------------------------------------
# Whole program
# ---------------------------------------------------------------------------
def program(v, ctx, tables) -> Program:
    """The full program for complete answers (raises AnswerError otherwise)."""
    prog = Program()
    t = tree_lines(v, ctx)
    d = data_lines(v, ctx, tables)
    if t is None or d is None:
        raise AnswerError("the tree and the data must be specified first (Sections 0 and 1).")
    prog.add(0, "Section 0: the tree", t)
    prog.add(1, "Section 1: the data", d)
    n = node_lines(v, ctx, prog)
    if n is None:
        raise AnswerError("every node needs a model (Section 2).")
    prog.add(2, "Section 2: node models", n)
    prog.add(4, "Section 4: sharing across nodes", share_lines(v))
    prog.add(3, "Section 3: priors and correlations", prior_lines(v, ctx, prog))
    prog.add(5, "Section 5: run", fit_lines(v))
    prog.add(6, "Section 6: outputs", output_lines(v))
    return prog


def partial_program(v, ctx, tables, with_data: bool, scaling: bool = True) -> str | None:
    """Sections 0 (and 1) only, for building the tree and loading the data."""
    prog = Program()
    t = tree_lines(v, ctx)
    if t is None:
        return None
    prog.add(0, "tree", t)
    if with_data:
        d = data_lines(v, ctx, tables, scaling=scaling)
        if d is None:
            return None
        prog.add(1, "data", d)
    return prog.text()


def run(code: str, tables: dict):
    """Run program text; return its namespace (``model`` etc.)."""
    ns = dict(tables)
    exec(compile(code, PROGRAM_FILE, "exec"), ns)       # noqa: S102 - our own generated code
    return ns


def blame(exc: BaseException, code: str) -> str | None:
    """The question id tagged on the program line that raised, if any."""
    tb = exc.__traceback__
    lineno = None
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == PROGRAM_FILE:
            lineno = tb.tb_lineno
        tb = tb.tb_next
    if lineno is None:
        return None
    lines = code.splitlines()
    # a multi-line call raises on its first line; look ahead for the tag
    for line in lines[lineno - 1:lineno + 15]:
        m = _TAG.search(line)
        if m:
            return m.group(1).split(",")[0].split(":")[0].split("-")[0].strip()
        if line.strip().startswith(")") or line.strip() == "])":
            break
    return None
