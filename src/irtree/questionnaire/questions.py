"""
The question bank: ``docs/questionnaire.md`` as data, in asking order.

Asking order (from the document, with two placements made explicit):
Section 0 -> Section 1 -> Q2.0-Q2.2b -> Section 4 (Q4.0-Q4.3) -> Q2.3-Q2.3a
-> Q4.4 (needs the person x item declarations of Q2.3) -> Section 3
-> Section 5 -> Q6.2 -> Q6.1 (the confirmation comes last, so the reviewed
program includes the outputs).

Each ``asked`` rule reads only answers that come earlier in this order, through
the context object (``form.Ctx``).
"""
from __future__ import annotations

from dataclasses import replace

from irtree.questionnaire.examples import EXAMPLES
from irtree.questionnaire.schema import REQUIRED, AnswerError, Option, Question

# ---------------------------------------------------------------------------
# Vocabularies
# ---------------------------------------------------------------------------
TOPOLOGIES = {
    # key: (label, factory call, application labels shown at Q0.2a)
    "linear_2node_binary": (
        "node 1 binary -> node 2 binary; 3 categories",
        "irtree.disengagement_tree(binary=True)",
        "disengagement (node 1 = rapid guess vs engaged; node 2 = correct vs incorrect)"),
    "linear_2node_polytomous": (
        "node 1 binary -> node 2 three-outcome; 4 categories",
        "irtree.disengagement_tree(binary=False)",
        "disengagement (node 1 = rapid guess vs engaged; node 2 = degree of correctness)"),
    "nested_3node": (
        "node 1 -> node 2 on one branch, node 3 on the other; all binary; 4 categories",
        "irtree.distractor_tree()",
        "distractor (node 1 = semantically related or not; node 2 = visual vs unrelated; "
        "node 3 = correct vs incorrect)"),
    "nested_3node_shared_trait": (
        "as nested_3node, with nodes 2 and 3 driven by one trait; 4 categories, 2 traits",
        "irtree.ers_tree()",
        "ERS (node 1 = endorsement direction; nodes 2 and 3 = extremity on each branch)"),
}

# Node models: key -> (label, make_node kind, extra kwargs, binary-only)
MODELS = {
    "rasch":            ("Rasch / 1PL, probit (Gibbs)", "rasch", {}, True),
    "2pl":              ("2PL, probit (Gibbs)", "2pl", {}, True),
    "3pl":              ("3PL, probit (Gibbs)", "3pl", {}, True),
    "logit-rasch":      ("Rasch / 1PL, logit (MH)", "logit-rasch", {}, True),
    "logit-2pl":        ("2PL, logit (MH)", "logit-2pl", {}, True),
    "logit-3pl":        ("3PL, logit (MH)", "logit-3pl", {}, True),
    "grm":              ("GRM, a = 1, probit (Gibbs; Cowles step for thresholds)", "grm", {}, False),
    "grm-slopes":       ("GRM with slopes, probit (slopes and thresholds by MH)", "grm",
                         {"discrimination": True}, False),
    "logit-grm":        ("GRM, a = 1, logit (MH)", "logit-grm", {}, False),
    "logit-grm-slopes": ("GRM with slopes, logit (MH)", "logit-grm", {"discrimination": True}, False),
    "gpcm":             ("GPCM, logit (MH)", "gpcm", {}, False),
    "pcm":              ("PCM (partial credit, a = 1), logit (MH)", "pcm", {}, False),
}
SLOPE_MODELS = {"2pl", "3pl", "logit-2pl", "logit-3pl", "gpcm", "grm-slopes", "logit-grm-slopes"}
POLY_MODELS = {"grm", "grm-slopes", "logit-grm", "logit-grm-slopes", "gpcm", "pcm"}

KIND_LABELS = {"X": "person (X)", "Q": "item (Q)", "W": "person x item (W)"}
KIND_ARG = {"X": "person_covariates", "Q": "item_covariates", "W": "cell_covariates"}

PRIOR_PARAMS = {
    # key: (label, priors.set key, scoped by node?)
    "theta": ("theta variance (spread of the traits)", "theta", True),
    "b": ("b: item locations (difficulties and thresholds)", "b", True),
    "b.binary": ("b of the binary items of mixed nodes", "b.binary", True),
    "b.poly": ("thresholds of the polytomous items of mixed nodes", "b.poly", True),
    "a": ("a: slopes", "a", True),
    "a.variance": ("a variance (estimate the spread of the slopes)", "a", True),
    "c": ("c: guessing (3PL)", "c", True),
    "beta": ("beta: person-covariate coefficients", "beta", True),
    "kappa": ("kappa: item-covariate coefficients", "kappa", True),
    "gamma": ("gamma: person x item covariate coefficients", "gamma", True),
    "X_missing": ("missing person covariate values", "X_missing", False),
    "Q_missing": ("missing item covariate values", "Q_missing", False),
    "W_missing": ("missing person x item covariate values", "W_missing", False),
}
#: Parameters whose prior mean can be estimated (the location mean).
ESTIMATED_MEAN_PARAMS = {"b", "b.binary", "b.poly"}
LOCATION_PARAMS = {"b", "b.binary", "b.poly", "beta", "kappa", "gamma"}
MISSING_PARAMS = {"X_missing", "Q_missing", "W_missing"}

FAMILIES = {"theta": "traits theta (latent dimensions)", "b": "difficulties b (binary nodes)",
            "a": "slopes a (nodes with per-item slopes)"}
CORR_PRIORS = {
    "lkj": "LKJPrior(eta): estimated, any block size (MH)",
    "fixed": "FixedCorrelation(rho): fixed at a value",
    "invwishart": "InverseWishartPrior (vague): estimated jointly with the variances (Gibbs)",
    "normal2": "NormalPrior on (-1, 1): two-member blocks only (MH)",
    "beta2": "BetaPrior on (-1, 1): two-member blocks only (MH)",
}

OUTPUTS = {
    "summary": "posterior table (fit.summary())",
    "diagnostics": "diagnostic tables (fit.diagnostics())",
    "report": "HTML report (fit.report())",
    "draws": "posterior draws as a DataFrame (fit.draws())",
    "to_logit": "logistic-equivalent estimates (fit.to_logit())",
    "waic_loo": "LOO, WAIC and marginal DIC (fit.loo(), fit.waic(), fit.dic())",
}


def _opts(d: dict) -> list[Option]:
    return [Option(k, v if isinstance(v, str) else v[0]) for k, v in d.items()]


# ---------------------------------------------------------------------------
# Checks shared by several questions
# ---------------------------------------------------------------------------
def _require(ok: bool, message: str) -> None:
    if not ok:
        raise AnswerError(message)


def _check_groups(groups, members, what, ctx, extra=None):
    """Disjoint groups of >= 2 valid 1-based members."""
    seen = set()
    for g in groups:
        if len(g) < 2:
            raise AnswerError(f"each group needs at least two {what}; got {g}.")
        bad = [m for m in g if m not in members]
        if bad:
            raise AnswerError(f"{bad} cannot be used here; allowed {what}: {sorted(members)}.")
        dup = seen.intersection(g)
        if dup:
            raise AnswerError(f"{sorted(dup)} appear in more than one group; groups must not overlap.")
        seen.update(g)
        if extra:
            extra(g)


def _check_matrix(M, ctx, idx):
    K, R = ctx.v("Q0.3a"), ctx.v("Q0.3b")
    outs = ctx.v("Q0.3c") or [2] * R
    if len(M) != K or any(len(row) != R for row in M):
        raise AnswerError(f"the matrix needs {K} rows (categories) and {R} columns (nodes).")
    for r in range(R):
        col = [row[r] for row in M if row[r] is not None]
        if not col:
            raise AnswerError(f"node {r + 1} is never reached: its column has no value.")
        if any(not (0 <= x < outs[r]) for x in col):
            raise AnswerError(f"node {r + 1} has {outs[r]} outcomes, so its values must be 0..{outs[r] - 1}.")
        if sorted(set(col)) != list(range(outs[r])):
            raise AnswerError(f"node {r + 1}: every outcome 0..{outs[r] - 1} must appear in its column.")
    if len({tuple(row) for row in M}) != K:
        raise AnswerError("two categories have the same row; every category needs its own path.")
    import irtree
    try:
        irtree.IRTreeSpec(mapping=M)
    except Exception as e:                       # the package's own tree checks
        raise AnswerError(f"not a valid tree: {e}") from None


def _check_n2l(vals, ctx, idx):
    if sorted(set(vals)) != list(range(1, max(vals) + 1)):
        raise AnswerError("trait numbers must be 1, 2, ... with no gaps (e.g. 1, 2, 2).")


def _check_counts(vals, ctx, idx):
    m = ctx.outcomes(idx)
    if any(v < 2 for v in vals):
        raise AnswerError("every item has at least 2 outcomes.")
    poly = {v for v in vals if v > 2}
    if poly and poly != {m}:
        raise AnswerError(f"the polytomous items must all have {m} outcomes (the node's number).")
    if not poly or 2 not in vals:
        raise AnswerError("a mixed node has both binary (2) and polytomous items; otherwise answer 'homogeneous'.")


def _check_b_share(groups, ctx, idx):
    def same_format(g):
        outs = {ctx.outcomes(r) for r in g}
        if len(outs) > 1:
            raise AnswerError(f"nodes {g} have different numbers of outcomes and cannot share b.")
        fmts = {tuple(ctx.counts(r) or ()) for r in g}
        if len(fmts) > 1:
            raise AnswerError(f"nodes {g} have different per-item outcome counts and cannot share b.")
    _check_groups(groups, set(range(1, ctx.R + 1)), "nodes", ctx, same_format)


def _check_gamma(groups, ctx, idx):
    def same_cols(g):
        cols = {tuple(ctx.node_cov(r, "W")) for r in g}
        if len(cols) > 1 or cols == {()}:
            raise AnswerError(f"nodes {g} must declare the same person x item columns to pool gamma.")
    _check_groups(groups, {r for r in range(1, ctx.R + 1) if ctx.node_cov(r, "W")}, "nodes", ctx, same_cols)


def _check_corr_blocks(groups, ctx, fam):
    if fam == "theta":
        _check_groups(groups, set(range(1, ctx.D + 1)), "traits", ctx)
        return
    members = ctx.binary_nodes() if fam == "b" else ctx.per_item_slope_nodes()
    share = ctx.share_groups("Q4.1" if fam == "b" else "Q4.2")

    def not_same_share(g):
        for sg in share:
            if len(set(g) & set(sg)) > 1:
                raise AnswerError(f"nodes {sorted(set(g) & set(sg))} share {fam}; "
                                  f"a correlation block takes one node per sharing group.")
    if not groups:
        raise AnswerError("give at least one block of two or more nodes.")
    _check_groups(groups, set(members), "nodes", ctx, not_same_share)


def _check_corr_prior(fam_prior, ctx, fam):
    if fam_prior in ("normal2", "beta2"):
        if fam == "theta":
            if ctx.D != 2:
                raise AnswerError("for the traits this prior needs exactly two traits in the model; "
                                  "use LKJ or a fixed value.")
            return
        blocks = ctx.v(f"Q3.3b[{fam}]") or []
        if {len(b) for b in blocks} != {2}:
            raise AnswerError("this prior is for two-member blocks only; use LKJ or a fixed value.")


# ---------------------------------------------------------------------------
# The bank
# ---------------------------------------------------------------------------
def _node_idx(ctx):
    return list(range(1, ctx.R + 1)) if ctx.spec is not None else []


def _asked_per_node(ctx, r):
    """Per-node questions: node 1 always; others unless 'same model everywhere'."""
    return r == 1 or not ctx.v("Q2.0")


def _custom(ctx, i):
    return ctx.v("Q0.1") == "custom"


def _builtin(ctx, i):
    return ctx.v("Q0.1") == "builtin"


def _responses_mode(ctx, i):
    return ctx.v("Q1.0") is False or ctx.v("Q1.1") == "separate"


def _long_mode(ctx, i):
    return ctx.v("Q1.0") is True and ctx.v("Q1.1") == "long_table"


def _prior_param_options(ctx, i):
    out = [Option("theta", PRIOR_PARAMS["theta"][0]), Option("b", PRIOR_PARAMS["b"][0])]
    if any(ctx.is_mixed(r) for r in range(1, ctx.R + 1)):
        out += [Option("b.binary", PRIOR_PARAMS["b.binary"][0]), Option("b.poly", PRIOR_PARAMS["b.poly"][0])]
    if any(ctx.has_slopes(r) for r in range(1, ctx.R + 1)):
        out.append(Option("a", PRIOR_PARAMS["a"][0]))
    if ctx.nodes_with("a.variance"):
        out.append(Option("a.variance", PRIOR_PARAMS["a.variance"][0]))
    if any(ctx.model(r) == "3pl" or ctx.model(r) == "logit-3pl" for r in range(1, ctx.R + 1)):
        out.append(Option("c", PRIOR_PARAMS["c"][0]))
    for kind, p in (("X", "beta"), ("Q", "kappa"), ("W", "gamma")):
        if any(ctx.node_cov(r, kind) for r in range(1, ctx.R + 1)):
            out.append(Option(p, PRIOR_PARAMS[p][0]))
    for kind in ("X", "Q", "W"):
        if ctx.n_missing(kind):
            out.append(Option(f"{kind}_missing", PRIOR_PARAMS[f"{kind}_missing"][0]))
    return out


def _scope_options(ctx, p):
    sel = ctx.v("Q3.1") or []
    with_variance = p == "a.variance" or (p == "a" and "a.variance" in sel)
    nodes = ctx.nodes_with("a.variance" if with_variance else p)
    # An estimated slope variance needs per-item slopes (the sampler rejects
    # it at a node with one common slope), so "all nodes" is offered only
    # when every node with slopes has per-item slopes.
    blocked = with_variance and any(ctx.has_slopes(r) and r not in nodes for r in range(1, ctx.R + 1))
    out = [] if blocked else [Option("all", "all nodes")]
    return out + [Option(f"node{r}", ctx.node_label(r)) for r in nodes]


def _scoped_params(ctx):
    """Parameters that get a scope question; a and its variance share one (a's)."""
    sel = list(ctx.v("Q3.1") or [])
    return [p for p in sel if PRIOR_PARAMS[p][2] and not (p == "a.variance" and "a" in sel)]


def _variance_options(ctx, p):
    if p == "theta":
        return [Option("invgamma", "estimated, InvGammaPrior(alpha, beta) (exact draw; MH when the "
                                   "traits are correlated, the default with two or more traits)"),
                Option("halfnormal", "estimated, HalfNormalPrior(scale) on the SD (MH)"),
                Option("fixed", "fixed at a value")]
    if p == "a.variance":
        return [Option("invgamma", "InvGammaPrior(alpha, beta) (MH)"),
                Option("halfnormal", "HalfNormalPrior(scale) (MH)")]
    return [Option("invgamma", "estimated, InvGammaPrior(alpha, beta) (exact draw; MH for a "
                               "b-group in a correlation block)"),
            Option("fixed", "fixed at a value")]


def _var_mode(ctx, p):
    return ctx.v(f"Q3.2.variance[{p}]")


QUESTIONS: list[Question] = [
    # ------------------------------------------------------------------ 0
    Question("Q0.1", 0, "How do you want to specify the tree?", "single",
             description="Built-in picks a ready-made tree from the package; custom means you "
                         "build the mapping matrix yourself.",
             options=[Option("builtin", "built-in tree"), Option("custom", "custom tree (mapping matrix)")]),
    Question("Q0.2", 0, "Which built-in tree topology?", "single",
             description="Each option fixes the nodes, the mapping matrix, the categories, which nodes "
                         "are polytomous and which share a trait.",
             options=[Option(k, f"{k}: {v[0]}") for k, v in TOPOLOGIES.items()],
             asked=_builtin, maps_to="the factory call"),
    Question("Q0.2a", 0, "Which labels for nodes and categories?", "single",
             description="Names only, for readable output; they do not change the model.",
             options=lambda ctx, i: [Option("application", TOPOLOGIES[ctx.v("Q0.2")][2]),
                                     Option("generic", "generic (node_1, ...; category 1, ...)"),
                                     Option("custom", "my own names")] if ctx.v("Q0.2") else [],
             default="application", asked=lambda c, i: _builtin(c, i) and c.v("Q0.2") is not None,
             maps_to="node_names, category_names"),
    Question("Q0.3a", 0, "How many observed categories?", "int", lo=2, asked=_custom, maps_to="K, the rows of M"),
    Question("Q0.3b", 0, "How many internal nodes?", "int", lo=1, asked=_custom, maps_to="R, the columns of M"),
    Question("Q0.3c", 0, "How many outcomes does each node have?", "int_list", lo=2,
             description="2 = binary; more = polytomous. One number per node, e.g. 2, 3.",
             length=lambda c, i: c.v("Q0.3b"), default=lambda c, i: [2] * (c.v("Q0.3b") or 0),
             asked=lambda c, i: _custom(c, i) and c.v("Q0.3b") is not None),
    Question("Q0.3d", 0, "Build the mapping matrix", "matrix",
             description="One row per observed category, one column per node. A cell is the outcome "
                         "produced at that node on the path to that category, or '-' if the path never "
                         "reaches the node. Example (3 categories, 2 nodes): no = 0 -; perhaps = 1 0; "
                         "yes = 1 1.",
             asked=lambda c, i: _custom(c, i) and c.v("Q0.3a") is not None and c.v("Q0.3b") is not None,
             check=_check_matrix, maps_to="IRTreeSpec(mapping=M)"),
    Question("Q0.3e", 0, "Do any nodes share a latent trait? Give each node a trait number.", "int_list", lo=1,
             description="Nodes with the same number share one theta (e.g. 1, 2, 2 for an ERS tree). Their "
                         "item parameters stay separate unless you also share them (Q4.1).",
             length=lambda c, i: c.v("Q0.3b"),
             default=lambda c, i: list(range(1, (c.v("Q0.3b") or 0) + 1)),
             asked=lambda c, i: _custom(c, i) and (c.v("Q0.3b") or 0) >= 2 and c.v("Q0.3d") is not None,
             check=_check_n2l, maps_to="IRTreeSpec(node_to_latent=...)"),
    Question("Q0.4", 0, "Name your nodes and categories?", "bool", default=False,
             asked=lambda c, i: _custom(c, i) and c.v("Q0.3d") is not None),
    Question("Q0.4a.nodes", 0, "Node names, one per node", "text_list",
             length=lambda c, i: c.R_planned,
             asked=lambda c, i: c.v("Q0.4") is True or c.v("Q0.2a") == "custom", maps_to="node_names"),
    Question("Q0.4a.categories", 0, "Category names, one per category", "text_list",
             length=lambda c, i: c.K_planned,
             asked=lambda c, i: c.v("Q0.4") is True or c.v("Q0.2a") == "custom", maps_to="category_names"),

    # ------------------------------------------------------------------ 1
    Question("Q1.0", 1, "Do you have covariates?", "bool",
             description="Predictors beyond the responses, attached to persons (X), items (Q) or "
                         "person-item cells (W).", asked=lambda c, i: c.spec is not None),
    Question("Q1.1", 1, "How is your data organized?", "single",
             options=[Option("separate", "one responses table plus one table per covariate kind"),
                      Option("long_table", "one long table with responses and covariates")],
             asked=lambda c, i: c.v("Q1.0") is True, maps_to="separate tables vs roles="),
    Question("Q1.2.table", 1, "Your responses table: a CSV/TSV path, or the name of a table you supplied",
             "table", description="Wide: an id column and one column per item (headers become item ids). "
                                   "Long: person id, item id and response columns.",
             asked=_responses_mode, maps_to="load_data(responses, ...)"),
    # The long table comes before the id columns, so their examples can use its columns.
    Question("Q1.4.table", 1, "Your single long table: a CSV/TSV path, or the name of a table you supplied",
             "table", asked=_long_mode, maps_to="load_data(table, roles=...)"),
    Question("Q1.2.layout", 1, "Layout of the responses table", "single",
             options=[Option("auto", "detect"), Option("wide", "wide"), Option("long", "long")],
             default="auto", asked=_responses_mode, maps_to="responses_layout="),
    Question("Q1.2.person_id", 1, "Name of the person id column", "text", default="person_id",
             asked=lambda c, i: _responses_mode(c, i) or _long_mode(c, i), maps_to="person_id="),
    Question("Q1.2.item_id", 1, "Name of the item id column", "text", default="item_id",
             asked=lambda c, i: (_responses_mode(c, i) and c.v("Q1.2.layout") == "long") or _long_mode(c, i),
             maps_to="item_id="),
    Question("Q1.2.response_col", 1, "Name of the response column", "text", default="response",
             asked=lambda c, i: (_responses_mode(c, i) and c.v("Q1.2.layout") == "long") or _long_mode(c, i),
             maps_to="response_col="),
    Question("Q1.2.item_columns", 1, "Item columns (leave empty to use every other column)", "text_list",
             optional=True, default=None,
             asked=lambda c, i: _responses_mode(c, i) and c.v("Q1.2.layout") == "wide",
             maps_to="item_columns="),
    Question("Q1.3", 1, "Your {kind} covariate table (leave empty if none)", "table", per="kind",
             indices=lambda c: ["X", "Q", "W"], optional=True, default=None,
             description="Person tables join on the person id, item tables on the item id, cell tables "
                         "(long format) on both.",
             asked=lambda c, k: c.v("Q1.1") == "separate",
             maps_to="person_covariates= / item_covariates= / cell_covariates="),
    Question("Q1.4.roles", 1, "Which columns are {kind} covariates?", "multi", per="kind",
             indices=lambda c: ["X", "Q", "W"], optional=True, default=lambda c, k: [],
             options=lambda c, k: [Option(n, n) for n in c.covariate_candidates()],
             asked=lambda c, k: _long_mode(c, k) and c.v("Q1.4.table") is not None,
             maps_to='roles={"X": [...], "Q": [...], "W": [...]}'),
    Question("Q1.2.categories_start", 1, "Which code is your first response category?", "single",
             description="1 if categories are coded 1, 2, ..., K; 0 if coded 0, 1, ..., K-1. There is no "
                         "default: a wrong value can shift every response by one category without an error.",
             options=[Option(1, "1 (codes 1..K)"), Option(0, "0 (codes 0..K-1)")],
             asked=lambda c, i: c.v("Q1.2.table") is not None or c.v("Q1.4.table") is not None,
             maps_to="categories_start="),
    Question("Q1.5.responses", 1, "Codes that mark a missing response (NaN always does)", "number_list",
             default=[99], optional=True, asked=lambda c, i: c.v("Q1.2.categories_start") is not None,
             maps_to="missing_codes="),
    Question("Q1.5.covariates", 1, "Codes that mark a missing covariate value (NaN always does)", "number_list",
             default=[99], optional=True,
             asked=lambda c, i: c.v("Q1.0") is True and c.v("Q1.2.categories_start") is not None,
             maps_to="covariate_missing_codes="),
    Question("Q1.6", 1, "Formula for the {kind} covariates (optional, e.g. C(gender) + escs)", "text",
             per="kind", indices=lambda c: c.declared_kinds(), optional=True, default=None,
             description="A patsy formula: dummy coding, interactions. Needs the formula extra.",
             asked=lambda c, k: c.v("Q1.2.categories_start") is not None, maps_to="formulas="),
    Question("Q1.7", 1, "Center or scale the {kind} covariates?", "single", group="center", per="kind",
             indices=lambda c: c.declared_kinds(),
             description="Centering subtracts each column's mean so the covariate does not shift the "
                         "traits or item locations; scaling divides by the SD; both standardize. Constant "
                         "columns and missing entries are never changed.",
             options=[Option("as_given", "as given"), Option("center", "center"),
                      Option("scale", "scale"), Option("standardize", "center and scale")],
             default="as_given", asked=lambda c, k: c.v("Q1.2.categories_start") is not None,
             maps_to="center= / scale="),
    Question("Q1.7.columns", 1, "Which {kind} columns? (leave empty for all)", "multi", group="center", per="kind",
             indices=lambda c: c.declared_kinds(), optional=True, default=lambda c, k: [],
             options=lambda c, k: [Option(n, n) for n in c.names(k, centered=False)],
             asked=lambda c, k: c.v(f"Q1.7[{k}]") not in (None, "as_given"),
             maps_to='center={"X": [...]}'),

    # ------------------------------------------------------------------ 2
    Question("Q2.0", 2, "Is the same node model used at every node?", "bool", default=False,
             asked=lambda c, i: c.data is not None and c.R >= 2 and len({c.outcomes(r) for r in range(1, c.R + 1)}) == 1,
             tree_dependent=True),
    Question("Q2.1", 2, "Which model governs {node}?", "single", group="node_model", per="node", indices=_node_idx,
             description="Probit models are mostly exact Gibbs draws; logit models use Metropolis-"
                         "Hastings (MH).",
             options=lambda c, r: [Option(k, v[0]) for k, v in MODELS.items()
                                   if c.outcomes(r) == 2 or not v[3]],
             default=lambda c, r: "rasch" if c.outcomes(r) == 2 else "grm",
             asked=lambda c, r: c.data is not None and _asked_per_node(c, r),
             tree_dependent=True, maps_to="node(...)"),
    Question("Q2.2a", 2, "{node}: one slope per item, or one slope for the whole node?", "single", group="node_model",
             per="node", indices=_node_idx,
             options=[Option("per_item", "per item"), Option("common", "common (one slope)")],
             default="per_item",
             asked=lambda c, r: _asked_per_node(c, r) and c.v(f"Q2.1[{r}]") in SLOPE_MODELS,
             tree_dependent=True, maps_to="common_discrimination="),
    Question("Q2.2b", 2, "{node}: do all items have the same number of outcomes?", "single", group="node_model",
             per="node", indices=_node_idx,
             description="Mixed: some items binary, the others with the node's number of outcomes. A "
                         "mixed GRM with slopes is updated entirely by MH.",
             options=[Option("homogeneous", "homogeneous"), Option("mixed", "mixed")],
             default="homogeneous",
             asked=lambda c, r: _asked_per_node(c, r) and c.v(f"Q2.1[{r}]") in POLY_MODELS and c.outcomes(r) > 2,
             tree_dependent=True, maps_to="n_outcomes= or pseudo_item_outcomes="),
    Question("Q2.2b.counts", 2, "{node}: number of outcomes of each item, in item order", "int_list", group="node_model",
             per="node", indices=_node_idx, lo=2, length=lambda c, r: c.n_items,
             asked=lambda c, r: c.v(f"Q2.2b[{r}]") == "mixed",
             check=_check_counts, tree_dependent=True, maps_to="pseudo_item_outcomes="),

    # ------------------------------------------------------------------ 4 (before Q2.3)
    Question("Q4.0", 4, "Do any nodes share item parameters?", "bool", default=False,
             asked=lambda c, i: c.data is not None and c.R >= 2 and c.v("Q2.1[1]") is not None,
             tree_dependent=True),
    Question("Q4.1", 4, "Which nodes share difficulties b? Groups of node numbers, e.g. 1 3; 2 4",
             "groups", default=lambda c, i: [], optional=True,
             description="Members need the same number of outcomes and the same per-item outcome counts. "
                         "Sharing the thresholds of a polytomous GRM with slopes moves it to MH.",
             asked=lambda c, i: c.v("Q4.0") is True, check=_check_b_share,
             tree_dependent=True, maps_to="share(b=...)"),
    Question("Q4.2", 4, "Which nodes share slopes a?", "groups", default=lambda c, i: [], optional=True,
             description="Members need per-item slopes (2PL, 3PL, GPCM, GRM with slopes).",
             asked=lambda c, i: c.v("Q4.0") is True and len(c.per_item_slope_nodes()) >= 2,
             check=lambda g, c, i: _check_groups(g, set(c.per_item_slope_nodes()), "nodes", c),
             tree_dependent=True, maps_to="share(a=...)"),
    Question("Q4.3", 4, "Which nodes share guessing c?", "groups", default=lambda c, i: [], optional=True,
             description="Probit 3PL nodes only.",
             asked=lambda c, i: c.v("Q4.0") is True and len([r for r in range(1, c.R + 1) if c.model(r) == "3pl"]) >= 2,
             check=lambda g, c, i: _check_groups(g, {r for r in range(1, c.R + 1) if c.model(r) == "3pl"}, "nodes", c),
             tree_dependent=True, maps_to="share(c=...)"),

    # ------------------------------------------------------------------ 2 (covariates)
    Question("Q2.3", 2, "Which covariates act on {node}?", "multi", group="node_cov", per="node", indices=_node_idx,
             description="Covariates enter the node's linear predictor inside the slope: "
                         "a(theta - b + X beta + Q kappa + W gamma). Person covariates are set once per "
                         "trait, item covariates once per b-sharing group (at its first node).",
             options=lambda c, r: [Option(k, KIND_LABELS[k]) for k in c.available_kinds()
                                   if (k != "X" or c.first_of_trait(r)) and (k != "Q" or c.first_of_bgroup(r))],
             default=lambda c, r: [], optional=True,
             asked=lambda c, r: (c.v("Q1.0") is True and c.data is not None and bool(c.available_kinds())
                                 and c.v(f"Q2.1[{1 if c.v('Q2.0') else r}]") is not None),
             tree_dependent=True, maps_to="person_cov= / item_cov= / pi_cov="),
    Question("Q2.3a.X", 2, "{node}: which person covariates?", "multi", group="node_cov", per="node", indices=_node_idx,
             options=lambda c, r: [Option(n, n) for n in c.names("X")], default=lambda c, r: c.names("X"),
             asked=lambda c, r: "X" in (c.v(f"Q2.3[{r}]") or []), tree_dependent=True, maps_to="person_cov="),
    Question("Q2.3a.Q", 2, "{node}: which item covariates?", "multi", group="node_cov", per="node", indices=_node_idx,
             options=lambda c, r: [Option(n, n) for n in c.names("Q")], default=lambda c, r: c.names("Q"),
             asked=lambda c, r: "Q" in (c.v(f"Q2.3[{r}]") or []), tree_dependent=True, maps_to="item_cov="),
    Question("Q2.3a.W", 2, "{node}: which person x item covariates?", "multi", group="node_cov", per="node", indices=_node_idx,
             options=lambda c, r: [Option(n, n) for n in c.names("W")], default=lambda c, r: c.names("W"),
             asked=lambda c, r: "W" in (c.v(f"Q2.3[{r}]") or []), tree_dependent=True, maps_to="pi_cov="),
    Question("Q4.4", 4, "Which nodes pool their person x item effects gamma?", "groups",
             default=lambda c, i: [], optional=True,
             description="Members must declare the same person x item columns.",
             asked=lambda c, i: c.v("Q4.0") is True and len([r for r in range(1, c.R + 1) if c.node_cov(r, "W")]) >= 2,
             check=_check_gamma, tree_dependent=True, maps_to="share(gamma=...)"),

    # ------------------------------------------------------------------ 3
    Question("Q3.0", 3, "Use the default priors for everything?", "bool", default=True,
             asked=lambda c, i: c.data is not None and c.v("Q2.1[1]") is not None, tree_dependent=True),
    Question("Q3.1", 3, "Which priors do you want to change?", "multi", options=_prior_param_options,
             default=lambda c, i: [], optional=True, asked=lambda c, i: c.v("Q3.0") is False,
             tree_dependent=True, maps_to="which priors.set(...) calls"),
    Question("Q3.2.scope", 3, "{param}: apply to", "single", group="prior", per="param", indices=_scoped_params,
             options=_scope_options,
             default=lambda c, p: (_scope_options(c, p) or [Option(REQUIRED, "")])[0].key,
             tree_dependent=True, maps_to="node="),
    Question("Q3.2.family", 3, "{param}: prior family", "single", group="prior", per="param",
             indices=lambda c: [p for p in (c.v("Q3.1") or []) if p == "a"],
             options=[Option("truncnormal", "TruncNormalPrior on (0, inf) (Gibbs)"),
                      Option("lognormal", "LogNormalPrior (MH)")],
             default="truncnormal", tree_dependent=True),
    Question("Q3.2.mean_mode", 3, "{param}: location mean", "single", group="prior", per="param",
             description="The average location of a node's items relative to the trait mean. "
                         "Estimated, it acts as the intercept of the node; fix it only when it is known.",
             indices=lambda c: [p for p in (c.v("Q3.1") or []) if p in ESTIMATED_MEAN_PARAMS],
             options=[Option("estimated", "estimated, with a Normal prior (exact draw)"),
                      Option("fixed", "fixed at a value")],
             default="estimated", tree_dependent=True),
    Question("Q3.2.mean", 3, "{param}: prior mean", "number", group="prior", per="param",
             indices=lambda c: [p for p in (c.v("Q3.1") or [])
                                if p in LOCATION_PARAMS or p in MISSING_PARAMS or p == "a"],
             default=lambda c, p: (1.0 if c.v("Q3.2.family[a]") != "lognormal" else 0.0) if p == "a" else 0.0,
             tree_dependent=True),
    Question("Q3.2.mean_variance", 3, "{param}: prior variance of the location mean", "number",
             group="prior", per="param", lo=1e-12,
             indices=lambda c: [p for p in (c.v("Q3.1") or []) if p in ESTIMATED_MEAN_PARAMS],
             default=5.0, asked=lambda c, p: c.v(f"Q3.2.mean_mode[{p}]") == "estimated",
             tree_dependent=True),
    Question("Q3.2.variance", 3, "{param}: variance", "single", group="prior", per="param",
             indices=lambda c: [p for p in (c.v("Q3.1") or [])
                                if p in LOCATION_PARAMS or p in ("theta", "a.variance")],
             options=_variance_options,
             default="invgamma", tree_dependent=True),
    Question("Q3.2.value", 3, "{param}: fixed variance (a number > 0)", "number", group="prior", per="param", lo=1e-12,
             indices=lambda c: [p for p in (c.v("Q3.1") or [])
                                if p in LOCATION_PARAMS or p in MISSING_PARAMS or p in ("theta", "a")],
             default=lambda c, p: 0.5 if p == "a" else 1.0,
             asked=lambda c, p: (_var_mode(c, p) == "fixed" or p in MISSING_PARAMS
                                 or (p == "a" and "a.variance" not in (c.v("Q3.1") or []))),
             tree_dependent=True),
    Question("Q3.2.alpha", 3, "{param}: InvGamma alpha", "number", group="prior", per="param", lo=1e-12,
             indices=lambda c: [p for p in (c.v("Q3.1") or []) if p in LOCATION_PARAMS or p in ("theta", "a.variance")],
             default=1.0, asked=lambda c, p: _var_mode(c, p) == "invgamma", tree_dependent=True),
    Question("Q3.2.beta", 3, "{param}: InvGamma beta", "number", group="prior", per="param", lo=1e-12,
             indices=lambda c: [p for p in (c.v("Q3.1") or []) if p in LOCATION_PARAMS or p in ("theta", "a.variance")],
             default=1.0, asked=lambda c, p: _var_mode(c, p) == "invgamma", tree_dependent=True),
    Question("Q3.2.c_alpha", 3, "c: BetaPrior alpha", "number", lo=1e-12, default=5.0,
             asked=lambda c, i: "c" in (c.v("Q3.1") or []), tree_dependent=True),
    Question("Q3.2.c_beta", 3, "c: BetaPrior beta", "number", lo=1e-12, default=17.0,
             asked=lambda c, i: "c" in (c.v("Q3.1") or []), tree_dependent=True),
    Question("Q3.2.scale", 3, "{param}: HalfNormal scale", "number", group="prior", per="param", lo=1e-12,
             indices=lambda c: [p for p in (c.v("Q3.1") or []) if p in ("theta", "a.variance")],
             default=1.0, asked=lambda c, p: _var_mode(c, p) == "halfnormal", tree_dependent=True),
    Question("Q3.3", 3, "Are any parameters correlated across nodes or traits?", "bool",
             description="Traits theta across latent dimensions, difficulties b across binary nodes, slopes "
                         "a across nodes with per-item slopes. Correlated parameters stay separate; their "
                         "correlation is estimated or fixed. By default the traits are correlated (LKJ(1)).",
             default=lambda c, i: c.D >= 2,
             asked=lambda c, i: c.v("Q3.0") is not None and (
                 c.D >= 2 or c.correlatable("b") or c.correlatable("a")),
             tree_dependent=True),
    Question("Q3.3a", 3, "Which families are correlated?", "multi",
             options=lambda c, i: [Option(k, v) for k, v in FAMILIES.items()
                                   if (k == "theta" and c.D >= 2) or (k != "theta" and c.correlatable(k))],
             default=lambda c, i: ["theta"] if c.D >= 2 else REQUIRED,
             asked=lambda c, i: c.v("Q3.3") is True,
             check=lambda v, c, i: _require(bool(v), "choose at least one family."),
             tree_dependent=True),
    Question("Q3.3b", 3, "{family}: correlation blocks (e.g. 1 2; 3 4; for theta, empty = all traits in one block)", "groups", group="corr", per="family",
             indices=lambda c: list(c.v("Q3.3a") or []),
             description="A block is two or more members correlated jointly. Traits: dimension numbers "
                         "(empty = all traits in one block). b and a: node numbers, one per sharing group.",
             default=lambda c, f: [] if f == "theta" else REQUIRED, optional=True,
             check=lambda v, c, f: _check_corr_blocks(v, c, f), tree_dependent=True,
             maps_to="correlate(theta= / b= / a=)"),
    Question("Q3.3c.prior", 3, "{family}: prior on the correlation", "single", group="corr", per="family",
             indices=lambda c: list(c.v("Q3.3a") or []),
             options=[Option(k, v) for k, v in CORR_PRIORS.items()], default="lkj",
             check=lambda v, c, f: _check_corr_prior(v, c, f), tree_dependent=True,
             maps_to='prior("theta.correlation" | "b.correlation" | "a.correlation", ...)'),
    Question("Q3.3c.eta", 3, "{family}: LKJ eta (1 = uniform over correlation matrices)", "number", group="corr",
             per="family", indices=lambda c: list(c.v("Q3.3a") or []), lo=1e-12, default=1.0,
             asked=lambda c, f: c.v(f"Q3.3c.prior[{f}]") == "lkj", tree_dependent=True),
    Question("Q3.3c.rho", 3, "{family}: fixed correlation (between -1 and 1)", "number", group="corr",
             per="family", indices=lambda c: list(c.v("Q3.3a") or []), lo=-0.999999, hi=0.999999,
             asked=lambda c, f: c.v(f"Q3.3c.prior[{f}]") == "fixed", tree_dependent=True),
    Question("Q3.3c.mean", 3, "{family}: prior mean of the correlation", "number", group="corr",
             per="family", indices=lambda c: list(c.v("Q3.3a") or []), lo=-0.999999, hi=0.999999, default=0.0,
             asked=lambda c, f: c.v(f"Q3.3c.prior[{f}]") == "normal2", tree_dependent=True),
    Question("Q3.3c.variance", 3, "{family}: prior variance of the correlation", "number", group="corr",
             per="family", indices=lambda c: list(c.v("Q3.3a") or []), lo=1e-12, default=0.3,
             asked=lambda c, f: c.v(f"Q3.3c.prior[{f}]") == "normal2", tree_dependent=True),
    Question("Q3.3c.alpha", 3, "{family}: Beta alpha", "number", group="corr",
             per="family", indices=lambda c: list(c.v("Q3.3a") or []), lo=1e-12, default=2.0,
             asked=lambda c, f: c.v(f"Q3.3c.prior[{f}]") == "beta2", tree_dependent=True),
    Question("Q3.3c.beta", 3, "{family}: Beta beta", "number", group="corr",
             per="family", indices=lambda c: list(c.v("Q3.3a") or []), lo=1e-12, default=2.0,
             asked=lambda c, f: c.v(f"Q3.3c.prior[{f}]") == "beta2", tree_dependent=True),

    # ------------------------------------------------------------------ 5
    Question("Q5.1", 5, "Iterations per chain", "int", lo=1, default=2000,
             description="Evidence-mode warm-up needs room for a burn-in of at least 600 iterations plus "
                         "the kept draws (1000 by default), so about 1600 or more.",
             asked=lambda c, i: c.v("Q3.0") is not None, maps_to="iters="),
    Question("Q5.2", 5, "Warm-up mode", "single",
             options=[Option("evidence", "evidence: each MH step size freezes once stable (default)"),
                      Option("fixed", "fixed: adapt for exactly n_warmup iterations (short diagnostic runs)")],
             default="evidence", asked=lambda c, i: c.v("Q5.1") is not None, maps_to="warmup="),
    Question("Q5.2a", 5, "n_warmup", "int", lo=0,
             description="Evidence mode: optional cap on the MH warm-up (0 = automatic), or the burn-in of a "
                         "pure-Gibbs model (0 = 600). Fixed mode: the warm-up length (> 0).",
             default=lambda c, i: REQUIRED if c.v("Q5.2") == "fixed" else 0,
             asked=lambda c, i: c.v("Q5.2") is not None,
             check=lambda v, c, i: _require(c.v("Q5.2") != "fixed" or v > 0,
                                            "fixed mode needs a warm-up length above 0."),
             maps_to="n_warmup="),
    Question("Q5.2b", 5, "Minimum kept draws per chain", "int", lo=1, default=1000,
             description="Raise it for high-dimensional logit/GPCM blocks.",
             asked=lambda c, i: c.v("Q5.2") == "evidence", maps_to="min_keep="),
    Question("Q5.3", 5, "Number of chains (2 or more for R-hat)", "int", lo=1, default=4,
             asked=lambda c, i: c.v("Q5.2") is not None, maps_to="chains="),
    Question("Q5.4", 5, "Seed", "int", default=42, asked=lambda c, i: c.v("Q5.2") is not None, maps_to="seed="),
    Question("Q5.5", 5, "Thinning (keep every n-th draw)", "int", lo=1, default=1,
             asked=lambda c, i: c.v("Q5.2") is not None, maps_to="thin="),
    Question("Q5.6", 5, "Chain storage precision", "single",
             options=[Option("float32", "float32 (half the memory)"), Option("float64", "float64")],
             default="float32", asked=lambda c, i: c.v("Q5.2") is not None, maps_to="chain_dtype="),
    Question("Q5.7", 5, "Start item difficulties from the data?", "bool", default=True,
             description="Initializes b from each item's observed proportions instead of zero.",
             asked=lambda c, i: c.v("Q5.2") is not None, maps_to="warm_start="),

    # ------------------------------------------------------------------ 6
    Question("Q6.2", 6, "Outputs after the run (the console verdict is always printed)", "multi",
             options=[Option(k, v) for k, v in OUTPUTS.items()], default=["summary"], optional=True,
             asked=lambda c, i: c.v("Q5.2") is not None, maps_to="the calls after fit"),
    Question("Q6.1", 6, "Review the specification above: confirm it?", "bool",
             description="The answers are compiled and checked with the package's own validation "
                         "before anything runs.",
             asked=lambda c, i: c.v("Q5.2") is not None, maps_to="the compiled program"),
]

# Sample answers built from the user's tree and data (examples.py).
QUESTIONS = [replace(q, example=EXAMPLES.get(q.id)) for q in QUESTIONS]
BY_ID = {q.id: q for q in QUESTIONS}
assert len(BY_ID) == len(QUESTIONS), "duplicate question ids"
