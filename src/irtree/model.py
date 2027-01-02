"""
irtree.model
============
A high-level, fluent model object for specifying and fitting an IRTree.

The functional API (``load_data`` / ``make_node`` / ``build_default_priors`` /
``Constraints`` / ``irtree_fit``) stays the ground truth: this module is a thin,
validating facade over it.  One mutable ``IRTree`` object owns the whole
specification, so nothing is passed twice and nothing can desync.

The six specification groups of the questionnaire (``docs/questionnaire.md``)
each have one setter:

    Tree        .tree(spec)
    Data        .data(responses, categories_start=..., ...)   same arguments as load_data
    Nodes       .nodes([...])          one node model per tree node
    Priors      .prior(param, spec, node=None)   (or .priors(obj) to inject one)
    Constraints .share(...) / .correlate(...)    (or .constraints(obj))
    Run         .fit(...)              terminal; returns the IRTreeFit

Every configuring method returns ``self``, so the same object reads naturally in
either style:

    # statement style
    m = IRTree(tree=disengagement_tree(),
               nodes=[node("rasch", person_cov=["female", "escs"]),
                      node("2pl")])
    m.data("responses.csv", categories_start=1, person_id="id",
           person_covariates="persons.csv")
    m.prior("theta.correlation", LKJPrior(eta=2.0))
    fit = m.fit(chains=4, iters=3000, seed=42)

    # chained style (same object, same result)
    fit = (IRTree()
           .tree(disengagement_tree())
           .nodes([node("rasch", person_cov=["female", "escs"]), node("2pl")])
           .data("responses.csv", categories_start=1, person_id="id",
                 person_covariates="persons.csv")
           .prior("theta.correlation", LKJPrior(eta=2.0))
           .fit(chains=4, iters=3000, seed=42))

``.data()`` goes through :func:`irtree.load_data`, so responses and covariate
tables are joined by person and item id (never by row order), long or wide
layouts, formulas and centering all work, and ``categories_start`` is required
exactly as there.  An already expanded ``PreparedData`` (for example from
``expand_data`` on NumPy arrays) can be passed instead.

Cross-references are checked the moment both sides are known (a covariate named
on a node must exist in the data; a node index in ``.share`` must be in range),
so errors point at the line that caused them rather than surfacing deep in the
sampler.  ``.fit()`` runs the full check once more before building.

Node indices in ``.share`` / ``.correlate`` and in ``.prior(..., node=r)`` are
**1-based**, matching the rest of the package.  ``theta`` correlation blocks use
1-based latent-dimension indices.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from irtree.constraints import Constraints, check_dimension_links
from irtree.data_prep import PreparedData
from irtree.mcmc_sampler import _check_correlation_priors, _effective_priors
from irtree.node_models import NODE_TYPES, NodeModel, make_node
from irtree.priors import Priors, build_default_priors
from irtree.tree_spec import IRTreeSpec

__all__ = ["IRTree", "node"]

# irtree_fit keyword names that .fit() exposes under shorter names.
_RENAMED_FIT_ARGS = {
    "n_iter": "iters", "n_chains": "chains", "thin_by": "thin",
    "max_workers": "workers", "warmup_mode": "warmup",
}


# ---------------------------------------------------------------------------
# Friendly node constructor
# ---------------------------------------------------------------------------
def node(kind: str, *, person_cov=None, item_cov=None, pi_cov=None, **kwargs) -> NodeModel:
    """Build a node model by name, with short covariate keywords.

    ``node("2pl", person_cov=["female", "escs"])`` is
    ``make_node("2pl", person_covariates=["female", "escs"])``.  Any other
    keyword (``common_discrimination``, ``discrimination``, ``n_outcomes``,
    ``pseudo_item_outcomes``, ...) is passed straight through to
    :func:`make_node`.

    Covariates are referenced **by name** here; the names must exist in the
    data attached with :meth:`IRTree.data` (column names of the covariate
    tables).  Integer indices are also accepted (and range-checked when the
    data arrive), and ``True`` takes every covariate of that kind.
    """
    if kind not in NODE_TYPES:
        raise ValueError(
            f"unknown node kind {kind!r}. Available: {sorted(NODE_TYPES)}"
        )
    if person_cov is not None:
        kwargs["person_covariates"] = person_cov
    if item_cov is not None:
        kwargs["item_covariates"] = item_cov
    if pi_cov is not None:
        kwargs["pi_covariates"] = pi_cov
    return make_node(kind, **kwargs)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _cov_refs(n: NodeModel, attr: str) -> list:
    """Covariate names and indices a node lists for one role; [] when it uses
    none (None or False) or all of them (True)."""
    refs = getattr(n, attr, None)
    return [] if refs is None or isinstance(refs, bool) else list(refs)


# ---------------------------------------------------------------------------
# The model object
# ---------------------------------------------------------------------------
class IRTree:
    """A mutable IRTree specification assembled through chainable setters.

    See the module docstring for the full example.  Construct empty and chain,
    or pass ``tree=`` and ``nodes=`` up front; either way the object owns every
    group and :meth:`fit` turns it into a fitted result.
    """

    def __init__(self, tree: IRTreeSpec | None = None, nodes: Sequence[NodeModel] | None = None):
        self.spec: IRTreeSpec | None = None
        self.node_models: list[NodeModel] | None = None
        self._data: PreparedData | None = None
        self._cov_names: dict[str, list[str]] = {"person": [], "item": [], "pi": []}
        # priors: either injected (self._priors_obj) or built from pending ops
        self._priors_obj: Priors | None = None
        self._pending_priors: list[tuple[str, Any, int | None, bool]] = []
        # constraints: either injected or accumulated from .share/.correlate
        self._constraints_obj: Constraints | None = None
        self._share: dict[str, list[list[int]]] = {"b": [], "a": [], "c": [], "gamma": []}
        self._corr: dict[str, list[list[int]]] = {"theta": [], "b": [], "a": []}

        if tree is not None:
            self.tree(tree)
        if nodes is not None:
            self.nodes(nodes)

    # -- Tree -------------------------------------------------------------
    def tree(self, spec: IRTreeSpec) -> IRTree:
        """Set the tree specification (an :class:`IRTreeSpec`).

        Replacing the tree discards data already attached, because the data
        were expanded with the previous tree; call :meth:`data` again.
        """
        if not isinstance(spec, IRTreeSpec):
            raise TypeError(f"tree must be an IRTreeSpec, got {type(spec).__name__}.")
        if self._data is not None and spec is not self.spec:
            self._data = None
            self._cov_names = {"person": [], "item": [], "pi": []}
        self.spec = spec
        self._check_node_count()
        return self

    # -- Data -------------------------------------------------------------
    def data(self, responses, *, categories_start: int | None = None, **load_kwargs) -> IRTree:
        """Attach the responses and covariate tables through :func:`load_data`.

        Takes the same arguments as :func:`irtree.load_data` except ``spec``,
        which comes from :meth:`tree`: ``categories_start`` (required: 1 for
        codes 1..K, 0 for 0..K-1), ``person_id``, ``item_id``,
        ``response_col``, ``responses_layout``, ``item_columns``,
        ``person_covariates``, ``item_covariates``, ``cell_covariates``,
        ``roles``, ``formulas``, ``missing_codes``,
        ``covariate_missing_codes``, ``center``, ``scale``, ``verbose``.
        Covariate tables are joined to the responses by id, and their column
        names are what nodes reference.

        ``responses`` may instead be an already expanded ``PreparedData``
        (e.g. from :func:`expand_data` on NumPy arrays); then no other
        argument applies.
        """
        if self.spec is None:
            raise RuntimeError("set the tree with .tree(...) before .data(...).")
        if isinstance(responses, PreparedData):
            if categories_start is not None or load_kwargs:
                raise TypeError(
                    "responses is an already expanded PreparedData; "
                    "categories_start and the load_data options do not apply "
                    "to it (they were applied when it was built)."
                )
            if responses.n_nodes != self.spec.n_nodes:
                raise ValueError(
                    f"the PreparedData has {responses.n_nodes} node(s) but the "
                    f"tree has {self.spec.n_nodes}; expand it with this tree."
                )
            prepared = responses
        else:
            if "spec" in load_kwargs:
                raise TypeError("spec comes from .tree(...); do not pass it to .data(...).")
            from irtree.ingest import load_data  # lazy: keeps pandas out of `import irtree`
            prepared = load_data(
                responses, spec=self.spec, categories_start=categories_start, **load_kwargs
            )

        self._data = prepared
        self._cov_names = {
            "person": list(prepared.X_names or []),
            "item": list(prepared.Q_names or []),
            "pi": list(prepared.W_names or []),
        }
        self._check_cov_refs()
        return self

    # -- Nodes ------------------------------------------------------------
    def nodes(self, node_list: Sequence[NodeModel]) -> IRTree:
        """Set the node models (one per tree node, in node order)."""
        node_list = list(node_list)
        for i, nd in enumerate(node_list):
            if not isinstance(nd, NodeModel):
                raise TypeError(
                    f"nodes[{i}] must be a NodeModel (try irtree.node(...)), "
                    f"got {type(nd).__name__}."
                )
        self.node_models = node_list
        self._check_node_count()
        self._check_cov_refs()
        return self

    # -- Priors -----------------------------------------------------------
    def prior(self, param: str, prior_spec, node: int | None = None, force: bool = False) -> IRTree:
        """Override one prior (chainable). Thin wrapper over ``Priors.set``.

        ``param`` is a parameter role (``"b"``, ``"a"``, ``"theta.correlation"``,
        ...); ``node`` is a 1-based node index for a node-level override, or
        ``None`` for type-level.  Calls are replayed onto freshly built default
        priors, so order does not matter and defaults for other parameters stay
        intact.
        """
        if self._priors_obj is not None:
            raise RuntimeError(
                "priors were injected with .priors(...); use that object's "
                ".set(...) instead of .prior(...)."
            )
        if node is not None and self.node_models is not None:
            self._check_node_index(node, "prior node=")
        self._pending_priors.append((param, prior_spec, node, force))
        return self

    def priors(self, priors_obj: Priors) -> IRTree:
        """Inject a fully built :class:`Priors` object (escape hatch).

        Mutually exclusive with :meth:`prior`.
        """
        if self._pending_priors:
            raise RuntimeError(
                "cannot inject .priors(...) after .prior(...) calls; pick one."
            )
        if not isinstance(priors_obj, Priors):
            raise TypeError(f"priors must be a Priors object, got {type(priors_obj).__name__}.")
        self._priors_obj = priors_obj
        return self

    # -- Constraints ------------------------------------------------------
    def share(self, *, b=None, a=None, c=None, gamma=None) -> IRTree:
        """Declare parameter sharing across nodes (chainable).

        Each argument is one group of 1-based node indices, e.g.
        ``share(b=[1, 2])`` makes nodes 1 and 2 share difficulties.  Call again
        to add more groups.
        """
        self._add_constraint_groups(self._share, {"b": b, "a": a, "c": c, "gamma": gamma})
        return self

    def correlate(self, *, theta=None, b=None, a=None) -> IRTree:
        """Declare a correlation block (chainable).

        ``theta`` is a block of 1-based latent-dimension indices; ``b`` / ``a``
        are blocks of 1-based node indices whose difficulties / discriminations
        are correlated across nodes.  The block's prior is set with
        ``.prior("theta.correlation" | "b.correlation" | "a.correlation", ...)``.
        """
        self._add_constraint_groups(self._corr, {"theta": theta, "b": b, "a": a}, theta_ok=True)
        return self

    def constraints(self, constraints_obj: Constraints) -> IRTree:
        """Inject a fully built :class:`Constraints` object (escape hatch).

        Mutually exclusive with :meth:`share` / :meth:`correlate`.
        """
        if any(self._share.values()) or any(self._corr.values()):
            raise RuntimeError(
                "cannot inject .constraints(...) after .share(...)/.correlate(...); pick one."
            )
        if not isinstance(constraints_obj, Constraints):
            raise TypeError(
                f"constraints must be a Constraints object, got {type(constraints_obj).__name__}."
            )
        self._constraints_obj = constraints_obj
        return self

    # -- Build (no fit) ---------------------------------------------------
    def build(self) -> dict:
        """Assemble and fully validate the spec; return the pieces as a dict.

        Useful for inspection and testing without running the sampler.  Keys:
        ``data``, ``spec``, ``node_models``, ``priors``, ``constraints``.
        """
        self.validate()
        return {
            "data": self._data,
            "spec": self.spec,
            "node_models": self.node_models,
            "priors": self._build_priors(),
            "constraints": self._build_constraints(),
        }

    # -- Run (terminal) ---------------------------------------------------
    def fit(
        self,
        *,
        chains: int = 4,
        iters: int = 2000,
        warmup: str | int = "evidence",
        n_warmup: int = 0,
        min_keep: int | None = None,
        seed: int | None = 42,
        thin: int = 1,
        warm_start: bool = True,
        starts: str = "spread",
        chain_dtype: str = "float32",
        workers: int | None = None,
        progress: bool = True,
        print_every: int | None = None,
        **fit_kwargs,
    ):
        """Validate, assemble, and run the sampler; return the ``IRTreeFit``.

        ``warmup`` is ``"evidence"`` (adaptive, the default), ``"fixed"``, or
        an int as a shortcut for ``"fixed"`` with that many warm-up
        iterations.  ``n_warmup`` has the meaning it has in
        :func:`irtree.irtree_fit` for the chosen mode (evidence mode: an
        optional cap, or the burn-in of a model with nothing to tune; fixed
        mode: the warm-up length).  ``min_keep`` is the evidence-mode number of kept
        draws per chain.  ``starts="spread"`` gives every chain after the
        first its own starting values (``"same"``: one set for all).  Remaining keyword arguments pass through to
        :func:`irtree.irtree_fit`.
        """
        from irtree.fit import irtree_fit  # local import: fit pulls heavier deps

        clash = sorted(set(fit_kwargs) & set(_RENAMED_FIT_ARGS))
        if clash:
            hints = ", ".join(f"{k} -> {_RENAMED_FIT_ARGS[k]}=" for k in clash)
            raise TypeError(f".fit() uses shorter names for these arguments: {hints}")

        if isinstance(warmup, bool) or not isinstance(warmup, (str, int)):
            raise TypeError("warmup must be 'evidence', 'fixed' or an int.")
        if isinstance(warmup, str):
            if warmup not in ("evidence", "fixed"):
                raise ValueError(f"warmup must be 'evidence', 'fixed' or an int; got {warmup!r}.")
            warmup_mode = warmup
        else:
            if n_warmup:
                raise ValueError(
                    "give the fixed warm-up length once: warmup=<int>, or "
                    "warmup='fixed' with n_warmup=<int>."
                )
            warmup_mode, n_warmup = "fixed", int(warmup)

        self.validate()
        return irtree_fit(
            self._data,
            self.spec,
            self.node_models,
            priors=self._build_priors(),
            constraints=self._build_constraints(),
            n_iter=iters,
            n_chains=chains,
            warmup_mode=warmup_mode,
            n_warmup=n_warmup,
            min_keep=min_keep,
            seed=seed,
            thin_by=thin,
            warm_start=warm_start,
            starts=starts,
            chain_dtype=chain_dtype,
            max_workers=workers,
            progress=progress,
            print_every=print_every,
            **fit_kwargs,
        )

    # -- Validation -------------------------------------------------------
    def validate(self) -> IRTree:
        """Run every cross-check; raise on the first problem. Returns self."""
        if self.spec is None:
            raise RuntimeError("no tree set: call .tree(...).")
        if self.node_models is None:
            raise RuntimeError("no node models set: call .nodes(...).")
        if self._data is None:
            raise RuntimeError("no data set: call .data(...).")
        self._check_node_count()
        check_dimension_links(self.spec, self.node_models)
        self._check_cov_refs(strict=True)
        # building priors/constraints runs their own validation
        priors = self._build_priors()
        constraints = self._build_constraints()
        # one prior per shared parameter; correlation priors that fit their blocks
        if priors is not None:
            R = len(self.node_models)
            _check_correlation_priors(_effective_priors(priors, constraints, R), constraints, R)
        return self

    # -- internals --------------------------------------------------------
    def _check_node_count(self) -> None:
        if self.spec is None or self.node_models is None:
            return
        n_tree = self.spec.n_nodes
        n_mod = len(self.node_models)
        if n_mod != n_tree:
            raise ValueError(
                f"tree has {n_tree} node(s) but {n_mod} node model(s) were given; "
                f"supply exactly one model per node."
            )

    def _check_node_index(self, r: int, where: str) -> None:
        if self.node_models is None:
            return
        n = len(self.node_models)
        if not (1 <= r <= n):
            raise ValueError(f"{where}{r} out of range; nodes are 1..{n} (1-based).")

    def _check_cov_refs(self, strict: bool = False) -> None:
        """Every covariate named on a node must exist in the attached data."""
        if self.node_models is None:
            return
        have_data = self._data is not None
        if not have_data and not strict:
            return  # names can only be checked once the data arrive
        roles = [("person_covariates", "person", "person_covariates", "X"),
                 ("item_covariates", "item", "item_covariates", "Q"),
                 ("pi_covariates", "pi", "cell_covariates", "W")]
        for r, nd in enumerate(self.node_models, start=1):
            for attr, role, data_arg, matrix in roles:
                declared = self._cov_names.get(role, [])
                # Counted on the data: arrays given to expand_data may have no names.
                values = getattr(self._data, matrix, None)
                k = 0 if values is None else values.shape[-1]
                if getattr(nd, attr, None) is True and k == 0:
                    raise ValueError(
                        f"node {r} uses every {role} covariate ({attr}=True), but the "
                        f"data have none. Add them through .data({data_arg}=...)."
                    )
                refs = _cov_refs(nd, attr)
                missing = [nm for nm in refs if isinstance(nm, str) and nm not in declared]
                if missing:
                    raise ValueError(
                        f"node {r} references {role} covariate(s) {missing} not "
                        f"found in the data (available: {declared or 'none'}). "
                        f"Add them through .data({data_arg}=...) or fix the name."
                    )
                bad = [int(i) for i in refs if not isinstance(i, str) and not (0 <= int(i) < k)]
                if bad:
                    raise ValueError(
                        f"node {r} references {role} covariate index(es) {bad} "
                        f"but only {k} {role} covariate(s) are in the data."
                    )

    def _add_constraint_groups(self, store, groups: dict, theta_ok: bool = False) -> None:
        for key, grp in groups.items():
            if grp is None:
                continue
            grp = [int(x) for x in grp]
            if len(grp) < 2:
                raise ValueError(
                    f"{key} group must name at least two members, got {grp}."
                )
            if key == "theta":
                self._check_theta_block(grp)
            else:
                for r in grp:
                    self._check_node_index(r, f"share/correlate {key}=")
            store[key].append(grp)

    def _check_theta_block(self, grp) -> None:
        if self.spec is None:
            return
        d = getattr(self.spec, "n_latent_dims", None) or self.spec.n_nodes
        bad = [i for i in grp if not (1 <= i <= d)]
        if bad:
            raise ValueError(
                f"correlate(theta=...) index(es) {bad} out of range; latent "
                f"dimensions are 1..{d} (1-based)."
            )

    def _build_priors(self) -> Priors | None:
        if self._priors_obj is not None:
            return self._priors_obj
        if not self._pending_priors:
            return None  # irtree_fit builds defaults itself
        priors = build_default_priors(self.spec, self.node_models)
        for param, spec, nd, force in self._pending_priors:
            priors.set(param, spec, node=nd, force=force)
        return priors

    def _build_constraints(self) -> Constraints | None:
        if self._constraints_obj is not None:
            self._constraints_obj.validate(self.spec, self.node_models)
            return self._constraints_obj
        if not any(self._share.values()) and not any(self._corr.values()):
            return None
        cons = Constraints(
            b_shared=list(self._share["b"]),
            a_shared=list(self._share["a"]),
            c_shared=list(self._share["c"]),
            gamma_shared=list(self._share["gamma"]),
            theta_corr=list(self._corr["theta"]),
            b_corr=list(self._corr["b"]),
            a_corr=list(self._corr["a"]),
        )
        cons.validate(self.spec, self.node_models)
        return cons

    # -- introspection ----------------------------------------------------
    def __repr__(self) -> str:
        def mark(ok):
            return "set" if ok else "—"
        n_tree = self.spec.n_nodes if self.spec is not None else "?"
        n_mod = len(self.node_models) if self.node_models is not None else "?"
        cov = ", ".join(
            f"{k}:{len(v)}" for k, v in self._cov_names.items() if v
        ) or "none"
        n_priors = ("injected" if self._priors_obj is not None
                    else len(self._pending_priors))
        n_cons = ("injected" if self._constraints_obj is not None
                  else sum(len(v) for v in self._share.values())
                       + sum(len(v) for v in self._corr.values()))
        return (
            f"IRTree(tree={mark(self.spec is not None)} [{n_tree} nodes], "
            f"nodes={n_mod}, data={mark(self._data is not None)} "
            f"[cov {cov}], prior_overrides={n_priors}, "
            f"constraint_groups={n_cons})"
        )
