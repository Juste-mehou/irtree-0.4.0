"""
irtree.model
============
A high-level, fluent model object for specifying and fitting an IRTree.

The functional API (``expand_data`` / ``make_node`` / ``build_default_priors`` /
``Constraints`` / ``irtree_fit``) stays the ground truth: this module is a thin,
validating facade over it. One mutable ``IRTree`` object owns the whole
specification, so nothing is passed twice and nothing can desync.

The six irreducible specification groups each have one setter:

    Tree        .tree(spec)
    Nodes       .nodes([...])          one node model per tree node
    Data        .data(responses, ...)  covariates declared ONCE, by name
    Priors      .prior(param, spec)    (or .priors(obj) to inject a built one)
    Constraints .share(...) / .correlate(...)   (or .constraints(obj))
    Run         .fit(...)              terminal; returns the IRTreeFit

Every configuring method returns ``self``, so the same object reads naturally in
either style:

    # statement style
    m = IRTree(tree=disengagement_tree(),
               nodes=[node("rasch", person_cov=["female", "escs"]),
                      node("2pl")])
    m.data(responses=Y, person_cov=cov_df, categories_start=1)
    m.prior("theta.correlation", LKJPrior(eta=2.0))
    m.share(b=[1, 2])
    fit = m.fit(chains=4, iters=3000, seed=42)

    # chained style (same object, same result)
    fit = (IRTree()
           .tree(disengagement_tree())
           .nodes([node("rasch", person_cov=["female", "escs"]), node("2pl")])
           .data(responses=Y, person_cov=cov_df, categories_start=1)
           .prior("theta.correlation", LKJPrior(eta=2.0))
           .share(b=[1, 2])
           .fit(chains=4, iters=3000, seed=42))

Cross-references are checked the moment both sides are known (a covariate named
on a node must be declared on the data; a node index in ``.share`` must be in
range), so errors point at the line that caused them rather than surfacing deep
in the sampler. ``.fit()`` runs the full check once more before building.

Node indices in ``.share`` / ``.correlate`` and in ``.prior(..., node=r)`` are
**1-based**, matching the rest of the package. ``theta`` correlation blocks use
1-based latent-dimension indices.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from irtree.constraints import Constraints
from irtree.data_prep import expand_data
from irtree.node_models import NODE_TYPES, NodeModel, make_node
from irtree.priors import Priors, build_default_priors
from irtree.tree_spec import IRTreeSpec

__all__ = ["IRTree", "node"]


# ---------------------------------------------------------------------------
# Friendly node constructor
# ---------------------------------------------------------------------------
def node(kind: str, *, person_cov=None, item_cov=None, pi_cov=None, **kwargs) -> NodeModel:
    """Build a node model by name, with short covariate keywords.

    ``node("2pl", person_cov=["female", "escs"])`` is
    ``make_node("2pl", person_covariates=["female", "escs"])``.  Any other
    keyword (``common_discrimination``, ``link``, ``discrimination``, a custom
    likelihood, ...) is passed straight through to :func:`make_node`.

    Covariates are referenced **by name** here; the names must be declared on
    the data via :meth:`IRTree.data`.  Bare integer indices are also accepted
    (and validated against the covariate count at attach time).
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
def _is_frame(obj) -> bool:
    """Duck-typed pandas DataFrame check (no pandas import at module load)."""
    return hasattr(obj, "columns") and hasattr(obj, "values") and hasattr(obj, "index")


def _split_cov(cov, what: str):
    """Normalise a covariate argument to ``(array2d, names)``.

    Accepts a DataFrame (names taken from columns), a ``(array, names)`` pair,
    or ``None``.  A bare 2-D array is rejected: a name is required so nodes can
    reference it.
    """
    if cov is None:
        return None, None
    if _is_frame(cov):
        names = [str(c) for c in cov.columns]
        return np.asarray(cov.values, dtype=float), names
    if isinstance(cov, tuple) and len(cov) == 2:
        arr, names = cov
        return np.asarray(arr, dtype=float), [str(n) for n in names]
    raise TypeError(
        f"{what} must be a DataFrame or an (array, names) pair so its columns "
        f"can be referenced by name; got {type(cov).__name__}."
    )


def _cov_refs(n: NodeModel, attr: str):
    """String covariate names referenced on a node for one role, or []."""
    refs = getattr(n, attr, None) or []
    return [r for r in refs if isinstance(r, str)]


def _cov_int_refs(n: NodeModel, attr: str):
    """Integer covariate indices referenced on a node for one role, or []."""
    refs = getattr(n, attr, None) or []
    return [int(r) for r in refs if not isinstance(r, str)]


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
        self._data = None                      # PreparedData once .data() runs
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
    def tree(self, spec: IRTreeSpec) -> "IRTree":
        """Set the tree specification (an :class:`IRTreeSpec`)."""
        if not isinstance(spec, IRTreeSpec):
            raise TypeError(f"tree must be an IRTreeSpec, got {type(spec).__name__}.")
        self.spec = spec
        self._check_node_count()
        return self

    # -- Nodes ------------------------------------------------------------
    def nodes(self, node_list: Sequence[NodeModel]) -> "IRTree":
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

    # -- Data -------------------------------------------------------------
    def data(
        self,
        responses,
        *,
        person_cov=None,
        item_cov=None,
        pi_cov=None,
        categories_start: int = 1,
        missing_codes: tuple = (99,),
    ) -> "IRTree":
        """Attach the response matrix and declare covariates once, by name.

        ``responses`` is a ``[persons x items]`` matrix of observed categories
        (array or DataFrame).  ``person_cov`` / ``item_cov`` / ``pi_cov`` are
        DataFrames (columns name the covariates) or ``(array, names)`` pairs.
        Those names are what nodes reference.

        ``categories_start`` defaults to 1 (categories coded 1..K, as in every
        tree in this package); pass 0 for 0-based codes.
        """
        if self.spec is None:
            raise RuntimeError("set the tree with .tree(...) before .data(...).")

        person_ids = item_ids = None
        if _is_frame(responses):
            person_ids = list(responses.index)
            item_ids = [str(c) for c in responses.columns]
            Y = np.asarray(responses.values, dtype=float)
        else:
            Y = np.asarray(responses, dtype=float)

        X, X_names = _split_cov(person_cov, "person_cov")
        Q, Q_names = _split_cov(item_cov, "item_cov")
        W, W_names = _split_cov(pi_cov, "pi_cov")

        self._cov_names = {
            "person": list(X_names or []),
            "item": list(Q_names or []),
            "pi": list(W_names or []),
        }

        self._data = expand_data(
            Y,
            self.spec,
            categories_start=categories_start,
            missing_codes=missing_codes,
            X=X, X_names=X_names,
            Q=Q, Q_names=Q_names,
            W=W, W_names=W_names,
            person_ids=person_ids,
            item_ids=item_ids,
        )
        self._check_cov_refs()
        return self

    # -- Priors -----------------------------------------------------------
    def prior(self, param: str, prior_spec, node: int | None = None, force: bool = False) -> "IRTree":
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

    def priors(self, priors_obj: Priors) -> "IRTree":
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
    def share(self, *, b=None, a=None, c=None, gamma=None) -> "IRTree":
        """Declare parameter sharing across nodes (chainable).

        Each argument is one group of 1-based node indices, e.g.
        ``share(b=[1, 2])`` makes nodes 1 and 2 share difficulties.  Call again
        to add more groups.
        """
        self._add_constraint_groups(self._share, {"b": b, "a": a, "c": c, "gamma": gamma})
        return self

    def correlate(self, *, theta=None, b=None, a=None) -> "IRTree":
        """Declare a correlation block (chainable).

        ``theta`` is a block of 1-based latent-dimension indices; ``b`` / ``a``
        are blocks of 1-based node indices whose difficulties / discriminations
        are correlated across nodes.
        """
        self._add_constraint_groups(self._corr, {"theta": theta, "b": b, "a": a}, theta_ok=True)
        return self

    def constraints(self, constraints_obj: Constraints) -> "IRTree":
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
        seed: int | None = 42,
        thin: int = 1,
        warm_start: bool = True,
        workers: int | None = None,
        progress: bool = True,
        print_every: int | None = None,
        **fit_kwargs,
    ):
        """Validate, assemble, and run the sampler; return the ``IRTreeFit``.

        ``warmup`` is ``"evidence"`` (adaptive, the default) or an int for a
        fixed warm-up length.  Remaining keyword arguments pass through to
        :func:`irtree.irtree_fit`.
        """
        from irtree.fit import irtree_fit  # local import: fit pulls heavier deps

        self.validate()

        if isinstance(warmup, str):
            warmup_mode, n_warmup = warmup, 0
        else:
            warmup_mode, n_warmup = "fixed", int(warmup)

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
            seed=seed,
            thin_by=thin,
            warm_start=warm_start,
            max_workers=workers,
            progress=progress,
            print_every=print_every,
            **fit_kwargs,
        )

    # -- Validation -------------------------------------------------------
    def validate(self) -> "IRTree":
        """Run every cross-check; raise on the first problem. Returns self."""
        if self.spec is None:
            raise RuntimeError("no tree set: call .tree(...).")
        if self.node_models is None:
            raise RuntimeError("no node models set: call .nodes(...).")
        if self._data is None:
            raise RuntimeError("no data set: call .data(...).")
        self._check_node_count(strict=True)
        self._check_cov_refs(strict=True)
        # building priors/constraints runs their own validation
        self._build_priors()
        self._build_constraints()
        return self

    # -- internals --------------------------------------------------------
    def _check_node_count(self, strict: bool = False) -> None:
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
        """Every string covariate named on a node must be declared on the data."""
        if self.node_models is None:
            return
        have_data = self._data is not None
        roles = [("person_covariates", "person"), ("item_covariates", "item"),
                 ("pi_covariates", "pi")]
        for r, nd in enumerate(self.node_models, start=1):
            for attr, role in roles:
                names = _cov_refs(nd, attr)
                if names and not have_data and not strict:
                    continue  # can't check names until data arrives
                declared = self._cov_names.get(role, [])
                missing = [nm for nm in names if nm not in declared]
                if missing and (have_data or strict):
                    raise ValueError(
                        f"node {r} references {role} covariate(s) {missing} not "
                        f"declared on the data (declared: {declared or 'none'}). "
                        f"Add them in .data({role}_cov=...) or fix the name."
                    )
                # integer index refs: range-check against declared count
                idxs = _cov_int_refs(nd, attr)
                if idxs and have_data:
                    k = len(declared)
                    bad = [i for i in idxs if not (0 <= i < k)]
                    if bad:
                        raise ValueError(
                            f"node {r} references {role} covariate index(es) {bad} "
                            f"but only {k} {role} covariate(s) are declared."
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
