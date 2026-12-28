"""
irtree._chain_reader
====================
Reads one stored draw back into the quantities the likelihood needs.

A chain row is a flat vector.  ``ChainReader`` finds, once, the columns of
every node's item parameters, of each latent dimension's traits and
covariance, and of the covariate coefficients and imputed covariate values,
using the names the sampler gave them.  It then rebuilds, for any row:

* ``node_params(row, r)``    the b, a, c of node r;
* ``cov_params(row)``        the coefficient and covariate arrays that
                             ``mcmc_sampler._node_offset`` reads;
* ``offset(r, params)``      node r's covariate offset [P, I];
* ``sigma(row)``             the trait covariance matrix [D, D].

Both the conditional log-likelihood (``posterior._pointwise_log_lik_fast``)
and the marginal one (``irtree.marginal``) are built on it, so they use the
same linear predictor as the sampler.  A node whose columns cannot be found
raises an error instead of being skipped.
"""

from __future__ import annotations

import numpy as np


def _node_label(nodes_0based) -> str:
    return "&".join(str(r + 1) for r in sorted(nodes_0based))


class ChainReader:
    """Column lookups for one fitted model; see the module docstring.

    Parameters
    ----------
    param_names : list[str]
        The chain's column names.
    data : PreparedData
    node_models : list[NodeModel]
    spec : IRTreeSpec or None
        The tree used for the fit (shared latent dimensions).
    constraints : Constraints or None
        The constraints used for the fit (shared parameter groups, trait
        correlation blocks).
    priors : Priors or None
        Needed only by ``sigma`` (a fixed, non-zero trait correlation) and by
        ``x_missing_prior``.  None means the package defaults.
    """

    def __init__(self, param_names, data, node_models, spec=None, constraints=None,
                 priors=None):
        from irtree.constraints import NO_CONSTRAINTS
        from irtree.data_prep import resolve_covariate_indices
        from irtree.mcmc_sampler import covariate_column_names

        self.data = data
        self.node_models = node_models
        self.spec = spec
        self.constraints = constraints
        self.priors = priors
        self.param_names = list(param_names)
        P, I, R = data.n_persons, data.n_items, data.n_nodes
        self.P, self.I, self.R = P, I, R
        name_to_col = {name: idx for idx, name in enumerate(self.param_names)}
        self._name_to_col = name_to_col

        # ---- latent dimensions --------------------------------------------
        # Node r is driven by dimension node_to_dim[r]; theta and sigma2
        # columns are named after the nodes of the dimension.
        if spec is not None and getattr(spec, "dim_to_nodes", None) is not None:
            self.dim_to_nodes = [list(g) for g in spec.dim_to_nodes]
        else:
            self.dim_to_nodes = [[r] for r in range(R)]
        self.D = len(self.dim_to_nodes)
        self.node_to_dim = [None] * R
        for d, nodes in enumerate(self.dim_to_nodes):
            for r in nodes:
                self.node_to_dim[r] = d

        self.theta_cols = []
        for d in range(self.D):
            label = _node_label(self.dim_to_nodes[d])
            cols = [name_to_col.get(f"theta_{label}_{p}") for p in range(1, P + 1)]
            self.theta_cols.append(cols if all(c is not None for c in cols) else None)

        # ---- item parameters: the representative columns of each group ----
        con = constraints if constraints is not None else NO_CONSTRAINTS
        b_groups, b_n2g = con.b_groups_for(R), con.b_node_to_group_for(R)
        a_groups, a_n2g = con.a_groups_for(R), con.a_node_to_group_for(R)
        c_groups, c_n2g = con.c_groups_for(R), con.c_node_to_group_for(R)

        def _b_cols(r, nm):
            """Chain columns of node r's b block, in the sampler's layout."""
            group_label = _node_label(b_groups[b_n2g[r]])
            if getattr(nm, "is_mixed", False):
                bin_set = set(np.asarray(nm.bin_idx).tolist())
                keys = []
                for i in range(I):
                    if i in bin_set:
                        keys.append(f"b_{group_label}_{i + 1}")
                    else:
                        keys.extend(f"b_{group_label}_{i + 1}_tau{k}"
                                    for k in range(1, nm.M_poly))
            elif nm.n_outcomes > 2:
                keys = [f"b_{group_label}_{i}_thresh_{k}"
                        for i in range(1, I + 1) for k in range(1, nm.n_outcomes)]
            else:
                keys = [f"b_{group_label}_{i}" for i in range(1, I + 1)]
            cols = [name_to_col.get(k) for k in keys]
            return cols if all(c is not None for c in cols) else None

        def _item_cols(prefix, groups, n2g, r):
            group_label = _node_label(groups[n2g[r]])
            cols = [name_to_col.get(f"{prefix}_{group_label}_{i}") for i in range(1, I + 1)]
            return cols if all(c is not None for c in cols) else None

        # A node that cannot be resolved is an error: skipping it would
        # silently drop its likelihood.
        self.node_cols = []
        for r, nm in enumerate(node_models):
            th_cols, bc = self.theta_cols[self.node_to_dim[r]], _b_cols(r, nm)
            if th_cols is None or bc is None:
                raise ValueError(
                    f"Node {r + 1}: cannot find its theta/b columns in the chain "
                    f"(spec/constraints must be the ones used for the fit).")
            ac = _item_cols("a", a_groups, a_n2g, r) if nm.has_discrimination else None
            cc = _item_cols("c", c_groups, c_n2g, r) if nm.has_guessing else None
            if (nm.has_discrimination and ac is None) or (nm.has_guessing and cc is None):
                raise ValueError(f"Node {r + 1}: cannot find its a/c columns in the chain.")
            self.node_cols.append((th_cols, bc, ac, cc))

        # ---- covariates: the sampler's own index and column names ---------
        self.cov_index = resolve_covariate_indices(node_models, data, spec=spec,
                                                   constraints=constraints)
        self.coef_cols = {}
        for kind, blocks in covariate_column_names(self.cov_index, data).items():
            cols_k = []
            for names_g in blocks:
                cg = [name_to_col.get(n) for n in names_g]
                if any(c is None for c in cg):
                    raise ValueError(
                        f"Cannot find covariate columns {names_g} in the chain.")
                cols_k.append(cg)
            self.coef_cols[kind] = cols_k
        self.any_cov = any(len(v) for v in self.coef_cols.values())

        def _missing_cols(prefix, units, feat_obs):
            out = []
            for u in units:
                u = tuple(int(x) for x in np.atleast_1d(u))
                fm = np.where(~feat_obs[u])[0]
                tag = "_".join(str(x + 1) for x in u)
                cs = [name_to_col.get(f"{prefix}_{tag}_{k + 1}") for k in fm]
                if any(c is None for c in cs):
                    raise ValueError(f"Cannot find {prefix} columns for unit {tag}.")
                out.append((u, fm, cs))
            return out

        self.miss_X = (_missing_cols("X_missing", np.where(~data.X_observed)[0],
                                     data.X_feature_observed)
                       if data.X is not None and data.n_missing_X > 0 else [])
        self.miss_Q = (_missing_cols("Q_missing", np.where(~data.Q_observed)[0],
                                     data.Q_feature_observed)
                       if data.Q is not None and data.n_missing_Q > 0 else [])
        self.miss_W = (_missing_cols("W_missing", np.argwhere(~data.W_observed),
                                     data.W_feature_observed)
                       if data.W is not None and data.n_missing_W > 0 else [])

        self._sigma_plan = None

    # ------------------------------------------------------------------
    # Item parameters
    # ------------------------------------------------------------------
    def _b_value(self, nm, row):
        """Rebuild node b from one draw's b columns (plain array or NodeBParams)."""
        I = self.I
        if getattr(nm, "is_mixed", False):
            from irtree.node_models import NodeBParams
            bin_set = set(np.asarray(nm.bin_idx).tolist())
            b_bin, b_poly, pos = [], [], 0
            for i in range(I):
                if i in bin_set:
                    b_bin.append(row[pos])
                    pos += 1
                else:
                    b_poly.append(row[pos:pos + nm.M_poly - 1])
                    pos += nm.M_poly - 1
            return NodeBParams(b_binary=np.asarray(b_bin), b_poly=np.asarray(b_poly),
                               bin_idx=nm.bin_idx, poly_idx=nm.poly_idx,
                               M_poly=nm.M_poly)
        if nm.n_outcomes > 2:
            return row.reshape(I, nm.n_outcomes - 1)
        return row

    def node_params(self, row, r):
        """(b, a, c) of node r at the draw ``row``; a and c are None if absent."""
        nm = self.node_models[r]
        _th, bc, ac, cc = self.node_cols[r]
        return (self._b_value(nm, row[bc]),
                row[ac] if ac is not None else None,
                row[cc] if cc is not None else None)

    # ------------------------------------------------------------------
    # Covariates
    # ------------------------------------------------------------------
    def _filled(self, M, miss, row):
        if M is None or not miss:
            return M
        M = M.copy()
        for u, fm, cs in miss:
            M[u + (fm,)] = row[cs]
        return M

    def cov_params(self, row, impute_X: bool = True):
        """The dict ``_node_offset`` reads, at the draw ``row`` (None without
        covariates).  Missing covariate values are filled with the draw's
        imputed values; with ``impute_X=False`` the missing person covariate
        values stay at 0, so they add nothing to the offset.
        """
        if not self.any_cov:
            return None
        d = self.data
        return {
            "beta":  [row[c] for c in self.coef_cols["beta"]],
            "kappa": [row[c] for c in self.coef_cols["kappa"]],
            "gamma": [row[c] for c in self.coef_cols["gamma"]],
            "X_working": self._filled(d.X, self.miss_X, row) if impute_X else d.X,
            "Q_working": self._filled(d.Q, self.miss_Q, row),
            "W_working": self._filled(d.W, self.miss_W, row),
        }

    def offset(self, r, params):
        """Covariate offset [P, I] of node r, or None."""
        if params is None:
            return None
        from irtree.mcmc_sampler import _node_offset
        return _node_offset(r, params, self.cov_index, self.data)

    def x_missing_prior(self) -> tuple[float, float]:
        """(mean, variance) of the fixed normal prior of a missing person
        covariate value."""
        if self.priors is None:
            return 0.0, 1.0
        pr = self.priors.resolve("X_missing", None)
        return float(pr.mean), float(pr.variance)

    # ------------------------------------------------------------------
    # Trait covariance
    # ------------------------------------------------------------------
    def _plan_sigma(self):
        """Find the columns that hold the trait variances and correlations."""
        from irtree.mcmc_sampler import _theta_corr_blocks
        from irtree.priors import FixedCorrelation

        D, n2c = self.D, self._name_to_col
        s2 = [n2c.get(f"sigma2_{_node_label(self.dim_to_nodes[d])}") for d in range(D)]
        if any(c is None for c in s2):
            raise ValueError("Cannot find the sigma2 columns in the chain.")
        blocks, pairs, tri = _theta_corr_blocks(self.constraints, D)
        iw = [n2c.get(f"Sigma_theta_{d1 + 1}_{d2 + 1}") for d1, d2 in tri]
        rho = [n2c.get(f"rho_{d1 + 1}_{d2 + 1}") for d1, d2 in pairs]
        fixed = np.eye(D)
        if tri and all(c is not None for c in iw):
            kind = "invwishart"
        elif pairs and all(c is not None for c in rho):
            kind = "rho"
        else:
            # No correlation column: the correlation is fixed by its prior.
            kind = "fixed"
            spec_c = (self.priors.resolve("theta.correlation", None)
                      if self.priors is not None else None)
            if isinstance(spec_c, FixedCorrelation):
                if np.isscalar(spec_c.rho):
                    for d1, d2 in pairs:
                        fixed[d1, d2] = fixed[d2, d1] = float(spec_c.rho)
                else:
                    fixed = np.asarray(spec_c.rho, dtype=float)
            elif D > 1 and spec_c is not None:
                raise ValueError(
                    "Cannot find the trait correlation columns (rho_* or "
                    "Sigma_theta_*) in the chain.")
        self._sigma_plan = dict(kind=kind, s2=s2, pairs=pairs, tri=tri, iw=iw, rho=rho,
                                fixed=fixed,
                                in_block={d for b in blocks for d in b})

    def sigma(self, row) -> np.ndarray:
        """Trait covariance matrix [D, D] at the draw ``row``."""
        if self._sigma_plan is None:
            self._plan_sigma()
        pl, D = self._sigma_plan, self.D
        s2 = np.asarray(row[pl["s2"]], dtype=float)
        if pl["kind"] == "invwishart":
            # Blocks hold covariances; dimensions outside every block keep
            # their own variance.
            S = np.zeros((D, D))
            for (d1, d2), c in zip(pl["tri"], pl["iw"], strict=True):
                S[d1, d2] = S[d2, d1] = row[c]
            for d in range(D):
                if d not in pl["in_block"]:
                    S[d, d] = s2[d]
            return S
        C = pl["fixed"].copy()
        if pl["kind"] == "rho":
            C = np.eye(D)
            for (d1, d2), c in zip(pl["pairs"], pl["rho"], strict=True):
                C[d1, d2] = C[d2, d1] = row[c]
        sd = np.sqrt(s2)
        return C * np.outer(sd, sd)
