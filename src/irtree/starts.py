"""Spread starting values for the chains after the first.

WHY
===
R-hat compares the variance between chains with the variance within them.  It
shows that the chains have not forgotten where they started only if they
started in different places, further apart than the posterior is wide.  Chains
that start from the same values and move slowly look alike long before they
have converged.

Two limits on the spread:

* wide enough on the quantities that many observations share (the level of a
  node, the scale of a dimension, correlations, coefficients), because these
  are the directions in which a chain moves slowly.  A single trait or
  location is redrawn quickly given the rest;
* inside the range of the probit scale where probabilities are not all near 0
  or 1.  Beyond it the likelihood is nearly flat, Metropolis-Hastings blocks
  stall, and the warm-up is spent travelling.  Draws from the priors would not
  respect this limit: a location mean from N(0, 5) can start at 4.

WHAT
====
Chain 1 keeps the values of ``mcmc_sampler._init_params``.  Each later chain
starts from these values moved at random (``spread_starts``):

traits             drawn from N(0, Sigma) at the chain's starting variances
                   and correlations
locations,         one shift per location group, N(0, SHIFT_SD^2), plus one per
thresholds         item, N(0, ITEM_SD^2).  The thresholds of an item move
                   together, so they stay ordered
location means     estimated: average of the starting locations (as in chain 1)
discriminations    times one log-normal factor per node and one per item
lower asymptotes   drawn from their Beta prior
variances          log-uniform on (1/VAR_FACTOR, VAR_FACTOR)
correlations       uniform on (-RHO_MAX, RHO_MAX), shrunk toward 0 until the
                   matrix is positive definite
coefficients       N(0, COEF_SD^2) per standard deviation of the covariate.
                   The locations absorb the mean of the covariate times the
                   coefficient, so an uncentered covariate does not move the
                   level of the node
missing covariate  drawn from their prior
values

Fixed parameters stay fixed, and a parameter with bounds stays inside them.
On a dimension of logit nodes without discriminations, whose unit is about 1.7
times larger, the shifts of the locations and the coefficients are multiplied
by 1.7.

The widths are judgment, checked by simulation: see the entry in CHANGELOG.md
and tests/test_starts.py.
"""

from __future__ import annotations

import math

import numpy as np

from irtree.priors import (
    BetaPrior,
    FixedCorrelation,
    HalfNormalPrior,
    InverseWishartPrior,
    InvGammaPrior,
    PriorSpec,
)

SHIFT_SD   = 0.5     # location shift shared by the items of a location group
ITEM_SD    = 0.25    # location shift of one item
A_NODE_SD  = 0.25    # log discrimination: factor shared by the items of a node
A_ITEM_SD  = 0.20    # log discrimination: factor of one item
VAR_FACTOR = 3.0     # estimated variances start between 1/3 and 3
RHO_MAX    = 0.5     # estimated correlations start between -0.5 and 0.5
COEF_SD    = 0.5     # coefficient per SD of its covariate
LOGIT_UNIT = 1.7


def _bounds(prior) -> tuple[float, float]:
    lo, hi = getattr(prior, "lower", None), getattr(prior, "upper", None)
    return (-math.inf if lo is None else float(lo)), (math.inf if hi is None else float(hi))


def _variance(rng) -> float:
    return float(np.exp(rng.uniform(-math.log(VAR_FACTOR), math.log(VAR_FACTOR))))


def _correlation(G: int, spec, rng) -> np.ndarray:
    """A random positive definite [G, G] correlation matrix."""
    C = np.eye(G)
    if G == 2:
        lo, hi = _bounds(spec)
        lo, hi = max(lo, -1.0), min(hi, 1.0)
        # (-RHO_MAX, RHO_MAX) if it meets the bounds, else the bounds themselves
        a, b = max(lo, -RHO_MAX), min(hi, RHO_MAX)
        if a >= b:
            a, b = lo, hi
        margin = 0.05 * (b - a)
        C[0, 1] = C[1, 0] = rng.uniform(a + margin, b - margin)
        return C
    iu = np.triu_indices(G, 1)
    off = np.zeros((G, G))
    off[iu] = rng.uniform(-RHO_MAX, RHO_MAX, size=len(iu[0]))
    off += off.T
    while np.linalg.eigvalsh(C + off)[0] < 0.1:
        off *= 0.8
    return C + off


def _covariance(G: int, spec, rng) -> tuple[np.ndarray, np.ndarray]:
    v = np.array([_variance(rng) for _ in range(G)])
    s = np.sqrt(v)
    return _correlation(G, spec, rng) * np.outer(s, s), v


def _column_stats(M, observed) -> tuple[np.ndarray, np.ndarray]:
    """Mean and SD of each covariate column over its observed values
    (SD 1 for a constant column)."""
    M = np.asarray(M, dtype=np.float64)
    flat = M.reshape(-1, M.shape[-1])
    if observed is not None:
        flat = np.where(np.asarray(observed).reshape(flat.shape), flat, np.nan)
    with np.errstate(invalid="ignore"):
        mean = np.array([np.nanmean(c) if np.isfinite(c).any() else 0.0 for c in flat.T])
        sd = np.array([np.nanstd(c) if np.isfinite(c).any() else 0.0 for c in flat.T])
    return mean, np.where(sd > 1e-12, sd, 1.0)


def spread_starts(params, data, node_models, priors, constraints, dim_to_nodes,
                  cov_index, rng) -> dict:
    """Move the starting values of ``_init_params`` at random, in place."""
    from irtree.mcmc_sampler import (
        NodeBParams,
        _b_mean_hyper,
        _b_slot,
        _b_var_hyper,
        _theta_corr_blocks,
    )

    P, I, R, D = data.n_persons, data.n_items, data.n_nodes, len(dim_to_nodes)
    node_to_dim = {r: d for d, nodes in enumerate(dim_to_nodes) for r in nodes}
    unit = [LOGIT_UNIT if all(not nm.augmentable and not nm.has_discrimination
                              for nm in (node_models[r] for r in nodes)) else 1.0
            for nodes in dim_to_nodes]

    # --- trait variances and correlations ---
    spec = priors.resolve("theta.correlation", None)
    blocks = _theta_corr_blocks(constraints, D)[0]
    iw = isinstance(spec, InverseWishartPrior) and D >= 2
    s2 = np.empty(D)
    for d in range(D):
        var = getattr(priors.resolve("theta", dim_to_nodes[d][0]), "variance", None)
        if isinstance(var, (InvGammaPrior, HalfNormalPrior)):
            s2[d] = _variance(rng)
        else:
            s2[d] = float(var) if isinstance(var, (int, float)) else 1.0
    C = np.array(params["corr_matrix"], dtype=np.float64, copy=True)
    if iw:
        for b in blocks:                   # corr_matrix holds the covariance matrix
            C[np.ix_(b, b)], s2[b] = _covariance(len(b), spec, rng)
    elif not isinstance(spec, FixedCorrelation):
        for b in blocks:
            if len(b) >= 2:
                C[np.ix_(b, b)] = _correlation(len(b), spec, rng)
    params["corr_matrix"] = C
    params["sigma2"] = [float(v) for v in s2]
    params["log_sigma"] = [None if ls is None else 0.5 * math.log(v)
                           for ls, v in zip(params["log_sigma"], s2, strict=True)]
    sd = np.sqrt(s2)
    Sigma = np.diag(s2)
    in_block = [b for b in blocks if len(b) >= 2]
    for b in in_block:
        ix = np.ix_(b, b)
        Sigma[ix] = C[ix] if iw else C[ix] * np.outer(sd[b], sd[b])
    draws = rng.multivariate_normal(np.zeros(D), Sigma, size=P)
    params["theta"] = [draws[:, d].copy() for d in range(D)]

    # --- coefficients, their variances, and the level they add to each node ---
    level = np.zeros(R)
    if cov_index is not None:
        kinds = (("beta", cov_index.x_groups, cov_index.x_idx, data.X,
                  data.X_feature_observed if data.X is not None else None),
                 ("kappa", cov_index.q_groups, cov_index.q_idx, data.Q,
                  data.Q_feature_observed if data.Q is not None else None),
                 ("gamma", cov_index.w_groups, cov_index.w_group_idx, data.W,
                  data.W_feature_observed if data.W is not None else None))
        for kind, groups, idx, M, observed in kinds:
            if not groups or M is None:
                continue
            mean, csd = _column_stats(M, observed)
            for g, grp in enumerate(groups):
                cols = np.asarray(idx[g], dtype=int)
                coef = (rng.normal(0.0, COEF_SD, len(cols)) * unit[node_to_dim[grp[0]]]
                        / csd[cols])
                params[kind][g] = coef
                level[list(grp)] += float(mean[cols] @ coef)
                if isinstance(getattr(priors.resolve(kind, grp[0]), "variance", None),
                              InvGammaPrior):
                    params[f"{kind}.variance"][g] = _variance(rng)

    # --- locations and thresholds, their means and variances ---
    for g, grp in enumerate(constraints.b_groups_for(R)):
        u = unit[node_to_dim[grp[0]]]
        move = (float(np.mean(level[list(grp)])) + u * rng.normal(0.0, SHIFT_SD)
                + u * rng.normal(0.0, ITEM_SD, I))
        b = params["b"][g]
        if isinstance(b, NodeBParams):
            b.b_binary = b.b_binary + move[b.bin_idx]
            b.b_poly = b.b_poly + move[b.poly_idx][:, None]
        else:
            params["b"][g] = b + (move[:, None] if b.ndim == 2 else move)
        for which, hyper in _b_mean_hyper(priors, node_models, grp[0]).items():
            if hyper is not None:
                params["b.mean"][g][which] = float(np.mean(_b_slot(params["b"][g], which)))
        for which, hyper in _b_var_hyper(priors, node_models, grp[0]).items():
            if hyper is not None:
                params["b.variance"][g][which] = _variance(rng)
    _spread_group_correlation(params, "b", constraints.b_corr_groups_for(R), priors, rng)

    # --- discriminations ---
    for g, grp in enumerate(constraints.a_groups_for(R)):
        a = params["a"][g]
        if a is None:
            continue
        lo, hi = _bounds(priors.resolve("a", grp[0]))
        node = math.exp(rng.normal(0.0, A_NODE_SD))
        item = np.exp(rng.normal(0.0, A_ITEM_SD, I))
        if any(getattr(node_models[r], "common_discrimination", False) for r in grp):
            item = np.ones(I)
        new = a * node * item
        params["a"][g] = np.where((new > max(lo, 0.0)) & (new < hi), new, a)
        if params["a.variance.estimated"][g]:
            # a discrimination varies much less than a location
            params["a.variance"][g] = 0.25 * _variance(rng)
    _spread_group_correlation(params, "a", constraints.a_corr_groups_for(R), priors, rng)

    # --- lower asymptotes ---
    for g, grp in enumerate(constraints.c_groups_for(R)):
        prior = priors.resolve("c", grp[0]) if params["c"][g] is not None else None
        if isinstance(prior, BetaPrior):
            lo, hi = _bounds(prior)
            new = rng.beta(prior.alpha, prior.beta, I)
            params["c"][g] = np.where((new > max(lo, 0.0)) & (new < min(hi, 1.0)),
                                      new, params["c"][g])

    # --- missing covariate values ---
    for key, name, observed in (("X_working", "X_missing", "X_feature_observed"),
                                ("Q_working", "Q_missing", "Q_feature_observed"),
                                ("W_working", "W_missing", "W_feature_observed")):
        M = params[key]
        obs = getattr(data, observed, None)
        if M is None or obs is None or np.all(obs):
            continue
        prior = priors.resolve(name, None)
        var = getattr(prior, "variance", 1.0)
        if isinstance(var, PriorSpec):
            continue
        n = int((~obs).sum())
        M[~obs] = rng.normal(float(getattr(prior, "mean", 0.0)), math.sqrt(float(var)), n)
    return params


def _spread_group_correlation(params, name, groups, priors, rng) -> None:
    """Correlations of locations (b) or discriminations (a) across groups."""
    spec = priors.type_level.get(f"{name}.correlation", FixedCorrelation(rho=0.0))
    if isinstance(spec, FixedCorrelation):
        return
    for k, cg in enumerate(groups):
        if isinstance(spec, InverseWishartPrior):
            S, v = _covariance(len(cg), spec, rng)
            f = 0.25 if name == "a" else 1.0
            params[f"{name}.corr_matrix"][k] = S * f
            if name == "b":
                for g, x in zip(cg, v, strict=True):
                    params["b.variance"][g]["b"] = float(x)
        else:
            params[f"{name}.corr_matrix"][k] = _correlation(len(cg), spec, rng)
