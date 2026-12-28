"""
irtree.posterior
================
Layer 9 — Posterior summarization.

PUBLIC API
==========
posterior_summary(results, param_names=None, hdi_level=0.95)
    Mean, SD, 2.5th/50th/97.5th percentiles, HDI and bulk ESS for every
    parameter.  Accepts a single MCMCResult or a list (chains are stacked).
    Returns a dict keyed by parameter name; summary_to_dataframe() turns it
    into a pandas DataFrame.

credible_interval(results, level=0.95, param_names=None, method='hdi')
    Highest-density interval (default) or equal-tail interval.
    HDI = shortest interval containing ``level`` posterior mass.
    Returns a dict mapping name → (lower, upper).

logit_scale_factors(...)
    The rescaling behind ``fit.to_logit()``.

CONDITIONAL LOG-LIKELIHOOD
==========================
``_pointwise_log_lik_fast()`` returns the [S × P] matrix of per-person
log-likelihoods given each person's sampled trait.  It reads each draw's
parameters from the chain columns and rebuilds the covariate offset with the
sampler's own covariate index, column names and ``_node_offset`` (through
``irtree._chain_reader.ChainReader``), so the linear predictor is exactly the
one the chain was drawn under.

Model comparison does not use this matrix.  LOO, WAIC and DIC leave out or
penalize whole persons, which requires the likelihood with the traits
integrated out: see ``irtree.marginal`` and ``irtree.model_comparison``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ===========================================================================
# Result dataclasses
# ===========================================================================

@dataclass
class PosteriorSummary:
    """Summary statistics for a single parameter.

    Attributes
    ----------
    mean   : float — posterior mean
    sd     : float — posterior standard deviation
    q025   : float — 2.5th percentile
    q50    : float — 50th percentile (median)
    q975   : float — 97.5th percentile
    hdi_lo : float — lower bound of 95% highest-density interval
    hdi_hi : float — upper bound of 95% highest-density interval
    n_eff  : float — bulk effective sample size (from ESS computation)
    """
    mean:   float
    sd:     float
    q025:   float
    q50:    float
    q975:   float
    hdi_lo: float
    hdi_hi: float
    n_eff:  float

    def __repr__(self) -> str:
        return (f"PosteriorSummary(mean={self.mean:.3f}, sd={self.sd:.3f}, "
                f"95%HDI=[{self.hdi_lo:.3f}, {self.hdi_hi:.3f}])")


# ===========================================================================
# Internal helpers
# ===========================================================================

def _stack_chains(results) -> np.ndarray:
    """Stack one or more MCMCResult chains into a single [S_total, d] array.

    All chains must have the same d (number of parameters).  Chains are
    concatenated along axis 0 (samples stacked vertically).
    """
    from irtree.mcmc_sampler import MCMCResult

    if isinstance(results, MCMCResult):
        return results.chain.astype(np.float64)

    if not isinstance(results, list):
        results = [results]

    chains = [r.chain.astype(np.float64) for r in results]
    d_vals = [c.shape[1] for c in chains]
    if len(set(d_vals)) != 1:
        raise ValueError(
            f"All chains must have the same number of parameters d; "
            f"got d values {d_vals}."
        )
    return np.concatenate(chains, axis=0)


def _get_param_names(results) -> list[str]:
    """Extract parameter names from a result or list of results."""
    from irtree.mcmc_sampler import MCMCResult
    if isinstance(results, MCMCResult):
        return results.param_names
    if isinstance(results, list):
        return results[0].param_names
    return results.param_names


def _hdi_1d(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Highest-density interval for a 1-D array of posterior samples.

    Algorithm (Chen & Shao 1999 / McElreath 2020):
      1. Sort the samples.
      2. The HDI is the shortest contiguous interval containing at least
         ``level`` fraction of the samples.
      3. Consider all n_intervals = n − n_in candidate intervals
         [x[i], x[i + n_in]] and return the one with minimum width.

    This is O(n log n) for the sort and O(n) for the scan.

    Parameters
    ----------
    samples : ndarray [S], posterior draws for one parameter
    level   : float, credible mass (default 0.95)

    Returns
    -------
    (lower, upper) : tuple[float, float]
    """
    x = np.sort(samples)
    n = len(x)
    n_in = int(np.floor(level * n))

    if n_in <= 0:
        return float(x[0]), float(x[-1])
    if n_in >= n:
        return float(x[0]), float(x[-1])

    n_intervals = n - n_in
    widths = x[n_in:n_in + n_intervals] - x[:n_intervals]
    idx = int(np.argmin(widths))
    return float(x[idx]), float(x[idx + n_in])


def _hdi_cols(chain: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """_hdi_1d for every column of chain [S, d] (shortest interval per column)."""
    x = np.sort(chain, axis=0)
    n = x.shape[0]
    n_in = int(np.floor(level * n))
    if n_in <= 0 or n_in >= n:
        return x[0].copy(), x[-1].copy()
    n_intervals = n - n_in
    widths = x[n_in:n_in + n_intervals] - x[:n_intervals]
    idx = np.argmin(widths, axis=0)
    cols = np.arange(x.shape[1])
    return x[idx, cols], x[idx + n_in, cols]


def _eti_1d(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Equal-tail credible interval."""
    alpha = 1.0 - level
    lo = float(np.percentile(samples, 100.0 * alpha / 2.0))
    hi = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


# ===========================================================================
# Pointwise log-likelihood builder
# ===========================================================================

def _pointwise_log_lik_fast(
    chain:       np.ndarray,
    param_names: list[str],
    data,
    node_models: list,
    spec=None,
    constraints=None,
) -> np.ndarray:
    """Per-person CONDITIONAL log-likelihood matrix [S, P].

    Cell (s, p) is the log-probability of person p's pseudo-responses given
    the trait sampled for p at draw s.  It is the sampler's own likelihood
    (the tests compare it with the sampler's final state).  It is NOT the
    table that model comparison uses: leaving a person out requires the
    traits to be integrated out (see ``irtree.marginal``).

    Handles shared latent dimensions (``spec``) and shared item parameters
    (``constraints``) through ``ChainReader``; imputed missing covariates are
    filled from the chain.

    Returns
    -------
    log_lik_person : ndarray [S, P]
    """
    from irtree._chain_reader import ChainReader

    reader = ChainReader(param_names, data, node_models, spec=spec,
                         constraints=constraints)
    S, P = chain.shape[0], data.n_persons
    log_lik_person = np.zeros((S, P))
    for s in range(S):
        row = chain[s]
        params_s = reader.cov_params(row)
        for r, nm in enumerate(node_models):
            b_r, a_r, c_r = reader.node_params(row, r)
            lp = nm.log_prob(data.Y_star[r], row[reader.node_cols[r][0]], b_r,
                             a_r=a_r, c_r=c_r, offset=reader.offset(r, params_s))
            # np.where, not T * lp: irrelevant cells are NaN.
            log_lik_person[s] += np.where(data.T[r], lp, 0.0).sum(axis=1)

    return log_lik_person   # [S, P]


# ===========================================================================
# Public functions
# ===========================================================================

def posterior_summary(
    results,
    param_names: list[str] | None = None,
    hdi_level:   float = 0.95,
) -> dict[str, PosteriorSummary]:
    """Compute posterior summary statistics for all parameters.

    For each parameter column in the chain, computes:
      - Mean and SD
      - 2.5th, 50th, 97.5th percentiles (equal-tail 95% interval)
      - 95% highest-density interval (HDI)
      - Bulk effective sample size across chains (as in the diagnostics)

    Parameters
    ----------
    results      : MCMCResult or list[MCMCResult]
    param_names  : list[str] or None — override parameter names
    hdi_level    : float, credible mass for HDI (default 0.95)

    Returns
    -------
    dict[str, PosteriorSummary]
        One entry per parameter.  If pandas is available, also accessible
        as a DataFrame via ``summary_to_dataframe(result_dict)``.
    """
    chain = _stack_chains(results)
    names = param_names or _get_param_names(results)

    if len(names) != chain.shape[1]:
        raise ValueError(
            f"len(param_names)={len(names)} does not match chain width {chain.shape[1]}."
        )

    from irtree.diagnostics import _batch_diagnostics

    # All parameters at once (same numbers as the per-column definitions).
    means = chain.mean(axis=0)
    sds   = chain.std(axis=0, ddof=1)
    q025, q50, q975 = np.percentile(chain, [2.5, 50.0, 97.5], axis=0)
    hdi_lo, hdi_hi = _hdi_cols(chain, hdi_level)
    # n_eff: the bulk ESS across chains (Vehtari et al. 2021), the same number
    # the diagnostics report; NaN for a value that never changes.  Chains of unequal length are
    # aligned on their last S_min draws.
    res_list = results if isinstance(results, list) else [results]
    if len(res_list) == 1:
        chains_3d = chain[:, None, :]
    else:
        per = [np.asarray(r.chain, dtype=np.float64) for r in res_list]
        s_min = min(c.shape[0] for c in per)
        chains_3d = np.stack([c[c.shape[0] - s_min:] for c in per], axis=1)
    n_eff = _batch_diagnostics(chains_3d, want_rhat=False, want_tail=False,
                               want_mcse=False)["ess_bulk"]

    return {
        name: PosteriorSummary(
            mean=float(means[j]), sd=float(sds[j]),
            q025=float(q025[j]), q50=float(q50[j]), q975=float(q975[j]),
            hdi_lo=float(hdi_lo[j]), hdi_hi=float(hdi_hi[j]), n_eff=float(n_eff[j]),
        )
        for j, name in enumerate(names)
    }


def summary_to_dataframe(summaries: dict[str, PosteriorSummary]):
    """Convert the dict returned by posterior_summary() to a pandas DataFrame.

    Raises ImportError if pandas is not installed.
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas is required for summary_to_dataframe(). "
            "Install with: pip install pandas"
        ) from exc

    rows = []
    for name, s in summaries.items():
        rows.append({
            "param":    name,
            "mean":     s.mean,
            "sd":       s.sd,
            "q2.5":     s.q025,
            "q50":      s.q50,
            "q97.5":    s.q975,
            "hdi_lo":   s.hdi_lo,
            "hdi_hi":   s.hdi_hi,
            "n_eff":    s.n_eff,
        })
    return pd.DataFrame(rows).set_index("param")


def credible_interval(
    results,
    level:       float = 0.95,
    param_names: list[str] | None = None,
    method:      str = "hdi",
) -> dict[str, tuple[float, float]]:
    """Compute credible intervals for all parameters.

    Parameters
    ----------
    results     : MCMCResult or list[MCMCResult]
    level       : float, credible mass (default 0.95)
    param_names : list[str] or None
    method      : 'hdi' (highest-density interval, default) or
                  'eti' (equal-tail interval, symmetric percentile-based)

    Returns
    -------
    dict[str, (lower, upper)]
        One (lower, upper) tuple per parameter.

    Notes
    -----
    HDI vs ETI:
      - The HDI is the shortest interval containing ``level`` mass.
        For symmetric, unimodal posteriors, HDI ≈ ETI.
        For skewed posteriors, HDI has strictly shorter width.
      - The ETI is the [alpha/2, 1−alpha/2] quantile interval.
        Simple to compute; the standard in many software packages.
    """
    if method not in ("hdi", "eti"):
        raise ValueError(f"method must be 'hdi' or 'eti'; got '{method}'.")
    if not (0 < level < 1):
        raise ValueError(f"level must be in (0, 1); got {level}.")

    chain = _stack_chains(results)
    names = param_names or _get_param_names(results)

    _interval = _hdi_1d if method == "hdi" else _eti_1d

    return {
        name: _interval(chain[:, idx], level)
        for idx, name in enumerate(names)
    }


# ===========================================================================
# Logistic-equivalent rescaling of a probit fit (fit.to_logit)
# ===========================================================================

#: Probit-to-logit constant: Phi(x) is within 0.0095 of L(1.702 x) for all x,
#: the smallest maximum gap any single constant achieves (Haley, 1952).
LOGIT_D = 1.702


def logit_scale_factors(param_names, data, spec, node_models, priors,
                        constraints=None):
    """Per-column multipliers that put a fit on the logistic-equivalent scale.

    Premise: a probit node's probability Phi(eta) is approximately
    L(1.702 eta), so its logistic-equivalent linear predictor is 1.702 times
    the probit one.  With eta = a (theta - b + offset), the factor 1.702 is
    carried by whichever quantity is free to carry the latent scale:

    * a latent dimension with a probit node **without** slopes (Rasch, GRM)
      and no slope-free node of another link: that node's a stays 1, so the
      theta metric is stretched.  theta, b, thresholds, covariate effects
      (beta, kappa, gamma) are multiplied by s = 1.702, variances by s**2.
    * any other dimension (s = 1): the theta metric is kept.

    On every dimension, each slope at node r is multiplied by k_r / s, with
    k_r = 1.702 at probit nodes and 1 at logit (and custom) nodes, so the
    slopes of a probit 2PL node sharing a dimension with a probit Rasch node
    are unchanged.

    Correlations, guessing parameters and imputed covariate values are
    unchanged; covariance entries take the product of the two factors.

    Returns
    -------
    factors : np.ndarray [n_params]
        Multiplier for each chain column; NaN where no single factor exists
        (a pooled parameter whose nodes would need different factors).
    notes : list[str]
        Human-readable caveats (implied slopes, custom nodes, NaN columns).
    """
    from irtree.constraints import NO_CONSTRAINTS
    from irtree.data_prep import resolve_covariate_indices
    from irtree.mcmc_sampler import (
        _build_chain_layout,
        _effective_priors,
        _node_label,
        _theta_corr_blocks,
    )

    R = data.n_nodes
    con = constraints if constraints is not None else NO_CONSTRAINTS
    eff_priors = _effective_priors(priors, constraints, R)
    cov_index = resolve_covariate_indices(node_models, data, spec=spec,
                                          constraints=constraints)
    names, offsets = _build_chain_layout(data, node_models, eff_priors, spec=spec,
                                         constraints=constraints, cov_index=cov_index)
    if list(names) != list(param_names):
        raise RuntimeError(
            "logit_scale_factors: the rebuilt chain layout does not match the "
            "fit's parameter names, so columns cannot be matched to roles.")

    notes = []
    dim_to_nodes = spec.dim_to_nodes
    D = len(dim_to_nodes)
    node_to_dim = {r: d for d, grp in enumerate(dim_to_nodes) for r in grp}
    a_nodes = set(eff_priors._param_nodes.get("a", []))

    link = [getattr(nm, "link", "custom") for nm in node_models]
    k = [LOGIT_D if lk == "probit" else 1.0 for lk in link]
    def _stretch(grp):
        free = [r for r in grp if r not in a_nodes]      # slope-free nodes
        return bool(free) and all(link[r] == "probit" for r in free)
    s = [LOGIT_D if _stretch(grp) else 1.0 for grp in dim_to_nodes]
    # A location pooled across dimensions (shared b, pooled kappa/gamma) needs
    # one metric on all of them; keep the fitted metric (s = 1) on every
    # dimension it links to a kept-metric dimension, until nothing changes.
    # Their slope-free probit nodes then get the implied common slope 1.702.
    linked = [list(grp) for grp in con.b_groups_for(R)]
    linked += [list(grp) for grp in cov_index.q_groups + cov_index.w_groups]
    changed = True
    while changed:
        changed = False
        for grp in linked:
            dims = {node_to_dim[r] for r in grp}
            if len({s[d] for d in dims}) > 1:
                for d in dims:
                    s[d] = 1.0
                changed = True

    for r in range(R):
        if link[r] == "custom":
            notes.append(f"node {r + 1}: custom link, its slopes are reported as fitted.")
        elif link[r] == "probit" and r not in a_nodes and s[node_to_dim[r]] == 1.0:
            notes.append(
                f"node {r + 1}: probit without slopes on a dimension whose metric is "
                f"kept; its logistic-equivalent slope is the common value {LOGIT_D}.")

    factors = np.full(len(names), np.nan)
    ambiguous = []

    def _put(key, value):
        if key in offsets:
            lo, hi = offsets[key]
            factors[lo:hi] = value

    def _group_factor(kind, nodes, per_node):
        vals = {round(per_node(r), 12) for r in nodes}
        if len(vals) == 1:
            return vals.pop()
        ambiguous.append(f"{kind}_{_node_label(nodes)}")
        return np.nan

    # theta, sigma2 per dimension
    for d in range(D):
        _put(f"theta_{d}", s[d])
        _put(f"sigma2_{d}", s[d] ** 2)

    # b (locations / thresholds) and their hierarchical variance, per b-group
    b_groups = con.b_groups_for(R)
    b_fac = [_group_factor("b", grp, lambda r: s[node_to_dim[r]]) for grp in b_groups]
    for g, f in enumerate(b_fac):
        _put(f"b_{g}", f)
        _put(f"b_mean_{g}", f)
        _put(f"b_var_{g}", f ** 2)

    # a (slopes) and their variance, per a-group
    a_groups = con.a_groups_for(R)
    a_fac = [_group_factor("a", grp, lambda r: k[r] / s[node_to_dim[r]]) for grp in a_groups]
    for g, f in enumerate(a_fac):
        _put(f"a_{g}", f)
        _put(f"a_var_{g}", f ** 2)

    # guessing: a probability, unchanged
    for g in range(len(con.c_groups_for(R))):
        _put(f"c_{g}", 1.0)

    # theta correlation / covariance
    if "rho" in offsets:
        lo, hi = offsets["rho"]
        _blk, pairs, tri = _theta_corr_blocks(constraints, D)
        if hi - lo == len(tri) and len(tri) != len(pairs):
            factors[lo:hi] = [s[d1] * s[d2] for d1, d2 in tri]   # Sigma_theta
        else:
            factors[lo:hi] = 1.0                                  # rho

    # cross-node b / a correlation (rho) or covariance (Sigma) blocks
    for kind, grp_fac in (("b", b_fac), ("a", a_fac)):
        cgs = con.b_corr_groups_for(R) if kind == "b" else con.a_corr_groups_for(R)
        for idx, cg in enumerate(cgs):
            _put(f"{kind}_corr_rho_{idx}", 1.0)
            key = f"{kind}_corr_Sigma_{idx}"
            if key in offsets:
                lo, hi = offsets[key]
                factors[lo:hi] = [grp_fac[cg[i]] * grp_fac[cg[j]]
                                  for i in range(len(cg)) for j in range(i, len(cg))]

    # covariate effects live inside (theta - b + offset): theta metric of the node
    for kind, groups in (("beta", cov_index.x_groups), ("kappa", cov_index.q_groups),
                         ("gamma", cov_index.w_groups)):
        for g, grp in enumerate(groups):
            f_g = _group_factor(kind, grp, lambda r: s[node_to_dim[r]])
            _put(f"{kind}_{g}", f_g)
            _put(f"{kind}_var_{g}", f_g ** 2)

    # imputed covariate values: data, not parameters of the latent scale
    for key in offsets:
        if key.startswith(("X_missing_", "Q_missing_", "W_missing_")):
            _put(key, 1.0)

    if ambiguous:
        notes.append(
            "no single factor for " + ", ".join(ambiguous) + " (pooled across nodes "
            "whose logistic metrics differ); reported as NaN.")
    return factors, notes
