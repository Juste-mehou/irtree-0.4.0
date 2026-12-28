"""
irtree.model_comparison
=======================
Relative fit: which of several models predicts a new person better.

Every criterion here is computed from the marginal log-likelihood table of
``irtree.marginal`` (draws by persons, traits integrated out), so the unit
that is left out, or penalized, is a whole person.

PUBLIC API
==========
loo(ml)       PSIS-LOO: leave-one-person-out cross-validation by Pareto
              smoothed importance sampling (Vehtari et al., 2017, 2024).
waic(ml)      WAIC (Watanabe, 2010), with the marginal likelihood.
dic(ml)       Marginal DIC (Spiegelhalter et al., 2002; Merkle et al., 2019).
compare(fits) Paired comparison of fitted models, with stacking weights
              (Yao et al., 2018).  ``irtree.compare({"A": fit_a, "B": fit_b})``.

``ml`` is the ``MarginalLogLik`` returned by ``marginal_log_lik`` or by
``fit.marginal_log_lik()``.  ``fit.loo()``, ``fit.waic()`` and ``fit.dic()``
call these functions and cache the result.

THREE NUMBERS THAT LOOK ALIKE
=============================
se        Standard error: how much the total would change with another
          sample of persons.  It shrinks with more persons.
mcse      Monte Carlo standard error: how much the total would change with
          another run of the chains.  It shrinks with more draws.  It should
          be small next to ``se``; when it is not, run longer chains.
k         Pareto shape of one person's importance weights.  Above the
          threshold min(1 - 1/log10(S), 0.7), that person's LOO value is
          unreliable; use K-fold cross-validation by persons.

REFERENCES
==========
Merkle, E. C., Furr, D., & Rabe-Hesketh, S. (2019). Bayesian comparison of
    latent variable models: Conditional versus marginal likelihoods.
    Psychometrika, 84(3), 802-829.
Sivula, T., Magnusson, M., Matamoros, A. A., & Vehtari, A. (2020).
    Uncertainty in Bayesian leave-one-out cross-validation based model
    comparison. arXiv:2008.10296.
Spiegelhalter, D. J., Best, N. G., Carlin, B. P., & van der Linde, A. (2002).
    Bayesian measures of model complexity and fit. Journal of the Royal
    Statistical Society: Series B, 64(4), 583-639.
Vehtari, A., Gelman, A., & Gabry, J. (2017). Practical Bayesian model
    evaluation using leave-one-out cross-validation and WAIC. Statistics and
    Computing, 27(5), 1413-1432.
Vehtari, A., Simpson, D., Gelman, A., Yao, Y., & Gabry, J. (2024). Pareto
    smoothed importance sampling. Journal of Machine Learning Research,
    25(72), 1-58.
Watanabe, S. (2010). Asymptotic equivalence of Bayes cross validation and
    widely applicable information criterion in singular learning theory.
    Journal of Machine Learning Research, 11, 3571-3594.
Yao, Y., Vehtari, A., Simpson, D., & Gelman, A. (2018). Using stacking to
    average Bayesian predictive distributions. Bayesian Analysis, 13(3),
    917-1007.
Zhang, J., & Stephens, M. A. (2009). A new and efficient estimation method
    for the generalized Pareto distribution. Technometrics, 51(3), 316-325.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from irtree.marginal import MarginalLogLik, _lse

#: Printed wherever a DIC is shown.
DIC_NOTE = (
    "DIC is the marginal version: person traits are integrated out (Merkle, "
    "Furr & Rabe-Hesketh, 2019), with the penalty of Spiegelhalter et al. "
    "(2002). Do not compare it with a conditional DIC, in which traits count "
    "as parameters (the usual output of BUGS, JAGS and Stan)."
)
#: A person's WAIC penalty term above this value makes WAIC unreliable
#: (Vehtari, Gelman & Gabry, 2017, Section 2.2).
WAIC_VAR_WARN = 0.4


def k_threshold(n_draws: int) -> float:
    """Largest reliable Pareto k for ``n_draws`` draws: min(1 - 1/log10(S), 0.7)
    (Vehtari et al., 2024, Section 3.2.4)."""
    return float(min(1.0 - 1.0 / np.log10(n_draws), 0.7))


# ===========================================================================
# Result classes
# ===========================================================================

@dataclass
class LOOResult:
    """Output of :func:`loo`.

    Attributes
    ----------
    elpd_loo  : float — expected log predictive density of a new person,
                summed over persons (higher is better)
    p_loo     : float — effective number of parameters
    se        : float — standard error of elpd_loo (sampling of persons)
    mcse      : float — Monte Carlo standard error of elpd_loo
    pointwise : ndarray [P] — each person's contribution to elpd_loo
    k         : ndarray [P] — Pareto k of each person's importance weights
    k_threshold : float — k above this value is unreliable
    n_high_k  : int — persons with k above the threshold
    r_eff     : ndarray [P] — relative efficiency of the draws, per person
    n_draws   : int
    points, quadrature_change : the integration settings of the table
    """
    elpd_loo:    float
    p_loo:       float
    se:          float
    mcse:        float
    pointwise:   np.ndarray
    k:           np.ndarray
    k_threshold: float
    n_high_k:    int
    r_eff:       np.ndarray
    n_draws:     int
    points:      int = 0
    quadrature_change: float = float("nan")

    @property
    def looic(self) -> float:
        """LOO on the deviance scale, -2 × elpd_loo (lower is better)."""
        return -2.0 * self.elpd_loo

    def __repr__(self) -> str:
        return (f"LOOResult(elpd_loo={self.elpd_loo:.1f}, se={self.se:.1f}, "
                f"mcse={self.mcse:.2f}, p_loo={self.p_loo:.1f}, "
                f"high_k={self.n_high_k}/{len(self.k)})")


@dataclass
class WAICResult:
    """Output of :func:`waic`.

    Attributes
    ----------
    elpd_waic : float — expected log predictive density (higher is better)
    p_waic    : float — effective number of parameters (sum over persons of
                the variance over draws of the log-likelihood)
    lppd      : float — log pointwise predictive density (in sample)
    se        : float — standard error of elpd_waic (sampling of persons)
    mcse      : float — Monte Carlo standard error of elpd_waic
    pointwise : ndarray [P] — each person's contribution to elpd_waic
    p_pointwise : ndarray [P] — each person's penalty term
    n_high_var : int — persons whose penalty term exceeds 0.4
    """
    elpd_waic:   float
    p_waic:      float
    lppd:        float
    se:          float
    mcse:        float
    pointwise:   np.ndarray
    p_pointwise: np.ndarray
    n_high_var:  int

    @property
    def waic(self) -> float:
        """WAIC on the deviance scale, -2 × elpd_waic (lower is better)."""
        return -2.0 * self.elpd_waic

    def __repr__(self) -> str:
        return (f"WAICResult(elpd_waic={self.elpd_waic:.1f}, se={self.se:.1f}, "
                f"mcse={self.mcse:.2f}, p_waic={self.p_waic:.1f}, "
                f"high_var={self.n_high_var}/{len(self.pointwise)})")


@dataclass
class DICResult:
    """Output of :func:`dic`: the marginal DIC.

    Attributes
    ----------
    dic           : float — deviance at the posterior means + 2 × p_d
                    (lower is better)
    p_d           : float — mean deviance minus deviance at the posterior means
    mean_deviance : float — posterior mean of the deviance
    deviance_at_mean : float — deviance at the posterior means of the shared
                    parameters
    mcse          : float — Monte Carlo standard error of dic (first order:
                    twice that of the mean deviance)
    note          : str — what kind of DIC this is, with its references
    """
    dic:              float
    p_d:              float
    mean_deviance:    float
    deviance_at_mean: float
    mcse:             float
    note:             str = DIC_NOTE

    def __repr__(self) -> str:
        return (f"DICResult(dic={self.dic:.1f}, p_d={self.p_d:.1f}, "
                f"mcse={self.mcse:.2f}; marginal)")


# ===========================================================================
# Monte Carlo error helpers
# ===========================================================================

def _ess_mean(x: np.ndarray) -> np.ndarray:
    """ESS of the mean of each column of x [C, S, d] (split chains)."""
    from irtree.diagnostics import _ess_split, _split
    xs = _split(np.transpose(x, (1, 0, 2)))            # [S//2, 2C, d]
    with np.errstate(invalid="ignore", divide="ignore"):
        ess = _ess_split(xs)
    n = x.shape[0] * x.shape[1]
    return np.where(np.isfinite(ess) & (ess > 0), ess, float(n))


def _mcse_of_mean(series: np.ndarray) -> float:
    """Monte Carlo standard error of the mean of a series [C, S]."""
    ess = float(_ess_mean(series[:, :, None])[0])
    return float(np.std(series, ddof=1) / np.sqrt(ess))


# ===========================================================================
# Pareto smoothed importance sampling
# ===========================================================================

def _gpd_fit(x: np.ndarray) -> tuple[float, float]:
    """Shape k and scale sigma of a generalized Pareto distribution fitted to
    the sorted positive exceedances ``x``.

    The estimator of Zhang and Stephens (2009): a posterior mean over a grid
    of values of b = -k / sigma, the profile likelihood supplying k.  The
    shape is then shrunk toward 0.5 with the weight of 10 observations
    (Vehtari et al., 2024, Appendix G).
    """
    prior_bs, prior_k = 3.0, 10.0
    n = x.shape[0]
    m = 30 + int(n ** 0.5)
    b = 1.0 - np.sqrt(m / (np.arange(1, m + 1, dtype=float) - 0.5))
    b /= prior_bs * x[int(n / 4 + 0.5) - 1]
    b += 1.0 / x[-1]
    k_grid = np.log1p(-b[:, None] * x).mean(axis=1)
    len_scale = n * (np.log(-(b / k_grid)) - k_grid - 1.0)
    w = np.exp(len_scale - _lse(len_scale, 0))
    keep = w >= 10.0 * np.finfo(float).eps
    w, b = w[keep], b[keep]
    w /= w.sum()
    b_post = float(np.sum(b * w))
    k = float(np.log1p(-b_post * x).mean())
    sigma = -k / b_post
    k = (n * k + prior_k * 0.5) / (n + prior_k)
    return k, sigma


def _gpd_quantile(p: np.ndarray, k: float, sigma: float) -> np.ndarray:
    """Quantile function of the generalized Pareto distribution."""
    if k == 0.0:
        return -sigma * np.log1p(-p)
    return sigma * np.expm1(-k * np.log1p(-p)) / k


def psis(log_ratios: np.ndarray, r_eff=1.0) -> tuple[np.ndarray, np.ndarray]:
    """Pareto smoothed importance sampling, column by column.

    Algorithm 1 of Vehtari et al. (2024), as implemented in the loo and ArviZ
    packages: the M largest ratios, M = min(0.2 S, 3 sqrt(S / r_eff)) rounded
    down, are replaced by the expected order statistics of a generalized
    Pareto distribution fitted to them, and truncated at the largest raw
    ratio.

    Parameters
    ----------
    log_ratios : ndarray [S, P]
        Log importance ratios (for LOO, minus the log-likelihood).
    r_eff : float or ndarray [P]
        Relative efficiency of the draws (ESS / S), 1 for independent draws.

    Returns
    -------
    log_weights : ndarray [S, P] — smoothed log weights, normalized so that
        the weights of a column sum to 1
    k : ndarray [P] — fitted Pareto shape (inf when no generalized Pareto
        distribution can be fitted: fewer than five tail ratios, or a
        constant tail)
    """
    lw = np.array(log_ratios, dtype=np.float64, copy=True)
    if lw.ndim == 1:
        lw = lw[:, None]
    S, P = lw.shape
    r_eff = np.broadcast_to(np.asarray(r_eff, dtype=float), (P,))
    k = np.full(P, np.inf)
    for p in range(P):
        x = lw[:, p]
        x -= x.max()
        n_tail = int(np.floor(min(0.2 * S, 3.0 * np.sqrt(S / r_eff[p]))))
        if 5 <= n_tail < S and x.max() - x.min() >= np.finfo(float).eps:
            order = np.argsort(x)
            tail_ids = order[S - n_tail:]
            tail = x[tail_ids]
            log_cut = x[order[S - n_tail - 1]]        # largest ratio below the tail
            if tail[-1] - tail[0] >= np.finfo(float).eps:
                exceed = -np.exp(tail) * np.expm1(log_cut - tail)
                # the fit divides by the first quartile of the exceedances
                if exceed[int(n_tail / 4 + 0.5) - 1] > exceed[0]:
                    k[p], sigma = _gpd_fit(exceed)
                if np.isfinite(k[p]) and sigma > 0:
                    q = (np.arange(n_tail) + 0.5) / n_tail
                    smooth = np.log(np.exp(log_cut) + _gpd_quantile(q, k[p], sigma))
                    x[tail_ids] = np.minimum(smooth, tail[-1])   # truncate at the largest raw ratio
        x -= _lse(x, 0)
    return lw, k


# ===========================================================================
# The criteria
# ===========================================================================

def _check_table(ml) -> np.ndarray:
    if not isinstance(ml, MarginalLogLik):
        raise TypeError(
            "Expected the MarginalLogLik returned by marginal_log_lik() or "
            "fit.marginal_log_lik().")
    return ml.log_lik


def loo(ml: MarginalLogLik) -> LOOResult:
    """Leave-one-person-out cross-validation by PSIS.

    For person p, each draw is reweighted by 1 / L_ps, the inverse of p's
    marginal likelihood at that draw, which turns the posterior into the one
    that would have been obtained without p.  The largest weights are
    Pareto-smoothed, and

        elpd_p = log( Σ_s w_ps L_ps / Σ_s w_ps ).

    The total elpd_loo estimates how well the model predicts a new person.

    Standard error: sqrt(P × variance of the elpd_p) (Vehtari, Gelman &
    Gabry, 2017, eq. 23).  Monte Carlo error: each elpd_p is a ratio of
    weighted means; its first-order expansion is a mean over draws of
    S w_ps (L_ps - e_p) / e_p with e_p = exp(elpd_p) (the terms of
    Vehtari et al., 2024, eq. 6).  These terms are summed over persons within
    each draw, and the Monte Carlo error of the mean of that series is
    computed from its effective sample size.  The sum within draws keeps the
    dependence between persons, who share the same draws.
    """
    ll3 = _check_table(ml)
    C, S, P = ll3.shape
    N = C * S
    ll = ll3.reshape(N, P)

    # relative efficiency of the likelihood values (as loo::relative_eff)
    lik = np.exp(ll3 - ll3.max(axis=(0, 1), keepdims=True))
    r_eff = np.clip(_ess_mean(lik) / N, 1e-6, None)

    lw, k = psis(-ll, r_eff)
    pointwise = _lse(lw + ll, 0)
    lppd = _lse(ll, 0) - np.log(N)

    # Monte Carlo error from the per-draw terms, summed over persons
    terms = N * np.exp(lw) * np.expm1(ll - pointwise[None, :])
    mcse = _mcse_of_mean(terms.sum(axis=1).reshape(C, S))

    thr = k_threshold(N)
    return LOOResult(
        elpd_loo=float(pointwise.sum()),
        p_loo=float(lppd.sum() - pointwise.sum()),
        se=float(np.sqrt(P * np.var(pointwise, ddof=1))) if P > 1 else float("nan"),
        mcse=mcse,
        pointwise=pointwise,
        k=k,
        k_threshold=thr,
        n_high_k=int(np.sum(k > thr)),
        r_eff=r_eff,
        n_draws=N,
        points=ml.points,
        quadrature_change=ml.change,
    )


def waic(ml: MarginalLogLik) -> WAICResult:
    """WAIC with the marginal likelihood.

        lppd_p   = log( mean_s L_ps )
        p_waic_p = variance over draws of log L_ps
        elpd_p   = lppd_p - p_waic_p

    (Vehtari, Gelman & Gabry, 2017, eq. 11 to 13).  WAIC approximates LOO
    without importance weights, so it has no k to warn when it fails; a
    person whose penalty term exceeds 0.4 is the available sign, and LOO is
    preferred.  Standard and Monte Carlo errors are computed as for
    :func:`loo`, the per-draw terms being
    L_ps / mean(L_p) - 1 - ((l_ps - mean l_p)^2 - p_waic_p).
    """
    ll3 = _check_table(ml)
    C, S, P = ll3.shape
    N = C * S
    ll = ll3.reshape(N, P)
    lppd = _lse(ll, 0) - np.log(N)
    p_w = np.var(ll, axis=0, ddof=1)
    pointwise = lppd - p_w
    terms = np.expm1(ll - lppd[None, :]) - ((ll - ll.mean(axis=0)) ** 2 - p_w[None, :])
    return WAICResult(
        elpd_waic=float(pointwise.sum()),
        p_waic=float(p_w.sum()),
        lppd=float(lppd.sum()),
        se=float(np.sqrt(P * np.var(pointwise, ddof=1))) if P > 1 else float("nan"),
        mcse=_mcse_of_mean(terms.sum(axis=1).reshape(C, S)),
        pointwise=pointwise,
        p_pointwise=p_w,
        n_high_var=int(np.sum(p_w > WAIC_VAR_WARN)),
    )


def dic(ml: MarginalLogLik) -> DICResult:
    """Marginal DIC.

        D(psi) = -2 Σ_p log L_p(psi)          (traits integrated out)
        p_d    = mean_s D(psi_s) - D(psi_bar)
        DIC    = D(psi_bar) + 2 p_d

    with psi_bar the posterior means of the shared parameters as the chain
    stores them (Spiegelhalter et al., 2002; marginal version: Merkle, Furr &
    Rabe-Hesketh, 2019, eq. 7 and 8).  DIC rests on a point estimate, so it
    changes with the parameterization, and it has no standard error.

    The traits are not parameters here.  A conditional DIC, which counts
    them (the usual output of BUGS, JAGS and Stan), has a p_d near the number
    of persons and is not comparable with this one.
    """
    ll3 = _check_table(ml)
    dev = -2.0 * ll3.sum(axis=2)                         # [C, S]
    mean_dev = float(dev.mean())
    at_mean = float(-2.0 * ml.at_mean.sum())
    p_d = mean_dev - at_mean
    return DICResult(dic=at_mean + 2.0 * p_d, p_d=p_d, mean_deviance=mean_dev,
                     deviance_at_mean=at_mean, mcse=2.0 * _mcse_of_mean(dev))


# ===========================================================================
# Stacking
# ===========================================================================

def stacking_weights(pointwise: np.ndarray, max_iter: int = 20000,
                     tol: float = 1e-10) -> np.ndarray:
    """Weights that maximize the LOO score of the mixture of the models.

        maximize  Σ_p log Σ_k w_k exp(elpd_pk),   w on the simplex

    (Yao et al., 2018).  The objective is concave; it is maximized by the
    multiplicative (EM) update w_k <- w_k × mean_p f_pk / Σ_j w_j f_pj, which
    increases it at every step.

    Parameters
    ----------
    pointwise : ndarray [P, K] — each model's elpd_loo per person.
    """
    lp = np.asarray(pointwise, dtype=float)
    if lp.ndim != 2:
        raise ValueError("pointwise must be [persons, models].")
    P, K = lp.shape
    if K == 1:
        return np.ones(1)
    f = np.exp(lp - lp.max(axis=1, keepdims=True))
    w = np.full(K, 1.0 / K)
    for _ in range(max_iter):
        w_new = w * (f / (f @ w)[:, None]).mean(axis=0)
        w_new /= w_new.sum()
        done = np.max(np.abs(w_new - w)) < tol
        w = w_new
        if done:
            break
    w[w < 1e-8] = 0.0
    return w / w.sum()


# ===========================================================================
# Comparing fitted models
# ===========================================================================

def observed_categories(data, spec) -> np.ndarray:
    """The observed category of every response [P, I], 0-based; -1 where the
    response is missing.  Rebuilt from the pseudo-responses and the mapping
    matrix, so two fits can be checked for having the same data."""
    M = np.asarray(spec.mapping, dtype=float)             # [K, R]
    P, I = data.n_persons, data.n_items
    out = np.full((P, I), -1, dtype=np.int64)
    for kcat in range(M.shape[0]):
        match = np.asarray(data.observed, dtype=bool).copy()
        for r in range(M.shape[1]):
            y = np.asarray(data.Y_star[r])
            match &= np.isnan(y) if np.isnan(M[kcat, r]) else (y == M[kcat, r])
        out[match] = kcat
    return out


def _same_data_or_raise(names: list[str], fits: list) -> None:
    """Refuse to compare models that were not fitted to the same data.

    Two scores are comparable only when they predict the same responses:
    same persons, same observed category in every cell, same missing cells.
    """
    ref_name, ref = names[0], fits[0]
    ref_cat = observed_categories(ref.data, ref.spec)
    for name, fit in zip(names[1:], fits[1:], strict=True):
        cat = observed_categories(fit.data, fit.spec)
        if cat.shape != ref_cat.shape:
            raise ValueError(
                f"{ref_name!r} and {name!r} were fitted to different data "
                f"({ref_cat.shape[0]} persons by {ref_cat.shape[1]} items against "
                f"{cat.shape[0]} by {cat.shape[1]}).  Models can be compared only "
                f"on the same persons and items.")
        ids_a = getattr(ref.data, "person_ids", None)
        ids_b = getattr(fit.data, "person_ids", None)
        if ids_a is not None and ids_b is not None and tuple(ids_a) != tuple(ids_b):
            raise ValueError(
                f"{ref_name!r} and {name!r} were fitted to different persons, or "
                f"to the same persons in a different order.")
        n_k = (int(np.asarray(ref.spec.mapping).shape[0]),
               int(np.asarray(fit.spec.mapping).shape[0]))
        if n_k[0] != n_k[1]:
            raise ValueError(
                f"{ref_name!r} has {n_k[0]} response categories and {name!r} has "
                f"{n_k[1]}.  Models can be compared only when they predict the "
                f"same categories: a tree that merges categories, or that treats "
                f"as missing a response the other tree treats as a category, "
                f"predicts different data.")
        miss_a, miss_b = ref_cat < 0, cat < 0
        if not np.array_equal(miss_a, miss_b):
            n = int(np.sum(miss_a != miss_b))
            raise ValueError(
                f"{ref_name!r} and {name!r} differ in which responses are missing "
                f"({n} cells).  Models can be compared only when the same "
                f"responses are observed.")
        if not np.array_equal(cat, ref_cat):
            n = int(np.sum(cat != ref_cat))
            raise ValueError(
                f"{ref_name!r} and {name!r} were fitted to different responses "
                f"({n} cells differ).")


@dataclass
class Comparison:
    """Output of :func:`compare`.

    ``print(cmp)`` shows the LOO comparison.  ``cmp.table()`` returns it as a
    pandas DataFrame; ``cmp.table(criteria="all")`` returns LOO, WAIC and DIC
    side by side on the deviance scale.

    Attributes
    ----------
    names : list[str] — the models, best LOO first
    loo, waic, dic : dict[str, result] — each model's criteria
    elpd_diff, se_diff, mcse_diff : dict[str, float] — difference from the
        best model in elpd_loo (0 for the best; negative: worse), its
        standard error from the differences per person, and its Monte Carlo
        standard error
    weights : dict[str, float] — stacking weights
    notes : list[str] — what to keep in mind when reading the table
    """
    names:     list
    loo:       dict
    waic:      dict
    dic:       dict
    elpd_diff: dict
    se_diff:   dict
    mcse_diff: dict
    weights:   dict
    notes:     list = field(default_factory=list)

    # ------------------------------------------------------------------
    def _rows(self, criteria: str) -> tuple[list[str], list[list]]:
        if criteria == "loo":
            cols = ["model", "elpd_loo", "se", "elpd_diff", "se_diff", "mcse_diff",
                    "weight", "p_loo", "high_k"]
            rows = [[n, self.loo[n].elpd_loo, self.loo[n].se, self.elpd_diff[n],
                     self.se_diff[n], self.mcse_diff[n], self.weights[n],
                     self.loo[n].p_loo, self.loo[n].n_high_k] for n in self.names]
        elif criteria == "all":
            cols = ["model", "looic", "p_loo", "waic", "p_waic", "dic", "p_d"]
            rows = [[n, self.loo[n].looic, self.loo[n].p_loo, self.waic[n].waic,
                     self.waic[n].p_waic, self.dic[n].dic, self.dic[n].p_d]
                    for n in self.names]
        else:
            raise ValueError("criteria must be 'loo' or 'all'.")
        return cols, rows

    def table(self, criteria: str = "loo"):
        """The comparison as a pandas DataFrame, best LOO first.

        ``criteria="loo"`` (default): elpd_loo and its standard error, the
        difference from the best model with its standard and Monte Carlo
        errors, the stacking weight, p_loo and the number of persons with a
        high k.  Higher elpd is better.

        ``criteria="all"``: LOO, WAIC and DIC on the deviance scale
        (-2 × elpd for LOO and WAIC), each with its effective number of
        parameters.  Lower is better.  The DIC is marginal
        (``df.attrs["dic_note"]``).
        """
        import pandas as pd
        cols, rows = self._rows(criteria)
        df = pd.DataFrame(rows, columns=cols).set_index("model")
        df.attrs["notes"] = list(self.notes)
        if criteria == "all":
            df.attrs["dic_note"] = DIC_NOTE
        return df

    def _text(self, criteria: str) -> str:
        cols, rows = self._rows(criteria)
        ints = {"high_k"}
        dec = {"weight": 2, "mcse_diff": 2}
        cells = [[str(r[0])] + [
            ("" if isinstance(v, float) and np.isnan(v)
             else f"{v:d}" if c in ints else f"{v:.{dec.get(c, 1)}f}")
            for c, v in zip(cols[1:], r[1:], strict=True)] for r in rows]
        widths = [max(len(c), *(len(row[j]) for row in cells)) for j, c in enumerate(cols)]
        lines = ["  ".join(c.ljust(w) if j == 0 else c.rjust(w)
                           for j, (c, w) in enumerate(zip(cols, widths, strict=True)))]
        lines += ["  ".join(v.ljust(w) if j == 0 else v.rjust(w)
                            for j, (v, w) in enumerate(zip(row, widths, strict=True)))
                  for row in cells]
        return "\n".join(lines)

    def summary(self, criteria: str = "loo") -> str:
        """The table and the notes as text (what ``print(cmp)`` shows)."""
        if criteria == "loo":
            head = ("Model comparison by leave-one-person-out cross-validation "
                    "(PSIS-LOO; higher elpd is better)")
            notes = self.notes
        else:
            head = "LOO, WAIC and DIC on the deviance scale (lower is better)"
            notes = [DIC_NOTE]
        return "\n".join([head, "", self._text(criteria), ""]
                         + [_wrap(n) for n in notes])

    def __repr__(self) -> str:
        return self.summary("loo")


def _wrap(text: str, width: int = 88) -> str:
    import textwrap
    return textwrap.fill(text, width=width, initial_indent="- ", subsequent_indent="  ")


def compare(fits, names=None) -> Comparison:
    """Compare fitted models on how well they predict a new person.

    Parameters
    ----------
    fits : dict[str, IRTreeFit] or list[IRTreeFit]
        The fitted models; the keys of a dict name them.  A list is named
        by ``names`` or "model 1", "model 2", ...
    names : list[str], optional

    Returns
    -------
    Comparison
        LOO is the criterion that orders the models and that ``print`` shows.
        WAIC and DIC are computed too, from the same table, and are shown by
        ``table(criteria="all")``.

    How to read it
    --------------
    ``elpd_diff`` is a model's elpd_loo minus the best model's, computed
    person by person, and ``se_diff`` the standard error of that difference
    (Vehtari, Gelman & Gabry, 2017, eq. 24).  A difference within two
    standard errors is not evidence for either model; when two models predict
    almost the same, the standard error itself tends to be too small (Sivula
    et al., 2020).  ``weight`` is the stacking weight: the share of each
    model in the mixture that predicts best.

    Raises
    ------
    ValueError
        The models were not fitted to the same data: different persons,
        different observed categories, or different missing responses.
    """
    if isinstance(fits, dict):
        names, fit_list = [str(k) for k in fits], list(fits.values())
    else:
        fit_list = list(fits)
        names = list(names) if names is not None else [
            f"model {j + 1}" for j in range(len(fit_list))]
    if len(fit_list) < 2:
        raise ValueError("compare() needs at least two fitted models.")
    if len(names) != len(fit_list) or len(set(names)) != len(names):
        raise ValueError("Give one distinct name per model.")
    for n, f in zip(names, fit_list, strict=True):
        if not all(hasattr(f, a) for a in ("loo", "waic", "dic")):
            raise TypeError(f"{n!r} is not a fitted model (IRTreeFit).")
    _same_data_or_raise(names, fit_list)

    loos = {n: f.loo() for n, f in zip(names, fit_list, strict=True)}
    waics = {n: f.waic() for n, f in zip(names, fit_list, strict=True)}
    dics = {n: f.dic() for n, f in zip(names, fit_list, strict=True)}

    order = sorted(names, key=lambda n: -loos[n].elpd_loo)
    best = order[0]
    P = len(loos[best].pointwise)
    elpd_diff, se_diff, mcse_diff = {}, {}, {}
    for n in order:
        if n == best:
            elpd_diff[n], se_diff[n], mcse_diff[n] = 0.0, float("nan"), float("nan")
            continue
        d = loos[n].pointwise - loos[best].pointwise
        elpd_diff[n] = float(d.sum())
        se_diff[n] = float(np.sqrt(P * np.var(d, ddof=1)))
        # the two models' chains are independent runs
        mcse_diff[n] = float(np.hypot(loos[n].mcse, loos[best].mcse))
    w = stacking_weights(np.column_stack([loos[n].pointwise for n in order]))
    weights = {n: float(w[j]) for j, n in enumerate(order)}

    # ---- notes -----------------------------------------------------------
    def _d(n):
        return f"{n} ({elpd_diff[n]:.1f}, SE {se_diff[n]:.1f})"

    within = [n for n in order[1:] if abs(elpd_diff[n]) < 2.0 * se_diff[n]]
    small = [n for n in order[1:] if n not in within and abs(elpd_diff[n]) < 4.0]
    beyond = [n for n in order[1:] if n not in within and n not in small]
    notes = []
    if within:
        notes.append(
            f"Within two standard errors of {best}: " + "; ".join(_d(n) for n in within)
            + ". This is not evidence for either model.")
    if small:
        notes.append(
            f"Beyond two standard errors of {best}, but under 4: "
            + "; ".join(_d(n) for n in small)
            + ". A difference this small is not evidence either, and its standard "
            "error is unreliable (Sivula et al., 2020).")
    if beyond:
        notes.append(
            f"Beyond two standard errors, in favor of {best}: "
            + "; ".join(_d(n) for n in beyond) + ".")
    # the Monte Carlo error matters when it could move a difference that counts
    noisy = [n for n in order[1:]
             if mcse_diff[n] > 0.5 * se_diff[n] and mcse_diff[n] > 0.5]
    if noisy:
        notes.append(
            "The Monte Carlo error of the difference is large next to its standard "
            "error for " + ", ".join(f"{n} ({mcse_diff[n]:.1f})" for n in noisy)
            + ". Run longer chains before reading these comparisons.")
    for n in order:
        if loos[n].n_high_k:
            notes.append(
                f"{n}: {loos[n].n_high_k} person(s) with k above "
                f"{loos[n].k_threshold:.2f}; their LOO values are unreliable. Use "
                f"K-fold cross-validation by persons if they could change the "
                f"conclusion.")
    best_waic = max(order, key=lambda n: waics[n].elpd_waic)
    best_dic = min(order, key=lambda n: dics[n].dic)
    other = [f"{c} ({n})" for c, n in (("WAIC", best_waic), ("DIC", best_dic)) if n != best]
    if other:
        notes.append(
            f"LOO ranks {best} first; " + " and ".join(other) + " rank another model "
            "first. See table(criteria='all').")
    notes.append(
        "weight: stacking weight, the share of each model in the mixture that "
        "predicts best (Yao et al., 2018).")
    return Comparison(names=order, loo=loos, waic=waics, dic=dics, elpd_diff=elpd_diff,
                      se_diff=se_diff, mcse_diff=mcse_diff, weights=weights, notes=notes)


def _warn_unreliable(result, what: str, stacklevel: int = 3) -> None:
    """The warnings a criterion raises about itself."""
    if isinstance(result, LOOResult) and result.n_high_k:
        warnings.warn(
            f"{what}: {result.n_high_k} of {len(result.k)} persons have a Pareto k "
            f"above {result.k_threshold:.2f}; their LOO values are unreliable.  "
            f"Use K-fold cross-validation by persons if they could change the "
            f"conclusion.", UserWarning, stacklevel=stacklevel)
    if isinstance(result, WAICResult) and result.n_high_var:
        warnings.warn(
            f"{what}: {result.n_high_var} of {len(result.pointwise)} persons have a "
            f"WAIC penalty term above {WAIC_VAR_WARN}; WAIC is unreliable for them.  "
            f"Prefer LOO.", UserWarning, stacklevel=stacklevel)
    if isinstance(result, (LOOResult, WAICResult)) and np.isfinite(result.se) \
            and result.mcse > 0.5 * result.se:
        warnings.warn(
            f"{what}: the Monte Carlo error ({result.mcse:.1f}) is large next to the "
            f"standard error ({result.se:.1f}).  Run longer chains.",
            UserWarning, stacklevel=stacklevel)
