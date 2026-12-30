"""
irtree.predictive
=================
Absolute fit: could the fitted model have produced these data?

Posterior predictive model checking (PPMC) simulates datasets from the fitted
model and compares the observed data with them on chosen statistics.  It
needs no second model.  The statistics follow Sinharay, Johnson and Stern
(2006); applying them node by node and between nodes is this package's
extension to trees.

PUBLIC API
==========
simulate(fit, n=1000, seed=1)     the replicated datasets (``Simulations``)
ppmc(fit, n=1000, ...)            the checks (``PPMC``): ``summary()``,
                                  ``table(name, node=)``, ``plot(name, node=)``

``fit.simulate()`` and ``fit.ppmc()`` call them.

A REPLICATED DATASET
====================
One dataset per posterior draw, the draws evenly spaced over the chains:

1. psi, the parameters that persons share, is taken from the draw;
2. a NEW trait vector is drawn for every person from N(0, Sigma) of that draw.
   The traits sampled for the persons are not used: they were fitted to the
   persons' own responses, so data simulated from them inherit the shape of
   the observed data and cannot reveal a wrong trait distribution.  This is
   the choice of Sinharay et al., and it matches the "new person" target of
   the model comparison criteria (``irtree.marginal``);
3. each response is simulated by walking down the tree: the outcome at each
   node is drawn from the node model, and the outcomes give the category;
4. the design of the real data is kept: same persons and items, same
   covariate values, same missing responses.  A missing person or
   person-by-item covariate value is drawn from its prior, like the trait;
   a missing item covariate value keeps the draw's imputed value.

THE STATISTICS
==============
A statistic is useful only if the model is not forced to reproduce it.  The
share of each category at an item is fitted by the item's locations, so it
always looks fine and is not offered.  The built-in statistics are:

biserial             correlation of an item's outcome at a node with the rest
                     score, one per item.  Detects items that discriminate
                     unequally.
biserial_sd          SD of the biserial correlations over the items of a node.
odds_ratio           log of (n11 n00) / (n10 n01) of two items at a node, among the
                     persons who reached the node on both.  Detects dependence
                     that the trait does not explain.
mantel_haenszel      the same odds ratio among persons with a similar rest
                     score, combined over rest-score bins.  Sharper; detects
                     extra dimensions.
odds_ratio_between   odds ratio of item i at one node with item j (another
                     item) at another node.  Checks the correlation between
                     dimensions and the independence of the nodes given the
                     traits.
category_counts      for each response category, how many persons used it
                     0, 1, 2, ... times.  Detects a wrong trait distribution.
category_counts_chisq  one chi-square-type summary of the above per category.

The first five need two outcomes, so they are computed at nodes with two
outcomes only; other nodes are simulated but listed as not checked.

REST SCORE IN A TREE
====================
A pseudo-item exists only for the persons who reached its node, so a count of
1s is not comparable across persons.  The rest score is the SHARE of 1s among
the other items on which the person reached the node, cut into ``bins`` equal
intervals (the same for observed and replicated data).  Persons who reached
the node on fewer than ``min_items`` other items are left out of the
statistics that use the rest score.

READING A CHECK
===============
For every element of a statistic the table gives the observed value, the mean
and the SD of the replicated values, and the difference: replicated mean minus
observed value.  The difference is the size and the direction of the misfit, in
the units of the statistic (negative: the data show more than the model
produces).  The SD says how much the statistic varies from one replicated
dataset to the next, and so how large a difference has to be to stand out.
Odds ratios and Mantel-Haenszel statistics are ratios, so they are reported as
logarithms (0: no association), where a difference and an SD make sense.

The printed summary counts the elements whose difference exceeds 2 and 3 SDs.
These counts are a guide to where to look, not a test: with many pairs a few
occur by chance.  Patterns (all pairs of one item, a block of items) matter
more than single values, and no pass or fail label is given.

``PPMC.replicated(name)`` returns the observed and the replicated values, for
any other summary.

REFERENCE
=========
Sinharay, S., Johnson, M. S., & Stern, H. S. (2006). Posterior predictive
    assessment of item response theory models. Applied Psychological
    Measurement, 30(4), 298-321.
"""

from __future__ import annotations

import sys
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from irtree._chain_reader import ChainReader

#: Built-in statistics, in the order they are reported.
STATISTICS = ("biserial", "biserial_sd", "odds_ratio", "mantel_haenszel",
              "odds_ratio_between", "category_counts", "category_counts_chisq")
#: Rest-score bins, and the fewest other items a person must have reached.
BINS = 5
MIN_ITEMS = 5

#: Statistics that are ratios: computed as logarithms.
_LOG = ("odds_ratio", "mantel_haenszel", "odds_ratio_between")

_NOTE = ("difference: replicated mean minus observed value. Negative: the data show more than "
         "the model produces; positive: less. rep_sd: how much the statistic varies between "
         "replicated datasets. Odds ratios and Mantel-Haenszel statistics are logarithms. "
         "A difference beyond 2 or 3 SDs says where to look; it is not a test, and with many "
         "items a few occur by chance. Read patterns, not single values.")


# ===========================================================================
# Simulating replicated datasets
# ===========================================================================

def _outcome_probs(nm, theta, b_r, a_r, c_r, offset, P: int, I: int) -> np.ndarray:
    """Probability of each outcome of a node, [M, P, I], from the node's own
    ``log_prob`` (so every node model, custom ones included, is simulated
    from the likelihood it was fitted with)."""
    M = int(nm.n_outcomes)
    per_item = getattr(nm, "pseudo_item_outcomes", None)        # mixed node
    n_out = np.full(I, M) if per_item is None else np.asarray(per_item, dtype=int)
    probs = np.zeros((M, P, I))
    for m in range(M - 1):
        # an item with fewer outcomes is evaluated at its own last outcome,
        # then given probability zero for the outcomes it does not have
        y = np.broadcast_to(np.minimum(m, n_out - 1).astype(float), (P, I))
        lp = nm.log_prob(y, theta, b_r, a_r=a_r, c_r=c_r, offset=offset)
        probs[m] = np.where(m < n_out - 1, np.exp(lp), 0.0)
    for m in range(M - 1, 0, -1):
        # each item's last outcome takes what is left
        last = n_out - 1 == m
        if last.any():
            probs[m][:, last] = np.clip(1.0 - probs[:m][:, :, last].sum(axis=0), 0.0, 1.0)
    return probs


class _Simulator:
    """Everything that does not change from one replicated dataset to the next."""

    def __init__(self, fit):
        from irtree.marginal import _aligned
        self.fit = fit
        self.data, self.spec = fit.data, fit.spec
        self.chains, self.S = _aligned(fit.results)
        self.reader = ChainReader(fit.results[0].param_names, fit.data, fit.node_models,
                                  spec=fit.spec, constraints=fit.constraints,
                                  priors=fit.priors)
        self.P, self.I, self.R = self.reader.P, self.reader.I, self.reader.R
        self.mapping = np.asarray(fit.spec.mapping, dtype=float)             # [K, R]
        self.observed = np.asarray(fit.data.observed, dtype=bool)
        pri = fit.priors

        def prior(name):
            if pri is None:
                return 0.0, 1.0
            pr = pri.resolve(name, None)
            return float(pr.mean), float(pr.variance)

        self.x_prior, self.w_prior = prior("X_missing"), prior("W_missing")

    def draw_rows(self, n: int) -> list[tuple[int, int]]:
        """(chain, draw) of ``n`` draws evenly spaced over the stacked chains."""
        C, S = len(self.chains), self.S
        total = C * S
        idx = np.unique(np.floor(np.linspace(0, total - 1, min(n, total))).astype(int))
        return [(int(j // S), int(j % S)) for j in idx]

    def categories(self, c: int, s: int, rng) -> np.ndarray:
        """One replicated dataset: category of every response [P, I], 0-based,
        -1 where the observed response is missing."""
        rd, P, I, R = self.reader, self.P, self.I, self.R
        row = self.chains[c][s].astype(np.float64)

        # new traits from the population of this draw
        Sigma = rd.sigma(row)
        L = np.linalg.cholesky(Sigma + 1e-12 * np.eye(rd.D))
        theta = rng.standard_normal((P, rd.D)) @ L.T

        # covariates: observed values as they are, imputed item values of the
        # draw, and missing person / person-by-item values from their prior
        params = rd.cov_params(row)
        if params is not None:
            for key, miss, (m, v) in (("X_working", rd.miss_X, self.x_prior),
                                      ("W_working", rd.miss_W, self.w_prior)):
                if miss:
                    arr = params[key]
                    for u, fm, _cs in miss:
                        arr[u + (fm,)] = m + np.sqrt(v) * rng.standard_normal(len(fm))

        outcome = np.empty((R, P, I), dtype=np.int16)
        for r, nm in enumerate(rd.node_models):
            b_r, a_r, c_r = rd.node_params(row, r)
            probs = _outcome_probs(nm, theta[:, rd.node_to_dim[r]], b_r, a_r, c_r,
                                   rd.offset(r, params), P, I)
            u = rng.random((P, I))
            outcome[r] = (u[None] > np.cumsum(probs, axis=0)[:-1]).sum(axis=0)

        # walk the tree: the category whose path matches the drawn outcomes
        cat = np.full((P, I), -1, dtype=np.int8)
        for k in range(self.mapping.shape[0]):
            match = np.ones((P, I), dtype=bool)
            for r in range(R):
                if not np.isnan(self.mapping[k, r]):
                    match &= outcome[r] == int(self.mapping[k, r])
            cat[match] = k
        if (cat < 0).any():
            raise RuntimeError("A simulated response matches no category of the tree.")
        cat[~self.observed] = -1                      # keep the missing responses missing
        return cat


@dataclass
class Simulations:
    """Replicated datasets from a fitted model.  Returned by ``fit.simulate()``.

    ``sims[j]`` is one dataset laid out like the user's response matrix:
    persons by items, the user's category codes, NaN where the observed
    response is missing.  It can be passed to ``expand_data`` or to a custom
    statistic as it is.

    Attributes
    ----------
    array : ndarray [n, P, I] of integers
        All datasets, in the user's category codes; ``missing_code`` (-1)
        where the observed response is missing.
    observed : ndarray [P, I]
        The real data in the layout of ``sims[j]``.
    draws : list[(chain, draw)]
        The posterior draw each dataset was simulated from (0-based).
    categories_start : int
        Code of the lowest category (0 or 1), as given to the data step.
    person_ids, item_ids : tuple or None
    """
    array:            np.ndarray
    observed:         np.ndarray
    draws:            list
    categories_start: int
    mapping:          np.ndarray = field(repr=False)
    person_ids:       tuple | None = field(default=None, repr=False)
    item_ids:         tuple | None = field(default=None, repr=False)
    seed:             int | None = None
    missing_code:     int = -1

    def __len__(self) -> int:
        return self.array.shape[0]

    def __getitem__(self, j) -> np.ndarray:
        a = self.array[j].astype(float)
        a[a == self.missing_code] = np.nan
        return a

    def __iter__(self):
        return (self[j] for j in range(len(self)))

    def __repr__(self) -> str:
        n, P, I = self.array.shape
        return (f"Simulations({n} datasets, {P} persons, {I} items; categories from "
                f"{self.categories_start}; sims[j] is one dataset, sims.frame() a long table)")

    def _zero_based(self, arr) -> np.ndarray:
        a = np.asarray(arr)
        if a.dtype.kind == "f":
            return np.where(np.isnan(a), -1, a - self.categories_start).astype(np.int16)
        return np.where(a == self.missing_code, -1, a - self.categories_start).astype(np.int16)

    def node(self, node: int, observed: bool = False) -> np.ndarray:
        """Outcomes at a node (1-based number): [n, P, I], or [P, I] for the
        real data with ``observed=True``.  NaN where the person did not reach
        the node on that item, or the response is missing."""
        R = self.mapping.shape[1]
        if not 1 <= int(node) <= R:
            raise ValueError(f"node must be between 1 and {R}.")
        cat = self._zero_based(self.observed if observed else self.array)
        col = np.append(self.mapping[:, int(node) - 1], np.nan)   # index -1: missing
        return col[cat]

    def frame(self, datasets=None):
        """Long table with one row per dataset and observed response:
        dataset, person, item, response.  Persons and items carry their ids
        when the data had some, else their 1-based positions.

        ``datasets`` selects datasets by position; a table of more than
        10 million rows requires a selection.
        """
        import pandas as pd
        sel = np.arange(len(self)) if datasets is None else np.atleast_1d(datasets)
        n, P, I = self.array.shape
        keep = self.array[0] != self.missing_code                  # same cells in every dataset
        rows = int(keep.sum()) * len(sel)
        if rows > 10_000_000 and datasets is None:
            raise ValueError(
                f"the long table would have {rows:,} rows; select datasets, for "
                f"example frame(datasets=range(100)).")
        persons = np.asarray(self.person_ids if self.person_ids is not None
                             else np.arange(1, P + 1), dtype=object)
        items = np.asarray(self.item_ids if self.item_ids is not None
                           else np.arange(1, I + 1), dtype=object)
        p_idx, i_idx = np.where(keep)
        return pd.DataFrame({
            "dataset":  np.repeat(np.asarray(sel) + 1, len(p_idx)),
            "person":   np.tile(persons[p_idx], len(sel)),
            "item":     np.tile(items[i_idx], len(sel)),
            "response": np.concatenate([self.array[j][keep] for j in sel]),
        })


def _user_codes(cat: np.ndarray, start: int) -> np.ndarray:
    return np.where(cat < 0, -1, cat + start).astype(cat.dtype)


def _start_of(data) -> int:
    start = getattr(data, "categories_start", None)
    return 0 if start is None else int(start)


def _observed_layout(fit) -> np.ndarray:
    """The real data as persons by items, user's codes, NaN where missing."""
    from irtree.model_comparison import observed_categories
    cat = observed_categories(fit.data, fit.spec).astype(float)
    return np.where(cat < 0, np.nan, cat + _start_of(fit.data))


def simulate(fit, n: int = 1000, seed: int | None = 1) -> Simulations:
    """Replicated datasets from the fitted model, one per posterior draw.

    See the module docstring for how a dataset is simulated.

    Parameters
    ----------
    fit : IRTreeFit
    n : int
        Number of datasets.  When the chains hold fewer draws, every draw is
        used once and the result has fewer datasets.
    seed : int or None
        Seed of the simulation (the default gives the same datasets at every
        call; None draws a new seed).

    Returns
    -------
    Simulations
    """
    if int(n) < 1:
        raise ValueError("n must be at least 1.")
    sim = _Simulator(fit)
    rows = sim.draw_rows(int(n))
    if len(rows) < int(n):
        warnings.warn(
            f"The chains hold {len(rows)} draws, so {len(rows)} datasets are "
            f"simulated, not {n} (one dataset per draw).", UserWarning, stacklevel=2)
    rng = np.random.default_rng(seed)
    start = _start_of(fit.data)
    arr = np.empty((len(rows), sim.P, sim.I), dtype=np.int8)
    for j, (c, s) in enumerate(rows):
        arr[j] = _user_codes(sim.categories(c, s, rng), start)
    return Simulations(array=arr, observed=_observed_layout(fit), draws=rows,
                       categories_start=start, mapping=sim.mapping,
                       person_ids=getattr(fit.data, "person_ids", None),
                       item_ids=getattr(fit.data, "item_ids", None), seed=seed)


# ===========================================================================
# The statistics (one dataset at a time)
# ===========================================================================

def _node_views(cat: np.ndarray, mapping: np.ndarray, r: int):
    """Outcome 1, outcome 0 and reached, [P, I] floats, at a two-outcome node."""
    col = np.append(mapping[:, r], np.nan)
    y = col[cat]
    reach = ~np.isnan(y)
    y1 = (y == 1.0)
    return y1.astype(float), (reach & ~y1).astype(float), reach.astype(float)


def _biserial(y1, reach, min_items: int) -> np.ndarray:
    """Biserial correlation of each item with the rest score, [I].

    Rest score: share of 1s among the other items on which the person reached
    the node.  The point-biserial correlation is rescaled by
    sqrt(p q) / phi(Phi^-1(p)), with p the share of 1s at the item.
    """
    from scipy.special import ndtri
    s, n = y1.sum(axis=1, keepdims=True), reach.sum(axis=1, keepdims=True)
    others = n - reach
    ok = (reach > 0) & (others >= max(min_items, 1))
    rest = np.where(ok, (s - y1) / np.where(others > 0, others, 1.0), 0.0)
    w = ok.astype(float)
    m = w.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = (w * y1).sum(axis=0) / m
        rbar = (w * rest).sum(axis=0) / m
        cov = (w * y1 * rest).sum(axis=0) / m - p * rbar
        var_r = (w * rest ** 2).sum(axis=0) / m - rbar ** 2
        r_pb = cov / np.sqrt(p * (1 - p) * var_r)
        z = ndtri(p)
        out = r_pb * np.sqrt(p * (1 - p)) / (np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi))
    return np.where(np.isfinite(out), out, np.nan)


def _odds_ratio(a1, a0, b1, b0) -> np.ndarray:
    """Odds ratio of every item of a with every item of b, [I, I]; half an
    observation is added to each cell, so empty cells do not give 0 or
    infinity.  NaN when no person has both."""
    n11, n10, n01, n00 = a1.T @ b1, a1.T @ b0, a0.T @ b1, a0.T @ b0
    out = (n11 + 0.5) * (n00 + 0.5) / ((n10 + 0.5) * (n01 + 0.5))
    return np.where(n11 + n10 + n01 + n00 > 0, out, np.nan)


def _mantel_haenszel(y1, reach, pairs, bins: int, min_items: int) -> np.ndarray:
    """Mantel-Haenszel odds ratio of each item pair given the rest score.

    For the pair (i, j), persons who reached the node on both items are
    grouped by the share of 1s among their OTHER reached items, in ``bins``
    equal intervals; the statistic is
    Σ_b n11 n00 / n_b  ÷  Σ_b n10 n01 / n_b.  NaN when the denominator is 0.
    """
    i_all, j_all = pairs
    s, n = y1.sum(axis=1), reach.sum(axis=1)
    P = y1.shape[0]
    out = np.empty(len(i_all))
    step = max(1, int(2_000_000 // max(P, 1)))
    yi8, r8 = y1.astype(np.int32), reach.astype(np.int32)
    for start in range(0, len(i_all), step):
        i, j = i_all[start:start + step], j_all[start:start + step]
        both = (r8[:, i] & r8[:, j]).astype(bool)                   # [P, pairs]
        others = n[:, None] - 2
        ok = both & (others >= max(min_items, 1))
        share = (s[:, None] - y1[:, i] - y1[:, j]) / np.where(others > 0, others, 1.0)
        b = np.minimum((share * bins).astype(np.int32), bins - 1)
        cell = (b * 4 + 2 * yi8[:, i] + yi8[:, j]) + (bins * 4) * np.arange(len(i))[None, :]
        cnt = np.bincount(cell[ok], minlength=bins * 4 * len(i)).reshape(len(i), bins, 4)
        cnt = cnt.astype(float)
        tot = cnt.sum(axis=2)
        tot = np.where(tot > 0, tot, 1.0)
        num = (cnt[:, :, 3] * cnt[:, :, 0] / tot).sum(axis=1)
        den = (cnt[:, :, 2] * cnt[:, :, 1] / tot).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[start:start + step] = np.where(den > 0, num / den, np.nan)
    return out


def _category_counts(cat: np.ndarray, K: int) -> np.ndarray:
    """[K, I + 1]: for each category, the number of persons who used it
    0, 1, ..., I times."""
    P, I = cat.shape
    out = np.zeros((K, I + 1))
    for k in range(K):
        out[k] = np.bincount((cat == k).sum(axis=1), minlength=I + 1)
    return out


# ===========================================================================
# The result
# ===========================================================================

@dataclass
class _Stat:
    """One statistic: observed values, replicated values, row labels."""
    name:     str
    labels:   dict                 # column name -> array, one entry per element
    observed: np.ndarray           # [E]
    reps:     np.ndarray           # [n, E]
    builtin:  bool = True

    def moments(self):
        """Mean and SD of the replicated values, [E] each.  NaN where the
        observed value, or more than half of the replications, are undefined."""
        reps = np.where(np.isfinite(self.reps), self.reps, np.nan)
        ok = (np.isfinite(self.observed)
              & (np.isfinite(reps).sum(axis=0) >= max(2, 0.5 * reps.shape[0])))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN columns
            mean, sd = np.nanmean(reps, axis=0), np.nanstd(reps, axis=0, ddof=1)
        return np.where(ok, mean, np.nan), np.where(ok, sd, np.nan)

    def in_sd(self) -> np.ndarray:
        """Replicated mean minus observed value, in SDs of the replicated values."""
        mean, sd = self.moments()
        diff = mean - self.observed
        with np.errstate(invalid="ignore", divide="ignore"):
            z = diff / sd
        # replications that never vary: 0 when they equal the observed value
        return np.where((sd == 0) & np.isclose(diff, 0.0), 0.0, z)


@dataclass
class PPMC:
    """Posterior predictive checks of a fitted model.  Returned by ``fit.ppmc()``.

    ``print(check)`` shows what stands out, statistic by statistic and node by
    node.  ``check.table(name)`` returns, for every element of a statistic, the
    observed value, the mean and SD of the replicated values and the difference;
    ``check.plot(name)`` draws them; ``check.replicated(name)`` returns the values.

    Attributes
    ----------
    names : list[str] — the statistics computed
    n : int — number of replicated datasets
    not_checked : list[str] — nodes left out of the association statistics
    bins, min_items : the rest-score settings used
    """
    stats:       dict = field(repr=False)
    n:           int = 0
    n_persons:   int = 0
    n_items:     int = 0
    node_names:  tuple = ()
    item_labels: tuple = field(default=(), repr=False)
    not_checked: list = field(default_factory=list)
    bins:        int = BINS
    min_items:   int = MIN_ITEMS
    seed:        int | None = None

    @property
    def names(self) -> list:
        return list(self.stats)

    # ------------------------------------------------------------------
    def _get(self, name: str) -> _Stat:
        if name not in self.stats:
            raise KeyError(f"no statistic named {name!r}; computed: {self.names}")
        return self.stats[name]

    def _node_label(self, r1: int) -> str:
        nm = self.node_names[r1 - 1] if self.node_names else None
        return f"{r1}" if not nm else f"{r1} {nm}"

    def table(self, name: str, node: int | None = None):
        """One row per element of the statistic ``name``.

        Columns: the element's labels (node, item, ...), ``observed``, the mean
        and SD of the replicated values (``rep_mean``, ``rep_sd``),
        ``difference`` (``rep_mean`` minus ``observed``) and the 90% interval of
        the replicated values (``rep_lo``, ``rep_hi``).  Odds ratios and
        Mantel-Haenszel statistics are logarithms.  ``node`` (1-based) keeps the rows of one node; for
        ``odds_ratio_between`` it keeps the pairs that involve the node.
        """
        import pandas as pd
        st = self._get(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN columns
            lo, hi = np.nanquantile(st.reps, [0.05, 0.95], axis=0)
        mean, sd = st.moments()
        df = pd.DataFrame({**st.labels, "observed": st.observed, "rep_mean": mean,
                           "rep_sd": sd, "difference": mean - st.observed,
                           "rep_lo": lo, "rep_hi": hi})
        if node is not None:
            cols = [c for c in ("node", "node_a", "node_b") if c in df.columns]
            if not cols:
                raise ValueError(f"{name!r} has no node.")
            keep = np.zeros(len(df), dtype=bool)
            for c in cols:
                keep |= df[c].to_numpy() == int(node)
            df = df[keep].reset_index(drop=True)
        df.attrs["note"] = _NOTE
        return df

    def replicated(self, name: str):
        """The values behind a statistic: ``(observed, replicated)``.

        ``observed`` holds one value per element, in the order of
        ``table(name)``; ``replicated`` is datasets by elements.  Values that
        a dataset does not define are NaN.
        """
        st = self._get(name)
        return st.observed.copy(), st.reps.copy()

    # ------------------------------------------------------------------
    def _extreme(self, st: _Stat):
        z = st.in_sd()
        ok = ~np.isnan(z)
        return z, ok, ok & (np.abs(z) > 2), ok & (np.abs(z) > 3)

    def summary(self) -> str:
        """What stands out, as text (what ``print(check)`` shows)."""
        lines = [f"Posterior predictive checks: {self.n:,} replicated datasets with new "
                 f"traits; {self.n_persons:,} persons, {self.n_items} items", ""]
        head = f"{'statistic':<22}{'node':<24}{'elements':>9}{'beyond 2 SD':>14}{'beyond 3 SD':>14}"
        rows = []
        for name, st in self.stats.items():
            z, ok, e2, e3 = self._extreme(st)
            if "node" in st.labels:
                groups = [(self._node_label(int(r)), st.labels["node"] == r)
                          for r in np.unique(st.labels["node"])]
            elif "node_a" in st.labels:
                pairs = sorted({(int(a), int(b)) for a, b in
                                zip(st.labels["node_a"], st.labels["node_b"], strict=True)})
                groups = [(f"{a} with {b}", (st.labels["node_a"] == a) & (st.labels["node_b"] == b))
                          for a, b in pairs]
            else:
                groups = [("", np.ones(len(z), dtype=bool))]
            for label, g in groups:
                rows.append(f"{name:<22}{label[:23]:<24}{int((ok & g).sum()):>9}"
                            f"{int((e2 & g).sum()):>14}{int((e3 & g).sum()):>14}")
        lines += [head] + rows + [""]

        # single-number statistics are worth printing in full
        for name in ("biserial_sd", "category_counts_chisq"):
            if name in self.stats:
                df = self.table(name)
                for _, row in df.iterrows():
                    what = (f"node {self._node_label(int(row['node']))}" if "node" in df.columns
                            else f"category {row['category']}")
                    lines.append(
                        f"{name}, {what}: observed {row['observed']:.3g}, replicated mean "
                        f"{row['rep_mean']:.3g} (SD {row['rep_sd']:.3g}), difference "
                        f"{row['difference']:.3g}")
        # items that come back in many extreme pairs point to a cause
        for name in ("mantel_haenszel", "odds_ratio"):
            if name not in self.stats:
                continue
            st = self.stats[name]
            z, ok, _e2, e3 = self._extreme(st)
            for r in np.unique(st.labels["node"]):
                g = e3 & (st.labels["node"] == r)
                if not g.any():
                    continue
                items = np.concatenate([st.labels["item_a"][g], st.labels["item_b"][g]])
                above = np.concatenate([z[g] < 0, z[g] < 0])
                uniq, counts = np.unique(items, return_counts=True)
                top = [t for t in np.argsort(-counts)[:3] if counts[t] >= 2]
                if not top:                       # no item comes back: no pattern
                    continue
                desc = ", ".join(
                    f"{uniq[t]} ({counts[t]} pairs, "
                    f"{'mostly above' if above[items == uniq[t]].mean() >= 0.5 else 'mostly below'})"
                    for t in top)
                lines.append(f"{name}, node {self._node_label(int(r))}: items most often in "
                             f"pairs beyond 3 SD: {desc}")
        if lines[-1] != "":
            lines.append("")
        for msg in self.not_checked:
            lines.append(_wrap(msg))
        lines.append(_wrap(_NOTE))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    # ------------------------------------------------------------------
    def plot(self, name: str, node: int | None = None):
        """Observed values against the replicated ones.

        * one value per item (``biserial``, a custom statistic): the observed
          value as a point on the replicated mean and 90% interval;
        * item pairs (``odds_ratio``, ``mantel_haenszel``,
          ``odds_ratio_between``): the difference of every pair, in SDs of
          the replicated values, as a matrix, so that blocks of items stand out;
        * ``category_counts``: the observed counts on the replicated band;
        * one value (``biserial_sd``, ``category_counts_chisq``): the
          replicated distribution with the observed value marked.

        ``node`` (1-based) restricts the figure to one node.  Returns a
        matplotlib Figure; nothing is shown or saved.
        """
        from irtree._ppmc_plots import plot_statistic
        return plot_statistic(self, name, node)


def _wrap(text: str, width: int = 96) -> str:
    import textwrap
    return textwrap.fill(text, width=width, initial_indent="- ", subsequent_indent="  ")


# ===========================================================================
# Running the checks
# ===========================================================================

def _as_dict(statistic) -> dict:
    if statistic is None:
        return {}
    if callable(statistic):
        return {getattr(statistic, "__name__", "custom").strip("<>") or "custom": statistic}
    if isinstance(statistic, dict):
        return dict(statistic)
    raise TypeError("statistic must be a function of one dataset, or a dict of such functions.")


def ppmc(fit, n: int = 1000, statistics=None, statistic=None, seed: int | None = 1,
         bins: int = BINS, min_items: int = MIN_ITEMS, sims: Simulations | None = None,
         progress: bool = False) -> PPMC:
    """Posterior predictive checks of a fitted model.

    Parameters
    ----------
    fit : IRTreeFit
    n : int
        Number of replicated datasets (one per posterior draw).
    statistics : list[str] or None
        Built-in statistics to compute; None (default) computes all of
        ``STATISTICS``.  An empty list computes only ``statistic``.
    statistic : function or dict[str, function], optional
        Your own statistic(s).  A function takes one dataset, persons by
        items in your category codes with NaN for missing responses, and
        returns a number or an array.  It is applied to the real data and to
        every replicated dataset.
    seed : int or None
        Seed of the simulation.
    bins, min_items : int
        Rest-score settings (see the module docstring).
    sims : Simulations, optional
        Datasets from ``fit.simulate()`` to check, in place of new ones.
    progress : bool
        Print the expected duration when it exceeds a few seconds.

    Returns
    -------
    PPMC
    """
    from irtree.model_comparison import observed_categories

    wanted = list(STATISTICS) if statistics is None else list(statistics)
    unknown = [s for s in wanted if s not in STATISTICS]
    if unknown:
        raise ValueError(f"unknown statistics {unknown}; available: {list(STATISTICS)}")
    custom = _as_dict(statistic)
    clash = [k for k in custom if k in STATISTICS]
    if clash:
        raise ValueError(f"custom statistics cannot be named {clash}.")
    if not wanted and not custom:
        raise ValueError("nothing to compute: give statistics or a statistic.")
    if bins < 1 or min_items < 1:
        raise ValueError("bins and min_items must be at least 1.")

    sim = _Simulator(fit)
    data, spec = fit.data, fit.spec
    P, I, R = sim.P, sim.I, sim.R
    K = sim.mapping.shape[0]
    start = _start_of(data)
    obs_cat = observed_categories(data, spec).astype(np.int16)
    items = np.asarray(data.item_ids if getattr(data, "item_ids", None) is not None
                       else np.arange(1, I + 1), dtype=object)

    # ---- which nodes the association statistics cover ----------------------
    binary = [r for r, nm in enumerate(fit.node_models)
              if int(nm.n_outcomes) == 2 and not getattr(nm, "is_mixed", False)]
    assoc = [s for s in wanted if s in ("biserial", "biserial_sd", "odds_ratio",
                                        "mantel_haenszel", "odds_ratio_between")]
    not_checked = []
    if assoc and len(binary) < R:
        skipped = [str(r + 1) for r in range(R) if r not in binary]
        not_checked.append(
            f"Node(s) {', '.join(skipped)} have more than two outcomes: their data are "
            f"simulated, and category_counts and custom statistics cover them, but the "
            f"biserial, odds ratio and Mantel-Haenszel statistics need two outcomes.")
    iu = np.triu_indices(I, 1)
    off = ~np.eye(I, dtype=bool)
    node_pairs = [(a, b) for x, a in enumerate(binary) for b in binary[x + 1:]]

    def compute(cat):
        """Every requested statistic of one dataset, as flat arrays."""
        out = {}
        views = {r: _node_views(cat, sim.mapping, r) for r in binary} if assoc else {}
        if "biserial" in wanted or "biserial_sd" in wanted:
            bis = {r: _biserial(views[r][0], views[r][2], min_items) for r in binary}
            if "biserial" in wanted and binary:
                out["biserial"] = np.concatenate([bis[r] for r in binary])
            if "biserial_sd" in wanted and binary:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    out["biserial_sd"] = np.array([np.nanstd(bis[r], ddof=1) for r in binary])
        if "odds_ratio" in wanted and binary:
            out["odds_ratio"] = np.concatenate(
                [_odds_ratio(views[r][0], views[r][1], views[r][0], views[r][1])[iu]
                 for r in binary])
        if "mantel_haenszel" in wanted and binary:
            out["mantel_haenszel"] = np.concatenate(
                [_mantel_haenszel(views[r][0], views[r][2], iu, bins, min_items)
                 for r in binary])
        if "odds_ratio_between" in wanted and node_pairs:
            out["odds_ratio_between"] = np.concatenate(
                [_odds_ratio(views[a][0], views[a][1], views[b][0], views[b][1])[off]
                 for a, b in node_pairs])
        if "category_counts" in wanted or "category_counts_chisq" in wanted:
            out["category_counts"] = _category_counts(cat, K).ravel()
        if custom:
            y = np.where(cat < 0, np.nan, cat.astype(float) + start)
            for key, fn in custom.items():
                out[key] = np.atleast_1d(np.asarray(fn(y), dtype=float)).ravel()
        for key in _LOG:
            if key in out:                        # undefined when a ratio is 0
                with np.errstate(divide="ignore"):
                    lg = np.log(out[key])
                out[key] = np.where(np.isfinite(lg), lg, np.nan)
        return out

    # ---- observed, then replicated ----------------------------------------
    observed = compute(obs_cat)
    if sims is not None:
        n_rep = len(sims)
        rep_cats = (sims._zero_based(sims.array[j]) for j in range(n_rep))
    else:
        rows = sim.draw_rows(int(n))
        if len(rows) < int(n):
            warnings.warn(
                f"The chains hold {len(rows)} draws, so {len(rows)} datasets are "
                f"simulated, not {n} (one dataset per draw).", UserWarning, stacklevel=2)
        n_rep = len(rows)
        rng = np.random.default_rng(seed)
        rep_cats = (sim.categories(c, s, rng).astype(np.int16) for c, s in rows)
    reps = {k: np.empty((n_rep, v.size)) for k, v in observed.items()}
    t0 = time.perf_counter()
    for j, cat in enumerate(rep_cats):
        for k, v in compute(cat).items():
            if v.size != reps[k].shape[1]:
                raise ValueError(
                    f"The statistic {k!r} returned {v.size} values on a replicated "
                    f"dataset and {reps[k].shape[1]} on the real data; it must return "
                    f"the same number on every dataset.")
            reps[k][j] = v
        if progress and j == 9:
            est = (time.perf_counter() - t0) / 10 * n_rep
            if est > 5.0:
                sys.stderr.write(f"Simulating and checking {n_rep:,} datasets: about "
                                 f"{est:.0f} s.\n" if est < 90 else
                                 f"Simulating and checking {n_rep:,} datasets: about "
                                 f"{est / 60:.0f} min.\n")
                sys.stderr.flush()

    # ---- labels ------------------------------------------------------------
    def node_item():
        return {"node": np.repeat([r + 1 for r in binary], I), "item": np.tile(items, len(binary))}

    def node_pair():
        return {"node": np.repeat([r + 1 for r in binary], len(iu[0])),
                "item_a": np.tile(items[iu[0]], len(binary)),
                "item_b": np.tile(items[iu[1]], len(binary))}

    ia, ib = np.where(off)
    labels = {
        "biserial": node_item,
        "biserial_sd": lambda: {"node": np.array([r + 1 for r in binary])},
        "odds_ratio": node_pair,
        "mantel_haenszel": node_pair,
        "odds_ratio_between": lambda: {
            "node_a": np.repeat([a + 1 for a, _b in node_pairs], len(ia)),
            "item_a": np.tile(items[ia], len(node_pairs)),
            "node_b": np.repeat([b + 1 for _a, b in node_pairs], len(ia)),
            "item_b": np.tile(items[ib], len(node_pairs))},
        "category_counts": lambda: {
            "category": np.repeat(_category_labels(spec, K, start), I + 1),
            "times_used": np.tile(np.arange(I + 1), K)},
    }
    stats = {}
    for name in list(wanted) + list(custom):
        if name == "category_counts_chisq":
            obs_c, rep_c = observed["category_counts"], reps["category_counts"]
            o, r = _counts_chisq(obs_c.reshape(K, I + 1), rep_c.reshape(n_rep, K, I + 1))
            stats[name] = _Stat(name, {"category": _category_labels(spec, K, start)}, o, r)
        elif name in observed and (name != "category_counts" or "category_counts" in wanted):
            lab = (labels[name]() if name in labels
                   else {"element": np.arange(1, observed[name].size + 1)})
            stats[name] = _Stat(name, lab, observed[name], reps[name], builtin=name in labels)
    return PPMC(stats=stats, n=n_rep, n_persons=P, n_items=I,
                node_names=tuple(spec.node_names) if getattr(spec, "node_names", None) else (),
                item_labels=tuple(items), not_checked=not_checked, bins=int(bins),
                min_items=int(min_items), seed=seed)


def _category_labels(spec, K: int, start: int) -> np.ndarray:
    names = getattr(spec, "category_names", None)
    return np.asarray(names if names else [k + start for k in range(K)], dtype=object)


def _counts_chisq(obs: np.ndarray, reps: np.ndarray):
    """Chi-square-type summary of the category counts, one per category.

    Σ_v (count_v - E_v)^2 / E_v with E_v the mean replicated count; the values
    v with E_v below 1 are pooled into one cell, so rare counts do not
    dominate.  The same E is used for the observed and the replicated data.
    """
    n, K, V = reps.shape
    E = reps.mean(axis=0)                                       # [K, V]
    o_out, r_out = np.empty(K), np.empty((n, K))
    for k in range(K):
        big = E[k] >= 1.0
        e = np.append(E[k][big], E[k][~big].sum())
        keep = e > 0

        def chi(c, big=big, e=e, keep=keep):
            pooled = np.concatenate([c[..., big], c[..., ~big].sum(axis=-1, keepdims=True)],
                                    axis=-1)
            return ((pooled[..., keep] - e[keep]) ** 2 / e[keep]).sum(axis=-1)

        o_out[k], r_out[:, k] = chi(obs[k]), chi(reps[:, k])
    return o_out, r_out
