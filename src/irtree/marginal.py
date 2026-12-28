"""
irtree.marginal
===============
Marginal log-likelihood of each person at each draw: the table that LOO,
WAIC and DIC are computed from.

WHAT A CELL IS
==============
A draw s of the chain holds psi_s, the parameters every person shares (item
parameters, coefficients, trait variances and correlations), and one sampled
trait vector per person.  The cell of draw s and person p is

    log L_ps = log  ∫ p(y_p | theta, psi_s)  N(theta; 0, Sigma_s)  d theta

the log-probability of person p's responses for a person drawn from the
population that draw s describes.  The trait sampled for p is not used: it
was informed by y_p itself, and a criterion that leaves person p out, or
predicts a new person, must not depend on it (Merkle, Furr & Rabe-Hesketh,
2019).

HOW THE INTEGRAL IS COMPUTED
============================
Adaptive Gauss-Hermite quadrature (Merkle et al., 2019, Appendix C).  The
points of person p on dimension d are

    theta_pdq = m_pd + s_pd * x_q

with x_q the Gauss-Hermite points and m_pd, s_pd the posterior mean and SD
of the person's trait over the whole chain.  The sampled traits are used
only to place the points, which are the same at every draw.

Under simple structure each node is driven by one dimension, so the
likelihood is a product over dimensions.  It is evaluated on Q points per
dimension, and the dimensions are combined through the trait density:

* independent dimensions are integrated one at a time;
* a block of k correlated dimensions is integrated on the Q^k grid.

The cost therefore multiplies only within a block of correlated dimensions.
A block of more than ``MAX_CORR_DIMS`` dimensions raises an error.

The number of points is chosen from ``GH_STEPS`` (7, 11, 17): the smallest
one whose results differ from the next one's by less than ``TOL`` (0.01) on
the log predictive density, its leave-one-out analogue and the mean
log-likelihood, each summed over persons, on up to 200 draws.

MISSING COVARIATES
==================
* A missing person covariate value is sampled from the person's own
  responses, like the trait, so it is integrated out as well.  With the fixed
  prior x ~ N(m, V) per value and B the coefficients of the person's missing
  values (one row per dimension), theta + B x ~ N(B m 1, Sigma + V B B').
  The person's observed covariate values stay in the linear predictor.  A
  missing value used by several dimensions correlates them for that person.
* Missing item covariate values are shared by all persons: each draw's
  imputed values are used.
* Missing person-by-item covariate values are not supported and raise an
  error.

REFERENCE
=========
Merkle, E. C., Furr, D., & Rabe-Hesketh, S. (2019). Bayesian comparison of
    latent variable models: Conditional versus marginal likelihoods.
    Psychometrika, 84(3), 802-829.
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from irtree._chain_reader import ChainReader

#: Numbers of Gauss-Hermite points per dimension that are tried, in order.
GH_STEPS = (7, 11, 17)
#: Largest accepted change between two successive numbers of points.
TOL = 0.01
#: Largest block of correlated dimensions that is integrated on a grid.
MAX_CORR_DIMS = 3
#: Draws used to choose the number of points.
_CHECK_DRAWS = 200
#: Expected duration, in seconds, above which the chains are processed in
#: parallel (below it, starting the processes costs more than it saves).
_PARALLEL_AFTER = 10.0

_LOG_2PI = float(np.log(2.0 * np.pi))


@dataclass
class MarginalLogLik:
    """Output of :func:`marginal_log_lik`.

    Attributes
    ----------
    log_lik : ndarray [C, S, P]
        Marginal log-likelihood of person p at draw s of chain c.
    at_mean : ndarray [P]
        The same quantity at the posterior means of the shared parameters
        (used by DIC).
    points : int
        Gauss-Hermite points per dimension.
    change : float
        Largest change of the checked sums between ``points`` and the next
        step (NaN when ``points`` was given by the caller).
    blocks : list[list[int]]
        Blocks of correlated dimensions (0-based) integrated jointly, for
        persons without missing person covariates.
    n_persons_missing_x : int
        Persons whose missing person covariate values were integrated out.
    """
    log_lik:             np.ndarray
    at_mean:             np.ndarray
    points:              int
    change:              float
    blocks:              list = field(default_factory=list)
    n_persons_missing_x: int = 0

    @property
    def table(self) -> np.ndarray:
        """The [C * S, P] table, chains stacked."""
        C, S, P = self.log_lik.shape
        return self.log_lik.reshape(C * S, P)

    def __repr__(self) -> str:
        C, S, P = self.log_lik.shape
        return (f"MarginalLogLik(chains={C}, draws={S}, persons={P}, "
                f"points={self.points}, change={self.change:.2g})")


# ===========================================================================
# Small numerical helpers
# ===========================================================================

def _lse(x: np.ndarray, axis: int) -> np.ndarray:
    """log(sum(exp(x))) along ``axis``."""
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)) + m
    return np.squeeze(out, axis=axis)


def _components(adj: np.ndarray) -> list[list[int]]:
    """Connected components of a symmetric boolean adjacency matrix."""
    n = adj.shape[0]
    seen, out = set(), []
    for start in range(n):
        if start in seen:
            continue
        comp, stack = [], [start]
        seen.add(start)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.where(adj[u])[0]:
                if int(v) not in seen:
                    seen.add(int(v))
                    stack.append(int(v))
        out.append(sorted(comp))
    return out


@lru_cache(maxsize=8)
def _gauss_hermite(n: int):
    """Points x_q and log-weights of ∫ f(x) dx ≈ Σ_q exp(logw_q) f(x_q)."""
    x, w = np.polynomial.hermite_e.hermegauss(n)       # weight exp(-x^2 / 2)
    return x, np.log(w) + 0.5 * x ** 2


def _aligned(results) -> tuple[list, int]:
    """The chains cut to their last common number of draws."""
    if not isinstance(results, (list, tuple)):
        results = [results]
    S = min(r.chain.shape[0] for r in results)
    if S < 2:
        raise ValueError("The chains hold fewer than two draws.")
    return [r.chain[r.chain.shape[0] - S:] for r in results], S


# ===========================================================================
# The integrator
# ===========================================================================

class _Integrator:
    """Everything that does not change from draw to draw."""

    def __init__(self, reader: ChainReader, chains: list, max_corr_dims: int):
        self.reader = reader
        self.max_corr_dims = max_corr_dims
        self.P, self.D = reader.P, reader.D

        if reader.miss_W:
            raise NotImplementedError(
                "The marginal likelihood (LOO, WAIC, DIC) does not support "
                "missing person-by-item covariate values: their imputed values "
                "are informed by the person's own responses and cannot be "
                "integrated out in closed form.  Remove the cells with missing "
                "values (code those responses as missing) or the covariate.")

        # ---- which persons have missing person covariate values in use ----
        # x_dim_group[d]: the beta group of dimension d (None without one).
        ci = reader.cov_index
        self.x_dim_group = [ci.x_node_to_group[reader.dim_to_nodes[d][0]]
                            for d in range(self.D)]
        used = set()
        for g in self.x_dim_group:
            if g is not None:
                used |= set(np.asarray(ci.x_idx[g]).tolist())
        # patterns: tuple of missing, used X columns -> persons
        self.pattern_of = {}
        self.miss_cols = {}                       # person -> {X column: chain column}
        for (p,), fm, cs in reader.miss_X:
            keep = [(int(k), c) for k, c in zip(fm, cs, strict=True) if int(k) in used]
            if keep:
                self.pattern_of[p] = tuple(k for k, _ in keep)
                self.miss_cols[p] = dict(keep)
        if self.pattern_of:
            for d in range(self.D):
                if self.x_dim_group[d] is None:
                    continue
                for r in reader.dim_to_nodes[d]:
                    if reader.node_models[r].link == "custom":
                        raise NotImplementedError(
                            f"Node {r + 1} is a custom node with missing person "
                            f"covariate values.  They can be integrated out only "
                            f"when the covariates are added to the trait, which a "
                            f"custom node does not guarantee.")
        self.x_prior_mean, self.x_prior_var = reader.x_missing_prior()

        # ---- blocks of correlated dimensions, per missing pattern ---------
        base = self._sigma_adjacency(chains)
        self.base_adj = base
        self.patterns = {}                        # pattern -> dict(persons, blocks)
        everyone = np.ones(self.P, dtype=bool)
        for p, pat in self.pattern_of.items():
            everyone[p] = False
            self.patterns.setdefault(pat, []).append(p)
        groups = [((), np.where(everyone)[0])]
        groups += [(pat, np.asarray(ps)) for pat, ps in self.patterns.items()]
        self.groups = []
        for pat, persons in groups:
            if persons.size == 0:
                continue
            adj = base.copy()
            for k in pat:                         # dims that share missing value k
                ds = [d for d in range(self.D) if self._uses(d, k)]
                for a in ds:
                    for b in ds:
                        adj[a, b] = True
            blocks = _components(adj)
            big = max(len(b) for b in blocks)
            if big > max_corr_dims:
                why = ("" if not pat else
                       " (dimensions that share a missing person covariate value "
                       "count as correlated for that person)")
                raise NotImplementedError(
                    f"The marginal likelihood integrates each block of correlated "
                    f"dimensions on a grid, which is supported for up to "
                    f"{max_corr_dims} correlated dimensions; this model has a block "
                    f"of {big}{why}.  Estimation is not affected.")
            self.groups.append(dict(pattern=pat, persons=persons, blocks=blocks))
        self.blocks = _components(base)

        # ---- where the points go: posterior mean and SD per person --------
        self.m, self.s = self._placement(chains)

        self._tiles = {}

    # ------------------------------------------------------------------
    def _uses(self, d: int, k: int) -> bool:
        g = self.x_dim_group[d]
        return g is not None and k in np.asarray(self.reader.cov_index.x_idx[g]).tolist()

    def _sigma_adjacency(self, chains) -> np.ndarray:
        """Pairs of dimensions with a non-zero covariance at some draw."""
        adj = np.eye(self.D, dtype=bool)
        for ch in chains:
            for s in np.unique(np.linspace(0, ch.shape[0] - 1, 8).astype(int)):
                adj |= self.reader.sigma(ch[s].astype(np.float64)) != 0.0
        return adj

    def _beta_of(self, row, pat) -> np.ndarray:
        """B [D, len(pat)]: coefficient of each missing value on each dimension."""
        ci = self.reader.cov_index
        B = np.zeros((self.D, len(pat)))
        for d in range(self.D):
            g = self.x_dim_group[d]
            if g is None:
                continue
            idx = np.asarray(ci.x_idx[g]).tolist()
            beta = np.asarray(row[self.reader.coef_cols["beta"][g]], dtype=float)
            for j, k in enumerate(pat):
                if k in idx:
                    B[d, j] = beta[idx.index(k)]
        return B

    def _placement(self, chains):
        """Posterior mean and SD of each person's position on each dimension.

        The position is the trait, plus the contribution of the person's
        missing person covariate values where there are some.
        """
        rd, P, D = self.reader, self.P, self.D
        n = sum(ch.shape[0] for ch in chains)
        tot, tot2 = np.zeros((D, P)), np.zeros((D, P))
        for ch in chains:
            for d in range(D):
                th = ch[:, rd.theta_cols[d]].astype(np.float64)        # [S, P]
                for p, pat in self.pattern_of.items():
                    g = self.x_dim_group[d]
                    if g is None:
                        continue
                    idx = np.asarray(rd.cov_index.x_idx[g]).tolist()
                    bcols = rd.coef_cols["beta"][g]
                    for k in pat:
                        if k in idx:
                            th[:, p] += (ch[:, bcols[idx.index(k)]].astype(np.float64)
                                         * ch[:, self.miss_cols[p][k]].astype(np.float64))
                tot[d] += th.sum(axis=0)
                tot2[d] += (th ** 2).sum(axis=0)
        m = tot / n
        var = np.maximum(tot2 / n - m ** 2, 0.0) * n / max(n - 1, 1)
        s = np.sqrt(var)
        # A trait that never moved (or a non-finite SD) falls back on the
        # population SD, so the points still cover the integrand.
        mean_row = np.mean([ch.mean(axis=0, dtype=np.float64) for ch in chains], axis=0)
        pop = np.sqrt(np.clip(np.diag(rd.sigma(mean_row)), 1e-12, None))
        bad = ~np.isfinite(s) | (s < 1e-6 * pop[:, None])
        s = np.where(bad, pop[:, None], s)
        m = np.where(np.isfinite(m), m, 0.0)
        return m, s

    # ------------------------------------------------------------------
    def _tile(self, Q: int):
        """Pseudo-responses and relevance masks repeated Q times per person."""
        if Q not in self._tiles:
            d = self.reader.data
            self._tiles[Q] = ([np.repeat(np.asarray(y), Q, axis=0) for y in d.Y_star],
                              [np.repeat(np.asarray(t), Q, axis=0) for t in d.T])
        return self._tiles[Q]

    def row(self, row: np.ndarray, Q: int) -> np.ndarray:
        """Marginal log-likelihood [P] of every person at one draw."""
        rd, P, D = self.reader, self.P, self.D
        x, logw = _gauss_hermite(Q)
        grid = self.m[:, :, None] + self.s[:, :, None] * x[None, None, :]   # [D, P, Q]
        Yt, Tt = self._tile(Q)

        # Log-likelihood of each dimension's nodes at the person's points.
        # Missing person covariate values add nothing to the offset here:
        # their contribution is part of the integration variable.
        params = rd.cov_params(row, impute_X=False)
        ll = np.zeros((D, P, Q))
        for r, nm in enumerate(rd.node_models):
            d = rd.node_to_dim[r]
            b_r, a_r, c_r = rd.node_params(row, r)
            off = rd.offset(r, params)
            lp = nm.log_prob(Yt[r], grid[d].reshape(P * Q), b_r, a_r=a_r, c_r=c_r,
                             offset=None if off is None else np.repeat(off, Q, axis=0))
            # np.where, not T * lp: irrelevant cells are NaN.
            ll[d] += np.where(Tt[r], lp, 0.0).sum(axis=1).reshape(P, Q)
        # quadrature weight and the Jacobian of theta = m + s x
        ll += logw[None, None, :] + np.log(self.s)[:, :, None]

        Sigma = rd.sigma(row)
        out = np.zeros(P)
        for grp in self.groups:
            persons, pat = grp["persons"], grp["pattern"]
            mu, C = np.zeros(D), Sigma
            if pat:
                B = self._beta_of(row, pat)
                mu = B.sum(axis=1) * self.x_prior_mean
                C = Sigma + self.x_prior_var * (B @ B.T)
            for block in grp["blocks"]:
                out[persons] += self._block(ll, grid, persons, block, mu, C)
        return out

    @staticmethod
    def _block(ll, grid, persons, block, mu, C) -> np.ndarray:
        """log ∫ over one block of dimensions, for ``persons``."""
        k, n = len(block), persons.size
        if k == 1:
            d = block[0]
            u = grid[d][persons] - mu[d]
            c = C[d, d]
            return _lse(ll[d][persons] - 0.5 * u * u / c - 0.5 * (_LOG_2PI + np.log(c)),
                        axis=1)
        Cb = C[np.ix_(block, block)]
        A = np.linalg.inv(Cb)
        sign, logdet = np.linalg.slogdet(Cb)
        if sign <= 0:
            raise FloatingPointError("The trait covariance of a draw is not positive definite.")
        Q = grid.shape[2]
        shapes = [[n] + [Q if j == a else 1 for j in range(k)] for a in range(k)]
        us = [(grid[d][persons] - mu[d]).reshape(shapes[a]) for a, d in enumerate(block)]
        total = np.zeros([n] + [Q] * k)
        for a, d in enumerate(block):
            total = total + ll[d][persons].reshape(shapes[a])
            total = total - 0.5 * A[a, a] * us[a] ** 2
            for b in range(a + 1, k):
                total = total - A[a, b] * us[a] * us[b]
        total -= 0.5 * (k * _LOG_2PI + logdet)
        return _lse(total.reshape(n, -1), axis=1)


# ===========================================================================
# Public function
# ===========================================================================

def marginal_log_lik(
    results,
    data,
    node_models: list,
    spec=None,
    constraints=None,
    priors=None,
    *,
    points: int | None = None,
    tol: float = TOL,
    max_corr_dims: int = MAX_CORR_DIMS,
    workers: int | None = None,
    progress: bool = False,
) -> MarginalLogLik:
    """Marginal log-likelihood of every person at every draw.

    See the module docstring for the definition and the method.

    Parameters
    ----------
    results : MCMCResult or list[MCMCResult]
        The chains (cut to their last common number of draws).
    data : PreparedData
    node_models : list[NodeModel]
    spec, constraints, priors
        The tree, constraints and priors used for the fit.  They locate the
        columns of the chain; ``priors`` gives a fixed trait correlation and
        the prior of missing person covariate values (None: the defaults).
    points : int or None
        Gauss-Hermite points per dimension.  None (default) chooses among
        ``GH_STEPS`` as described in the module docstring.
    tol : float
        Accepted change between two successive numbers of points.
    max_corr_dims : int
        Largest block of correlated dimensions integrated on a grid.
    workers : int or None
        Processes used, one chain each.  None (default): as many as there
        are chains and cores, when the table is expected to take more than
        a few seconds; 1: no parallel processes.  The result is the same.
    progress : bool
        Print the expected duration when it exceeds a few seconds.

    Returns
    -------
    MarginalLogLik

    Raises
    ------
    NotImplementedError
        A block of more than ``max_corr_dims`` correlated dimensions; missing
        person-by-item covariate values; a custom node with missing person
        covariate values.
    """
    chains, S = _aligned(results)
    names = results[0].param_names if isinstance(results, (list, tuple)) else results.param_names
    reader = ChainReader(names, data, node_models, spec=spec, constraints=constraints,
                         priors=priors)
    integ = _Integrator(reader, chains, max_corr_dims)
    C = len(chains)

    def rows_of(c, idx, Q):
        return _rows(integ, chains[c], idx, Q)

    # ---- choose the number of points on a subset of draws -----------------
    change, t_per = float("nan"), None
    if points is None:
        per_chain = max(2, _CHECK_DRAWS // C)
        idx = np.unique(np.linspace(0, S - 1, min(S, per_chain)).astype(int))

        def subset(Q):
            return np.concatenate([rows_of(c, idx, Q) for c in range(C)], axis=0)

        t0 = time.perf_counter()
        tab = subset(GH_STEPS[0])
        t_per = (time.perf_counter() - t0) / tab.shape[0]
        points = GH_STEPS[-1]
        for step, Q in enumerate(GH_STEPS[:-1]):
            nxt = subset(GH_STEPS[step + 1])
            change = _table_change(tab, nxt)
            if change < tol:
                points = Q
                break
            tab = nxt
            t_per *= (GH_STEPS[step + 1] / Q) ** max(len(b) for b in integ.blocks)
        else:
            warnings.warn(
                f"The marginal likelihood still changes by {change:.3g} between "
                f"{GH_STEPS[-2]} and {GH_STEPS[-1]} quadrature points (accepted: "
                f"{tol}).  {GH_STEPS[-1]} points are used; LOO, WAIC and DIC may "
                f"be off by about that much.",
                UserWarning, stacklevel=2)
    elif points < 2:
        raise ValueError("points must be at least 2.")

    if progress and t_per is not None and t_per * C * S > 5.0:
        sys.stderr.write(f"Integrating the traits out at {C * S:,} draws "
                         f"({points} points per dimension): about "
                         f"{_fmt_seconds(t_per * C * S)}.\n")
        sys.stderr.flush()

    # ---- the full table, and the row at the posterior means --------------
    n_workers = min(C, os.cpu_count() or 1) if workers is None else max(1, int(workers))
    if workers is None and (t_per is None or t_per * C * S < _PARALLEL_AFTER):
        n_workers = 1
    log_lik = None
    if n_workers > 1 and C > 1:
        integ._tiles = {}                       # not worth sending to the workers
        try:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                parts = list(pool.map(_rows_task, [(integ, ch, points) for ch in chains]))
            log_lik = np.stack(parts)
        except Exception:
            # as for the chains themselves: fall back on one process when
            # processes cannot be started (some interactive sessions)
            log_lik = None
    if log_lik is None:
        log_lik = np.stack([rows_of(c, range(S), points) for c in range(C)])
    mean_row = np.mean([ch.mean(axis=0, dtype=np.float64) for ch in chains], axis=0)
    at_mean = integ.row(mean_row, points)

    if not np.all(np.isfinite(log_lik)):
        raise FloatingPointError(
            "The marginal log-likelihood is not finite for some persons and draws.")
    return MarginalLogLik(log_lik=log_lik, at_mean=at_mean, points=int(points),
                          change=float(change), blocks=integ.blocks,
                          n_persons_missing_x=len(integ.pattern_of))


def _rows(integ, chain, idx, Q: int) -> np.ndarray:
    """The table's rows [len(idx), P] for the draws ``idx`` of one chain."""
    out = np.empty((len(idx), integ.P))
    for j, s in enumerate(idx):
        out[j] = integ.row(chain[s].astype(np.float64), Q)
    return out


def _rows_task(args) -> np.ndarray:
    """Top-level (picklable) worker: every draw of one chain."""
    integ, chain, Q = args
    return _rows(integ, chain, range(chain.shape[0]), Q)


def _table_change(a: np.ndarray, b: np.ndarray) -> float:
    """Largest change, between two tables [S, P], of the three sums that the
    criteria are built from: the log predictive density, its leave-one-out
    (harmonic mean) analogue, and the mean log-likelihood."""
    n = np.log(a.shape[0])
    lppd = np.sum(_lse(a, 0) - n) - np.sum(_lse(b, 0) - n)
    loo = np.sum(n - _lse(-a, 0)) - np.sum(n - _lse(-b, 0))
    mean = np.sum(a.mean(axis=0)) - np.sum(b.mean(axis=0))
    return float(max(abs(lppd), abs(loo), abs(mean)))


def _fmt_seconds(t: float) -> str:
    return f"{t:.0f} s" if t < 90 else f"{t / 60:.0f} min"
