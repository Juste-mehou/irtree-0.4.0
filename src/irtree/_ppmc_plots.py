"""
irtree._ppmc_plots
==================
Figures of the posterior predictive checks (``PPMC.plot``).

Every figure puts the observed data against the replicated datasets:
replicated values in gray (mean, 90% and 95% intervals, or their distribution),
observed values in one color.  An observed value outside the 95% interval is drawn as a filled marker and one inside as a hollow marker, so the
reading does not rest on color.  Pair statistics are shown as a matrix of
differences (replicated mean minus observed value, in SDs of the replicated
values) in five steps, neutral between -2 and 2: red where the observed value is
above the model, blue where it is below.

Functions return a matplotlib Figure and never call ``plt.show()``.
"""

from __future__ import annotations

import warnings

import numpy as np

from irtree.predictive import quantiles

_OBS = "#1f5f8b"          # observed values
_REP = "#8a8a8a"          # replicated values
_BAND = "#d9d9d9"
_BAND_95 = "#efefef"
_STEPS = ("#b3362c", "#f3b9b0", "#ecebe7", "#a9c8ec", "#184f95")
_STEP_LABELS = ("beyond -3 (observed above the model)", "-3 to -2", "-2 to 2", "2 to 3",
                "beyond 3 (observed below the model)")
_INSIDE = "observed, inside 95% interval"
_OUTSIDE = "observed, outside 95% interval"


def _figure(nrows: int, ncols: int, width: float, height: float):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows),
                             squeeze=False)
    return fig, axes


def _legend_below(fig, ax) -> None:
    """One legend for the figure, under the axes, clear of the data."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(3, len(labels)), fontsize=7,
               frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))


def _clean(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)


def _mean_and_intervals(reps):
    """Mean, limits of the 90% interval, limits of the 95% interval."""
    lo, lo90, hi90, hi = quantiles(reps, [0.025, 0.05, 0.95, 0.975])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.where(np.isfinite(reps), reps, np.nan), axis=0), (lo90, hi90), (lo, hi)


def _intervals(ax, x, obs, reps, tick_labels=None) -> None:
    """Observed points on the replicated mean, 90% and 95% intervals."""
    mean, inner, (lo, hi) = _mean_and_intervals(reps)
    ax.vlines(x, *inner, color=_REP, lw=3.5, label="replicated: 90% interval")
    ax.vlines(x, lo, hi, color=_REP, lw=1.0, label="replicated: 95% interval")
    ax.plot(x, mean, linestyle="none", marker="_", color="black", markersize=8,
            label="replicated: mean")
    out = np.isfinite(obs) & ((obs < lo) | (obs > hi))
    ax.plot(np.asarray(x)[~out], obs[~out], linestyle="none", marker="o",
            markerfacecolor="white", markeredgecolor=_OBS, markersize=5,
            label=_INSIDE)
    ax.plot(np.asarray(x)[out], obs[out], linestyle="none", marker="o", color=_OBS,
            markersize=5, label=_OUTSIDE)
    if tick_labels is not None and len(tick_labels) <= 40:
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(t) for t in tick_labels], rotation=90, fontsize=7)
    _clean(ax)


def _hist(ax, obs: float, reps: np.ndarray, title: str) -> None:
    """The replicated distribution of one number, with the observed value."""
    r = reps[np.isfinite(reps)]
    if r.size:
        ax.hist(r, bins=min(40, max(10, int(np.sqrt(r.size)))), color=_BAND,
                edgecolor="white", linewidth=0.5)
        for lim in np.quantile(r, [0.025, 0.975]):            # 95% interval
            ax.axvline(lim, color=_REP, lw=1, linestyle="--")
    if np.isfinite(obs):
        ax.axvline(obs, color=_OBS, lw=2)
        rep = f", replicated {r.mean():.3g} (SD {r.std(ddof=1):.3g})" if r.size > 1 else ""
        ax.set_title(f"{title}\nobserved {obs:.3g} (line){rep}", fontsize=9)
    else:
        ax.set_title(f"{title}\nobserved {obs:.3g}", fontsize=9)
    ax.set_ylabel("replicated datasets", fontsize=8)
    _clean(ax)


def _matrix(ax, grid: np.ndarray, labels, title: str) -> None:
    """Differences of item pairs, in SDs, as a matrix in five steps."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    # an infinite difference (complete agreement) belongs to the outermost steps
    shown = np.ma.masked_invalid(np.clip(grid, -1e6, 1e6))
    ax.imshow(shown, cmap=ListedColormap(_STEPS).with_extremes(bad="white"),
              norm=BoundaryNorm([-1e300, -3, -2, 2, 3, 1e300], 5), interpolation="nearest")
    n = grid.shape[0]
    if n <= 40:
        ax.set_yticks(range(n), [str(t) for t in labels], fontsize=6)
        ax.set_xticks(range(n), [str(t) for t in labels], rotation=90, fontsize=6)
        ax.set_xticks(np.arange(-0.5, n), minor=True)
        ax.set_yticks(np.arange(-0.5, n), minor=True)
        ax.grid(which="minor", color="white", lw=0.6)
        ax.tick_params(which="minor", length=0)
    # pairs of the lower triangle that could not be compared: crossed out
    rr, cc = np.where(np.tri(n, k=-1, dtype=bool) & np.isnan(grid))
    ax.plot(cc, rr, linestyle="none", marker="x", color=_REP, markersize=3, mew=0.6)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, fontsize=9)


def plot_statistic(check, name: str, node: int | None = None):
    """The figure of one statistic of a ``PPMC`` result (see ``PPMC.plot``)."""
    st = check._get(name)
    lab = st.labels
    items = list(check.item_labels)
    I = len(items)
    pos = {it: k for k, it in enumerate(items)}
    z = st.in_sd()

    def nodes_of(col):
        found = [int(r) for r in np.unique(lab[col])]
        if node is not None:
            if int(node) not in found:
                raise ValueError(f"{name!r} has no element at node {node}; nodes: {found}")
            return [int(node)]
        return found

    # ---- item pairs within a node ----------------------------------------
    if "item_a" in lab and "node" in lab:
        nodes = nodes_of("node")
        fig, axes = _figure(1, len(nodes), 5.6, 4.8)
        for ax, r in zip(axes[0], nodes, strict=True):
            g = lab["node"] == r
            grid = np.full((I, I), np.nan)
            a = np.array([pos[x] for x in lab["item_a"][g]])
            b = np.array([pos[x] for x in lab["item_b"][g]])
            grid[b, a] = z[g]                                   # lower triangle
            _matrix(ax, grid, items, f"{name}, node {check._node_label(r)}")
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color=c, label=t) for c, t in
                            zip(_STEPS, _STEP_LABELS, strict=True)]
                   + [Line2D([], [], linestyle="none", marker="x", color=_REP, markersize=4,
                             label="left out (too few persons, or answers nearly all alike)")],
                   title="Difference in SDs of the replicated values", loc="lower center",
                   ncol=2 if len(nodes) == 1 else 3, fontsize=7, title_fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.14, 1, 1))
        return fig

    # ---- one value per item and node -------------------------------------
    if "item" in lab and "node" in lab:
        nodes = nodes_of("node")
        fig, axes = _figure(len(nodes), 1, max(6.0, 0.28 * I + 2.0), 3.0)
        for ax, r in zip(axes[:, 0], nodes, strict=True):
            g = lab["node"] == r
            _intervals(ax, np.arange(g.sum()), st.observed[g], st.reps[:, g], lab["item"][g])
            ax.set_title(f"{name}, node {check._node_label(r)}", fontsize=9)
            ax.set_ylabel(name, fontsize=8)
        _legend_below(fig, axes[0, 0])
        return fig

    # ---- category counts ---------------------------------------------------
    if "times_used" in lab:
        cats = list(dict.fromkeys(lab["category"].tolist()))
        fig, axes = _figure(1, len(cats), 4.2, 3.2)
        for k, (ax, c) in enumerate(zip(axes[0], cats, strict=True)):
            g = lab["category"] == c
            x = lab["times_used"][g].astype(float)
            mean, inner, (lo, hi) = _mean_and_intervals(st.reps[:, g])
            used = np.where((st.observed[g] > 0) | (hi > 0))[0]
            sl = slice(0, int(used.max()) + 2) if used.size else slice(None)
            ax.fill_between(x[sl], inner[0][sl], inner[1][sl], color=_BAND, zorder=1.1,
                            label="replicated: 90% interval")
            ax.fill_between(x[sl], lo[sl], hi[sl], color=_BAND_95, zorder=1.0,
                            label="replicated: 95% interval")
            ax.plot(x[sl], mean[sl], color=_REP, lw=1.5, label="replicated: mean")
            obs = st.observed[g]
            out = (obs < lo) | (obs > hi)
            ax.plot(x[sl][~out[sl]], obs[sl][~out[sl]], linestyle="none", marker="o",
                    markerfacecolor="white", markeredgecolor=_OBS, markersize=4,
                    label=_INSIDE)
            ax.plot(x[sl][out[sl]], obs[sl][out[sl]], linestyle="none", marker="o",
                    color=_OBS, markersize=4, label=_OUTSIDE)
            ax.set_title(f"category {c}", fontsize=9)
            ax.set_xlabel("times a person used the category", fontsize=8)
            if k == 0:
                ax.set_ylabel("persons", fontsize=8)
            _clean(ax)
        _legend_below(fig, axes[0, 0])
        return fig

    # ---- a few single numbers (one per node or category), or a custom one --
    E = st.observed.size
    key = "node" if "node" in lab else ("category" if "category" in lab else None)
    if key is not None or E <= 6:
        sel = np.arange(E)
        if key == "node" and node is not None:
            sel = np.where(lab["node"] == int(node))[0]
            if sel.size == 0:
                raise ValueError(f"{name!r} has no element at node {node}.")
        fig, axes = _figure(1, len(sel), 4.2, 3.0)
        for ax, e in zip(axes[0], sel, strict=True):
            what = (f"node {check._node_label(int(lab['node'][e]))}" if key == "node"
                    else f"category {lab['category'][e]}" if key == "category"
                    else (f"element {e + 1}" if E > 1 else ""))
            _hist(ax, float(st.observed[e]), st.reps[:, e], f"{name} {what}".strip())
        fig.tight_layout()
        return fig

    # ---- a custom statistic with many values -----------------------------
    fig, axes = _figure(1, 1, max(6.0, min(16.0, 0.2 * E + 2.0)), 3.2)
    ax = axes[0][0]
    _intervals(ax, np.arange(1, E + 1), st.observed, st.reps)
    ax.set_title(name, fontsize=9)
    ax.set_xlabel("element", fontsize=8)
    _legend_below(fig, ax)
    return fig
