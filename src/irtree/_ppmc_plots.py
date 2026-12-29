"""
irtree._ppmc_plots
==================
Figures of the posterior predictive checks (``PPMC.plot``).

Every figure puts the observed data against the replicated datasets:
replicated values in gray (median and 90% interval, or their distribution),
observed values in one color.  An observed value outside the replicated
interval is drawn as a filled marker and one inside as a hollow marker, so the
reading does not rest on color.  Pair statistics are shown as a matrix of
PPP-values on a two-color scale with a neutral middle at 0.5.

Functions return a matplotlib Figure and never call ``plt.show()``.
"""

from __future__ import annotations

import warnings

import numpy as np

_OBS = "#1f5f8b"          # observed values
_REP = "#8a8a8a"          # replicated values
_BAND = "#d9d9d9"


def _figure(nrows: int, ncols: int, width: float, height: float):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows),
                             squeeze=False)
    return fig, axes


def _legend_below(fig, ax) -> None:
    """One legend for the figure, under the axes, clear of the data."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=7,
               frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))


def _clean(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)


def _quantiles(reps):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanquantile(reps, [0.05, 0.5, 0.95], axis=0)


def _intervals(ax, x, obs, reps, tick_labels=None) -> None:
    """Observed points on the replicated median and 90% interval."""
    lo, med, hi = _quantiles(reps)
    ax.vlines(x, lo, hi, color=_REP, lw=1.5, label="replicated: 90% interval")
    ax.plot(x, med, linestyle="none", marker="_", color=_REP, markersize=7,
            label="replicated: median")
    out = np.isfinite(obs) & ((obs < lo) | (obs > hi))
    ax.plot(np.asarray(x)[~out], obs[~out], linestyle="none", marker="o",
            markerfacecolor="white", markeredgecolor=_OBS, markersize=5,
            label="observed, inside")
    ax.plot(np.asarray(x)[out], obs[out], linestyle="none", marker="o", color=_OBS,
            markersize=5, label="observed, outside")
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
    if np.isfinite(obs):
        ax.axvline(obs, color=_OBS, lw=2)
        ppp = float(np.mean(r > obs) + 0.5 * np.mean(r == obs)) if r.size else float("nan")
        ax.set_title(f"{title}\nobserved {obs:.3g} (line), PPP {ppp:.3f}", fontsize=9)
    else:
        ax.set_title(title, fontsize=9)
    ax.set_ylabel("replicated datasets", fontsize=8)
    _clean(ax)


def _matrix(fig, ax, grid: np.ndarray, row_labels, col_labels, title: str) -> None:
    """PPP-values of item pairs as a matrix; extreme cells carry a dot."""
    import matplotlib
    cmap = matplotlib.colormaps["coolwarm_r"].with_extremes(bad="white")
    im = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=0.0, vmax=1.0,
                   interpolation="nearest")
    rr, cc = np.where((grid < 0.01) | (grid > 0.99))
    ax.plot(cc, rr, linestyle="none", marker=".", color="black", markersize=3)
    n_r, n_c = grid.shape
    if n_r <= 40:
        ax.set_yticks(range(n_r))
        ax.set_yticklabels([str(t) for t in row_labels], fontsize=6)
    if n_c <= 40:
        ax.set_xticks(range(n_c))
        ax.set_xticklabels([str(t) for t in col_labels], rotation=90, fontsize=6)
    ax.set_title(title, fontsize=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("PPP-value (near 0: observed above the model; near 1: below)\n"
                 "dot: below 0.01 or above 0.99", fontsize=7)
    cb.ax.tick_params(labelsize=7)


def plot_statistic(check, name: str, node: int | None = None):
    """The figure of one statistic of a ``PPMC`` result (see ``PPMC.plot``)."""
    st = check._get(name)
    lab = st.labels
    items = list(check.item_labels)
    I = len(items)
    pos = {it: k for k, it in enumerate(items)}
    ppp = st.ppp()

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
            grid[b, a] = ppp[g]                                   # lower triangle
            _matrix(fig, ax, grid, items, items, f"{name}, node {check._node_label(r)}")
        fig.tight_layout()
        return fig

    # ---- item pairs between two nodes ------------------------------------
    if "node_a" in lab:
        pairs = sorted({(int(a), int(b)) for a, b in zip(lab["node_a"], lab["node_b"], strict=True)})
        if node is not None:
            pairs = [p for p in pairs if int(node) in p]
            if not pairs:
                raise ValueError(f"{name!r} has no pair that involves node {node}.")
        fig, axes = _figure(1, len(pairs), 5.6, 4.8)
        for ax, (ra, rb) in zip(axes[0], pairs, strict=True):
            g = (lab["node_a"] == ra) & (lab["node_b"] == rb)
            grid = np.full((I, I), np.nan)
            a = np.array([pos[x] for x in lab["item_a"][g]])
            b = np.array([pos[x] for x in lab["item_b"][g]])
            grid[a, b] = ppp[g]
            _matrix(fig, ax, grid, items, items,
                    f"{name}: item at node {check._node_label(ra)} (rows)\n"
                    f"with item at node {check._node_label(rb)} (columns)")
        fig.tight_layout()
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
            lo, med, hi = _quantiles(st.reps[:, g])
            used = np.where((st.observed[g] > 0) | (hi > 0))[0]
            sl = slice(0, int(used.max()) + 2) if used.size else slice(None)
            ax.fill_between(x[sl], lo[sl], hi[sl], color=_BAND, label="replicated: 90% interval")
            ax.plot(x[sl], med[sl], color=_REP, lw=1.5, label="replicated: median")
            obs = st.observed[g]
            out = (obs < lo) | (obs > hi)
            ax.plot(x[sl][~out[sl]], obs[sl][~out[sl]], linestyle="none", marker="o",
                    markerfacecolor="white", markeredgecolor=_OBS, markersize=4,
                    label="observed, inside")
            ax.plot(x[sl][out[sl]], obs[sl][out[sl]], linestyle="none", marker="o",
                    color=_OBS, markersize=4, label="observed, outside")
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
