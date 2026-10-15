"""Embedding scatter plots (CEBRA style): small points coloured by a behaviour variable."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from acorn.viz._mpl import finish, pyplot
from acorn.viz.palette import INK, METHOD_COLORS, MUTED, color_for, display_name, style_context

__all__ = ["plot_embedding", "plot_embedding_grid"]


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def _pca(x: np.ndarray, k: int) -> np.ndarray:
    centred = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ vt[:k].T


def plot_embedding(
    embedding: Any,
    labels: Any,
    *,
    dims: int = 3,
    label_name: str = "behaviour",
    ax: Any = None,
    title: str | None = None,
    cmap: str = "viridis",
    max_points: int = 20000,
    point_size: float = 2.5,
    seed: int = 0,
    elev: float = 20.0,
    azim: float = -60.0,
):
    """Scatter of an embedding coloured by a behaviour variable.

    Parameters
    ----------
    embedding : array-like, shape (n, d)
        Embedding, e.g. ``result.model.transform(x, key)``. When ``d`` exceeds ``dims``
        the points are projected on their first principal components.
    labels : array-like, shape (n,)
        Colour variable. A continuous variable gets a colour bar; integer labels with
        at most 12 distinct values get one colour and one legend entry each.
    dims : {2, 3}, optional
        Plot in 3-D (default) or 2-D.
    label_name : str, optional
        Name of the colour variable (colour bar label / legend title).
    ax : matplotlib.axes.Axes, optional
        Must be a 3-D axes when ``dims=3``.
    title : str, optional
    cmap : str, optional
        Colormap for continuous labels.
    max_points : int, optional
        Subsample to this many points for speed.
    point_size : float, optional
    seed : int, optional
        Subsampling seed.
    elev, azim : float, optional
        3-D view angles.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if dims not in (2, 3):
        raise ValueError("dims must be 2 or 3")
    z = _to_numpy(embedding)
    y = _to_numpy(labels).reshape(-1)
    if z.ndim != 2 or z.shape[0] != y.shape[0]:
        raise ValueError(f"embedding {z.shape} and labels {y.shape} must have matching length")
    if z.shape[0] > max_points:
        keep = np.sort(np.random.default_rng(seed).choice(z.shape[0], max_points, replace=False))
        z, y = z[keep], y[keep]
    projected = z.shape[1] > dims
    if projected:
        z = _pca(z, dims)
    elif z.shape[1] < dims:
        raise ValueError(f"embedding has {z.shape[1]} dims, fewer than dims={dims}")
    axis_name = "PC" if projected else "dim"

    discrete = np.issubdtype(y.dtype, np.integer) or (
        np.allclose(y, np.round(y)) and len(np.unique(y)) <= 12
    )

    plt = pyplot()
    with style_context():
        if ax is None:
            fig = plt.figure(figsize=(7.0, 5.4))
            ax = fig.add_subplot(111, projection="3d" if dims == 3 else None)
        else:
            fig = ax.figure
        kwargs: dict[str, Any] = {"s": point_size, "linewidths": 0, "rasterized": True}
        if discrete:
            classes = np.unique(y)
            colours = plt.get_cmap("tab10" if len(classes) <= 10 else "tab20")(
                np.arange(len(classes))
            )
            for colour, cls in zip(colours, classes, strict=True):
                m = y == cls
                ax.scatter(
                    *(z[m, i] for i in range(dims)), color=[colour], label=f"{cls:g}", **kwargs
                )
            ax.legend(
                title=label_name,
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                markerscale=4,
                borderaxespad=0.0,
            )
        else:
            sc = ax.scatter(*(z[:, i] for i in range(dims)), c=y, cmap=cmap, alpha=0.85, **kwargs)
            cbar = fig.colorbar(sc, ax=ax, shrink=0.65, aspect=22, pad=0.16 if dims == 3 else 0.03)
            cbar.set_label(label_name)
            cbar.outline.set_visible(False)
            cbar.ax.tick_params(length=0)
        ax.set_xlabel(f"{axis_name} 1")
        ax.set_ylabel(f"{axis_name} 2")
        if dims == 3:
            ax.set_zlabel(f"{axis_name} 3", labelpad=2)
            ax.view_init(elev=elev, azim=azim)
            ax.tick_params(labelsize=8, pad=-2)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.pane.set_facecolor((1, 1, 1, 0))
                axis.pane.set_edgecolor("#D0D4DA")
                axis._axinfo["grid"]["color"] = "#E4E7EB"
            ax.set_title(title or "Embedding", loc="left", pad=6)
        else:
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_title(title or "Embedding", loc="left", pad=14)
    return finish(fig)


def _panel_title_color(name: str) -> str:
    """Method colour for method names (ACORN, CEBRA, ...), plain ink for anything else."""
    return color_for(name) if display_name(name) in METHOD_COLORS else INK


def plot_embedding_grid(
    embeddings: Mapping[str, Any],
    labels: Any,
    *,
    label_name: str = "behaviour",
    title: str | None = None,
    subtitles: Mapping[str, str] | None = None,
    categories: Mapping[int, str] | None = None,
    cmap: str = "viridis",
    ncols: int | None = None,
    max_points: int = 20000,
    point_size: float = 6.0,
    seed: int = 0,
    elev: float = 20.0,
    azim: float = -60.0,
):
    """Several 3-D embeddings side by side, one shared colour scale (CEBRA style).

    Each panel is one embedding (for example ACORN and CEBRA of the same recording, or one
    panel per recording), projected on its first three principal components when it has more
    than three dimensions. Panels share the colour scale, so colours mean the same thing
    everywhere. Titles of method names (ACORN, CEBRA, ...) use the method colour.

    Parameters
    ----------
    embeddings : dict[str, array-like]
        ``{panel name: embedding of shape (n, d)}``, e.g. ``model.transform(x, key)``.
    labels : array-like or dict[str, array-like]
        Colour variable of shape ``(n,)``: one array for all panels, or one per panel
        name (panels may then have different ``n``).
    label_name : str, optional
        Name of the colour variable (colour bar label / legend title).
    title : str, optional
        Figure title.
    subtitles : dict[str, str], optional
        A line of text under a panel's title, e.g. its test R².
    categories : dict[int, str], optional
        Treat ``labels`` as categories and name each value (``{0: "left", 1: "right"}``);
        a legend replaces the colour bar. Omit for a continuous variable.
    cmap : str, optional
        Colormap of a continuous variable.
    ncols : int, optional
        Panels per row (default: all in one row).
    max_points : int, optional
        Subsample each embedding to this many points for speed.
    point_size : float, optional
    seed : int, optional
        Subsampling seed.
    elev, azim : float, optional
        3-D view angles, shared by all panels.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib as mpl
    from matplotlib.lines import Line2D

    names = [str(k) for k in embeddings]
    if not names:
        raise ValueError("embeddings is empty")
    zs = {k: _to_numpy(embeddings[k]) for k in names}
    ys = {
        k: _to_numpy(labels[k] if isinstance(labels, Mapping) else labels).reshape(-1)
        for k in names
    }
    for k in names:
        if zs[k].ndim != 2 or zs[k].shape[0] != ys[k].shape[0]:
            raise ValueError(
                f"embedding {zs[k].shape} and labels {ys[k].shape} of panel {k!r} must match"
            )
        if zs[k].shape[1] < 3:
            raise ValueError(f"panel {k!r} has {zs[k].shape[1]} dims, fewer than 3")
    ncols = min(ncols or len(names), len(names))
    nrows = -(-len(names) // ncols)

    plt = pyplot()
    with style_context():
        discrete = categories is not None
        if categories is not None:
            classes = sorted(categories)
            colours = plt.get_cmap("tab10")(np.arange(len(classes)))
        else:
            everything = np.concatenate(list(ys.values()))
            norm = mpl.colors.Normalize(float(everything.min()), float(everything.max()))
        # Room for the legend on the right: as wide as its longest line.
        legend_in = 0.0
        if categories is not None:
            longest = max(len(str(label_name)), *(len(str(categories[k])) for k in classes))
            legend_in = 0.5 + 0.078 * longest
        width = 3.9 * ncols + max(1.1, legend_in + 0.3)
        fig = plt.figure(figsize=(width, 3.9 * nrows + 0.8))
        grid = fig.add_gridspec(
            nrows,
            ncols,
            left=0.0,
            right=1 - (legend_in + 0.15) / width if discrete else 0.9,
            bottom=0.0,
            top=0.86,
            wspace=0.0,
            hspace=0.12,
        )
        for i, name in enumerate(names):
            ax = fig.add_subplot(grid[i // ncols, i % ncols], projection="3d")
            z, y = zs[name], ys[name]
            if z.shape[0] > max_points:
                keep = np.sort(
                    np.random.default_rng(seed).choice(z.shape[0], max_points, replace=False)
                )
                z, y = z[keep], y[keep]
            if z.shape[1] > 3:
                z = _pca(z, 3)
            kwargs: dict[str, Any] = {
                "s": point_size,
                "linewidths": 0,
                "rasterized": True,
                "depthshade": True,
            }
            if discrete:
                for colour, cls in zip(colours, classes, strict=True):
                    m = y == cls
                    ax.scatter(z[m, 0], z[m, 1], z[m, 2], color=[colour], alpha=0.85, **kwargs)
            else:
                ax.scatter(
                    z[:, 0], z[:, 1], z[:, 2], c=y, cmap=cmap, norm=norm, alpha=0.9, **kwargs
                )
            lo, hi = z.min(axis=0), z.max(axis=0)
            centre, half = (lo + hi) / 2, float((hi - lo).max()) / 2 * 1.02 + 1e-9
            ax.set_xlim(centre[0] - half, centre[0] + half)
            ax.set_ylim(centre[1] - half, centre[1] + half)
            ax.set_zlim(centre[2] - half, centre[2] + half)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=elev, azim=azim)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_ticklabels([])
                axis.pane.set_facecolor((1, 1, 1, 0))
                axis.pane.set_edgecolor("#DDE1E6")
                axis._axinfo["grid"]["color"] = "#E9ECEF"
                axis._axinfo["grid"]["linewidth"] = 0.6
                axis._axinfo["tick"]["inward_factor"] = 0.0
                axis._axinfo["tick"]["outward_factor"] = 0.0
            for setter, text in ((ax.set_xlabel, "PC 1"), (ax.set_ylabel, "PC 2")):
                setter(text, fontsize=8, color=MUTED, labelpad=-10)
            ax.set_zlabel("PC 3", fontsize=8, color=MUTED, labelpad=-10)
            ax.set_title(
                name,
                loc="center",
                fontsize=13,
                fontweight="bold",
                color=_panel_title_color(name),
                pad=12,
            )
            if subtitles and name in subtitles:
                ax.text2D(
                    0.5,
                    1.0,
                    subtitles[name],
                    transform=ax.transAxes,
                    ha="center",
                    va="top",
                    fontsize=9.5,
                    color=MUTED,
                )
        if categories is not None:
            handles = [Line2D([], [], marker="o", ls="", color=c, markersize=7) for c in colours]
            fig.legend(
                handles,
                [categories[k] for k in classes],
                title=label_name,
                loc="center right",
                bbox_to_anchor=(1.0, 0.45),
                frameon=False,
            )
        else:
            cax = fig.add_axes([0.925, 0.2, 0.012, 0.42])
            cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
            cbar.set_label(label_name)
            cbar.outline.set_visible(False)
            cbar.ax.tick_params(length=0)
        if title:
            fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold", y=0.985)
    return finish(fig)
