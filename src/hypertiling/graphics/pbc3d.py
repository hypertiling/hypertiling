"""Pictures of periodic lattices on their surface, from :mod:`hypertiling.pbc.surface`.

:func:`plot_net` draws the net of a surface: the surface cut open into a disk along the meridians of its handles
and a chain of paths, see :func:`hypertiling.pbc.surface.net`, with the lattice on it.  Every piece of the boundary
appears twice, once for each side of the cut, and the two copies are glued back together on the surface.
"""

import numpy as np

from ..pbc import surface

# The first eight handles get these colours, in this order (a categorical order checked for colour-blind readers);
# any further handles are drawn in gray and told apart by their labels alone.
HANDLE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
_OTHER = "#8c8c8c"
_INK, _INK_SOFT = "#191919", "#666666"
_TILES = ["#f2f2f2", "#e3e3e3", "#d6d6d6", "#ebebeb", "#dcdcdc", "#cfcfcf"]  # pale tints that tell tiles apart


def _tile_colors(nbrs):
    """A colour index for every site such that neighbours differ, greedily, largest degree first."""
    color = np.full(len(nbrs), -1)
    for c in sorted(range(len(nbrs)), key=lambda c: -len(set(nbrs[c]))):
        used = {color[d] for d in nbrs[c]}
        color[c] = next(k for k in range(len(nbrs) + 1) if k not in used)
    return color


def _sites(net):
    """The vertices of the net that are copies of sites, and the site of each."""
    mesh = net.mesh
    vertices = np.flatnonzero(mesh.kind[net.origin] == surface.SITE)
    return vertices, net.origin[vertices]


def _edge_segments(net):
    """The pieces of the lattice edges in the net, as pairs of net vertices (each piece once)."""
    mesh = net.mesh
    sides = np.flatnonzero(np.isin(mesh.tri_edges.ravel(), mesh.polyline_edges.ravel()))
    corner = net.triangles.ravel()
    after = sides - sides % 3 + (sides + 1) % 3
    pairs = np.sort(np.stack([corner[sides], corner[after]], axis=1), axis=1)
    return np.unique(pairs, axis=0)


def plot_net(net, *, site_values=None, tiles=True, labels=True, ax=None, cmap="Blues"):
    """Draw the net of a surface with the lattice on it, with matplotlib.

    The disk is the surface cut open along the meridians of its handles and the chain of
    :func:`hypertiling.pbc.surface.net`.  The two copies A_k and B_k of meridian k are drawn as thick arcs in the
    colour of handle k; the loop of handle k, the path from A_k to B_k, as dashed lines in the same colour; and the
    paths between the handles in gray.  Each of them appears on two pieces of the boundary, which the surface glues
    together.  Sites on a cut appear once for every piece of the cut they lie on.

    Parameters
    ----------
    net : hypertiling.pbc.surface.Net
        From :func:`hypertiling.pbc.surface.net`.
    site_values : array_like of float, shape (n,), optional
        A value for every site, such as an eigenvector, shown as the colour of the sites and their tiles.
    tiles : bool, default True
        Shade the tile of every site, so that the p-gons show.
    labels : bool, default True
        Name the arcs of the holes A1, B1, ... on the boundary.
    ax : matplotlib.axes.Axes, optional
        Where to draw; a new figure if not given.
    cmap : str or matplotlib colormap, default "Blues"
        The colormap for site_values.

    Returns
    -------
    matplotlib.axes.Axes

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> from hypertiling.pbc import HyperbolicPBCGraph
    >>> ax = plot_net(surface.net(HyperbolicPBCGraph(3, 8, "R2.1")))
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.lines import Line2D

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))
    mesh, xy, genus = net.mesh, net.xy, net.genus
    n_sites = int(np.count_nonzero(mesh.kind == surface.SITE))
    values = None
    if site_values is not None:
        values = np.asarray(site_values, dtype=float)
        if values.shape != (n_sites,):
            raise ValueError(f"[hypertiling] Error: site_values needs one value for each of the {n_sites} sites.")
        norm = plt.Normalize(values.min(), values.max())
        colormap = plt.get_cmap(cmap)

    if tiles:
        if values is not None:
            face = colormap(norm(values[mesh.site]))
            face[:, 3] = 0.45
        else:
            nbrs = [[] for _ in range(n_sites)]
            for row in mesh.polylines:
                nbrs[row[0]].append(row[-1])
                nbrs[row[-1]].append(row[0])
            face = np.array(_TILES)[_tile_colors(nbrs) % len(_TILES)][mesh.site]
        ax.add_collection(PolyCollection(xy[net.triangles], facecolors=face, edgecolors=face, linewidths=0.2))

    pairs = _edge_segments(net)
    ax.add_collection(LineCollection(xy[pairs], colors=_INK, linewidths=0.8, zorder=3))

    # the boundary, piece by piece
    ends = np.append(net.segments, len(net.boundary))
    loop = np.append(net.boundary, net.boundary[0])
    for s, (kind, index, part) in enumerate(net.labels):
        points = xy[loop[ends[s]:ends[s + 1] + 1]]
        # holes 2k - 2 and 2k - 1 are A_k and B_k, path 2k - 2 is the loop of handle k (counted along the chain)
        handle = index // 2 if kind == "hole" or index % 2 == 0 else None
        color = _OTHER if handle is None or handle >= len(HANDLE_COLORS) else HANDLE_COLORS[handle]
        if kind == "hole":
            ax.plot(points[:, 0], points[:, 1], color=color, linewidth=4, solid_capstyle="butt", zorder=4)
            if labels:
                middle = points[len(points) // 2]
                name = f"{'AB'[index % 2]}{index // 2 + 1}"
                ax.text(*(middle * 1.08), name, ha="center", va="center", fontsize=9, color=_INK, zorder=5)
        else:
            style = "--" if handle is not None else "-"
            ax.plot(points[:, 0], points[:, 1], color=color if handle is not None else _OTHER, linewidth=1.5,
                    linestyle=style, zorder=4)

    vertices, site = _sites(net)
    if values is not None:
        dots = ax.scatter(*xy[vertices].T, c=values[site], cmap=colormap, norm=norm, s=28, edgecolors=_INK,
                          linewidths=0.6, zorder=6)
        plt.colorbar(dots, ax=ax, shrink=0.7, label="site value")
    else:
        ax.scatter(*xy[vertices].T, s=14, color=_INK, zorder=6)

    legend = [Line2D([], [], color=_INK_SOFT, linewidth=4, label="meridian copies A_k, B_k"),
              Line2D([], [], color=_INK_SOFT, linewidth=1.5, linestyle="--", label="loop of handle k (A_k to B_k)"),
              Line2D([], [], color=_OTHER, linewidth=1.5, label="path between handles")]
    legend += [Line2D([], [], color=HANDLE_COLORS[k], linewidth=4, label=f"handle {k + 1}")
               for k in range(min(genus, len(HANDLE_COLORS)))]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=9)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax
