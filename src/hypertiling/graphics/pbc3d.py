"""Pictures of periodic lattices on their surface, from :mod:`hypertiling.pbc.surface`.

:func:`plot_pbc_graph_3d` draws a lattice on its closed surface in space, a sphere with g handles (see
:func:`hypertiling.pbc.surface.embed`): interactively with plotly (an optional dependency, ``pip install
hypertiling[plot3d]``), or as a static picture with matplotlib.  Values or colours on the sites and on the edges show
data on the lattice.

:func:`plot_net` draws the net of a surface: the surface cut open into a disk along the meridians of its handles
and a chain of paths, see :func:`hypertiling.pbc.surface.net`, with the lattice on it.  Every piece of the boundary
appears twice, once for each side of the cut, and the two copies are glued back together on the surface.
"""

from typing import NamedTuple

import numpy as np

from ..pbc import surface

# The first eight handles get these colours, in this order (a categorical order checked for colour-blind readers);
# any further handles are drawn in gray and told apart by their labels alone.
HANDLE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
_OTHER = "#8c8c8c"
_INK, _INK_SOFT = "#191919", "#666666"
_TILES = ["#f2f2f2", "#e3e3e3", "#d6d6d6", "#ebebeb", "#dcdcdc", "#cfcfcf"]  # pale tints that tell tiles apart

# Colour scales for site values, from low to high.  Values of one sign take one hue, light to dark; values of both
# signs (an eigenvector, spins) take blue below 0 and red above, with gray at 0 and the same lightness on both arms.
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# Edge values of one sign take a hue of their own, which neither scale of the sites uses, and start dark enough (2.2:1
# against white) that thin lines with small values stay visible.  Steps of the categorical green in OKLCH, lightness
# 0.74 down to 0.37 (the darkest blue), validated as an ordinal ramp.
EDGE_SEQUENTIAL = ["#84bb83", "#66a665", "#479147", "#237d28", "#01660f", "#014f0a"]
DIVERGING = ["#0e3d7e", "#1757ac", "#257de0", "#6aabf1", "#9dc8f7", "#efefef",
             "#f4b0aa", "#ea8780", "#d04947", "#9d2b2c", "#721c1d"]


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


# --- the lattice on its surface in space ---------------------------------------------------------------------------


_LIFT = 0.004  # how far curves are drawn above the surface (the sphere has radius 1, a tube at least ~0.08)
_SITE_LIFT = 0.012  # and the sites: plotly draws a marker as a disk at the depth of its centre, which a slope would cut
_SURFACE = "#e3e3e3"  # the surface without tiles
_TILES_3D = ["#f2f2f2", "#cdcdcd", "#e0e0e0", "#bababa", "#e9e9e9", "#d6d6d6"]  # wider steps: the shading mutes tints
_VIEW = (35.0, -60.0)  # elevation and azimuth of the default view, in degrees


def _values(values, count, what):
    """values as a float array of one finite value per site or edge (what), or None."""
    if values is None:
        return None
    values = np.asarray(values, dtype=float)
    if values.shape != (count,):
        raise ValueError(f"[hypertiling] Error: {what}_values needs one value for each of the {count} {what}s.")
    if not np.isfinite(values).all():
        raise ValueError(f"[hypertiling] Error: {what}_values must be finite.")
    return values


def _colors(colors, count, what):
    """Colours for the sites or edges (what), as hex strings, one for each: from one colour or one for each."""
    if colors is None:
        return None
    from matplotlib.colors import is_color_like, to_hex

    if isinstance(colors, str) or (is_color_like(colors) and np.ndim(colors) == 1 and count not in (3, 4)):
        colors = [colors] * count
    if len(colors) != count or not all(is_color_like(c) for c in colors):
        raise ValueError(f"[hypertiling] Error: {what}_colors needs one colour, or one for each of the {count} "
                         f"{what}s.")
    return [to_hex(c, keep_alpha=False) for c in colors]


def _value_scale(values, cmap, vmin=None, vmax=None, sequential=SEQUENTIAL):
    """The colours of the scale for values (low to high, hex) and its range.

    The range runs from the least to the greatest value, or from vmin to vmax where given.  By default, a range with
    both signs gets DIVERGING, made symmetric around 0, and a range of one sign sequential (SEQUENTIAL for sites,
    EDGE_SEQUENTIAL for edges); cmap, a matplotlib colormap or its name, replaces either, over the range as it is.
    """
    lo = float(values.min()) if vmin is None else float(vmin)
    hi = float(values.max()) if vmax is None else float(vmax)
    if lo > hi:
        raise ValueError("[hypertiling] Error: vmin must not be greater than vmax.")
    if cmap is None and lo < 0 < hi:
        top = max(-lo, hi)
        return DIVERGING, -top, top
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    if cmap is None:
        return sequential, lo, hi
    import matplotlib
    from matplotlib.colors import to_hex

    colormap = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
    return [to_hex(colormap(x)) for x in np.linspace(0, 1, 11)], lo, hi


class _Style(NamedTuple):
    """What colours the sites (and their tiles) and the edges get: values on a scale (colours, low, high), explicit
    colours (hex, one each), or neither (None)."""

    site_values: np.ndarray
    site_scale: tuple
    site_colors: list
    edge_values: np.ndarray
    edge_scale: tuple
    edge_colors: list


def _style(emb, site_values, site_colors, edge_values, edge_colors, cmap, vmin, vmax):
    """The colours of a picture, checked; see plot_pbc_graph_3d."""
    n_sites, n_edges = len(emb.sites), len(emb.edges)
    if site_values is not None and site_colors is not None:
        raise ValueError("[hypertiling] Error: give site_values or site_colors, not both.")
    if edge_values is not None and edge_colors is not None:
        raise ValueError("[hypertiling] Error: give edge_values or edge_colors, not both.")
    site_values, edge_values = _values(site_values, n_sites, "site"), _values(edge_values, n_edges, "edge")
    return _Style(site_values, None if site_values is None else _value_scale(site_values, cmap, vmin, vmax),
                  _colors(site_colors, n_sites, "site"),
                  edge_values,
                  None if edge_values is None else _value_scale(edge_values, cmap, vmin, vmax, EDGE_SEQUENTIAL),
                  _colors(edge_colors, n_edges, "edge"))


def _categories(colors):
    """Distinct colours as a stepped plotly colour scale, and the index of every colour in it: numbers are more compact
    in a page than colours, and plotly takes a colour scale where it takes no list of colours."""
    palette, index = np.unique(np.asarray(colors), return_inverse=True)
    palette = palette.tolist() * (2 if len(palette) == 1 else 1)
    steps = np.repeat(np.linspace(0, 1, len(palette) + 1), 2)[1:-1].reshape(-1, 2)
    scale = [[x, c] for pair, c in zip(steps, palette) for x in pair]
    return scale, index, (-0.5, len(palette) - 0.5)


def _neighbours(edges, n_sites):
    nbrs = [[] for _ in range(n_sites)]
    for c, d in edges.tolist():
        nbrs[c].append(d)
        nbrs[d].append(c)
    return nbrs


def _lifted(emb):
    """The curves of the edges, the sites and the meridians, moved along the normal of the surface (see _LIFT)."""
    curves = [curve + _LIFT * up for curve, up in zip(emb.curves, emb.normals)]
    sites = emb.sites * (1 + _SITE_LIFT)
    meridians = []
    for tube, curve in zip(emb.tubes, emb.meridians):
        mid = (len(tube.s) - 1) // 2
        meridians.append(curve + _LIFT / tube.radius * (curve - tube.axis[mid]))
    return curves, sites, meridians


def _toward(view):
    """The unit vector from the middle of the picture to the eye, for a view (elevation, azimuth) in degrees."""
    elev, azim = np.radians(view)
    return np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])


def _plotly():
    try:
        import plotly.graph_objects as go
    except ImportError as error:
        raise ImportError("[hypertiling] Error: plot_pbc_graph_3d needs plotly for backend='plotly': pip install "
                          "'hypertiling[plot3d]' (or plotly), or use backend='matplotlib'.") from error
    return go


def _joined(curves):
    """The curves as one array of points with a row of NaN after each, and the index of the curve of every row."""
    rows = np.concatenate([np.vstack([c, np.full((1, 3), np.nan)]) for c in curves])
    index = np.repeat(np.arange(len(curves)), [len(c) + 1 for c in curves])
    return rows, index


def _colorscale(colors):
    return [[x, c] for x, c in zip(np.linspace(0, 1, len(colors)), colors)]


def _colorbar(title, x):
    return dict(title=dict(text=title), thickness=14, len=0.6, x=x)


def _plotly_figure(emb, style, tiles, meridians, title, view):
    go = _plotly()
    curves, sites, rings = _lifted(emb)
    n_sites = len(emb.sites)
    v, tri = emb.vertices.astype(np.float32), emb.triangles.astype(np.int32)  # compact in the page
    mesh = dict(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=tri[:, 0], j=tri[:, 1], k=tri[:, 2], name="surface",
                hoverinfo="skip", flatshading=False, showscale=False,
                lighting=dict(ambient=0.55, diffuse=0.55, specular=0.08, roughness=0.8, fresnel=0.05),
                lightposition=dict(x=1e4, y=-1e4, z=3e4))
    bars = 0  # colour bars so far, side by side
    if tiles and style.site_values is not None:
        colors, lo, hi = style.site_scale
        mesh.update(intensity=style.site_values[emb.site], intensitymode="cell", colorscale=_colorscale(colors),
                    cmin=lo, cmax=hi)
    elif tiles:  # a colour index for every triangle, on a scale of steps: numbers are more compact than colours
        if style.site_colors is not None:
            scale, index, (lo, hi) = _categories(style.site_colors)
        else:
            tile = _tile_colors(_neighbours(emb.edges, n_sites)) % len(_TILES_3D)
            scale, index, (lo, hi) = _categories(np.array(_TILES_3D)[tile])
        mesh.update(intensity=index[emb.site].astype(np.int16), intensitymode="cell", cmin=lo, cmax=hi,
                    colorscale=scale)
    else:
        mesh.update(color=_SURFACE)
    traces = [go.Mesh3d(**mesh)]

    xyz, index = _joined(curves)
    gap = np.isnan(xyz[:, 0])
    ends = np.vstack([emb.edges, [[-1, -1]]])[np.where(gap, len(emb.edges), index)]
    line = dict(color=_INK, width=3)
    if style.edge_values is not None:
        colors, lo, hi = style.edge_scale
        line.update(color=np.where(gap, lo, style.edge_values[index]), colorscale=_colorscale(colors), cmin=lo,
                    cmax=hi, showscale=True, colorbar=_colorbar("edge value", 1.0), width=5)
        bars += 1
        hover = "edge %{customdata[0]}: sites %{customdata[1]} and %{customdata[2]}, value %{line.color:.4g}"
    else:
        if style.edge_colors is not None:
            scale, which, (lo, hi) = _categories(style.edge_colors)
            line.update(color=which[index], colorscale=scale, cmin=lo, cmax=hi, width=5)
        hover = "edge %{customdata[0]}: sites %{customdata[1]} and %{customdata[2]}"
    traces.append(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines", name="edges", line=line,
                               connectgaps=False, showlegend=False, customdata=np.column_stack([index, ends]),
                               hovertemplate=hover + "<extra></extra>"))
    if meridians:
        for k, ring in enumerate(rings):
            color = HANDLE_COLORS[k] if k < len(HANDLE_COLORS) else _OTHER
            traces.append(go.Scatter3d(x=ring[:, 0], y=ring[:, 1], z=ring[:, 2], mode="lines",
                                       name=f"meridian of handle {k + 1}", line=dict(color=color, width=7),
                                       hoverinfo="name"))
    marker = dict(size=5, color=_INK)
    text = [f"site {c}" for c in range(n_sites)]
    if style.site_values is not None:
        colors, lo, hi = style.site_scale
        marker.update(size=6, color=style.site_values, colorscale=_colorscale(colors), cmin=lo, cmax=hi,
                      line=dict(color=_INK, width=1), colorbar=_colorbar("site value", 1.0 + 0.12 * bars))
        text = [f"site {c}: {x:.4g}" for c, x in enumerate(style.site_values)]
    elif style.site_colors is not None:
        marker.update(size=6, color=style.site_colors, line=dict(color=_INK, width=1))
    traces.append(go.Scatter3d(x=sites[:, 0], y=sites[:, 1], z=sites[:, 2], mode="markers", name="sites",
                               marker=marker, hovertext=text, hoverinfo="text", showlegend=False))

    hidden = dict(visible=False, showbackground=False)
    extent = emb.vertices.max(axis=0) - emb.vertices.min(axis=0)
    box = extent / extent.max()  # the largest side 1, so that one distance of the eye frames every surface alike
    eye = 1.3 * _toward(view)
    fig = go.Figure(traces)
    lines = title.split("\n") if title else []  # the first line as the title, the others smaller below it
    text = lines[0] + "".join(f"<br><span style='font-size:13px'>{line}</span>" for line in lines[1:]) if lines else ""
    fig.update_layout(title=dict(text=text, font=dict(color=_INK)) if title else None, showlegend=bool(meridians),
                      legend=dict(x=0, y=1, bgcolor="rgba(0,0,0,0)"), paper_bgcolor="white",
                      margin=dict(l=0, r=0, b=0, t=30 + 20 * len(lines) if title else 0),
                      scene=dict(xaxis=hidden, yaxis=hidden, zaxis=hidden, aspectmode="manual", bgcolor="white",
                                 aspectratio=dict(x=box[0], y=box[1], z=box[2]),
                                 camera=dict(eye=dict(x=eye[0], y=eye[1], z=eye[2]), up=dict(x=0, y=0, z=1))))
    return fig


def _visible(points, vertices, triangles, toward, cells=256, slack=1e-3):
    """Which points no triangle hides, as seen from far away in the direction toward (an orthographic z-buffer).

    The triangles are sorted into a grid of cells over the picture by their bounding boxes; every point is tested
    against the triangles of its cell.  A point is hidden if a triangle over it in the picture is nearer to the eye
    by more than slack.
    """
    across = np.cross([0.0, 0.0, 1.0], toward)
    if np.linalg.norm(across) < 1e-9:  # looking along z
        across = np.array([0.0, 1.0, 0.0])
    across /= np.linalg.norm(across)
    screen = np.stack([across, np.cross(toward, across)], axis=1)
    flat, depth = vertices @ screen, vertices @ toward
    corner = flat[triangles]
    low = flat.min(axis=0)
    size = (flat.max(axis=0) - low).max() / cells * (1 + 1e-9)
    c0 = np.floor((corner.min(axis=1) - low) / size).astype(np.int64)
    c1 = np.floor((corner.max(axis=1) - low) / size).astype(np.int64)
    nx, ny = c1[:, 0] - c0[:, 0] + 1, c1[:, 1] - c0[:, 1] + 1
    count = nx * ny
    tri = np.repeat(np.arange(len(triangles)), count)
    offset = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    key = (c0[tri, 0] + offset % nx[tri]) * (cells + 2) + c0[tri, 1] + offset // nx[tri]
    order = np.argsort(key, kind="stable")
    key, tri = key[order], tri[order]

    at = np.clip(np.floor((points @ screen - low) / size).astype(np.int64), 0, cells + 1)
    wanted = at[:, 0] * (cells + 2) + at[:, 1]
    start, stop = np.searchsorted(key, wanted), np.searchsorted(key, wanted, side="right")
    n_tests = stop - start
    point = np.repeat(np.arange(len(points)), n_tests)
    t = tri[np.repeat(start, n_tests) + np.arange(n_tests.sum()) - np.repeat(np.cumsum(n_tests) - n_tests, n_tests)]
    a, b, c = corner[t, 0], corner[t, 1], corner[t, 2]
    p = points[point] @ screen
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        u = ((p[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (p[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / det
        w = ((b[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p[:, 0] - a[:, 0])) / det
    inside = (np.abs(det) > 1e-15) & (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9)
    z = depth[triangles[t]]
    nearer = (1 - u - w) * z[:, 0] + u * z[:, 1] + w * z[:, 2] > points[point] @ toward + slack
    return np.bincount(point[inside & nearer], minlength=len(points)) == 0


def _matplotlib_axes(emb, style, tiles, meridians, title, view, ax):
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba_array
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    if ax is None:
        ax = plt.figure(figsize=(8, 8)).add_subplot(projection="3d")
    elif ax.name != "3d":
        raise ValueError("[hypertiling] Error: ax must be a 3D axes, as from add_subplot(projection='3d').")
    curves, sites, rings = _lifted(emb)
    n_sites, toward = len(emb.sites), _toward(view)
    v, tri = emb.vertices, emb.triangles

    def scale(colors_lo_hi):
        colors, lo, hi = colors_lo_hi
        return LinearSegmentedColormap.from_list("values", colors), Normalize(lo, hi)

    if tiles and style.site_values is not None:
        colormap, norm = scale(style.site_scale)
        face = colormap(norm(style.site_values[emb.site]))
    elif tiles and style.site_colors is not None:
        face = to_rgba_array(style.site_colors)[emb.site]
    elif tiles:
        tile = _tile_colors(_neighbours(emb.edges, n_sites)) % len(_TILES_3D)
        face = to_rgba_array(np.array(_TILES_3D)[tile][emb.site])
    else:
        face = np.tile(to_rgba_array(_SURFACE), (len(tri), 1))
    # shade by a light above and to the left of the eye, as plotly does
    normal = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    light = toward + np.array([0.0, 0.0, 0.8]) + 0.4 * np.cross(toward, [0.0, 0.0, 1.0])
    face[:, :3] *= (0.62 + 0.38 * np.clip(normal @ (light / np.linalg.norm(light)), 0, 1))[:, None]
    ax.computed_zorder = False
    ax.add_collection3d(Poly3DCollection(v[tri], facecolors=face, edgecolors=face, linewidths=0.3, zorder=1))

    # lines and sites: only what the surface does not hide
    seen = _visible(np.concatenate(curves + rings + [sites]), v, tri, toward)
    lengths = [len(c) for c in curves + rings]
    split = np.split(seen[:-n_sites], np.cumsum(lengths)[:-1])

    def pieces(curve, ok):
        both = ok[1:] & ok[:-1]
        return np.stack([curve[:-1][both], curve[1:][both]], axis=1)

    drawn = [pieces(c, ok) for c, ok in zip(curves, split)]
    owner = np.repeat(np.arange(len(curves)), [len(d) for d in drawn])  # the edge of every piece
    edges = Line3DCollection(np.concatenate(drawn), colors=_INK, linewidths=0.9, zorder=3)
    if style.edge_values is not None:
        colormap, norm = scale(style.edge_scale)
        edges.set_color(colormap(norm(style.edge_values[owner])))
        edges.set_linewidth(1.6)
        plt.colorbar(ScalarMappable(norm, colormap), ax=ax, shrink=0.6, pad=0.02, label="edge value")
    elif style.edge_colors is not None:
        edges.set_color(to_rgba_array(style.edge_colors)[owner])
        edges.set_linewidth(1.6)
    ax.add_collection3d(edges)
    if meridians:
        for k, (ring, ok) in enumerate(zip(rings, split[len(curves):])):
            color = HANDLE_COLORS[k] if k < len(HANDLE_COLORS) else _OTHER
            ax.add_collection3d(Line3DCollection(pieces(ring, ok), colors=color, linewidths=2.2, zorder=2,
                                                 label=f"meridian of handle {k + 1}"))
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    front = seen[-n_sites:]
    if style.site_values is not None:
        colormap, norm = scale(style.site_scale)
        dots = ax.scatter(*sites[front].T, c=style.site_values[front], cmap=colormap, norm=norm, s=30,
                          edgecolors=_INK, linewidths=0.6, depthshade=False, zorder=4)
        plt.colorbar(dots, ax=ax, shrink=0.6, pad=0.02, label="site value")
    elif style.site_colors is not None:
        ax.scatter(*sites[front].T, c=np.array(style.site_colors)[front], s=30, edgecolors=_INK, linewidths=0.6,
                   depthshade=False, zorder=4)
    else:
        ax.scatter(*sites[front].T, s=12, color=_INK, depthshade=False, zorder=4)

    low, high = v.min(axis=0), v.max(axis=0)
    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_zlim(low[2], high[2])
    ax.set_box_aspect(high - low, zoom=1.2)
    ax.set_proj_type("ortho")
    ax.view_init(elev=view[0], azim=view[1])
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=10 if "\n" in title else None)
    return ax


def plot_pbc_graph_3d(emb, *, site_values=None, site_colors=None, edge_values=None, edge_colors=None, tiles=True,
                      meridians=False, backend="plotly", cmap=None, vmin=None, vmax=None, title=None, view=_VIEW,
                      ax=None):
    """Draw a lattice on its closed surface in space: a sphere with g handles.

    The surface comes from :func:`hypertiling.pbc.surface.embed`: the sphere carries all sites, and every handle is a
    tube that arches out of the sphere and flares into it at both ends.  The edges of the lattice are drawn as curves on
    the surface that keep the rotation system (around every site, the edges leave in the order of its neighbours) and
    never cross.  The tiles, the p-gons around the sites, are shaded so that neighbours differ.  The picture shows the
    topology of the lattice, not its geometry: the tiles are stretched, most of all next to the handles.

    Data on the lattice can colour the sites (and their tiles) and the edges: numbers on a colour scale (an eigenvector,
    a spin configuration, a bond energy or current), or colours chosen for each (sublattices, a colouring).

    With plotly, the picture is interactive (rotate, zoom, hover over sites and edges) and saves as a standalone web
    page with ``fig.write_html("lattice.html")``.  plotly is an optional dependency: ``pip install
    hypertiling[plot3d]``.  With matplotlib, it is a static picture; the surface hides the parts of the lattice behind
    it, as seen from ``view``.

    Parameters
    ----------
    emb : hypertiling.pbc.surface.SurfaceEmbedding, HyperbolicPBCGraph or CosetGraph
        The embedding from :func:`hypertiling.pbc.surface.embed`, or a lattice, which is embedded with its defaults.
        Only simple lattices of genus >= 1 can be drawn (``pbc_menu(p, q, simple=True)``).
    site_values : array_like of float, shape (n,), optional
        A value for every site, such as an eigenvector or a spin configuration, shown as the colour of the sites and,
        with tiles, of their tiles, with a colour bar.
    site_colors : colour or sequence of n colours, optional
        Instead of site_values: the colour of the sites and their tiles, as matplotlib takes colours ("tab:red",
        "#1f77b4", (0.2, 0.4, 0.6)); one colour for all, or one for every site.
    edge_values : array_like of float, shape (E,), optional
        A value for every edge, numbered as the sides of the lattice name them (``emb.edges``), shown as the colour of
        the edges, with a colour bar of its own.
    edge_colors : colour or sequence of E colours, optional
        Instead of edge_values: the colour of the edges, one for all or one for every edge.
    tiles : bool, default True
        Shade the tile of every site.
    meridians : bool, default False
        Draw the meridian of every handle as a coloured ring around its tube: the curves along which the surface was
        cut open (see :func:`plot_net`, which uses the same colours).
    backend : {"plotly", "matplotlib"}, default "plotly"
    cmap : str or matplotlib colormap, optional
        The colour scale for site_values and edge_values.  By default, values of both signs get a diverging scale
        symmetric around 0 (blue below, red above), site values of one sign a sequential blue scale and edge values of
        one sign a sequential green one.
    vmin, vmax : float, optional
        The range of the colour scale, for site values and edge values alike, so that pictures of different data can be
        compared; by default the least and the greatest value.  Values outside it take the colour at its end.  A range
        around 0 is made symmetric for the diverging scale; with cmap it is used as given.
    title : str, optional
        Lines separated by ``"\\n"``; with plotly, the lines after the first are set smaller.
    view : (float, float), default (35, -60)
        Elevation and azimuth of the eye in degrees, as in matplotlib's ``view_init``.  The handles lie around the
        equator (elevation 0), or along a spiral in several rows at high genus.
    ax : mpl_toolkits.mplot3d.axes3d.Axes3D, optional
        Where to draw with matplotlib; a new figure if not given.

    Returns
    -------
    plotly.graph_objects.Figure or mpl_toolkits.mplot3d.axes3d.Axes3D
        Depending on backend.

    Raises
    ------
    ValueError
        For an unknown backend, values or colours of the wrong number or kind, both values and colours for the sites
        or for the edges, vmin > vmax, or as :func:`hypertiling.pbc.surface.embed` raises.
    ImportError
        If backend is "plotly" and plotly is not installed.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> from hypertiling.pbc import HyperbolicPBCGraph
    >>> emb = surface.embed(HyperbolicPBCGraph(3, 8, "R2.1"))
    >>> ax = plot_pbc_graph_3d(emb, backend="matplotlib")
    >>> ax = plot_pbc_graph_3d(emb, backend="matplotlib", site_colors=["tab:orange", "tab:blue"] * 8)
    >>> fig = plot_pbc_graph_3d(emb, edge_values=np.arange(24.0))  # doctest: +SKIP
    >>> fig.write_html("R2.1.html")  # doctest: +SKIP
    """
    if backend not in ("plotly", "matplotlib"):
        raise ValueError(f"[hypertiling] Error: backend must be 'plotly' or 'matplotlib', not {backend!r}.")
    if ax is not None and backend != "matplotlib":
        raise ValueError("[hypertiling] Error: ax is for backend='matplotlib'.")
    if backend == "plotly":
        _plotly()  # fail early, before the embedding
    if not isinstance(emb, surface.SurfaceEmbedding):
        emb = surface.embed(emb)
    style = _style(emb, site_values, site_colors, edge_values, edge_colors, cmap, vmin, vmax)
    view = tuple(float(x) for x in view)
    if backend == "plotly":
        return _plotly_figure(emb, style, tiles, meridians, title, view)
    return _matplotlib_axes(emb, style, tiles, meridians, title, view, ax)
