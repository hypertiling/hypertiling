"""Tests of hypertiling.graphics.pbc3d: pictures of periodic lattices on their surface.

The pictures are checked for what they draw (one trace or collection per part, the right number of points, the colours
of the tiles and of site values), not for how they look.  The hidden-line test of the matplotlib pictures is checked
on a sphere and a single triangle, and the example script end to end.  plotly is optional (``pip install
hypertiling[plot3d]``): without it, only the tests of the plotly pictures are skipped.
"""
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Path3DCollection, Poly3DCollection  # noqa: E402

from hypertiling import HyperbolicGraph  # noqa: E402
from hypertiling.graphics import pbc3d  # noqa: E402
from hypertiling.graphics.pbc3d import plot_net, plot_pbc_graph_3d  # noqa: E402
from hypertiling.pbc import HyperbolicPBCGraph, surface  # noqa: E402

needs_plotly = pytest.mark.skipif(importlib.util.find_spec("plotly") is None,
                                  reason="plotly is not installed (pip install hypertiling[plot3d])")


@lru_cache(maxsize=None)
def _embedding():
    return surface.embed(HyperbolicPBCGraph(3, 8, "R2.1"))


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_plot_net():
    net = _embedding().part.net
    ax = plot_net(net)
    assert len(ax.lines) == len(net.labels) and len(ax.texts) == 4 * net.genus - 2
    plot_net(net, site_values=np.arange(16), labels=False)
    with pytest.raises(ValueError, match="one value for each of the 16 sites"):
        plot_net(net, site_values=np.arange(3))


def _trace(fig, name):
    return next(t for t in fig.data if t.name == name)


@needs_plotly
def test_plotly_figure():
    emb = _embedding()
    fig = plot_pbc_graph_3d(emb, title="R2.1")
    assert [t.name for t in fig.data] == ["surface", "edges", "sites"]
    mesh, edges, sites = fig.data
    assert len(mesh.i) == len(emb.triangles) and len(mesh.x) == len(emb.vertices)
    # the tiles: neighbours in different shades
    shade = np.asarray(mesh.intensity)[np.argsort(emb.site, kind="stable")][np.searchsorted(np.sort(emb.site),
                                                                                              np.arange(16))]
    assert (shade[emb.edges[:, 0]] != shade[emb.edges[:, 1]]).all()
    assert all((np.asarray(mesh.intensity)[emb.site == c] == shade[c]).all() for c in range(16))
    # every edge curve, lifted off the surface along its normals, then a gap
    xyz = np.column_stack([edges.x, edges.y, edges.z])
    gaps = np.flatnonzero(np.isnan(xyz[:, 0]))
    assert len(gaps) == len(emb.curves) and gaps[-1] == len(xyz) - 1
    lifted = np.concatenate([np.vstack([c + pbc3d._LIFT * up, np.full((1, 3), np.nan)])
                             for c, up in zip(emb.curves, emb.normals)])
    np.testing.assert_allclose(xyz, lifted, atol=1e-6, equal_nan=True)
    hover = np.asarray(edges.customdata)
    first = np.concatenate([[0], gaps[:-1] + 1])
    assert np.array_equal(hover[first], np.column_stack([np.arange(len(emb.curves)), emb.edges]))
    np.testing.assert_allclose(np.column_stack([sites.x, sites.y, sites.z]), emb.sites * (1 + pbc3d._SITE_LIFT))
    assert fig.layout.title.text == "R2.1" and not fig.layout.showlegend


@needs_plotly
def test_plotly_figure_with_values_and_meridians():
    emb = _embedding()
    values = np.linspace(-1, 3, 16)
    fig = plot_pbc_graph_3d(emb, site_values=values, meridians=True)
    assert [t.name for t in fig.data] == ["surface", "edges", "meridian of handle 1", "meridian of handle 2",
                                         "sites"] and fig.layout.showlegend
    mesh, sites = fig.data[0], fig.data[-1]
    np.testing.assert_allclose(mesh.intensity, values[emb.site])
    assert (mesh.cmin, mesh.cmax) == (-3, 3) and sites.marker.cmin == -3  # both signs: diverging around 0
    assert [c for _, c in mesh.colorscale] == pbc3d.DIVERGING
    assert fig.data[2].line.color == pbc3d.HANDLE_COLORS[0]
    fig = plot_pbc_graph_3d(emb, site_values=values + 2, tiles=False)
    assert fig.data[0].intensity is None and fig.data[0].color == pbc3d._SURFACE
    assert [c for _, c in fig.data[-1].marker.colorscale] == pbc3d.SEQUENTIAL
    assert (fig.data[-1].marker.cmin, fig.data[-1].marker.cmax) == (1, 5)
    fig = plot_pbc_graph_3d(emb, site_values=np.ones(16), cmap="viridis")
    assert fig.data[0].cmin < 1 < fig.data[0].cmax and len(fig.data[0].colorscale) == 11


def test_value_scale():
    assert pbc3d._value_scale(np.array([-1.0, 2.0]), None) == (pbc3d.DIVERGING, -2.0, 2.0)
    assert pbc3d._value_scale(np.array([0.0, 2.0]), None) == (pbc3d.SEQUENTIAL, 0.0, 2.0)
    assert pbc3d._value_scale(np.array([-2.0, -1.0]), None) == (pbc3d.SEQUENTIAL, -2.0, -1.0)
    colors, lo, hi = pbc3d._value_scale(np.array([-1.0, 2.0]), "Greens")
    assert (lo, hi) == (-1.0, 2.0) and len(colors) == 11
    # a given range: as it is, made symmetric for the diverging scale, or only one end of it
    assert pbc3d._value_scale(np.array([0.2, 0.5]), None, 0, 1) == (pbc3d.SEQUENTIAL, 0.0, 1.0)
    assert pbc3d._value_scale(np.array([0.2, 0.5]), None, -1, 3) == (pbc3d.DIVERGING, -3.0, 3.0)
    assert pbc3d._value_scale(np.array([0.2, 0.5]), None, vmax=4)[1:] == (0.2, 4.0)
    assert pbc3d._value_scale(np.array([0.2, 0.5]), "Greens", -1, 3)[1:] == (-1.0, 3.0)
    with pytest.raises(ValueError, match="vmin must not be greater than vmax"):
        pbc3d._value_scale(np.array([0.2, 0.5]), None, 2, 1)


def test_colors():
    assert pbc3d._colors("red", 3, "site") == ["#ff0000"] * 3
    assert pbc3d._colors((0.0, 0.0, 1.0), 2, "site") == ["#0000ff"] * 2  # one colour as a tuple
    assert pbc3d._colors([(0.0, 0.0, 1.0), "k", "tab:orange"], 3, "edge") == ["#0000ff", "#000000", "#ff7f0e"]
    for bad in (["red"] * 2, [0.5, 0.2, 0.1, 0.0], "no colour"):
        with pytest.raises(ValueError, match="site_colors needs one colour, or one for each of the 4 sites"):
            pbc3d._colors(bad, 4, "site")


@needs_plotly
def test_plotly_figure_with_colors_and_edge_values():
    """Site colours shade the sites and their tiles; edge values colour the edges on a scale with its own colour bar,
    beside that of site values; edge colours colour each edge."""
    emb = _embedding()
    n_edges = len(emb.edges)
    palette = ["#d62728", "#1f77b4"]
    sublattice = np.arange(16) % 2
    fig = plot_pbc_graph_3d(emb, site_colors=[palette[x] for x in sublattice], edge_values=np.arange(n_edges) - 3.0)
    mesh, edges, sites = fig.data
    assert [c for _, c in mesh.colorscale] == [c for c in sorted(palette) for _ in range(2)]  # two stops each
    np.testing.assert_array_equal(mesh.intensity, np.searchsorted(sorted(palette), np.array(palette)[sublattice])[
        emb.site])
    assert list(sites.marker.color) == [palette[x] for x in sublattice]
    _, index = pbc3d._joined(emb.curves)
    gap = np.isnan(np.asarray(edges.x, dtype=float))
    np.testing.assert_array_equal(np.asarray(edges.line.color)[~gap], np.arange(n_edges)[index[~gap]] - 3.0)
    assert (edges.line.cmin, edges.line.cmax) == (-20, 20) and edges.line.showscale  # both signs: symmetric
    assert edges.line.colorbar.title.text == "edge value"
    fig = plot_pbc_graph_3d(emb, site_values=np.arange(16.0), edge_values=np.ones(n_edges), vmin=0, vmax=30)
    assert (fig.data[1].line.cmin, fig.data[1].line.cmax) == (0, 30) and fig.data[-1].marker.cmax == 30
    assert [c for _, c in fig.data[1].line.colorscale] == pbc3d.EDGE_SEQUENTIAL  # one sign: green, not the sites' blue
    assert [c for _, c in fig.data[-1].marker.colorscale] == pbc3d.SEQUENTIAL
    assert fig.data[1].line.colorbar.x < fig.data[-1].marker.colorbar.x  # side by side
    fig = plot_pbc_graph_3d(emb, edge_colors=["#2ca02c"] * (n_edges - 1) + ["#9467bd"], tiles=False)
    line = np.asarray(fig.data[1].line.color)[~gap]
    assert set(line[index[~gap] < n_edges - 1]) == {0} and set(line[index[~gap] == n_edges - 1]) == {1}


def test_matplotlib_axes():
    emb = _embedding()
    ax = plot_pbc_graph_3d(emb, backend="matplotlib", meridians=True, title="R2.1")
    ax.figure.canvas.draw()
    surfaces = [c for c in ax.collections if isinstance(c, Poly3DCollection)]
    lines = [c for c in ax.collections if isinstance(c, Line3DCollection)]
    dots = [c for c in ax.collections if isinstance(c, Path3DCollection)]
    assert len(surfaces) == 1 and len(surfaces[0].get_facecolor()) == len(emb.triangles)
    assert len(lines) == 3 and [c.get_label() for c in lines[1:]] == ["meridian of handle 1", "meridian of handle 2"]
    drawn = len(lines[0].get_segments())
    assert 0 < drawn < sum(len(c) - 1 for c in emb.curves)  # the pieces behind the surface are left out
    assert len(dots) == 1 and 0 < len(dots[0].get_offsets()) < 16  # and so are the sites
    assert ax.get_title() == "R2.1" and ax.get_legend() is not None
    fig, axes = plt.subplots(1, 2, subplot_kw=dict(projection="3d"))
    assert plot_pbc_graph_3d(emb, backend="matplotlib", ax=axes[1], site_values=np.arange(16), view=(90, 0)) is axes[1]
    assert len(fig.axes) == 3  # with the colorbar


def test_matplotlib_axes_with_colors():
    emb = _embedding()
    n_edges = len(emb.edges)
    ax = plot_pbc_graph_3d(emb, backend="matplotlib", site_colors="tab:green",
                           edge_values=np.arange(n_edges, dtype=float), tiles=False)
    lines = [c for c in ax.collections if isinstance(c, Line3DCollection)]
    dots = [c for c in ax.collections if isinstance(c, Path3DCollection)]
    from matplotlib.colors import to_rgba
    assert len(set(map(tuple, lines[0].get_color().round(6)))) > 5  # many values, many colours
    assert np.allclose(dots[0].get_facecolor()[:, :3], to_rgba("tab:green")[:3])
    assert len(ax.figure.axes) == 2  # the colour bar of the edge values
    ax = plot_pbc_graph_3d(emb, backend="matplotlib", site_colors=["tab:red", "tab:blue"] * 8,
                           edge_colors="tab:purple")
    surfaces = [c for c in ax.collections if isinstance(c, Poly3DCollection)]
    lines = [c for c in ax.collections if isinstance(c, Line3DCollection)]
    assert np.allclose(lines[0].get_color()[:, :3], to_rgba("tab:purple")[:3])
    face = surfaces[0].get_facecolor()[:, :3]  # in the order of depth, once drawn
    shade = face / face.max(axis=1, keepdims=True)  # the shading scales each colour, keeping its hue
    red, blue = np.array(to_rgba("tab:red")[:3]), np.array(to_rgba("tab:blue")[:3])
    is_red = np.abs(shade - red / red.max()).max(axis=1) < 1e-6
    is_blue = np.abs(shade - blue / blue.max()).max(axis=1) < 1e-6
    assert (is_red | is_blue).all() and is_red.sum() == (emb.site % 2 == 0).sum()


@needs_plotly
def test_title_lines():
    """Lines of a title: plotly sets those after the first smaller, below it, and makes room for them."""
    emb = _embedding()
    fig = plot_pbc_graph_3d(emb, title="one\ntwo\nthree")
    assert fig.layout.title.text == ("one<br><span style='font-size:13px'>two</span>"
                                     "<br><span style='font-size:13px'>three</span>")
    assert fig.layout.margin.t == 90 and plot_pbc_graph_3d(emb, title="one").layout.margin.t == 50


def test_title_lines_matplotlib():
    """matplotlib keeps the lines of a title as they are."""
    ax = plot_pbc_graph_3d(_embedding(), backend="matplotlib", title="one\ntwo")
    assert ax.get_title() == "one\ntwo"


def test_plot_a_lattice():
    ax = plot_pbc_graph_3d(HyperbolicPBCGraph(3, 8, "R2.1"), backend="matplotlib", tiles=False)
    assert len(ax.collections[0].get_facecolor()) == len(_embedding().triangles)


@pytest.mark.parametrize("make", [lambda: HyperbolicGraph(3, 8, 16, kernel="PBC"),
                                  lambda: HyperbolicPBCGraph.from_relators(4, 4, "(R * S^-1)^4")])
def test_plot_any_periodic_lattice(make):
    """A lattice from the factory or from relators (here a torus) is drawn as it is, as plot_tiling draws a tiling."""
    g = make()
    emb = surface.embed(g)
    np.testing.assert_array_equal(emb.edges, g.get_edges())
    ax = plot_pbc_graph_3d(g, backend="matplotlib", tiles=False, site_values=np.arange(g.n))
    assert len(ax.collections[0].get_facecolor()) == len(emb.triangles)


def test_plot_rejects(monkeypatch):
    emb = _embedding()
    with pytest.raises(ValueError, match="backend must be 'plotly' or 'matplotlib', not 'vtk'"):
        plot_pbc_graph_3d(emb, backend="vtk")
    with pytest.raises(ValueError, match="ax is for backend='matplotlib'"):
        plot_pbc_graph_3d(emb, ax=plt.figure().add_subplot(projection="3d"))
    with pytest.raises(ValueError, match="ax must be a 3D axes"):
        plot_pbc_graph_3d(emb, backend="matplotlib", ax=plt.figure().add_subplot())
    # the values and colours are checked alike for both backends; matplotlib needs no plotly
    with pytest.raises(ValueError, match="one value for each of the 16 sites"):
        plot_pbc_graph_3d(emb, site_values=np.zeros(15), backend="matplotlib")
    with pytest.raises(ValueError, match="must be finite"):
        plot_pbc_graph_3d(emb, site_values=np.full(16, np.nan), backend="matplotlib")
    with pytest.raises(ValueError, match="edge_values needs one value for each of the 24 edges"):
        plot_pbc_graph_3d(emb, edge_values=np.zeros(16), backend="matplotlib")
    with pytest.raises(ValueError, match="give site_values or site_colors, not both"):
        plot_pbc_graph_3d(emb, site_values=np.zeros(16), site_colors="red", backend="matplotlib")
    with pytest.raises(ValueError, match="give edge_values or edge_colors, not both"):
        plot_pbc_graph_3d(emb, edge_values=np.zeros(24), edge_colors="red", backend="matplotlib")
    with pytest.raises(ValueError, match="edge_colors needs one colour"):
        plot_pbc_graph_3d(emb, edge_colors=["red"] * 3, backend="matplotlib")
    with pytest.raises(ValueError, match="simple lattices only"):
        plot_pbc_graph_3d(HyperbolicPBCGraph(4, 8, "R2.3"), backend="matplotlib")
    monkeypatch.setitem(sys.modules, "plotly", None)
    monkeypatch.setitem(sys.modules, "plotly.graph_objects", None)
    with pytest.raises(ImportError, match=r"pip install 'hypertiling\[plot3d\]'"):
        plot_pbc_graph_3d(emb)
    plot_pbc_graph_3d(emb, backend="matplotlib")  # needs no plotly


def _unit_sphere():
    from scipy.spatial import ConvexHull

    k = np.arange(2000) + 0.5
    z, phi = 1 - 2 * k / 2000, np.pi * (1 + 5 ** 0.5) * k
    points = np.column_stack([np.sqrt(1 - z ** 2) * np.cos(phi), np.sqrt(1 - z ** 2) * np.sin(phi), z])
    return points, ConvexHull(points).simplices


@pytest.mark.parametrize("view", [(35, -60), (90, 0), (-20, 170)])
def test_visible(view):
    points, triangles = _unit_sphere()
    toward = pbc3d._toward(view)
    rng = np.random.default_rng(1)
    probe = rng.normal(size=(500, 3))
    probe *= 1.01 / np.linalg.norm(probe, axis=1, keepdims=True)
    side = probe @ toward
    seen = pbc3d._visible(probe, points, triangles, toward)
    assert seen[side > 0.15].all() and not seen[side < -0.15].any()
    # a triangle hides what is behind it and nothing in front of it
    tri_points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]) - 0.4 + 2 * toward
    probes = np.array([0.1, 0.1, 0]) - 0.4 + toward * np.array([[1.0], [3.0]])
    assert pbc3d._visible(probes, tri_points, np.array([[0, 1, 2]]), toward).tolist() == [False, True]


def _example():
    path = Path(__file__).resolve().parents[1] / "examples" / "pbc_plot3d.py"
    spec = importlib.util.spec_from_file_location("pbc_plot3d_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_script(tmp_path, capsys):
    """The example script: the list of lattices, and pictures with matplotlib."""
    example = _example()
    assert example.main(["7", "3"]) is None
    assert "R3.1*" in capsys.readouterr().out
    ax = example.main(["3", "8", "R2.1", "--no-tiles", "--out", str(tmp_path / "a.png"),
                       "--net", str(tmp_path / "net.png")])
    assert (tmp_path / "a.png").exists() and (tmp_path / "net.png").exists() and ax.name == "3d"
    ax = example.main(["7", "3", "R3.1*", "--colouring", "--rows", "2", "--out", str(tmp_path / "c.png")])
    assert ax.get_title().split("\n") == [
        "{7,3} lattice R3.1*: 24 sites (7-gons, 3 at every vertex) on a surface of genus 3",
        'HyperbolicPBCGraph(7, 3, "R3.1*"): the dual of the regular map R3.1 {3,7} in Conder\'s census',
        f"sites: a colouring with {example.colouring(HyperbolicPBCGraph(7, 3, 'R3.1*').get_nbrs_list())[1]} colours, "
        f"neighbours differ"]
    with pytest.raises(SystemExit):
        example.main(["3", "8", "R2.1", "--edge-energy"])
    nbrs = HyperbolicPBCGraph(3, 8, "R2.1").get_nbrs_list()
    eigenvalue, mode = example.laplacian_mode(nbrs, 0)
    assert abs(eigenvalue) < 1e-9 and np.allclose(mode, mode[0])
    colour, count = example.colouring(nbrs)
    assert all(colour[c] != colour[d] for c in range(len(nbrs)) for d in nbrs[c]) and count == max(colour) + 1


@needs_plotly
def test_example_script_html(tmp_path):
    """The example script: interactive pictures with plotly."""
    example = _example()
    fig = example.main(["3", "8", "R2.1", "--eigenvector", "1", "--meridians", "--out", str(tmp_path / "a.html")])
    assert (tmp_path / "a.html").stat().st_size > 1e6 and "eigenvector 1" in fig.layout.title.text
    assert fig.layout.title.text.startswith("{3,8} lattice R2.1: 16 sites (3-gons, 8 at every vertex)")
    assert 'HyperbolicPBCGraph(3, 8, "R2.1"): the regular map R2.1 {3,8}' in fig.layout.title.text
    fig = example.main(["3", "8", "R2.1", "--eigenvector", "3", "--edge-energy", "--relax", "0", "--flare", "0",
                        "--out", str(tmp_path / "b.html")])
    edges = next(t for t in fig.data if t.name == "edges")
    assert edges.line.showscale and "edges: (v_c - v_d)^2" in fig.layout.title.text
