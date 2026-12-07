"""Tests of the public API of periodic lattices: the PBC kernel of the factory, the top-level exports and
the lattice data of hypertiling.pbc.HyperbolicPBCGraph.

PBC lattices are made and used like every other lattice of hypertiling: ``HyperbolicGraph(p, q, n,
kernel="PBC")`` or ``HyperbolicPBCGraph(p, q, n)``, where n is the size, as a number of sites or as a label of
``pbc_menu(p, q)``.  The tests cover that entry point, the attributes of GraphExtended, the edges, the
vertex cycles and the genus of a lattice, its dual, lattices from relators, and the use of the neighbour lists
with hypertiling.operators.  test_pbc_graph.py checks the neighbour lists themselves.
"""
import pickle
import re
from collections import Counter

import networkx as nx
import numpy as np
import pytest

import hypertiling as ht
from hypertiling import GraphKernels, HyperbolicGraph, HyperbolicPBCGraph, ion, operators, pbc_menu
from hypertiling.kernel_abc import MAGICANGLE, GraphExtended
from hypertiling.pbc import conder, graph, surface
from hypertiling.util import dual_edge_length_geodesic, edge_length_geodesic, fundamental_radius, \
    outradius_regular_polygon

ERROR = r"^\[hypertiling\] Error: "


def _record(label):
    """The menu record of a label, from any type."""
    (m,) = [m for maps in conder._index().values() for m in maps if m.label == label]
    return m


def _multigraph(edges, n):
    """The multigraph of n sites with these edges, as from get_edges (a loop is a row with the same site twice)."""
    G = nx.MultiGraph()
    G.add_nodes_from(range(n))
    G.add_edges_from(np.asarray(edges).tolist())
    return G


# Simple lattices, multigraphs, one- and two-site lattices, duals, self-dual maps and the Klein quartic.
LABELS = ["R2.1", "R2.1*", "R3.1", "R3.1*", "R2.6", "R3.10", "R5.12", "R4.6", "R3.8", "R4.7", "R11.7", "R11.6",
          "R9.16*", "R2.4", "R2.4*"]
by_label = pytest.mark.parametrize("label", LABELS)


def _graph(label):
    m = _record(label)
    return HyperbolicPBCGraph(m.p, m.q, label)


# --- exports and the factory ---------------------------------------------------


def test_top_level_exports():
    assert ht.HyperbolicPBCGraph is ht.pbc.HyperbolicPBCGraph is ht.pbc.lattice.HyperbolicPBCGraph
    assert ht.pbc_menu is ht.pbc.pbc_menu is conder.pbc_menu
    assert ht.pbc.coset_graph is graph.coset_graph
    assert {"HyperbolicPBCGraph", "pbc_menu"} <= set(ht.__all__)
    assert set(ht.pbc.__all__) == {"HyperbolicPBCGraph", "pbc_menu", "coset_graph"}
    namespace = {}
    exec("from hypertiling import *", namespace)
    assert namespace["HyperbolicPBCGraph"] is HyperbolicPBCGraph and namespace["pbc_menu"] is pbc_menu


def test_pbc_is_a_graph_kernel():
    assert GraphKernels.PBC.value == "PBC" and GraphKernels("PBC") is GraphKernels.PBC
    assert ht.core.GRAPHS["PBC"] is HyperbolicPBCGraph
    assert "PBC" not in ht.core.TILINGS and "PBC" not in [k.value for k in ht.TilingKernels]  # no coordinates


@pytest.mark.parametrize("kernel", ["PBC", GraphKernels.PBC])
@pytest.mark.parametrize("n", [24, np.int64(24), "R3.1*"])
def test_factory_builds_the_lattice(kernel, n):
    g = HyperbolicGraph(7, 3, n, kernel=kernel)
    assert type(g) is HyperbolicPBCGraph and isinstance(g, GraphExtended)
    assert (g.p, g.q, g.n, len(g), g.label) == (7, 3, 24, 24, "R3.1*")
    assert g.get_nbrs_list() == HyperbolicPBCGraph(7, 3, "R3.1*").get_nbrs_list()


def test_factory_says_what_n_is(monkeypatch, capsys):
    monkeypatch.setattr(ion, "GLOBAL_VERBOSITY", "Status")
    HyperbolicGraph(7, 3, 24, kernel="PBC")
    assert "[hypertiling] Status: Parameter n is interpreted as number of sites" in capsys.readouterr().out
    monkeypatch.setattr(ion, "GLOBAL_VERBOSITY", "Warning")
    HyperbolicGraph(7, 3, 24, kernel="PBC")
    assert capsys.readouterr().out == ""  # a simple lattice prints nothing by default


def test_factory_passes_errors_on():
    with pytest.raises(ValueError, match=ERROR + re.escape("the menu of type {7,3} has no lattice with 25 sites")):
        HyperbolicGraph(7, 3, 25, kernel="PBC")


# --- the size n: a number of sites or a label --------------------------------------


@pytest.mark.parametrize("p, q", [(7, 3), (3, 7), (4, 8), (8, 4), (5, 4), (6, 8), (8, 8)])
def test_number_of_sites_selects_the_first_menu_item(p, q):
    menu = pbc_menu(p, q, max_sites=64)
    for sites in sorted({item.sites for item in menu}):
        first = next(item for item in menu if item.sites == sites)
        g = HyperbolicPBCGraph(p, q, sites)
        assert (g.label, g.n, len(g), len(g.get_nbrs_list())) == (first.label, sites, sites, sites)


@pytest.mark.parametrize("p, q, sites, simple, other", [
    (6, 8, 16, "R11.7", "R11.6"),  # R11.6 has the smaller number but multiplicity 2
    (6, 5, 20, "R9.16*", "R9.15*"),
    (4, 8, 8, "R3.5", "R3.6"),
])
def test_number_of_sites_prefers_a_simple_lattice(p, q, sites, simple, other):
    labels = {m.label: m.multiplicity for m in pbc_menu(p, q) if m.sites == sites}
    assert labels[simple] == 1 and labels[other] > 1
    g = HyperbolicPBCGraph(p, q, sites)
    assert (g.label, g.multiplicity) == (simple, 1)


def test_status_names_the_lattices_of_the_same_size(monkeypatch, capsys):
    monkeypatch.setattr(ion, "GLOBAL_VERBOSITY", "Status")
    assert HyperbolicPBCGraph(8, 8, 98).label == "R99.13"
    assert capsys.readouterr().out == ("[hypertiling] Status: the menu of type {8,8} has 4 lattices with 98 sites "
                                       "(R99.13, R99.13*, R99.12, R99.14); n = 98 selects the first, R99.13.\n")


@pytest.mark.parametrize("n, message", [
    (25, "the menu of type {7,3} has no lattice with 25 sites; the nearest sizes are 24 and 72 sites."),
    (1, "the menu of type {7,3} has no lattice with 1 site; the smallest has 24 sites."),
    (-24, "the menu of type {7,3} has no lattice with -24 sites; the smallest has 24 sites."),
    (10**6, "the menu of type {7,3} has no lattice with 1000000 sites; the largest has 1740 sites."),
    ("R3.1", "the menu of type {7,3} has no item 'R3.1'; 'R3.1' is an item of type {3,7}."),
    ("R2.1", "the menu of type {7,3} has no item 'R2.1'; 'R2.1' is an item of type {3,8}."),
    ("R3.1**", "the menu of type {7,3} has no item 'R3.1**'."),
    (" R3.1*", "the menu of type {7,3} has no item ' R3.1*'."),
])
def test_unknown_size_or_label(n, message):
    with pytest.raises(ValueError, match=ERROR + re.escape(message) + r" See hypertiling\.pbc_menu\(7, 3\)\.$"):
        HyperbolicPBCGraph(7, 3, n)


@pytest.mark.parametrize("n", [24.0, True, np.bool_(True), None, [24], b"R3.1*"])
def test_size_must_be_an_integer_or_a_label(n):
    with pytest.raises(ValueError, match=ERROR + "n must be a number of sites"):
        HyperbolicPBCGraph(7, 3, n)


@pytest.mark.parametrize("p, q, message", [
    (5, 9, "Conder's census has no lattice of type {5,9}"),
    (4, 4, "Regular {p,q} is not hyperbolic"),
    (2, 7, "p and q must be integers >= 3"),
    (7.0, 3, "p and q must be integers >= 3"),
])
def test_type_must_be_in_the_census(p, q, message):
    with pytest.raises(ValueError, match=ERROR + re.escape(message)):
        HyperbolicPBCGraph(p, q, 24)


@pytest.mark.parametrize("label, p, sites", [("R4.6", 5, 12), ("R3.8", 6, 4), ("R2.6", 8, 1)])
def test_dual_label_of_a_self_dual_map(label, p, sites, capsys):
    """A self-dual map is listed once; its label with '*' gives its dual: the same lattice, numbered otherwise."""
    assert [m.label for m in pbc_menu(p, p) if m.label.startswith(label)] == [label]
    g, d = HyperbolicPBCGraph(p, p, label), HyperbolicPBCGraph(p, p, label + "*")
    assert g.map.self_dual and not g.map.dual and d.map.dual and d.label == label + "*"
    assert (d.n, d.genus, d.multiplicity) == (sites, g.genus, g.multiplicity)
    assert nx.is_isomorphic(_multigraph(g.get_edges(), g.n), _multigraph(d.get_edges(), d.n))
    assert g.dual().label == label + "*" and d.dual().label == label
    assert "not made of" not in capsys.readouterr().out


# --- what every graph kernel has ------------------------------------------------


@pytest.mark.parametrize("p, q, n", [(7, 3, 24), (3, 7, 56), (8, 8, "R2.6"), (5, 4, 24), (3, 8, 16)])
def test_graph_extended_attributes(p, q, n):
    """phi, qhi, r, h, hd and hr are those of the {p,q} lattice, as for the other graph kernels."""
    g = HyperbolicPBCGraph(p, q, n)
    assert isinstance(g, GraphExtended)
    assert (g.phi, g.qhi) == (2 * np.pi / p, 2 * np.pi / q)
    assert (g.r, g.h, g.hd, g.hr) == (fundamental_radius(p, q), edge_length_geodesic(p, q),
                                      dual_edge_length_geodesic(p, q), outradius_regular_polygon(p, q))
    assert g.mangle == MAGICANGLE and g._nbrs is None
    d = g.dual()  # the edges of the dual cross those of the lattice: its edge length is the distance of two sites
    assert np.isclose(d.h, g.hd) and np.isclose(d.hd, g.h)


def test_sequence_protocol():
    g = HyperbolicPBCGraph(7, 3, 24)
    nbrs = g.get_nbrs_list()
    assert len(g) == g.n == 24
    assert g[5] == g.get_nbrs(5) == nbrs[5] and g[-1] == nbrs[23] and g[np.int64(5)] == nbrs[5]
    assert list(g) == nbrs
    with pytest.raises(IndexError):
        g[24]
    nbrs[0][0] = g.get_nbrs(1)[0] = -1  # the lists are copies
    assert -1 not in g.get_nbrs_list()[0] + g.get_nbrs(1)


@pytest.mark.parametrize("make", [lambda: HyperbolicPBCGraph(7, 3, 24),
                                  lambda: HyperbolicPBCGraph.from_relators(4, 4, "(R * S^-1)^4").dual()])
def test_pickle(make):
    """Lattices can go to other processes, for example to run simulations in parallel."""
    g = make()
    h = pickle.loads(pickle.dumps(g))
    assert repr(h) == repr(g) and h.get_nbrs_list() == g.get_nbrs_list()
    assert np.array_equal(h.get_edges(), g.get_edges()) and h.get_vertex_cycles() == g.get_vertex_cycles()
    assert h.dual().get_nbrs_list() == g.dual().get_nbrs_list()


@pytest.mark.parametrize("make, text", [
    (lambda: HyperbolicPBCGraph(7, 3, 24), "HyperbolicPBCGraph {7,3} R3.1*: 24 sites, genus 3"),
    (lambda: HyperbolicPBCGraph(8, 8, "R2.6"), "HyperbolicPBCGraph {8,8} R2.6: 1 site, genus 2"),
    (lambda: HyperbolicPBCGraph.from_relators(4, 4, "(R * S^-1)^4"),
     "HyperbolicPBCGraph {4,4} from relators '(R * S^-1)^4': 16 sites, genus 1"),
    (lambda: HyperbolicPBCGraph.from_relators(4, 3, "").dual(),
     "HyperbolicPBCGraph {3,4} dual of the lattice from relators '': 8 sites, genus 0"),
])
def test_repr(make, text):
    assert repr(make()) == text


# --- edges, vertex cycles and genus --------------------------------------------------


@by_label
def test_edges(label):
    """Row e of get_edges holds the sites of the two sides whose edge is e, and the edges make up the adjacency."""
    g = _graph(label)
    edges = g.get_edges()
    assert edges.shape == (g.n * g.p // 2, 2) and edges.dtype == np.int64
    on = {}  # the sides c * p + k that every edge is on
    for c, row in enumerate(g.lattice.sides):
        for k, e in enumerate(row):
            on.setdefault(e, []).append(c * g.p + k)
            assert sorted(edges[e]) == sorted([c, g.get_nbrs(c)[k]])  # across side k lies neighbour k
    assert sorted(on) == list(range(len(edges)))
    assert [[s // g.p for s in sorted(on[e])] for e in range(len(edges))] == edges.tolist()
    count = Counter()
    for a, b in edges.tolist():
        count[a, b] += 1
        count[b, a] += 1  # a loop counts twice, as in the adjacency matrix
    A = g.adjacency().tocoo()
    assert count == {(int(i), int(j)): int(v) for i, j, v in zip(A.row, A.col, A.data)}


@pytest.mark.parametrize("label", ["R2.1", "R3.1*", "R4.6"])
def test_edges_are_those_of_the_surface(label):
    g = _graph(label)
    assert np.array_equal(surface.flag_mesh(g).polylines[:, [0, -1]], g.get_edges())


@by_label
def test_vertex_cycles(label):
    """q sites around each of the n p / q vertices, numbered as the corners of the flag mesh."""
    g = _graph(label)
    cycles = g.get_vertex_cycles()
    assert len(cycles) == g.n * g.p // g.q == g.map.order // (2 * g.q)
    assert [len(cycle) for cycle in cycles] == [g.q] * len(cycles)
    assert Counter(c for cycle in cycles for c in cycle) == Counter({c: g.p for c in range(g.n)})
    for cycle in cycles:
        for a, b in zip(cycle, cycle[1:] + cycle[:1]):
            assert b in g.get_nbrs(a)
    mesh = surface.flag_mesh(g)  # corner v is the mesh vertex n + E + v, in two triangles per side that ends there
    first = g.n + g.n * g.p // 2
    for v, cycle in enumerate(cycles):
        triangles = np.flatnonzero((mesh.triangles == first + v).any(axis=1))
        assert Counter(mesh.site[triangles].tolist()) == Counter({c: 2 * k for c, k in Counter(cycle).items()})
    cycles[0][0] = -1  # the lists are copies
    assert g.get_vertex_cycles()[0][0] != -1


@pytest.mark.parametrize("label", ["R2.1", "R3.1", "R3.1*", "R4.6", "R11.7", "R9.16*"])
def test_vertex_cycles_run_like_the_neighbour_lists(label):
    """On a simple lattice: if a vertex cycle goes from site b to c and then to d, then c lists d just before b.

    The neighbour lists run around the sites in one sense, and the cycles around the vertices in the same sense.
    """
    g = _graph(label)
    assert g.multiplicity == 1
    for cycle in g.get_vertex_cycles():
        for b, c, d in zip(cycle[-1:] + cycle[:-1], cycle, cycle[1:] + cycle[:1]):
            row = g.get_nbrs(c)
            assert row[(row.index(d) + 1) % g.p] == b


@by_label
def test_genus(label):
    g = _graph(label)
    assert g.genus == g.map.genus == _record(label).genus
    assert g.n - g.n * g.p // 2 + len(g.get_vertex_cycles()) == 2 - 2 * g.genus


# --- the dual lattice --------------------------------------------------------------


def _vertex_graph(g):
    """The vertices of a lattice joined along its edges, a multigraph: the graph of the dual lattice.

    Side s of a site runs from one corner to the next, and the other side of its edge runs the other way, so the
    two ends of an edge are the corners at the ends of its two sides.
    """
    corner = surface._corners(graph._other_sides(g.lattice.sides, g.p), g.p)
    return _multigraph(corner[graph._edge_sides(g.lattice.sides)], len(g.get_vertex_cycles()))


@by_label
def test_dual(label):
    g = _graph(label)
    d = g.dual()
    assert type(d) is HyperbolicPBCGraph
    assert (d.p, d.q, d.n) == (g.q, g.p, len(g.get_vertex_cycles()))
    assert d.label == (label[:-1] if label.endswith("*") else label + "*")
    assert (d.genus, len(d.get_edges()), len(d.get_vertex_cycles())) == (g.genus, len(g.get_edges()), g.n)
    if d.n > 1:  # Conder's vertex multiplicity is the face multiplicity of the dual
        assert d.multiplicity == g.map.mV == d.map.mF
    assert nx.is_isomorphic(_multigraph(d.get_edges(), d.n), _vertex_graph(g))
    back = d.dual()
    assert back.label == label and back.get_nbrs_list() == g.get_nbrs_list()


# --- lattices from relators --------------------------------------------------------


@pytest.mark.parametrize("L", [3, 4, 5])
def test_square_torus(L):
    text = f"(R * S^-1)^{L}"
    g = HyperbolicPBCGraph.from_relators(4, 4, text)
    assert type(g) is HyperbolicPBCGraph and isinstance(g, GraphExtended)
    assert (g.p, g.q, g.n, len(g), g.genus, g.multiplicity) == (4, 4, L * L, L * L, 1, 1)
    assert (g.label, g.map, g.relators) == (None, None, text)
    assert g.get_nbrs_list() == graph.coset_graph(4, 4, text).nbrs
    assert nx.is_isomorphic(nx.Graph(g.get_edges().tolist()), nx.grid_2d_graph(L, L, periodic=True))
    assert np.isnan([g.r, g.h, g.hd, g.hr]).all()  # flat: no hyperbolic lengths
    assert (g.phi, g.qhi, g.mangle) == (np.pi / 2, np.pi / 2, MAGICANGLE)
    d = g.dual()  # the square lattice is self-dual
    assert (d.p, d.q, d.n, d.genus, d.relators) == (4, 4, L * L, 1, text)
    assert d.get_nbrs_list() == graph.coset_graph(4, 4, text, dual=True).nbrs
    assert nx.is_isomorphic(_multigraph(d.get_edges(), d.n), _vertex_graph(g))
    assert d.dual().get_nbrs_list() == g.get_nbrs_list()


@pytest.mark.parametrize("p, q, text, sites", [(6, 3, "(R^2 * S^-1)^3", 9), (3, 6, "(R * S^-2)^3", 18)])
def test_hexagonal_and_triangular_tori(p, q, text, sites):
    g = HyperbolicPBCGraph.from_relators(p, q, text)
    assert (g.p, g.q, g.n, g.genus) == (p, q, sites, 1)
    assert len(g.get_vertex_cycles()) == sites * p // q
    d = g.dual()
    assert (d.p, d.q, d.n, d.genus) == (q, p, sites * p // q, 1)
    assert nx.is_isomorphic(_multigraph(d.get_edges(), d.n), _vertex_graph(g))


@pytest.mark.parametrize("p, q, solid", [(3, 3, nx.tetrahedral_graph), (4, 3, nx.octahedral_graph),
                                         (3, 4, nx.cubical_graph), (5, 3, nx.icosahedral_graph),
                                         (3, 5, nx.dodecahedral_graph)])
def test_platonic_solids(p, q, solid):
    """The faces of the solid {p,q}, without relators; neighbouring faces form the graph of the dual solid."""
    g = HyperbolicPBCGraph.from_relators(p, q, "")
    assert nx.is_isomorphic(nx.Graph(g.get_edges().tolist()), solid())
    assert (g.genus, g.relators) == (0, "")
    assert np.isnan(g.h)
    assert g.dual().n == len(g.get_vertex_cycles())


@pytest.mark.parametrize("label", ["R2.1", "R3.1", "R2.6", "R3.10", "R5.12", "R4.6", "R2.4", "R11.7"])
def test_relators_of_a_menu_item_give_the_menu_item(label):
    """Conder's relators of a listed map give its lattice, numbered alike, and the dual gives the dual item."""
    m = _record(label)
    g = HyperbolicPBCGraph.from_relators(m.p, m.q, m.relators)
    item = HyperbolicPBCGraph(m.p, m.q, label)
    assert g.get_nbrs_list() == item.get_nbrs_list() and g.lattice.sides == item.lattice.sides
    assert (g.genus, g.multiplicity, g.h, g.hr) == (m.genus, item.multiplicity, item.h, item.hr)
    assert g.dual().get_nbrs_list() == HyperbolicPBCGraph(m.q, m.p, label + "*").get_nbrs_list()


def test_relators_as_words():
    text = HyperbolicPBCGraph.from_relators(4, 4, "(R * S^-1)^5")
    word = [1, -2] * 5
    for relators in ([word], (tuple(word),), np.array([word]), (w for w in [word])):
        g = HyperbolicPBCGraph.from_relators(np.int64(4), np.int32(4), relators)
        assert g.get_nbrs_list() == text.get_nbrs_list()
        assert g.relators == "R * S^-1 * R * S^-1 * R * S^-1 * R * S^-1 * R * S^-1"
        assert g.dual().get_nbrs_list() == text.dual().get_nbrs_list()  # the words are kept for the dual
    assert HyperbolicPBCGraph.from_relators(3, 3, []).relators == ""


@pytest.mark.parametrize("args, kwargs, error, match", [
    ((2, 4, ""), {}, ValueError, "p and q must be integers >= 3"),
    ((4, 4.0, ""), {}, ValueError, "p and q must be integers >= 3"),
    ((True, 4, ""), {}, ValueError, "p and q must be integers >= 3"),
    ((4, 4, None), {}, ValueError, "relators=None is not a list of words"),
    ((4, 4, [1, 2]), {}, ValueError, "1 is not a word"),
    ((4, 4, [[4]]), {}, ValueError, "4 is not a letter"),
    ((4, 4, "R^"), {}, ValueError, "cannot parse 'R\\^'"),
    ((4, 4, ""), {"max_cosets": 0}, ValueError, "max_cosets must be a positive integer"),
    ((8, 8, ""), {"max_cosets": 10_000}, RuntimeError, "coset enumeration could not finish within max_cosets=10000"),
])
def test_from_relators_rejects(args, kwargs, error, match):
    with pytest.raises(error, match=ERROR + match):
        HyperbolicPBCGraph.from_relators(*args, **kwargs)


def test_from_relators_options_are_keyword_only():
    with pytest.raises(TypeError):
        HyperbolicPBCGraph.from_relators(4, 4, "(R * S^-1)^3", 1000)


def test_from_relators_warns(capsys):
    """Unless the result is a {p,q} lattice; for multiple edges, but without pointing to the menu."""
    HyperbolicPBCGraph.from_relators(4, 4, "S^2")  # two squares, which share all four edges
    assert capsys.readouterr().out.startswith("[hypertiling] Warning: this lattice is not made of 4-gons with 4 of "
                                              "them at each vertex: 4 of the 4 vertices have 2 sites around them, "
                                              "not 4.\n")
    g = HyperbolicPBCGraph.from_relators(4, 4, "(R * S^-1)^2")  # the 2 x 2 torus
    out = capsys.readouterr().out
    assert g.multiplicity == 2 and "this lattice is a multigraph with edge multiplicity 2" in out
    assert "pbc_menu" not in out and "not made of" not in out


# --- simulations: hypertiling.operators ------------------------------------------------


@pytest.mark.parametrize("make", [lambda: HyperbolicGraph(7, 3, 24, kernel="PBC"),
                                  lambda: HyperbolicGraph(8, 8, "R5.12", kernel="PBC"),  # a multigraph
                                  lambda: HyperbolicPBCGraph.from_relators(4, 4, "(R * S^-1)^4")])
def test_operators_without_boundary(make):
    """No site is on a boundary: the Laplacian annihilates the constants, and the lattice is connected."""
    g = make()
    nbrs = g.get_nbrs_list()
    A, D, I = operators.adjacency(nbrs), operators.degree(nbrs), operators.identity(nbrs)
    assert (A.tocsr() != g.adjacency()).nnz == 0
    assert np.array_equal(D.diagonal(), np.full(g.n, g.p)) and np.array_equal(I.diagonal(), np.ones(g.n))
    laplacian = (A - D).toarray()
    assert np.allclose(laplacian.sum(axis=1), 0)
    eigenvalues = np.linalg.eigvalsh(laplacian)
    assert abs(eigenvalues[-1]) < 1e-9 and eigenvalues[-2] < -1e-9  # one zero mode: connected
    mass, weight = 0.5, 2.0
    H = operators.helmholtz_from_hypergraph_sparse(nbrs, mass, g.p, weight).toarray()
    assert np.allclose(H, weight * laplacian - mass * np.eye(g.n))
