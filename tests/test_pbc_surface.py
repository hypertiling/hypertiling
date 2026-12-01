"""Tests of hypertiling.pbc.surface: triangle meshes of the closed surface that a periodic lattice lives on.

The lattices under test are Platonic solids (genus 0, spherical), square, hexagonal and triangular tori (genus 1,
flat) and items of Conder's list (hyperbolic): R2.1, the Klein quartic as R3.1 and its dual R3.1*, R3.5, R4.2 and
the self-dual R4.6.  R2.3 and R2.6 are multigraphs: in R2.3 sites meet the same corner twice, and R2.6 has a single
site and a single corner, so their flag meshes have two edges between the same two vertices.

The meshes are checked against the lattice (counts, corners, the numbering of triangles, edges and polylines), as
closed, consistently oriented surfaces (also with helpers here that know nothing of edge numbers), and for their
intrinsic geometry: the flag triangle has the angles pi/p, pi/2 and pi/q, and the areas of the triangles add up to
that of the surface (Gauss-Bonnet).

The tree-cotree decomposition is checked for its trees and its loops, and its homology classes against intersection
numbers that the helpers here count on their own: a closed walk pushed off to its left crosses the edges in its left
turns, and the parity of its crossings with another walk is their intersection number.  The intersection form of the
2g fundamental cycles must have rank 2g.  The meridians must be simple, apart from each other, off the sites, across
the polylines, Z2-independent and together non-separating.  The nets must be disks with their boundaries in the order of
the chain, mapped onto the unit disk without folds.

The reference surfaces (spheres with 2g holes, cut open along a chain) are checked from their points alone: they lie on
the unit sphere outside the holes, their triangles face outwards and cover the sphere once, and every segment of the
boundary runs evenly around its hole or along its path.  The sphere parts must put the boundary of the net where the
reference surface has it, glue the copies of every vertex back together (except on the holes, without a twist), and
keep the order of the edges around every site.

The embeddings in space are checked end to end: the tubes start and end on the circles of their holes, keep out of the
sphere, off themselves and apart, and carry the meridian in its cyclic order at every ring; every edge runs between its
sites and over the handle of every meridian it crosses on the line of its crossing; on the sphere the curves keep out
of the holes and no two pieces of them cross (as arcs of great circles); and around every site the curves leave in the
order of its neighbours, counterclockwise as seen from outside.  The sweeps over all simple lattices of genus up to 10
are marked slow.
"""
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

from hypertiling import util
from hypertiling.pbc import HyperbolicPBCGraph, conder, graph, surface
from hypertiling.pbc.surface import CORNER, MIDPOINT, SITE, SUBDIVISION


# --- the lattices under test --------------------------------------------------


@lru_cache(maxsize=None)
def _menu_item(label):
    return {m.label: m for maps in conder._index().values() for m in maps}[label]


MENU = ["R2.1", "R3.1*", "R3.1", "R3.5", "R4.2", "R4.6", "R2.3", "R2.6"]
NOT_SIMPLICIAL = ["R2.3", "R2.6"]  # flag meshes with two edges between a site and a corner it meets twice
LATTICES = {  # name: (how to build it, genus)
    "tetrahedron {3,3}": (lambda: graph.coset_graph(3, 3), 0),
    "cube {4,3}": (lambda: graph.coset_graph(4, 3), 0),
    "icosahedron {3,5}": (lambda: graph.coset_graph(3, 5), 0),
    "square torus 3x3": (lambda: graph.coset_graph(4, 4, "(R * S^-1)^3"), 1),
    "square torus 4x4": (lambda: graph.coset_graph(4, 4, "(R * S^-1)^4"), 1),
    "hexagonal torus {6,3}": (lambda: graph.coset_graph(6, 3, "(R^2 * S^-1)^3"), 1),
    "triangular torus {3,6}": (lambda: graph.coset_graph(3, 6, "(R * S^-2)^3"), 1),
    **{label: (lambda label=label: graph.map_graph(_menu_item(label)), _menu_item(label).genus) for label in MENU},
}
by_lattice = pytest.mark.parametrize("name", list(LATTICES))


@lru_cache(maxsize=None)
def _lattice(name):
    return LATTICES[name][0]()


@lru_cache(maxsize=None)
def _mesh(name, times):
    """The flag mesh of a lattice, refined; cached, so the tests must not change it."""
    if times == 0:
        return surface.flag_mesh(_lattice(name))
    return surface.refine(_mesh(name, times - 1))


def _sizes(lattice):
    """n, p, q, the number of edges and the number of corners of a lattice."""
    n, p = len(lattice.nbrs), len(lattice.nbrs[0])
    cycles = graph._vertex_cycles(lattice.nbrs, lattice.sides)
    return n, p, len(cycles[0]), n * p // 2, len(cycles)


def _sides_of_edges(lattice):
    """For every edge, its two sides c * p + k, the smaller first."""
    p = len(lattice.nbrs[0])
    where = defaultdict(list)
    for c, row in enumerate(lattice.sides):
        for k, e in enumerate(row):
            where[e].append(c * p + k)
    return [sorted(where[e]) for e in range(len(where))]


def test_lattices_under_test():
    kinds = Counter(_mesh(name, 0).curvature for name in LATTICES)
    assert kinds == {1: 3, 0: 4, -1: len(MENU)}
    items = [_menu_item(label) for label in MENU]
    assert any(m.dual for m in items) and any(m.self_dual for m in items)
    assert [m.label for m in items if m.multiplicity > 1] == NOT_SIMPLICIAL
    assert _menu_item("R2.6").sites == 1


# --- helpers that know nothing of edge numbers ---------------------------------


def _every_edge_once_each_way(triangles):
    """Every side of a triangle, as a pair of vertices, is used once in each direction."""
    t = np.asarray(triangles)
    sides = Counter(zip(t.ravel().tolist(), np.roll(t, -1, axis=1).ravel().tolist()))
    return all(count == 1 for count in sides.values()) and all(sides[(b, a)] == 1 for a, b in sides)


def _links(triangles):
    """For every vertex u, its link: the map from each neighbour v to the next one, w, in a triangle (u, v, w)."""
    links = defaultdict(dict)
    for row in np.asarray(triangles).tolist():
        for i in range(3):
            u, v, w = row[i], row[(i + 1) % 3], row[(i + 2) % 3]
            assert v not in links[u], f"two triangles run from {u} to {v}"
            links[u][v] = w
    return links


def _is_one_cycle(link):
    if set(link.values()) != set(link):
        return False
    start = x = next(iter(link))
    for steps in range(1, len(link) + 1):
        x = link[x]
        if x == start:
            return steps == len(link)
    return False


def test_helpers():
    pillow = [[0, 1, 2], [0, 2, 1]]  # two triangles glued along their boundary: a sphere
    assert _every_edge_once_each_way(pillow)
    assert all(_is_one_cycle(link) for link in _links(pillow).values())
    assert not _every_edge_once_each_way([[0, 1, 2], [0, 1, 3]])
    assert not _every_edge_once_each_way([[0, 1, 2]])
    assert _is_one_cycle({1: 2, 2: 3, 3: 1})
    assert not _is_one_cycle({1: 2, 2: 1, 3: 4, 4: 3})  # two cycles: a pinched vertex
    assert not _is_one_cycle({1: 2, 2: 3, 3: 2})


def _angle(curvature, opposite, x, y):
    """The angle between the sides x and y of a triangle, opposite the side `opposite` (law of cosines)."""
    if curvature < 0:
        cos = (np.cosh(x) * np.cosh(y) - np.cosh(opposite)) / (np.sinh(x) * np.sinh(y))
    elif curvature > 0:
        cos = (np.cos(opposite) - np.cos(x) * np.cos(y)) / (np.sin(x) * np.sin(y))
    else:
        cos = (x * x + y * y - opposite * opposite) / (2 * x * y)
    return np.arccos(cos)


def _total_area(mesh):
    """The sum of the areas of the triangles, from the lengths of their edges."""
    side = mesh.lengths[mesh.tri_edges]  # side i runs from corner i to corner i + 1
    if mesh.curvature == 0:
        s = side.sum(axis=1) / 2
        return np.sqrt(s * (s - side[:, 0]) * (s - side[:, 1]) * (s - side[:, 2])).sum()
    angles = _angle(mesh.curvature, np.roll(side, -1, axis=1), side, np.roll(side, 1, axis=1))
    return mesh.curvature * (angles.sum(axis=1) - np.pi).sum()  # angle excess on the sphere, defect in the plane


# --- the flag mesh --------------------------------------------------------------


@by_lattice
def test_flag_mesh_counts(name):
    lattice, genus = _lattice(name), LATTICES[name][1]
    n, p, q, n_edges, n_corners = _sizes(lattice)
    mesh = _mesh(name, 0)
    assert mesh.triangles.shape == mesh.tri_edges.shape == (2 * n * p, 3)
    assert mesh.edges.shape == (3 * n * p, 2) and mesh.lengths.shape == (3 * n * p,)
    assert mesh.kind.tolist() == [SITE] * n + [MIDPOINT] * n_edges + [CORNER] * n_corners
    assert mesh.euler_characteristic == n - n_edges + n_corners == 2 - 2 * genus
    assert mesh.genus == genus
    assert mesh.site.tolist() == [c for c in range(n) for _ in range(2 * p)]
    assert (mesh.triangles[:, 0] == mesh.site).all()  # a flag triangle has a corner at its site
    assert mesh.model.shape == (2 * n * p, 3, 3)


@by_lattice
def test_flag_mesh_is_a_closed_oriented_surface(name):
    mesh = _mesh(name, 0)
    assert surface._mesh_problems(mesh, simplicial=False) == []
    if name in NOT_SIMPLICIAL:
        assert surface._mesh_problems(mesh) == ["two edges join the same two vertices"]
        return
    assert surface._mesh_problems(mesh) == []
    assert _every_edge_once_each_way(mesh.triangles)
    links = _links(mesh.triangles)
    assert len(links) == len(mesh.kind) and all(_is_one_cycle(link) for link in links.values())


@by_lattice
def test_flag_mesh_numbering(name):
    """Triangles 2 s and 2 s + 1 are (c, A, n + e) and (c, n + e, B) on side s = c * p + k, and so on, as documented."""
    lattice = _lattice(name)
    n, p, _, n_edges, _ = _sizes(lattice)
    mesh, count = _mesh(name, 0), n * p
    for c, row in enumerate(lattice.sides):
        for k, e in enumerate(row):
            s = c * p + k
            a, b = mesh.triangles[2 * s, 1], mesh.triangles[2 * s + 1, 2]
            assert mesh.triangles[2 * s].tolist() == [c, a, n + e] and mesh.triangles[2 * s + 1].tolist() == [c, n + e, b]
            assert mesh.kind[a] == mesh.kind[b] == CORNER
            assert b == mesh.triangles[2 * (c * p + (k + 1) % p), 1]  # side k ends where side k + 1 starts
            assert mesh.edges[s].tolist() == [c, n + e] and mesh.edges[count + s].tolist() == [c, b]
    pairs = _sides_of_edges(lattice)
    for e, (first, second) in enumerate(pairs):
        for j, (s, t) in enumerate([(first, second), (second, first)]):
            end = mesh.triangles[2 * s + 1, 2]
            assert end == mesh.triangles[2 * t, 1]  # neighbours run along their common edge in opposite directions
            assert mesh.edges[2 * count + 2 * e + j].tolist() == [n + e, end]
    assert mesh.polyline_edges.tolist() == pairs


@by_lattice
def test_corners_are_the_vertices_of_the_lattice(name):
    """The triangles at corner v lie in the sites of the v-th vertex cycle of graph._vertex_cycles, two per site."""
    lattice = _lattice(name)
    n, _, q, n_edges, _ = _sizes(lattice)
    mesh = _mesh(name, 0)
    for v, cycle in enumerate(graph._vertex_cycles(lattice.nbrs, lattice.sides)):
        at = np.flatnonzero((mesh.triangles == n + n_edges + v).any(axis=1))
        assert sorted(mesh.site[at].tolist()) == sorted(cycle * 2)
        assert len(at) == 2 * q


@by_lattice
def test_flag_triangle(name):
    """Spokes c-m, edges c-v and half edges m-v have the lengths of a triangle with the angles pi/p, pi/2, pi/q."""
    n, p, q, _, _ = _sizes(_lattice(name))
    mesh, count = _mesh(name, 0), n * p
    cm, cv, mv = mesh.lengths[:count], mesh.lengths[count:2 * count], mesh.lengths[2 * count:]
    for lengths in (cm, cv, mv):
        assert np.ptp(lengths) < 1e-14
    cm, cv, mv = cm[0], cv[0], mv[0]
    curvature = mesh.curvature
    assert curvature == np.sign(4 - (p - 2) * (q - 2))
    assert _angle(curvature, mv, cm, cv) == pytest.approx(np.pi / p, abs=1e-12)  # at the site
    assert _angle(curvature, cv, cm, mv) == pytest.approx(np.pi / 2, abs=1e-12)  # at the midpoint
    assert _angle(curvature, cm, mv, cv) == pytest.approx(np.pi / q, abs=1e-12)  # at the corner
    if curvature < 0:  # the same as hypertiling's polygons
        assert cm == pytest.approx(util.inradius_regular_polygon(p, q), rel=1e-14)
        assert cv == pytest.approx(util.outradius_regular_polygon(p, q), rel=1e-14)
        assert 2 * mv == pytest.approx(util.edge_length_geodesic(p, q), rel=1e-14)
    elif curvature == 0:
        assert mv == 0.5


def test_flag_triangle_of_the_cube():
    """On the unit sphere, the cube's face centre (0, 0, 1), edge midpoint (1, 0, 1)/√2 and vertex (1, 1, 1)/√3."""
    curvature, (cm, mv, cv) = surface._flag_triangle(4, 3)
    assert curvature == 1
    assert cm == pytest.approx(np.arccos(1 / np.sqrt(2)))
    assert mv == pytest.approx(np.arccos(2 / np.sqrt(6)))
    assert cv == pytest.approx(np.arccos(1 / np.sqrt(3)))


@pytest.mark.parametrize("times", [0, 1, 2])
@by_lattice
def test_gauss_bonnet(name, times):
    """The areas of the triangles add up to 4π(g - 1) on a hyperbolic surface, to 4π on the sphere, and on a flat
    torus to n times the area of a p-gon with sides of length 1.  Midpoints split a geodesic triangle into four
    geodesic triangles, so the sum does not change when refining."""
    n, p, _, _, _ = _sizes(_lattice(name))
    mesh = _mesh(name, times)
    if mesh.curvature == 0:
        expected = n * p / (4 * np.tan(np.pi / p))
    else:  # curvature * area = 2π χ
        expected = 2 * np.pi * mesh.euler_characteristic * mesh.curvature
    assert _total_area(mesh) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("times", [0, 2])
@by_lattice
def test_both_triangles_give_an_edge_the_same_length(name, times):
    mesh = _mesh(name, times)
    side = surface._distance(mesh.curvature, mesh.model, np.roll(mesh.model, -1, axis=1))
    assert np.abs(side - mesh.lengths[mesh.tri_edges]).max() < 1e-12
    assert (mesh.lengths > 0).all()


# --- refining --------------------------------------------------------------------


@pytest.mark.parametrize("times", [1, 2])
@by_lattice
def test_refined_mesh_is_a_simplicial_surface(name, times):
    coarse, mesh = _mesh(name, 0), _mesh(name, times)
    assert surface._mesh_problems(mesh) == []
    assert _every_edge_once_each_way(mesh.triangles)
    links = _links(mesh.triangles)
    assert len(links) == len(mesh.kind) and all(_is_one_cycle(link) for link in links.values())
    assert mesh.euler_characteristic == coarse.euler_characteristic and mesh.genus == coarse.genus
    assert len(mesh.triangles) == 4 ** times * len(coarse.triangles)
    assert mesh.kind[:len(coarse.kind)].tolist() == coarse.kind.tolist()
    assert (mesh.kind[len(coarse.kind):] == SUBDIVISION).all()
    assert (mesh.site == np.repeat(coarse.site, 4 ** times)).all()
    assert mesh.curvature == coarse.curvature


def test_refine_numbering():
    """Vertex N + k on edge k, edges 2 k and 2 k + 1, triangle 4 t + i at corner i, cuts 2 K + 3 t + i, as documented."""
    mesh = _mesh("R3.5", 0)
    fine = surface.refine(mesh)
    n_vertices, n_edges, n_triangles = len(mesh.kind), len(mesh.edges), len(mesh.triangles)
    k, t = np.arange(n_edges), np.arange(n_triangles)
    assert (fine.edges[2 * k] == np.stack([mesh.edges[:, 0], n_vertices + k], axis=1)).all()
    assert (fine.edges[2 * k + 1] == np.stack([n_vertices + k, mesh.edges[:, 1]], axis=1)).all()
    for i in range(3):
        assert (fine.triangles[4 * t + i, i] == mesh.triangles[:, i]).all()  # it keeps the corner in its place
        assert (fine.tri_edges[4 * t + i, (i + 1) % 3] == 2 * n_edges + 3 * t + i).all()  # the side opposite it
        assert (fine.triangles[4 * t + 3, i] == n_vertices + mesh.tri_edges[:, i]).all()  # on edge i of t
    assert (fine.polylines[:, 0::2] == mesh.polylines).all()
    assert (fine.polylines[:, 1::2] == n_vertices + mesh.polyline_edges).all()


def test_refine_times():
    mesh = _mesh("R2.1", 0)
    assert surface.refine(mesh, 0) is mesh
    for a, b in zip(surface.refine(mesh, 2), surface.refine(surface.refine(mesh))):
        np.testing.assert_array_equal(a, b)
    for bad in (-1, 1.5, True, "2"):
        with pytest.raises(ValueError, match="times must be an integer >= 0"):
            surface.refine(mesh, bad)


# --- polylines ---------------------------------------------------------------------


def _polyline_problems(lattice, mesh):
    """What is wrong with the polylines of a mesh of this lattice, as a list."""
    n, p, _, n_edges, _ = _sizes(lattice)
    path, steps = mesh.polylines, mesh.polyline_edges
    m = steps.shape[1]
    problems = []
    if path.shape != (n_edges, m + 1) or steps.shape != (n_edges, m) or m & (m - 1):
        return [f"shapes {path.shape} and {steps.shape}"]
    for e, (first, second) in enumerate(_sides_of_edges(lattice)):
        if (path[e, 0], path[e, m // 2], path[e, -1]) != (first // p, n + e, second // p):
            problems.append(f"lattice edge {e} runs along {path[e].tolist()}")
    ends = mesh.edges[steps]
    a, b = path[:, :-1], path[:, 1:]
    if not (((ends[..., 0] == a) & (ends[..., 1] == b)) | ((ends[..., 0] == b) & (ends[..., 1] == a))).all():
        problems.append("consecutive vertices of a polyline are not the ends of the edge between them")
    inner = path[:, 1:-1]
    if (mesh.kind[inner] == SITE).any():
        problems.append("a polyline runs through a site")
    if len(np.unique(inner)) < inner.size or len(np.unique(steps)) < steps.size:
        problems.append("two polylines meet away from the sites, or one runs through a vertex twice")
    return problems


@pytest.mark.parametrize("times", [0, 1, 2])
@by_lattice
def test_polylines(name, times):
    lattice, mesh = _lattice(name), _mesh(name, times)
    assert mesh.polylines.shape[1] == 2 * 2 ** times + 1
    assert _polyline_problems(lattice, mesh) == []


@by_lattice
def test_polylines_join_the_neighbours(name):
    """The polyline of the edge on side k of site c joins c to nbrs[c][k]."""
    lattice, mesh = _lattice(name), _mesh(name, 2)
    for c, (row, sides) in enumerate(zip(lattice.nbrs, lattice.sides)):
        for d, e in zip(row, sides):
            assert sorted([mesh.polylines[e, 0], mesh.polylines[e, -1]]) == sorted([c, d])


def test_polyline_problems_are_noticed():
    lattice, mesh = _lattice("R3.1*"), _mesh("R3.1*", 1)
    swapped = mesh.polylines.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    assert "lattice edge 0 runs along" in _polyline_problems(lattice, mesh._replace(polylines=swapped))[0]
    rerouted = mesh.polyline_edges.copy()
    rerouted[0, 0] = rerouted[1, 0]
    assert _polyline_problems(lattice, mesh._replace(polyline_edges=rerouted)) == [
        "consecutive vertices of a polyline are not the ends of the edge between them",
        "two polylines meet away from the sites, or one runs through a vertex twice"]


# --- input and broken meshes -------------------------------------------------------


def test_flag_mesh_of_a_hyperbolic_pbc_graph():
    g = HyperbolicPBCGraph(7, 3, "R3.1*")
    for a, b in zip(surface.flag_mesh(g), surface.flag_mesh(g.lattice)):
        np.testing.assert_array_equal(a, b)


def test_flag_mesh_rejects_lattices_that_are_not_tilings(capsys):
    g = graph.coset_graph(3, 3)
    flipped = [row[::-1] if c == 1 else row for c, row in enumerate(g.nbrs)]
    flipped_sides = [row[::-1] if c == 1 else row for c, row in enumerate(g.sides)]
    with pytest.raises(ValueError, match="1 of the 2 vertices have 9 sites around them, not 3"):
        surface.flag_mesh(g._replace(nbrs=flipped, sides=flipped_sides))
    with pytest.raises(ValueError, match="the same number p >= 3 of sides"):
        surface.flag_mesh(g._replace(nbrs=g.nbrs[:3] + [g.nbrs[3][:2]], sides=g.sides[:3] + [g.sides[3][:2]]))
    with pytest.raises(ValueError, match="the same number p >= 3 of sides"):
        surface.flag_mesh(graph.CosetGraph([[1, 1], [0, 0]], None, [[0, 1], [1, 0]]))
    digons = graph.coset_graph(4, 4, "S^2")  # warns: 2 squares at each vertex
    assert "2 sites around them" in capsys.readouterr().out
    with pytest.raises(ValueError, match="only 2 sites meet at every vertex"):
        surface.flag_mesh(digons)


def _pillow():
    """Two triangles glued along their boundary, a sphere that is not simplicial."""
    triangles = np.array([[0, 1, 2], [0, 2, 1]])
    return surface.SurfaceMesh(triangles, np.array([[0, 1, 2], [2, 1, 0]]), np.array([[0, 1], [1, 2], [2, 0]]),
                               np.ones(3), np.zeros(2, dtype=np.int64), np.full(3, SUBDIVISION, dtype=np.int8),
                               np.zeros((0, 1), dtype=np.int64), np.zeros((0, 0), dtype=np.int64),
                               np.zeros((2, 3, 3)), 0)


def _two_tetrahedra_sharing_a_vertex():
    mesh = _mesh("tetrahedron {3,3}", 0)
    n_vertices, n_edges = len(mesh.kind), len(mesh.edges)
    glue = np.concatenate([np.arange(n_vertices), [0], n_vertices + np.arange(n_vertices - 1)])  # vertex 0 twice
    return mesh._replace(triangles=glue[np.concatenate([mesh.triangles, mesh.triangles + n_vertices])],
                         tri_edges=np.concatenate([mesh.tri_edges, mesh.tri_edges + n_edges]),
                         edges=glue[np.concatenate([mesh.edges, mesh.edges + n_vertices])],
                         kind=np.concatenate([mesh.kind, mesh.kind[1:]]))


def test_mesh_problems():
    mesh = _mesh("R4.6", 1)
    assert surface._mesh_problems(mesh) == []
    assert surface._mesh_problems(_pillow(), simplicial=False) == []
    assert surface._mesh_problems(_pillow()) == ["two triangles have the same three vertices"]
    assert surface._mesh_problems(_two_tetrahedra_sharing_a_vertex()) == [
        "the triangles around 1 of the 27 vertices do not form a single cycle, so the surface is pinched there"]

    def broken(**fields):
        return surface._mesh_problems(mesh._replace(**{key: value.copy() for key, value in fields.items()}))

    triangles, tri_edges, edges = mesh.triangles.copy(), mesh.tri_edges.copy(), mesh.edges.copy()
    edges[0, 1] = edges[0, 0]
    assert broken(edges=edges) == ["an edge is a loop"]
    tri_edges[0, [0, 1]] = tri_edges[0, [1, 0]]
    assert broken(tri_edges=tri_edges) == ["a side of a triangle does not run along its edge"]
    a, b, c = mesh.triangles[0]
    ab, bc, ca = mesh.tri_edges[0]
    triangles[0], tri_edges[0] = [a, c, b], [ca, bc, ab]  # the first triangle turned over
    assert broken(triangles=triangles, tri_edges=tri_edges) == [
        "an edge does not border two triangles that run along it in opposite directions"]
    assert broken(kind=np.append(mesh.kind, SUBDIVISION)) == [
        f"1 of the {len(mesh.kind) + 1} vertices are not a corner of any triangle"]
    assert broken(tri_edges=mesh.tri_edges + len(mesh.edges)) == [
        "a triangle has a corner or an edge that the mesh does not have"]


# --- every simple lattice of genus up to 10 ------------------------------------------


@pytest.mark.slow
def test_sweep_simple_lattices_up_to_genus_10():
    items = sorted((m for maps in conder._index().values() for m in maps if m.multiplicity == 1 and m.genus <= 10),
                   key=lambda m: (m.genus, m.sites, m.label))
    assert len(items) == 80
    problems = []
    for m in items:
        lattice = graph.map_graph(m)
        mesh = surface.refine(surface.flag_mesh(lattice), 2)
        found = surface._mesh_problems(mesh) + _polyline_problems(lattice, mesh)
        if mesh.genus != m.genus:
            found.append(f"genus {mesh.genus}")
        if _total_area(mesh) != pytest.approx(4 * np.pi * (m.genus - 1), rel=1e-10):
            found.append(f"area {_total_area(mesh)}")
        problems += [f"{m.label} {{{m.p},{m.q}}}: {problem}" for problem in found]
    assert not problems, "\n".join(problems)


# --- homology: helpers that know nothing of the module's trees and rotations ----------------------------------------


@lru_cache(maxsize=None)
def _homology(name, times):
    return surface.tree_cotree(_mesh(name, times))


@lru_cache(maxsize=None)
def _mesh_links(name, times):
    """_links of a simplicial mesh, cached: links[u][v] is the neighbour of u after v, counterclockwise."""
    return _links(_mesh(name, times).triangles)


def _components(n_nodes, pairs):
    """The number of connected components of the graph on n_nodes nodes with the edges in pairs."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    adjacency = csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n_nodes, n_nodes))
    return connected_components(adjacency, directed=False)[0]


def _triangles_of_edges(mesh):
    """For every edge, the two triangles that have it as a side."""
    return (np.argsort(mesh.tri_edges.ravel(), kind="stable") // 3).reshape(-1, 2)


def _fundamental_cycle(mesh, parent, edge):
    """The cycle that an edge outside a tree closes in it, as the list of its vertices in order.

    parent[v] is the edge from v to its parent, -1 at the root.  Both ends of the edge climb to the root, and the
    cycle runs from one end up to the first vertex the two paths share and down to the other end.
    """
    def climb(v):
        path = [int(v)]
        while parent[path[-1]] >= 0:
            path.append(int(mesh.edges[parent[path[-1]]].sum()) - path[-1])
        return path

    up_u, up_v = climb(mesh.edges[edge, 0]), climb(mesh.edges[edge, 1])
    meet = next(x for x in up_v if x in set(up_u))
    return up_u[:up_u.index(meet) + 1] + up_v[:up_v.index(meet)][::-1]


def _walk_edges(mesh, cycle):
    """The edges between consecutive vertices of a closed walk on a simplicial mesh, the last back to the first."""
    number = {tuple(sorted(pair)): k for k, pair in enumerate(mesh.edges.tolist())}
    return [number[tuple(sorted((cycle[k], cycle[(k + 1) % len(cycle)])))] for k in range(len(cycle))]


def _left_turn(links, before, x, after):
    """The neighbours of x strictly between after and before, counterclockwise from after: on the left of a walk
    that comes from before into x and goes on to after."""
    turn, y = [], links[x][after]
    while y != before:
        turn.append(y)
        y = links[x][y]
    return turn


def _pushed_left(links, cycle):
    """The edges, as sorted pairs of vertices, that a closed walk crosses when pushed off to its left, with counts."""
    crossed = Counter()
    for k, x in enumerate(cycle):
        for y in _left_turn(links, cycle[k - 1], x, cycle[(k + 1) % len(cycle)]):
            crossed[tuple(sorted((x, y)))] += 1
    return crossed


def _intersection(links, a, b):
    """The Z2 intersection number of two closed walks (lists of vertices) on a simplicial mesh: how often a runs along
    an edge that b crosses when pushed off to its left, mod 2."""
    crossed = _pushed_left(links, b)
    return sum(crossed[tuple(sorted((a[k], a[(k + 1) % len(a)])))] for k in range(len(a))) % 2


def _form(links, cycles):
    """The matrix of the intersection numbers of closed walks with each other."""
    return np.array([[_intersection(links, a, b) for b in cycles] for a in cycles], dtype=np.int64).reshape(
        len(cycles), len(cycles))


def test_intersection_helpers():
    """On the 4 x 4 square torus, two loops around different ways meet once, and parallel loops never."""
    name, times = "square torus 4x4", 2
    mesh, links = _mesh(name, times), _mesh_links(name, times)
    homology = _homology(name, times)
    a, b = (_fundamental_cycle(mesh, homology.tree, e) for e in homology.leftover)
    assert _intersection(links, a, b) == _intersection(links, b, a) == 1
    assert _intersection(links, a, a) == _intersection(links, b, b) == 0
    ring = [min(links[0])]  # the neighbours of vertex 0, counterclockwise: a loop that bounds
    while len(ring) < len(links[0]):
        ring.append(links[0][ring[-1]])
    assert _intersection(links, a, ring) == _intersection(links, ring, b) == 0


# --- gf2_rank ----------------------------------------------------------------------------------------------------


def test_gf2_rank():
    assert surface.gf2_rank([]) == 0
    assert surface.gf2_rank([0, 0]) == 0
    assert surface.gf2_rank([0b011, 0b110, 0b101]) == 2
    assert surface.gf2_rank([1 << 100, (1 << 100) | 1, 1]) == 2
    assert surface.gf2_rank(np.eye(5, dtype=bool)) == 5
    assert surface.gf2_rank(np.zeros((3, 0), dtype=bool)) == 0
    assert surface.gf2_rank([[1, 1], [1, 1]]) == 1
    assert surface.gf2_rank(np.array([[2, 0], [0, 3]])) == 1  # entries count mod 2
    assert surface.gf2_rank(np.kron(np.eye(3, dtype=int), [[0, 1], [1, 0]])) == 6  # the intersection form of genus 3


# --- tree-cotree -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("times", [0, 2])
@by_lattice
def test_tree_cotree_splits_the_edges(name, times):
    """A breadth-first tree of the vertices, one of the triangles across the other edges, and 2g edges left over."""
    mesh, homology, genus = _mesh(name, times), _homology(name, times), LATTICES[name][1]
    n_vertices, n_edges, n_triangles = len(mesh.kind), len(mesh.edges), len(mesh.triangles)
    tree, cotree = homology.tree, homology.cotree
    assert tree.shape == (n_vertices,) and cotree.shape == (n_triangles,)
    assert tree[0] == cotree[0] == -1 and (tree[1:] >= 0).all() and (cotree[1:] >= 0).all()
    tree_edges, cotree_edges = tree[1:], cotree[1:]
    assert sorted(tree_edges.tolist() + cotree_edges.tolist() + homology.leftover.tolist()) == list(range(n_edges))
    assert homology.leftover.tolist() == sorted(homology.leftover.tolist()) and len(homology.leftover) == 2 * genus

    # the tree: every vertex hangs from a neighbour one step closer to vertex 0
    ends = mesh.edges[tree_edges]
    below = np.arange(1, n_vertices)
    assert ((ends[:, 0] == below) | (ends[:, 1] == below)).all()
    above = ends.sum(axis=1) - below
    hops = shortest_path(csr_matrix((np.ones(n_edges), (mesh.edges[:, 0], mesh.edges[:, 1])),
                                    shape=(n_vertices, n_vertices)), directed=False, unweighted=True, indices=0)
    assert (hops[above] == hops[below] - 1).all()
    assert _components(n_vertices, ends) == 1

    # the cotree: likewise for the triangles, which border each other across the edges that are not in the tree
    faces = _triangles_of_edges(mesh)
    across = np.ones(n_edges, dtype=bool)
    across[tree_edges] = False
    pairs = faces[across]
    hops = shortest_path(csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n_triangles,) * 2),
                         directed=False, unweighted=True, indices=0)
    low = np.arange(1, n_triangles)
    sides = faces[cotree_edges]
    assert ((sides[:, 0] == low) | (sides[:, 1] == low)).all()
    assert (hops[sides.sum(axis=1) - low] == hops[low] - 1).all()
    assert _components(n_triangles, sides) == 1


@pytest.mark.parametrize("times", [0, 2])
@by_lattice
def test_tree_cotree_loops(name, times):
    """Loop δ_j crosses its leftover edge and runs through the cotree: a closed cycle of triangles."""
    mesh, homology, genus = _mesh(name, times), _homology(name, times), LATTICES[name][1]
    mask = homology.mask
    assert mask.shape == (len(mesh.edges), 2 * genus) and mask.dtype == bool
    assert not mask[homology.tree[1:]].any()
    assert (mask[homology.leftover] == np.eye(2 * genus, dtype=bool)).all()
    crossings = mask[mesh.tri_edges].sum(axis=1)  # how many sides of each triangle each loop crosses
    assert np.isin(crossings, [0, 2]).all()  # in and out again: the masks are cocycles
    faces = _triangles_of_edges(mesh)
    for j in range(2 * genus):
        crossed, visited = np.flatnonzero(mask[:, j]), np.flatnonzero(crossings[:, j] == 2)
        assert len(crossed) == len(visited)  # a single cycle of triangles ...
        renumber = {t: k for k, t in enumerate(visited.tolist())}
        assert _components(len(visited), [[renumber[t] for t in pair] for pair in faces[crossed].tolist()]) == 1


@by_lattice
def test_homology_classes(name):
    """The fundamental cycles have the unit classes and an intersection form of rank 2g, and every vertex link has
    the class zero."""
    mesh, homology, links, genus = _mesh(name, 2), _homology(name, 2), _mesh_links(name, 2), LATTICES[name][1]
    cycles = [_fundamental_cycle(mesh, homology.tree, e) for e in homology.leftover]
    classes = [surface.homology_class(homology, _walk_edges(mesh, cycle)) for cycle in cycles]
    assert (np.reshape(classes, (2 * genus, 2 * genus)) == np.eye(2 * genus, dtype=bool)).all()
    form = _form(links, cycles)
    assert (form == form.T).all() and not form.diagonal().any()
    assert surface.gf2_rank(form) == 2 * genus

    count = np.zeros((len(mesh.kind), 2 * genus), dtype=np.int64)  # the link of u: the side opposite u in each triangle
    for i in range(3):
        np.add.at(count, mesh.triangles[:, i], homology.mask[mesh.tri_edges[:, (i + 1) % 3]])
    assert not (count % 2).any()
    assert not surface.homology_class(homology, []).any()


def test_tree_cotree_of_a_sphere_and_a_torus():
    homology = _homology("cube {4,3}", 2)
    assert homology.leftover.shape == (0,) and homology.mask.shape == (len(_mesh("cube {4,3}", 2).edges), 0)
    mesh, links = _mesh("hexagonal torus {6,3}", 2), _mesh_links("hexagonal torus {6,3}", 2)
    homology = _homology("hexagonal torus {6,3}", 2)
    a, b = (_fundamental_cycle(mesh, homology.tree, e) for e in homology.leftover)
    assert _intersection(links, a, b) == 1


def _two_disjoint_tetrahedra():
    mesh = _mesh("tetrahedron {3,3}", 0)
    n_vertices, n_edges = len(mesh.kind), len(mesh.edges)
    return mesh._replace(triangles=np.concatenate([mesh.triangles, mesh.triangles + n_vertices]),
                         tri_edges=np.concatenate([mesh.tri_edges, mesh.tri_edges + n_edges]),
                         edges=np.concatenate([mesh.edges, mesh.edges + n_vertices]),
                         kind=np.concatenate([mesh.kind, mesh.kind]))


def test_tree_cotree_rejects_broken_meshes():
    with pytest.raises(ValueError, match="closed, oriented mesh: the triangles around 1 of the 27 vertices"):
        surface.tree_cotree(_two_tetrahedra_sharing_a_vertex())
    with pytest.raises(ValueError, match="needs a connected mesh"):
        surface.tree_cotree(_two_disjoint_tetrahedra())


def test_tree_cotree_of_a_hyperbolic_pbc_graph():
    g = HyperbolicPBCGraph(7, 3, "R3.1*")
    for a, b in zip(surface.tree_cotree(surface.flag_mesh(g)), _homology("R3.1*", 0)):
        np.testing.assert_array_equal(a, b)


# --- meridians -----------------------------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _meridians(name, seed=0):
    return surface.meridians(_mesh(name, 2), _homology(name, 2), seed=seed)


def _meridian_problems(mesh, homology, links, curves):
    """What is wrong with the meridians of a simplicial mesh, as a list."""
    genus, problems = mesh.genus, []
    if len(curves) != genus:
        return [f"{len(curves)} meridians on a surface of genus {genus}"]
    on_polyline = set(mesh.polyline_edges.ravel().tolist())
    along = {}  # the vertices before and after a vertex inside a polyline
    for row in mesh.polylines.tolist():
        for k in range(1, len(row) - 1):
            along[row[k]] = (row[k - 1], row[k + 1])
    cycles = []
    for i, curve in enumerate(curves):
        cycle, edges = curve.vertices.tolist(), curve.edges.tolist()
        cycles.append(cycle)
        if len(cycle) != len(edges) or len(set(cycle)) != len(cycle) or len(cycle) < 3:
            problems.append(f"meridian {i} is not a simple cycle")
            continue
        if any(sorted(mesh.edges[e].tolist()) != sorted([cycle[k], cycle[(k + 1) % len(cycle)]])
               for k, e in enumerate(edges)):
            problems.append(f"the edges of meridian {i} do not join its consecutive vertices")
        if (mesh.kind[curve.vertices] == SITE).any():
            problems.append(f"meridian {i} runs through a site")
        if on_polyline & set(edges):
            problems.append(f"meridian {i} runs along a polyline")
        if not np.isclose(curve.length, mesh.lengths[curve.edges].sum(), rtol=1e-12):
            problems.append(f"meridian {i} has length {curve.length}")
        if not (curve.homology == surface.homology_class(homology, curve.edges)).all():
            problems.append(f"meridian {i} has the wrong class")
        for k, x in enumerate(cycle):  # crossing a polyline: one of its two neighbours on either side
            if x in along:
                left = _left_turn(links, cycle[k - 1], x, cycle[(k + 1) % len(cycle)])
                if sum(y in left for y in along[x]) != 1:
                    problems.append(f"meridian {i} touches a polyline at vertex {x} without crossing it")
    for i, a in enumerate(cycles):
        for j, b in enumerate(cycles[:i]):
            near = set(b) | {y for x in b for y in links[x]}
            if near & set(a):
                problems.append(f"meridians {j} and {i} come closer than two edges")
    if curves and surface.gf2_rank([curve.homology for curve in curves]) != genus:
        problems.append("the classes of the meridians are not independent")
    cut = np.ones(len(mesh.edges), dtype=bool)
    for curve in curves:
        cut[curve.edges] = False
    if _components(len(mesh.triangles), _triangles_of_edges(mesh)[cut]) != 1:
        problems.append("the meridians separate the surface")

    # the classes against intersection numbers: <meridian, c_k> from the classes and the form of the c_k
    fundamental = [_fundamental_cycle(mesh, homology.tree, e) for e in homology.leftover]
    form = _form(links, fundamental)
    for i, (curve, cycle) in enumerate(zip(curves, cycles)):
        counted = [_intersection(links, cycle, c) for c in fundamental]
        if counted != ((curve.homology.astype(np.int64) @ form) % 2).tolist():
            problems.append(f"the class of meridian {i} does not give its intersection numbers")
    return problems


@by_lattice
def test_meridians(name):
    mesh = _mesh(name, 2)
    assert _meridian_problems(mesh, _homology(name, 2), _mesh_links(name, 2), _meridians(name)) == []


@pytest.mark.parametrize("name", ["R2.1", "R4.6", "square torus 3x3"])
def test_meridians_of_other_seeds(name):
    mesh, homology = _mesh(name, 2), _homology(name, 2)
    assert _meridian_problems(mesh, homology, _mesh_links(name, 2), _meridians(name, seed=1)) == []
    for a, b in zip(_meridians(name), surface.meridians(mesh, homology)):  # the same seed, the same curves
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


def test_meridians_are_short():
    """The 4 x 4 square torus with edges of length 1 has loops of length 4 around it, and none shorter."""
    (curve,) = _meridians("square torus 4x4")
    assert curve.length == pytest.approx(4)


def test_meridians_of_a_sphere():
    assert surface.meridians(_mesh("icosahedron {3,5}", 1)) == []


def test_meridians_left_turns():
    """surface._left_turn agrees with the left turns that the helpers here find from the triangles alone."""
    mesh, links = _mesh("R3.1*", 2), _mesh_links("R3.1*", 2)
    rotation, side_edge = surface._rotation(mesh), mesh.tri_edges.ravel()
    for curve in _meridians("R3.1*"):
        cycle, edges = curve.vertices.tolist(), curve.edges
        for k, x in enumerate(cycle):
            sides = surface._left_turn(mesh, rotation, x, edges[k - 1], edges[k])
            ends = mesh.edges[side_edge[sides]]
            assert (ends == x).any(axis=1).all()
            assert (ends.sum(axis=1) - x).tolist() == _left_turn(links, cycle[k - 1], x, cycle[(k + 1) % len(cycle)])


def test_meridians_need_room():
    """R3.5 refined once has no room for three meridians that keep apart, but refined twice it has."""
    with pytest.raises(surface.MeshTooCoarseError, match=r"found only \d of the 3 meridians that keep apart; refine"):
        surface.meridians(_mesh("R3.5", 1))


def test_meridians_reject():
    with pytest.raises(ValueError, match="simplicial mesh, such as a flag mesh refined once: two edges join"):
        surface.meridians(_mesh("R2.3", 0))
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="roots must be an integer >= 1"):
            surface.meridians(_mesh("R2.1", 2), roots=bad)
    with pytest.raises(ValueError, match="homology does not belong to this mesh"):
        surface.meridians(_mesh("R2.1", 2), _homology("R2.1", 0))


# --- every simple lattice of genus up to 10 ---------------------------------------------------------------------


@pytest.mark.slow
def test_sweep_homology_and_meridians_up_to_genus_10():
    items = sorted((m for maps in conder._index().values() for m in maps if m.multiplicity == 1 and m.genus <= 10),
                   key=lambda m: (m.genus, m.sites, m.label))
    problems = []
    for m in items:
        mesh = surface.refine(surface.flag_mesh(graph.map_graph(m)), 2)
        homology, links = surface.tree_cotree(mesh), _links(mesh.triangles)
        rank = surface.gf2_rank(_form(links, [_fundamental_cycle(mesh, homology.tree, e) for e in homology.leftover]))
        found = [] if rank == 2 * m.genus else [f"the fundamental cycles have an intersection form of rank {rank}"]
        try:
            found += _meridian_problems(mesh, homology, links, surface.meridians(mesh, homology))
        except surface.MeshTooCoarseError as error:
            found.append(str(error))
        problems += [f"{m.label} {{{m.p},{m.q}}}: {problem}" for problem in found]
    assert not problems, "\n".join(problems)


# --- cutting open, handles, chain and net (milestone 3) --------------------------------------------------------------


def _disk_topology(triangles):
    """Euler characteristic and boundary loops of a triangulated surface, from its triangles alone."""
    t = np.asarray(triangles)
    sides = Counter(tuple(sorted(pair)) for pair in zip(t.ravel().tolist(), np.roll(t, -1, axis=1).ravel().tolist()))
    n_vertices = len(np.unique(t))
    chi = n_vertices - len(sides) + len(t)
    boundary = [pair for pair, count in sides.items() if count == 1]
    loops = _components(int(t.max()) + 1, boundary) - (int(t.max()) + 1 - len({x for pair in boundary for x in pair}))
    return chi, loops


@pytest.mark.parametrize("name", ["R3.1*", "square torus 4x4"])
def test_cut_along_meridians(name):
    """Cutting along the g meridians leaves a sphere with 2g holes, as the triangles alone tell."""
    mesh, genus = _mesh(name, 2), LATTICES[name][1]
    curves = _meridians(name)
    sphere = surface.cut(mesh, np.concatenate([c.edges for c in curves]))
    assert (sphere.origin[sphere.triangles] == mesh.triangles).all()
    assert (np.diff(sphere.origin) >= 0).all() and len(np.unique(sphere.origin)) == len(mesh.kind)
    copies = np.bincount(sphere.origin)
    on = np.zeros(len(mesh.kind), dtype=bool)
    on[np.concatenate([c.vertices for c in curves])] = True
    assert (copies[on] == 2).all() and (copies[~on] == 1).all()
    assert len(sphere.boundary) == 2 * genus and sphere.euler_characteristic == 2 - 2 * genus
    assert _disk_topology(sphere.triangles) == (2 - 2 * genus, 2 * genus)
    corner = sphere.triangles.ravel()
    for loop in sphere.boundary:  # consecutive sides meet, and each runs along a meridian edge
        ends = corner[loop - loop % 3 + (loop + 1) % 3]
        assert (ends == np.roll(corner[loop], -1)).all()
        assert on[sphere.origin[corner[loop]]].all()
    assert _components(len(mesh.triangles), _triangles_of_edges(mesh)[~np.isin(
        np.arange(len(mesh.edges)), np.concatenate([c.edges for c in curves]))]) == 1


def test_cut_along_nothing():
    mesh = _mesh("R2.1", 1)
    same = surface.cut(mesh, [])
    assert (same.triangles == mesh.triangles).all() and (same.origin == np.arange(len(mesh.kind))).all()
    assert same.boundary == [] and same.euler_characteristic == mesh.euler_characteristic


@lru_cache(maxsize=None)
def _net(name, seed=0):
    return surface.net(_lattice(name), seed=seed)


def _net_problems(net):
    """What is wrong with a net: its handles, loops, chain, disk, boundary segments and map, as a list."""
    mesh, genus = net.mesh, net.genus
    homology, links = surface.tree_cotree(mesh), _links(mesh.triangles)
    curves = [h.meridian for h in net.handles]
    problems = _meridian_problems(mesh, homology, links, curves)
    on_meridian = {x: k for k, c in enumerate(curves) for x in c.vertices.tolist()}
    number = {tuple(sorted(pair)): k for k, pair in enumerate(mesh.edges.tolist())}

    # the loops: simple, across their own meridian once from right to left, away from the other curves
    for k, h in enumerate(net.handles):
        loop, m = h.loop.vertices.tolist(), h.meridian.vertices.tolist()
        if len(set(loop)) != len(loop) or [on_meridian.get(x) for x in loop if x in on_meridian] != [k]:
            problems.append(f"loop {k} is not simple or does not meet its meridian once, at its start")
            continue
        if h.loop.edges.tolist() != _walk_edges(mesh, loop):
            problems.append(f"the edges of loop {k} do not join its vertices")
        y = m.index(loop[0])
        left = _left_turn(links, m[y - 1], loop[0], m[(y + 1) % len(m)])
        if loop[1] not in left or loop[-1] in left:
            problems.append(f"loop {k} does not cross its meridian from right to left")
        if [_intersection(links, loop, c.vertices.tolist()) for c in curves] != [int(j == k) for j in range(genus)]:
            problems.append(f"loop {k} has the wrong intersection numbers with the meridians")
        others = set().union(*(c.vertices.tolist() for j, c in enumerate(curves) if j != k),
                             *(g.loop.vertices.tolist() for j, g in enumerate(net.handles) if j != k))
        if others & ({x for v in loop[1:] for x in links[v]} | set(loop[1:])):
            problems.append(f"loop {k} comes closer than two edges to another meridian or loop")

    # the chain: holes in pairs, paths between the right holes, the spine crossing each meridian at one vertex
    holes, paths = net.chain.holes, net.chain.paths
    if sorted(map(tuple, holes.tolist())) != [(k, s) for k in range(genus) for s in (0, 1)] or (
            holes[0::2, 0] != holes[1::2, 0]).any():
        problems.append(f"the holes {holes.tolist()} do not come in pairs")
    for j, path in enumerate(paths):
        v = path.vertices.tolist()
        if path.edges.tolist() != [number[tuple(sorted(pair))] for pair in zip(v[:-1], v[1:])]:
            problems.append(f"the edges of path {j} do not join its vertices")
        if on_meridian.get(v[0]) != holes[j, 0] or on_meridian.get(v[-1]) != holes[j + 1, 0] or any(
                x in on_meridian for x in v[1:-1]):
            problems.append(f"path {j} does not run from meridian to meridian through the middle")
        if j % 2 == 0 and set(v[:-1]) != set(net.handles[holes[j, 0]].loop.vertices.tolist()):
            problems.append(f"path {j} is not the loop of its handle")
        if net.chain.level == 0 and j % 2 == 1 and j + 2 < len(paths) and v[-1] != paths[j + 2].vertices[0]:
            problems.append(f"the strict chain does not cross meridian {holes[j + 1, 0]} at one vertex (the twin "
                            f"rule)")
    inner = [set(p.vertices[1:-1].tolist()) for p in paths]
    if sum(map(len, inner)) != len(set().union(*inner)):
        problems.append("two paths of the chain meet")

    # the disk: a triangulated disk whose corners are copies of those of the mesh
    if not (net.origin[net.triangles] == mesh.triangles).all():
        problems.append("the triangles of the disk are not those of the mesh")
    if _disk_topology(net.triangles) != (1, 1):
        problems.append(f"the cut leaves Euler characteristic and boundary loops {_disk_topology(net.triangles)}")

    # the boundary: segments in the order of segment_labels; both sides of a path are copies of it
    labels, ends = net.labels, np.append(net.segments, len(net.boundary))
    loop = np.append(net.boundary, net.boundary[0])
    pieces = [net.origin[loop[ends[s]:ends[s + 1] + 1]].tolist() for s in range(len(labels))]
    if len(labels) != 8 * genus - 4:
        problems.append(f"{len(labels)} segments")
    for (kind, index, part), piece in zip(labels, pieces):
        if kind == "path" and piece != (paths[index].vertices.tolist()[::1 if part == "left" else -1]):
            problems.append(f"the {part} side of path {index} is not a copy of it")
        if kind == "hole" and any(on_meridian.get(x) != holes[index, 0] for x in piece):
            problems.append(f"hole {index} runs off its meridian")

    # the map: onto the unit circle counterclockwise, every triangle positive, and they fill the polygon
    xy = net.xy
    angle = np.unwrap(np.arctan2(xy[net.boundary, 1], xy[net.boundary, 0]))
    if not np.allclose(np.hypot(*xy[net.boundary].T), 1) or not (np.diff(angle) > 0).all() or not np.isclose(
            angle[-1] - angle[0], 2 * np.pi, atol=0.1):
        problems.append("the boundary does not go once counterclockwise around the unit circle")
    p = xy[net.triangles]
    u, v = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2
    polygon = xy[net.boundary]
    shoelace = (polygon[:, 0] * np.roll(polygon[:, 1], -1) - np.roll(polygon[:, 0], -1) * polygon[:, 1]).sum() / 2
    if not (area > 0).all() or not np.isclose(area.sum(), shoelace, rtol=1e-9):
        problems.append("the map folds")
    return problems


NETS = ["square torus 4x4", "hexagonal torus {6,3}", "R2.1", "R3.1*", "R3.1", "R4.2", "R4.6"]


@pytest.mark.parametrize("name", NETS)
def test_net(name):
    net = _net(name)
    assert net.genus == LATTICES[name][1] and net.chain.level == 0  # these all get a strict chain
    assert _net_problems(net) == []


@pytest.mark.parametrize("name", NETS)
def test_chain_keeps_off_the_sites(name):
    """The loops and the paths between the handles pass no site, as the meridians do not: a site on the chain would be
    pinned to the boundary of the disk, and so to the chain on the sphere.  (Before the chain paid a toll for sites,
    R3.1 had 5 of its 56 sites on the chain, R4.2 8 of 30, R7.1* 30 of 72.)"""
    net = _net(name)
    on_chain = np.concatenate([path.vertices for path in net.chain.paths])
    assert (net.mesh.kind[on_chain] != SITE).all()


def test_net_is_deterministic():
    a, b = _net("R2.1"), surface.net(_lattice("R2.1"))
    for x, y in zip((a.triangles, a.origin, a.boundary, a.segments, a.xy), (b.triangles, b.origin, b.boundary,
                                                                            b.segments, b.xy)):
        np.testing.assert_array_equal(x, y)
    assert _net_problems(_net("R2.1", seed=1)) == []


def test_net_of_a_mesh_and_of_a_pbc_graph():
    mesh = _mesh("R3.1*", 2)
    a, b = surface.net(mesh), surface.net(HyperbolicPBCGraph(7, 3, "R3.1*"))
    assert a.mesh is mesh
    np.testing.assert_array_equal(a.xy, b.xy)


def test_net_refines_a_coarse_mesh():
    """R3.5 refined once has no room for its handles; net refines it on its own, but not beyond max_refine."""
    net = surface.net(_lattice("R3.5"), refine=1)
    assert len(net.mesh.triangles) > len(_mesh("R3.5", 1).triangles)
    assert _net_problems(net) == []
    with pytest.raises(surface.MeshTooCoarseError):
        surface.net(_lattice("R3.5"), refine=1, max_refine=0)


def test_net_rejects():
    with pytest.raises(ValueError, match="genus >= 1; this one is a sphere"):
        surface.net(_lattice("cube {4,3}"))
    with pytest.raises(ValueError, match="refine must be an integer >= 0"):
        surface.net(_lattice("R2.1"), refine=-1)
    with pytest.raises(ValueError, match="simplicial mesh"):
        surface.handles(_mesh("R2.3", 0))
    with pytest.raises(ValueError, match="the 2 handles of a mesh of genus 2"):
        surface.chain(_mesh("R2.1", 2), [])


def test_segment_labels():
    for genus in range(1, 6):
        labels = surface.segment_labels(genus)
        assert len(labels) == 8 * genus - 4
        assert Counter(kind for kind, _, _ in labels) == {"hole": 4 * genus - 2, "path": 4 * genus - 2}
        assert sorted(label for label in labels if label[0] == "path") == sorted(
            ("path", j, side) for j in range(2 * genus - 1) for side in ("left", "right"))


def test_floater_needs_a_convex_boundary_in_order():
    square = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
    side = np.array([[1, 0.5 ** 0.5, 0.5 ** 0.5]] * 4)
    angles = surface._corner_angles(0, side)
    clockwise = [[0, 0], [0, 1], [1, 1], [1, 0]]
    with pytest.raises(ValueError, match="area <= 0"):
        surface.floater(square, side, angles, [0, 1, 2, 3], clockwise)


def test_floater_scale():
    """Scales of the weights: all equal, the map is the same; a small scale at a vertex pulls its neighbours less, so
    its triangles grow; any positive scales give a map without folds."""
    net = _net("R2.1")
    mesh, loop = net.mesh, net.boundary
    lengths = mesh.lengths[mesh.tri_edges]
    angles = surface._corner_angles(mesh.curvature, lengths)
    args = (net.triangles, lengths, angles, loop, net.xy[loop])
    plain = surface.floater(*args)
    np.testing.assert_allclose(surface.floater(*args, scale=np.full(len(net.origin), 3.0)), plain, atol=1e-12)
    inner = np.setdiff1d(np.arange(len(net.origin)), loop)
    x = inner[np.argmin(np.hypot(*plain[inner].T))]  # a vertex near the middle
    scale = np.ones(len(net.origin))
    scale[x] = 0.1
    around = (net.triangles == x).any(axis=1)
    areas = [surface._plane_areas(xy[net.triangles[around]]).sum() for xy in (plain, surface.floater(*args, scale))]
    assert areas[1] > 1.5 * areas[0]
    rng = np.random.default_rng(2)
    xy = surface.floater(*args, scale=np.exp(rng.normal(0, 2, len(net.origin))))
    area = surface._plane_areas(xy[net.triangles])
    assert (area > 0).all() and np.isclose(area.sum(), _shoelace(xy[loop]))


def _shoelace(polygon):
    """The area of a polygon, counterclockwise."""
    return (polygon[:, 0] * np.roll(polygon[:, 1], -1) - np.roll(polygon[:, 0], -1) * polygon[:, 1]).sum() / 2


def test_corner_angles_add_up():
    """The angles of a flag triangle are pi/p, pi/2 and pi/q in every geometry."""
    for name in ("cube {4,3}", "square torus 3x3", "R3.1*"):
        mesh = _mesh(name, 0)
        n, p, q, _, _ = _sizes(_lattice(name))
        angles = surface._corner_angles(mesh.curvature, mesh.lengths[mesh.tri_edges])
        np.testing.assert_allclose(np.sort(angles[0]), np.sort([np.pi / p, np.pi / 2, np.pi / q]), atol=1e-9)


# Simple lattices of genus <= 10 whose handles do not fit even at refine 4: few, large sites.  R10.16 fits at
# refine 5; the others stop at the same number of handles however fine the mesh, so the greedy order is to blame.
NETS_TOO_COARSE = {"R9.17", "R10.14"}  # R10.13 and R10.16 fit since the chain keeps off the sites


@pytest.mark.slow
def test_sweep_nets_up_to_genus_10():
    """Every simple lattice of genus <= 10 gets a net, a sphere part and an embedding (about 22 minutes), except the
    known ones."""
    items = sorted((m for maps in conder._index().values() for m in maps if m.multiplicity == 1 and m.genus <= 10),
                   key=lambda m: (m.genus, m.sites, m.label))
    problems = []
    for m in items:
        lattice = graph.map_graph(m)
        try:
            net = surface.net(lattice)
            part = surface.sphere_part(net)
            found = _net_problems(net) + _sphere_problems(part, lattice) + _embedding_problems(surface.embed(part),
                                                                                                lattice)
            if m.label in NETS_TOO_COARSE:
                found.append("now fits: take it off NETS_TOO_COARSE")
        except surface.MeshTooCoarseError as error:
            found = [] if m.label in NETS_TOO_COARSE else [str(error)]
        problems += [f"{m.label} {{{m.p},{m.q}}}: {problem}" for problem in found]
    assert not problems, "\n".join(problems)


# --- the reference surface and the sphere part (milestone 4) ---------------------------------------------------------


def _solid_angles(a, b, c):
    """Signed areas of the spherical triangles with corners a, b, c on the unit sphere (Van Oosterom and Strackee)."""
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    return 2 * np.arctan2(det, 1 + (a * b).sum(axis=1) + (b * c).sum(axis=1) + (c * a).sum(axis=1))


def _hole_frames(ref):
    """The centre of every hole of a reference surface and the directions east and north there, checked: an
    orthonormal frame with east x north = centre, the north of a pair the pole of the great circle through its holes
    (eastwards from A_k to B_k), and on the equator for holes in one row."""
    center, east, north = ref.centers, ref.east, ref.north
    assert np.allclose(np.cross(east, north), center, atol=1e-14) and np.allclose(np.linalg.norm(center, axis=1), 1)
    assert np.allclose((east * north).sum(axis=1), 0, atol=1e-14) and np.allclose(np.linalg.norm(north, axis=1), 1)
    pole = np.cross(center[0::2], center[1::2])
    assert np.allclose(north[0::2], pole / np.linalg.norm(pole, axis=1, keepdims=True)) and np.array_equal(
        north[0::2], north[1::2])
    if np.allclose(center[:, 2], 0):
        assert np.array_equal(north, np.tile([0.0, 0.0, 1.0], (len(center), 1)))
    return center, east, north


def _angles_on_holes(ref, holes, points):
    """The angles of points on the circles of the given holes, counterclockwise from the east as seen from outside, and
    how far each point is from its circle."""
    center, east, north = _hole_frames(ref)
    off = np.abs(np.arccos(np.clip((points * center[holes]).sum(axis=1), -1, 1)) - ref.radius)
    return np.arctan2((points * north[holes]).sum(axis=1), (points * east[holes]).sum(axis=1)) % (2 * np.pi), off


def _ring_on_hole(ref, h, points):
    """The points (on the circle of hole h) in counterclockwise order around it, as seen from outside."""
    center, east, north = _hole_frames(ref)
    return points[np.argsort(np.arctan2(points @ north[h], points @ east[h]))]


def _polygon_areas(ref, rings):
    """The areas of spherical polygons around the centres of the holes, from corners in any order around each."""
    total = 0.0
    for h, ring in enumerate(rings):
        ring = _ring_on_hole(ref, h, ring)
        middle = np.repeat(ref.centers[h][None], len(ring), axis=0)
        total += _solid_angles(middle, ring, np.roll(ring, -1, axis=0)).sum()
    return total


def _bezier_on_sphere(controls, count):
    """The projection onto the unit sphere of the cubic Bezier curve with the given control points, at count + 1 evenly
    spaced parameters, and the fraction of its length up to each (measured along the points)."""
    u = np.linspace(0, 1, count + 1)[:, None]
    point = ((1 - u) ** 3 * controls[0] + 3 * (1 - u) ** 2 * u * controls[1] + 3 * (1 - u) * u ** 2 * controls[2]
             + u ** 3 * controls[3])
    point /= np.linalg.norm(point, axis=1, keepdims=True)
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(point, axis=0), axis=1))])
    return point, run / run[-1]


def _on_path(ref, j, points):
    """Where points lie along path j of a reference surface, as fractions of its length, and how far they are from it.

    The path leaves hole j at its east end straight away from the centre and enters hole j + 1 at its west end straight
    towards the centre, as the projection of a cubic Bezier curve whose inner control points lie a third of the chord
    from its ends along these directions.  Where the control points lie in a plane through the centre, the path is an
    arc of a great circle; the fractions are then the angles along it, exactly.
    """
    center, east, _ = _hole_frames(ref)
    rho = ref.radius
    start = np.cos(rho) * center[j] + np.sin(rho) * east[j]
    stop = np.cos(rho) * center[j + 1] - np.sin(rho) * east[j + 1]
    out, into = np.cos(rho) * east[j] - np.sin(rho) * center[j], np.cos(rho) * east[j + 1] + np.sin(rho) * center[j + 1]
    reach = np.linalg.norm(stop - start) / 3
    controls = np.array([start, start + reach * out, stop - reach * into, stop])
    assert np.allclose(ref.paths[j], controls, atol=1e-14)
    pole = np.cross(start, stop)
    pole /= np.linalg.norm(pole)
    if np.abs(controls @ pole).max() < 1e-12:
        turn = np.arctan2(points @ np.cross(pole, start), points @ start)
        return turn / np.arctan2(stop @ np.cross(pole, start), stop @ start), np.abs(points @ pole)
    dense, frac = _bezier_on_sphere(controls, 1 << 14)
    from scipy.spatial import cKDTree
    at = np.clip(cKDTree(dense).query(points)[1], 1, len(dense) - 2)
    best_t, best_gap = np.zeros(len(points)), np.full(len(points), np.inf)
    for lo in (at - 1, at):  # the nearest point on the chords on either side of the nearest sample
        a, b = dense[lo], dense[lo + 1]
        t = np.clip(((points - a) * (b - a)).sum(axis=1) / ((b - a) ** 2).sum(axis=1), 0, 1)
        gap = np.linalg.norm(a + t[:, None] * (b - a) - points, axis=1)
        better = gap < best_gap
        best_gap[better], best_t[better] = gap[better], (frac[lo] + t * (frac[lo + 1] - frac[lo]))[better]
    return best_t, best_gap


def _reference_problems(ref):
    """What is wrong with a reference surface, as a list."""
    g, problems = ref.genus, []
    points, corner = ref.points, ref.origin[ref.triangles]
    if not np.allclose(np.linalg.norm(points, axis=1), 1, atol=1e-14):
        problems.append("the points are not on the unit sphere")
    if _disk_topology(ref.triangles) != (1, 1):
        problems.append(f"Euler characteristic and boundary loops {_disk_topology(ref.triangles)}, not a disk")
    if len(np.unique(ref.origin)) != len(points):
        problems.append("some points are not vertices of the disk")
    center, _, north = _hole_frames(ref)
    distance = np.arccos(np.clip(points @ center.T, -1, 1))
    if (distance < ref.radius - 1e-12).any():
        problems.append("a point lies inside a hole")

    # The triangles all face outwards and, with the polygons that the points on every circle span, cover the sphere
    # once.
    area = _solid_angles(points[corner[:, 0]], points[corner[:, 1]], points[corner[:, 2]])
    on_circle = np.abs(distance - ref.radius) < 1e-12
    rings = [points[on_circle[:, h]] for h in range(2 * g)]
    if not (area > 0).all() or not np.isclose(area.sum() + _polygon_areas(ref, rings), 4 * np.pi, rtol=1e-12):
        problems.append("the triangles do not cover the sphere outside the holes once")

    # The boundary: segments in the order of the labels, on their circles and paths, every vertex at its share
    ahead = {(a, b): t for t, row in enumerate(ref.triangles.tolist()) for a, b in zip(row, row[1:] + row[:1])}
    loop = np.append(ref.boundary, ref.boundary[0])
    ends = np.append(ref.segments, len(ref.boundary))
    xy = ref.xy[loop]
    alpha = np.unwrap(np.arctan2(xy[:, 1], xy[:, 0]))
    if not np.allclose(np.hypot(*xy.T), 1) or not (np.diff(alpha) > 0).all() or not np.isclose(
            alpha[-1] - alpha[0], 2 * np.pi):
        problems.append("the boundary does not go once counterclockwise around the unit circle")
    alpha -= alpha[0]
    for s, (kind, index, part) in enumerate(ref.labels):
        piece = loop[ends[s]:ends[s + 1] + 1]
        p = points[ref.origin[piece]]
        if not np.allclose(alpha[[ends[s], ends[s + 1]]], ref.intervals[[s, s + 1]], atol=1e-12):
            problems.append(f"segment {s} is not on its interval")
        share = (alpha[ends[s]:ends[s + 1] + 1] - ref.intervals[s]) / (ref.intervals[s + 1] - ref.intervals[s])
        if kind == "hole":
            angle, off = _angles_on_holes(ref, np.full(len(p), index), p)
            turned = (angle[0] - angle) % (2 * np.pi)  # clockwise from the start of the segment
            turned[-1] = turned[-1] or 2 * np.pi
            if off.max() > 1e-12 or not np.allclose(turned / turned[-1], share, atol=1e-9):
                problems.append(f"segment {s} does not run evenly around hole {index}")
            side = p @ north[index]
            if (part == "left" and (side < -1e-12).any()) or (part == "right" and (side > 1e-12).any()):
                problems.append(f"segment {s} is on the wrong half of hole {index}")
        else:
            run, off = _on_path(ref, index, p)
            run = run if part == "left" else 1 - run
            arc = np.allclose(ref.paths[index, :, 2], 0)  # on the equator: exact, else to the resolution of _on_path
            if off.max() > (1e-12 if arc else 1e-6) or not np.allclose(run, share, atol=1e-9 if arc else 1e-4):
                problems.append(f"segment {s} does not run evenly along path {index}")
            third = [ref.origin[np.setdiff1d(ref.triangles[ahead[x, y]], [x, y])[0]] for x, y in zip(piece, piece[1:])]
            ahead_left = np.einsum("ij,ij->i", points[third], np.cross(p[:-1], p[1:])) > 0  # left of each step
            if not ahead_left.all():
                problems.append(f"the {part} side of path {index} is not on its left")

    # The chain: its points have two copies, both on the boundary; every other point one
    copies = np.bincount(ref.origin, minlength=len(points))
    on_chain = np.zeros(len(points), dtype=bool)
    for s, (kind, _, _) in enumerate(ref.labels):
        if kind == "path":
            on_chain[ref.origin[loop[ends[s]:ends[s + 1] + 1]]] = True
    if (copies[on_chain] != 2).any() or (copies[~on_chain] != 1).any() or not np.isin(
            np.flatnonzero(copies[ref.origin] == 2), ref.boundary).all():
        problems.append("the chain is not cut open into two sides")

    # Floater: every triangle counterclockwise, and together they fill the polygon of the boundary
    q = ref.xy[ref.triangles]
    u, v = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    flat = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2
    polygon = ref.xy[ref.boundary]
    shoelace = (polygon[:, 0] * np.roll(polygon[:, 1], -1) - np.roll(polygon[:, 0], -1) * polygon[:, 1]).sum() / 2
    if not (flat > 0).all() or not np.isclose(flat.sum(), shoelace, rtol=1e-9):
        problems.append("the map of the reference surface onto the unit disk folds")
    return problems


@pytest.mark.parametrize("genus", [1, 2, 3, 5, 9])
def test_reference_surface(genus):
    ref = surface.reference_surface(genus)
    assert ref.genus == genus and len(ref.segments) == 8 * genus - 4 and ref.labels == surface.segment_labels(genus)
    apart = np.arccos(np.clip(ref.centers @ ref.centers.T, -1, 1)) + np.pi * np.eye(2 * genus)
    assert (apart > 2 * ref.radius).all() and np.allclose(ref.centers[:, 2], 0)  # one row on the equator
    assert _reference_problems(ref) == []


def _distances(points, to):
    """For every point, the distance to the nearest of some other points."""
    return np.abs(points[:, None] - to[None]).max(axis=2).min(axis=1)


def test_reference_surface_with_samples():
    """Given samples replace the evenly spaced ones: 24 on every segment, unevenly spaced, but never more than pi / 4
    apart on a circle, so that none are added."""
    genus, count = 2, 24
    rng = np.random.default_rng(1)
    segment = np.repeat(np.arange(8 * genus - 4), count)
    frac = (np.tile(np.arange(count), 8 * genus - 4) + np.where(np.arange(len(segment)) % count, rng.uniform(
        0.1, 0.9, len(segment)), 0)) / count
    ref = surface.reference_surface(genus, samples=(segment, frac))
    assert _reference_problems(ref) == []
    # every sample is a vertex of the boundary, on both sides for a path, and the boundary has no other vertices
    expected, found = surface._segment_points(ref, segment, frac), ref.points[ref.origin[ref.boundary]]
    assert _distances(found, expected).max() < 1e-12 and _distances(expected, found).max() < 1e-12


def test_reference_surface_fills_wide_gaps():
    """With samples only at the ends of the segments, evenly spaced points fill the circles and the paths."""
    genus = 3
    segment = np.arange(8 * genus - 4)
    ref = surface.reference_surface(genus, samples=(segment, np.zeros(len(segment))))
    assert _reference_problems(ref) == []
    found = ref.points[ref.origin[ref.boundary]]
    assert _distances(surface._segment_points(ref, segment, np.zeros(len(segment))), found).max() < 1e-12
    center, east, north = _hole_frames(ref)
    for h in range(2 * genus):
        on = np.abs(np.arccos(np.clip(found @ center[h], -1, 1)) - ref.radius) < 1e-12
        angle = np.sort(np.arctan2(found[on] @ north[h], found[on] @ east[h]))
        assert np.diff(np.append(angle, angle[0] + 2 * np.pi)).max() <= np.pi / 4 + 1e-12


def test_reference_surface_layout():
    ref = surface.reference_surface(3, radius=0.1, longitudes=[-2, -1.5, -0.3, 0.2, 1, 2.1], spacing=0.03)
    assert ref.radius == 0.1 and ref.longitudes.tolist() == [-2, -1.5, -0.3, 0.2, 1, 2.1]
    assert _reference_problems(ref) == []
    lengths = np.diff(ref.intervals)  # the shares of the boundary: circles and paths at their lengths
    assert lengths[0] / lengths[1] == pytest.approx(2 * np.pi * np.sin(0.1) / (0.5 - 0.2))


@pytest.mark.parametrize("genus, rows", [(1, 2), (3, 2), (5, 3), (10, 2), (10, 3)])
def test_reference_surface_in_rows(genus, rows):
    """The pairs spaced evenly along a spiral that winds rows times around the sphere, eastwards and southwards; the
    loops along the great circles through their pairs, the paths between them curved."""
    ref = surface.reference_surface(genus, rows=rows)
    assert _reference_problems(ref) == []
    lon = np.unwrap(ref.longitudes)
    assert (np.diff(lon) > 0).all() and lon[-1] - lon[0] < 2 * np.pi * rows  # eastwards, no more than rows times round
    assert (np.diff(ref.centers[:, 2]) < 0).all()  # southwards
    apart = np.arccos(np.clip((ref.centers[0::2] * ref.centers[1::2]).sum(axis=1), -1, 1))
    assert np.isclose(ref.radius, apart.max() / 6, rtol=0.05)  # a third of half the way from A_k to B_k
    curved = [surface._great_circle(controls) is None for controls in ref.paths]
    assert not any(curved[0::2]) and all(curved[1::2])  # the loops are arcs, the paths between pairs are not


def test_default_rows():
    assert [surface.default_rows(g) for g in range(1, 14)] == [1] * 10 + [2] * 3
    assert np.array_equal(surface.reference_surface(4, rows=1).centers, surface.reference_surface(4).centers)
    assert not np.allclose(surface.reference_surface(11).centers[:, 2], 0)


def test_reference_surface_rejects():
    with pytest.raises(ValueError, match="genus must be an integer >= 1"):
        surface.reference_surface(0)
    with pytest.raises(ValueError, match="the holes must not overlap"):
        surface.reference_surface(2, radius=0.5)
    with pytest.raises(ValueError, match="the holes must not overlap"):
        surface.reference_surface(1, longitudes=[0.5, 0.1])
    with pytest.raises(ValueError, match="longitudes must give the 4 centres"):
        surface.reference_surface(2, longitudes=[0, 1, 2])
    with pytest.raises(ValueError, match="spacing must lie between 0 and"):
        surface.reference_surface(2, spacing=0.5)
    for samples in [([0, 12], [0.0, 0.5]), ([0, 1], [0.0, 1.0]), ([0, 1], [0.0]), ([0.0, 1.0], [0.0, 0.5])]:
        with pytest.raises(ValueError, match="samples must be two arrays"):
            surface.reference_surface(2, samples=samples)
    with pytest.raises(ValueError, match="rows must be an integer >= 1"):
        surface.reference_surface(2, rows=0)
    with pytest.raises(ValueError, match="the holes must not overlap: radius must be positive and less than half"):
        surface.reference_surface(5, rows=2, radius=0.6)
    with pytest.raises(ValueError, match="the holes and the chain do not fit: path 1 bends too sharply"):
        surface.reference_surface(2, rows=2)  # the path between the pairs winds once round the sphere
    with pytest.raises(ValueError, match="the holes and the chain do not fit: path 1 runs into a hole"):
        surface.reference_surface(5, rows=3, radius=0.3)


@lru_cache(maxsize=None)
def _sphere_part(name):
    return surface.sphere_part(_net(name))


def _sphere_problems(part, lattice):
    """What is wrong with a sphere part, as a list."""
    net, ref, xyz, g = part.net, part.reference, part.xyz, part.genus
    mesh, problems = net.mesh, _reference_problems(part.reference)
    if not np.allclose(np.linalg.norm(xyz, axis=1), 1, atol=1e-14):
        problems.append("the vertices are not on the unit sphere")

    # The boundary of the net is part of that of the reference surface in the unit disk, vertex for vertex and in
    # order.  The reference surface has more vertices only where the net leaves gaps wider than pi / 4 on a circle.
    from scipy.spatial import cKDTree
    gap, at = cKDTree(ref.xy[ref.boundary]).query(part.xy[net.boundary])
    if gap.max() > 1e-12 or not (np.diff((at - at[0]) % len(ref.boundary)) > 0).all():
        problems.append("the boundary of the net is not part of that of the reference surface in the unit disk")
    elif not np.allclose(xyz[net.boundary], ref.points[ref.origin[ref.boundary[at]]], atol=1e-12):
        problems.append("the boundary of the net is not where the reference surface has it")
    else:  # a side along the boundary of the net that is a side of the reference surface goes onto it
        side = (np.roll(at, -1) - at) % len(ref.boundary) == 1
        u, w = net.boundary[side], np.roll(net.boundary, -1)[side]
        along = np.array([0.01, 0.5, 0.99])[None, :, None]
        mapped = surface._to_sphere(ref, (part.xy[u][:, None] + along * (part.xy[w] - part.xy[u])[:, None]).reshape(
            -1, 2)).reshape(len(u), 3, 3)
        ahead = np.einsum("kij,kj->ki", mapped - xyz[u][:, None], xyz[w] - xyz[u])
        if np.abs(np.einsum("kij,kj->ki", mapped, np.cross(xyz[u], xyz[w]))).max() > 1e-12 or not (
                (ahead > 0) & (ahead < ((xyz[w] - xyz[u]) ** 2).sum(axis=1)[:, None])).all():
            problems.append("a side along the boundary of the net does not go onto the boundary of the reference "
                            "surface")
    q = part.xy[net.triangles]
    u, v = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    if not ((u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) > 0).all():
        problems.append("the map of the net onto the unit disk folds")

    # Copies: those of a vertex off the meridians at one point, those of a vertex of meridian k on A_k and on B_k
    meridian = np.full(len(mesh.kind), -1)
    for k in range(g):
        meridian[net.handles[net.chain.holes[2 * k, 0]].meridian.vertices] = k  # handle k along the chain
    off = meridian[net.origin] < 0
    order = np.lexsort((part.hole, net.origin))
    same = (net.origin[order][1:] == net.origin[order][:-1]) & (part.hole[order][1:] == part.hole[order][:-1])
    if np.abs(xyz[order][1:][same] - xyz[order][:-1][same]).max(initial=0) > 1e-12:
        problems.append("the copies of a vertex on the same hole or off the holes are not at the same point")
    if (part.hole[off] != -1).any() or not np.isnan(part.angle[off]).all() or (
            part.hole[~off] // 2 != meridian[net.origin[~off]]).any():
        problems.append("the vertices on the holes are not the copies of the meridians")
    for k in range(g):
        on = [np.unique(net.origin[part.hole == 2 * k + side]) for side in (0, 1)]
        whole = len(net.handles[net.chain.holes[2 * k, 0]].meridian.vertices)
        if not (np.array_equal(on[0], on[1]) and len(on[0]) == whole):
            problems.append(f"handle {k} does not have every vertex of its meridian once on each of its holes")
    hole = part.hole >= 0
    angle, gap = _angles_on_holes(ref, part.hole[hole], xyz[hole])
    turned = np.abs(angle - part.angle[hole])
    if gap.max(initial=0) > 1e-12 or np.minimum(turned, 2 * np.pi - turned).max(initial=0) > 1e-9:
        problems.append("the vertices on the holes are not at their angles on their circles")

    # Without a twist: a vertex at the angle a on A_k lies at pi - a on B_k, where the chain crosses every meridian
    # it meets once (the paths between the handles arrive and leave at copies of the same vertex)
    paths = net.chain.paths
    if all(paths[j].vertices[-1] == paths[j + 2].vertices[0] for j in range(1, 2 * g - 3, 2)):
        for k in range(g):
            at = [dict(zip(net.origin[part.hole == 2 * k + side].tolist(), part.angle[part.hole == 2 * k + side]))
                  for side in (0, 1)]
            twist = np.array([(at[0][x] + at[1][x] - np.pi) % (2 * np.pi) for x in at[0]])
            if np.minimum(twist, 2 * np.pi - twist).max() > 1e-9:
                problems.append(f"handle {k} is glued with a twist")

    # No vertex of the net lies inside the polygon that the boundary of the reference surface has on a hole.  (The
    # net's triangles drawn flat between their corners are not checked: where the map stretches them, they fold.)
    center = ref.centers
    corner = ref.points[np.unique(ref.origin[ref.boundary])]  # each point once, the ends of the paths too
    for h in range(2 * g):
        on = np.abs(np.arccos(np.clip(corner @ center[h], -1, 1)) - ref.radius) < 1e-12
        ring = _ring_on_hole(ref, h, corner[on])  # counterclockwise
        near = xyz[np.arccos(np.clip(xyz @ center[h], -1, 1)) < ref.radius]
        inside = (near @ np.cross(ring, np.roll(ring, -1, axis=0)).T > 1e-12).all(axis=1)
        if inside.any():
            problems.append(f"{np.count_nonzero(inside)} vertices of the net lie inside hole {h}")

    # The rotation system: around every site, the edges leave in the order of its neighbours, counterclockwise as seen
    # from outside.  Their directions are taken a tiny step along the first piece of every edge, in the unit disk.
    p = len(lattice.nbrs[0])
    tri_of_edge = np.argsort(mesh.tri_edges.ravel(), kind="stable") // 3
    sites, steps = [], []
    for c, row in enumerate(lattice.sides):
        for e in row:
            first = 0 if mesh.polylines[e, 0] == c else -1
            w, piece = mesh.polylines[e, 1 if first == 0 else -2], mesh.polyline_edges[e, first]
            t = tri_of_edge[2 * piece]
            corners = mesh.triangles[t].tolist()
            a, b = net.triangles[t, corners.index(c)], net.triangles[t, corners.index(w)]
            sites.append(a)
            steps.append(part.xy[a] + 1e-6 * (part.xy[b] - part.xy[a]))
    site = xyz[sites].reshape(-1, p, 3)[:, 0]
    away = surface._to_sphere(ref, np.array(steps)).reshape(-1, p, 3) - site[:, None]
    first = away[:, 0] / np.linalg.norm(away[:, 0], axis=1, keepdims=True)
    turn = np.arctan2(np.einsum("ckj,cj->ck", away, np.cross(site, first)), np.einsum("ckj,cj->ck", away, first))
    turn = turn % (2 * np.pi)
    turn[:, 0] = 0
    wrong = np.count_nonzero((np.diff(turn, axis=1) <= 0).any(axis=1))
    if wrong:
        problems.append(f"the edges leave {wrong} sites in the wrong order")
    return problems


SPHERE_PARTS = ["square torus 4x4", "hexagonal torus {6,3}", "R2.1", "R3.1*", "R3.1", "R4.2", "R4.6"]


@pytest.mark.parametrize("name", SPHERE_PARTS)
def test_sphere_part(name):
    part = _sphere_part(name)
    assert part.genus == LATTICES[name][1] and part.net is _net(name)
    assert _sphere_problems(part, _lattice(name)) == []


def test_sphere_part_is_deterministic():
    a, b = _sphere_part("R2.1"), surface.sphere_part(_lattice("R2.1"))
    for x, y in [(a.xy, b.xy), (a.xyz, b.xyz), (a.hole, b.hole), (a.angle, b.angle), (a.reference.xy, b.reference.xy)]:
        np.testing.assert_array_equal(x, y)


def _tile_areas(part, samples=16):
    """The area on the sphere of the tile of every site: random points in the triangles of the reference surface, each
    for its share of the area, located in the map of the net onto the unit disk."""
    ref, net = part.reference, part.net
    corners = ref.points[ref.origin[ref.triangles]]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    weights = np.random.default_rng(4).dirichlet(np.ones(3), size=(len(area), samples))
    disk = np.einsum("tsk,tkd->tsd", weights, ref.xy[ref.triangles]).reshape(-1, 2)
    found, _ = surface._locate(part.xy, net.triangles, disk)
    n = int(np.count_nonzero(net.mesh.kind == SITE))
    return np.bincount(net.mesh.site[found], weights=np.repeat(area / samples, samples), minlength=n)


@pytest.mark.parametrize("name, before, after", [("R2.1", 4, 2), ("R3.1*", 4, 3), ("R4.2", 8, 6)])
def test_sphere_part_relaxed(name, before, after):
    """All tiles of a regular lattice have the same area.  Floater's map with the intrinsic weights spreads their areas
    on the sphere over a wide range; relaxed, they come out much more even (the ratio of the 95th to the 5th
    percentile: R2.1 5.9 -> 1.3, R3.1* 5.6 -> 2.2, R4.2 14 -> 4.5).  relax=0 is the map with the intrinsic weights."""
    relaxed, plain = _sphere_part(name), surface.sphere_part(_net(name), relax=0)
    net, mesh = plain.net, plain.net.mesh
    lengths = mesh.lengths[mesh.tri_edges]
    loop = net.boundary
    xy = surface.floater(net.triangles, lengths, surface._corner_angles(mesh.curvature, lengths), loop,
                         plain.xy[loop])
    np.testing.assert_array_equal(plain.xy, xy)
    assert _sphere_problems(plain, _lattice(name)) == []  # relaxed: see test_sphere_part
    spread = [np.subtract(*np.log(np.percentile(_tile_areas(part), [95, 5]))) for part in (plain, relaxed)]
    assert spread[0] > np.log(before) and spread[1] < np.log(after) and spread[1] < 0.6 * spread[0]


def test_sphere_part_of_a_coarse_mesh():
    """R3.5 refined twice has short meridians: the polygons on its holes cut a little into the circles."""
    net = surface.net(_lattice("R3.5"))
    part = surface.sphere_part(net, radius=0.3)
    assert part.reference.radius == 0.3
    assert _sphere_problems(part, _lattice("R3.5")) == []


def test_sphere_part_rejects():
    with pytest.raises(ValueError, match="genus >= 1; this one is a sphere"):
        surface.sphere_part(_lattice("cube {4,3}"))
    with pytest.raises(ValueError, match="the holes must not overlap"):
        surface.sphere_part(_net("R2.1"), radius=1.0)
    with pytest.raises(ValueError, match="relax must be an integer >= 0"):
        surface.sphere_part(_net("R2.1"), relax=-1)


def test_locate_points_on_and_just_outside_the_boundary():
    """The trapezoid map may miss points on the boundary or outside it by a rounding error; they get the nearest
    triangle, with barycentric coordinates raised to zero and summing to one."""
    xy = np.array([[0.0, 0.0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]])
    triangles = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    points = np.array([[0.5, 0.25], [1.0, 0.5], [1 + 1e-13, 0.5], [0.5, -1e-12], [-1e-9, 1 + 1e-9]])
    found, weights = surface._locate(xy, triangles, points)
    assert found.tolist()[:4] == [0, 1, 1, 0] and found[4] in (2, 3)
    assert (weights >= 0).all() and np.allclose(weights.sum(axis=1), 1)
    assert np.allclose(np.einsum("ki,kij->kj", weights, xy[triangles[found]]), points, atol=1e-8)


def test_locate_points_on_a_crowded_boundary():
    """A square with 200 short edges along the middle of its bottom side, all in triangles with the apex (0.5, 0.5).
    The centroids of these triangles crowd towards the middle, so dozens of wrong triangles have their centroids
    nearer to a point on the bottom side than the right one; the walk still finds the triangle the point lies in."""
    count = 200
    bottom = np.stack([np.linspace(0.4, 0.6, count + 1), np.zeros(count + 1)], axis=1)
    xy = np.concatenate([[[0.0, 0.0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]], bottom])
    fan = [[5 + i, 6 + i, 4] for i in range(count)]
    triangles = np.array(fan + [[0, 5, 4], [5 + count, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    x = 0.4 + 0.2 * (np.arange(30, 170, 7) + 0.5) / count  # the middles of some short edges
    points = np.concatenate([np.stack([x, np.zeros_like(x)], axis=1), np.stack([x, np.full_like(x, -1e-13)], axis=1)])
    found, weights = surface._locate(xy, triangles, points)
    assert (surface._barycentric(points, xy[triangles[found]]).min(axis=1) > -1e-9).all()
    assert np.allclose(np.einsum("ki,kij->kj", weights, xy[triangles[found]]), points, atol=1e-12)


# --- the embedding in space (milestone 5) -----------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _embedding(name):
    return surface.embed(_sphere_part(name))


def _arcs_cross(a, b, c, d):
    """Whether the short great-circle arcs from a to b and from c to d (rows of arrays of shape (k, 3)) cross.

    Each arc must have its ends on either side of the great circle of the other, by more than a rounding error: arcs
    on the same great circle do not cross.  The normal of the great circle through p and q is p x (q - p), not p x q:
    q - p is exact for nearby points, so the normal of a short arc keeps its full precision (p x q of two unit vectors
    1e-9 apart is a difference of numbers near 1 and has lost all but 7 digits).  The side of a point z is then
    measured as n . (z - p), which is known to about 1e-16 |z - p|.
    """

    def sides(p, q, x, y):
        """Whether x and y lie on opposite sides of the great circle through p and q, beyond rounding."""
        n = np.cross(p, q - p)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        dx, dy = (n * (x - p)).sum(axis=1), (n * (y - p)).sum(axis=1)
        ex, ey = 1e-13 * np.linalg.norm(x - p, axis=1), 1e-13 * np.linalg.norm(y - p, axis=1)
        return (dx * dy < 0) & (np.abs(dx) > ex) & (np.abs(dy) > ey)

    return sides(a, b, c, d) & sides(c, d, a, b) & ((a * c).sum(axis=1) > 0)


def _crossings_on_the_sphere(curves, chunk=4096):
    """The pairs of pieces of the curves on the unit sphere that cross (pieces with a common end do not count), as
    pairs of (curve, piece).

    Two pieces can only cross if their midpoints are at most half the length of the one plus half that of the other
    apart.  The pieces are sorted into classes of lengths within a factor of 2, and every piece looks for candidates in
    every class within its own half length plus the longest half length of the class, a chunk at a time: so the
    memory stays small even where most pieces are short and a few long.
    """
    from scipy.spatial import cKDTree
    starts, ends, owner = [], [], []
    for e, curve in enumerate(curves):
        on = np.abs(np.linalg.norm(curve, axis=1) - 1) < 1e-12
        both = np.flatnonzero(on[:-1] & on[1:] & (curve[1:] != curve[:-1]).any(axis=1))
        starts.append(curve[both])
        ends.append(curve[both + 1])
        owner += [(e, int(k)) for k in both]
    a, b = np.concatenate(starts), np.concatenate(ends)
    mid, half = (a + b) / 2, np.linalg.norm(b - a, axis=1) / 2
    level = np.floor(np.log2(half / half.min())).astype(np.int64)
    found = []
    for cls in np.unique(level):
        members = np.flatnonzero(level == cls)
        tree, reach = cKDTree(mid[members]), half[members].max()
        for lo in range(0, len(a), chunk):
            near = tree.query_ball_point(mid[lo:lo + chunk], 1.01 * (half[lo:lo + chunk] + reach))
            i = np.repeat(np.arange(lo, lo + len(near)), [len(x) for x in near])
            j = members[np.concatenate(near).astype(np.int64)]
            i, j = i[j > i], j[j > i]  # each pair once: from the piece with the smaller number
            common = ((a[i] == a[j]).all(axis=1) | (a[i] == b[j]).all(axis=1) | (b[i] == a[j]).all(axis=1)
                      | (b[i] == b[j]).all(axis=1))
            i, j = i[~common], j[~common]
            cross = _arcs_cross(a[i], b[i], a[j], b[j])
            found += [(owner[x], owner[y]) for x, y in zip(i[cross].tolist(), j[cross].tolist())]
    return found


def _distances_to_pieces(points, line):
    """The distance of every point to every piece of a polyline, shape (P, K) for K pieces."""
    a, b = line[:-1], line[1:]
    d = b - a
    t = np.clip(np.einsum("pkj,kj->pk", points[:, None] - a[None], d) / (d * d).sum(axis=1), 0, 1)
    return np.linalg.norm(points[:, None] - (a + t[..., None] * d), axis=2)


def _tube_problems(emb, k):
    """What is wrong with tube k of an embedding, as a list."""
    tube, part, problems = emb.tubes[k], emb.part, []
    net, ref = part.net, part.reference
    n_rings, r = len(tube.s), tube.radius
    center, east, north = _hole_frames(ref)
    up = north[2 * k]
    phi = np.linspace(0, 2 * np.pi, 13)

    def on_hole(h, angle):
        return np.cos(ref.radius) * center[h] + np.sin(ref.radius) * (
            np.cos(angle)[:, None] * east[h] + np.sin(angle)[:, None] * north[h])

    # The ends are the circles of A_k and B_k, phi at pi - phi on B_k; the frame is orthonormal, in the plane of the
    # great circle through the holes, without a twist
    if not (np.allclose(tube.points(0, phi), on_hole(2 * k, phi), atol=1e-14)
            and np.allclose(tube.points(n_rings - 1, phi), on_hole(2 * k + 1, np.pi - phi), atol=1e-14)):
        problems.append(f"the ends of tube {k} are not the circles of its holes")
    along = tube.axis[2:] - tube.axis[:-2]  # central differences at the inner rings (the ends are checked above)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    mid = (n_rings - 1) // 2
    if not (np.array_equal(tube.up, up) and np.allclose(np.linalg.norm(tube.normal, axis=1), 1)
            and np.allclose(tube.normal @ up, 0) and np.allclose(tube.axis @ up, 0)
            and np.allclose(np.linalg.norm(tube.tangent, axis=1), 1) and np.allclose(tube.tangent @ up, 0)
            and np.abs((tube.normal * tube.tangent).sum(axis=1)).max() < 1e-12
            and ((tube.tangent[1:-1] * along).sum(axis=1) > 0.99).all() and tube.normal[mid] @ tube.axis[mid] < 0
            and tube.s[0] == 0 and tube.s[-1] == 1 and (np.diff(tube.s) > 0).all()):
        problems.append(f"the frame of tube {k} is not in the plane of its holes, across the axis, inwards")

    # The radius: that of the holes at the ends; along the arch (the rings where it is least) evenly spaced.  The
    # normals are perpendicular to the surface (to its steps around the rings and along the lines phi = const), point
    # away from the axis, and at the rims of a flared tube are those of the sphere (the tube leaves it tangentially).
    hole = np.sin(ref.radius)
    arch = np.flatnonzero(np.isclose(tube.radii, r))
    flared = r < hole - 1e-12
    if not (np.isclose(tube.radii[0], hole) and np.isclose(tube.radii[-1], hole) and (tube.radii >= r - 1e-12).all()
            and np.array_equal(arch, np.arange(arch[0], arch[-1] + 1))
            and np.allclose(np.diff(tube.s[arch]), np.diff(tube.s[arch]).mean())
            and (flared or len(arch) == n_rings)):
        problems.append(f"tube {k} is not as wide as its holes at the ends and evenly narrow along its arch")
    phi = phi[:-1]
    grid = tube.points(np.arange(n_rings)[:, None], phi[None])
    up_grid = tube.normals(np.arange(n_rings)[:, None], phi[None])
    around = np.roll(grid, -1, axis=1) - np.roll(grid, 1, axis=1)  # tangent to the circles of the cross-sections
    lengthwise = np.diff(grid, axis=0)  # chords between neighbouring rings, against the mean normal at their ends
    lengthwise /= np.linalg.norm(lengthwise, axis=2, keepdims=True)
    off_axis = grid - tube.axis[:, None]
    if not (np.allclose(np.linalg.norm(up_grid, axis=2), 1) and np.abs((up_grid * around).sum(axis=2)).max() < 1e-12
            and (np.abs(((up_grid[1:] + up_grid[:-1]) / 2 * lengthwise).sum(axis=2))  # O(h^2): more on coarse tubes
                 < 0.02 + ((up_grid[1:] - up_grid[:-1]) ** 2).sum(axis=2)).all()
            and ((up_grid * off_axis).sum(axis=2) > 0).all()):
        problems.append(f"the normals of tube {k} are not those of its surface")
    if flared and not np.allclose(up_grid[[0, -1]], grid[[0, -1]], atol=1e-12):
        problems.append(f"tube {k} does not leave the sphere tangentially")

    # The meridian: every vertex at its angles on A_k and B_k, in the same cyclic order at every ring
    meridian = net.handles[net.chain.holes[2 * k, 0]].meridian
    at = []
    for side in (0, 1):
        copies = np.flatnonzero(part.hole == 2 * k + side)
        at.append(dict(zip(net.origin[copies].tolist(), part.angle[copies].tolist())))
    on_a = np.array([at[0][x] for x in tube.vertices.tolist()])
    on_b = np.array([at[1][x] for x in tube.vertices.tolist()])
    miss_a = np.abs((tube.angle - on_a + np.pi) % (2 * np.pi) - np.pi).max()
    miss_b = np.abs((tube.angle + tube.twist - (np.pi - on_b) + np.pi) % (2 * np.pi) - np.pi).max()
    if not np.array_equal(tube.vertices, meridian.vertices) or max(miss_a, miss_b) > 1e-12:
        problems.append(f"the meridian on tube {k} is not at its angles on the holes")
    order = np.argsort(tube.angle)
    psi = tube.angle[order][None] + tube.s[:, None] * tube.twist[order][None]
    if not ((np.diff(psi, axis=1) > 0).all() and (psi[:, -1] - psi[:, 0] < 2 * np.pi).all()):
        problems.append(f"the meridian on tube {k} does not keep its order")
    if np.abs(tube.twist).max() > np.pi + 1e-9 and np.abs(tube.twist - 2 * np.pi * np.round(
            np.median(tube.twist) / (2 * np.pi))).sum() < np.abs(tube.twist).sum():
        problems.append(f"tube {k} twists more than it needs to")

    # In space: out of the sphere between its ends, and every ring further than its radius from the axis two rings away
    # and more (so that other parts of the tube do not come close)
    ring = tube.points(np.arange(n_rings)[:, None], np.linspace(0, 2 * np.pi, 64, endpoint=False)[None])
    if (np.linalg.norm(ring[1:-1], axis=2) <= 1).any():
        problems.append(f"tube {k} meets the sphere")
    apart = _distances_to_pieces(ring.reshape(-1, 3), tube.axis).reshape(n_rings, -1, n_rings - 1)
    far = np.abs(np.arange(n_rings - 1)[None] + 0.5 - np.arange(n_rings)[:, None]) >= 2
    if (apart.min(axis=1) < 0.95 * tube.radii[:, None])[far].any():
        problems.append(f"tube {k} comes close to itself")
    curve = emb.meridians[k]
    around = curve - tube.axis[mid]
    turned = np.diff(np.unwrap(np.arctan2(around @ up, around @ tube.normal[mid])))
    if not (np.array_equal(curve[0], curve[-1]) and np.allclose(np.linalg.norm(around, axis=1), r)
            and _distances(tube.points(mid, tube.angle + tube.s[mid] * tube.twist), curve).max() < 1e-12
            and np.isclose(abs(turned.sum()), 2 * np.pi) and ((turned > 0).all() or (turned < 0).all())):
        problems.append(f"the meridian of tube {k} is not once around the middle of the tube, through its vertices")
    return problems


def _flat_area(points, triangles, total=True):
    """The areas of flat triangles in space, or their sum."""
    a, b, c = (points[triangles[:, i]] for i in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    return area.sum() if total else area


def _embedding_problems(emb, lattice):
    """What is wrong with an embedding in space, as a list."""
    part, problems = emb.part, []
    net, ref, mesh, g = part.net, part.reference, part.net.mesh, emb.genus
    n, p = len(lattice.nbrs), len(lattice.nbrs[0])
    if len(emb.tubes) != g or [t.index for t in emb.tubes] != list(range(g)):
        problems.append("there is not one tube for every handle, in the order of the chain")
        return problems
    for k in range(g):
        problems += _tube_problems(emb, k)
    if net.chain.level == 0 and max(np.abs(t.twist).max() for t in emb.tubes) > 1e-9:
        problems.append("a strict chain, but a handle twists")
    from scipy.spatial import cKDTree
    rings = [t.points(np.arange(len(t.s))[:, None], np.linspace(0, 2 * np.pi, 64)[None]).reshape(-1, 3)
             for t in emb.tubes]
    for k in range(g):
        for j in range(k):
            if cKDTree(rings[j]).query(rings[k])[0].min() < 0.5 * emb.tubes[k].radius:
                problems.append(f"tubes {j} and {k} come close")

    # The sites and the edges: the sites where the sphere part has them, every edge between its two sites
    first = np.searchsorted(net.origin, np.arange(n))
    if emb.sites.shape != (n, 3) or not np.array_equal(emb.sites, part.xyz[first]):
        problems.append("the sites are not where the sphere part has them")
    for c in range(n):
        for k, e in enumerate(lattice.sides[c]):
            if sorted(emb.edges[e].tolist()) != sorted([c, lattice.nbrs[c][k]]):
                problems.append(f"edge {e} does not join site {c} to its neighbour {lattice.nbrs[c][k]}")
    for e, curve in enumerate(emb.curves):
        if not (np.array_equal(curve[0], emb.sites[emb.edges[e, 0]])
                and np.array_equal(curve[-1], emb.sites[emb.edges[e, 1]])):
            problems.append(f"the curve of edge {e} does not run between its sites")

    # Over the handles: the curve of every edge leaves the sphere once for every meridian it crosses, and runs along the
    # line of the vertex where it crosses on the tube, from the hole on the side it comes from.  The normals: the point
    # itself on the sphere, away from the axis on the tube, and halfway between the two on the rims of the holes.
    slot = {x: (t.index, j) for t in emb.tubes for j, x in enumerate(t.vertices.tolist())}
    on_sphere = []
    for e, curve in enumerate(emb.curves):
        crossed = [slot[x] for x in mesh.polylines[e, 1:-1].tolist() if x in slot]
        off = np.abs(np.linalg.norm(curve, axis=1) - 1) > 1e-12
        runs = np.flatnonzero(np.diff(np.concatenate([[0], off.astype(np.int8), [0]]))).reshape(-1, 2)
        on_sphere.append(curve[~off])
        if len(runs) != len(crossed):
            problems.append(f"edge {e} leaves the sphere {len(runs)} times but crosses {len(crossed)} meridians")
            continue
        normals = curve / np.linalg.norm(curve, axis=1, keepdims=True)
        for (lo, hi), (k, j) in zip(runs.tolist(), crossed):
            t = emb.tubes[k]
            ring = np.arange(len(t.s))
            line = t.points(ring, t.angle[j] + t.s * t.twist[j])
            got = curve[lo - 1:hi + 1]
            if len(got) == len(line) and np.allclose(got, line[::-1], atol=1e-12):
                ring = ring[::-1]  # from B_k to A_k
            if not (len(got) == len(line) and np.allclose(got, line[ring], atol=1e-12)):
                problems.append(f"edge {e} does not run over handle {k} along the line of its crossing")
                continue
            up = t.normals(ring, t.angle[j] + t.s[ring] * t.twist[j])  # checked in _tube_problems
            rims = got[[0, -1]] + up[[0, -1]]
            up[[0, -1]] = rims / np.linalg.norm(rims, axis=1, keepdims=True)
            normals[lo - 1:hi + 1] = up
        if emb.normals[e].shape != curve.shape or not np.allclose(emb.normals[e], normals, atol=1e-12):
            problems.append(f"the normals along edge {e} are not those of the surface")

    # On the sphere, the curves keep out of the polygons of the reference surface on the holes, and do not cross
    center = ref.centers
    corner = ref.points[np.unique(ref.origin[ref.boundary])]
    points = np.concatenate(on_sphere)
    for h in range(2 * g):
        on = np.abs(np.arccos(np.clip(corner @ center[h], -1, 1)) - ref.radius) < 1e-12
        ring = _ring_on_hole(ref, h, corner[on])
        near = points[np.arccos(np.clip(points @ center[h], -1, 1)) < ref.radius]
        if (near @ np.cross(ring, np.roll(ring, -1, axis=0)).T > 1e-12).all(axis=1).any():
            problems.append(f"a curve runs into hole {h}")
    crossings = _crossings_on_the_sphere(emb.curves)
    if crossings:
        problems.append(f"{len(crossings)} pairs of pieces of the curves cross on the sphere (curve, piece): "
                        f"{crossings[:3]}")

    # The rotation system: around every site, the curves leave in the order of its neighbours, counterclockwise as seen
    # from outside, as their first pieces show
    away = np.empty((n, p, 3))
    for c, row in enumerate(lattice.sides):
        for k, e in enumerate(row):
            curve = emb.curves[e]
            away[c, k] = curve[1] - curve[0] if emb.edges[e, 0] == c else curve[-2] - curve[-1]
    site = emb.sites
    first = away[:, 0] / np.linalg.norm(away[:, 0], axis=1, keepdims=True)
    turn = np.arctan2(np.einsum("ckj,cj->ck", away, np.cross(site, first)), np.einsum("ckj,cj->ck", away, first))
    turn = turn % (2 * np.pi)
    turn[:, 0] = 0
    wrong = np.count_nonzero((np.diff(turn, axis=1) <= 0).any(axis=1))
    if wrong:
        problems.append(f"the curves leave {wrong} of the {n} sites in the wrong order")

    # The surface: the reference surface (its triangles split, flat) and then the tubes, triangles outwards, every tube
    # closing its holes.  A triangle of a tube joins two rings, one of them out of the sphere.
    v, tri = emb.vertices, emb.triangles
    on_sphere = (np.linalg.norm(v[tri], axis=2) <= 1 + 1e-12).all(axis=1)
    n_sphere = np.count_nonzero(on_sphere)
    if len(emb.site) != len(tri) or not np.array_equal(v[:len(ref.points)], ref.points) or not on_sphere[
            :n_sphere].all() or not np.isclose(_flat_area(v, tri[:n_sphere]),
                                               _flat_area(ref.points, ref.origin[ref.triangles]), rtol=1e-12):
        problems.append("the surface does not start with the reference surface")
    a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    outward = np.cross(b - a, c - a)
    axes = np.concatenate([t.axis for t in emb.tubes])
    centroid = (a + b + c)[n_sphere:] / 3
    if not ((outward[:n_sphere] * a[:n_sphere]).sum(axis=1) > 0).all() or not (
            (outward[n_sphere:] * (centroid - axes[cKDTree(axes).query(centroid)[1]])).sum(axis=1) > 0).all():
        problems.append("the triangles of the surface do not all face outwards")
    if emb.site.min() < 0 or emb.site.max() >= n:
        problems.append("the triangles are not in the tiles of the sites")
    edges = np.sort(np.stack([tri, np.roll(tri, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    gaps = np.count_nonzero(count == 1)  # edges with one triangle: where a tube meets the reference surface
    around_holes = sum(np.count_nonzero(np.abs(np.arccos(np.clip(ref.points @ center[h], -1, 1)) - ref.radius)
                                        < 1e-9) for h in range(2 * g))
    if gaps < 2 * around_holes:
        problems.append("the tubes do not end on the rims of the holes")
    return problems


EMBEDDINGS = ["square torus 4x4", "hexagonal torus {6,3}", "R2.1", "R3.1*", "R3.1", "R4.2", "R4.6"]


@pytest.mark.parametrize("name", EMBEDDINGS)
def test_embed(name):
    emb = _embedding(name)
    assert emb.genus == LATTICES[name][1] and emb.part is _sphere_part(name)
    assert _embedding_problems(emb, _lattice(name)) == []
    assert set(emb.site.tolist()) == set(range(len(_lattice(name).nbrs)))  # every tile shows


def test_embed_of_a_relaxed_chain(monkeypatch):
    """In a relaxed chain of R5.1, the spine leaves a meridian elsewhere than at the twin of its arrival, so a handle
    twists, and the curves wind around its tube without crossing.

    Whether R5.1 needs a relaxed chain depends on numpy and scipy: it does with numpy 2.5 and scipy 1.18, but not with
    numpy 2.2 and scipy 1.15.  An empty window leaves no room for a strict chain, so the chain is relaxed with
    either."""
    monkeypatch.setattr(surface, "_WINDOW", (2.0, 2.0))
    lattice = graph.map_graph(_menu_item("R5.1"))
    part = surface.sphere_part(surface.net(lattice))
    emb = surface.embed(part)
    assert part.net.chain.level > 0 and max(np.abs(t.twist).max() for t in emb.tubes) > 1
    assert _net_problems(part.net) == [] and _sphere_problems(part, lattice) == []
    assert _embedding_problems(emb, lattice) == []


@pytest.mark.parametrize("name, rows", [("R3.1*", 2), ("R4.2", 3)])
def test_embed_in_rows(name, rows):
    """The pairs of holes along a spiral: every tube arches in the plane of its pair, apart from the others."""
    lattice = _lattice(name)
    part = surface.sphere_part(_net(name), rows=rows)
    emb = surface.embed(part)
    assert not np.allclose(part.reference.centers[:, 2], 0)
    assert _sphere_problems(part, lattice) == [] and _embedding_problems(emb, lattice) == []


def test_flare():
    """A flared tube narrows from the radius of its holes to radius along its arch, and leaves the sphere tangentially
    (see _tube_problems); without a flare, it keeps the radius of the holes, and its normals point straight away from
    the axis."""
    part = _sphere_part("R2.1")
    hole = np.sin(part.reference.radius)
    for flare in (0.0, 0.3, 0.6):
        emb = surface.embed(part, flare=flare)
        assert _embedding_problems(emb, _lattice("R2.1")) == []
        for tube in emb.tubes:
            assert np.isclose(tube.radius, (1 - flare) * hole) and np.isclose(tube.radii.min(), tube.radius)
            if not flare:
                ring, phi = np.arange(len(tube.s))[:, None], np.linspace(0, 6, 7)[None]
                np.testing.assert_allclose(tube.radii, hole)
                np.testing.assert_allclose(tube.normals(ring, phi), (tube.points(ring, phi) - tube.axis[ring]) / hole,
                                           atol=1e-12)
    for flare in (-0.1, 1, "0.3"):
        with pytest.raises(ValueError, match="flare must be a number from 0 to below 1"):
            surface.embed(part, flare=flare)


def test_embed_of_a_lattice_and_of_a_pbc_graph():
    a, b = surface.embed(_lattice("R2.1")), surface.embed(HyperbolicPBCGraph(3, 8, "R2.1"))
    c = _embedding("R2.1")
    edges = HyperbolicPBCGraph(3, 8, "R2.1").get_edges()  # the edges of the embedding are those of the lattice
    for x, y, z in [(a.sites, b.sites, c.sites), (a.vertices, b.vertices, c.vertices), (a.site, b.site, c.site),
                    (a.edges, b.edges, edges),
                    (np.concatenate(a.curves), np.concatenate(b.curves), np.concatenate(c.curves))]:
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(x, z)
    coarse = surface.embed(_net("R2.1"), samples=2, rings=2, around=3, flare=0)  # too coarse for the checks of a flare
    assert _embedding_problems(coarse, _lattice("R2.1")) == []


def _in_plane(points, corners):
    """Coordinates (u, v) of points (..., 3) in the planes of triangles (3, 3), with p ~ a + u (b - a) + v (c - a)."""
    e1, e2, d = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], points - corners[:, None, 0]
    g11, g12, g22 = (np.einsum("td,td->t", x, y)[:, None] for x, y in ((e1, e1), (e1, e2), (e2, e2)))
    r1, r2 = np.einsum("tsd,td->ts", d, e1), np.einsum("tsd,td->ts", d, e2)
    det = g11 * g22 - g12 ** 2
    return (g22 * r1 - g12 * r2) / det, (g11 * r2 - g12 * r1) / det


def test_sharp_tiles():
    """The triangles of the sphere lie in the triangles of the reference surface and fill them, and splitting them
    where the edge of a tile crosses gives each its tile more and more accurately: the area that is drawn in the wrong
    tile (as random points in the triangles show) about halves with every split."""
    part = _sphere_part("R3.1*")
    ref, net = part.reference, part.net
    points, tri, site, parent = surface._sharp_tiles(part, 0)
    assert np.array_equal(points, ref.points) and np.array_equal(tri, ref.origin[ref.triangles])
    assert np.array_equal(parent, np.arange(len(tri)))
    rng = np.random.default_rng(7)
    wrong = []
    for splits in (0, 1, 3):
        points, tri, site, parent = surface._sharp_tiles(part, splits)
        assert len(tri) == len(site) == len(parent) and np.array_equal(points[:len(ref.points)], ref.points)
        corners = points[ref.origin[ref.triangles[parent]]]
        u, v = _in_plane(points[tri], corners)
        assert min(u.min(), v.min(), (1 - u - v).min()) > -1e-12
        assert np.allclose(corners[:, None, 0] + u[..., None] * (corners[:, None, 1] - corners[:, None, 0])
                           + v[..., None] * (corners[:, None, 2] - corners[:, None, 0]), points[tri], atol=1e-14)
        area = _flat_area(points, tri, total=False)
        np.testing.assert_allclose(np.bincount(parent, weights=area, minlength=len(ref.triangles)),
                                   _flat_area(ref.points, ref.origin[ref.triangles], total=False), rtol=1e-9)
        # random points in every triangle, through the parent's coordinates into the disk, where the net has the tiles
        weights = rng.dirichlet(np.ones(3), size=(len(tri), 6))
        u, v = _in_plane(np.einsum("tsk,tkd->tsd", weights, points[tri]), corners)
        xy = ref.xy[ref.triangles[parent]]
        disk = xy[:, None, 0] + u[..., None] * (xy[:, None, 1] - xy[:, None, 0]) + v[..., None] * (
            xy[:, None, 2] - xy[:, None, 0])
        found, _ = surface._locate(part.xy, net.triangles, disk.reshape(-1, 2))
        true = net.mesh.site[found].reshape(len(tri), 6)
        wrong.append(((true != site[:, None]).mean(axis=1) * area).sum() / area.sum())
    assert 0.03 < wrong[0] and wrong[1] < 0.6 * wrong[0] and wrong[2] < 0.15 * wrong[0]


def test_embed_rejects():
    with pytest.raises(ValueError, match="simple lattices only, but in this one two sites share more than one edge"):
        surface.embed(_lattice("R2.3"))
    with pytest.raises(ValueError, match="simple lattices only, but in this one an edge joins a site to itself"):
        surface.embed(_lattice("R2.6"))
    with pytest.raises(ValueError, match="genus >= 1; this one is a sphere"):
        surface.embed(_lattice("cube {4,3}"))
    part = _sphere_part("R2.1")
    for keyword, value, message in [("samples", 1, "samples must be an integer >= 2"),
                                    ("rings", 1, "rings must be an integer >= 2"),
                                    ("around", 2, "around must be an integer >= 3"),
                                    ("tile_splits", -1, "tile_splits must be an integer >= 0"),
                                    ("height", 0, "height must be a number > 0"),
                                    ("height", "1", "height must be a number > 0")]:
        with pytest.raises(ValueError, match=message):
            surface.embed(part, **{keyword: value})
    with pytest.raises(ValueError, match="the tube of handle 0 .*; choose another height"):
        surface.embed(part, height=0.01)  # its middle stays inside the sphere


def test_least_twist():
    a = np.array([0.0, 1, 2, 3, 4, 5])
    np.testing.assert_allclose(surface._least_twist(a, a), 0, atol=1e-15)
    np.testing.assert_allclose(surface._least_twist(a, a + 0.3), 0.3)
    np.testing.assert_allclose(surface._least_twist(a, a + 2 * np.pi - 0.3), -0.3)  # back, not almost once around
    bend = np.array([0.1, -0.2, 0.0, 0.3, 0.1, 0.0])
    np.testing.assert_allclose(surface._least_twist(a, a + bend + 4 * np.pi), bend, atol=1e-12)
    # across 0: the order around the circle is kept, though the angles on either side of 0 change places
    np.testing.assert_allclose(surface._least_twist(np.array([0.1, 3, 6]), np.array([6.2, 2.9, 5.9])),
                               [6.1 - 2 * np.pi, -0.1, -0.1], atol=1e-12)
    with pytest.raises(RuntimeError, match="reflection"):
        surface._least_twist(a, -a)
    with pytest.raises(RuntimeError, match="reflection"):
        surface._least_twist(a, np.array([0.0, 0, 2, 3, 4, 5]))


def test_segment_images_are_exact():
    """The points along a segment cut it into pieces that each lie in one triangle of the reference surface, so their
    images are arcs of great circles; and every point is the image of its place on the segment."""
    part = _sphere_part("R3.1*")
    rng = np.random.default_rng(3)
    corners = part.xy[part.net.triangles[rng.integers(len(part.net.triangles), size=(40, 2))]]
    ends = (corners * rng.dirichlet(np.ones(3), size=(40, 2))[..., None]).sum(axis=2)  # two points inside the net
    start, stop = ends[:, 0], ends[:, 1]
    points, t, starts = surface._segment_images(part, start, stop, samples=3)
    seg = np.repeat(np.arange(40), np.diff(np.append(starts, len(points))))
    assert (np.diff(t)[seg[1:] == seg[:-1]] > 0).all() and ((t > 0) & (t < 1)).all()
    assert np.allclose(points, surface._to_sphere(part.reference, start[seg] + t[:, None] * (stop - start)[seg]),
                       atol=1e-12)
    assert np.bincount(seg, minlength=40).min() >= 2  # the two evenly spaced points at least
    ref = part.reference
    knots = [np.concatenate([[0.0], t[seg == k], [1.0]]) for k in range(40)]
    for k, knot in enumerate(knots):
        a = start[k] + knot[:-1, None] * (stop[k] - start[k])
        b = start[k] + knot[1:, None] * (stop[k] - start[k])
        found, _ = surface._locate(ref.xy, ref.triangles, (a + b) / 2)
        corners = ref.xy[ref.triangles[found]]
        assert surface._barycentric(a, corners).min() > -1e-9 and surface._barycentric(b, corners).min() > -1e-9


def test_segment_images_through_corners():
    """Segments through corners of the reference surface get one point at the corner, not a cluster of them."""
    part = _sphere_part("R3.1*")
    ref = part.reference
    inner = np.setdiff1d(np.arange(len(ref.xy)), ref.boundary)
    rng = np.random.default_rng(5)
    corner = ref.xy[rng.choice(inner, 30, replace=False)]
    turn = rng.uniform(0, 2 * np.pi, 30)
    step = 1e-3 * np.stack([np.cos(turn), np.sin(turn)], axis=1)
    points, t, starts = surface._segment_images(part, corner - step, corner + step, samples=3)
    seg = np.repeat(np.arange(30), np.diff(np.append(starts, len(points))))
    assert (np.diff(t)[seg[1:] == seg[:-1]] > 1e-12).all()
    at_corner = surface._to_sphere(ref, corner)
    assert all(np.linalg.norm(points[seg == k] - at_corner[k], axis=1).min() < 1e-9 for k in range(30))


def test_embedding_checks_notice_problems():
    emb = _embedding("R2.1")
    lattice = _lattice("R2.1")
    a, b, c, d = (np.array([[0.0, -0.1, 1]]), np.array([[0.0, 0.1, 1]]), np.array([[-0.1, 0, 1]]),
                  np.array([[0.1, 0, 1]]))
    a, b, c, d = (x / np.linalg.norm(x) for x in (a, b, c, d))
    assert _arcs_cross(a, b, c, d).tolist() == [True] and _arcs_cross(a, c, b, d).tolist() == [False]
    assert _arcs_cross(a, (a + b) / 2, (a + b) / 2, b).tolist() == [False]  # on the same great circle
    mirror = np.array([1.0, 1, -1])
    flipped = emb._replace(sites=emb.sites * mirror, curves=[curve * mirror for curve in emb.curves])
    assert "the curves leave 16 of the 16 sites in the wrong order" in _embedding_problems(flipped, lattice)
    crossed = emb._replace(curves=emb.curves[:-1] + [np.concatenate([emb.curves[-1][:1], emb.curves[0][3:-3][::7],
                                                                     emb.curves[-1][-1:]])])
    assert any("cross on the sphere" in problem for problem in _embedding_problems(crossed, lattice))
    inward = emb._replace(normals=[-up for up in emb.normals])
    assert len(_embedding_problems(inward, lattice)) == len(emb.curves)
    over = next(e for e, curve in enumerate(emb.curves) if (np.abs(np.linalg.norm(curve, axis=1) - 1) > 1e-12).any())
    sphere_only = emb._replace(normals=emb.normals[:over] + [emb.curves[over]] + emb.normals[over + 1:])
    assert _embedding_problems(sphere_only, lattice) == [f"the normals along edge {over} are not those of the surface"]
