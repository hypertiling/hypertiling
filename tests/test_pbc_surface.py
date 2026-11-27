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
the polylines, Z2-independent and together non-separating.  The sweeps over all simple lattices of genus up to 10 are
marked slow.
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
        if j % 2 == 1 and j + 2 < len(paths) and v[-1] != paths[j + 2].vertices[0]:
            problems.append(f"the chain does not cross meridian {holes[j + 1, 0]} at one vertex")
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
    assert net.genus == LATTICES[name][1]
    assert _net_problems(net) == []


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


def test_corner_angles_add_up():
    """The angles of a flag triangle are pi/p, pi/2 and pi/q in every geometry."""
    for name in ("cube {4,3}", "square torus 3x3", "R3.1*"):
        mesh = _mesh(name, 0)
        n, p, q, _, _ = _sizes(_lattice(name))
        angles = surface._corner_angles(mesh.curvature, mesh.lengths[mesh.tri_edges])
        np.testing.assert_allclose(np.sort(angles[0]), np.sort([np.pi / p, np.pi / 2, np.pi / q]), atol=1e-9)


def test_plot_net():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hypertiling.graphics.pbc3d import plot_net

    net = _net("R2.1")
    ax = plot_net(net)
    assert len(ax.lines) == len(net.labels) and len(ax.texts) == 4 * net.genus - 2
    n = len(_lattice("R2.1").nbrs)
    plot_net(net, site_values=np.arange(n), labels=False)
    with pytest.raises(ValueError, match="one value for each of the 16 sites"):
        plot_net(net, site_values=np.arange(3))
    plt.close("all")


# Simple lattices of genus <= 10 whose handles do not fit even at refine 4: few, large sites.  R10.16 fits at
# refine 5; the others stop at the same number of handles however fine the mesh, so the greedy order is to blame.
NETS_TOO_COARSE = {"R9.17", "R10.13", "R10.14", "R10.16"}


@pytest.mark.slow
def test_sweep_nets_up_to_genus_10():
    """Every simple lattice of genus <= 10 gets a net (about 10 minutes), except the known ones."""
    items = sorted((m for maps in conder._index().values() for m in maps if m.multiplicity == 1 and m.genus <= 10),
                   key=lambda m: (m.genus, m.sites, m.label))
    problems = []
    for m in items:
        try:
            found = _net_problems(surface.net(graph.map_graph(m)))
            if m.label in NETS_TOO_COARSE:
                found.append("now fits: take it off NETS_TOO_COARSE")
        except surface.MeshTooCoarseError as error:
            found = [] if m.label in NETS_TOO_COARSE else [str(error)]
        problems += [f"{m.label} {{{m.p},{m.q}}}: {problem}" for problem in found]
    assert not problems, "\n".join(problems)
