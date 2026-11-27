"""Tests of hypertiling.pbc.surface: triangle meshes of the closed surface that a periodic lattice lives on.

The lattices under test are Platonic solids (genus 0, spherical), square, hexagonal and triangular tori (genus 1,
flat) and items of Conder's list (hyperbolic): R2.1, the Klein quartic as R3.1 and its dual R3.1*, R3.5, R4.2 and
the self-dual R4.6.  R2.3 and R2.6 are multigraphs: in R2.3 sites meet the same corner twice, and R2.6 has a single
site and a single corner, so their flag meshes have two edges between the same two vertices.

The meshes are checked against the lattice (counts, corners, the numbering of triangles, edges and polylines), as
closed, consistently oriented surfaces (also with helpers here that know nothing of edge numbers), and for their
intrinsic geometry: the flag triangle has the angles pi/p, pi/2 and pi/q, and the areas of the triangles add up to
that of the surface (Gauss-Bonnet).  The sweep over all simple lattices of genus up to 10 is marked slow.
"""
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import pytest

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
