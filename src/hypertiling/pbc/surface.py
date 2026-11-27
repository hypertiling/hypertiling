"""Triangle meshes of the closed surface that a periodic lattice lives on.

A lattice of :mod:`hypertiling.pbc` (a :class:`.graph.CosetGraph`) lists the neighbours of every site in cyclic
order, all in the same sense, and names the edge on each side of a site.  This is a rotation system: it fixes not
just the graph but how it lies on a closed orientable surface.  The sites are p-gons glued along their sides, and q of
them meet at every vertex of the lattice.  These vertices are called corners here, to keep them apart from the
vertices of the meshes.

:func:`flag_mesh` triangulates the surface by the flags of the lattice.  Each side of a site is cut into two
triangles, with corners at the centre of the site, at the midpoint of the edge on that side, and at one of the two
corners at the ends of that edge.  There are 2np of them for n sites, as many as the lattice has symmetries.
:func:`refine` cuts every triangle into four, through the midpoints of its edges.

Every flag triangle is a copy of the triangle with the angles pi/p at the site, pi/2 at the midpoint and pi/q at the
corner, in the hyperbolic plane, or in the Euclidean plane or on the sphere for the flat and spherical types.  A mesh
keeps the corners of each of its triangles in such a copy.  These give the intrinsic lengths of its edges, also after
refining.
"""

import operator
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import graph

SITE, MIDPOINT, CORNER, SUBDIVISION = 0, 1, 2, 3  # the kinds of mesh vertices, see SurfaceMesh.kind


class SurfaceMesh(NamedTuple):
    """A closed, consistently oriented triangle mesh of the surface of a lattice, made by :func:`flag_mesh`.

    A lattice with n sites, E = np/2 edges and V corners gives mesh vertices of three kinds: site c is vertex c,
    the midpoint of lattice edge e is vertex n + e, and corner v is vertex n + E + v.  :func:`refine` adds one more
    vertex on every mesh edge and keeps the numbers of the vertices that are already there.

    Edges are numbered, not given by their ends: in a flag mesh, two edges can join the same two vertices, where
    a site meets the same corner twice.  After one :func:`refine`, no two edges or triangles have the same vertices.

    Attributes
    ----------
    triangles : ndarray of int64, shape (T, 3)
        The corners of every triangle, all of them in the same sense around the triangle.
    tri_edges : ndarray of int64, shape (T, 3)
        ``tri_edges[t, i]`` is the edge from ``triangles[t, i]`` to ``triangles[t, (i + 1) % 3]``.
    edges : ndarray of int64, shape (K, 2)
        The ends of every edge.  Every edge borders two triangles, which run along it in opposite directions.
    lengths : ndarray of float64, shape (K,)
        Intrinsic length of every edge.  On the hyperbolic plane and the sphere, the curvature is -1 and 1; on the
        Euclidean plane, the edges of the lattice have length 1.
    site : ndarray of int64, shape (T,)
        The site whose p-gon each triangle lies in.
    kind : ndarray of int8, shape (N,)
        What every vertex is: SITE, MIDPOINT (of a lattice edge), CORNER (where q sites meet) or SUBDIVISION
        (added by refine).
    polylines : ndarray of int64, shape (E, m + 1)
        ``polylines[e]`` lists the vertices along lattice edge e, from one site through the midpoint n + e to the
        other: from the site of the first of its two sides (in the order c * p + k of side k of site c) to the
        site of the second.  m = 2 in a flag mesh, and every refine doubles it.
    polyline_edges : ndarray of int64, shape (E, m)
        The edges between consecutive vertices of ``polylines``.
    model : ndarray of float64, shape (T, 3, 3)
        The corners of every triangle in a copy of its flag triangle in a model of the plane: the hyperboloid
        x^2 + y^2 - z^2 = -1 with z > 0 (curvature -1), the plane z = 0 (0) or the unit sphere (1).
    curvature : int
        -1 for a hyperbolic {p,q}, 0 for a flat one and 1 for a spherical one.
    """

    triangles: np.ndarray
    tri_edges: np.ndarray
    edges: np.ndarray
    lengths: np.ndarray
    site: np.ndarray
    kind: np.ndarray
    polylines: np.ndarray
    polyline_edges: np.ndarray
    model: np.ndarray
    curvature: int

    @property
    def euler_characteristic(self):
        """Vertices - edges + triangles."""
        return len(self.kind) - len(self.edges) + len(self.triangles)

    @property
    def genus(self):
        """Genus of the surface, from the Euler characteristic 2 - 2g."""
        return (2 - self.euler_characteristic) // 2


def _flag_triangle(p, q):
    """The curvature of {p,q} and the lengths |cm|, |mv|, |cv| of its flag triangle.

    The flag triangle has the angles pi/p at the site c, pi/2 at the midpoint m and pi/q at the corner v.  On the
    hyperbolic plane, the cosh of |cm|, |mv| and |cv| are cos(pi/q)/sin(pi/p), cos(pi/p)/sin(pi/q) and
    cot(pi/p) cot(pi/q); on the sphere, their cos are.  On the Euclidean plane, the edges of the lattice get length
    1, so that |mv| = 1/2.
    """
    curvature = int(np.sign(4 - (p - 2) * (q - 2)))
    a, b = np.pi / p, np.pi / q
    if curvature == 0:
        return 0, np.array([0.5 / np.tan(a), 0.5, 0.5 / np.sin(a)])
    ratios = np.array([np.cos(b) / np.sin(a), np.cos(a) / np.sin(b), 1 / (np.tan(a) * np.tan(b))])
    return curvature, (np.arccosh(ratios) if curvature < 0 else np.arccos(ratios))


def _polar(curvature, r, theta):
    """The point at distance r from the origin in the direction theta, in the model of :attr:`SurfaceMesh.model`."""
    x, y = np.cos(theta), np.sin(theta)
    if curvature < 0:
        return np.array([np.sinh(r) * x, np.sinh(r) * y, np.cosh(r)])
    if curvature > 0:
        return np.array([np.sin(r) * x, np.sin(r) * y, np.cos(r)])
    return np.array([r * x, r * y, 0.0])


def _distance(curvature, a, b):
    """Distances between the points a and b (arrays of shape (..., 3)) of the model, from the chord a - b."""
    d = a - b
    if curvature < 0:  # on the hyperboloid, a - b is spacelike, of Minkowski length 2 sinh(distance / 2)
        chord = np.sqrt(np.maximum(d[..., 0] ** 2 + d[..., 1] ** 2 - d[..., 2] ** 2, 0))
        return 2 * np.arcsinh(chord / 2)
    chord = np.linalg.norm(d, axis=-1)
    return 2 * np.arcsin(np.minimum(chord / 2, 1)) if curvature > 0 else chord


def _midpoint(curvature, a, b):
    """Midpoints of the geodesics from a to b (arrays of shape (..., 3)) in the model."""
    s = a + b
    if curvature < 0:
        return s / np.sqrt(s[..., 2] ** 2 - s[..., 0] ** 2 - s[..., 1] ** 2)[..., None]
    if curvature > 0:
        return s / np.linalg.norm(s, axis=-1, keepdims=True)
    return s / 2


def _edge_lengths(curvature, model, tri_edges, n_edges):
    """The length of every edge, from the corners of the two triangles along it (the mean of the two)."""
    side = _distance(curvature, model, np.roll(model, -1, axis=1))  # side i runs from corner i to corner i + 1
    return np.bincount(tri_edges.ravel(), weights=side.ravel(), minlength=n_edges) / 2


def _corners(other, p):
    """corner[s]: the corner at the end of side s, between sides k and k + 1 of site c for s = c * p + k.

    The corners are numbered in the order of the smallest side that ends at them, as in graph._vertex_cycles.
    other[s] is the other side of the edge on side s.  Crossing that edge into the neighbour and stepping back one
    side there leads to the next side that ends at the same corner, because neighbouring sites list their sides in
    the same sense, so that they run along their common edge in opposite directions.
    """
    step = (other // p) * p + (other % p - 1) % p
    count = len(step)
    walk = csr_matrix((np.ones(count, dtype=np.int8), (np.arange(count), step)), shape=(count, count))
    _, label = connected_components(walk, directed=True, connection="weak")
    first = np.full(label.max() + 1, count)
    np.minimum.at(first, label, np.arange(count))
    rank = np.empty_like(first)
    rank[np.argsort(first)] = np.arange(len(first))
    return rank[label]


def flag_mesh(lattice):
    """The triangle mesh of the surface of a lattice by its flags: two triangles on every side of every site.

    Side k of site c, with the edge e on it, runs from the corner A between sides k - 1 and k to the corner B between
    sides k and k + 1.  It gives the triangles (c, A, n + e) and (c, n + e, B), numbered 2 s and 2 s + 1 for
    s = c * p + k.  Neighbouring sites list their sides in the same sense, so all triangles run around in the
    same sense too.  The edges are numbered by side: s for the edge from c to the midpoint n + e, n p + s for
    the edge from c to B, and 2 n p + 2 e + j for the edge from n + e to the corner at the end of the j-th side
    of e (j = 0 for the side with the smaller number).

    Parameters
    ----------
    lattice : graph.CosetGraph or HyperbolicPBCGraph
        A lattice from :func:`.graph.coset_graph` or :func:`.graph.map_graph`, or a
        :class:`~hypertiling.pbc.HyperbolicPBCGraph`, whose ``lattice`` is used.  It may be a lattice of any
        type {p,q}, flat or spherical too, and it may have multiple edges or a single site.

    Returns
    -------
    SurfaceMesh
        2np triangles, 3np edges and n + E + V vertices, so the Euler characteristic is that of the lattice,
        n - E + V.  The polylines run from site to site through the midpoints of the lattice edges.

    Raises
    ------
    ValueError
        Unless every site has the same number p >= 3 of sides, every edge is on two sides of sites that list each
        other across it, and the same number q >= 3 of sites meet at every corner.

    Examples
    --------
    >>> from hypertiling.pbc import HyperbolicPBCGraph
    >>> mesh = flag_mesh(HyperbolicPBCGraph(7, 3, "R3.1*"))  # the Klein quartic's 24 heptagons
    >>> len(mesh.triangles), mesh.genus
    (336, 3)
    >>> len(refine(mesh, 2).triangles)
    5376
    """
    lattice = getattr(lattice, "lattice", lattice)
    nbrs, sides = lattice.nbrs, lattice.sides
    n = len(nbrs)
    p = len(nbrs[0]) if n else 0
    if (p < 3 or (n * p) % 2 or any(len(row) != p for row in nbrs)
            or len(sides) != n or any(len(row) != p for row in sides)):
        raise ValueError("[hypertiling] Error: flag_mesh needs a lattice whose sites all have the same number "
                         "p >= 3 of sides, with an edge on every side.")
    other = graph._other_sides(sides, p)
    corner = _corners(other, p)
    q = int(np.bincount(np.bincount(corner)).argmax())  # the most common number of sides that end at a corner
    problems = graph._tiling_problems(nbrs, sides, p, q, n * p // 2)
    if not problems and q < 3:
        problems = [f"only {q} sites meet at every vertex"]
    if problems:
        raise ValueError(f"[hypertiling] Error: flag_mesh needs a lattice of {p}-gons with the same number of them "
                         f"at every vertex: {problems[0]}.")

    count, n_edges, n_corners = n * p, n * p // 2, int(corner.max()) + 1
    s = np.arange(count)
    c, k = s // p, s % p
    edge = np.asarray(sides, dtype=np.int64).ravel()  # the edge on side s
    pairs = np.argsort(edge, kind="stable").reshape(-1, 2)  # the two sides of every edge, the smaller one first
    j = (pairs[edge, 0] != s).astype(np.int64)  # whether side s is the second side of its edge
    prev = c * p + (k - 1) % p
    mid = n + edge
    end = n + n_edges + corner  # B, the corner at the end of side s
    start = end[prev]  # A, the corner at its start, where the previous side ends

    triangles = np.empty((2 * count, 3), dtype=np.int64)
    triangles[0::2] = np.stack([c, start, mid], axis=1)
    triangles[1::2] = np.stack([c, mid, end], axis=1)
    tri_edges = np.empty_like(triangles)
    tri_edges[0::2] = np.stack([count + prev, 2 * count + 2 * edge + 1 - j, s], axis=1)
    tri_edges[1::2] = np.stack([s, 2 * count + 2 * edge + j, count + s], axis=1)
    edges = np.concatenate([
        np.stack([c, mid], axis=1),  # from the site to the midpoint of the edge on side s
        np.stack([c, end], axis=1),  # from the site to the corner at the end of side s
        np.stack([n + np.repeat(np.arange(n_edges), 2), end[pairs.ravel()]], axis=1),  # half of a lattice edge
    ])

    # Every side gets the same copy of its two flag triangles: the site at the origin, the midpoint in the direction 0
    # and the corners A and B in the directions -pi/p and pi/p, so that both triangles run counterclockwise.
    curvature, (cm, _, cv) = _flag_triangle(p, q)
    at_c, at_m = _polar(curvature, 0.0, 0.0), _polar(curvature, cm, 0.0)
    at_a, at_b = _polar(curvature, cv, -np.pi / p), _polar(curvature, cv, np.pi / p)
    model = np.empty((2 * count, 3, 3))
    model[0::2] = [at_c, at_a, at_m]
    model[1::2] = [at_c, at_m, at_b]

    return SurfaceMesh(
        triangles=triangles,
        tri_edges=tri_edges,
        edges=edges,
        lengths=_edge_lengths(curvature, model, tri_edges, len(edges)),
        site=np.repeat(np.arange(n, dtype=np.int64), 2 * p),
        kind=np.repeat(np.array([SITE, MIDPOINT, CORNER], dtype=np.int8), [n, n_edges, n_corners]),
        polylines=np.stack([pairs[:, 0] // p, n + np.arange(n_edges), pairs[:, 1] // p], axis=1),
        polyline_edges=pairs.copy(),  # the edge from a site to a midpoint has the number of the side
        model=model,
        curvature=curvature,
    )


def _refine_once(mesh):
    """Cut every triangle into four, see refine."""
    triangles, tri_edges, edges = mesh.triangles, mesh.tri_edges, mesh.edges
    n_vertices, n_edges, n_triangles = len(mesh.kind), len(edges), len(triangles)
    mid = n_vertices + np.arange(n_edges)  # the new vertex on every edge

    def half(e, w):
        """The half of edge e at its end w."""
        return 2 * e + (edges[e, 0] != w)

    a, b, c = triangles.T
    ab, bc, ca = tri_edges.T
    x, y, z = mid[ab], mid[bc], mid[ca]
    inner = 2 * n_edges + 3 * np.arange(n_triangles)  # + 0 cuts off a, + 1 cuts off b, + 2 cuts off c

    def four(*rows):
        return np.stack([np.stack(row, axis=1) for row in rows], axis=1).reshape(-1, 3)

    new_triangles = four([a, x, z], [x, b, y], [z, y, c], [x, y, z])
    new_tri_edges = four([half(ab, a), inner, half(ca, a)],
                         [half(ab, b), half(bc, b), inner + 1],
                         [inner + 2, half(bc, c), half(ca, c)],
                         [inner + 1, inner + 2, inner])
    halves = np.stack([np.stack([edges[:, 0], mid], axis=1), np.stack([mid, edges[:, 1]], axis=1)], axis=1)
    cuts = np.stack([np.stack([x, z], axis=1), np.stack([x, y], axis=1), np.stack([y, z], axis=1)], axis=1)
    new_edges = np.concatenate([halves.reshape(-1, 2), cuts.reshape(-1, 2)])

    pa, pb, pc = mesh.model[:, 0], mesh.model[:, 1], mesh.model[:, 2]
    px, py, pz = (_midpoint(mesh.curvature, u, v) for u, v in ((pa, pb), (pb, pc), (pc, pa)))
    new_model = np.stack([np.stack(corners, axis=1) for corners in
                          ([pa, px, pz], [px, pb, py], [pz, py, pc], [px, py, pz])], axis=1).reshape(-1, 3, 3)

    path, steps = mesh.polylines, mesh.polyline_edges
    polylines = np.empty((len(path), 2 * steps.shape[1] + 1), dtype=np.int64)
    polylines[:, 0::2], polylines[:, 1::2] = path, mid[steps]
    polyline_edges = np.empty((len(path), 2 * steps.shape[1]), dtype=np.int64)
    polyline_edges[:, 0::2], polyline_edges[:, 1::2] = half(steps, path[:, :-1]), half(steps, path[:, 1:])

    return SurfaceMesh(
        triangles=new_triangles,
        tri_edges=new_tri_edges,
        edges=new_edges,
        lengths=_edge_lengths(mesh.curvature, new_model, new_tri_edges, len(new_edges)),
        site=np.repeat(mesh.site, 4),
        kind=np.concatenate([mesh.kind, np.full(n_edges, SUBDIVISION, dtype=np.int8)]),
        polylines=polylines,
        polyline_edges=polyline_edges,
        model=new_model,
        curvature=mesh.curvature,
    )


def refine(mesh, times=1):
    """Cut every triangle into four, through the midpoints of its edges, a number of times.

    Every edge gets a new vertex at its midpoint; the vertex on edge k is N + k, where N is the number of vertices
    before.  Edge k splits into the edges 2 k, at its end ``edges[k, 0]``, and 2 k + 1, at ``edges[k, 1]``.
    Triangle t splits into 4 t + i, the triangle at its corner i = 0, 1, 2, which keeps that corner as its corner i,
    and 4 t + 3 in the middle, whose corner i lies on edge i of t.  The three new edges inside t are 2 K + 3 t + i,
    which cut off corner i, where K is the number of edges before.
    So every triangle stays in its site, and the polylines run through the new vertices on their edges.

    The midpoints and the intrinsic lengths are those of the geodesics in :attr:`SurfaceMesh.model`.  After one
    refine, no two edges join the same two vertices and no two triangles have the same three vertices.

    Parameters
    ----------
    mesh : SurfaceMesh
        From :func:`flag_mesh`, or refined already.
    times : int, default 1
        How many times to refine; 0 returns the mesh as it is.

    Returns
    -------
    SurfaceMesh
        With 4^times as many triangles.
    """
    try:
        if isinstance(times, (bool, np.bool_)):
            raise TypeError
        times = operator.index(times)
    except TypeError:
        raise ValueError("[hypertiling] Error: times must be an integer >= 0.") from None
    if times < 0:
        raise ValueError("[hypertiling] Error: times must be an integer >= 0.")
    for _ in range(times):
        mesh = _refine_once(mesh)
    return mesh


def _mesh_problems(mesh, simplicial=True):
    """What keeps a mesh from being a closed, consistently oriented surface (and a simplicial one).

    Every edge must join two different vertices and border two triangles that run along it in opposite directions,
    and the triangles around every vertex must form a single cycle, so that the vertex has a disk around it.  With
    simplicial, no two edges may join the same two vertices, and no two triangles have the same three.

    Returns a list with the first problem found, or an empty list.
    """
    triangles, tri_edges, edges = mesh.triangles, mesh.tri_edges, mesh.edges
    n_vertices, n_edges = len(mesh.kind), len(edges)
    if triangles.min() < 0 or triangles.max() >= n_vertices or tri_edges.min() < 0 or tri_edges.max() >= n_edges:
        return ["a triangle has a corner or an edge that the mesh does not have"]
    if (edges[:, 0] == edges[:, 1]).any():
        return ["an edge is a loop"]
    start, stop, e = triangles.ravel(), np.roll(triangles, -1, axis=1).ravel(), tri_edges.ravel()
    forward = (edges[e, 0] == start) & (edges[e, 1] == stop)
    backward = (edges[e, 0] == stop) & (edges[e, 1] == start)
    if not (forward | backward).all():
        return ["a side of a triangle does not run along its edge"]
    if ((np.bincount(e[forward], minlength=n_edges) != 1).any()
            or (np.bincount(e[backward], minlength=n_edges) != 1).any()):
        return ["an edge does not border two triangles that run along it in opposite directions"]

    # The corner (t, i) of a triangle is followed by the corner at the same vertex in the triangle across the edge
    # from that vertex to the next corner of t.  The other triangle runs along this edge backwards, as its side i',
    # which ends at the vertex: its corner (i' + 1) % 3.
    side = np.arange(len(e))
    forward_side, backward_side = np.empty(n_edges, dtype=np.int64), np.empty(n_edges, dtype=np.int64)
    forward_side[e[forward]], backward_side[e[backward]] = side[forward], side[backward]
    across = np.where(forward, backward_side[e], forward_side[e])
    after = 3 * (across // 3) + (across % 3 + 1) % 3
    walk = csr_matrix((np.ones(len(side), dtype=np.int8), (side, after)), shape=(len(side), len(side)))
    n_cycles, cycle = connected_components(walk, directed=True, connection="weak")
    vertex = np.empty(n_cycles, dtype=np.int64)
    vertex[cycle] = start  # the vertex that each cycle of corners goes around
    cycles = np.bincount(vertex, minlength=n_vertices)
    if (cycles == 0).any():
        return [f"{np.count_nonzero(cycles == 0)} of the {n_vertices} vertices are not a corner of any triangle"]
    if (cycles > 1).any():
        return [f"the triangles around {np.count_nonzero(cycles > 1)} of the {n_vertices} vertices do not form a "
                f"single cycle, so the surface is pinched there"]

    if simplicial:
        if len(np.unique(np.sort(edges, axis=1), axis=0)) < n_edges:
            return ["two edges join the same two vertices"]
        if len(np.unique(np.sort(triangles, axis=1), axis=0)) < len(triangles):
            return ["two triangles have the same three vertices"]
    return []
