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

:func:`tree_cotree` splits the edges of a mesh into a spanning tree of the vertices, the edges that a spanning tree of
the triangles crosses, and 2g edges left over (Eppstein 2003).  These give the Z2 homology class of every closed walk
along the edges, :func:`homology_class`.  :func:`meridians` then finds g disjoint simple closed curves along the edges
whose classes are independent.  Cutting the surface open along them leaves a sphere with 2g holes, the first step
towards drawing the lattice on a sphere with g handles.
"""

import operator
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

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
    for _ in range(_at_least(times, 0, "times")):
        mesh = _refine_once(mesh)
    return mesh


def _at_least(value, least, name):
    """value as an int, unless it is not an integer >= least (a bool is not), which raises a ValueError."""
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        value = operator.index(value)
    except TypeError:
        value = None
    if value is None or value < least:
        raise ValueError(f"[hypertiling] Error: {name} must be an integer >= {least}.")
    return value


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


# --- turning around the vertices ---------------------------------------------------------------------------------


class _Rotation(NamedTuple):
    """The sides of the triangles of a closed, oriented mesh along its edges and around its vertices, see _rotation."""

    forward: np.ndarray
    backward: np.ndarray
    ccw: np.ndarray


def _rotation(mesh):
    """The sides of the triangles along every edge and around every vertex of a closed, oriented mesh.

    Side s = 3 t + i of triangle t runs from ``triangles[t, i]`` to ``triangles[t, (i + 1) % 3]`` along
    ``tri_edges[t, i]``.  forward[k] and backward[k] are the sides along edge k from ``edges[k, 0]`` to ``edges[k, 1]``
    and back.  ccw[s] is the next side counterclockwise around the vertex that side s leaves.  Turning from s through
    its triangle s // 3 leads to the other edge of the triangle at that vertex, and ccw[s] leaves the vertex along that
    edge in the triangle across it.  So triangle s // 3 lies between the sides s and ccw[s].
    """
    edge = mesh.tri_edges.ravel()
    side = np.arange(len(edge))
    is_forward = mesh.edges[edge, 0] == mesh.triangles.ravel()
    forward = np.empty(len(mesh.edges), dtype=np.int64)
    backward = np.empty(len(mesh.edges), dtype=np.int64)
    forward[edge[is_forward]] = side[is_forward]
    backward[edge[~is_forward]] = side[~is_forward]
    across = np.where(is_forward, backward[edge], forward[edge])  # the side along the same edge in the other triangle
    return _Rotation(forward, backward, across[side - side % 3 + (side + 2) % 3])


def _leaving(mesh, rotation, edge, vertex):
    """The side along an edge that leaves one of its two ends."""
    return rotation.forward[edge] if mesh.edges[edge, 0] == vertex else rotation.backward[edge]


def _left_turn(mesh, rotation, vertex, came_by, leaves_by):
    """The sides that leave a vertex on the left of a walk that comes in along one edge and leaves along another.

    These are the sides strictly between the two edges, counterclockwise from the edge the walk leaves by.  Where the
    walk turns back along the edge it came by, they are all the other sides at the vertex.  Their triangles, and the
    triangle of the side the walk leaves by, are the triangles on the left of the walk at the vertex.
    """
    back = _leaving(mesh, rotation, came_by, vertex)
    sides, s = [], rotation.ccw[_leaving(mesh, rotation, leaves_by, vertex)]
    while s != back:
        sides.append(s)
        s = rotation.ccw[s]
    return sides


# --- trees -------------------------------------------------------------------------------------------------------


def _bfs_tree(n_nodes, ends, usable, root=0):
    """A breadth-first tree in a graph whose edge k joins the nodes ``ends[k, 0]`` and ``ends[k, 1]``.

    The tree uses only the edges where usable is True; several of them may join the same two nodes.  Returns parent,
    the edge from every node to its parent (-1 at the root and at the nodes it does not reach), and depth, the number
    of edges from every node up to the root (-1 at the nodes it does not reach).  A node joins the tree from the
    node with the smallest number in the layer above, along the edge with the smallest number, so the tree is the
    same on every run.
    """
    keep = np.flatnonzero(usable)
    node = np.concatenate([ends[keep, 0], ends[keep, 1]])
    other = np.concatenate([ends[keep, 1], ends[keep, 0]])
    edge = np.concatenate([keep, keep])
    order = np.lexsort((edge, node))
    node, other, edge = node[order], other[order], edge[order]
    first = np.searchsorted(node, np.arange(n_nodes + 1))  # the edges at node x are first[x]:first[x + 1]
    parent = np.full(n_nodes, -1, dtype=np.int64)
    depth = np.full(n_nodes, -1, dtype=np.int64)
    depth[root] = 0
    layer, level = np.array([root]), 0
    while len(layer):
        level += 1
        start, count = first[layer], first[layer + 1] - first[layer]
        at = np.repeat(start - np.cumsum(count) + count, count) + np.arange(count.sum())
        new = depth[other[at]] < 0
        reached, index = np.unique(other[at][new], return_index=True)
        parent[reached] = edge[at][new][index]
        depth[reached] = level
        layer = reached
    return parent, depth


def _tree_path(ends, parent, key, a, b):
    """The path from node a to node b in a tree, as the list of its nodes and the list of the edges between them.

    parent[x] is the edge from node x to its parent, and key grows strictly from every node to its children, as the
    depth or the distance from the root does.
    """
    ups, bys = ([a], [b]), ([], [])  # the nodes and edges climbed from a and from b
    while ups[0][-1] != ups[1][-1]:
        side = 0 if key[ups[0][-1]] >= key[ups[1][-1]] else 1  # the node with the larger key cannot be where they meet
        x = ups[side][-1]
        e = parent[x]
        if e < 0:
            raise RuntimeError("[hypertiling] Error: internal error: the two nodes are not in the same tree.")
        bys[side].append(e)
        ups[side].append(ends[e, 0] + ends[e, 1] - x)
    return ups[0] + ups[1][-2::-1], bys[0] + bys[1][::-1]


def _tree_cycle(ends, parent, key, edge):
    """The cycle that an edge outside a tree closes in it, as its nodes and its edges.

    The cycle runs from u = ``ends[edge, 0]`` along the edge to v and then through the tree back to u.  Its edge k
    joins its nodes k and k + 1 (the last one the last node and u), and the nodes are all different.
    """
    u, v = ends[edge]
    nodes, edges = _tree_path(ends, parent, key, v, u)
    return np.array([u] + nodes[:-1], dtype=np.int64), np.array([edge] + edges, dtype=np.int64)


# --- homology ----------------------------------------------------------------------------------------------------


def gf2_rank(rows):
    """Rank over GF(2) of a list of vectors.

    Parameters
    ----------
    rows : iterable of int, or array_like of shape (m, k)
        The vectors: Python ints, whose bit j is entry j, or the rows of a 2D array, whose entries count mod 2.

    Returns
    -------
    int

    Examples
    --------
    >>> gf2_rank([0b011, 0b110, 0b101])  # the third is the sum of the first two
    2
    >>> gf2_rank([[1, 0, 1], [0, 1, 1], [1, 1, 2]])
    2
    """
    if np.ndim(rows) == 2:
        bits = np.asarray(rows) % 2 == 1
        rows = [int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little") for row in bits]
    pivots, rank = {}, 0
    for r in rows:
        r = int(r)
        while r:
            top = r.bit_length() - 1
            if top not in pivots:
                pivots[top], rank = r, rank + 1
                break
            r ^= pivots[top]
    return rank


class TreeCotree(NamedTuple):
    """A tree-cotree decomposition of the edges of a closed mesh, made by :func:`tree_cotree`.

    Attributes
    ----------
    tree : ndarray of int64, shape (N,)
        ``tree[v]`` is the edge from vertex v to its parent in the tree, a spanning tree of the vertices; -1 at its
        root, vertex 0.
    cotree : ndarray of int64, shape (T,)
        ``cotree[t]`` is the edge across which triangle t borders its parent in the cotree, a spanning tree of the
        triangles that crosses no edge of the tree; -1 at its root, triangle 0.
    leftover : ndarray of int64, shape (2g,)
        The edges that neither the tree has nor the cotree crosses, in increasing order.
    mask : ndarray of bool, shape (K, 2g)
        ``mask[e, j]`` tells whether the loop δ_j crosses edge e.  δ_j crosses the leftover edge ``leftover[j]`` and
        returns through the cotree, from the triangle on one side of the edge to the triangle on the other.
    """

    tree: np.ndarray
    cotree: np.ndarray
    leftover: np.ndarray
    mask: np.ndarray


def tree_cotree(mesh):
    """Split the edges of a closed mesh into a tree, a cotree and 2g edges left over (Eppstein 2003).

    The tree is a breadth-first spanning tree of the vertices, from vertex 0.  The cotree is a breadth-first spanning
    tree of the triangles, from triangle 0, in which neighbouring triangles are joined across every edge that is not
    in the tree.  The 2g edges in neither, ℓ_j = ``leftover[j]``, give two bases of the Z2 homology of the surface:

    * the fundamental cycle c_j runs along ℓ_j and back through the tree;
    * the loop δ_j crosses ℓ_j and returns through the cotree.

    The tree has no edge that a loop δ_j crosses, so c_i crosses δ_j only at ℓ_i, and only for i = j.  Hence the class
    of a closed walk along the edges is the sum of the c_j for which it crosses δ_j an odd number of times.
    ``mask`` records which edges every δ_j crosses, and :func:`homology_class` counts the crossings.

    Parameters
    ----------
    mesh : SurfaceMesh
        A closed, connected mesh, from :func:`flag_mesh` or :func:`refine`; it need not be simplicial.

    Returns
    -------
    TreeCotree

    Raises
    ------
    ValueError
        If the mesh is not a closed, connected, oriented surface.

    Examples
    --------
    >>> from hypertiling.pbc import HyperbolicPBCGraph
    >>> mesh = flag_mesh(HyperbolicPBCGraph(7, 3, "R3.1*"))
    >>> tree_cotree(mesh).leftover.shape  # the genus is 3
    (6,)
    """
    problems = _mesh_problems(mesh, simplicial=False)
    if problems:
        raise ValueError(f"[hypertiling] Error: tree_cotree needs a closed, oriented mesh: {problems[0]}.")
    n_vertices, n_edges, n_triangles = len(mesh.kind), len(mesh.edges), len(mesh.triangles)
    tree, depth = _bfs_tree(n_vertices, mesh.edges, np.ones(n_edges, dtype=bool))
    in_tree = np.zeros(n_edges, dtype=bool)
    in_tree[tree[tree >= 0]] = True
    rotation = _rotation(mesh)
    faces = np.stack([rotation.forward // 3, rotation.backward // 3], axis=1)  # the two triangles along every edge
    cotree, codepth = _bfs_tree(n_triangles, faces, ~in_tree)
    if (depth < 0).any():
        raise ValueError("[hypertiling] Error: tree_cotree needs a connected mesh.")
    in_cotree = np.zeros(n_edges, dtype=bool)
    in_cotree[cotree[cotree >= 0]] = True
    leftover = np.flatnonzero(~in_tree & ~in_cotree)
    if (codepth < 0).any() or len(leftover) != 2 * mesh.genus:  # K - (N - 1) - (T - 1) = 2 - χ
        raise RuntimeError(f"[hypertiling] Error: internal error: {len(leftover)} edges are left over from the tree "
                           f"and the cotree, not 2g = {2 * mesh.genus}.")
    mask = np.zeros((n_edges, len(leftover)), dtype=bool)
    for j, e in enumerate(leftover):
        mask[_tree_path(faces, cotree, codepth, faces[e, 0], faces[e, 1])[1], j] = True
        mask[e, j] = True
    return TreeCotree(tree, cotree, leftover, mask)


def homology_class(homology, edges):
    """The Z2 homology class of a closed walk along the edges of a mesh.

    Parameters
    ----------
    homology : TreeCotree
        From :func:`tree_cotree` of the mesh.
    edges : array_like of int
        The edges of the walk, in any order.  An edge that the walk runs along twice counts twice.

    Returns
    -------
    ndarray of bool, shape (2g,)
        Entry j tells whether the walk crosses the loop δ_j an odd number of times, which makes it its coefficient of
        the fundamental cycle c_j (see :func:`tree_cotree`).  Two closed walks have the same class exactly when they
        are homologous over Z2; a walk that bounds, such as the link of a vertex, has the class zero.
    """
    return np.logical_xor.reduce(homology.mask[np.asarray(edges, dtype=np.int64)], axis=0)


def _root_classes(parent, parent_node, mask):
    """For every node of a forest, the sum of the masks of the edges on its path up to the root of its tree.

    parent[x] is the edge from node x to its parent parent_node[x], or -1 at a root.  The paths are summed by pointer
    jumping: after round r, node x knows the sum up to its ancestor 2^r generations up, or up to its root.
    """
    has = parent >= 0
    up = np.where(has, parent_node, np.arange(len(parent)))
    classes = np.zeros((len(parent), mask.shape[1]), dtype=bool)
    classes[has] = mask[parent[has]]
    while True:
        upper = up[up]
        if (upper == up).all():
            return classes
        classes ^= classes[up]
        up = upper


# --- meridians ---------------------------------------------------------------------------------------------------


class Meridian(NamedTuple):
    """A simple closed curve along the edges of a mesh, made by :func:`meridians`.

    Attributes
    ----------
    vertices : ndarray of int64, shape (m,)
        The vertices along the curve, each once.
    edges : ndarray of int64, shape (m,)
        ``edges[k]`` joins ``vertices[k]`` and ``vertices[(k + 1) % m]``.
    length : float
        The intrinsic length of the curve, the sum of the lengths of its edges.
    homology : ndarray of bool, shape (2g,)
        Its Z2 homology class, :func:`homology_class` of its edges.
    """

    vertices: np.ndarray
    edges: np.ndarray
    length: float
    homology: np.ndarray


class MeshTooCoarseError(ValueError):
    """A mesh is too coarse to find curves that keep apart; :func:`refine` it and try again."""


_TRIES = 32  # how many of the shortest candidates from a root meridians tries until one crosses the polylines


def meridians(mesh, homology=None, *, roots=8, seed=0):
    """g disjoint simple closed curves along the edges of a mesh of genus g, whose Z2 homology classes are independent.

    Disjoint simple closed curves with independent classes do not separate the surface, so cutting it open along
    these g leaves a sphere with 2g holes: they are meridians of the g handles of a sphere with handles.  The curves
    keep off the sites and run along no edge of a polyline.  So they meet the edges of the lattice only at vertices
    inside the polylines, and there they cross them from one side to the other.  They also keep apart: no vertex of
    one is a vertex of another or a neighbour of one.

    The curves are found one after the other, in what the curves before leave free.  Shortest-path trees grow there
    from a few roots, and every edge outside a tree closes a cycle in it.  The cycle is a candidate if its class is not
    in the span of the classes before and it crosses every polyline it meets.  Every tree offers the candidate with the
    shortest loop from the root, out to one end of the edge and back from the other, and the curve is the shortest
    of these.  The roots lie off the polylines, in every piece of the free part that has a cycle: ``roots`` of them in
    the largest piece and one in every other.  In each piece, the first root is drawn at random from seed, and every
    further one is the vertex farthest from the roots before it.

    Parameters
    ----------
    mesh : SurfaceMesh
        A closed, simplicial mesh, for example a flag mesh refined at least once.
    homology : TreeCotree, optional
        :func:`tree_cotree` of the mesh, made here if not given.
    roots : int, default 8
        How many shortest-path trees to search in the largest free piece for every curve: more find shorter curves,
        more slowly.
    seed : int, default 0
        Seeds the choice of the first roots.  The same seed gives the same curves.

    Returns
    -------
    list of Meridian
        The g curves in the order found; none on a sphere.

    Raises
    ------
    ValueError
        If the mesh is not a closed, simplicial surface, if homology does not belong to it, or if roots is not an
        integer >= 1.
    MeshTooCoarseError
        If the search finds fewer than g curves.  A finer mesh, from :func:`refine`, has more room for them.

    Examples
    --------
    >>> from hypertiling.pbc import HyperbolicPBCGraph
    >>> mesh = refine(flag_mesh(HyperbolicPBCGraph(7, 3, "R3.1*")), 2)
    >>> len(meridians(mesh))  # the genus
    3
    """
    problems = _mesh_problems(mesh)
    if problems:
        raise ValueError(f"[hypertiling] Error: meridians needs a closed, simplicial mesh, such as a flag mesh refined "
                         f"once: {problems[0]}.")
    roots = _at_least(roots, 1, "roots")
    genus, n_vertices, n_edges = mesh.genus, len(mesh.kind), len(mesh.edges)
    if homology is None:
        homology = tree_cotree(mesh)
    if homology.mask.shape != (n_edges, 2 * genus):
        raise ValueError("[hypertiling] Error: homology does not belong to this mesh; make it with tree_cotree(mesh).")
    ends, lengths, mask = mesh.edges, mesh.lengths, homology.mask
    rotation, side_edge = _rotation(mesh), mesh.tri_edges.ravel()

    keys = ends.min(axis=1) * n_vertices + ends.max(axis=1)  # the mesh is simplicial: one edge for two vertices
    by_key = np.argsort(keys)
    sorted_keys = keys[by_key]
    on_polyline = np.zeros(n_edges, dtype=bool)
    on_polyline[mesh.polyline_edges] = True
    crossing = np.full((n_vertices, 2), -1, dtype=np.int64)  # the two edges of the polyline through a vertex
    crossing[mesh.polylines[:, 1:-1], 0] = mesh.polyline_edges[:, :-1]
    crossing[mesh.polylines[:, 1:-1], 1] = mesh.polyline_edges[:, 1:]

    def crosses_polylines(vertices, edges):
        """Whether a cycle crosses every polyline it meets: one of its two edges at the vertex lies on the left."""
        for k in np.flatnonzero(crossing[vertices, 0] >= 0):
            x = vertices[k]
            left = side_edge[_left_turn(mesh, rotation, x, edges[k - 1], edges[k])]
            if np.isin(crossing[x], left).sum() != 1:
                return False
        return True

    def shortest_from(root, graph_h, usable, basis):
        """The distances from root, and the shortest candidate (length, vertices, edges) for its tree, or None."""
        dist, pred = dijkstra(graph_h, indices=root, return_predecessors=True)
        child = np.flatnonzero(pred >= 0)
        parent = np.full(n_vertices, -1, dtype=np.int64)
        parent[child] = by_key[np.searchsorted(sorted_keys, np.minimum(child, pred[child]) * n_vertices
                                               + np.maximum(child, pred[child]))]
        classes = _root_classes(parent, pred, mask)
        in_tree = np.zeros(n_edges, dtype=bool)
        in_tree[parent[child]] = True
        candidates = np.flatnonzero(usable & ~in_tree & np.isfinite(dist)[ends].all(axis=1))
        u, v = ends[candidates, 0], ends[candidates, 1]
        cls = classes[u] ^ classes[v] ^ mask[candidates]  # the class of the cycle the edge closes in the tree
        for pivot, vector in basis:
            cls[cls[:, pivot]] ^= vector
        new = cls.any(axis=1)  # not in the span of the classes before
        loop = (dist[u] + dist[v] + lengths[candidates])[new]  # from the root out along u and back along v
        candidates = candidates[new]
        for k in np.argsort(loop, kind="stable")[:_TRIES]:
            vertices, edges = _tree_cycle(ends, parent, dist, candidates[k])
            if crosses_polylines(vertices, edges):
                return dist, (lengths[edges].sum(), vertices, edges)
        return dist, None

    free = mesh.kind != SITE  # the vertices that the next curve may use
    rng = np.random.default_rng(seed)
    basis, curves = [], []  # the classes of the curves so far, reduced to echelon form: (pivot, vector)
    for i in range(genus):
        usable = free[ends].all(axis=1) & ~on_polyline
        a, b, w = ends[usable, 0], ends[usable, 1], lengths[usable]
        graph_h = csr_matrix((np.concatenate([w, w]), (np.concatenate([a, b]), np.concatenate([b, a]))),
                             shape=(n_vertices, n_vertices))
        # The curves so far and their neighbours can cut off small pieces, often single vertices.  Only the pieces
        # with a cycle are searched: the largest from `roots` roots, every other one from one root.  The roots lie off
        # the polylines, so that the cycles through a root do not touch a polyline there.
        n_parts, part = connected_components(graph_h, directed=False)
        size = np.bincount(part, minlength=n_parts)
        with_cycle = np.bincount(part[a], minlength=n_parts) >= size
        pieces = [piece for piece in np.lexsort((np.arange(n_parts), -size)) if with_cycle[piece]]  # largest first
        best = None
        for rank, piece in enumerate(pieces):
            pool = (part == piece) & (crossing[:, 0] < 0)
            if not pool.any():
                pool = part == piece
            root = np.flatnonzero(pool)[rng.integers(np.count_nonzero(pool))]
            nearest = np.full(n_vertices, np.inf)
            for _ in range(roots if rank == 0 else 1):
                dist, found = shortest_from(root, graph_h, usable, basis)
                if found is not None and (best is None or found[0] < best[0]):
                    best = found
                nearest = np.minimum(nearest, dist)
                spread = np.where(pool, nearest, -np.inf)
                root = int(np.argmax(spread))  # the vertex of the pool farthest from the roots so far
                if not spread[root] > 0:  # every vertex of the pool is a root already
                    break
        if best is None:
            raise MeshTooCoarseError(f"[hypertiling] Error: found only {i} of the {genus} meridians that keep apart; "
                                     f"refine the mesh and try again.")
        length, vertices, edges = best
        cls = homology_class(homology, edges)
        curves.append(Meridian(vertices, edges, float(length), cls))
        reduced = cls.copy()
        for pivot, vector in basis:
            if reduced[pivot]:
                reduced ^= vector
        basis.append((int(np.argmax(reduced)), reduced))
        on = np.zeros(n_vertices, dtype=bool)
        on[vertices] = True
        near = on.copy()
        near[ends[on[ends[:, 0]], 1]] = True
        near[ends[on[ends[:, 1]], 0]] = True
        free &= ~near
    return curves
