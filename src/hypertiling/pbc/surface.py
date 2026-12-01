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

:func:`handles` finds such meridians together with a loop across each, :func:`chain` joins the 2g holes by a chain
of paths made of the loops and of a path that runs from handle to handle, and :func:`cut` cuts a mesh open along
edges.  :func:`net` puts it together: it cuts the surface along the meridians and the chain into a disk and maps that
onto the unit disk with :func:`floater`, a net of the surface (drawn by :func:`hypertiling.graphics.pbc3d.plot_net`).

:func:`reference_surface` makes the sphere with 2g round holes that the surface is drawn on, on its equator or along a
spiral in several rows, cut open along a chain through them into a disk with the same segments along its boundary as a
net.  :func:`sphere_part` maps both disks onto the unit disk with the same arcs for the same segments and composes the
two maps: it draws the surface cut along its meridians on the sphere, with the copies of every meridian on the circles
of two holes.  It changes the weights of the map of the net until the tiles cover the sphere about evenly.

:func:`embed` glues the meridians back in as tubes that arch out of the sphere from one hole of a pair to the other and
flare into it at both ends (:class:`Tube`), and draws the lattice on the whole surface in space, a sphere with g
handles: a :class:`SurfaceEmbedding` with the sites, every edge as a curve that keeps the rotation system, a triangle
mesh of the surface with the tile of every triangle, and the meridians.
"""

import operator
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu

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
    pairs = graph._edge_sides(sides)  # the two sides of every edge, the smaller one first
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
    of edges from every node up to the root (-1 at the nodes it does not reach).  root may also be several nodes, which
    grow a forest together, one tree for each.  A node joins the tree from the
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
    layer, level = np.atleast_1d(np.asarray(root, dtype=np.int64)), 0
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
    """A simple closed curve along the edges of a mesh, made by :func:`meridians` and :func:`handles`.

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


_TRIES = 32  # how many of the shortest candidates from a root the search tries until one crosses the polylines


def _near(ends, on):
    """The vertices where on is True and their neighbours, as a boolean mask; ends are the ends of the edges."""
    near = on.copy()
    near[ends[on[ends[:, 0]], 1]] = True
    near[ends[on[ends[:, 1]], 0]] = True
    return near


def _extend_basis(basis, cls):
    """Add a class outside the span of a basis to it.  The basis is a list of (pivot, vector) in echelon form."""
    reduced = cls.copy()
    for pivot, vector in basis:
        if reduced[pivot]:
            reduced ^= vector
    basis.append((int(np.argmax(reduced)), reduced))


def _meridian_search(mesh, homology, roots, rng):
    """The search for the next meridian, see meridians.

    Returns candidates(free, basis), which lists the candidates for the next curve: cycles through the vertices where
    free is True whose class is outside the span of basis, the classes of the curves before in echelon form.  Every
    tree offers at most one, as a tuple (length, vertices, edges), and the list is sorted by length, the candidates of
    earlier trees first among equal lengths.  The roots are drawn from rng.
    """
    n_vertices, n_edges = len(mesh.kind), len(mesh.edges)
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

    def candidates(free, basis):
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
        found = []
        for rank, piece in enumerate(pieces):
            pool = (part == piece) & (crossing[:, 0] < 0)
            if not pool.any():
                pool = part == piece
            root = np.flatnonzero(pool)[rng.integers(np.count_nonzero(pool))]
            nearest = np.full(n_vertices, np.inf)
            for _ in range(roots if rank == 0 else 1):
                dist, candidate = shortest_from(root, graph_h, usable, basis)
                if candidate is not None:
                    found.append(candidate)
                nearest = np.minimum(nearest, dist)
                spread = np.where(pool, nearest, -np.inf)
                root = int(np.argmax(spread))  # the vertex of the pool farthest from the roots so far
                if not spread[root] > 0:  # every vertex of the pool is a root already
                    break
        return sorted(found, key=operator.itemgetter(0))

    return candidates


def _check_homology(mesh, homology, name):
    """tree_cotree of a closed, simplicial mesh, made here if not given; raises ValueError for a mesh that is not."""
    problems = _mesh_problems(mesh)
    if problems:
        raise ValueError(f"[hypertiling] Error: {name} needs a closed, simplicial mesh, such as a flag mesh refined "
                         f"once: {problems[0]}.")
    if homology is None:
        return tree_cotree(mesh)
    if homology.mask.shape != (len(mesh.edges), 2 * mesh.genus):
        raise ValueError("[hypertiling] Error: homology does not belong to this mesh; make it with tree_cotree(mesh).")
    return homology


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

    :func:`handles` finds meridians in the same way, but each together with a loop across it, which the later
    meridians keep away from.  Cutting a surface into a disk needs such loops.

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
    homology = _check_homology(mesh, homology, "meridians")
    candidates = _meridian_search(mesh, homology, _at_least(roots, 1, "roots"), np.random.default_rng(seed))
    genus, n_vertices = mesh.genus, len(mesh.kind)
    free = mesh.kind != SITE  # the vertices that the next curve may use
    basis, curves = [], []  # the classes of the curves so far, reduced to echelon form: (pivot, vector)
    for i in range(genus):
        found = candidates(free, basis)
        if not found:
            raise MeshTooCoarseError(f"[hypertiling] Error: found only {i} of the {genus} meridians that keep apart; "
                                     f"refine the mesh and try again.")
        length, vertices, edges = found[0]
        curves.append(Meridian(vertices, edges, float(length), homology_class(homology, edges)))
        _extend_basis(basis, curves[-1].homology)
        on = np.zeros(n_vertices, dtype=bool)
        on[vertices] = True
        free &= ~_near(mesh.edges, on)
    return curves


# --- cutting open ------------------------------------------------------------------------------------------------


class CutMesh(NamedTuple):
    """A closed mesh cut open along some of its edges, made by :func:`cut`.

    The cut mesh has the same triangles, but a vertex on the cut gets a copy for every wedge of triangles around it
    between two cut edges, and every cut edge becomes two edges of the boundary, one on either side.

    Attributes
    ----------
    triangles : ndarray of int64, shape (T, 3)
        The corners of triangle t of the mesh, in the same order, as vertices of the cut mesh.
    origin : ndarray of int64, shape (M,)
        The vertex of the mesh that every vertex of the cut mesh is a copy of.  It never decreases, so the copies of a
        vertex follow each other, in the order of the smallest side ``3 t + i`` that leaves each of them.
    boundary : list of ndarray of int64
        The boundary loops, each a list of the sides of the triangles along the cut, in order around the loop with the
        cut mesh on their left.  Side ``3 t + i`` runs from ``triangles[t, i]`` to ``triangles[t, (i + 1) % 3]``.
    """

    triangles: np.ndarray
    origin: np.ndarray
    boundary: list

    @property
    def euler_characteristic(self):
        """Vertices - edges + triangles; the boundary sides are edges of their own, every other edge has two sides."""
        n_triangles, on_boundary = len(self.triangles), sum(len(loop) for loop in self.boundary)
        return len(self.origin) - (3 * n_triangles + on_boundary) // 2 + n_triangles


def _cut(mesh, rotation, is_cut):
    """cut, from the rotation of the mesh and a boolean mask of the edges to cut along."""
    side_edge = mesh.tri_edges.ravel()
    n_sides = len(side_edge)
    sides = np.arange(n_sides)
    # The corner of side s (at the vertex the side leaves) and the corner of ccw[s] lie in the same wedge, unless the
    # edge between them, the one that ccw[s] leaves along, is cut.
    joined = ~is_cut[side_edge[rotation.ccw]]
    walk = csr_matrix((np.ones(np.count_nonzero(joined), dtype=np.int8), (sides[joined], rotation.ccw[joined])),
                      shape=(n_sides, n_sides))
    n_wedges, wedge = connected_components(walk, directed=True, connection="weak")
    origin = np.empty(n_wedges, dtype=np.int64)
    origin[wedge] = mesh.triangles.ravel()
    first = np.full(n_wedges, n_sides)
    np.minimum.at(first, wedge, sides)
    order = np.lexsort((first, origin))
    rank = np.empty(n_wedges, dtype=np.int64)
    rank[order] = np.arange(n_wedges)
    corner = rank[wedge]

    # The wedge of a vertex on the cut starts with the one side that leaves it along a cut edge.  A boundary side ends
    # where the next corner of its triangle is, and the boundary goes on along the side that leaves that wedge.
    on_cut = sides[is_cut[side_edge]]
    leaving = np.full(n_wedges, -1, dtype=np.int64)
    leaving[corner[on_cut]] = on_cut
    following = leaving[corner[sides - sides % 3 + (sides + 1) % 3]]
    if (following[on_cut] < 0).any():
        raise RuntimeError("[hypertiling] Error: internal error: a boundary side leads to no other.")
    seen, loops = np.zeros(n_sides, dtype=bool), []
    for s in on_cut.tolist():
        if not seen[s]:
            loop = [s]
            seen[s] = True
            while not seen[following[loop[-1]]]:
                loop.append(int(following[loop[-1]]))
                seen[loop[-1]] = True
            loops.append(np.array(loop, dtype=np.int64))
    return CutMesh(corner.reshape(-1, 3), origin[order], loops)


def cut(mesh, edges):
    """Cut a closed mesh open along some of its edges.

    Parameters
    ----------
    mesh : SurfaceMesh
        A closed mesh, from :func:`flag_mesh` or :func:`refine`.
    edges : array_like of int
        The edges to cut along.

    Returns
    -------
    CutMesh
        Cutting along a simple closed curve leaves the Euler characteristic as it is and adds two boundary loops;
        cutting a surface with boundary along a path from one boundary loop to another raises it by one and joins the
        two loops into one.

    Examples
    --------
    >>> from hypertiling.pbc import HyperbolicPBCGraph
    >>> mesh = refine(flag_mesh(HyperbolicPBCGraph(7, 3, "R3.1*")), 2)
    >>> sphere = cut(mesh, np.concatenate([m.edges for m in meridians(mesh)]))
    >>> len(sphere.boundary), sphere.euler_characteristic  # a sphere with 2g = 6 holes
    (6, -4)
    """
    is_cut = np.zeros(len(mesh.edges), dtype=bool)
    is_cut[np.asarray(edges, dtype=np.int64)] = True
    return _cut(mesh, _rotation(mesh), is_cut)


def _copies(mesh, rotation, corner, curve):
    """The copies of the vertices of a curve on its left and on its right, in a mesh cut along it.

    corner is ``triangles.ravel()`` of the cut mesh.  Edge k of the curve runs from its vertex k to vertex k + 1; the
    side along it in that direction lies on the left of the curve and starts at the left copy of vertex k, and the
    side back starts at the right copy of vertex k + 1.  Returns two arrays aligned with ``curve.vertices``.
    """
    edges = curve.edges
    forward = mesh.edges[edges, 0] == curve.vertices
    along = np.where(forward, rotation.forward[edges], rotation.backward[edges])
    back = np.where(forward, rotation.backward[edges], rotation.forward[edges])
    return corner[along], np.roll(corner[back], 1)


class _CutGraph:
    """Shortest paths in a closed mesh cut open along some of its edges.

    The paths run through the edges that are not cut, from a start to an end, and through usable vertices in between:
    a path leaves its start for a usable vertex and enters its end from one, so it never passes through a start or an
    end.  The callers keep the vertices on the boundary out of the usable ones.  With avoid_sites, a path pays
    _SITE_TOLL for every site it passes, so it goes around a site wherever that is not much longer.
    """

    def __init__(self, mesh, rotation, is_cut, avoid_sites=True):
        self.mesh = mesh
        self.rotation = rotation
        self.cut = _cut(mesh, rotation, is_cut)
        self.corner = self.cut.triangles.ravel()
        self.origin = self.cut.origin
        self.n = len(self.origin)
        sides = np.arange(len(self.corner))
        after = sides - sides % 3 + (sides + 1) % 3
        self.sides = np.stack([self.corner, self.corner[after]], axis=1)  # every side as an edge of the cut mesh
        inner = rotation.forward[~is_cut]  # one side along every edge that is not cut
        self.u, self.v = self.corner[inner], self.corner[after[inner]]
        self.length = mesh.lengths[mesh.tri_edges.ravel()[inner]]
        self.on_boundary = np.zeros(self.n, dtype=bool)
        for loop in self.cut.boundary:
            self.on_boundary[self.corner[loop]] = True
        self.toll = np.where(avoid_sites & (mesh.kind[self.origin] == SITE), _SITE_TOLL, 0.0)
        keys = np.sort(mesh.edges, axis=1) @ np.array([len(mesh.kind), 1])
        self._by_key = np.argsort(keys)
        self._keys = keys[self._by_key]

    def near(self, on):
        """The vertices where on is True and their neighbours in the cut mesh."""
        return _near(self.sides, on)

    def inside(self, vertices):
        """The copy in the cut mesh of each of some vertices of the mesh that are not on the cut."""
        return np.searchsorted(self.origin, vertices)

    def search(self, starts, ends, usable, separately=False, costly=None):
        """Dijkstra from the starts to the ends (boolean masks) through the usable vertices.

        Entering a vertex where costly is True costs _PENALTY on top of the length, so the paths keep off them where
        they can.  Returns the starts as indices, and the distances and predecessors of scipy's dijkstra: from every
        start on its own if separately, else from the nearest start.
        """
        u, v, w = self.u, self.v, self.length
        both = usable[u] & usable[v]
        out_u, out_v = starts[u] & usable[v], starts[v] & usable[u]
        in_v, in_u = usable[u] & ends[v], usable[v] & ends[u]
        rows = np.concatenate([u[both], v[both], u[out_u], v[out_v], u[in_v], v[in_u]])
        cols = np.concatenate([v[both], u[both], v[out_u], u[out_v], v[in_v], u[in_u]])
        weights = np.concatenate([w[both], w[both], w[out_u], w[out_v], w[in_v], w[in_u]]) + self.toll[cols]
        if costly is not None:
            weights = weights + _PENALTY * costly[cols]
        graph_s = csr_matrix((weights, (rows, cols)), shape=(self.n, self.n))
        indices = np.flatnonzero(starts)
        if separately:
            dist, pred = dijkstra(graph_s, indices=indices, return_predecessors=True)
        else:
            dist, pred, _ = dijkstra(graph_s, indices=indices, return_predecessors=True, min_only=True)
        return indices, dist, pred

    def path(self, pred, end):
        """The vertices of the cut mesh along the path that the predecessors pred lead to end on, from its start."""
        path = [int(end)]
        while pred[path[-1]] >= 0:
            path.append(int(pred[path[-1]]))
        return np.array(path[::-1], dtype=np.int64)

    def edges_along(self, vertices):
        """The edges of the mesh between consecutive vertices of a path (as vertices of the mesh)."""
        a, b = vertices[:-1], vertices[1:]
        n_vertices = len(self.mesh.kind)
        return self._by_key[np.searchsorted(self._keys, np.minimum(a, b) * n_vertices + np.maximum(a, b))]


# --- handles -----------------------------------------------------------------------------------------------------


class Handle(NamedTuple):
    """A handle of a surface: a meridian and a loop that crosses it once, made by :func:`handles`.

    Attributes
    ----------
    meridian : Meridian
    loop : Meridian
        A simple closed curve that meets the meridian only at its first vertex, ``loop.vertices[0]``, and crosses it
        there from right to left (as the meridian runs along its vertices): ``loop.edges[0]`` leaves that vertex on the
        left of the meridian, and ``loop.edges[-1]`` comes back to it from the right.
    """

    meridian: Meridian
    loop: Meridian


_PENALTY = 1e4  # what a path pays for every vertex next to another cut, when it cannot keep off them all
_SITE_TOLL = 0.5  # what a path of the chain pays for passing through a site, on top of its length (see chain)
_BASES = 12  # how many vertices of a meridian handles tries as the crossing of its loop


def _free_rank(mesh, homology, free):
    """The rank of the Z2 classes of the closed walks through the vertices where free is True.

    Every edge between free vertices that a breadth-first forest of them does not use closes a cycle, and these cycles
    span the closed walks.  Where g' handles of a surface of genus g are cut out, the rest has genus g - g', and the
    walks that keep out of the handles have classes of rank 2 (g - g') if they have room enough.
    """
    ends, n_vertices = mesh.edges, len(mesh.kind)
    usable = free[ends].all(axis=1)
    graph_f = csr_matrix((np.ones(np.count_nonzero(usable), dtype=np.int8), (ends[usable, 0], ends[usable, 1])),
                         shape=(n_vertices, n_vertices))
    _, piece = connected_components(graph_f, directed=False)
    vertices = np.flatnonzero(free)
    roots = vertices[np.unique(piece[vertices], return_index=True)[1]]
    parent, _ = _bfs_tree(n_vertices, ends, usable, roots)
    has = parent >= 0
    parent_node = np.where(has, ends[np.maximum(parent, 0)].sum(axis=1) - np.arange(n_vertices), -1)
    classes = _root_classes(parent, parent_node, homology.mask)
    in_forest = np.zeros(len(ends), dtype=bool)
    in_forest[parent[has]] = True
    closing = np.flatnonzero(usable & ~in_forest)
    cycles = classes[ends[closing, 0]] ^ classes[ends[closing, 1]] ^ homology.mask[closing]
    return gf2_rank(np.unique(cycles, axis=0)) if len(cycles) else 0


def _loop_candidates(mesh, rotation, homology, curves, loops, avoid_sites):
    """Loops across the last of some meridians, shortest first, that keep away from the other meridians and the loops.

    The loops run in the mesh cut along the meridians, from the left copy of a vertex of the last one to its right
    copy, through vertices that are not on the cut, not on one of the loops and no neighbours of either, except of the
    two copies of the last meridian.  Up to _BASES vertices of the meridian are tried, evenly spaced along it, and
    every one gives at most one loop.  Returns a list of Meridian, closed curves that start at their crossing.
    """
    is_cut = np.zeros(len(mesh.edges), dtype=bool)
    for curve in curves:
        is_cut[curve.edges] = True
    graph_s = _CutGraph(mesh, rotation, is_cut, avoid_sites)
    last = curves[-1]
    left, right = _copies(mesh, rotation, graph_s.corner, last)
    taken = np.zeros(graph_s.n, dtype=bool)
    for loop in loops:
        taken[graph_s.inside(loop.vertices[1:])] = True
    others = graph_s.on_boundary.copy()
    others[left], others[right] = False, False
    usable = ~graph_s.on_boundary & ~graph_s.near(others | taken)

    bases = np.unique(np.round(np.linspace(0, len(last.vertices) - 1, min(_BASES, len(last.vertices)))).astype(int))
    starts, ends = np.zeros(graph_s.n, dtype=bool), np.zeros(graph_s.n, dtype=bool)
    starts[left[bases]], ends[right[bases]] = True, True
    indices, dist, pred = graph_s.search(starts, ends, usable, separately=True)
    to = np.full(graph_s.n, -1, dtype=np.int64)
    to[left[bases]] = right[bases]
    reach = dist[np.arange(len(indices)), to[indices]]
    found = []
    for k in np.argsort(reach, kind="stable"):
        if not np.isfinite(reach[k]):
            break
        vertices = graph_s.origin[graph_s.path(pred[k], to[indices[k]])][:-1]  # back at the crossing: drop it
        edges = graph_s.edges_along(np.append(vertices, vertices[0]))
        found.append(Meridian(vertices, edges, float(mesh.lengths[edges].sum()), homology_class(homology, edges)))
    return found


def handles(mesh, homology=None, *, roots=8, seed=0, avoid_sites=True):
    """g handles of a mesh of genus g: disjoint meridians, each with a loop across it that misses the others.

    The meridians are the curves of :func:`meridians`, but every one comes with a loop that crosses it once and keeps
    off the other meridians and loops, and their neighbours.  Cutting along the meridians leaves a sphere with 2g
    holes, two for every meridian, and every loop becomes a path from one of its two holes to the other.  Together
    with a path that runs from handle to handle, see :func:`chain`, they cut the sphere open into a disk.

    The handles are found one after the other.  A meridian is searched as in :func:`meridians`, among the vertices
    that the handles before leave free, and its loop is the shortest one through one of a dozen vertices along it.
    The next meridian keeps off the loop and its neighbours, too.  On a coarse mesh, the neighbours of a handle can
    cut off room that the later handles need: the classes of the closed walks through the free vertices then have a
    rank below 2(g - k) after k handles.  Such a handle is passed over for the next candidate, a longer meridian from
    another tree or a longer loop.

    Parameters
    ----------
    mesh : SurfaceMesh
        A closed, simplicial mesh, for example a flag mesh refined at least once.
    homology : TreeCotree, optional
        :func:`tree_cotree` of the mesh, made here if not given.
    roots : int, default 8
        How many shortest-path trees to search in the largest free piece for every meridian.
    seed : int, default 0
        Seeds the choice of the first roots.  The same seed gives the same handles.
    avoid_sites : bool, default True
        Let the loops go around the sites, where that is not much longer (as :func:`chain` does).

    Returns
    -------
    list of Handle
        The g handles in the order found; none on a sphere.

    Raises
    ------
    ValueError
        If the mesh is not a closed, simplicial surface, if homology does not belong to it, or if roots is not an
        integer >= 1.
    MeshTooCoarseError
        If fewer than g handles fit.  A finer mesh, from :func:`refine`, has more room for them.

    Examples
    --------
    >>> from hypertiling.pbc import HyperbolicPBCGraph
    >>> mesh = refine(flag_mesh(HyperbolicPBCGraph(7, 3, "R3.1*")), 2)
    >>> len(handles(mesh))  # the genus
    3
    """
    homology = _check_homology(mesh, homology, "handles")
    candidates = _meridian_search(mesh, homology, _at_least(roots, 1, "roots"), np.random.default_rng(seed))
    genus, n_vertices, ends = mesh.genus, len(mesh.kind), mesh.edges
    rotation = _rotation(mesh)
    free = mesh.kind != SITE
    basis, found = [], []
    for k in range(genus):
        handle = None
        for length, vertices, edges in candidates(free, basis):
            meridian = Meridian(vertices, edges, float(length), homology_class(homology, edges))
            on = np.zeros(n_vertices, dtype=bool)
            on[vertices] = True
            beside = free & ~_near(ends, on)
            curves = [h.meridian for h in found] + [meridian]
            for loop in _loop_candidates(mesh, rotation, homology, curves, [h.loop for h in found], avoid_sites):
                on = np.zeros(n_vertices, dtype=bool)
                on[loop.vertices] = True
                rest = beside & ~_near(ends, on)
                if k == genus - 1 or _free_rank(mesh, homology, rest) == 2 * (genus - k - 1):
                    handle, free = Handle(meridian, loop), rest
                    break
            if handle is not None:
                break
        if handle is None:
            raise MeshTooCoarseError(f"[hypertiling] Error: found only {k} of the {genus} handles that keep apart; "
                                     f"refine the mesh and try again.")
        found.append(handle)
        _extend_basis(basis, handle.meridian.homology)
    return found


# --- the chain ---------------------------------------------------------------------------------------------------


class ChainPath(NamedTuple):
    """A path of a :class:`Chain`, along the edges of a mesh.

    Attributes
    ----------
    vertices : ndarray of int64, shape (m + 1,)
        The vertices along the path, from a vertex of one meridian to a vertex of another or of the same one.
    edges : ndarray of int64, shape (m,)
        ``edges[k]`` joins ``vertices[k]`` and ``vertices[k + 1]``.
    length : float
        The intrinsic length of the path.
    """

    vertices: np.ndarray
    edges: np.ndarray
    length: float


class Chain(NamedTuple):
    """The paths that cut a sphere with 2g holes open into a disk, made by :func:`chain`.

    Cutting a surface along the meridians of g handles leaves a sphere with 2g holes, the left and the right copy of
    every meridian.  The chain runs through all of them in the order A_1, B_1, A_2, B_2, ..., A_g, B_g, where A_k and
    B_k are the two copies of one meridian: path 2k - 2 from A_k to B_k is the loop of the handle, and path 2k - 1
    from B_k to A_(k + 1) joins two handles.  At A_(k + 1) the chain arrives at a vertex of the meridian, and it
    leaves B_(k + 1) from the other copy of the same vertex (its twin); so the paths that join the handles make up one
    path that crosses the meridians.  It crosses each one halfway round from the loop, give or take a sixth.  Where
    there is no room for that, the rules are relaxed (see :func:`chain` and ``level``).

    Attributes
    ----------
    holes : ndarray of int64, shape (2g, 2)
        Row 2k - 2 is A_k and row 2k - 1 is B_k: the handle (an index into the list given to :func:`chain`) and the
        side, 0 for the left copy of its meridian and 1 for the right copy.
    paths : list of ChainPath
        The 2g - 1 paths in order, each from its first hole to the next.
    level : int, default 0
        How far the rules had to be relaxed: 0 for a strict chain, which keeps them all; 1 where the paths may reach
        a meridian anywhere and leave it elsewhere than at the twin of their arrival; 2 where they may also pass next
        to the other cuts.  Only a strict chain glues every handle without a twist (see :class:`SpherePart`).
    """

    holes: np.ndarray
    paths: list
    level: int = 0


_WINDOW = (1 / 3, 2 / 3)  # where the chain crosses a meridian, as a fraction of its length from where the loop does


def chain(mesh, handles, *, avoid_sites=True):
    """The chain of paths through the holes left by cutting a mesh along the meridians of its handles.

    The loops of the handles are the paths from A_k to B_k.  The paths between the handles are found greedily: from
    the first handle, a shortest path runs to the nearest unvisited meridian, crosses it, and goes on from the other
    copy of the vertex where it arrived.  It keeps off the loops, the paths before and the other meridians, and their
    neighbours.  It leaves and reaches a meridian only in its middle third, counted from the crossing of the loop.
    Every handle is tried as the first, and the shortest chain wins.

    Where no such chain fits, the rules are relaxed in two steps: first the paths may reach a meridian anywhere and
    leave it elsewhere than at the twin of their arrival, then they may also pass next to the other cuts, at a price
    per vertex.  The disk stays a disk either way; the relaxed chain only makes the handles twist more in 3D.

    The paths go around the sites, where that is not much longer: they pay a toll of 0.5 for every site they pass.  A
    site on the chain lies on the boundary of the net, which :func:`sphere_part` pins to the chain on the sphere; most
    sites of a hyperbolic lattice are near the chain, and without the toll many lie on it (R7.1*: 30 of 72).  The
    meridians keep off the sites anyway.

    Parameters
    ----------
    mesh : SurfaceMesh
        A closed, simplicial mesh of genus g >= 1.
    handles : list of Handle
        The g handles of the mesh, from :func:`handles`.
    avoid_sites : bool, default True
        Let the paths go around the sites, as above.

    Returns
    -------
    Chain

    Raises
    ------
    ValueError
        If there is not one handle for every handle of the surface.
    MeshTooCoarseError
        If no chain fits.  A finer mesh, from :func:`refine`, has more room.
    """
    genus = len(handles)
    if genus != mesh.genus or not genus:
        raise ValueError(f"[hypertiling] Error: chain needs the {mesh.genus} handles of a mesh of genus "
                         f"{mesh.genus} >= 1, not {genus}.")
    rotation = _rotation(mesh)
    is_cut = np.zeros(len(mesh.edges), dtype=bool)
    for h in handles:
        is_cut[h.meridian.edges] = True
    graph_s = _CutGraph(mesh, rotation, is_cut, avoid_sites)
    n = graph_s.n
    hole = np.full(n, -1, dtype=np.int64)  # 2 k + side for the copies of the meridian of handle k
    twin = np.full(n, -1, dtype=np.int64)  # the other copy of the same vertex
    window = np.zeros(n, dtype=bool)  # halfway round from the loop
    loop_paths = []  # the loops in the cut mesh, from the left copy of their crossing to the right copy
    for k, h in enumerate(handles):
        left, right = _copies(mesh, rotation, graph_s.corner, h.meridian)
        hole[left], hole[right] = 2 * k, 2 * k + 1
        twin[left], twin[right] = right, left
        arc = np.concatenate([[0.0], np.cumsum(mesh.lengths[h.meridian.edges])[:-1]])
        base = int(np.flatnonzero(h.meridian.vertices == h.loop.vertices[0])[0])
        turn = ((arc - arc[base]) % h.meridian.length) / h.meridian.length
        middle = (turn >= _WINDOW[0]) & (turn <= _WINDOW[1])
        window[left[middle]], window[right[middle]] = True, True
        loop_paths.append(np.concatenate([[left[base]], graph_s.inside(h.loop.vertices[1:]), [right[base]]]))
    on_loop = np.zeros(n, dtype=bool)
    for path in loop_paths:
        on_loop[path] = True
    near_hole = [graph_s.near(hole == h) for h in range(2 * genus)]

    everywhere = hole >= 0

    def joining(starts, targets, busy, level):
        """The shortest path from starts to a hole in targets, or None.

        At level 0 it ends in the middle third of a hole whose twin is free, and keeps off the neighbours of the
        loops, of the paths before and of the holes other than its own; at level 1 it may end anywhere on a hole; at
        level 2 it may also pass those neighbours, at a price.
        """
        near = graph_s.near(busy)
        ends = np.isin(hole, list(targets)) & (window if level == 0 else everywhere) & ~busy & ~busy[
            np.maximum(twin, 0)]
        if level < 2:
            ends &= ~near & ~near[np.maximum(twin, 0)]
        open_holes = set(hole[starts].tolist()) | set(targets)
        crowded = near.copy()
        for h in range(2 * genus):
            if h not in open_holes:
                crowded |= near_hole[h]
        usable = ~graph_s.on_boundary & ~busy
        costly = None
        if level < 2:
            usable &= ~crowded
        else:
            costly = crowded
        _, dist, pred = graph_s.search(starts, ends, usable, costly=costly)
        reached = np.flatnonzero(ends & np.isfinite(dist))
        for end in reached[np.argsort(dist[reached], kind="stable")]:  # the nearest end whose path passes no other hole
            path = graph_s.path(pred, end)
            if not any(near_hole[h][path[1:-1]].any() for h in targets if h != hole[end]):
                return path, float(dist[end])
        if len(reached) and len(targets) > 1:  # every path passes near another hole: try with the nearest one alone
            return joining(starts, {int(hole[reached[np.argmin(dist[reached])]])}, busy, level)
        if len(reached):
            end = reached[np.argmin(dist[reached])]
            return graph_s.path(pred, end), float(dist[end])
        return None

    best = None
    for level in range(3 if genus > 1 else 0):
        for first in range(genus):
            busy = on_loop.copy()
            near = graph_s.near(busy)
            starts = (window if level == 0 else everywhere) & ((hole == 2 * first) | (hole == 2 * first + 1)) & ~busy
            if level < 2:
                starts &= ~near & ~near[np.maximum(twin, 0)]
            holes, paths, total = [], [], 0.0
            visited = {first}
            while len(visited) < genus:
                targets = {h for h in range(2 * genus) if h // 2 not in visited}
                found = joining(starts, targets, busy, level)
                if found is None and level and starts.sum() == 1:  # leave the hole elsewhere than the twin
                    starts = (hole == int(hole[np.flatnonzero(starts)[0]])) & ~busy
                    found = joining(starts, targets, busy, level)
                if found is None:
                    break
                path, length = found
                if not holes:
                    holes = [int(hole[path[0]]) ^ 1, int(hole[path[0]])]
                holes += [int(hole[path[-1]]), int(hole[path[-1]]) ^ 1]
                paths.append(path)
                total += length
                busy[path] = True
                visited.add(int(hole[path[-1]]) // 2)
                starts = np.zeros(n, dtype=bool)
                starts[twin[path[-1]]] = True
            if len(visited) == genus and (best is None or total < best[0]):
                best = (total, holes, paths, level)
        if best is not None:
            break
    if genus == 1:
        best = (0.0, [0, 1], [], 0)
    if best is None:
        raise MeshTooCoarseError("[hypertiling] Error: no chain of paths between the handles fits; refine the mesh "
                                 "and try again.")
    _, holes, spine, level = best

    paths = []
    for k in range(genus):
        loop = loop_paths[holes[2 * k] // 2]
        paths.append(loop if hole[loop[0]] == holes[2 * k] else loop[::-1])
        if k < genus - 1:
            paths.append(spine[k])
    chain_paths = []
    for path in paths:
        vertices = graph_s.origin[path]
        edges = graph_s.edges_along(vertices)
        chain_paths.append(ChainPath(vertices, edges, float(mesh.lengths[edges].sum())))
    return Chain(np.array([[h // 2, h % 2] for h in holes], dtype=np.int64).reshape(-1, 2), chain_paths, level)


# --- the disk ----------------------------------------------------------------------------------------------------


def _corner_angles(curvature, side):
    """The angle at every corner of triangles with the given lengths; side i runs from corner i to corner i + 1."""
    x, y, opposite = side, np.roll(side, 1, axis=1), np.roll(side, -1, axis=1)
    if curvature < 0:
        cos = (np.cosh(x) * np.cosh(y) - np.cosh(opposite)) / (np.sinh(x) * np.sinh(y))
    elif curvature > 0:
        cos = (np.cos(opposite) - np.cos(x) * np.cos(y)) / (np.sin(x) * np.sin(y))
    else:
        cos = (x * x + y * y - opposite * opposite) / (2 * x * y)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def floater(triangles, lengths, angles, boundary, positions, scale=None):
    """Floater's mean-value map of a triangulated disk into the plane, with its boundary fixed on a convex polygon.

    Every vertex inside goes to a weighted mean of its neighbours, with the mean-value weights of Floater (2003): the
    weight of the edge from u to v is the sum of tan(a/2) over the angles a at u of the two triangles along the edge,
    divided by the length of the edge.  These weights are positive, so by Floater's theorem the map is one to one
    whenever the boundary goes in order onto a strictly convex polygon, such as distinct points on a circle in
    counterclockwise order.  The map is computed with a sparse LU decomposition, and every triangle must come out with
    a positive area.

    The theorem holds for any positive weights.  ``scale`` multiplies the weight of every edge from u to v by
    ``scale[v]``: a vertex with a small scale pulls its neighbours less, and the triangles around it grow.

    Parameters
    ----------
    triangles : array_like of int, shape (T, 3)
        The triangles of a disk, all counterclockwise.  The vertices are numbered 0 to M - 1.
    lengths : array_like of float, shape (T, 3)
        The length of every side; side i runs from corner i to corner i + 1.
    angles : array_like of float, shape (T, 3)
        The angle at every corner, between 0 and pi.
    boundary : array_like of int, shape (B,)
        The vertices around the boundary, in order with the disk on their left.
    positions : array_like of float, shape (B, 2)
        Where they go: the corners of a convex polygon, counterclockwise.
    scale : array_like of float, shape (M,), optional
        A positive factor for every vertex, for the weights of the edges that lead to it.

    Returns
    -------
    ndarray of float64, shape (M, 2)

    Raises
    ------
    ValueError
        If a triangle comes out with an area that is not positive, which Floater's theorem rules out for a disk
        whose boundary goes in order onto a strictly convex polygon.

    Examples
    --------
    >>> square = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]  # a square around the vertex 4
    >>> side = np.array([[1, 0.5 ** 0.5, 0.5 ** 0.5]] * 4)
    >>> corners = [[0, 0], [1, 0], [1, 1], [0, 1]]
    >>> floater(square, side, _corner_angles(0, side), [0, 1, 2, 3], corners)[4].round(12)
    array([0.5, 0.5])
    """
    triangles = np.asarray(triangles, dtype=np.int64)
    lengths, angles = np.asarray(lengths, dtype=float), np.asarray(angles, dtype=float)
    boundary, positions = np.asarray(boundary, dtype=np.int64), np.asarray(positions, dtype=float)
    n_vertices = int(triangles.max()) + 1
    half = np.tan(angles / 2)
    rows = np.concatenate([triangles.ravel(), triangles.ravel()])
    cols = np.concatenate([np.roll(triangles, -1, axis=1).ravel(), np.roll(triangles, 1, axis=1).ravel()])
    values = np.concatenate([(half / lengths).ravel(), (half / np.roll(lengths, 1, axis=1)).ravel()])
    if scale is not None:
        values = values * np.asarray(scale, dtype=float)[cols]
    weights = csr_matrix((values, (rows, cols)), shape=(n_vertices, n_vertices))  # adds up the two triangles
    inner = np.ones(n_vertices, dtype=bool)
    inner[boundary] = False
    inside = np.flatnonzero(inner)
    xy = np.zeros((n_vertices, 2))
    xy[boundary] = positions
    if len(inside):
        laplace = (diags(np.asarray(weights.sum(axis=1)).ravel()) - weights).tocsr()
        system = laplace[inside][:, inside].tocsc()
        xy[inside] = splu(system).solve(np.asarray(weights[inside][:, boundary] @ positions))
    p = xy[triangles]
    area = ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
            - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])) / 2
    if not (area > 0).all():
        raise ValueError(f"[hypertiling] Error: floater gives {np.count_nonzero(area <= 0)} of the {len(area)} "
                         f"triangles an area <= 0; the triangles must form a disk, all counterclockwise, and the "
                         f"boundary must go in order onto a strictly convex polygon.")
    return xy


# --- nets --------------------------------------------------------------------------------------------------------


def segment_labels(genus):
    """The pieces of the boundary of a :class:`Net` of genus g, in order counterclockwise.

    Holes are numbered along the chain, A_1 = 0, B_1 = 1, ..., A_g = 2g - 2, B_g = 2g - 1, and so are the paths of the
    chain, 0 to 2g - 2.  The boundary runs once around A_1, up the left side of every path to B_g, once around B_g and
    back down the right sides.  On the way it passes the arcs of the other holes, which the chain splits in two: the
    left arc on the way up and the right one on the way back.

    Parameters
    ----------
    genus : int
        At least 1.

    Returns
    -------
    list of tuple
        8g - 4 labels: ``("hole", h, part)`` with part ``"all"``, ``"left"`` or ``"right"``, and ``("path", j, side)``
        with side ``"left"`` or ``"right"``.

    Examples
    --------
    >>> segment_labels(1)
    [('hole', 0, 'all'), ('path', 0, 'left'), ('hole', 1, 'all'), ('path', 0, 'right')]
    >>> len(segment_labels(3))
    20
    """
    last = 2 * _at_least(genus, 1, "genus") - 1  # the last hole, B_g
    labels = [("hole", 0, "all")]
    for j in range(last):
        labels += [("path", j, "left"), ("hole", j + 1, "all" if j + 1 == last else "left")]
    for j in range(last - 1, -1, -1):
        labels.append(("path", j, "right"))
        if j:
            labels.append(("hole", j, "right"))
    return labels


class Net(NamedTuple):
    """A closed mesh of genus g >= 1 cut open into a disk and mapped onto the unit disk, made by :func:`net`.

    The disk D is the mesh cut along the meridians of its g handles and along the chain.  Its boundary is a chain of
    8g - 4 segments, see :func:`segment_labels`: arcs of the holes, which are copies of the meridians, and the two
    sides of every path of the chain.  The net puts every segment on an arc of the unit circle as long as its share of
    the boundary, each vertex at its share of the segment, and the vertices inside by :func:`floater`, with the angles
    and lengths of the triangles in the hyperbolic plane (or on the sphere or the Euclidean plane).

    Attributes
    ----------
    mesh : SurfaceMesh
        The mesh that was cut: the given one, or a refinement of it if that was too coarse.
    handles : list of Handle
        The g handles, from :func:`handles`.
    chain : Chain
        The chain of 2g - 1 paths, from :func:`chain`.
    triangles : ndarray of int64, shape (T, 3)
        The corners of triangle t of the mesh as vertices of the disk.
    origin : ndarray of int64, shape (M,)
        The vertex of the mesh that every vertex of the disk is a copy of.
    boundary : ndarray of int64, shape (B,)
        The vertices around the boundary of the disk, counterclockwise, from the start of the first segment.
    segments : ndarray of int64, shape (8g - 4,)
        Where every segment starts in boundary.  Segment s runs from ``boundary[segments[s]]`` to the start of the
        next one, back to ``boundary[0]`` for the last.
    xy : ndarray of float64, shape (M, 2)
        Every vertex of the disk in the unit disk; the boundary goes counterclockwise around the unit circle.
    """

    mesh: SurfaceMesh
    handles: list
    chain: Chain
    triangles: np.ndarray
    origin: np.ndarray
    boundary: np.ndarray
    segments: np.ndarray
    xy: np.ndarray

    @property
    def genus(self):
        """The genus of the surface."""
        return len(self.handles)

    @property
    def labels(self):
        """The labels of the segments, :func:`segment_labels` of the genus."""
        return segment_labels(self.genus)


def _disk(mesh, rotation, handles_, chain_):
    """Cut a mesh along the meridians of its handles and the chain; returns the disk, its boundary and segments."""
    genus, n_edges = len(handles_), len(mesh.edges)
    owner = np.full(n_edges, -1, dtype=np.int64)  # the meridian (k) or path (g + j) along every edge
    first_end = np.full(n_edges, -1, dtype=np.int64)  # the vertex it runs along the edge from
    for k, h in enumerate(handles_):
        owner[h.meridian.edges], first_end[h.meridian.edges] = k, h.meridian.vertices
    for j, path in enumerate(chain_.paths):
        if (owner[path.edges] >= 0).any():
            raise RuntimeError("[hypertiling] Error: internal error: the chain runs along another cut.")
        owner[path.edges], first_end[path.edges] = genus + j, path.vertices[:-1]
    disk = _cut(mesh, rotation, owner >= 0)
    if len(disk.boundary) != 1 or disk.euler_characteristic != 1:
        raise RuntimeError(f"[hypertiling] Error: internal error: the cut leaves {len(disk.boundary)} boundary loops "
                           f"and the Euler characteristic {disk.euler_characteristic}, not a disk.")

    loop = disk.boundary[0]
    corner = disk.triangles.ravel()
    edge = mesh.tri_edges.ravel()[loop]
    along = disk.origin[corner[loop]] == first_end[edge]  # runs the way its curve does, so it is on its left
    hole_of = np.full((genus, 2), -1, dtype=np.int64)
    hole_of[chain_.holes[:, 0], chain_.holes[:, 1]] = np.arange(2 * genus)
    on_path = owner[edge] >= genus
    code = np.where(on_path, 2 * genus + 2 * (owner[edge] - genus) + ~along,
                    hole_of[np.minimum(owner[edge], genus - 1), (~along).astype(np.int64)])
    starts = np.flatnonzero(code != np.roll(code, 1))
    codes = code[starts]
    first = int(np.flatnonzero(codes == 0)[0])  # around A_1
    starts, codes = np.roll(starts, -first), np.roll(codes, -first)
    expected = [h if kind == "hole" else 2 * genus + 2 * h + (part == "right")
                for kind, h, part in segment_labels(genus)]
    if codes.tolist() != expected:
        raise RuntimeError("[hypertiling] Error: internal error: the boundary of the disk is not in the order of the "
                           "chain.")
    loop = np.roll(loop, -starts[0])
    return disk, corner[loop], (starts - starts[0]) % len(loop), mesh.lengths[mesh.tri_edges.ravel()[loop]]


def _handles_and_chain(mesh, max_refine, roots, seed):
    """The handles and the chain of a mesh, or of a refinement of it (up to max_refine times) where they do not fit:
    the mesh they are on, the handles, the chain.  They keep off the sites if that fits at some refinement, else they
    may pass them (as before the chain kept off the sites: R9.5 needs that).  Raises MeshTooCoarseError if neither
    fits."""
    meshes = [mesh]
    for avoid_sites in (True, False):
        for level in range(max_refine + 1):
            if level == len(meshes):
                meshes.append(_refine_once(meshes[-1]))
            try:
                found = handles(meshes[level], roots=roots, seed=seed, avoid_sites=avoid_sites)
                return meshes[level], found, chain(meshes[level], found, avoid_sites=avoid_sites)
            except MeshTooCoarseError as error:
                failure = error
    raise failure


def net(lattice, *, refine=2, max_refine=2, roots=8, seed=0):
    """Cut the surface of a lattice of genus g >= 1 open into a disk and map it onto the unit disk.

    The surface is cut along the meridians of g handles (:func:`handles`) and along a chain of 2g - 1 paths
    (:func:`chain`) into a disk, a net of the surface.  If the mesh is too coarse for them, it is refined, up to
    max_refine times.  The loops and the chain keep off the sites; where they do not fit that way at any refinement,
    they may pass the sites.

    Parameters
    ----------
    lattice : graph.CosetGraph, HyperbolicPBCGraph or SurfaceMesh
        A lattice, as for :func:`flag_mesh`, of genus at least 1; or a closed, simplicial mesh of its surface.
    refine : int, default 2
        How often to refine the flag mesh of a lattice; ignored for a mesh.
    max_refine : int, default 2
        How often to refine the mesh further if handles or chain do not fit.
    roots : int, default 8
        Passed on to :func:`handles`.
    seed : int, default 0
        Passed on to :func:`handles`.  The same seed gives the same net.

    Returns
    -------
    Net

    Raises
    ------
    ValueError
        If the surface is a sphere, if refine or max_refine is not an integer >= 0, or as :func:`handles` does.
    MeshTooCoarseError
        If the handles or the chain do not fit even after max_refine refinements.

    Examples
    --------
    >>> from hypertiling.pbc import HyperbolicPBCGraph
    >>> disk = net(HyperbolicPBCGraph(7, 3, "R3.1*"))
    >>> disk.genus, len(disk.segments), bool(np.allclose(np.hypot(*disk.xy[disk.boundary].T), 1))
    (3, 20, True)
    """
    refine, max_refine = _at_least(refine, 0, "refine"), _at_least(max_refine, 0, "max_refine")
    if isinstance(lattice, SurfaceMesh):
        mesh = lattice
    else:
        mesh = flag_mesh(lattice)
        for _ in range(refine):
            mesh = _refine_once(mesh)
    if mesh.genus < 1:
        raise ValueError("[hypertiling] Error: net needs a surface of genus >= 1; this one is a sphere.")
    mesh, found, paths = _handles_and_chain(mesh, max_refine, roots, seed)
    rotation = _rotation(mesh)
    disk, boundary, segments, side = _disk(mesh, rotation, found, paths)

    # Every segment gets an arc of the circle as long as its share of the boundary, and every vertex its share of the
    # arc: together, every vertex goes where its share of the whole boundary puts it.
    angle = 2 * np.pi * (np.cumsum(side) - side) / side.sum()
    lengths = mesh.lengths[mesh.tri_edges]
    xy = floater(disk.triangles, lengths, _corner_angles(mesh.curvature, lengths), boundary,
                 np.stack([np.cos(angle), np.sin(angle)], axis=1))
    return Net(mesh, found, paths, disk.triangles, disk.origin, boundary, segments, xy)


# --- the reference sphere ----------------------------------------------------------------------------------------


class ReferenceSurface(NamedTuple):
    """The unit sphere with 2g round holes, cut open into a disk, made by :func:`reference_surface`.

    This is the sphere part of the surface that :func:`sphere_part` draws a net on.  The holes are numbered along the
    chain of a :class:`Net`, A_1 = 0, B_1 = 1, ..., A_g = 2g - 2, B_g = 2g - 1, with A_k next to B_k: on the equator,
    eastwards (one row), or along a spiral that winds eastwards around the sphere from north to south (several rows).
    The chain runs through them: path j from the east end of hole j to the west end of hole j + 1.  Cut open along it,
    the sphere with holes is a disk whose boundary consists of the segments of :func:`segment_labels`, in the same order
    around the disk as those of a net.  Seen from outside, the disk lies on the left of its boundary, so the left side
    of a path is its northern side, and the boundary goes around every hole clockwise.

    Every hole has its own east and north, tangent to the sphere at its centre.  The two holes of a pair lie on a great
    circle, which runs eastwards through both, and share its pole as their north; on the equator, east and north are the
    usual ones.  A point on the circle of hole h is given by its angle on the circle, counterclockwise as seen from
    outside: 0 at the east end, where path h leaves, pi / 2 at the north end and pi at the west end, where path h - 1
    arrives.  So the loop of a pair, from A_k to B_k, runs along their great circle, and a tube arching out of the
    sphere in its plane glues A_k to B_k without a twist (see :class:`Tube`).

    Attributes
    ----------
    genus : int
        The number g of pairs of holes.
    centers : ndarray of float64, shape (2g, 3)
        The centres of the holes on the unit sphere.
    east, north : ndarray of float64, shape (2g, 3)
        The directions east and north at the centre of every hole, unit vectors with ``east x north = center``.
    radius : float
        The angular radius of the holes.
    paths : ndarray of float64, shape (2g - 1, 4, 3)
        The control points of every path of the chain, a cubic Bezier curve in space whose projection onto the sphere is
        the path (see :func:`_along`).  It leaves the circle of one hole straight away from its centre and enters that
        of the next straight towards its centre.  Where the four lie in a plane through the origin, the path is an arc
        of a great circle: the loops always, and on the equator every path.
    intervals : ndarray of float64, shape (8g - 3,)
        Segment s goes onto the arc of the unit circle from angle ``intervals[s]`` to ``intervals[s + 1]``, which is as
        long as its share of the boundary; ``intervals[0]`` is 0 and ``intervals[-1]`` is 2 pi.
    points : ndarray of float64, shape (P, 3)
        The vertices of a triangulation of the sphere with holes, on the unit sphere: points along the circles of the
        holes and along the chain, and points spread over the rest of the sphere (more densely near the holes).
    triangles : ndarray of int64, shape (T, 3)
        Its triangles, counterclockwise as seen from outside, with their corners numbered as vertices of the disk.
    origin : ndarray of int64, shape (M,)
        The point that every vertex of the disk is a copy of.  A point on the chain has two copies, one on either side.
    boundary : ndarray of int64, shape (B,)
        The vertices around the boundary of the disk, with the disk on their left, from the start of segment 0.
    segments : ndarray of int64, shape (8g - 4,)
        Where every segment starts in boundary, as for a :class:`Net`.
    xy : ndarray of float64, shape (M, 2)
        The disk mapped onto the unit disk by :func:`floater`, with the 3D lengths and angles of its triangles.  Every
        segment lies on its interval, each vertex at its share of the length of the segment.
    """

    genus: int
    centers: np.ndarray
    east: np.ndarray
    north: np.ndarray
    radius: float
    paths: np.ndarray
    intervals: np.ndarray
    points: np.ndarray
    triangles: np.ndarray
    origin: np.ndarray
    boundary: np.ndarray
    segments: np.ndarray
    xy: np.ndarray

    @property
    def longitudes(self):
        """The longitudes of the centres of the holes, shape (2g,)."""
        return np.arctan2(self.centers[:, 1], self.centers[:, 0])

    @property
    def labels(self):
        """The labels of the segments, :func:`segment_labels` of the genus."""
        return segment_labels(self.genus)


class _Triangulation(NamedTuple):
    """The triangles, edges and edges of the triangles of a closed triangulation: as much of a SurfaceMesh as _rotation
    and _cut use."""

    triangles: np.ndarray
    tri_edges: np.ndarray
    edges: np.ndarray


def _triangulation(triangles):
    """A closed triangulation with its edges numbered: every pair of neighbouring vertices once, the smaller first."""
    pairs = np.sort(np.stack([triangles, np.roll(triangles, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    edges, index = np.unique(pairs, axis=0, return_inverse=True)
    return _Triangulation(triangles, index.reshape(-1, 3), edges)


def _edges_between(edges, n_vertices, a, b):
    """The numbers of the edges between the vertices a[k] and b[k] of a simplicial mesh, or -1 where there is none."""
    keys = edges.min(axis=1) * n_vertices + edges.max(axis=1)
    order = np.argsort(keys)
    wanted = np.minimum(a, b) * n_vertices + np.maximum(a, b)
    at = np.minimum(np.searchsorted(keys[order], wanted), len(keys) - 1)
    return np.where(keys[order[at]] == wanted, order[at], -1)


def _segment_table(genus):
    """Where the segments of segment_labels(genus) run, on a reference surface.

    Returns is_hole, index, start and span, arrays over the segments.  A hole segment runs around hole index from the
    angle start to start + span, clockwise as seen from outside (span is -pi or -2 pi).  A path segment runs along path
    index from start to start + span, where 0 is the end of the path at the hole it leaves and 1 the end at the hole it
    reaches (span is 1 or -1).
    """
    labels = segment_labels(genus)
    is_hole = np.array([kind == "hole" for kind, _, _ in labels])
    index = np.array([h for _, h, _ in labels], dtype=np.int64)
    start, span = np.empty(len(labels)), np.empty(len(labels))
    for s, (kind, h, part) in enumerate(labels):
        if kind == "hole":  # A_1 starts and ends where path 0 leaves it (east), every other hole where a path arrives
            start[s] = 0.0 if part == "right" or (part == "all" and h == 0) else np.pi
            span[s] = -2 * np.pi if part == "all" else -np.pi
        else:
            start[s], span[s] = (0.0, 1.0) if part == "left" else (1.0, -1.0)
    return is_hole, index, start, span


def _hole_points(reference, holes, angles):
    """The points at some angles on the circles of some holes (angle 0 at the east end, pi / 2 at the north end).

    reference is a ReferenceSurface, or anything with its centers, east, north and radius.
    """
    angles = np.asarray(angles, dtype=float)[..., None]
    rho = reference.radius
    return np.cos(rho) * reference.centers[holes] + np.sin(rho) * (
        np.cos(angles) * reference.east[holes] + np.sin(angles) * reference.north[holes])


_TABLE = 4096  # how many pieces of a path that is no arc of a great circle give its length and its distances


def _bezier(controls, u):
    """The points of the cubic Bezier curve with the given control points (4, 3) at the parameters u, on the sphere."""
    u = np.asarray(u, dtype=float)[:, None]
    v = 1 - u
    point = v ** 3 * controls[0] + 3 * v * v * u * controls[1] + 3 * v * u * u * controls[2] + u ** 3 * controls[3]
    return point / np.linalg.norm(point, axis=1, keepdims=True)


def _great_circle(controls):
    """The pole of the great circle and the angle from the first to the last control point, if the control points of a
    path lie in a plane through the centre of the sphere (the path is an arc of a great circle); else None."""
    start, stop = controls[0], controls[3]
    pole = np.cross(start, stop)
    pole /= np.linalg.norm(pole)
    if np.abs(controls @ pole).max() > 1e-12:
        return None
    return pole, 2 * np.arcsin(min(np.linalg.norm(stop - start) / 2, 1.0))


def _along(controls, t):
    """The points at the fractions t of the length of a path (see ReferenceSurface.paths), from its start.

    The path is the cubic Bezier curve of its control points, projected onto the sphere.  An arc of a great circle is
    followed exactly (by spherical interpolation); any other path is measured along _TABLE pieces.
    """
    t = np.asarray(t, dtype=float)
    arc = _great_circle(controls)
    if arc is not None:
        omega = arc[1]
        return (np.sin((1 - t) * omega)[:, None] * controls[0] + np.sin(t * omega)[:, None] * controls[3]) / np.sin(
            omega)
    u = np.linspace(0, 1, _TABLE + 1)
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(_bezier(controls, u), axis=0), axis=1))])
    return _bezier(controls, np.interp(t * run[-1], run, u))


def _path_length(controls):
    """The length of a path on the unit sphere."""
    arc = _great_circle(controls)
    if arc is not None:
        return float(arc[1])
    return float(np.linalg.norm(np.diff(_bezier(controls, np.linspace(0, 1, _TABLE + 1)), axis=0), axis=1).sum())


def _path_distances(controls, points):
    """The angular distances of points on the unit sphere to a path, for the points whose nearest point on the path
    lies between its ends; inf for the others (nearer to an end, which lies on the circle of a hole).  Distances beyond
    0.5 may come out as inf too: reference_surface needs them up to about 0.25."""
    arc = _great_circle(controls)
    if arc is not None:
        (pole, omega), start = arc, controls[0]
        side = points @ pole
        turn = np.arctan2(points @ np.cross(pole, start), points @ start)
        return np.where((turn >= 0) & (turn <= omega), np.arcsin(np.clip(np.abs(side), 0, 1)), np.inf)
    from scipy.spatial import cKDTree
    dense = _bezier(controls, np.linspace(0, 1, _TABLE + 1))
    middle = dense.mean(axis=0)
    middle /= np.linalg.norm(middle)
    reach = np.arccos(np.clip(dense @ middle, -1, 1)).max() + 0.5
    near = np.flatnonzero(points @ middle > np.cos(min(reach, np.pi)))  # the others are further than 0.5 away
    chord, nearest = cKDTree(dense).query(points[near], distance_upper_bound=2 * np.sin(0.25))
    distance = np.full(len(points), np.inf)
    distance[near] = np.where((nearest > 0) & (nearest < _TABLE), 2 * np.arcsin(np.minimum(chord / 2, 1)), np.inf)
    return distance


def _path_points(reference, paths, t):
    """The points at the fractions t of some paths of the chain (0 where the path leaves its hole)."""
    paths, t = np.asarray(paths), np.asarray(t, dtype=float)
    points = np.empty((len(paths), 3))
    for j in np.unique(paths):
        points[paths == j] = _along(reference.paths[j], t[paths == j])
    return points


def _segment_points(reference, segment, frac):
    """The points at the fractions frac of the segments segment of the boundary of a reference surface."""
    is_hole, index, start, span = _segment_table(reference.genus)
    param = start[segment] + frac * span[segment]
    hole = is_hole[segment]
    points = np.empty((len(segment), 3))
    points[hole] = _hole_points(reference, index[segment[hole]], param[hole])
    points[~hole] = _path_points(reference, index[segment[~hole]], param[~hole])
    return points


def _distinct(values, period=None):
    """Sorted sample positions along a circle (angles with the given period) or a path, those closer than 1e-9 to the
    one before them (around the circle) dropped."""
    values = np.sort(np.asarray(values, dtype=float))
    if len(values) > 1:
        apart = np.diff(values, append=values[0] + period if period else np.inf) > 1e-9
        values = values[apart] if apart.any() else values[:1]
    return values


def _filled(values, widest, period=None):
    """Sorted sample positions along a circle (angles with the given period) or a path (fractions between its ends 0
    and 1, which are not among them), with evenly spaced ones added in every gap wider than widest."""
    ends = np.concatenate([values, [values[0] + period]]) if period else np.concatenate([[0.0], values, [1.0]])
    gaps = np.diff(ends)
    more = np.ceil(gaps / widest).astype(np.int64) - 1
    fill = np.concatenate([ends[k] + gaps[k] * np.arange(1, m + 1) / (m + 1) for k, m in enumerate(more) if m > 0]
                          + [np.zeros(0)])
    return np.sort(np.concatenate([values, fill % period if period else fill]))


def _fibonacci(count):
    """count points spread evenly over the unit sphere, along a Fibonacci spiral."""
    k = np.arange(count) + 0.5
    z = 1 - 2 * k / count
    turn = np.pi * (3 - np.sqrt(5)) * k
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(turn), r * np.sin(turn), z], axis=1)


def _clearance(points, layout, hole_margin, path_margin):
    """How far points on the unit sphere are from the holes and the paths of a reference surface.

    Returns the angular distance of every point to the nearest hole or path, and its slack: the least of its distances
    to every hole and path, less the margin that this hole or path keeps clear around it.  A path counts only where the
    nearest point on it lies between its ends.
    """
    to_holes = np.arccos(np.clip(points @ layout.centers.T, -1, 1)) - layout.radius
    distance, slack = to_holes.min(axis=1), (to_holes - hole_margin).min(axis=1)
    for controls, margin in zip(layout.paths, path_margin):
        to_path = _path_distances(controls, points)
        distance, slack = np.minimum(distance, to_path), np.minimum(slack, to_path - margin)
    return distance, slack


class _Layout(NamedTuple):
    """Where the holes and the chain of a reference surface lie, see ReferenceSurface."""

    centers: np.ndarray
    east: np.ndarray
    north: np.ndarray
    radius: float
    paths: np.ndarray


def _path_controls(centers, east, radius):
    """The control points of the paths of the chain, from the east end of every hole to the west end of the next one,
    leaving and entering the circles straight away from and towards their centres."""
    cos, sin = np.cos(radius), np.sin(radius)
    start, stop = cos * centers[:-1] + sin * east[:-1], cos * centers[1:] - sin * east[1:]
    out, into = cos * east[:-1] - sin * centers[:-1], cos * east[1:] + sin * centers[1:]
    reach = np.linalg.norm(stop - start, axis=1, keepdims=True) / 3
    return np.stack([start, start + reach * out, stop - reach * into, stop], axis=1)


def default_rows(genus):
    """How many rows of holes :func:`reference_surface` uses for a genus by default: 1 up to genus 10, 2 beyond.

    Every part of a hyperbolic surface is near its cut (its meridians and the chain), within about 1 for those of
    :func:`net`.  Drawn on the sphere at an even scale, that is about 50 degrees at genus 2, 35 at genus 4 and 23 at
    genus 7 to 10, while one row of holes on the equator leaves the poles 90 degrees away.  Several rows spread the
    holes and the chain over the sphere, and the holes get larger.  But measured on the simple lattices of genus 4 to 10
    (the spread of the areas of the tiles and of the lengths of the edges, the distances between neighbouring sites),
    two rows help about as many lattices as they harm (R9.2: the spread of the areas from 5% to 95% halves; R8.1: it
    more than doubles), and their tubes stand in front of the sphere from many sides.  So one row stays the default
    as far as the lattices were checked.
    """
    return 1 if genus <= 10 else 2


def _layout(genus, rows, longitudes, radius):
    """The centres of the holes, their east and north, their radius and the paths of the chain; see
    reference_surface."""
    n_holes = 2 * genus
    if longitudes is not None or rows == 1:
        if longitudes is None:
            spread = min(np.pi / (2 * genus), 0.5)  # half the angle between the centres of A_k and B_k
            middle = 2 * np.pi * (np.arange(genus) + 0.5) / genus - np.pi
            longitudes = np.stack([middle - spread, middle + spread], axis=1).ravel()
        longitudes = np.asarray(longitudes, dtype=float)
        if longitudes.shape != (n_holes,):
            raise ValueError(f"[hypertiling] Error: longitudes must give the {n_holes} centres of the holes.")
        gaps = np.diff(np.append(longitudes, longitudes[0] + 2 * np.pi))  # from every hole to the next, B_g to A_1 last
        if radius is None:
            radius = (longitudes[1] - longitudes[0]) / 4
        if not (radius > 0 and (gaps > 2 * radius).all() and radius < np.pi / 2):
            raise ValueError("[hypertiling] Error: the holes must not overlap: radius must be positive and the "
                             "longitudes increasing, more than 2 radius apart, also from the last around to the first.")
        zero = np.zeros(n_holes)
        centers = np.stack([np.cos(longitudes), np.sin(longitudes), zero], axis=1)
        north = np.tile([0.0, 0.0, 1.0], (n_holes, 1))
        east = np.stack([-np.sin(longitudes), np.cos(longitudes), zero], axis=1)
    else:
        # A spiral of `rows` turns eastwards around the sphere, from the latitude top down to -top.  The pairs are
        # spaced evenly along it, as on the equator for one row.
        top = np.pi / 2 * (1 - 1 / rows)
        theta = np.linspace(0, 2 * np.pi * rows, 1024 * rows + 1) - np.pi
        lat = top * (1 - (theta + np.pi) / (np.pi * rows))
        guide = np.stack([np.cos(lat) * np.cos(theta), np.cos(lat) * np.sin(theta), np.sin(lat)], axis=1)
        run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(guide, axis=0), axis=1))])
        spread = min(run[-1] / (4 * genus), 0.5)
        middle = (2 * np.arange(genus) + 1) * run[-1] / (2 * genus)
        at = np.stack([middle - spread, middle + spread], axis=1).ravel()
        centers = np.stack([np.interp(at, run, guide[:, i]) for i in range(3)], axis=1)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        if radius is None:
            radius = spread / 3  # smaller than in one row: the tubes stand out of the sphere in all directions
        pole = np.cross(centers[0::2], centers[1::2])
        north = np.repeat(pole / np.linalg.norm(pole, axis=1, keepdims=True), 2, axis=0)
        east = np.cross(north, centers)
        apart = np.arccos(np.clip(centers @ centers.T, -1, 1)) + np.eye(n_holes) * np.pi
        if not (0 < radius < np.pi / 2 and (apart > 2 * radius).all()):
            raise ValueError("[hypertiling] Error: the holes must not overlap: radius must be positive and less than "
                             "half the angle between any two of them.")
    radius = float(radius)
    layout = _Layout(centers, east, north, radius, _path_controls(centers, east, radius))
    problem = _layout_problem(layout)
    if problem:
        raise ValueError(f"[hypertiling] Error: the holes and the chain do not fit: {problem}; choose another radius, "
                         f"longitudes or number of rows.")
    return layout


def _layout_problem(layout):
    """Why the paths of a layout bend too sharply or come too close to the holes or to each other, or None.

    A path must bend gently, by at most 30 degrees between 64 points evenly spaced along it, and its Bezier curve must
    keep further than 1/2 from the centre of the sphere: else its projection onto the sphere swings round (when its
    ends lie far apart) and the triangulation of reference_surface would not keep it as edges.
    """
    n_paths = len(layout.paths)
    t = np.linspace(0, 1, 65)[1:-1]
    along = [_along(controls, t) for controls in layout.paths]
    for j, controls in enumerate(layout.paths):
        u = np.linspace(0, 1, 257)[:, None]
        curve = ((1 - u) ** 3 * controls[0] + 3 * (1 - u) ** 2 * u * controls[1] + 3 * (1 - u) * u ** 2 * controls[2]
                 + u ** 3 * controls[3])
        steps = np.diff(_along(controls, np.linspace(0, 1, 65)), axis=0)
        steps /= np.linalg.norm(steps, axis=1, keepdims=True)
        if np.linalg.norm(curve, axis=1).min() < 0.5 or ((steps[1:] * steps[:-1]).sum(axis=1) < np.cos(
                np.pi / 6)).any():
            return f"path {j} bends too sharply"
    for j, points in enumerate(along):
        to_holes = np.arccos(np.clip(points @ layout.centers.T, -1, 1))
        own = np.zeros(len(layout.centers), dtype=bool)
        own[[j, j + 1]] = True
        if (to_holes[:, own] < layout.radius - 1e-9).any() or (to_holes[:, ~own] < 1.5 * layout.radius).any():
            return f"path {j} runs into a hole"
        for i in range(j + 1, n_paths):
            if np.linalg.norm(points[:, None] - along[i][None], axis=2).min() < layout.radius:
                return f"paths {j} and {i} come close"
    return None


_COARSE = 0.08  # the spacing of the points of a reference surface far from its holes and its chain


def reference_surface(genus, *, radius=None, longitudes=None, rows=None, spacing=None, samples=None):
    """The unit sphere with 2g round holes, cut open along a chain of paths into a disk.

    The holes come in g pairs, A_k next to B_k.  In one row, they are spaced evenly around the equator, and the chain
    runs eastwards along it from A_1 to B_g.  In several rows, they are spaced evenly along a spiral that winds
    eastwards around the sphere that many times, from the north down to the south; the loop of every pair runs along
    the great circle through its holes, and the paths between the pairs follow the spiral.  See :class:`ReferenceSurface`.  The
    sphere is triangulated through points along the circles of the holes and along the chain, evenly spaced or as given,
    and points spread along Fibonacci spirals elsewhere, as densely near the holes and the chain and more sparsely
    further away.  Their convex hull is a triangulation of the sphere that keeps the circles and the chain as edges,
    because the other points keep clear of them.  Without the triangles inside the holes and cut along the chain, it is
    a disk, which :func:`floater` maps onto the unit disk.

    Parameters
    ----------
    genus : int
        The number g >= 1 of pairs of holes.
    radius : float, optional
        The angular radius of the holes.  By default a quarter of the angle between the centres of A_k and B_k.
    longitudes : array_like of float, shape (2g,), optional
        For holes in one row on the equator: the longitudes of their centres, increasing and less than 2 pi apart from
        first to last.  Neighbouring holes, also B_g and A_1 around the back, must keep more than 2 radius apart.
    rows : int, optional
        How many times the chain winds around the sphere, by default :func:`default_rows` of the genus; ignored with
        longitudes.  The pairs are spaced evenly along it, with as much between B_k and A_(k + 1) as between the
        centres of A_k and B_k, which is at most 1.
    spacing : float, optional
        The angular spacing of the points along the circles and the chain (unless samples are given), and of the points
        nearest to them.  By default 1/32 of the circumference of a hole, at most 0.04.
    samples : tuple of two array_like, optional
        The points along the boundary of the disk, in place of evenly spaced ones: the segments they lie on and their
        fractions along these segments, from 0 at the start of a segment towards 1 at its end, as :func:`sphere_part`
        finds them for the vertices along the boundary of a net.  A point on a path counts for both sides of it.  The
        ends of the paths are added if missing, and so are evenly spaced points in every gap wider than pi / 4 on a
        circle or 0.25 along a path: the triangulation needs them to keep the circles and the chain as edges.

    Returns
    -------
    ReferenceSurface

    Raises
    ------
    ValueError
        If genus or rows is not an integer >= 1, radius or spacing is out of range, the holes overlap, a path comes
        close to a hole or another path, or samples are not on the boundary.

    Examples
    --------
    >>> ref = reference_surface(2)
    >>> len(ref.segments), len(ref.intervals), bool(np.allclose(np.linalg.norm(ref.points, axis=1), 1))
    (12, 13, True)
    >>> bool(np.allclose(reference_surface(5, rows=2).centers[:, 2], 0))  # in two rows, off the equator
    False
    """
    genus = _at_least(genus, 1, "genus")
    rows = default_rows(genus) if rows is None else _at_least(rows, 1, "rows")
    n_holes, n_paths = 2 * genus, 2 * genus - 1
    layout = _layout(genus, rows, longitudes, radius)
    radius = layout.radius
    if spacing is None:
        spacing = min(0.04, 2 * np.pi * np.sin(radius) / 32)
    if not 0 < spacing <= _COARSE:
        raise ValueError(f"[hypertiling] Error: spacing must lie between 0 and {_COARSE}.")
    spacing = float(spacing)
    is_hole, index, start, span = _segment_table(genus)
    arc = np.array([_path_length(controls) for controls in layout.paths])  # the length of every path
    length = np.where(is_hole, -span * np.sin(radius), arc[np.minimum(index, n_paths - 1)])
    intervals = 2 * np.pi * np.concatenate([[0.0], np.cumsum(length)]) / length.sum()

    # The samples along the circles and the paths: evenly spaced ones, or the given ones with the ends of every path.
    junctions = [[0.0] * (h < n_holes - 1) + [np.pi] * (h > 0) for h in range(n_holes)]  # where paths leave, arrive
    if samples is None:
        n_circle = max(16, 2 * int(np.ceil(np.pi * np.sin(radius) / spacing)))  # even: 0 and pi among them
        angles = [np.pi * (2 * np.arange(n_circle) / n_circle) for _ in range(n_holes)]
        steps = np.maximum(1, np.ceil(arc / spacing).astype(np.int64))
        fractions = [np.arange(1, m) / m for m in steps]
    else:
        segment, frac = (np.asarray(x) for x in samples)
        if (segment.shape != frac.shape or segment.ndim != 1 or not np.issubdtype(segment.dtype, np.integer)
                or (len(segment) and (segment.min() < 0 or segment.max() >= len(is_hole)))
                or not ((frac >= 0) & (frac < 1)).all()):
            raise ValueError(f"[hypertiling] Error: samples must be two arrays of the same length: segments from 0 to "
                             f"{len(is_hole) - 1} and fractions from 0 to below 1.")
        param = start[segment] + frac * span[segment]
        on_hole, on_path = is_hole[segment], ~is_hole[segment]
        angles, fractions = [], []
        for h in range(n_holes):
            a = np.concatenate([junctions[h], param[on_hole & (index[segment] == h)] % (2 * np.pi)])
            angles.append(_filled(_distinct(a, 2 * np.pi), np.pi / 4, 2 * np.pi))
        for j in range(n_paths):
            t = param[on_path & (index[segment] == j)]
            fractions.append(_filled(_distinct(t[(t > 1e-9) & (t < 1 - 1e-9)]), 0.25 / arc[j]))
    angles = [a % (2 * np.pi) for a in angles]

    # The points: the centres of the holes (gone with the triangles inside the holes), the circles, the insides of the
    # paths, and Fibonacci points at spacing, 2 spacing, ... further and further away from them.  Every hole and path
    # keeps a margin clear: 0.7 times its widest gap between samples, or 0.7 spacing.  Then the smallest cap through
    # two neighbouring samples of a path, and the cap through the centre of a hole and two neighbouring samples on its
    # circle, are empty; so these samples are neighbours in the Delaunay triangulation.
    counts = np.cumsum([n_holes] + [len(a) for a in angles] + [len(t) for t in fractions])
    circles = [np.arange(counts[h], counts[h + 1]) for h in range(n_holes)]
    inner = [np.arange(counts[n_holes + j], counts[n_holes + j + 1]) for j in range(n_paths)]
    widest = [np.diff(a, append=a[0] + 2 * np.pi).max() for a in angles]  # the widest gap on every circle
    hole_margin = np.array([0.7 * max(spacing, 2 * np.sin(radius) * np.sin(w / 2)) for w in widest])
    path_margin = np.array([0.7 * max(spacing, np.diff(np.concatenate([[0.0], t, [1.0]])).max() * length)
                            for t, length in zip(fractions, arc)])
    from scipy.spatial import ConvexHull, cKDTree
    spread_out, level, near = [], spacing, 0.0
    far = 0.7 * spacing + 3 * spacing
    while True:
        cloud = _fibonacci(int(np.ceil(4 * np.pi / (np.sqrt(3) / 2 * level ** 2))))
        distance, slack = _clearance(cloud, layout, hole_margin, path_margin)
        coarsest = 2 * level > _COARSE
        cloud = cloud[(slack >= 0) & (distance >= near) & ((distance < far) | coarsest)]
        if spread_out and len(spread_out[-1]) and len(cloud):  # where two levels meet, keep their points apart
            cloud = cloud[cKDTree(spread_out[-1]).query(cloud)[0] >= level / 4]
        spread_out.append(cloud)
        if coarsest:
            break
        level *= 2
        near, far = far, far + 3 * level
    points = np.concatenate(
        [layout.centers]
        + [_hole_points(layout, np.full(len(a), h), a) for h, a in enumerate(angles)]
        + [_along(layout.paths[j], t) for j, t in enumerate(fractions)]
        + spread_out)
    angle = np.full(len(points), np.nan)  # the angle of every point on a circle
    t_of = np.full(len(points), np.nan)  # the fraction of every point along its path, the ends of the path included
    for ids, a in zip(circles, angles):
        angle[ids] = a
    paths = []  # the points along every path, from end to end
    for j, (ids, t) in enumerate(zip(inner, fractions)):
        east, west = circles[j][0], circles[j + 1][np.flatnonzero(angles[j + 1] == np.pi)[0]]
        t_of[ids], t_of[east], t_of[west] = t, 0.0, 1.0
        paths.append(np.concatenate([[east], ids, [west]]))

    # The convex hull of points on a sphere is their spherical Delaunay triangulation.
    hull = ConvexHull(points)
    triangles = hull.simplices.astype(np.int64)
    p = points[triangles]
    turned = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])) < 0
    triangles[turned] = triangles[turned][:, ::-1]  # counterclockwise as seen from outside
    mesh = _triangulation(triangles)
    if len(hull.vertices) != len(points) or len(mesh.edges) != 3 * len(points) - 6:
        raise RuntimeError("[hypertiling] Error: internal error: the points of the reference surface do not "
                           "triangulate the sphere.")
    hole_edge = np.full(len(mesh.edges), -1, dtype=np.int64)
    path_edge = np.full(len(mesh.edges), -1, dtype=np.int64)
    for h, ids in enumerate(circles):
        found = _edges_between(mesh.edges, len(points), ids, np.roll(ids, -1))
        if (found < 0).any():
            raise RuntimeError("[hypertiling] Error: internal error: the triangulation of the reference surface misses "
                               "a piece of the circle of a hole.")
        hole_edge[found] = h
    for j, ids in enumerate(paths):
        found = _edges_between(mesh.edges, len(points), ids[:-1], ids[1:])
        if (found < 0).any():
            raise RuntimeError("[hypertiling] Error: internal error: the triangulation of the reference surface misses "
                               "a piece of the chain.")
        path_edge[found] = j

    # Cut along the circles and the chain, and drop the triangles inside the holes (those at their centres).
    cut_open = _cut(mesh, _rotation(mesh), (hole_edge >= 0) | (path_edge >= 0))
    keep = (cut_open.origin[cut_open.triangles] >= n_holes).all(axis=1)
    used = np.unique(cut_open.triangles[keep])
    renumber = np.full(len(cut_open.origin), -1, dtype=np.int64)
    renumber[used] = np.arange(len(used))
    loops = [loop for loop in cut_open.boundary if keep[loop[0] // 3]]
    if len(loops) != 1:
        raise RuntimeError("[hypertiling] Error: internal error: the reference surface is not cut open into a disk.")
    loop = loops[0]
    corner = cut_open.triangles.ravel()
    sides = loop - loop % 3 + (loop + 1) % 3  # where each side ends
    u, w = cut_open.origin[corner[loop]], cut_open.origin[corner[sides]]
    edge = mesh.tri_edges.ravel()[loop]
    code_of = {label: s for s, label in enumerate(segment_labels(genus))}
    code = np.empty(len(loop), dtype=np.int64)
    for k in range(len(loop)):
        h, j = hole_edge[edge[k]], path_edge[edge[k]]
        if h >= 0:
            on_left = (points[u[k]] + points[w[k]]) @ layout.north[h] > 0  # the north half of the circle
            part = "all" if h in (0, n_holes - 1) else ("left" if on_left else "right")
            code[k] = code_of["hole", h, part]
        else:
            code[k] = code_of["path", j, "left" if t_of[w[k]] > t_of[u[k]] else "right"]
    starts = np.flatnonzero(code != np.roll(code, 1))
    first = starts[np.flatnonzero(code[starts] == 0)[0]]
    starts = np.sort((starts - first) % len(loop))
    if np.roll(code, -first)[starts].tolist() != list(range(len(is_hole))):
        raise RuntimeError("[hypertiling] Error: internal error: the boundary of the reference surface is not in the "
                           "order of the chain.")
    boundary = renumber[np.roll(corner[loop], -first)]
    origin = cut_open.origin[used]  # the centres of the holes, points 0 to 2g - 1, are no longer among them

    # Every segment on its interval, every vertex at its share of the segment: its angle or fraction along it.
    segment = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, len(loop))))
    at = origin[boundary]
    frac = np.where(is_hole[segment], ((start[segment] - angle[at]) % (2 * np.pi)) / -span[segment],
                    (t_of[at] - start[segment]) / span[segment])
    alpha = intervals[segment] + frac * np.diff(intervals)[segment]
    triangles = renumber[cut_open.triangles[keep]]
    corners = points[origin[triangles]]
    lengths = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
    xy = floater(triangles, lengths, _corner_angles(0, lengths), boundary,
                 np.stack([np.cos(alpha), np.sin(alpha)], axis=1))
    return ReferenceSurface(genus, layout.centers, layout.east, layout.north, radius, layout.paths, intervals,
                            points[n_holes:], triangles, origin - n_holes, boundary, starts, xy)


# --- the net on the sphere ---------------------------------------------------------------------------------------


class SpherePart(NamedTuple):
    """The surface of a lattice cut along the meridians of its handles, drawn on the unit sphere with 2g holes, made
    by :func:`sphere_part`.

    The vertices of the net (the surface cut open into a disk, see :class:`Net`) go onto the reference surface (see
    :class:`ReferenceSurface`): every segment of the boundary onto the same segment there, each vertex at its share of
    the length of the segment.  The copies of a meridian of handle k become the circles of the holes A_k and B_k, and
    the two sides of every path of the chain come together again on the chain of the reference surface.  So the drawing
    is one of the surface cut along its meridians only, a sphere with 2g holes; the handles that glue A_k to B_k come on
    top.

    Attributes
    ----------
    net : Net
        The net that is drawn.
    reference : ReferenceSurface
        The sphere with holes it is drawn on.  Its boundary has a vertex wherever the net has one.
    xy : ndarray of float64, shape (M, 2)
        The vertices of the net in the unit disk, mapped by :func:`floater` with the intrinsic angles and lengths (and
        weights changed to even out the cover of the sphere, see :func:`sphere_part`), but with the boundary on the
        intervals of the reference surface (unlike ``net.xy``, which follows the lengths of the net).
    xyz : ndarray of float64, shape (M, 3)
        Every vertex of the net on the unit sphere, outside the holes: the vertices inside the net through the disk of
        the reference surface, and those on its boundary right where their segment puts them.  The copies of a vertex
        on the chain coincide; the copies of a vertex on the meridian of handle k lie on the circles of A_k and B_k.
    hole : ndarray of int64, shape (M,)
        For every vertex on the circle of a hole, the hole, numbered along the chain: A_1 = 0, B_1 = 1, ...,
        B_g = 2g - 1.  -1 for every other vertex.
    angle : ndarray of float64, shape (M,)
        Where these vertices lie on their circle, as the angle in [0, 2 pi) of :class:`ReferenceSurface`; NaN for every
        other vertex.  Where the chain does not stray from the middle of the meridians (see :func:`chain`), every vertex
        of a meridian lies at the angle a on A_k and pi - a on B_k: A_k and B_k are glued like the ends of a tube bent
        into an arch in the plane of the great circle through their centres, without a twist.
    """

    net: Net
    reference: ReferenceSurface
    xy: np.ndarray
    xyz: np.ndarray
    hole: np.ndarray
    angle: np.ndarray

    @property
    def genus(self):
        """The genus of the surface."""
        return self.net.genus


def _net_fractions(net_):
    """The segment and the fraction along it of every vertex along the boundary of a net.

    Vertex boundary[i] starts a side in the segment, and its fraction is its share of the intrinsic length of the
    segment, from 0 at the start of the segment.  The boundary goes all the way around A_1 and B_g, which the chain
    meets only once.  For genus g >= 2, the fractions there run in two halves, split at the copy of the vertex where
    the chain leaves B_1 or reaches A_g: that vertex goes to the angle pi on A_1 and 0 on B_g, opposite its copy on
    the other hole of the handle, as for the holes in between.
    """
    mesh, genus, loop = net_.mesh, net_.genus, net_.boundary
    side = mesh.lengths[_edges_between(mesh.edges, len(mesh.kind), net_.origin[loop], net_.origin[np.roll(loop, -1)])]
    ends = np.append(net_.segments, len(loop))
    segment = np.repeat(np.arange(len(net_.segments)), np.diff(ends))
    knots = {}
    if genus > 1:
        knots = {0: net_.chain.paths[1].vertices[0], 4 * genus - 2: net_.chain.paths[2 * genus - 3].vertices[-1]}
    frac = np.empty(len(loop))
    for s in range(len(net_.segments)):
        lo, hi = ends[s], ends[s + 1]
        run = np.concatenate([[0.0], np.cumsum(side[lo:hi])])  # from the start of the segment to its vertices and end
        if s in knots:
            k = np.flatnonzero(net_.origin[loop[lo:hi]] == knots[s])[0]  # the knot is k sides into the segment
            frac[lo:hi] = np.where(np.arange(hi - lo) < k, run[:-1] / run[k] / 2,
                                   0.5 + (run[:-1] - run[k]) / (run[-1] - run[k]) / 2)
        else:
            frac[lo:hi] = run[:-1] / run[-1]
    return segment, frac


def _barycentric(points, corners):
    """The barycentric coordinates of points (..., 2) in triangles with the given corners (..., 3, 2)."""
    a = corners[..., 0, :]
    u, v, w = corners[..., 1, :] - a, corners[..., 2, :] - a, points - a
    area = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    b = (w[..., 0] * v[..., 1] - w[..., 1] * v[..., 0]) / area
    c = (u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0]) / area
    return np.stack([1 - b - c, b, c], axis=-1)


_INSIDE = 1e-9  # a point lies in a triangle if no barycentric coordinate is below -_INSIDE (rounding stays far above)


def _walk(xy, triangles, neighbors, points, current, steps=10000):
    """Walk from the triangles current towards the points through a triangulated convex polygon.

    Every step crosses an edge of the triangle that has the point on its other side (one where the barycentric
    coordinate of the opposite corner is negative) into the triangle there, chosen at random among such edges.  Chosen
    at random, the walk ends with probability one, even where always taking the most negative coordinate would go round
    in circles (Devillers, Pion and Teillaud 2002).  It stops where the point lies in the triangle, or where every edge
    the point lies beyond is on the boundary: then the point is outside, by no more than a rounding error for the
    points of this module.  neighbors[t, i] is the triangle across the edge from corner i to corner i + 1 of triangle
    t, or -1 on the boundary.  Returns the triangles reached.
    """
    current = current.copy()
    active = np.arange(len(points))
    rng = np.random.default_rng(0)
    for _ in range(steps):
        bary = _barycentric(points[active], xy[triangles[current[active]]])
        ahead = neighbors[current[active]][:, [1, 2, 0]]  # the triangle across the edge opposite every corner
        open_ = (bary < -_INSIDE) & (ahead >= 0)
        across = np.where(open_, rng.random(bary.shape), -1.0).argmax(axis=1)
        rows = np.arange(len(active))
        moving = open_[rows, across]
        current[active[moving]] = ahead[rows, across][moving]
        active = active[moving]
        if not len(active):
            return current
    raise RuntimeError("[hypertiling] Error: internal error: a walk through a triangulation does not end.")


class _Locator:
    """Finds the triangles of a triangulated convex polygon that points lie in, see _locate; built once for many calls.

    ``neighbors[t, i]`` is the triangle across the edge from corner i to corner i + 1 of triangle t, or -1 on the
    boundary.
    """

    def __init__(self, xy, triangles):
        from matplotlib.tri import TrapezoidMapTriFinder, Triangulation

        self.xy, self.triangles = xy, triangles
        mesh = Triangulation(xy[:, 0], xy[:, 1], triangles)
        self.neighbors = mesh.neighbors
        self._finder = TrapezoidMapTriFinder(mesh)
        self._corner = None
        self._tree = None

    def __call__(self, points):
        xy, triangles = self.xy, self.triangles
        found = np.asarray(self._finder(points[:, 0], points[:, 1]), dtype=np.int64)
        missed = found < 0
        missed[~missed] = _barycentric(points[~missed], xy[triangles[found[~missed]]]).min(axis=1) < -_INSIDE
        if missed.any():
            if self._tree is None:
                from scipy.spatial import cKDTree
                self._corner = np.empty(len(xy), dtype=np.int64)  # a triangle at every vertex
                self._corner[triangles.ravel()] = np.repeat(np.arange(len(triangles)), 3)
                self._tree = cKDTree(xy)
            start = self._corner[self._tree.query(points[missed])[1]]
            found[missed] = _walk(xy, triangles, self.neighbors, points[missed], start)
        weights = np.maximum(_barycentric(points, xy[triangles[found]]), 0)
        return found, weights / weights.sum(axis=1, keepdims=True)


def _locate(xy, triangles, points):
    """The triangle of a triangulated convex polygon that every point lies in, and its barycentric coordinates there.

    The triangles are found by matplotlib's trapezoid map.  A point it misses, one on the boundary or outside it by a
    rounding error, or one that does not lie in the triangle found, walks there from a triangle at the nearest corner
    (see _walk).  Barycentric coordinates below zero are then raised to zero, which moves a point outside onto the
    boundary.
    """
    return _Locator(xy, triangles)(points)


def _plane_areas(corners):
    """The signed areas of triangles in the plane, from their corners (..., 3, 2)."""
    u, v = corners[..., 1, :] - corners[..., 0, :], corners[..., 2, :] - corners[..., 0, :]
    return (u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]) / 2


def _intrinsic_areas(curvature, lengths, angles):
    """The areas of triangles with the given sides and angles: by their angle excess (or defect) on the sphere and the
    hyperbolic plane, by Heron's formula on the Euclidean plane."""
    if curvature:
        return curvature * (angles.sum(axis=1) - np.pi)
    s = lengths.sum(axis=1) / 2
    return np.sqrt(np.maximum(s * (s[:, None] - lengths).prod(axis=1), 0))


def _relax(net_, reference, xy, lengths, angles, iterations):
    """Floater's map of a net, its weights changed so that the net covers the reference surface more evenly.

    Ideally every triangle of the net covers a part of the sphere in proportion to its intrinsic area.  Its area on the
    sphere is about its area in the unit disk times the ratio of areas (in space and in the disk) of the triangle of
    the reference surface under its centroid.  Around every vertex, the triangles together cover too much or too
    little; the scale of the vertex (see :func:`floater`) is then multiplied by the square root of that ratio, so that
    a vertex in a crowded place pulls its neighbours less, and the map is made again.  The weights stay positive, so
    every map is one to one; should rounding fold a triangle all the same, the steps stop there.  Of the maps, the one
    whose triangles have the narrowest spread of these ratios (from 5% to 95%) is returned.
    """
    mesh, triangles, loop = net_.mesh, net_.triangles, net_.boundary
    n_vertices = len(net_.origin)
    target = _intrinsic_areas(mesh.curvature, lengths, angles)
    corners = reference.points[reference.origin[reference.triangles]]
    in_space = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    stretch = in_space / _plane_areas(reference.xy[reference.triangles])
    locator = _Locator(reference.xy, reference.triangles)
    positions, scale = xy[loop], np.ones(n_vertices)
    best = None
    for step in range(iterations + 1):
        p = xy[triangles]
        found, _ = locator(p.mean(axis=1))
        area = _plane_areas(p) * stretch[found]
        ratio = np.log(area / target * (target.sum() / area.sum()))  # 0 where the cover is even
        spread = np.percentile(ratio, 95) - np.percentile(ratio, 5)
        if best is None or spread < best[0]:
            best = (spread, xy)
        if step == iterations:
            break
        cover = np.bincount(triangles.ravel(), weights=np.repeat(area, 3), minlength=n_vertices)
        share = np.bincount(triangles.ravel(), weights=np.repeat(target, 3), minlength=n_vertices)
        scale = scale * np.sqrt(cover / share)
        scale /= np.exp(np.log(scale).mean())  # only the ratios of the weights count
        try:
            xy = floater(triangles, lengths, angles, loop, positions, scale)
        except ValueError:
            break
    return best[1]


def _to_sphere(reference, xy):
    """Points of the unit disk (inside the image of the disk of a reference surface) on the unit sphere.

    Every point goes to the point of the same triangle of the reference surface with the same barycentric coordinates,
    and from there straight out onto the sphere.
    """
    found, weights = _locate(reference.xy, reference.triangles, xy)
    p = np.einsum("ki,kij->kj", weights, reference.points[reference.origin[reference.triangles[found]]])
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def sphere_part(lattice, *, radius=None, longitudes=None, rows=None, spacing=None, relax=16):
    """Draw the surface of a lattice of genus g >= 1, cut along the meridians of its handles, on the unit sphere with
    2g holes.

    The net of the surface (from :func:`net`) and the reference surface with 2g holes (from :func:`reference_surface`)
    are both disks with the same segments along their boundaries.  Both go onto the unit disk by :func:`floater`, with
    every segment on the same arc of the unit circle, as long as its share of the boundary of the reference surface,
    and every vertex at its share of the length of its segment.  The net is mapped with the angles and lengths of its
    triangles in the hyperbolic plane, the reference surface with those of its triangles in space.  Both maps are one
    to one (Floater's theorem), and so is the map from the net to the reference surface that goes through the unit
    disk and back: every vertex inside the net goes to the point of the reference surface over the same point of the
    unit disk, and on to the sphere.  The vertices along the boundary go exactly where their segment puts them: onto the
    circles of the holes and onto the chain.  The reference surface gets a vertex wherever the net has one on the
    boundary, so that the net lies inside the image of the reference surface in the unit disk.

    Mapped this way, the tiles crowd next to the holes and the chain, where most of the area of a hyperbolic surface
    lies, and leave the rest of the sphere to a few large ones.  ``relax`` evens this out: it changes the weights of the
    map of the net, again and again, so that every part of the net covers about as much of the sphere as its share of
    the area (see :func:`floater`, ``scale``).  With positive weights, the map stays one to one.

    Parameters
    ----------
    lattice : Net, or anything that :func:`net` takes
        The net to draw, or a lattice (or mesh) to make it from, with the defaults of :func:`net`.
    radius, longitudes, rows, spacing : optional
        Passed on to :func:`reference_surface`.
    relax : int, default 16
        How often to change the weights; 0 for Floater's map with the intrinsic weights.

    Returns
    -------
    SpherePart

    Raises
    ------
    ValueError
        As :func:`net` and :func:`reference_surface` do.

    Examples
    --------
    >>> from hypertiling.pbc import HyperbolicPBCGraph
    >>> part = sphere_part(HyperbolicPBCGraph(3, 8, "R2.1"))
    >>> bool(np.allclose(np.linalg.norm(part.xyz, axis=1), 1)), sorted(set(part.hole.tolist()))
    (True, [-1, 0, 1, 2, 3])
    """
    relax = _at_least(relax, 0, "relax")
    net_ = lattice if isinstance(lattice, Net) else net(lattice)
    mesh, genus, loop = net_.mesh, net_.genus, net_.boundary
    segment, frac = _net_fractions(net_)
    reference = reference_surface(genus, radius=radius, longitudes=longitudes, rows=rows, spacing=spacing,
                                  samples=(segment, frac))
    alpha = reference.intervals[segment] + frac * np.diff(reference.intervals)[segment]
    lengths = mesh.lengths[mesh.tri_edges]
    angles = _corner_angles(mesh.curvature, lengths)
    xy = floater(net_.triangles, lengths, angles, loop, np.stack([np.cos(alpha), np.sin(alpha)], axis=1))
    if relax:
        xy = _relax(net_, reference, xy, lengths, angles, relax)
    inside = np.ones(len(net_.origin), dtype=bool)
    inside[loop] = False
    xyz = np.empty((len(net_.origin), 3))
    xyz[inside] = _to_sphere(reference, xy[inside])
    xyz[loop] = _segment_points(reference, segment, frac)

    is_hole, index, start, span = _segment_table(genus)
    hole = np.full(len(net_.origin), -1, dtype=np.int64)
    angle = np.full(len(net_.origin), np.nan)
    on = is_hole[segment]
    hole[loop[on]], angle[loop[on]] = index[segment[on]], (start[segment] + frac * span[segment])[on] % (2 * np.pi)
    holes = np.flatnonzero(is_hole)  # the vertex at the end of a hole segment starts a path segment
    last = loop[np.append(net_.segments, 0)[holes + 1]]
    hole[last], angle[last] = index[holes], (start[holes] + span[holes]) % (2 * np.pi)
    return SpherePart(net_, reference, xy, xyz, hole, angle)


# --- the handles in space ----------------------------------------------------------------------------------------


class Tube(NamedTuple):
    """A handle of a :class:`SurfaceEmbedding`: a tube that glues the hole A_k of the sphere part to the hole B_k.

    Its axis is an arch in the plane of the great circle through the centres of A_k and B_k (the equator, for holes in
    one row): from the centre of the circle of A_k straight out of the sphere, over to B_k and straight back into the
    centre of its circle.  Its cross-sections are circles around the axis, perpendicular to it.  The point at the angle
    phi on the cross-section at ring j is

        ``axis[j] + radii[j] * (cos(phi) * normal[j] + sin(phi) * up)``,

    where ``up`` is the pole of that great circle (north for both holes) and ``normal[j]`` lies in its plane and points
    to the inside of the arch.  The cross-section at the first ring is the circle of A_k, with phi its angle there (see
    :class:`ReferenceSurface`), and the one at the last ring is the circle of B_k, where phi is the angle pi - phi on
    the circle.  The arch is planar, so this frame is the one that turns least along the axis (it is
    rotation-minimising): the lines phi = const run along the tube without turning around it.

    At both ends the tube flares out into the sphere.  Its axis rises straight out of the hole, and its profile is an
    arc of a circle that leaves the sphere at the rim of the hole tangentially and narrows the tube from the radius of
    the hole to ``radius``, which it keeps along the arch.  So the surface has no edge where the tube meets the sphere.
    Without a flare, the tube keeps the radius of the hole and meets the sphere at a right angle.

    The meridian of the handle is glued back in as the tube.  Its vertex ``vertices[i]`` lies at the angle ``angle[i]``
    on A_k and at the angle pi - (``angle[i]`` + ``twist[i]``) on B_k.  On the tube it runs along the line
    phi = ``angle[i]`` + s ``twist[i]``, where s grows along the tube from 0 to 1.  The twists keep the vertices in
    their cyclic order at every s, so these lines never cross, and they are as small as they can be (the sum of their
    absolute values is the least).  Where the handle is glued without a twist (see :class:`SpherePart`), they are all
    zero.

    Attributes
    ----------
    index : int
        k, for the holes A_k = 2k and B_k = 2k + 1, counted along the chain from 0.
    radius : float
        The radius of the tube along its arch: that of the circles of the holes in space (the sine of their angular
        radius), or less where the tube flares.
    s : ndarray of float64, shape (S,)
        The rings, as fractions of the length of the tube from A_k to B_k (along the profiles of the flares and the
        axis of the arch), increasing from 0 to 1.  They are evenly spaced along the arch and along each flare.
    axis : ndarray of float64, shape (S, 3)
        The centre of the cross-section at every ring.
    normal : ndarray of float64, shape (S, 3)
        The unit vector at every ring in the plane of the arch, perpendicular to the axis, that points to the inside of
        the arch.
    up : ndarray of float64, shape (3,)
        The unit normal of the plane of the arch, the north of A_k and B_k.
    vertices : ndarray of int64, shape (m,)
        The vertices of the meridian (of the mesh), in the order of the meridian.
    angle : ndarray of float64, shape (m,)
        Their angles on A_k, in [0, 2 pi).
    twist : ndarray of float64, shape (m,)
        How far each of them turns around the tube from A_k to B_k.
    radii : ndarray of float64, shape (S,)
        The radius of the cross-section at every ring: that of the holes at the ends, ``radius`` along the arch.
    tangent : ndarray of float64, shape (S, 3)
        The unit tangent of the axis at every ring, in the direction of growing s.
    slope : ndarray of float64, shape (S,)
        How fast the radius changes along the axis there (0 along the arch).
    """

    index: int
    radius: float
    s: np.ndarray
    axis: np.ndarray
    normal: np.ndarray
    up: np.ndarray
    vertices: np.ndarray
    angle: np.ndarray
    twist: np.ndarray
    radii: np.ndarray
    tangent: np.ndarray
    slope: np.ndarray

    def across(self, ring, phi):
        """The unit vectors from the axis to the points at the angles phi on the cross-sections at the rings (indices
        into s), broadcast together."""
        ring, phi = np.broadcast_arrays(np.asarray(ring, dtype=np.int64), np.asarray(phi, dtype=float))
        return np.cos(phi)[..., None] * self.normal[ring] + np.sin(phi)[..., None] * self.up

    def points(self, ring, phi):
        """The points at the angles phi on the cross-sections at the rings (indices into s), broadcast together."""
        ring, phi = np.broadcast_arrays(np.asarray(ring, dtype=np.int64), np.asarray(phi, dtype=float))
        return self.axis[ring] + self.radii[ring][..., None] * self.across(ring, phi)

    def normals(self, ring, phi):
        """The outward unit normals of the tube at the same points as :meth:`points`: away from the axis along the
        arch, and tilted along the axis where the tube flares (at the rims of the holes, the normals of the sphere)."""
        ring, phi = np.broadcast_arrays(np.asarray(ring, dtype=np.int64), np.asarray(phi, dtype=float))
        slope = self.slope[ring][..., None]
        return (self.across(ring, phi) - slope * self.tangent[ring]) / np.sqrt(1 + slope * slope)


def _least_twist(phi_a, phi_b):
    """How far the points of a circle at the angles phi_a turn to get to the angles phi_b, turning the least.

    The points must keep their cyclic order: phi_b, taken in the order of phi_a around the circle, must go once around
    it the same way (an orientation-preserving map of the circle); else a RuntimeError.  Returns twist with
    phi_a + twist = phi_b (mod 2 pi) that keeps the order at every step: phi_a + s twist goes around the circle in the
    order of phi_a for every s between 0 and 1.  Of these, it is the one with the least sum of |twist|.
    """
    a, b = phi_a % (2 * np.pi), phi_b % (2 * np.pi)
    order = np.argsort(a, kind="stable")
    a, b = a[order], b[order]
    step = np.diff(b)
    if ((np.diff(a) <= 0).any() or (step == 0).any() or b[0] == b[-1]
            or np.count_nonzero(step < 0) + (b[0] < b[-1]) != 1):
        raise RuntimeError("[hypertiling] Error: internal error: a handle glues its holes with a reflection, or two "
                           "vertices of its meridian at the same angle.")
    twist = b + 2 * np.pi * np.concatenate([[0], np.cumsum(step < 0)]) - a  # lifted: a and a + twist increase together
    turns = np.round(np.median(twist) / (2 * np.pi)) + np.array([-1, 0, 1])
    best = turns[np.argmin([np.abs(twist - 2 * np.pi * n).sum() for n in turns])]
    result = np.empty_like(twist)
    result[order] = twist - 2 * np.pi * best
    return result


def _hermite(t, p0, m0, p1, m1):
    """Points, velocities and accelerations of the cubic Hermite curve from p0 to p1 with the tangents m0 and m1."""
    t = np.asarray(t, dtype=float)[:, None]
    t2, t3 = t * t, t * t * t
    point = (2 * t3 - 3 * t2 + 1) * p0 + (t3 - 2 * t2 + t) * m0 + (3 * t2 - 2 * t3) * p1 + (t3 - t2) * m1
    velocity = (6 * t2 - 6 * t) * (p0 - p1) + (3 * t2 - 4 * t + 1) * m0 + (3 * t2 - 2 * t) * m1
    acceleration = (12 * t - 6) * (p0 - p1) + (6 * t - 4) * m0 + (6 * t - 2) * m1
    return point, velocity, acceleration


_DENSE = 2048  # how many pieces of the axis of a tube give its length, its curvature and its distances
_AROUND = 64  # how many points around every ring of a tube check that it misses the sphere and the other tubes
_BENT = 0.9  # the most that the radius of a tube may be of the radius of curvature of its axis


def _flare(rho, thin, pieces):
    """The profile of a flare from the rim of a hole of angular radius rho to a tube of radius thin, at pieces + 1
    points: how far along the axis of the hole (from the centre of the sphere), the radius, and the slope (the change of
    the radius along the axis).

    The profile is an arc of the circle that touches the sphere at the rim from outside and the cylinder of radius thin
    around the axis.  Its radius is f = (sin rho - thin) / (1 - sin rho), its centre lies at the distance f along the
    normal of the sphere at the rim, and it turns by pi / 2 - rho, evenly spaced, from the rim to the cylinder.  Returns
    also the length of the arc.
    """
    f = (np.sin(rho) - thin) / (1 - np.sin(rho))
    psi = -np.pi / 2 - rho - (np.pi / 2 - rho) * np.linspace(0, 1, pieces + 1)  # from the centre of the arc
    along = (1 + f) * np.cos(rho) + f * np.sin(psi)
    width = thin + f + f * np.cos(psi)
    width[-1] = thin
    return along, width, -np.tan(psi), f * (np.pi / 2 - rho)


def _tube(part, k, height, rings, flare):
    """The tube of handle k (along the chain) of a sphere part, and its axis at _DENSE + 1 points along the arch.

    The axis rises straight out of the centre of the circle of A_k while the tube flares (see _flare), and then follows
    the cubic Hermite curve to the same point over B_k, with the tangents L c_A and -L c_B, where c_A and c_B are the
    centres of the holes on the sphere; then it returns straight into the centre of the circle of B_k.  So it stays in
    the plane of c_A and c_B, between the two.  L is chosen so that the middle of the axis rises height above the
    sphere.  The flare narrows the tube by the fraction flare of the radius of the holes.  Raises a ValueError if the
    tube is bent too sharply for its radius, comes close to itself or meets the sphere.
    """
    net_, ref = part.net, part.reference
    handle = net_.handles[net_.chain.holes[2 * k, 0]]
    vertices = handle.meridian.vertices
    on = np.full((2, len(net_.mesh.kind)), np.nan)
    for side in (0, 1):
        copies = np.flatnonzero(part.hole == 2 * k + side)
        on[side, net_.origin[copies]] = part.angle[copies]
    angle_a, angle_b = on[:, vertices]
    if np.isnan(angle_a).any() or np.isnan(angle_b).any():
        raise RuntimeError("[hypertiling] Error: internal error: a vertex of a meridian is missing on its holes.")
    twist = _least_twist(angle_a, np.pi - angle_b)

    rho, (c_a, c_b), up = ref.radius, ref.centers[2 * k:2 * k + 2], ref.north[2 * k]
    apart = 2 * np.arcsin(min(np.linalg.norm(c_b - c_a) / 2, 1.0))  # the angle between the centres of the holes
    hole = float(np.sin(rho))
    radius = (1 - flare) * hole
    pieces = max(2, rings // 4) if flare else 0
    lift, width, slope, profile = _flare(rho, radius, pieces) if flare else (
        np.array([np.cos(rho)]), np.array([hole]), np.zeros(1), 0.0)
    base = lift[-1]  # where the arch starts and ends, along the axis of the holes
    rise = max(3 * radius, 1.2 * np.sin(apart / 2)) if height is None else height
    reach = 4 * ((1 + rise) / np.cos(apart / 2) - base)  # then the middle is at 1 + rise
    ends = (base * c_a, reach * c_a, base * c_b, -reach * c_b)
    t = np.linspace(0, 1, _DENSE + 1)
    point, velocity, acceleration = _hermite(t, *ends)
    speed = np.linalg.norm(velocity, axis=1)
    run = np.concatenate([[0.0], np.cumsum((speed[1:] + speed[:-1]) / 2 * np.diff(t))])
    arch, along, _ = _hermite(np.interp(np.linspace(0, 1, rings + 1), run / run[-1], t), *ends)
    along /= np.linalg.norm(along, axis=1, keepdims=True)

    # The rings: up the flare of A_k, along the arch, down the flare of B_k (the arch starts where the flares end).
    flat = np.ones(pieces)
    axis = np.concatenate([lift[:-1, None] * c_a, arch, lift[::-1][1:, None] * c_b])
    tangent = np.concatenate([flat[:, None] * c_a, along, -flat[:, None] * c_b])
    radii = np.concatenate([width[:-1], np.full(rings + 1, radius), width[::-1][1:]])
    slopes = np.concatenate([slope[:-1], np.zeros(rings + 1), -slope[::-1][1:]])
    step = profile / max(pieces, 1)
    length = np.concatenate([step * np.arange(pieces), profile + run[-1] * np.linspace(0, 1, rings + 1),
                             profile + run[-1] + step * np.arange(1, pieces + 1)])
    normal = np.cross(up, tangent)
    tube = Tube(k, radius, length / length[-1], axis, normal, up, vertices, angle_a, twist, radii, tangent, slopes)

    problem = None
    curvature = np.linalg.norm(np.cross(velocity, acceleration), axis=1) / speed ** 3
    few = slice(None, None, 4)  # a quarter of the dense points is enough to see the legs of the arch come close
    far = np.abs(run[few, None] - run[None, few]) > np.pi * radius
    apart = np.linalg.norm(point[few, None] - point[None, few], axis=2)
    ring = tube.points(np.arange(len(tube.s))[:, None], 2 * np.pi * np.arange(_AROUND)[None] / _AROUND)
    if radius * curvature.max() > _BENT:
        problem = "is bent too sharply for its radius"
    elif (apart[far] <= 2 * radius).any():
        problem = "comes too close to itself"
    elif (np.linalg.norm(ring[1:-1], axis=2) <= 1).any():
        problem = "meets the sphere"
    if problem:
        raise ValueError(f"[hypertiling] Error: the tube of handle {k} {problem}; choose another height, or another "
                         f"radius, longitudes or number of rows.")
    return tube, point


def _tubes_problem(tubes, axes):
    """Which two tubes meet, or None.  A tube is the boundary of the points within its radius of its axis (it is bent
    gently and keeps away from itself), so two tubes miss each other where their axes keep further apart than the sum
    of their radii."""
    from scipy.spatial import cKDTree
    trees = [cKDTree(axis) for axis in axes]
    for k in range(len(tubes)):
        for j in range(k):
            if np.isfinite(trees[j].query(axes[k], distance_upper_bound=1.05 * (tubes[j].radius + tubes[k].radius))[
                    0]).any():
                return j, k
    return None


class SurfaceEmbedding(NamedTuple):
    """A lattice drawn on its closed surface in space, a sphere with g handles, made by :func:`embed`.

    The surface cut along the meridians of its handles is drawn on the unit sphere with 2g holes (see
    :class:`SpherePart`), and every meridian is glued back in as a tube from A_k to B_k (see :class:`Tube`).  The
    drawing keeps the rotation system: around every site, the edges leave in the order of its neighbours,
    counterclockwise as seen from outside.

    Attributes
    ----------
    part : SpherePart
        The surface cut along the meridians, drawn on the sphere; ``part.net`` is its net, ``part.reference`` the sphere
        with holes.
    tubes : list of Tube
        The g handles, along the chain: tube k glues A_k to B_k.
    sites : ndarray of float64, shape (n, 3)
        Every site, on the unit sphere.
    edges : ndarray of int64, shape (E, 2)
        The two sites of every edge of the lattice, with the numbers of ``lattice.sides``: the ends of its polyline in
        the mesh, ``part.net.mesh.polylines[e, [0, -1]]``, the same as
        :meth:`~hypertiling.pbc.HyperbolicPBCGraph.get_edges` of the lattice.
    curves : list of ndarray of float64
        Every edge e as a curve in space, of shape (m_e, 3), from ``sites[edges[e, 0]]`` to ``sites[edges[e, 1]]``.  On
        the sphere it is the image of its polyline in the net, exactly, as arcs of great circles between its points:
        the vertices of the mesh, evenly spaced points between them, and the corners where the image bends (where a
        step of the polyline crosses an edge of the reference surface in the unit disk).  So no two curves cross.
        (Points closer than 1e-9 to the one before are left out: near a corner of the reference surface, rounding
        puts the points that its triangles give within about 1e-10 of each other.)
        Where it crosses a meridian, it runs over the handle along the line of the vertex where it crosses, with a
        point on every ring.
    normals : list of ndarray of float64
        For every curve, the outward unit normal of the surface at each of its points, of the same shape as the curve:
        the point itself on the sphere, away from the axis on a tube.  Where a curve passes from the sphere onto a tube,
        on the rim of a hole, the surface has an edge; there it is the unit vector halfway between the normals of the
        sphere and of the tube.  A curve moved a little along its normals stays off the surface, for drawing.
    vertices : ndarray of float64, shape (V, 3)
        The vertices of a triangle mesh of the surface: the points of the reference surface, the midpoints added where
        its triangles are split (see triangles), then a grid on every tube, ring by ring.
    triangles : ndarray of int64, shape (T, 3)
        Its triangles, all counterclockwise as seen from outside: first those on the sphere, then those of the tubes.
        On the sphere, they are those of the reference surface, closed along the chain, except where the edge of a
        tile crosses one: that one is split in four at the midpoints of its sides, and so on (see ``tile_splits`` of
        :func:`embed`), which keeps it flat.  On a tube, they join its rings.  The first and last rings lie on the
        polygons that the reference surface has on the circles of the holes, so the tubes close the holes without a
        gap.
    site : ndarray of int64, shape (T,)
        The site whose tile every triangle lies in (at its centroid; on a tube, the tile next to the meridian on the
        side of A_k for the first half of the tube and on the side of B_k for the second half).
    meridians : list of ndarray of float64
        The meridians in space, as closed curves around the middle of the tubes (the first point repeated at the end).
    """

    part: SpherePart
    tubes: list
    sites: np.ndarray
    edges: np.ndarray
    curves: list
    normals: list
    vertices: np.ndarray
    triangles: np.ndarray
    site: np.ndarray
    meridians: list

    @property
    def genus(self):
        """The genus of the surface."""
        return self.part.genus


def _simple_problem(mesh):
    """Why the lattice of a mesh is not simple (a loop, or two sites joined twice), or None."""
    ends = np.sort(mesh.polylines[:, [0, -1]], axis=1)
    if (ends[:, 0] == ends[:, 1]).any():
        return "an edge joins a site to itself"
    if len(np.unique(ends, axis=0)) < len(ends):
        return "two sites share more than one edge"
    return None


_ROUNDS = 64  # how often _segment_images halves the gaps between points that are not in neighbouring triangles
_GAP = 1e-12  # a gap between points of a segment (a fraction of it) that _segment_images takes as no gap
_SLACK = 1e-9  # how far beyond an end of an edge (a fraction of it) a crossing still counts as one at that end
_TINY = 1e-9  # points of a curve on the sphere closer than this to the one before are dropped


def _segment_images(part, start, stop, samples):
    """The images on the sphere of straight segments in the unit disk, inside the net, as points along each.

    A sphere part maps a point of the unit disk to the point of the reference surface over it, linearly in every
    triangle of the reference surface, and from there straight out onto the sphere.  So the image of a straight segment
    is a chain of arcs of great circles, with corners where the segment crosses an edge of a triangle.  These corners
    are found by locating evenly spaced samples along the segment.  Between two samples in the same triangle, the
    segment crosses no edge; between two samples in neighbouring triangles, it crosses their common edge, if it crosses
    it between them.  Between the ends of the segment and the samples next to them, it crosses no edge if the triangle
    of the sample has the end in it (an end often is a corner of triangles, where locating it would not tell which).
    Every other gap gets a sample in the middle, until there are none left or they are narrower than 1e-12 (where the
    segment runs through a corner of a triangle, which then is a corner of the image too).  A crossing that misses the
    common edge by a rounding error, next to an end of it, counts as one at that end.

    Returns points, the corners and samples - 1 evenly spaced points of every segment (not its ends) on the sphere, in
    order along every segment and segment by segment, none closer than 1e-12 (as a fraction of the segment) to the one
    before or to an end; t, where each lies on its segment, from 0 at its start to 1 at its stop; and starts, where the
    points of every segment start in points.  Drawn as arcs of great circles from one to the next (and from and to the
    ends of the segment), they are the image of the segment, exactly (up to rounding).
    """
    ref = part.reference
    locator = _Locator(ref.xy, ref.triangles)
    n_segments, d = len(start), stop - start
    base = np.arange(1, samples) / samples
    seg, t = np.repeat(np.arange(n_segments), len(base)), np.tile(base, n_segments)
    tri, weights = locator(start[seg] + t[:, None] * d[seg])
    even = np.ones(len(seg), dtype=bool)  # the evenly spaced samples, which are drawn; the others only locate
    corners = ref.points[ref.origin[ref.triangles]]  # the corners of every triangle in space

    def crossings(seg, t, tri):
        """For consecutive samples of the same segment: whether they cross a common edge in between, which, where."""
        same, a, b = seg[1:] == seg[:-1], tri[:-1], tri[1:]
        across = locator.neighbors[a] == b[:, None]
        side = np.argmax(across, axis=1)
        e0 = ref.xy[ref.triangles[a, side]]
        e1 = ref.xy[ref.triangles[a, (side + 1) % 3]]
        edge, dd, off = e1 - e0, d[seg[:-1]], e0 - start[seg[:-1]]
        det = dd[:, 0] * edge[:, 1] - dd[:, 1] * edge[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            at = (off[:, 0] * edge[:, 1] - off[:, 1] * edge[:, 0]) / det
            u = (off[:, 0] * dd[:, 1] - off[:, 1] * dd[:, 0]) / det
        crossed = (same & across.any(axis=1) & (det != 0) & (at >= t[:-1] - _GAP) & (at <= t[1:] + _GAP)
                   & (u >= -_SLACK) & (u <= 1 + _SLACK))
        return same, crossed, side, np.clip(at, t[:-1], t[1:]), np.clip(u, 0, 1)

    def holds(tri, ends):
        """Whether the triangles have the given points in them, up to rounding."""
        return _barycentric(ends, ref.xy[ref.triangles[tri]]).min(axis=1) > -1e-12

    for _ in range(_ROUNDS):
        order = np.lexsort((t, seg))
        seg, t, tri, weights, even = seg[order], t[order], tri[order], weights[order], even[order]
        same, crossed, _, _, _ = crossings(seg, t, tri)
        inner = np.flatnonzero(same & (tri[1:] != tri[:-1]) & ~crossed & (t[1:] - t[:-1] > _GAP))
        first = np.flatnonzero(np.append(True, ~same))  # the sample next to the start of every segment
        last = np.flatnonzero(np.append(~same, True))
        first = first[~holds(tri[first], start[seg[first]]) & (t[first] > _GAP)]
        last = last[~holds(tri[last], stop[seg[last]]) & (1 - t[last] > _GAP)]
        new_seg = np.concatenate([seg[inner], seg[first], seg[last]])
        new_t = np.concatenate([(t[inner] + t[inner + 1]) / 2, t[first] / 2, (t[last] + 1) / 2])
        if not len(new_seg):
            break
        new_tri, new_weights = locator(start[new_seg] + new_t[:, None] * d[new_seg])
        seg, t = np.concatenate([seg, new_seg]), np.concatenate([t, new_t])
        tri, weights = np.concatenate([tri, new_tri]), np.concatenate([weights, new_weights])
        even = np.concatenate([even, np.zeros(len(new_seg), dtype=bool)])
    else:
        raise RuntimeError("[hypertiling] Error: internal error: a segment does not resolve into the triangles it "
                           "crosses.")

    same, crossed, side, at, u = crossings(seg, t, tri)
    k = np.flatnonzero(crossed)
    a = tri[k]
    edge_points = corners[a, side[k]] + u[k, None] * (corners[a, (side[k] + 1) % 3] - corners[a, side[k]])
    drawn = even.copy()
    drawn[:-1] |= same & (tri[1:] != tri[:-1]) & ~crossed  # through a corner: a sample right next to it
    seg = np.concatenate([seg[drawn], seg[k]])
    t = np.concatenate([t[drawn], at[k]])
    points = np.concatenate([np.einsum("ki,kij->kj", weights[drawn], corners[tri[drawn]]), edge_points])
    order = np.lexsort((t, seg))
    seg, t, points = seg[order], t[order], points[order]
    apart = np.append(True, (seg[1:] != seg[:-1]) | (t[1:] - t[:-1] > _GAP)) & (t > _GAP) & (t < 1 - _GAP)
    seg, t, points = seg[apart], t[apart], points[apart]
    return points / np.linalg.norm(points, axis=1, keepdims=True), t, np.searchsorted(seg, np.arange(n_segments))


def _edge_curves(part, tubes, rotation, samples, sites):
    """The edges of the lattice as curves in space, and the normals of the surface along them, see
    SurfaceEmbedding.curves and SurfaceEmbedding.normals."""
    net_, mesh = part.net, part.net.mesh
    path, steps = mesh.polylines, mesh.polyline_edges
    n_edges, m = steps.shape
    # Every step of a polyline in a triangle along it, as the copies of its two ends there.
    triangle = rotation.forward[steps] // 3
    corners, copies = mesh.triangles[triangle], net_.triangles[triangle]
    u = np.take_along_axis(copies, np.argmax(corners == path[:, :-1, None], axis=2)[..., None], axis=2)[..., 0]
    w = np.take_along_axis(copies, np.argmax(corners == path[:, 1:, None], axis=2)[..., None], axis=2)[..., 0]
    points, _, starts = _segment_images(part, part.xy[u].reshape(-1, 2), part.xy[w].reshape(-1, 2), samples)
    starts = starts.reshape(n_edges, m)
    stops = np.append(starts.ravel()[1:], len(points)).reshape(n_edges, m)

    slot = np.full(len(mesh.kind), -1, dtype=np.int64)  # where every vertex of a meridian is in its tube
    for tube in tubes:
        slot[tube.vertices] = np.arange(len(tube.vertices))
    curves, normals = [], []
    for e in range(n_edges):
        pieces, ups, fixed = [], [], []  # the sites, the holes and the tubes stay; see below

        def add(xyz, stays, up=None):
            """Points of the curve; on the sphere (up None) the normal is the point itself."""
            pieces.append(xyz)
            ups.append(xyz / np.linalg.norm(xyz, axis=1, keepdims=True) if up is None else up)
            fixed.extend([stays] * len(xyz))

        add(sites[path[e, 0]][None], True)
        for i in range(m - 1):
            add(points[starts[e, i]:stops[e, i]], False)
            h = part.hole[w[e, i]]
            if h < 0:  # off the meridians: the copies of the vertex are at the same point
                add(part.xyz[w[e, i]][None], False)
                continue
            if part.hole[u[e, i + 1]] != h ^ 1:
                raise RuntimeError("[hypertiling] Error: internal error: an edge of the lattice does not cross a "
                                   "meridian from one of its holes to the other.")
            tube = tubes[h // 2]
            j, ring = slot[path[e, i + 1]], np.arange(len(tube.s))
            phi = tube.angle[j] + tube.s * tube.twist[j]
            over, up = tube.points(ring[1:-1], phi[1:-1]), tube.normals(ring, phi)
            if h % 2:  # from B_k to A_k
                over, up = over[::-1], up[::-1]
            rims = part.xyz[[w[e, i], u[e, i + 1]]]  # on the hole it comes from and on the one it goes to
            rim_up = rims + up[[0, -1]]  # halfway between the normals of the sphere and of the tube
            rim_up /= np.linalg.norm(rim_up, axis=1, keepdims=True)
            add(np.concatenate([rims[:1], over, rims[1:]]), True, np.concatenate([rim_up[:1], up[1:-1], rim_up[1:]]))
        add(points[starts[e, m - 1]:stops[e, m - 1]], False)
        add(sites[path[e, -1]][None], True)
        curve, up, fixed = np.concatenate(pieces), np.concatenate(ups), np.array(fixed)
        # Locating points near a corner of the reference surface rounds them by up to about 1e-10, so the points that
        # several triangles there give can lie within that of each other, in no clear order: drop those.
        close = np.linalg.norm(np.diff(curve, axis=0), axis=1) < _TINY
        keep = fixed | ~(np.append(False, close) | (np.append(close, False) & np.append(fixed[1:], False)))
        curves.append(curve[keep])
        normals.append(up[keep])
    return curves, normals


def _on_polygon(reference, hole, corners, theta):
    """The points at the angles theta on the polygon that the points at the angles corners (sorted) span on the circle
    of a hole: where the rays from the centre of the circle at these angles meet it."""
    center = np.cos(reference.radius) * reference.centers[hole]
    east, north = reference.east[hole], reference.north[hole]
    ext = np.concatenate([[corners[-1] - 2 * np.pi], corners, [corners[0] + 2 * np.pi]])
    k = np.searchsorted(corners, theta, side="right")  # ext[k] <= theta < ext[k + 1]
    lo, hi = ext[k], ext[k + 1]
    out = np.sin(reference.radius) * np.cos((hi - lo) / 2) / np.cos(theta - (lo + hi) / 2)
    return center + out[:, None] * (np.cos(theta)[:, None] * east + np.sin(theta)[:, None] * north)


_FINE_TILES = 0.01  # triangles of the sphere this small (longest side) are not split for sharper tiles: 2-3 pixels


def _sharp_tiles(part, splits):
    """The sphere part of the surface: points, triangles, the site of every triangle and the triangle of the reference
    surface that it lies in.

    The triangles are those of the reference surface, closed along the chain.  A triangle gets the site of the tile at
    its centroid (located in the disk map of the net).  Where the edge of a tile crosses a triangle, the triangle is
    split in four at the midpoints of its sides, and so on, up to splits times, so that the tiles get sharp edges.  The
    splits are flat: the new points lie on the sides of the triangles in space, which the reference surface maps
    linearly onto its triangles in the disk, so a split triangle meets an unsplit neighbour without a gap.

    A triangle counts as crossed if the sites at the centroids of the four triangles it splits into and at three points
    near its corners are not all the same, or (before the first split) if a neighbour has another site at its centroid.
    Without the points near the corners, edges that cut off a corner go unseen, and the area in the wrong tile stops
    halving with every split.  Triangles whose longest side is at most _FINE_TILES are not split: where many small
    tiles crowd together (next to the holes, at high genus), splitting all of them would multiply the triangles many
    times over (R9.2: 18k -> 334k at 3 splits, 185k with the limit) for edges a few pixels sharper.
    """
    net_, mesh, ref = part.net, part.net.mesh, part.reference
    locator = _Locator(part.xy, net_.triangles)

    def sites(xy):
        found, _ = locator(xy.reshape(-1, 2))
        return mesh.site[found].reshape(xy.shape[:-1])

    points, tri, xy = ref.points, ref.origin[ref.triangles], ref.xy[ref.triangles]
    parent = np.arange(len(tri))
    kept_tri, kept_site, kept_parent = [], [], []
    for level in range(splits):
        a, b, c = xy[:, 0], xy[:, 1], xy[:, 2]
        m0, m1, m2 = (a + b) / 2, (b + c) / 2, (c + a) / 2
        children = np.stack([np.stack(corners, axis=1) for corners in ((a, m0, m2), (m0, b, m1), (m2, m1, c),
                                                                       (m0, m1, m2))], axis=1)  # (T, 4, 3, 2)
        near = np.stack([0.9 * a + 0.05 * (b + c), 0.9 * b + 0.05 * (c + a), 0.9 * c + 0.05 * (a + b)], axis=1)
        sample = sites(np.concatenate([children.mean(axis=2), near], axis=1))  # child 3's centroid is the triangle's
        crossed = (sample != sample[:, 3:4]).any(axis=1)
        corner = points[tri]
        size = np.linalg.norm(corner - np.roll(corner, -1, axis=1), axis=2).max(axis=1)
        if level == 0:
            edges = np.sort(np.stack([tri, np.roll(tri, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
            _, edge = np.unique(edges, axis=0, return_inverse=True)
            order = np.argsort(edge.ravel(), kind="stable")
            owner, edge = order // 3, edge.ravel()[order]
            twin = edge[1:] == edge[:-1]  # the two triangles at an edge (one at the rim of a hole)
            x, y = owner[:-1][twin], owner[1:][twin]
            other = sample[x, 3] != sample[y, 3]
            crossed[x[other]] = crossed[y[other]] = True
        crossed &= size > _FINE_TILES
        kept_tri.append(tri[~crossed])
        kept_site.append(sample[~crossed, 3])
        kept_parent.append(parent[~crossed])
        tri, children, parent = tri[crossed], children[crossed], np.repeat(parent[crossed], 4)
        sides = np.sort(np.stack([tri, np.roll(tri, -1, axis=1)], axis=2), axis=2)  # side i joins corners i and i + 1
        pairs, middle = np.unique(sides.reshape(-1, 2), axis=0, return_inverse=True)
        middle = len(points) + middle.reshape(-1, 3)
        points = np.concatenate([points, (points[pairs[:, 0]] + points[pairs[:, 1]]) / 2])
        (a, b, c), (m0, m1, m2) = tri.T, middle.T
        tri = np.stack([np.stack(corners, axis=1) for corners in ((a, m0, m2), (m0, b, m1), (m2, m1, c),
                                                                  (m0, m1, m2))], axis=1).reshape(-1, 3)
        xy = children.reshape(-1, 3, 2)
    kept_tri.append(tri)
    kept_site.append(sites(xy.mean(axis=1)))
    kept_parent.append(parent)
    return points, np.concatenate(kept_tri), np.concatenate(kept_site), np.concatenate(kept_parent)


def _surface(part, tubes, rotation, around, splits):
    """The triangle mesh of the surface and the site of every triangle, see SurfaceEmbedding."""
    net_, mesh, ref = part.net, part.net.mesh, part.reference
    points, sphere, tiles, _ = _sharp_tiles(part, splits)
    vertices, triangles, site = [points], [sphere], [tiles]
    count = len(points)
    for tube in tubes:
        k = tube.index
        corners = []  # the angles of the points of the reference surface on the circles of A_k and B_k
        for h in (2 * k, 2 * k + 1):
            on = np.abs(np.arccos(np.clip(ref.points @ ref.centers[h], -1, 1)) - ref.radius) < 1e-9
            corners.append(np.sort(np.arctan2(ref.points[on] @ ref.north[h], ref.points[on] @ ref.east[h])
                                   % (2 * np.pi)))
        phi = _distinct(np.concatenate([corners[0], (np.pi - corners[1]) % (2 * np.pi),
                                        2 * np.pi * np.arange(around) / around]), 2 * np.pi)
        n_rings, n_phi = len(tube.s), len(phi)
        grid = tube.points(np.arange(n_rings)[:, None], phi[None])
        grid[0] = _on_polygon(ref, 2 * k, corners[0], phi)
        grid[-1] = _on_polygon(ref, 2 * k + 1, corners[1], (np.pi - phi) % (2 * np.pi))
        ids = count + np.arange(n_rings * n_phi).reshape(n_rings, n_phi)
        a, b = ids[:-1], np.roll(ids[:-1], -1, axis=1)
        c, d = np.roll(ids[1:], -1, axis=1), ids[1:]
        triangles += [np.stack([a, b, c], axis=-1).reshape(-1, 3), np.stack([a, c, d], axis=-1).reshape(-1, 3)]

        # The tile of every cell: that of the triangle next to the piece of the meridian that the cell lies on, on the
        # side of A_k or of B_k.  The vertices of the meridian keep their cyclic order at every ring.
        meridian = net_.handles[net_.chain.holes[2 * k, 0]].meridian
        forward = mesh.edges[meridian.edges, 0] == meridian.vertices
        left = np.where(forward, rotation.forward[meridian.edges], rotation.backward[meridian.edges]) // 3
        right = np.where(forward, rotation.backward[meridian.edges], rotation.forward[meridian.edges]) // 3
        sides = (left, right) if net_.chain.holes[2 * k, 1] == 0 else (right, left)  # on A_k, on B_k
        order = np.argsort(tube.angle, kind="stable")
        n_vertices = len(order)
        middle = phi + np.diff(np.append(phi, phi[0] + 2 * np.pi)) / 2
        cells = np.empty((n_rings - 1, n_phi), dtype=np.int64)
        for j, s in enumerate((tube.s[:-1] + tube.s[1:]) / 2):
            psi = tube.angle[order] + s * tube.twist[order]  # increasing, less than 2 pi from first to last
            at = np.searchsorted(psi, psi[0] + (middle - psi[0]) % (2 * np.pi), side="right") - 1
            x, y = order[at], order[(at + 1) % n_vertices]
            piece = np.where((x + 1) % n_vertices == y, x, y)
            cells[j] = mesh.site[sides[0 if s < 0.5 else 1][piece]]
        site += [cells.ravel(), cells.ravel()]
        vertices.append(grid.reshape(-1, 3))
        count += n_rings * n_phi
    return np.concatenate(vertices), np.concatenate(triangles), np.concatenate(site)


def _meridian_curve(tube, around):
    """The meridian of a tube as a closed curve around its middle ring, with points at most 2 pi / around apart."""
    mid = (len(tube.s) - 1) // 2
    phi = tube.angle + tube.s[mid] * tube.twist
    rank = np.empty(len(phi), dtype=np.int64)
    rank[np.argsort(tube.angle, kind="stable")] = np.arange(len(phi))
    up = (rank[1] - rank[0]) % len(phi) == 1  # whether the meridian runs around the tube the way phi grows
    step = np.diff(np.append(phi, phi[0]))
    step = step % (2 * np.pi) if up else -((-step) % (2 * np.pi))
    count = np.maximum(1, np.ceil(np.abs(step) * around / (2 * np.pi)).astype(np.int64))
    angles = np.concatenate([phi[i] + step[i] * np.arange(count[i]) / count[i] for i in range(len(phi))]
                            + [phi[:1]])
    return tube.points(np.full(len(angles), mid), angles)


def embed(lattice, *, refine=2, max_refine=2, roots=8, seed=0, radius=None, longitudes=None, rows=None, spacing=None,
          relax=16, height=None, flare=0.3, samples=4, rings=32, around=48, tile_splits=3):
    """Draw a lattice of genus g >= 1 on its surface in space: a sphere with g handles.

    The surface is cut open into a net (:func:`net`), the net is drawn on the unit sphere with 2g holes on the equator,
    or along a spiral in several rows (:func:`sphere_part`), and every pair of holes A_k, B_k is joined by a tube that
    arches out of the sphere in the plane of the great circle through them and flares into it at both ends (see
    :class:`Tube`).  Every meridian becomes a tube, and the edges of the lattice that cross it run along it, on lines
    that do not cross.  Every step is one to one, so the drawing is an embedding of the lattice that keeps its rotation
    system.  It shows its topology, not its geometry: the tiles are stretched, most of all next to the handles.

    Only simple lattices are drawn (``simple=True`` in :func:`hypertiling.pbc.pbc_menu`): no edge joins a site to
    itself, and no two sites share more than one edge.

    Parameters
    ----------
    lattice : graph.CosetGraph, HyperbolicPBCGraph, SurfaceMesh, Net or SpherePart
        A lattice of genus at least 1, as for :func:`net`; or a mesh of its surface, its net or a sphere part of it,
        which are used as they are.
    refine, max_refine, roots, seed : optional
        Passed on to :func:`net` (refine only for a lattice, none of them for a net or a sphere part).
    radius, longitudes, rows, spacing : optional
        Passed on to :func:`reference_surface`: where the holes are and how large (not for a sphere part, which has its
        reference surface).
    relax : int, default 16
        Passed on to :func:`sphere_part`: how often to even out the cover of the sphere (not for a sphere part).
    height : float, optional
        How far the middle of the axis of every tube rises above the sphere.  By default three times the radius of a
        tube, or 0.6 times the distance between the centres of its holes if that is more.
    flare : float, default 0.3
        How much narrower than the holes the tubes are along their arches, as a fraction of the radius of the holes,
        between 0 and 1.  The tubes flare out into the sphere and leave it tangentially, so that the surface has no
        crease there (see :class:`Tube`).  0 for tubes as wide as the holes, which meet the sphere at a right
        angle.
    samples : int, default 4
        How many pieces at least every step of a polyline (an edge of the mesh) gets in the curves on the sphere.  The
        pieces get more corners where the step crosses an edge of the reference surface, which keeps the curve the
        exact image of the step.
    rings : int, default 32
        How many pieces the tubes get along their axes, and the edges along a tube.
    around : int, default 48
        How many pieces at least the tubes get around, and the meridians.
    tile_splits : int, default 3
        How often a triangle of the sphere that the edge of a tile crosses is split in four, so that the tiles get
        sharp edges (0 for the triangles of the reference surface as they are).  Every split adds about twice as many
        triangles along the edges of the tiles.

    Returns
    -------
    SurfaceEmbedding

    Raises
    ------
    ValueError
        If the lattice is not simple, as :func:`net` and :func:`reference_surface` do, if an integer parameter is out
        of range, or if the tubes do not fit: if one would be bent too sharply, come close to itself, meet the sphere or
        meet another tube.
    MeshTooCoarseError
        As :func:`net` does.

    Examples
    --------
    >>> from hypertiling.pbc import HyperbolicPBCGraph
    >>> emb = embed(HyperbolicPBCGraph(3, 8, "R2.1"))
    >>> emb.genus, len(emb.tubes), emb.sites.shape, len(emb.curves)
    (2, 2, (16, 3), 24)
    """
    samples, rings = _at_least(samples, 2, "samples"), _at_least(rings, 2, "rings")
    around, tile_splits = _at_least(around, 3, "around"), _at_least(tile_splits, 0, "tile_splits")
    if height is not None and not (isinstance(height, (int, float, np.floating)) and height > 0):
        raise ValueError("[hypertiling] Error: height must be a number > 0.")
    if not (isinstance(flare, (int, float, np.floating)) and 0 <= flare < 1):
        raise ValueError("[hypertiling] Error: flare must be a number from 0 to below 1.")
    if isinstance(lattice, SpherePart):
        part, mesh = lattice, lattice.net.mesh
    else:
        if isinstance(lattice, Net):
            mesh = lattice.mesh
        elif isinstance(lattice, SurfaceMesh):
            mesh = lattice
        else:
            mesh = flag_mesh(lattice)
            for _ in range(_at_least(refine, 0, "refine")):
                mesh = _refine_once(mesh)
    problem = _simple_problem(mesh)
    if problem:
        raise ValueError(f"[hypertiling] Error: embed draws simple lattices only, but in this one {problem}.")
    if not isinstance(lattice, SpherePart):
        net_ = lattice if isinstance(lattice, Net) else net(mesh, max_refine=max_refine, roots=roots, seed=seed)
        part = sphere_part(net_, radius=radius, longitudes=longitudes, rows=rows, spacing=spacing, relax=relax)

    mesh, genus = part.net.mesh, part.genus
    built = [_tube(part, k, height, rings, float(flare)) for k in range(genus)]
    tubes = [tube for tube, _ in built]
    if _tubes_problem(tubes, [axis for _, axis in built]):
        raise ValueError("[hypertiling] Error: the tubes of two handles meet; choose a smaller height or radius, or "
                         "other longitudes or number of rows.")
    rotation = _rotation(mesh)
    n_sites = int(np.count_nonzero(mesh.kind == SITE))
    sites = part.xyz[np.searchsorted(part.net.origin, np.arange(n_sites))]
    curves, normals = _edge_curves(part, tubes, rotation, samples, sites)
    vertices, triangles, site = _surface(part, tubes, rotation, around, tile_splits)
    meridians = [_meridian_curve(tube, around) for tube in tubes]
    return SurfaceEmbedding(part, tubes, sites, mesh.polylines[:, [0, -1]].copy(), curves, normals, vertices,
                            triangles, site, meridians)
