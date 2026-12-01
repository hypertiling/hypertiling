"""Neighbour lists and adjacency matrices of the lattice of a regular map.

A regular map of type {p,q} is a finite quotient of the infinite {p,q}
lattice that keeps all of its symmetries.  Its automorphism group G has
three generators: R rotates by one step about a p-gon P, S rotates by one
step about a vertex v of P, and the reflection T fixes P and v.  R * S is
the half-turn about an edge e of P at v.  The sites of the lattice are the
p-gons of the map, and two sites are neighbours when they share an edge.

G acts on the map from the right, as in Magma, which Conder used: the
image of P under g is P * g, and its image under a further x is P * g * x.
Two elements g and g' give the same p-gon exactly when they lie in the same
right coset of the stabiliser H = <R, T> of P.  So the sites are the cosets
of H in the standardised coset table of
:func:`.todd_coxeter.enumerate_cosets`: site 0 is P, and ``perms[0][c]``,
``perms[1][c]`` and ``perms[2][c]`` are the images of site c under R, S
and T.  Each generator thus permutes the sites as a lattice automorphism.

R * S swaps P with the p-gon across e, which is therefore P * R * S.  R^-1
maps P to itself and e to the next side, so the p-gon across the k-th side,
counting from e, is P * R * S * R^-k.  This gives the neighbours of site 0
in cyclic order::

    0 * R * S * R^-k,   k = 0, ..., p - 1.

Every other site gets its list from a site already done, by
nbrs(c * x) = nbrs(c) * x, spreading out from site 0 along R and S.  These
two reach every site, since T fixes P and normalises <R, S>.  They are
rotations, so each list runs around its site in the same sense as the list
of site 0.  The reflection T would reverse it, which is why it is not used.
Any two paths to a site give lists that differ only in where they start,
because the elements of <R, S> that fix P are the powers of R (on an
orientable map, where T is not in <R, S>).

For the dual of a map, the sites are its vertices, the cosets of
<S, T>.  R * S swaps the two ends of e, so the neighbours of v are
v * R * S * S^-k for k = 0, ..., q - 1, and S takes the place of R above.

A site lists a neighbour once for each of its sides that the neighbour
borders, so every site has exactly p entries, and the adjacency-matrix
entry of two neighbours is the number of edges they share (Conder's mF).
In a one-site lattice, the site borders itself on all p sides and lists
itself p times: each of its p/2 edges is a loop that borders it twice.

The edges are the cosets of their stabiliser <R * S, R * T>, which spread
out to the sides of the sites like the neighbours: side k of site 0 is
e * X^-k.  They tell apart the sides of two sites that share several
edges.  With them, the builders walk around every vertex of the lattice and
print a warning unless every site has p sides and every vertex q sites
around it.  A cycle of sites that winds around a handle of the surface is
not a vertex, so its length does not matter.  No map in Conder's list gets
the warning; other relators can.
"""

import operator
from collections import Counter
from typing import NamedTuple

import numpy as np

from .. import ion, operators
from . import todd_coxeter, words

R, S, T = 1, 2, 3
EDGE = [[R, S], [R, T]]  # the stabiliser of the edge e: the half-turn R * S and the reflection R * T, which keeps P


class CosetGraph(NamedTuple):
    """The lattice of a regular map, made by :func:`coset_graph` or :func:`map_graph`.

    Attributes
    ----------
    nbrs : list of list of int
        ``nbrs[c]`` lists the neighbours of site c in cyclic order, one
        entry for each side of the site, in hypertiling's format.  On an
        orientable map, such as every map in Conder's list, every list runs
        around its site in the same sense.
    table : todd_coxeter.CosetTable
        The coset table the sites come from: site c is coset c, and
        ``table.perms[0][c]``, ``table.perms[1][c]`` and ``table.perms[2][c]``
        are its images under R, S and T.  Each of these permutations maps
        the lattice onto itself.
    sides : list of list of int
        ``sides[c][k]`` is the edge on side k of site c, the one that site c
        shares with ``nbrs[c][k]``, numbered as the cosets of <R * S, R * T>.
        Every edge is on exactly two sides, so the edges tell apart the
        sides of two sites that share several edges.
    """

    nbrs: list
    table: todd_coxeter.CosetTable
    sides: list


def _around(perm, first, p):
    """first, first * x^-1, ..., first * x^-(p - 1), where perm is the permutation of x."""
    back = [0] * len(perm)  # x^-1
    for c, d in enumerate(perm):
        back[d] = c
    row = [first]
    for _ in range(p - 1):
        row.append(back[row[-1]])
    return row


def _neighbour_lists(perms, x, p, edges=None):
    """Neighbour lists of the cosets of <x, T>, where x is R or S and has order p.

    perms are the permutations of R, S and T from a coset table with the
    stabiliser of site 0 as coset 0.  If edges holds the permutations of R, S
    and T on the edges, the cosets of EDGE, the edges on the sides of the
    sites spread out along with the neighbours.  Returns the neighbour lists
    and the sides (None without edges).
    """
    r, s, _ = perms
    nbrs = [None] * len(r)
    nbrs[0] = _around(perms[x - 1], s[r[0]], p)  # 0 * R * S * x^-k, across side k
    sides = None
    if edges is not None:
        sides = [None] * len(r)
        sides[0] = _around(edges[x - 1], 0, p)  # e * x^-k, side k
    done = [0]
    for c in done:  # grows while it is read: breadth-first along R and S
        for y in (0, 1):
            g = perms[y]
            d = g[c]
            if nbrs[d] is None:
                nbrs[d] = [g[n] for n in nbrs[c]]
                if sides is not None:
                    h = edges[y]
                    sides[d] = [h[e] for e in sides[c]]
                done.append(d)
    if len(done) != len(r):  # T normalises <R, S>, so this would be a bug, not bad input
        raise RuntimeError(f"[hypertiling] Error: internal error: R and S reach {len(done)} of {len(r)} sites.")
    return nbrs, sides


def _edge_sides(sides):
    """The two sides of every edge, as an (E, 2) array: row e holds the sides that edge e is on, the smaller first.

    Side k of site c is numbered c * p + k, and every edge must be on two sides (see _tiling_problems).  Divided by
    p, the rows give the two sites of every edge, as HyperbolicPBCGraph.get_edges and surface.flag_mesh use them.
    """
    edge = np.asarray(sides, dtype=np.int64).ravel()  # the edge on side c * p + k
    return np.argsort(edge, kind="stable").reshape(-1, 2)


def _other_sides(sides, p):
    """other[c * p + k] is the other side of the edge on side k of site c; every edge must be on two sides."""
    pairs = _edge_sides(sides)
    other = np.empty(pairs.size, dtype=np.int64)
    other[pairs[:, 0]], other[pairs[:, 1]] = pairs[:, 1], pairs[:, 0]
    return other


def _vertex_cycles(nbrs, sides):
    """The sites around each vertex of a lattice, in cyclic order.

    The walk around a vertex goes from site to site: after crossing an edge
    from site c into site d, it crosses the side of d just before that edge
    in the list of d.  sides says which side of d that is, also when c and d
    share several edges.  Every edge must be on two sides (see
    _tiling_problems).
    """
    p = len(nbrs[0])
    other = _other_sides(sides, p)
    step = ((other // p) * p + (other % p - 1) % p).tolist()  # the next side on the walk
    seen, cycles = [False] * len(step), []
    for start in range(len(step)):
        cycle, d = [], start
        while not seen[d]:
            seen[d] = True
            cycle.append(d // p)
            d = step[d]
        if cycle:
            cycles.append(cycle)
    return cycles


def _tiling_problems(nbrs, sides, p, q, n_edges):
    """What keeps a lattice from being made of p-gons with q of them around each vertex.

    nbrs are the neighbour lists, sides the edges on the sides of the sites,
    and n_edges the number of edges.  Every site must have p sides, every
    edge must be on two sides, of sites that list each other across it, and
    every vertex must have q sites around it (see _vertex_cycles).

    Returns a list with the first problem found, or an empty list.
    """
    if any(len(row) != p for row in nbrs) or len(sides) != len(nbrs) or any(len(row) != p for row in sides):
        return [f"not every site has {p} sides"]
    edge = np.asarray(sides, dtype=np.int64).ravel()
    if edge.min() < 0 or edge.max() >= n_edges:
        return [f"a side has no edge among the {n_edges} edges"]
    count = np.bincount(edge, minlength=n_edges)
    bad = np.flatnonzero(count != 2)
    if len(bad):
        return [f"{len(bad)} of the {n_edges} edges are not on two sides, such as edge {bad[0]}, which is on "
                f"{count[bad[0]]}"]
    if (np.asarray(nbrs, dtype=np.int64).ravel() != _other_sides(sides, p) // p).any():
        return ["the two sides of an edge belong to sites that do not list each other across it"]
    lengths = Counter(len(cycle) for cycle in _vertex_cycles(nbrs, sides))
    wrong = sorted(length for length in lengths if length != q)
    if wrong:
        return [f"{sum(lengths[length] for length in wrong)} of the {sum(lengths.values())} vertices have "
                f"{' or '.join(map(str, wrong))} sites around them, not {q}"]
    return []


def _warn_unless_tiling(nbrs, sides, p, q, n_edges):
    """Print a warning unless the lattice is made of p-gons with q of them around each vertex."""
    problems = _tiling_problems(nbrs, sides, p, q, n_edges)
    if problems:
        ion.htprint("Warning", f"this lattice is not made of {p}-gons with {q} of them at each vertex: {problems[0]}.")


def coset_graph(p, q, relators=(), *, dual=False, max_cosets=todd_coxeter.DEFAULT_MAX_COSETS):
    """The lattice of the map with automorphism group <R, S, T | R^p, S^q, T^2, (R*S)^2, (R*T)^2, (S*T)^2, relators>.

    This is the low-level entry point, for any group given by relators, also
    outside Conder's list, such as those of the Platonic solids or of a
    torus.  The group must be the full automorphism group of a map of type
    {p,q} for the result to be the lattice of that map.

    Parameters
    ----------
    p, q : int
        Orders of R and S, the type {p,q} of the map.
    relators : str or iterable of words, default ()
        Relators in addition to the six triangle relators, as words (lists
        of the letters 1, 2, 3 for R, S, T and -1, -2, -3 for their
        inverses, see :mod:`.words`), or as one string in Conder's syntax,
        such as ``"(R * S^-1)^3"``.  Without any, the group is the extended
        triangle group, which is finite only for the spherical types such
        as {3,5}.
    dual : bool, default False
        False makes the p-gons of the map the sites, the cosets of <R, T>,
        each with p neighbours, for a lattice of type {p,q}.  True makes
        its vertices the sites, the cosets of <S, T>, each with q
        neighbours, for a lattice of type {q,p}.
    max_cosets : int, default 1_000_000
        Passed on to :func:`.todd_coxeter.enumerate_cosets`.

    Returns
    -------
    CosetGraph
        The neighbour lists, the coset table of the sites, and the edges on
        their sides.  A warning is printed unless every site has p sides
        and every vertex q sites around it (q sides and p sites for dual).

    Raises
    ------
    ValueError
        If p or q is not a positive integer, if relators is not a string in
        Conder's syntax or a list of words, if dual is not True or False,
        or if max_cosets is not a positive integer.
    RuntimeError
        If a coset enumeration gives up, for instance because the group is
        infinite.  max_cosets applies to the sites and to the edges.

    Examples
    --------
    >>> coset_graph(3, 3).nbrs  # the four faces of a tetrahedron
    [[1, 3, 2], [2, 3, 0], [3, 1, 0], [1, 2, 0]]
    >>> len(coset_graph(4, 4, "(R * S^-1)^5").nbrs)  # the 5 x 5 square lattice on a torus
    25
    """
    triangle = todd_coxeter.triangle_relators(p, q)  # checks p and q
    p, q = operator.index(p), operator.index(q)
    if not isinstance(dual, (bool, np.bool_)):
        raise ValueError("[hypertiling] Error: dual must be True or False.")
    if isinstance(relators, str):
        relators = words.parse_relators(relators)
    # The given relators come first: HLT scans the relators in turn, and scanning the long R^p and S^q first can
    # define many cosets that later coincide.  The order does not change the table, which is standardised.
    relators = list(todd_coxeter._words("relators", relators)) + triangle
    x = S if dual else R
    table = todd_coxeter.enumerate_cosets(relators, [[x], [T]], max_cosets=max_cosets)
    edges = todd_coxeter.enumerate_cosets(relators, EDGE, max_cosets=max_cosets)
    sides_per_site, around = (q, p) if dual else (p, q)
    nbrs, sides = _neighbour_lists(table.perms, x, sides_per_site, edges.perms)
    _warn_unless_tiling(nbrs, sides, sides_per_site, around, edges.index)
    return CosetGraph(nbrs, table, sides)


def map_graph(m):
    """The lattice of a menu item: a map from Conder's list, or the dual of one.

    Parameters
    ----------
    m : conder.ConderMap
        A record from :func:`.conder.conder_maps`.  For a listed map the
        sites are its p-gons, the cosets of <R, T>; for a dual
        (``m.dual``) they are the vertices of the listed map, the cosets of
        <S, T>.  The group is that of :func:`.todd_coxeter.map_relators`.

    Returns
    -------
    CosetGraph
        ``m.sites`` sites, each with ``m.p`` neighbours, counted with
        multiplicity.  A warning is printed unless every site has m.p sides
        and every vertex m.q sites around it, which no map in Conder's list
        gets.
    """
    x = S if m.dual else R
    table = todd_coxeter.enumerate_cosets(todd_coxeter.map_relators(m), [[x], [T]])
    # Conder's relators define the group on their own, and without the triangle relators this takes half as long
    edges = todd_coxeter.enumerate_cosets(words.parse_relators(m.relators), EDGE)
    nbrs, sides = _neighbour_lists(table.perms, x, m.p, edges.perms)
    _warn_unless_tiling(nbrs, sides, m.p, m.q, edges.index)
    return CosetGraph(nbrs, table, sides)


def adjacency_matrix(nbrs):
    """The adjacency matrix of neighbour lists, as a CSR matrix of integers.

    The entry (i, j) is the number of times j appears in the list of site
    i, which for the lattice of a map is the number of edges i and j
    share; a loop counts twice.  The matrix is built with
    :func:`hypertiling.operators.adjacency`, whose repeated entries the
    conversion to CSR adds up.

    Parameters
    ----------
    nbrs : list of list of int
        Neighbour lists in hypertiling's format.

    Returns
    -------
    scipy.sparse.csr_matrix
        Square, with dtype int64.

    Examples
    --------
    >>> adjacency_matrix([[1, 1], [0, 0]]).toarray()
    array([[0, 2],
           [2, 0]])
    >>> adjacency_matrix([[0] * 8]).toarray()  # one site with four loops
    array([[8]])
    """
    return operators.adjacency(nbrs).tocsr().astype(np.int64)
