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
"""

import operator
from typing import NamedTuple

import numpy as np

from .. import operators
from . import todd_coxeter, words

R, S, T = 1, 2, 3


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
    """

    nbrs: list
    table: todd_coxeter.CosetTable


def _neighbour_lists(perms, x, p):
    """Neighbour lists of the cosets of <x, T>, where x is R or S and has order p.

    perms are the permutations of R, S and T from a coset table with the
    stabiliser of site 0 as coset 0.
    """
    r, s, _ = perms
    back = [0] * len(r)  # x^-1
    for c, d in enumerate(perms[x - 1]):
        back[d] = c
    row = [s[r[0]]]  # 0 * R * S, across the first side
    for _ in range(p - 1):
        row.append(back[row[-1]])
    nbrs = [None] * len(r)
    nbrs[0] = row
    done = [0]
    for c in done:  # grows while it is read: breadth-first along R and S
        for g in (r, s):
            d = g[c]
            if nbrs[d] is None:
                nbrs[d] = [g[n] for n in nbrs[c]]
                done.append(d)
    if len(done) != len(r):  # T normalises <R, S>, so this would be a bug, not bad input
        raise RuntimeError(f"[hypertiling] Error: internal error: R and S reach {len(done)} of {len(r)} sites.")
    return nbrs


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
        The neighbour lists and the coset table of the sites.

    Raises
    ------
    ValueError
        If p or q is not a positive integer, if relators is not a string in
        Conder's syntax or a list of words, if dual is not True or False,
        or if max_cosets is not a positive integer.
    RuntimeError
        If the coset enumeration gives up, for instance because the group
        is infinite.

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
    return CosetGraph(_neighbour_lists(table.perms, x, q if dual else p), table)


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
        multiplicity.
    """
    x = S if m.dual else R
    table = todd_coxeter.enumerate_cosets(todd_coxeter.map_relators(m), [[x], [T]])
    return CosetGraph(_neighbour_lists(table.perms, x, m.p), table)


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
