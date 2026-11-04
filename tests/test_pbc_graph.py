"""Tests of the neighbour lists and adjacency matrices of hypertiling.pbc.HyperbolicPBCGraph.

The graph of a menu item {p,q} has one site per p-gon of the map: p neighbours per site, q sites around
each lattice vertex.  The tests assume:

* ``HyperbolicPBCGraph(p, q, label)`` with ``get_nbrs_list()``, ``adjacency()`` and ``len()``;
* the neighbours of a site are listed in cyclic order, with the same orientation at every site (needed
  to count faces);
* building a graph that has more than one edge between some pair of sites prints a Warning (``htprint``)
  that names the "multiplicity", on every construction, cached or not.

They skip until ``HyperbolicPBCGraph`` exists.  The helpers at the top are tested on their own.

The tests of step 6 at the end check the graph builder ``hypertiling.pbc.graph`` directly, so they run
already: on groups outside Conder's list (Platonic solids, square tori), on small maps whose graphs are
known, and on the same items as the tests above.

The tests of step 7 build the lattice of every menu item with ``graph.map_graph`` and check its invariants,
among them that no sphere around a site has more sites than in the infinite lattice.  The full sweep is slow;
the fast suite runs it on a sample.  The last tests are about the check that graph.py runs on every lattice it
builds: every site has p sides, and every vertex q sites around it.
"""
import contextlib
import io
import os
import random
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import networkx as nx
import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.csgraph import shortest_path

import hypertiling.pbc
from hypertiling import HyperbolicGraph, operators
from hypertiling.kernel.GRC_util import n2polyN
from hypertiling.pbc import conder, graph, pbc_menu, todd_coxeter, words

HyperbolicPBCGraph = getattr(hypertiling.pbc, "HyperbolicPBCGraph", None)
needs_graph = pytest.mark.skipif(HyperbolicPBCGraph is None, reason="HyperbolicPBCGraph is not implemented yet")


# --- helpers ------------------------------------------------------------------


def _is_simple(nbrs):
    """No loops and no two edges between the same pair of sites."""
    return all(i not in row and len(set(row)) == len(row) for i, row in enumerate(nbrs))


def _trace_faces(nbrs):
    """Lengths of the faces of the embedding given by the cyclic order of the neighbour lists.

    A dart u -> v is followed by the dart from v to the neighbour just before u in v's list.  The lists
    must describe a simple graph, so that the dart v -> u is determined.
    """
    slot = [{v: j for j, v in enumerate(row)} for row in nbrs]
    seen, lengths = set(), []
    for start in ((u, i) for u, row in enumerate(nbrs) for i in range(len(row))):
        if start in seen:
            continue
        length, (u, i) = 0, start
        while (u, i) not in seen:
            seen.add((u, i))
            length += 1
            v = nbrs[u][i]
            assert u in slot[v], f"site {v} does not list its neighbour {u}"
            u, i = v, (slot[v][u] - 1) % len(nbrs[v])
        lengths.append(length)
    return lengths


def _edge_multiplicity(A):
    """Largest number of edges between one pair of sites, a loop being counted twice on the diagonal."""
    A = sparse.csr_matrix(A).tocoo()  # the conversion to csr sums repeated entries
    off = A.data[A.row != A.col]
    loops = A.data[A.row == A.col]
    return int(max(off.max(initial=0), loops.max(initial=0) // 2))


def _multigraph(nbrs):
    """The graph of neighbour lists as a networkx MultiGraph.

    A neighbour listed m times gives m edges, and a site that lists itself 2l times has l loops.  The lists
    must agree: if u lists v m times, then v lists u m times.
    """
    G = nx.MultiGraph()
    G.add_nodes_from(range(len(nbrs)))
    for u, row in enumerate(nbrs):
        for v, count in Counter(row).items():
            if u == v:
                assert count % 2 == 0, f"site {u} lists itself {count} times"
                G.add_edges_from([(u, u)] * (count // 2))
            else:
                assert nbrs[v].count(u) == count, f"site {u} lists {v} {count} times, but {v} lists {u} " \
                                                  f"{nbrs[v].count(u)} times"
                if u < v:
                    G.add_edges_from([(u, v)] * count)
    return G


def _times(G, m):
    """The graph G with every edge taken m times, as a MultiGraph."""
    M = nx.MultiGraph()
    M.add_nodes_from(G)
    M.add_edges_from(e for e in G.edges() for _ in range(m))
    return M


def _torus(L):
    """The L x L periodic square lattice, neighbours counterclockwise: east, north, west, south."""
    site = lambda x, y: (x % L) * L + y % L
    return [[site(x + 1, y), site(x, y + 1), site(x - 1, y), site(x, y - 1)] for x in range(L) for y in range(L)]


K4 = [[1, 2, 3], [2, 0, 3], [3, 0, 1], [1, 0, 2]]  # drawn in the plane: 0 in the centre of the triangle 1, 2, 3


@pytest.mark.parametrize("L", [3, 4, 7])
def test_trace_faces_torus(L):
    nbrs = _torus(L)
    assert _is_simple(nbrs)
    faces = _trace_faces(nbrs)
    assert faces == [4] * L**2
    assert len(nbrs) - 2 * len(nbrs) + len(faces) == 0  # genus 1


def test_trace_faces_sphere():
    faces = _trace_faces(K4)
    assert faces == [3] * 4
    assert 4 - 6 + len(faces) == 2  # genus 0


def test_trace_faces_notices_one_flipped_site():
    nbrs = _torus(4)
    nbrs[5] = nbrs[5][::-1]
    assert set(_trace_faces(nbrs)) != {4}


def test_trace_faces_notices_one_swapped_pair():
    nbrs = _torus(4)
    nbrs[5][0], nbrs[5][1] = nbrs[5][1], nbrs[5][0]
    assert set(_trace_faces(nbrs)) != {4}


def test_trace_faces_notices_an_unlisted_neighbour():
    nbrs = [list(row) for row in K4]
    nbrs[0] = [1, 2, 2]
    with pytest.raises(AssertionError, match="does not list"):
        _trace_faces(nbrs)


@pytest.mark.parametrize("nbrs, simple, multiplicity", [
    (K4, True, 1),
    ([[1, 1], [0, 0]], False, 2),
    ([[0] * 8], False, 4),  # one site with four loops, as in R2.6
    ([[1, 1, 1, 1, 2, 2, 2, 2], [0] * 4 + [2] * 4, [0] * 4 + [1] * 4], False, 4),
    ([[0, 0], [1, 1]], False, 1),  # one loop at each of two sites
])
def test_helpers_on_multigraphs(nbrs, simple, multiplicity):
    assert _is_simple(nbrs) == simple
    assert _edge_multiplicity(operators.adjacency(nbrs)) == multiplicity


def test_multigraph_helper():
    assert sorted(_multigraph(K4).edges()) == sorted(nx.complete_graph(4).edges())
    assert sorted(_multigraph([[1, 1], [0, 0]]).edges()) == [(0, 1), (0, 1)]
    assert sorted(_multigraph([[0] * 8]).edges()) == [(0, 0)] * 4  # four loops
    assert sorted(_multigraph(_torus(2)).edges()) == [(0, 1), (0, 1), (0, 2), (0, 2), (1, 3), (1, 3), (2, 3), (2, 3)]
    assert nx.is_isomorphic(_multigraph(_torus(2)), _times(nx.cycle_graph(4), 2))
    assert not nx.is_isomorphic(_multigraph(_torus(2)), _times(nx.cycle_graph(4), 1))  # multiplicities count
    with pytest.raises(AssertionError, match="lists itself 3 times"):
        _multigraph([[0, 0, 0]])
    with pytest.raises(AssertionError, match="site 0 lists 1 2 times, but 1 lists 0 1 times"):
        _multigraph([[1, 1], [0, 2], [1]])


# --- the items under test -----------------------------------------------------

FIXED = ["R2.6", "R3.10", "R5.12", "R99.13", "R99.13*", "R101.25", "R101.26",  # {8,8}
         "R2.1", "R2.1*", "R3.1", "R3.1*"]  # {3,8}, {8,3}, Klein quartic as {3,7} and {7,3}
SAMPLE_SIMPLE, SAMPLE_MULTI, SAMPLE_MAX_SITES, SAMPLE_SEED = 30, 15, 300, 20261025


def _items():
    """The fixed items, and a seeded sample of simple graphs (traced faces) and of multigraphs."""
    every = {m.label: m for maps in conder._index().values() for m in maps}
    pool = sorted((m for m in every.values() if m.sites <= SAMPLE_MAX_SITES and m.label not in FIXED),
                  key=lambda m: m.label)
    rng = random.Random(SAMPLE_SEED)
    return ([every[label] for label in FIXED]
            + rng.sample([m for m in pool if m.multiplicity == 1], SAMPLE_SIMPLE)
            + rng.sample([m for m in pool if m.multiplicity > 1], SAMPLE_MULTI))


ITEMS = _items()
by_item = pytest.mark.parametrize("m", ITEMS, ids=lambda m: f"{m.label}-{{{m.p},{m.q}}}")


@lru_cache(maxsize=None)
def _built(m):
    g = HyperbolicPBCGraph(m.p, m.q, m.label)
    return g, g.get_nbrs_list(), g.adjacency()


def test_items_cover_simple_graphs_and_multigraphs():
    assert any(m.multiplicity == 1 for m in ITEMS)
    assert any(1 < m.multiplicity < m.p for m in ITEMS)
    assert any(m.multiplicity == m.p for m in ITEMS)
    assert any(m.dual for m in ITEMS) and any(not m.dual for m in ITEMS)
    assert len({m.label for m in ITEMS}) == len(ITEMS) == len(FIXED) + SAMPLE_SIMPLE + SAMPLE_MULTI


# --- 1. genus from the Euler characteristic ----------------------------------


@needs_graph
@by_item
def test_genus_from_euler_characteristic(m):
    """V - E + F = 2 - 2g gives Conder's genus, and p*sites = 2E = q*(faces of the graph).

    A site of the graph is a p-gon of the map and an edge of the graph is an edge of the map.  The faces
    of the graph are the cycles of q sites around a lattice vertex, so they are the map's vertices.
    They are traced from the cyclic order of the neighbour lists.  When two sites share more than one
    edge, the lists do not say which of the parallel edges belong together, and the number of faces is
    taken from p*sites = q*F instead.
    """
    _, nbrs, A = _built(m)
    V = len(nbrs)
    assert int(A.sum()) % 2 == 0
    E = int(A.sum()) // 2
    if _is_simple(nbrs):
        lengths = Counter(_trace_faces(nbrs))
        assert set(lengths) == {m.q}, f"face lengths {dict(lengths)}, expected only {m.q}"
        F = lengths[m.q]
    else:
        assert (V * m.p) % m.q == 0
        F = V * m.p // m.q
    assert m.p * V == 2 * E == m.q * F
    assert F == m.order // (2 * m.q)
    assert V - E + F == 2 - 2 * m.genus


# --- 2. coordination number of every site ------------------------------------


@needs_graph
@by_item
def test_every_site_has_coordination_number_p(m):
    _, nbrs, A = _built(m)
    n = len(nbrs)
    assert [i for i, row in enumerate(nbrs) if len(row) != m.p] == []
    assert np.array_equal(np.asarray(A.sum(axis=1)).ravel(), np.full(n, m.p))
    assert np.array_equal(np.asarray(A.sum(axis=0)).ravel(), np.full(n, m.p))  # symmetric degrees
    assert (A != A.T).nnz == 0
    if n > 1:
        assert [i for i, row in enumerate(nbrs) if len(set(row)) != m.p // m.multiplicity] == []
        assert A.diagonal().max() == 0


# --- 3. number of sites ------------------------------------------------------


@needs_graph
@by_item
def test_number_of_sites(m):
    g, nbrs, A = _built(m)
    expected = m.order // (2 * m.p)  # the group has order |G| and a site is stabilised by D_p
    assert len(nbrs) == len(g) == A.shape[0] == A.shape[1] == expected
    (listed,) = [item for item in pbc_menu(m.p, m.q) if item.label == m.label]
    assert listed.sites == expected


# --- the matrix and the lists describe the same graph ------------------------


@needs_graph
@by_item
def test_adjacency_matrix_is_made_from_the_neighbour_lists(m):
    _, nbrs, A = _built(m)
    assert sparse.issparse(A)
    assert A.format == "csr"
    assert np.issubdtype(A.dtype, np.integer)
    assert (A != operators.adjacency(nbrs)).nnz == 0


# --- edge multiplicity -------------------------------------------------------


@needs_graph
@by_item
def test_edge_multiplicity_agrees_with_the_menu(m):
    """In a one-site lattice all p/2 edges are loops; otherwise two neighbours share mF edges."""
    _, nbrs, A = _built(m)
    expected = m.p // 2 if len(nbrs) == 1 else m.multiplicity
    assert _edge_multiplicity(A) == expected


@needs_graph
@by_item
def test_building_flags_multiple_edges(m, capsys):
    """Something is printed exactly when two sites share more than one edge, and it names the number."""
    HyperbolicPBCGraph(m.p, m.q, m.label)
    out = capsys.readouterr().out
    multiplicity = _edge_multiplicity(_built(m)[2])
    if multiplicity > 1:
        assert "multiplicity" in out.lower(), f"nothing flagged for {multiplicity} edges between two sites"
        assert re.search(rf"\b{multiplicity}\b", out), out
    else:
        assert "multiplicity" not in out.lower(), out


@needs_graph
def test_flag_is_printed_on_every_construction(capsys):
    for _ in range(2):
        HyperbolicPBCGraph(8, 8, "R101.25")
        assert "multiplicity" in capsys.readouterr().out.lower()


@needs_graph
def test_single_site_8_8_lattice_is_flagged(capsys):
    """R2.6 has one site and four edges, all loops, so its matrix is [[8]] (each loop counts twice)."""
    g = HyperbolicPBCGraph(8, 8, "R2.6")
    assert g.adjacency().toarray().tolist() == [[8]]
    assert g.get_nbrs_list() == [[0] * 8]
    out = capsys.readouterr().out
    assert "multiplicity" in out.lower()
    assert re.search(r"\b4\b", out), out


@needs_graph
def test_simple_8_8_lattice_prints_no_flag(capsys):
    HyperbolicPBCGraph(8, 8, "R99.13")
    assert "multiplicity" not in capsys.readouterr().out.lower()


# --- Step 6: the graph builder (graph.py) -------------------------------------


def _map(label):
    """The menu record of a listed map, or of the dual of one for a label ending in '*'."""
    (m,) = [m for maps in conder._index().values() for m in maps if m.label == label]
    return m


@lru_cache(maxsize=None)
def _map_graph(m):
    return graph.map_graph(m)


def _is_rotation(a, b):
    """Whether the list b is a cyclic rotation of the list a."""
    if len(a) != len(b):
        return False
    if not b:
        return True
    k = -1
    while True:  # try only the places where b[0] occurs in a
        try:
            k = a.index(b[0], k + 1)
        except ValueError:
            return False
        if a[k:] + a[:k] == b:
            return True


PLATONIC = [(3, 3, nx.tetrahedral_graph), (4, 3, nx.octahedral_graph), (3, 4, nx.cubical_graph),
            (5, 3, nx.icosahedral_graph), (3, 5, nx.dodecahedral_graph)]


@pytest.mark.parametrize("p, q, solid", PLATONIC)
def test_coset_graph_platonic_solids(p, q, solid):
    """The faces of the Platonic solid {p,q}, with no extra relators.

    A face of the cube {4,3} borders four others, so the faces form an octahedron, and so on: K4 for the
    tetrahedron, the cube for the octahedron, the icosahedron for the dodecahedron and the dodecahedron for
    the icosahedron.  The vertices of the dual solid {q,p} (dual=True) give the same graph.  Tracing the
    lists, which are oriented alike, gives the vertices of the solid {p,q} as faces of length q.
    """
    expected = nx.MultiGraph(solid())
    vertices = expected.number_of_nodes() * p // q
    for g in (graph.coset_graph(p, q), graph.coset_graph(q, p, dual=True)):
        assert nx.is_isomorphic(_multigraph(g.nbrs), expected)
        assert [len(row) for row in g.nbrs] == [p] * len(g.nbrs)
        assert _trace_faces(g.nbrs) == [q] * vertices


@pytest.mark.parametrize("L", range(1, 7))
def test_coset_graph_square_torus(L):
    """{4,4} with the extra relator (R * S^-1)^L, a translation by L sites: the L x L torus, of Order 8 L^2.

    From L = 3 on it is networkx's periodic grid.  For L = 1 and 2 it has loops or double edges, which
    _torus lists.  The square lattice is self-dual, so the vertices (dual=True) give the same lattice.
    """
    relators = words.parse_relators(f"(R * S^-1)^{L}")
    assert todd_coxeter.enumerate_cosets(relators + todd_coxeter.triangle_relators(4, 4)).index == 8 * L * L
    for g in (graph.coset_graph(4, 4, relators), graph.coset_graph(4, 4, relators, dual=True)):
        assert nx.is_isomorphic(_multigraph(g.nbrs), _multigraph(_torus(L)))
        if L >= 3:
            assert nx.is_isomorphic(_multigraph(g.nbrs), nx.MultiGraph(nx.grid_2d_graph(L, L, periodic=True)))
            assert _trace_faces(g.nbrs) == [4] * (L * L)
    assert graph.coset_graph(4, 4, f"(R * S^-1)^{L}") == graph.coset_graph(4, 4, relators)  # Conder's syntax


def test_coset_graph_tetrahedron_by_hand():
    """The faces of a tetrahedron, from the coset table worked out in test_pbc.test_tetrahedron_faces_table.

    R, S and T map the sites 0, 1, 2, 3 to (0, 2, 3, 1), (1, 2, 0, 3) and (0, 2, 1, 3).  Site 0 has the
    neighbours 0 * R * S = 1, then 1 * R^-1 = 3 and 3 * R^-1 = 2.  Site 1 = 0 * S gets S applied to
    [1, 3, 2], which is [2, 3, 0]; site 2 = 1 * R gets R applied to that, [3, 1, 0]; and site 3 = 2 * R
    gets [1, 2, 0].
    """
    g = graph.coset_graph(3, 3)
    assert g.table.perms == ((0, 2, 3, 1), (1, 2, 0, 3), (0, 2, 1, 3))
    assert g.nbrs == [[1, 3, 2], [2, 3, 0], [3, 1, 0], [1, 2, 0]]


@pytest.mark.parametrize("label, matrix", [("R2.6", [[8]]), ("R3.10", [[0, 8], [8, 0]])])
def test_map_graph_tiny_maps(label, matrix):
    """{8,8}: the one site of R2.6 borders itself on all 8 sides, and the two sites of R3.10 share all 8 edges."""
    assert graph.adjacency_matrix(_map_graph(_map(label)).nbrs).toarray().tolist() == matrix


@pytest.mark.parametrize("label, expected", [
    ("R5.12", _times(nx.cycle_graph(4), 4)),  # {8,8} with 4 sites, each sharing 4 edges with each of 2 others
    ("R2.1*", _times(nx.octahedral_graph(), 2)),  # {8,3} with 6 sites
    ("R2.1", nx.MultiGraph(nx.LCF_graph(16, [5, -5], 8))),  # {3,8} with 16 sites: the Moebius-Kantor graph
], ids=["R5.12", "R2.1*", "R2.1"])
def test_map_graph_small_maps(label, expected):
    assert nx.is_isomorphic(_multigraph(_map_graph(_map(label)).nbrs), expected)


def test_map_graph_klein_quartic():
    """Klein's quartic as a {3,7} map, R3.1, and as a {7,3} map, R3.1*.

    The 56 triangles of R3.1 form a cubic graph of girth 7, the 1-skeleton of R3.1*, and the 24 heptagons
    of R3.1* form a simple 7-regular graph.
    """
    nbrs = _map_graph(_map("R3.1")).nbrs
    assert len(nbrs) == 56 and _is_simple(nbrs) and {len(row) for row in nbrs} == {3}
    assert nx.girth(nx.Graph(_multigraph(nbrs))) == 7
    nbrs = _map_graph(_map("R3.1*")).nbrs
    assert len(nbrs) == 24 and _is_simple(nbrs) and {len(row) for row in nbrs} == {7}


@pytest.mark.parametrize("label", FIXED)
def test_map_graph_is_coset_graph_of_conders_relators(label):
    """A menu item is coset_graph of the listed type and Conder's relators, with dual=True for a dual."""
    m = _map(label)
    p, q = (m.q, m.p) if m.dual else (m.p, m.q)  # the orders of R and S
    g = graph.coset_graph(p, q, m.relators, dual=m.dual)
    assert g.nbrs == _map_graph(m).nbrs
    assert g.table.perms == _map_graph(m).table.perms
    assert g.sides == _map_graph(m).sides  # map_graph numbers the edges with Conder's relators alone


@by_item
def test_map_graph_lists_are_equivariant(m):
    """The lists follow the construction, and R, S and T map them onto each other.

    Site 0 lists 0 * R * S * X^-k for k = 0, ..., p - 1, where X is R, or S for a dual.  X and T fix site
    0: X shifts its list by one place and T reverses it, so they act on its sides as the dihedral group of
    order 2p.  At every site c, R and S map the list of c to the list of its image, starting at another
    place, and T maps it to the reversed list: R and S keep the orientation, and T reverses it.
    """
    g = _map_graph(m)
    r, s, t = g.table.perms
    x = s if m.dual else r
    back = {d: c for c, d in enumerate(x)}
    base = [s[r[0]]]
    while len(base) < m.p:
        base.append(back[base[-1]])
    assert g.nbrs[0] == base
    assert x[0] == t[0] == 0
    assert [x[n] for n in base] == base[-1:] + base[:-1]
    assert _is_rotation([t[n] for n in base][::-1], base)
    for perm, reverse in ((r, False), (s, False), (t, True)):
        for c, row in enumerate(g.nbrs):
            image = [perm[n] for n in row]
            assert _is_rotation(image[::-1] if reverse else image, g.nbrs[perm[c]]), (c, perm is t)


@by_item
def test_map_graph_structure(m):
    """Every site has p entries, and the matrix is symmetric with rows summing to p and total Order/2.

    Its nonzero entries are the multiplicity m; with more than one site the diagonal is zero, and every site
    has p/m distinct neighbours.  The graph is connected.  For a simple graph, tracing the lists gives the
    vertices of the map, q sites around each, and Euler's formula gives the genus.
    """
    nbrs = _map_graph(m).nbrs
    A = graph.adjacency_matrix(nbrs)
    n = len(nbrs)
    assert n == m.sites
    assert [len(row) for row in nbrs] == [m.p] * n
    assert (A != A.T).nnz == 0
    assert np.array_equal(np.asarray(A.sum(axis=1)).ravel(), np.full(n, m.p))
    assert int(A.sum()) == m.order // 2
    assert set(A.data.tolist()) == {m.multiplicity}
    if n > 1:
        assert A.diagonal().max() == 0
        assert {len(set(row)) for row in nbrs} == {m.p // m.multiplicity}
    assert nx.is_connected(_multigraph(nbrs))
    if _is_simple(nbrs):
        faces = _trace_faces(nbrs)
        assert faces == [m.q] * (m.order // (2 * m.q))
        assert n - n * m.p // 2 + len(faces) == 2 - 2 * m.genus


def _flag_adjacency(relators, dual):
    """The adjacency matrix of a map's sites from its flags, as a dict {(i, j): entry}.

    This uses neither the neighbour rule nor the spreading of graph.py.  The elements g of G are the flags
    Phi * g, where Phi is the base flag (P, e, v).  T * S is the reflection that keeps v and e and swaps the
    two faces at e, and R * T keeps P and e and swaps the two ends of e.  So the flag across the edge of
    Phi * g is Phi * (T * S * g), and the flag at the other end of its edge is Phi * (R * T * g).  The site
    of Phi * g is its p-gon, the coset <R, T> * g, or for dual its vertex, <S, T> * g, numbered as in the
    standardised coset table, like the sites of graph.py.  Each edge between sites F and F' carries two
    flags on the side of F, so the entry (F, F') is half the number of flags of F whose flag across the edge
    (or at its other end) belongs to F'.
    """
    elements = todd_coxeter.enumerate_cosets(relators).perms
    sites = todd_coxeter.enumerate_cosets(relators, [[2 if dual else 1], [3]]).perms
    reflection = 0
    for letter in ([1, 3] if dual else [3, 2]):  # R * T, or T * S
        reflection = elements[letter - 1][reflection]
    n = len(elements[0])
    site, other = [-1] * n, [-1] * n  # the site of the flag g, and the flag reflection * g
    site[0], other[0] = 0, reflection
    done = [0]
    for g in done:  # breadth-first over the elements, using (reflection * g) * y = reflection * (g * y)
        for y in range(3):
            h = elements[y][g]
            if site[h] < 0:
                site[h], other[h] = sites[y][site[g]], elements[y][other[g]]
                done.append(h)
    assert len(done) == n
    pairs = Counter((site[g], site[other[g]]) for g in range(n))
    assert all(count % 2 == 0 for count in pairs.values())
    return {pair: count // 2 for pair, count in pairs.items()}


def _entries(nbrs):
    A = graph.adjacency_matrix(nbrs).tocoo()
    return {(int(i), int(j)): int(v) for i, j, v in zip(A.row, A.col, A.data)}


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("p, q, text", [(3, 3, ""), (4, 3, ""), (3, 4, ""), (5, 3, ""), (3, 5, "")]
                         + [(4, 4, f"(R * S^-1)^{L}") for L in range(1, 7)]  # square tori
                         + [(4, 4, f"(R * S^-2 * R)^{L}") for L in range(1, 4)])  # diagonal tori
def test_coset_graph_agrees_with_the_flags(p, q, text, dual):
    relators = words.parse_relators(text)
    expected = _flag_adjacency(relators + todd_coxeter.triangle_relators(p, q), dual)
    assert _entries(graph.coset_graph(p, q, relators, dual=dual).nbrs) == expected


def test_map_graph_agrees_with_the_flags():
    """The flags give the same matrix, entry by entry, for every menu item of Order up to 300.

    These are 683 items, 269 of them duals, 72 one-site lattices and 616 multigraphs.  Every item of Order up
    to 2,000 (13,073 of them) agreed as well when step 6 was done, in about 12 minutes.
    """
    items = [m for maps in conder._index().values() for m in maps if m.order <= 300]
    assert len(items) == 683
    differ = [m.label for m in items
              if _entries(graph.map_graph(m).nbrs) != _flag_adjacency(todd_coxeter.map_relators(m), m.dual)]
    assert differ == []


@pytest.mark.parametrize("nbrs, matrix", [
    ([[1, 1], [0, 0]], [[0, 2], [2, 0]]),
    ([[0] * 8], [[8]]),  # one site with four loops, as in R2.6
    (K4, [[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]]),
])
def test_adjacency_matrix(nbrs, matrix):
    A = graph.adjacency_matrix(nbrs)
    assert sparse.issparse(A) and A.format == "csr" and A.dtype == np.int64
    assert A.toarray().tolist() == matrix
    assert (A != operators.adjacency(nbrs)).nnz == 0


@pytest.mark.parametrize("args, kwargs, match", [
    ((0, 3), {}, "the orders p and q of R and S must be positive integers"),
    ((3, 3.0), {}, "the orders p and q of R and S must be positive integers"),
    ((3, 3), {"dual": 1}, "dual must be True or False"),
    ((3, 3), {"dual": None}, "dual must be True or False"),
    ((3, 3), {"relators": None}, "relators=None is not a list of words"),
    ((3, 3), {"relators": [1, 2]}, "1 is not a word"),
    ((3, 3), {"relators": [[4]]}, "4 is not a letter"),
    ((3, 3), {"relators": "R^"}, "cannot parse 'R\\^'"),
    ((3, 3), {"max_cosets": 0}, "max_cosets must be a positive integer"),
])
def test_coset_graph_rejects(args, kwargs, match):
    with pytest.raises(ValueError, match=r"^\[hypertiling\] Error: " + match):
        graph.coset_graph(*args, **kwargs)


def test_coset_graph_accepts_numpy():
    g = graph.coset_graph(np.int64(4), np.int32(3), np.array([[1, 1, 1, 1]]), dual=np.bool_(True))  # adds R^4
    expected = graph.coset_graph(4, 3, dual=True)
    assert g.nbrs == expected.nbrs and g.table.perms == expected.table.perms
    assert all(type(n) is int for row in g.nbrs for n in row)  # plain ints, as hypertiling lists them

    class Three:  # an integer that has __index__ but no arithmetic, which triangle_relators accepts as well
        def __index__(self):
            return 3

    assert graph.coset_graph(Three(), Three()).nbrs == graph.coset_graph(3, 3).nbrs


def test_coset_graph_options_are_keyword_only():
    with pytest.raises(TypeError):
        graph.coset_graph(3, 3, (), True)


def test_coset_graph_of_an_infinite_group_raises():
    """{8,8} with no extra relators is the infinite lattice itself."""
    with pytest.raises(RuntimeError, match=r"^\[hypertiling\] Error: coset enumeration could not finish within "
                                           r"max_cosets=10000 cosets"):
        graph.coset_graph(8, 8, max_cosets=10_000)


def test_neighbour_lists_notice_unreached_sites():
    """R and S reach every site of a map; on a table where they do not, the builder stops."""
    with pytest.raises(RuntimeError, match=r"internal error: R and S reach 1 of 2 sites"):
        graph._neighbour_lists(((0, 1), (0, 1), (1, 0)), graph.R, 3)


# --- Step 7: invariant sweep over the whole menu (slow) ------------------------

# The slow sweep builds every menu item, in chunks of genera, so that a failure names a range of genera and a chunk
# can be rerun on its own, for example with pytest -m slow -k "invariants-genus-2-155".
INVARIANT_GENERA = [(2, 155), (156, 220), (221, 257), (258, 301)]
# If set, the slow sweep writes one tab-separated line per menu item to <PBC_SWEEP_LOG>/invariants_genus_<a>-<b>.tsv.
SWEEP_LOG = os.environ.get("PBC_SWEEP_LOG")
INVARIANT_SAMPLE, INVARIANT_SEED = 60, 7
# Where GRC cannot build the layers that test_lattice_spheres_agree_with_grc_for_every_type needs, it builds more
# layers instead, if they have at most this many cells.
GRC_BUDGET = 100_000


@lru_cache(maxsize=None)
def _lattice_spheres(p, q, radius):
    """The number of sites at distance 0, 1, ..., radius from a site of the infinite {p,q} lattice, as a tuple.

    These are the sizes of the layers of hypertiling's GRC kernel: its layer r holds the cells r edge crossings
    away from the centre cell, so the layers are the spheres around it (BFS over GRC graphs confirms this).  The
    recurrence is that of hypertiling.kernel.GRC_util.n2polyN, here in Python ints, because n2polyN computes in
    int32.  n2polyN also reads its arrays at negative indices for odd q with 3 <= n <= (q - 1)/2 layers.  For
    n = 3 and q <= 11 its result is still right, but otherwise it can be garbage, or n2polyN raises:
    HyperbolicGraph(3, 9, 4, kernel="GRC") fails with an IndexError.  Those layers lie within distance (q - 3)/2
    of the centre, where the lattice is a tree, and here they get the sizes of a tree, p * (p - 1)^(r - 1).

    fill[r] counts the sites at distance r that border two sites at distance r - 1, and for odd q ends[r] the ends
    of the edges between two sites at distance r, like n2polyN's fillers[r] and fillers[r + n].
    """
    size = [1, p][:radius + 1] + [0] * (radius - 1)
    fill, ends = [0] * (radius + 1), [0] * (radius + 1)
    if q == 3:
        for r in range(2, radius + 1):
            size[r] = (p - 4) * size[r - 1] - (size[r - 2] if r > 2 else 0)
    elif q % 2 == 0:
        half = q // 2  # the sites around a vertex of site 0 meet again at this distance
        if half <= radius:
            fill[half] = p
        for r in range(2, radius + 1):
            if r > half:
                fill[r] = (p - 2) * (size[r - half] - fill[r - half]) + (p - 3) * fill[r - half]
            size[r] = (p - 1) * size[r - 1] - fill[r] - fill[r - 1]
    else:
        half = (q - 1) // 2  # the sites around a vertex of site 0 meet again in an edge at this distance
        if half <= radius:
            ends[half] = 2 * p
        for r in range(2, radius + 1):
            if r > half:
                d = r - half
                fill[r] = ends[d] // 2
                ends[r] = 2 * ((p - 2) * (size[d] - fill[d] - ends[d]) + (p - 3) * (fill[d] + ends[d]))
            size[r] = (p - 1) * size[r - 1] - fill[r] - fill[r - 1] - ends[r - 1]
    return tuple(size)


def _grc_works(q, layers):
    """Whether hypertiling's GRC kernel can be trusted with this many layers of a {p,q} lattice: not for odd q with
    3 to (q - 1)/2 layers (see _lattice_spheres)."""
    return q % 2 == 0 or layers <= 2 or layers > (q - 1) // 2


def _grc_spheres(p, q, layers):
    """Sphere sizes around the centre cell of hypertiling's GRC graph of {p,q} with this many layers, by BFS.

    The cells of the outermost layer list only their neighbours inside the graph.  The distances are still those
    of the infinite lattice, since a shortest path to a cell passes only through cells closer to the centre.
    """
    nbrs = HyperbolicGraph(p, q, layers, kernel="GRC").get_nbrs_list()
    rows = np.repeat(np.arange(len(nbrs)), [len(row) for row in nbrs])
    cols = np.fromiter((d for row in nbrs for d in row), dtype=np.int64, count=len(rows))
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(nbrs), len(nbrs)))
    distances = shortest_path(A, unweighted=True, indices=0)
    assert np.isfinite(distances).all()
    return tuple(np.bincount(distances.astype(np.int64)).tolist())


def _check_lattice(m, nbrs, perms, sides=None):
    """Check the lattice of a menu item against the invariants of step 7.

    nbrs are the neighbour lists of the lattice of m, perms the permutations of R, S and T on its sites, and sides
    the edges on their sides, if given.  Returns the number of sites at distance 0, 1, ... from site 0 (empty if
    the graph is not connected), a list of problems, and the fewest different sites around a vertex (0 without
    sides).  There is no problem if:

    * there are m.sites sites with p entries each, and the adjacency matrix A is symmetric, every row sums to
      p, and A sums to Order/2, which is twice the number of edges;
    * with more than one site, the diagonal of A is zero, every nonzero entry is the multiplicity m, and every
      site has p/m distinct neighbours; a lattice of one site has A = [[p]] and multiplicity p;
    * the graph is connected;
    * P_x A P_x^T = A for the permutations of x = R, S and T.  In the lists, R and S keep the cyclic order of
      the neighbours and T reverses it, and X (R, or S for a dual) and T fix site 0 and act on its sides as the
      dihedral group of order 2p: X shifts its list by one place and T reverses it;
    * no sphere around site 0 has more sites than the sphere of the same radius in the infinite {p,q} lattice;
    * with sides, every site has p sides and every vertex q sites around it (graph._tiling_problems).
    """
    problems = []
    n, p, mult = len(nbrs), m.p, m.multiplicity

    def problem(text):
        problems.append(f"{m.label}: {text}")

    if n != m.sites:
        problem(f"{n} sites, expected {m.sites}")
    short = [c for c, row in enumerate(nbrs) if len(row) != p]
    if short:
        problem(f"{len(short)} sites do not have {p} entries, such as site {short[0]} with {len(nbrs[short[0]])}")
    A = graph.adjacency_matrix(nbrs)
    if (A != A.T).nnz:
        problem("the matrix is not symmetric")
    rows = set(np.asarray(A.sum(axis=1)).ravel().tolist())
    if rows != {p}:
        problem(f"the rows sum to {sorted(rows)}, expected {p}")
    if int(A.sum()) != m.order // 2:
        problem(f"the matrix sums to {int(A.sum())}, expected Order/2 = {m.order // 2}")
    if n > 1:
        if A.diagonal().any():
            problem("a site borders itself")
        entries = set(A.data.tolist())
        if entries != {mult}:
            problem(f"the nonzero entries are {sorted(entries)}, expected only the multiplicity {mult}")
        distinct = set(np.diff(A.indptr).tolist())
        if distinct != {p // mult}:
            problem(f"the sites have {sorted(distinct)} distinct neighbours, expected p/m = {p // mult}")
    elif A.toarray().tolist() != [[p]] or mult != p:
        problem(f"the one site has the matrix {A.toarray().tolist()} and multiplicity {mult}, expected [[{p}]] and {p}")
    around = 0
    if sides is not None:
        tiling = graph._tiling_problems(nbrs, sides, p, m.q, m.order // 4)
        for text in tiling:
            problem(text)
        if not tiling:
            around = min(len(set(cycle)) for cycle in graph._vertex_cycles(nbrs, sides))

    identity = list(range(n))
    permutations = all(sorted(perm) == identity for perm in perms)
    for name, perm in zip("RST", perms):
        if sorted(perm) != identity:
            problem(f"{name} does not permute the sites")
            continue
        index = np.asarray(perm)
        if (A[index][:, index] != A).nnz:
            problem(f"{name} is not an automorphism: P A P^T != A")
        for c, row in enumerate(nbrs):
            image = [perm[d] for d in row]
            if not _is_rotation(image[::-1] if name == "T" else image, nbrs[perm[c]]):
                problem(f"{name} maps the list of site {c} to a list {'whose reverse' if name == 'T' else 'that'} is "
                        f"not a rotation of the list of site {perm[c]}")
                break
    if permutations:
        x, t = perms[1] if m.dual else perms[0], perms[2]
        base = nbrs[0]
        if not (x[0] == t[0] == 0 and [x[d] for d in base] == base[-1:] + base[:-1]
                and _is_rotation([t[d] for d in base][::-1], base)):
            problem(f"{'S' if m.dual else 'R'} and T do not act on the sides of site 0 as the dihedral group of "
                    f"order {2 * p}")

    distances = shortest_path(A, unweighted=True, indices=0)
    if not np.isfinite(distances).all():
        problem("the graph is not connected")
        return (), problems, around
    spheres = tuple(np.bincount(distances.astype(np.int64)).tolist())
    lattice = _lattice_spheres(p, m.q, len(spheres) - 1)
    over = [r for r in range(len(spheres)) if spheres[r] > lattice[r]]
    if over:
        r = over[0]
        problem(f"{spheres[r]} sites at distance {r} from site 0, more than the {lattice[r]} of the infinite lattice")
    return spheres, problems, around


class _Item(NamedTuple):
    """One menu item of the sweep."""

    label: str
    p: int
    q: int
    sites: int
    multiplicity: int
    around: int  # the fewest different sites around a vertex: q unless a site touches a vertex more than once
    defined: int  # cosets defined by the enumeration
    max_live: int  # largest number of cosets alive at once
    seconds: float  # building the lattice: the coset enumeration and the neighbour lists
    spheres: tuple  # the number of sites at distance 0, 1, ... from site 0; empty if the graph is not connected
    lattice: tuple  # the same for the infinite {p,q} lattice, as far as spheres goes

    @property
    def agree(self):
        """The largest radius up to which every sphere has as many sites as in the infinite lattice."""
        r = 0
        while r + 1 < len(self.spheres) and self.spheres[r + 1] == self.lattice[r + 1]:
            r += 1
        return r


def _sweep_item(m):
    """Build the lattice of a menu item with graph.map_graph and check it; returns an _Item and a list of problems.

    Building it must not print anything, such as the warning of graph.map_graph about a lattice that is not made of
    p-gons with q of them at each vertex.
    """
    start = time.perf_counter()
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            g = graph.map_graph(m)
    except RuntimeError as error:
        return _Item(m.label, m.p, m.q, 0, m.multiplicity, 0, 0, 0, time.perf_counter() - start, (), ()), \
            [f"{m.label}: {error}"]
    seconds = time.perf_counter() - start
    spheres, problems, around = _check_lattice(m, g.nbrs, g.table.perms, g.sides)
    if printed.getvalue():
        problems.append(f"{m.label}: building it printed {printed.getvalue().strip()!r}")
    lattice = _lattice_spheres(m.p, m.q, len(spheres) - 1) if spheres else ()
    return _Item(m.label, m.p, m.q, len(g.nbrs), m.multiplicity, around, g.table.defined, g.table.max_live, seconds,
                 spheres, lattice), problems


def _menu_items(lo=2, hi=301):
    """The menu items of genus lo to hi, listed maps and duals, by type and in menu order."""
    return [m for _, maps in sorted(conder._index().items()) for m in maps if lo <= m.genus <= hi]


def _report(problems):
    return f"{len(problems)} problems:\n" + "\n".join(problems[:20])


def _log(path, items):
    """Write the items of the sweep to a tab-separated file, one line each."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("\t".join(_Item._fields + ("agree",)) + "\n")
        for item in items:
            f.write("\t".join(",".join(map(str, v)) if isinstance(v, tuple) else f"{v:.6f}" if isinstance(v, float)
                              else str(v) for v in (*item, item.agree)) + "\n")


def test_lattice_spheres_of_8_8():
    """1, 8, 56 and 392 sites, then 2,736: the 8 sites around a vertex of site 0 meet again at distance 4."""
    assert _lattice_spheres(8, 8, 5) == (1, 8, 56, 392, 8 * 7**3 - 8, 19096)
    assert _lattice_spheres(8, 8, 0) == (1,) and _lattice_spheres(8, 8, 1) == (1, 8)


@pytest.mark.parametrize("p, q", [(4, 4), (3, 6), (6, 3)])
def test_lattice_spheres_of_flat_lattices(p, q):
    """The recurrence holds for the flat lattices too, which have p * r sites at distance r."""
    assert _lattice_spheres(p, q, 40) == (1,) + tuple(p * r for r in range(1, 41))


@pytest.mark.parametrize("p, q", [(3, 7), (3, 8), (4, 5), (5, 4), (7, 7), (8, 8), (3, 13), (4, 11), (10, 14), (60, 61)])
def test_lattice_spheres_are_a_tree_up_to_the_first_cycle(p, q):
    """The shortest cycles of the lattice are the q sites around a vertex.  Until they close, the spheres are those
    of a tree, p * (p - 1)^(r - 1).  For even q, the p cycles through site 0 close at distance q/2, which then has p
    sites fewer.  For odd q, they close with an edge between two sites at distance (q - 1)/2, and each of its 2p
    ends borders one site fewer further out."""
    half = q // 2
    spheres = _lattice_spheres(p, q, half + 1)
    tree = (1,) + tuple(p * (p - 1) ** (r - 1) for r in range(1, half + 2))
    if q % 2 == 0:
        assert spheres[:half] == tree[:half]
        assert spheres[half] == tree[half] - p
    else:
        assert spheres[:half + 1] == tree[:half + 1]
        assert spheres[half + 1] == (p - 1) * spheres[half] - 2 * p


def test_lattice_spheres_q3():
    """For q = 3 the neighbours of site 0 border each other, and the p sites at the far ends of these edges border
    two of them: p * (p - 4) sites at distance 2, 21 for {7,3}."""
    assert [_lattice_spheres(p, 3, 2) for p in (7, 8, 12)] == [(1, 7, 21), (1, 8, 32), (1, 12, 96)]


def test_lattice_spheres_agree_with_n2polyN():
    """hypertiling's n2polyN gives the same numbers wherever it works: from 2 layers on, not for odd q with 3 to
    (q - 1)/2 layers, and well within int32."""
    checked = 0
    for p in range(3, 13):
        for q in range(3, 17):
            if (p - 2) * (q - 2) <= 4:
                continue
            for layers in range(2, 11):
                expected = _lattice_spheres(p, q, layers - 1)
                if expected[-1] < 10**7 and _grc_works(q, layers):
                    assert tuple(n2polyN(p, q, layers).tolist()) == expected, (p, q, layers)
                    checked += 1
    assert checked == 884


@pytest.mark.parametrize("p, q, layers", [(8, 8, 5), (3, 7, 14), (7, 3, 7), (3, 8, 12), (8, 3, 6), (4, 5, 8),
                                          (5, 4, 7), (5, 5, 6), (3, 9, 11), (9, 3, 5), (7, 7, 4), (3, 13, 9),
                                          (60, 60, 3)])
def test_lattice_spheres_agree_with_grc(p, q, layers):
    """BFS around the centre cell of a GRC graph gives the same sphere sizes."""
    assert _grc_spheres(p, q, layers) == _lattice_spheres(p, q, layers - 1)


@pytest.mark.slow
def test_lattice_spheres_agree_with_grc_for_every_type():
    """For every type in the menu, BFS over a GRC graph gives the sphere sizes of _lattice_spheres.

    The graph reaches out to the first sphere with at least as many sites as the largest lattice of the type has
    besides site 0.  From there on, the spheres of the infinite lattice keep growing (asserted ten steps further), so
    no lattice of the type can have more sites on a sphere than the infinite lattice.  Where GRC cannot be trusted
    with that many layers (odd q, see _lattice_spheres), the spheres needed lie within distance (q - 3)/2, where the
    lattice is a tree, and GRC builds (q + 1)/2 layers instead if these have at most GRC_BUDGET cells, or else 2.
    """
    counts, problems = Counter(), []
    for (p, q), maps in sorted(conder._index().items()):
        others = max(m.sites for m in maps) - 1
        radius = 1
        while _lattice_spheres(p, q, radius)[-1] < others:
            radius += 1
        further = _lattice_spheres(p, q, radius + 10)
        assert all(a < b for a, b in zip(further[1:], further[2:])), (p, q)
        layers = radius + 1
        if _grc_works(q, layers):
            counts["needed layers"] += 1
        else:
            half = (q - 1) // 2
            assert radius < half
            if sum(_lattice_spheres(p, q, half)) <= GRC_BUDGET:
                layers = half + 1
                counts["more layers"] += 1
            else:
                layers = 2
                counts["2 layers"] += 1
        if _grc_spheres(p, q, layers) != _lattice_spheres(p, q, layers - 1):
            problems.append(f"{{{p},{q}}} with {layers} layers")
    assert not problems, _report(problems)
    assert counts == {"needed layers": 6519, "more layers": 23, "2 layers": 404}


def test_invariant_chunks_cover_every_genus():
    genera = [g for lo, hi in INVARIANT_GENERA for g in range(lo, hi + 1)]
    assert genera == list(range(2, 302))
    assert sum(len(_menu_items(lo, hi)) for lo, hi in INVARIANT_GENERA) == len(_menu_items()) == 29_246


def test_invariant_subset():
    """The checks of the slow sweep on the fixed items and a random sample of the menu."""
    sample = [_map(label) for label in FIXED] + random.Random(INVARIANT_SEED).sample(_menu_items(), INVARIANT_SAMPLE)
    problems = []
    for m in sample:
        item, item_problems = _sweep_item(m)
        assert item.sites == m.sites == sum(item.spheres)
        assert item.lattice == _lattice_spheres(m.p, m.q, len(item.spheres) - 1)
        assert 1 <= item.around <= m.q
        problems += item_problems
    assert any(m.dual for m in sample) and any(not m.dual for m in sample)
    assert any(m.multiplicity == 1 for m in sample) and any(m.multiplicity > 1 for m in sample)
    assert not problems, _report(problems)


@pytest.mark.parametrize("label, spheres, agree, around", [
    ("R2.6", (1,), 0, 1),  # one site, which touches its one vertex 8 times
    ("R3.10", (1, 1), 0, 2),  # two sites that share all 8 edges
    ("R5.12", (1, 2, 1), 0, 4),  # a 4-cycle, every entry 4
    ("R2.1*", (1, 4, 1), 0, 3),  # an octahedron, every entry 2
    ("R99.13", (1, 8, 32, 40, 16, 1), 1, 8),  # girth 4: 32 sites at distance 2, not 56
    ("R99.13*", (1, 8, 32, 40, 16, 1), 1, 8),
    ("R101.25", (1, 4, 8, 12, 16, 18, 16, 12, 8, 4, 1), 0, 4),  # the 10 x 10 square torus with double edges
    ("R2.1", (1, 3, 6, 5, 1), 2, 8),  # the Moebius-Kantor graph, girth 6
    ("R3.1", (1, 3, 6, 12, 15, 18, 1), 3, 7),  # Klein's quartic, girth 7: the infinite lattice has 18 at distance 4
    ("R3.1*", (1, 7, 14, 2), 1, 3),
    ("R146.2", (1, 3, 6, 12, 18, 30, 45, 72, 111, 174, 270, 420, 654, 857, 678, 440, 203, 64, 2), 12, 7),  # the most
])
def test_spheres_of_known_items(label, spheres, agree, around):
    """The spheres around site 0, up to where they agree with the infinite lattice, and how many different sites
    are around a vertex."""
    item, problems = _sweep_item(_map(label))
    assert problems == []
    assert (item.spheres, item.agree, item.around) == (spheres, agree, around)


def test_hundred_site_8_8_lattices_are_square_tori():
    """Both {8,8} lattices of 100 sites, R101.25 and R101.26, are the 10 x 10 square torus with every edge doubled.

    Each of their 100 vertices has 8 octagons around it, but these are 4 octagons that each touch the vertex twice.
    """
    torus = _times(nx.grid_2d_graph(10, 10, periodic=True), 2)
    for label in ["R101.25", "R101.26"]:
        g = _map_graph(_map(label))
        assert nx.is_isomorphic(_multigraph(g.nbrs), torus)
        cycles = graph._vertex_cycles(g.nbrs, g.sides)
        assert len(cycles) == 100 and all(c[:4] == c[4:] and len(set(c)) == 4 for c in cycles)


def test_check_lattice_reports_problems():
    """_check_lattice finds nothing wrong with Klein's quartic, but notices each kind of broken lattice."""
    m = _map("R3.1")
    good = _map_graph(m)

    def problems(m=m, nbrs=good.nbrs, perms=good.table.perms):
        return _check_lattice(m, [list(row) for row in nbrs], perms)[1]

    def changed(site, row):
        return [row if c == site else nbrs for c, nbrs in enumerate(good.nbrs)]

    assert problems() == []
    assert problems(m._replace(q=6)) == ["R3.1: 12 sites at distance 3 from site 0, more than the 9 of the "
                                         "infinite lattice"]  # {3,6} is flat
    assert problems(m._replace(mF=3)) == ["R3.1: the nonzero entries are [1], expected only the multiplicity 3",
                                          "R3.1: the sites have [3] distinct neighbours, expected p/m = 1"]
    assert problems(m._replace(order=2 * m.order)) == ["R3.1: 56 sites, expected 112",
                                                       "R3.1: the matrix sums to 168, expected Order/2 = 336"]
    assert problems(m._replace(dual=True)) == ["R3.1: S and T do not act on the sides of site 0 as the dihedral "
                                               "group of order 6"]
    reversed_ = problems(nbrs=changed(5, good.nbrs[5][::-1]))  # the same matrix
    assert reversed_ and all("is not a rotation" in problem for problem in reversed_)
    other = next(c for c in range(1, 56) if c not in good.nbrs[0])
    assert "R3.1: the matrix is not symmetric" in problems(nbrs=changed(0, [other] + good.nbrs[0][1:]))
    assert problems(nbrs=changed(3, good.nbrs[3] + good.nbrs[3][:1]))[:4] == [
        "R3.1: 1 sites do not have 3 entries, such as site 3 with 4", "R3.1: the matrix is not symmetric",
        "R3.1: the rows sum to [3, 4], expected 3", "R3.1: the matrix sums to 169, expected Order/2 = 168"]
    r, s, t = good.table.perms
    swapped = (t[1], t[0]) + t[2:]  # T followed by swapping the images of sites 0 and 1
    assert "R3.1: T is not an automorphism: P A P^T != A" in problems(perms=(r, s, swapped))
    assert "R3.1: R does not permute the sites" in problems(perms=((0,) + r[:-1], s, t))
    # two sites, each with a loop: A = [[2, 1], [1, 2]]
    loops = problems(m._replace(order=12), [[0, 0, 1], [1, 1, 0]], ((0, 1),) * 3)
    assert loops[:3] == ["R3.1: a site borders itself", "R3.1: the nonzero entries are [1, 2], expected only the "
                         "multiplicity 1", "R3.1: the sites have [2] distinct neighbours, expected p/m = 3"]
    two_tetrahedra = K4 + [[d + 4 for d in row] for row in K4]
    assert "R3.1: the graph is not connected" in problems(m._replace(order=48), two_tetrahedra, (tuple(range(8)),) * 3)
    one = _map("R2.6")
    assert problems(one._replace(mF=4), [[0] * 8], ((0,),) * 3) == [
        "R2.6: the one site has the matrix [[8]] and multiplicity 4, expected [[8]] and 8"]


def test_sweep_item_reports_a_failed_enumeration(monkeypatch):
    def give_up(m):
        raise RuntimeError("[hypertiling] Error: coset enumeration could not finish")

    monkeypatch.setattr(graph, "map_graph", give_up)
    item, problems = _sweep_item(_map("R3.1"))
    assert (item.label, item.sites, item.spheres, item.lattice) == ("R3.1", 0, (), ())
    assert problems == ["R3.1: [hypertiling] Error: coset enumeration could not finish"]


def test_sweep_item_reports_what_building_prints(monkeypatch):
    map_graph = graph.map_graph

    def chatty(m):
        print("[hypertiling] Warning: something")
        return map_graph(m)

    monkeypatch.setattr(graph, "map_graph", chatty)
    _, problems = _sweep_item(_map("R3.1"))
    assert problems == ["R3.1: building it printed '[hypertiling] Warning: something'"]


@pytest.mark.slow
@pytest.mark.parametrize("genera", INVARIANT_GENERA, ids=lambda g: f"invariants-genus-{g[0]}-{g[1]}")
def test_invariant_sweep(genera):
    """Every menu item of these genera, listed map or dual, passes the checks of _check_lattice."""
    lo, hi = genera
    chunk = _menu_items(lo, hi)
    items, problems = [], []
    for m in chunk:
        item, item_problems = _sweep_item(m)
        items.append(item)
        problems += item_problems
    if SWEEP_LOG:
        _log(Path(SWEEP_LOG) / f"invariants_genus_{lo}-{hi}.tsv", items)
    assert len(items) == len(chunk)
    assert not problems, _report(problems)


# --- Every lattice is made of p-gons with q of them at each vertex -----------------


def test_vertex_cycles_of_a_tetrahedron():
    """Walking around the 4 vertices of a tetrahedron, from face to face: 3 faces around each."""
    g = graph.coset_graph(3, 3)
    assert g.sides == [[0, 2, 1], [3, 4, 0], [5, 3, 1], [4, 5, 2]]
    assert graph._vertex_cycles(g.nbrs, g.sides) == [[0, 1, 3], [0, 3, 2], [0, 2, 1], [1, 2, 3]]


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("p, q, text", [(3, 3, ""), (4, 3, ""), (3, 4, ""), (5, 3, ""), (3, 5, "")]
                         + [(4, 4, f"(R * S^-1)^{L}") for L in range(1, 7)])  # L = 1, 2 have loops or double edges
def test_coset_graph_is_a_tiling(p, q, text, dual, capsys):
    g = graph.coset_graph(p, q, text, dual=dual)
    assert capsys.readouterr().out == ""
    sides, around = (q, p) if dual else (p, q)
    assert graph._tiling_problems(g.nbrs, g.sides, sides, around, len(g.nbrs) * sides // 2) == []
    assert {len(cycle) for cycle in graph._vertex_cycles(g.nbrs, g.sides)} == {around}


@by_item
def test_map_graph_is_a_tiling(m, capsys):
    """Every site has p sides and every vertex q sites around it, also in multigraphs, where the edges on the sides
    tell parallel edges apart.  So there are Order/(2q) vertices, and Euler's formula gives the genus."""
    g = graph.map_graph(m)
    assert capsys.readouterr().out == ""
    assert graph._tiling_problems(g.nbrs, g.sides, m.p, m.q, m.order // 4) == []
    cycles = graph._vertex_cycles(g.nbrs, g.sides)
    assert [len(cycle) for cycle in cycles] == [m.q] * (m.order // (2 * m.q))
    assert len(g.nbrs) - m.order // 4 + len(cycles) == 2 - 2 * m.genus
    assert sorted(Counter(c for row in g.sides for c in row).values()) == [2] * (m.order // 4)


@pytest.mark.parametrize("text, problem", [
    ("R^2", "4 of the 4 edges are not on two sides, such as edge 0, which is on 4"),  # 2-gons, each run round twice
    ("S^2", "4 of the 4 vertices have 2 sites around them, not 4"),
])
def test_coset_graph_warns_unless_a_tiling(text, problem, capsys):
    """{4,4} with R or S of order 2 is not a lattice of squares with 4 of them at each vertex."""
    graph.coset_graph(4, 4, text)
    assert capsys.readouterr().out == ("[hypertiling] Warning: this lattice is not made of 4-gons with 4 of them at "
                                       f"each vertex: {problem}.\n")


def test_tiling_problems_of_broken_lattices():
    g = graph.coset_graph(3, 3)

    def problems(nbrs=g.nbrs, sides=g.sides, q=3):
        return graph._tiling_problems(nbrs, sides, 3, q, 6)

    assert problems() == []
    assert problems(q=4) == ["4 of the 4 vertices have 3 sites around them, not 4"]
    assert problems([row + row[:1] for row in g.nbrs], [row + row[:1] for row in g.sides]) == [
        "not every site has 3 sides"]
    assert problems(sides=[[6, 2, 1]] + g.sides[1:]) == ["a side has no edge among the 6 edges"]
    assert problems(sides=[[0, 2, 0]] + g.sides[1:]) == [
        "2 of the 6 edges are not on two sides, such as edge 0, which is on 3"]
    assert problems(sides=[[2, 0, 1]] + g.sides[1:]) == [
        "the two sides of an edge belong to sites that do not list each other across it"]
    flipped = 1  # site 1 runs the other way round
    assert problems([row[::-1] if c == flipped else row for c, row in enumerate(g.nbrs)],
                    [row[::-1] if c == flipped else row for c, row in enumerate(g.sides)]) == [
        "1 of the 2 vertices have 9 sites around them, not 3"]


def test_check_lattice_reports_tiling_problems():
    m = _map("R3.1")
    g = _map_graph(m)
    _, problems, around = _check_lattice(m, g.nbrs, g.table.perms, g.sides)
    assert (problems, around) == ([], 7)
    swapped = [[row[1], row[0]] + row[2:] if c == 0 else row for c, row in enumerate(g.sides)]
    _, problems, around = _check_lattice(m, g.nbrs, g.table.perms, swapped)
    assert (problems, around) == (["R3.1: the two sides of an edge belong to sites that do not list each other "
                                   "across it"], 0)


@pytest.mark.parametrize("label, kind", [("R3.1", "3-gons with 7"), ("R3.1*", "7-gons with 3")])
def test_map_graph_warns_unless_a_tiling(label, kind, monkeypatch, capsys):
    """No map in Conder's list gets the warning, so it is made to here."""
    monkeypatch.setattr(graph, "_tiling_problems", lambda nbrs, sides, p, q, n_edges: ["something is wrong"])
    graph.map_graph(_map(label))
    assert capsys.readouterr().out == (f"[hypertiling] Warning: this lattice is not made of {kind} of them at each "
                                       f"vertex: something is wrong.\n")
