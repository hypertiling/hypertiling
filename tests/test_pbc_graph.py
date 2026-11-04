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
"""
import random
import re
from collections import Counter
from functools import lru_cache

import networkx as nx
import numpy as np
import pytest
from scipy import sparse

import hypertiling.pbc
from hypertiling import operators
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
    return len(a) == len(b) and any(a[k:] + a[:k] == b for k in range(len(a)))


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
