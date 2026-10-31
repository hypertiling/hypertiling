"""Tests of the neighbour lists and adjacency matrices of hypertiling.pbc.HyperbolicPBCGraph.

The graph of a menu item {p,q} has one site per p-gon of the map: p neighbours per site, q sites around
each lattice vertex.  The tests assume:

* ``HyperbolicPBCGraph(p, q, label)`` with ``get_nbrs_list()``, ``adjacency()`` and ``len()``;
* the neighbours of a site are listed in cyclic order, with the same orientation at every site (needed
  to count faces);
* building a graph that has more than one edge between some pair of sites prints a Warning (``htprint``)
  that names the "multiplicity", on every construction, cached or not.

They skip until ``HyperbolicPBCGraph`` exists.  The helpers at the top are tested on their own.
"""
import random
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pytest
from scipy import sparse

import hypertiling.pbc
from hypertiling import operators
from hypertiling.pbc import conder, pbc_menu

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
