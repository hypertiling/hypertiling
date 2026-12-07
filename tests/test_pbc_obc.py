"""Checks of the draft hypertiling.experimental.obc: open lattices from the triangle relators of the PBC code."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

import hypertiling.ion as ion
from hypertiling.kernel.GRC import GRC
from hypertiling.kernel import GRC_util
from hypertiling.kernel.SRG import StaticRotationalGraph
from hypertiling.kernel.SRS import StaticRotationalSector
from hypertiling.kernel_abc import MAGICANGLE
from hypertiling.pbc import conder, todd_coxeter
from hypertiling.experimental.obc import (RelatorTiling, TruncatedEnumeration, group_relators, relator_lattice,
                                 vertex_layer_sizes)
from hypertiling.util import n_cell_centered

CASES = [(7, 3, 7), (5, 4, 5), (4, 5, 5), (3, 7, 8), (4, 6, 4), (6, 4, 4), (7, 7, 3), (3, 8, 6), (10, 3, 5)]


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setattr(ion, "htprint", lambda *args, **kwargs: None)


def _match(points, reference, tol=1e-8):
    """Index into reference of every point; asserts a one-to-one match within tol."""
    pts = np.column_stack([points.real, points.imag])
    ref = np.column_stack([reference.real, reference.imag])
    dist, idx = cKDTree(ref).query(pts)
    assert dist.max() < tol
    assert len(set(idx.tolist())) == len(points) == len(reference)
    return idx


@pytest.mark.parametrize("p, q, n", CASES)
@pytest.mark.parametrize("reflection", [False, True])
def test_layers_are_complete(p, q, n, reflection):
    res = relator_lattice(p, q, n, reflection=reflection)
    counts = np.bincount(res["layer"], minlength=n)
    assert counts.tolist() == vertex_layer_sizes(p, q, n)
    assert len(res["coords"]) == n_cell_centered(p, q, n)
    assert (np.diff(res["layer"]) >= 0).all()  # numbered layer by layer
    if q == 3:  # vertex layers are GRC's layers
        assert counts.tolist() == GRC_util.n2polyN(p, q, n).tolist()


@pytest.mark.parametrize("p, q, n", CASES)
def test_geometry_and_adjacency(p, q, n):
    res = relator_lattice(p, q, n)
    coords, nbrs, layer = res["coords"], res["nbrs"], res["layer"]
    N = len(coords)
    verts = coords[:, 1:]
    # no two sites in the same place
    centres = coords[:, 0]
    assert len(set(np.round(centres, 9).tolist())) == N
    # side k of site i (v_k to v_k+1) is the side of its neighbour that faces it, traversed backwards
    for i in range(N):
        for k in range(p):
            j = nbrs[i, k]
            if j < 0:
                continue
            m = np.flatnonzero(nbrs[j] == i)
            assert len(m) == 1
            m = m[0]
            assert abs(verts[i, k] - verts[j, (m + 1) % p]) < 1e-9
            assert abs(verts[i, (k + 1) % p] - verts[j, m]) < 1e-9
    # every pair of sites that share an edge is listed: count shared vertex pairs geometrically
    key = np.round(verts, 7)
    edges = {}
    for i in range(N):
        for k in range(p):
            e = frozenset((key[i, k], key[i, (k + 1) % p]))
            edges.setdefault(e, []).append(i)
    shared = sum(1 for sites in edges.values() if len(sites) == 2)
    assert shared == (nbrs >= 0).sum() // 2
    # interior sites have all p neighbours
    assert (nbrs[layer < n - 1] >= 0).all()
    t = RelatorTiling(p, q, n)
    A = t.adjacency()
    assert (A != A.T).nnz == 0
    assert A.sum() == (nbrs >= 0).sum()


@pytest.mark.parametrize("p, n", [(7, 6), (8, 5), (12, 4), (9, 4)])
def test_same_lattice_as_grc_for_q3(p, n):
    """For q = 3, the relator lattice is GRC's lattice with n layers: same sites, same neighbours."""
    res = relator_lattice(p, 3, n)
    g = GRC(p, 3, n, sector=False, tiling=True, nbrs=True)
    grc_centres = g.coords[:, 0]
    idx = _match(res["coords"][:, 0], grc_centres)
    grc_nbrs = g.get_nbrs_list()
    for i, row in enumerate(res["nbrs"]):
        assert sorted(idx[row[row >= 0]].tolist()) == sorted(grc_nbrs[idx[i]])
        assert res["layer"][i] == g.get_layer(int(idx[i]))


@pytest.mark.parametrize("p, q, n", [(5, 4, 4), (4, 5, 4), (4, 6, 3), (3, 7, 5), (6, 4, 3)])
def test_same_lattice_as_sr_kernels(p, q, n):
    """In general, the relator lattice is the lattice of the SR kernels with n layers (vertex layers).

    SRG lists every cell around a vertex as a neighbour (for q > 3 more than the p cells across the sides),
    so the edge neighbours are compared with the radius search of SRS instead.
    """
    res = relator_lattice(p, q, n)
    g = StaticRotationalGraph(p, q, n)
    centres = np.array([g.get_center(i) for i in range(len(g))]) * np.exp(-1j * MAGICANGLE)
    idx = _match(res["coords"][:, 0], centres)
    assert all(res["layer"][i] == g.get_layer(int(idx[i])) for i in range(len(idx)))
    s = StaticRotationalSector(p, q, n)
    centres = np.array([s.get_center(i) for i in range(len(s))]) * np.exp(-1j * MAGICANGLE)
    idx = _match(res["coords"][:, 0], centres)
    srs_nbrs = s.get_nbrs_list()
    for i, row in enumerate(res["nbrs"]):
        assert sorted(idx[row[row >= 0]].tolist()) == sorted(srs_nbrs[idx[i]])


def _standardised(table):
    """Standard numbering of a complete coset table, as todd_coxeter._Enumeration.standardised."""
    new = np.full(len(table), -1)
    new[0] = 0
    order = [0]
    for c in order:
        for d in table[c]:
            if new[d] < 0:
                new[d] = len(order)
                order.append(d)
    return tuple(tuple(int(new[table[c, x]]) for c in order) for x in range(0, table.shape[1], 2))


@pytest.mark.parametrize("label, p, q", [("R2.1", 3, 8), ("R3.1", 3, 7), ("R3.1*", 7, 3), ("R4.2", 4, 5)])
def test_engine_agrees_with_python_hlt_on_finite_groups(label, p, q):
    """Run to completion on a map from Conder's list, the numba HLT gives the coset table of todd_coxeter."""
    m = next(m for m in conder.conder_maps(p, q) if m.label == label)
    relators = todd_coxeter.map_relators(m)
    x = 2 if m.dual else 1
    reference = todd_coxeter.enumerate_cosets(relators, [[x], [3]])
    enum = TruncatedEnumeration(relators, [[x], [3]], 3, 50 * reference.index + 10_000)
    assert enum.run() == enum.defined  # closed every coset: complete
    assert _standardised(enum.compact()) == reference.perms


def test_rotation_group_relators():
    relators, subgroup, ngens = group_relators(5, 4)
    assert relators == [[1] * 5, [2] * 4, [1, 2, 1, 2]] and subgroup == [[1]] and ngens == 2
    assert group_relators(5, 4, reflection=True)[0] == todd_coxeter.triangle_relators(5, 4)


def test_tiling_interface():
    t = RelatorTiling(7, 3, 4)
    assert len(t) == 85 and len(list(t)) == 85
    assert t[0][0] == 0 and t.get_center(0) == 0 and len(t.get_vertices(0)) == 7
    assert sorted(t.get_nbrs(0).tolist()) == list(range(1, 8))
    assert t.get_layer(0) == 0 and t.get_layer(84) == 3
    assert t.get_polygon(5).get_center() == t.get_center(5)
    assert len(t.get_nbrs_list()) == 85
