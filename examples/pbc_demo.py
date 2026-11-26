"""Demo: hyperbolic {p,q} lattices with periodic boundary conditions.

Pick p and q, optionally a size, and get the lattice of a regular map from
Conder's census: every site is a p-gon with p neighbours, q sites meet at
every vertex, and the whole symmetry group of the {p,q} lattice survives.

Run with ``python examples/pbc_demo.py``.
"""

import time

import numpy as np

from hypertiling.pbc import pbc_menu
from hypertiling.pbc.conder import conder_maps
from hypertiling.pbc.graph import _other_sides, adjacency_matrix, map_graph


def pbc_graph(p, q, sites=None, simple=True):
    """The first menu item of type {p,q} (with the given number of sites), built as a lattice.

    simple=True skips lattices with multiple edges. Returns the map record,
    the lattice (neighbour lists, coset table, sides) and the adjacency matrix.
    """
    for m in conder_maps(p, q):
        if (sites is None or m.sites == sites) and (not simple or m.multiplicity == 1) and m.sites > 1:
            lattice = map_graph(m)
            return m, lattice, adjacency_matrix(lattice.nbrs)
    raise ValueError(f"no {'simple ' if simple else ''}{{{p},{q}}} lattice with {sites} sites; see pbc_menu({p}, {q})")


def demo():
    start = time.perf_counter()
    
    print("------------------------------------------------------------------")
    print(pbc_menu(9, 3, simple=True))
    print("------------------------------------------------------------------")
    print("\n")
    print("------------------------------------------------------------------")
    print(pbc_menu(3, 9, simple=True))
    print("------------------------------------------------------------------")

    for p, q, sites in [(8, 8, None), (8, 8, 98), (3, 7, 56), (7, 3, None), (5, 4, None), (3, 7, 4060)]:
    # for p, q, sites in [(3, 9, 108), (3, 9, 3420), (9, 3, 36), (9, 3, 1140)]:
        start = time.perf_counter()
        m, lattice, A = pbc_graph(p, q, sites)
        seconds = time.perf_counter() - start
        rows = np.unique(A.sum(axis=1))
        print(f"{{{p},{q}}} {m.label:9} genus {m.genus:3}  {m.sites:5} sites  row sums {rows}  "
              f"built in {seconds:.3f} s")


def gf2_rank(rows):
    """Rank over GF(2) of a matrix whose rows are Python ints used as bit vectors."""
    pivots, rank = {}, 0
    for r in rows:
        while r:
            top = r.bit_length() - 1
            if top not in pivots:
                pivots[top], rank = r, rank + 1
                break
            r ^= pivots[top]
    return rank


def surface_counts(lattice):
    """F, E, V, the number of independent non-contractible loops, and the set of vertex degrees.

    The sites are the faces and the sides name the edges. Walking around the
    vertices gives V, with the q edges around each. The loops are the rank of
    the first homology over GF(2): cycles of the site graph modulo the
    boundaries of the vertices, dim ker d1 - rank d2 = (E - rank d1) - rank d2.
    """
    nbrs, sides = lattice.nbrs, lattice.sides
    p = len(nbrs[0])
    edge_of = np.ravel(sides)  # side k of site c is at c * p + k
    F, E = len(nbrs), len(set(edge_of.tolist()))

    # d1: each edge -> the two sites on its sides (a loop gives 0 over GF(2))
    d1 = [0] * E
    for side, e in enumerate(edge_of.tolist()):
        d1[e] ^= 1 << (side // p)

    # vertices: after crossing an edge into a site, cross the side just before it
    other = _other_sides(sides, p)
    step = ((other // p) * p + (other % p - 1) % p).tolist()
    seen, d2, around = [False] * len(step), [], []
    for start in range(len(step)):
        if seen[start]:
            continue
        boundary, side = 0, start
        around.append(0)
        while not seen[side]:
            seen[side] = True
            boundary ^= 1 << int(edge_of[side])
            side = step[side]
            around[-1] += 1
        d2.append(boundary)
    V = len(d2)
    loops = (E - gf2_rank(d1)) - gf2_rank(d2)
    return (F, E, V, loops), set(around)


def test(cases=((8, 8, 98, True), (8, 8, 100, False), (3, 7, 56, True), (7, 3, 24, True), (8, 3, None, True))):
    """Compare F, E, V and the non-contractible loops with what Conder's record says."""
    print("\ncheck against Conder's data: Order = |Aut|, F = Order/2p, E = Order/4, V = Order/2q, loops = 2g")
    for p, q, sites, simple in cases:
        m, lattice, _ = pbc_graph(p, q, sites, simple)
        got, around = surface_counts(lattice)
        assert around == {q}, around  # q sites at every vertex
        want = (m.order // (2 * m.p), m.order // 4, m.order // (2 * m.q), 2 * m.genus)
        assert got[0] - got[1] + got[2] == 2 - 2 * m.genus  # Euler
        print(f"{{{p},{q}}} {m.label:8} F, E, V, loops = {got}  expected {want}  "
              f"{'OK' if got == want else 'MISMATCH'}")
        assert got == want, m.label


if __name__ == "__main__":
    demo()
    # test()
