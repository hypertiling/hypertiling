"""User-facing class for a {p,q} lattice with periodic boundary conditions.

:class:`HyperbolicPBCGraph` picks an item of :func:`.conder.pbc_menu` by its
label and builds its lattice with :func:`.graph.map_graph`.  Lattices are
cached, so building the same item twice costs only the lookup.
"""

from functools import lru_cache

from ..ion import htprint
from ..kernel_abc import Graph
from . import conder, graph


@lru_cache(maxsize=64)
def _lattice(m):
    """The lattice of a menu item, cached: building the largest ones takes a few tenths of a second."""
    return graph.map_graph(m)


def _multiplicity(nbrs):
    """Largest number of edges between one pair of sites; in a one-site lattice, the number of loops."""
    if len(nbrs) == 1:
        return len(nbrs[0]) // 2  # every edge is a loop, which the site lists twice
    return max(max(row.count(j) for j in set(row)) for row in nbrs)


class HyperbolicPBCGraph(Graph):
    """A hyperbolic {p,q} lattice with periodic boundary conditions, from Conder's census of regular maps.

    The sites are the p-gons of a regular map of type {p,q}: a finite quotient of the infinite {p,q}
    lattice that keeps all of its symmetries.  Every site has p neighbours, counted with multiplicity,
    and q sites meet at every vertex.

    Parameters
    ----------
    p, q : int
        Lattice type: sites are p-gons, and q of them meet at each vertex.
    label : str
        Label of an item of :func:`hypertiling.pbc.pbc_menu`, such as ``"R3.1"`` (a listed map) or
        ``"R3.1*"`` (the dual of one).

    Raises
    ------
    ValueError
        If p and q are not a hyperbolic type, or if the menu of type {p,q} has no item ``label``.

    Notes
    -----
    In most lattices of Conder's census, two neighbouring sites share more than one edge, so the graph is
    a multigraph: a neighbour appears several times in a site's list, and the adjacency matrix holds the
    number of shared edges.  Building such a lattice prints a Warning that names this edge multiplicity.
    Use ``pbc_menu(p, q, simple=True)`` to list only the simple lattices.

    Attributes
    ----------
    p, q : int
        Lattice type.
    n : int
        Number of sites.
    label : str
        The menu label.
    map : hypertiling.pbc.conder.ConderMap
        Conder's record of the map (genus, group order, relators, ...).
    lattice : hypertiling.pbc.graph.CosetGraph
        Neighbour lists, coset table and the edges on the sides of every site.
    multiplicity : int
        Largest number of edges two sites share (1 for a simple graph); in a one-site lattice, the
        number of loops.

    Examples
    --------
    >>> g = HyperbolicPBCGraph(7, 3, "R3.1*")  # the Klein quartic's 24 heptagons
    >>> len(g), g.get_nbrs(0)
    (24, [2, 1, 3, 6, 11, 7, 4])
    """

    def __init__(self, p: int, q: int, label: str):
        maps = conder.conder_maps(p, q)  # validates p and q
        found = [m for m in maps if m.label == label]
        if not found:
            raise ValueError(f"[hypertiling] Error: the menu of type {{{p},{q}}} has no item {label!r}; "
                             f"see hypertiling.pbc.pbc_menu({p}, {q}).")
        self.map = found[0]
        self.label = label
        self.lattice = _lattice(self.map)
        super().__init__(self.map.p, self.map.q, len(self.lattice.nbrs))

        self.multiplicity = _multiplicity(self.lattice.nbrs)
        if self.multiplicity > 1:
            if self.n == 1:
                what = f"its single site borders itself on all {p} sides through {self.multiplicity} loops"
            else:
                what = f"neighbouring sites share {self.multiplicity} edges"
            htprint("Warning", f"{label} is a multigraph with edge multiplicity {self.multiplicity}: {what}, "
                               "so neighbours repeat in the neighbour lists and the adjacency matrix holds edge "
                               "counts. Use pbc_menu(p, q, simple=True) for simple lattices.")

    def __repr__(self):
        return f"HyperbolicPBCGraph {{{self.p},{self.q}}} {self.label}: {self.n} sites, genus {self.map.genus}"

    def __len__(self):
        """Number of sites."""
        return self.n

    def get_nbrs(self, index: int) -> list:
        """Neighbours of site ``index`` in cyclic order, one entry per side (p entries)."""
        return list(self.lattice.nbrs[index])

    def get_nbrs_list(self) -> list:
        """Neighbour lists of all sites, in hypertiling's format: ``nbrs[i]`` has p entries in cyclic order."""
        return [list(row) for row in self.lattice.nbrs]

    def adjacency(self):
        """Adjacency matrix as a scipy CSR matrix of integers: entry (i, j) counts the edges i and j share.

        A loop counts twice on the diagonal, so every row sums to p.
        """
        return graph.adjacency_matrix(self.lattice.nbrs)
