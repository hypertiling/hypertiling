"""User-facing class for a {p,q} lattice with periodic boundary conditions.

:class:`HyperbolicPBCGraph` picks an item of :func:`.conder.pbc_menu`, by its number of sites or by its
label, and builds its lattice with :func:`.graph.map_graph`.  :meth:`HyperbolicPBCGraph.from_relators`
builds the lattice of a regular map outside the menu, such as a torus, with :func:`.graph.coset_graph`.
Lattices of the menu are cached, so building the same item twice costs only the lookup.
"""

import bisect
import operator
from functools import lru_cache
from typing import NamedTuple, Union

import numpy as np

from ..ion import htprint
from ..kernel_abc import MAGICANGLE, Graph, GraphExtended
from . import conder, graph, todd_coxeter, words


@lru_cache(maxsize=64)
def _lattice(m):
    """The lattice of a menu item, cached: building the largest ones takes a few tenths of a second."""
    return graph.map_graph(m)


def _multiplicity(nbrs):
    """Largest number of edges between one pair of sites; in a one-site lattice, the number of loops."""
    if len(nbrs) == 1:
        return len(nbrs[0]) // 2  # every edge is a loop, which the site lists twice
    return max(max(row.count(j) for j in set(row)) for row in nbrs)


def _sites(count):
    """'1 site', '24 sites'."""
    return f"{count} site{'' if count == 1 else 's'}"


def _types_with_label(label):
    """The types {p,q} whose menu has an item with this label, for an error message."""
    return sorted(pq for pq, maps in conder._index().items() if any(m.label == label for m in maps))


def _menu_item(p, q, n):
    """The record of the item of pbc_menu(p, q) that n selects, by its number of sites (int) or its label (str).

    A number of sites selects the first item with that many sites in menu order, which is a simple lattice if
    there is one.  A self-dual map Rg.n is listed once; the label ``"Rg.n*"`` selects its dual, an isomorphic
    lattice whose sites are the vertices of Rg.n.
    """
    maps = conder.conder_maps(p, q)  # validates p and q
    if isinstance(n, str):
        for m in maps:
            if m.label == n:
                return m
        for m in maps:
            if m.self_dual and n == m.label + "*":
                return conder._dual(m)
        others = [f"{{{a},{b}}}" for a, b in _types_with_label(n)]
        hint = f"; {n!r} is an item of type {' and '.join(others)}" if others else ""
        raise ValueError(f"[hypertiling] Error: the menu of type {{{p},{q}}} has no item {n!r}{hint}. "
                         f"See hypertiling.pbc_menu({p}, {q}).")
    try:
        if isinstance(n, (bool, np.bool_)):
            raise TypeError
        sites = operator.index(n)  # also accepts numpy integers, but not floats such as 24.0
    except TypeError:
        raise ValueError(f"[hypertiling] Error: n must be a number of sites (an integer) or the label of an item of "
                         f"hypertiling.pbc_menu({p}, {q}) (a string), not {n!r}.") from None
    found = [m for m in maps if m.sites == sites]
    if found:
        if len(found) > 1:
            htprint("Status", f"the menu of type {{{p},{q}}} has {len(found)} lattices with {_sites(sites)} "
                              f"({', '.join(m.label for m in found)}); n = {sites} selects the first, "
                              f"{found[0].label}.")
        return found[0]
    sizes = sorted({m.sites for m in maps})
    if not sizes:
        raise ValueError(f"[hypertiling] Error: Conder's census has no lattice of type {{{p},{q}}}; "
                         "HyperbolicPBCGraph.from_relators builds the lattices of other regular maps.")
    k = bisect.bisect_left(sizes, sites)
    if k == 0:
        nearest = f"the smallest has {_sites(sizes[0])}"
    elif k == len(sizes):
        nearest = f"the largest has {_sites(sizes[-1])}"
    else:
        nearest = f"the nearest sizes are {sizes[k - 1]} and {_sites(sizes[k])}"
    raise ValueError(f"[hypertiling] Error: the menu of type {{{p},{q}}} has no lattice with {_sites(sites)}; "
                     f"{nearest}. See hypertiling.pbc_menu({p}, {q}).")


def _orders(p, q):
    """p and q as ints for from_relators, which also takes flat and spherical types."""
    try:
        if isinstance(p, (bool, np.bool_)) or isinstance(q, (bool, np.bool_)):
            raise TypeError
        p, q = operator.index(p), operator.index(q)
    except TypeError:
        p = q = 0
    if p < 3 or q < 3:
        raise ValueError("[hypertiling] Error: p and q must be integers >= 3.")
    return p, q


class _Relators(NamedTuple):
    """How a lattice from relators is built: coset_graph(p, q, relators, dual=dual, max_cosets=max_cosets)."""

    p: int
    q: int
    relators: object  # a string in Conder's syntax, or a list of words
    dual: bool
    max_cosets: int


class HyperbolicPBCGraph(GraphExtended):
    """A hyperbolic {p,q} lattice with periodic boundary conditions, from Conder's census of regular maps.

    The sites are the p-gons of a regular map of type {p,q}: a finite quotient of the infinite {p,q}
    lattice that keeps all of its symmetries, on a closed orientable surface of genus 2 to 301.  Every
    site has p neighbours, counted with multiplicity, and q sites meet at every vertex.  Like every graph
    kernel, it is also built by the factory, as ``HyperbolicGraph(p, q, n, kernel="PBC")``, and
    :func:`hypertiling.pbc_menu` lists the lattices there are.

    Parameters
    ----------
    p, q : int
        Lattice type: sites are p-gons, and q of them meet at each vertex.
    n : int or str
        The size, as for every kernel.  An int selects the first item of ``pbc_menu(p, q)`` with exactly
        n sites, which is a simple lattice if there is one.  A str selects an item by its label, such as
        ``"R3.1"`` (a listed map) or ``"R3.1*"`` (the dual of one).  The menu lists a self-dual map Rg.n
        once; ``"Rg.n*"`` selects its dual, an isomorphic lattice whose sites are the vertices of Rg.n.

    Raises
    ------
    ValueError
        If p and q are not a hyperbolic type, or if the menu of type {p,q} has no item with n sites (the
        message names the nearest sizes) or with the label n.

    Notes
    -----
    In most lattices of Conder's census, two neighbouring sites share more than one edge, so the graph is
    a multigraph: a neighbour appears several times in a site's list, and the adjacency matrix holds the
    number of shared edges.  Building such a lattice prints a Warning that names this edge multiplicity.
    Use ``pbc_menu(p, q, simple=True)`` to list only the simple lattices.

    :meth:`from_relators` builds the lattice of a regular map outside the menu, such as a torus.

    Please cite Conder's census when you use these lattices:

    * M. Conder and P. Dobcsányi, Determination of all regular maps of small genus, J. Combin. Theory
      Ser. B 81, 224-242 (2001), https://doi.org/10.1006/jctb.2000.2008
    * M. Conder, Regular maps and hypermaps of Euler characteristic -1 to -200, J. Combin. Theory
      Ser. B 99, 455-459 (2009), https://doi.org/10.1016/j.jctb.2008.09.003
    * M. Conder, Regular orientable maps of genus 2 to 301 (2012, corrected 2013),
      https://www.math.auckland.ac.nz/~conder/RegularOrientableMaps301.txt

    Attributes
    ----------
    p, q : int
        Lattice type.
    n : int
        Number of sites.
    label : str or None
        The menu label; None for a lattice from :meth:`from_relators`.
    map : hypertiling.pbc.conder.ConderMap or None
        Conder's record of the map (genus, group order, relators, ...); None for a lattice from relators.
    relators : str or None
        The relators that :meth:`from_relators` got, in Conder's syntax; None for a menu item, whose
        relators are ``map.relators``.
    lattice : hypertiling.pbc.graph.CosetGraph
        Neighbour lists, coset table and the edges on the sides of every site.
    multiplicity : int
        Largest number of edges two sites share (1 for a simple graph); in a one-site lattice, the
        number of loops.
    phi, qhi, r, h, hd, hr : float
        As for every :class:`hypertiling.kernel_abc.GraphExtended`, those of the infinite {p,q} lattice,
        whose local geometry the periodic lattice keeps: h is the edge length, hr the distance from the
        centre of a site to its vertices.  For a flat or spherical lattice from :meth:`from_relators`,
        r, h, hd and hr are nan.

    Examples
    --------
    >>> g = HyperbolicPBCGraph(7, 3, 24)  # the Klein quartic's 24 heptagons
    >>> g
    HyperbolicPBCGraph {7,3} R3.1*: 24 sites, genus 3
    >>> len(g), g.get_nbrs(0)
    (24, [2, 1, 3, 6, 11, 7, 4])
    """

    def __init__(self, p: int, q: int, n: Union[int, str]):
        m = _menu_item(p, q, n)
        self._setup(m.p, m.q, _lattice(m), label=m.label, record=m)

    @classmethod
    def from_relators(cls, p: int, q: int, relators, *, max_cosets: int = todd_coxeter.DEFAULT_MAX_COSETS):
        """The {p,q} lattice of the regular map whose automorphism group has these relators.

        The group is <R, S, T | R^p, S^q, T^2, (R*S)^2, (R*T)^2, (S*T)^2, relators>, as in
        :func:`hypertiling.pbc.coset_graph`: R rotates a site by one side, S rotates by one step about a
        vertex of it, and T is a reflection that keeps both.  For the result to be a {p,q} lattice, the
        group must be the full automorphism group of an orientable regular map of type {p,q}.  This builds
        lattices outside Conder's census, such as tori, or those of other lists of regular maps; the
        flat types {4,4}, {3,6} and {6,3} and the spherical ones are allowed too.

        Parameters
        ----------
        p, q : int
            Lattice type, both at least 3: sites are p-gons, and q of them meet at each vertex.
        relators : str or list of words
            Relators in addition to the six above, as one string in Conder's syntax, such as
            ``"(R * S^-1)^5"``, or as words (lists of the letters 1, 2, 3 for R, S, T and -1, -2, -3
            for their inverses, see :mod:`hypertiling.pbc.words`); ``""`` for none.
        max_cosets : int, default 1_000_000
            Passed on to :func:`hypertiling.pbc.todd_coxeter.enumerate_cosets`.

        Returns
        -------
        HyperbolicPBCGraph
            With ``label`` and ``map`` None.  A Warning is printed unless every site has p sides and q
            sites meet at every vertex.

        Raises
        ------
        ValueError
            If p or q is not an integer >= 3, if the relators are not a string in Conder's syntax or a
            list of words, or if max_cosets is not a positive integer.
        RuntimeError
            If the coset enumeration gives up, for instance because the group is infinite.

        Examples
        --------
        >>> torus = HyperbolicPBCGraph.from_relators(4, 4, "(R * S^-1)^5")  # the 5 x 5 square lattice
        >>> torus
        HyperbolicPBCGraph {4,4} from relators '(R * S^-1)^5': 25 sites, genus 1
        >>> klein = HyperbolicPBCGraph.from_relators(3, 7, "(R * S^-2)^4")  # Conder's relator for R3.1
        >>> klein.get_nbrs_list() == HyperbolicPBCGraph(3, 7, "R3.1").get_nbrs_list()
        True
        """
        p, q = _orders(p, q)
        if not isinstance(relators, str):  # lists of plain ints, which dual() can read again
            relators = [todd_coxeter._letters(word) for word in todd_coxeter._words("relators", relators)]
        lattice = graph.coset_graph(p, q, relators, max_cosets=max_cosets)  # checks a string and max_cosets
        text = relators if isinstance(relators, str) else ", ".join(words.format_word(w) for w in relators)
        g = cls.__new__(cls)
        g._setup(p, q, lattice, relators=text, source=_Relators(p, q, relators, False, max_cosets))
        return g

    def _setup(self, p, q, lattice, *, label=None, record=None, relators=None, source=None):
        """Set the attributes of a lattice of type {p,q}, for __init__, from_relators and dual."""
        n = len(lattice.nbrs)
        if (p - 2) * (q - 2) > 4:
            super().__init__(p, q, n)
        else:  # flat or spherical, from relators: GraphExtended has only hyperbolic lengths
            Graph.__init__(self, p, q, n)
            self.phi, self.qhi = 2 * np.pi / p, 2 * np.pi / q
            self.r = self.h = self.hd = self.hr = float("nan")
            self.mangle = MAGICANGLE
            self._nbrs = None
        self.label, self.map, self.relators, self.lattice = label, record, relators, lattice
        self._source, self._cycles = source, None
        self.multiplicity = _multiplicity(lattice.nbrs)
        if self.multiplicity > 1:
            if n == 1:
                what = f"its single site borders itself on all {p} sides through {self.multiplicity} loops"
            else:
                what = f"neighbouring sites share {self.multiplicity} edges"
            hint = " Use pbc_menu(p, q, simple=True) for simple lattices." if record is not None else ""
            htprint("Warning", f"{label or 'this lattice'} is a multigraph with edge multiplicity "
                               f"{self.multiplicity}: {what}, so neighbours repeat in the neighbour lists and the "
                               f"adjacency matrix holds edge counts.{hint}")

    def __repr__(self):
        if self.label is not None:
            name = self.label
        else:
            name = f"{'dual of the lattice ' if self._source.dual else ''}from relators {self.relators!r}"
        return f"HyperbolicPBCGraph {{{self.p},{self.q}}} {name}: {_sites(self.n)}, genus {self.genus}"

    def __len__(self):
        """Number of sites."""
        return self.n

    def __getitem__(self, index):
        """Neighbours of site ``index``, as :meth:`get_nbrs`."""
        return self.get_nbrs(index)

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

    def get_edges(self) -> np.ndarray:
        """The two sites of every edge of the lattice.

        Returns
        -------
        numpy.ndarray of int64, shape (E, 2)
            One row per edge, E = n p / 2.  Row e is the edge numbered e in ``lattice.sides``, the edge on
            side k of site c where ``lattice.sides[c][k] == e``, and lists the sites of its two sides, that
            of the smaller side c * p + k first.  Two sites that share several edges appear in several
            rows, and a loop lists its site twice.  The edges of
            :class:`hypertiling.pbc.surface.SurfaceEmbedding` are numbered the same way.

        Examples
        --------
        >>> HyperbolicPBCGraph(7, 3, 24).get_edges()[:3]
        array([[0, 2],
               [0, 1],
               [1, 2]])
        """
        return graph._edge_sides(self.lattice.sides) // self.p

    def _vertex_cycles(self):
        if self._cycles is None:
            self._cycles = graph._vertex_cycles(self.lattice.nbrs, self.lattice.sides)
        return self._cycles

    def get_vertex_cycles(self) -> list:
        """The sites around every vertex of the lattice.

        Returns
        -------
        list of list of int
            One list per vertex, n p / q of them: the q sites around it in cyclic order, in the same sense
            as the neighbour lists run around the sites.  A site that meets a vertex more than once
            appears more than once.  Vertex v is the corner n + E + v of
            :func:`hypertiling.pbc.surface.flag_mesh`: the vertices are numbered in the order of the
            smallest side c * p + k that ends at them.

        Examples
        --------
        >>> g = HyperbolicPBCGraph(7, 3, 24)
        >>> len(g.get_vertex_cycles()), g.get_vertex_cycles()[0]
        (56, [0, 2, 1])
        """
        return [list(cycle) for cycle in self._vertex_cycles()]

    @property
    def genus(self) -> int:
        """Genus g of the closed orientable surface that the lattice lives on: n - E + V = 2 - 2g."""
        if self.map is not None:
            return self.map.genus
        return (2 - (self.n - self.n * self.p // 2 + len(self._vertex_cycles()))) // 2

    def dual(self):
        """The dual lattice, of type {q,p}: its sites are the vertices of this lattice, on the same surface.

        For a menu item, this is the item with ``*`` added to or removed from the label.  The sites of the
        dual are numbered on their own, not as in :meth:`get_vertex_cycles`.

        Returns
        -------
        HyperbolicPBCGraph
            ``len(self.get_vertex_cycles())`` sites with q neighbours each, and as many edges as this
            lattice.  The dual of the dual is this lattice again.

        Examples
        --------
        >>> HyperbolicPBCGraph(7, 3, "R3.1*").dual()
        HyperbolicPBCGraph {3,7} R3.1: 56 sites, genus 3
        """
        if self.map is not None:
            return type(self)(self.q, self.p, self.label[:-1] if self.label.endswith("*") else self.label + "*")
        source = self._source._replace(dual=not self._source.dual)
        lattice = graph.coset_graph(source.p, source.q, source.relators, dual=source.dual,
                                    max_cosets=source.max_cosets)
        g = type(self).__new__(type(self))
        g._setup(self.q, self.p, lattice, relators=self.relators, source=source)
        return g
