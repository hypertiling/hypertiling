"""Conder's census of regular orientable maps, indexed by lattice type {p,q}.

Each map in M. Conder's list of regular orientable maps of genus 2 to 301 is
a finite quotient of the infinite {p,q} lattice that keeps all of its
symmetries, i.e. a {p,q} lattice with periodic boundary conditions.  The
sites of the lattice are the faces of the map (p-gons), so a map whose full
automorphism group (rotations and reflections) has order N has N/(2p) sites,
each with p neighbours counted with multiplicity.

Conder lists every map only once up to duality, always with p <= q.  The
dual of a listed map (faces and vertices swapped) is added here as an item
of its own, labelled ``<label>*``; self-dual maps are their own dual and
appear once.

The data file is read on first use, not on import.
"""

import gzip
import operator
import re
from functools import lru_cache
from importlib import resources
from typing import NamedTuple

import numpy as np

from ..util import _check_hyperbolic

DATA_FILE = "regular_orientable_maps_301.tsv.gz"
COLUMNS = ("label", "genus", "p", "q", "petrie", "order", "mV", "mF", "self_dual", "relators")

_LABEL = re.compile(r"^R(\d+)\.(\d+)\*?$")


class ConderMap(NamedTuple):
    """A map from Conder's list (``dual=False``) or the dual of one (``dual=True``).

    For a dual, p and q as well as mV and mF are already swapped, so the
    fields always describe the lattice whose sites are p-gons.

    Attributes
    ----------
    label : str
        Conder's label ``R<genus>.<n>``, with a trailing ``*`` for a dual.
    genus : int
        Genus of the surface.
    p, q : int
        Type {p,q}: sites are p-gons, and q of them meet at each vertex.
    petrie : int
        Length of a Petrie polygon, the subscript r in Conder's
        ``Type {p,q}_r``.  Duality does not change it.
    order : int
        Order of the full automorphism group (rotations and reflections).
    mV, mF : int
        Conder's vertex and face multiplicities.  mF is the
        :attr:`multiplicity` of the lattice; mV is the same quantity for the
        lattice whose sites are the vertices of the map.
    self_dual : bool
        Whether the map is isomorphic to its dual.
    relators : str
        Defining relators of the automorphism group of the listed map, in
        Conder's syntax, over R (rotation about a face, of order p of the
        listed map), S (rotation about a vertex, of order q of the listed
        map) and T (a reflection).  A dual keeps these relators and swaps
        the roles of R and S: there R has order q and S has order p.
    dual : bool
        True for the dual of a listed map, whose sites are the cosets of
        <S, T> instead of <R, T>.
    """

    label: str
    genus: int
    p: int
    q: int
    petrie: int
    order: int
    mV: int
    mF: int
    self_dual: bool
    relators: str
    dual: bool

    @property
    def sites(self):
        """Number of sites (faces of the map): order / (2p)."""
        return self.order // (2 * self.p)

    @property
    def multiplicity(self):
        """Adjacency-matrix entry of two neighbouring sites (mF of this record).

        It counts how many of a site's p sides border one given neighbour.
        For two different sites this is the number of edges they share, so
        each site has p/mF distinct neighbours.  In a one-site lattice every
        edge borders the site on both sides, so the value is p, twice the
        number of edges.
        """
        return self.mF


class MenuItem(NamedTuple):
    """One row of :func:`pbc_menu`.

    Attributes
    ----------
    label : str
        Conder's label of the map, ``"Rg.n"``, with ``*`` added for the dual of a listed map.
    genus : int
        Genus of the surface.
    sites : int
        Number of sites.
    multiplicity : int
        Largest number of edges two sites share (1 for a simple lattice).
    self_dual : bool
        Whether the map is isomorphic to its dual.
    """

    label: str
    genus: int
    sites: int
    multiplicity: int
    self_dual: bool


class PBCMenu(list):
    """The list of :class:`MenuItem` returned by :func:`pbc_menu`; prints as a table.

    Attributes
    ----------
    p, q : int
        Lattice type.
    total : int
        Number of items of type {p,q} before the filters were applied.
    simple : bool or None
        The ``simple`` filter of :func:`pbc_menu`.
    max_sites : int or None
        The ``max_sites`` filter of :func:`pbc_menu`.
    """

    def __init__(self, p, q, items=(), *, total=None, simple=None, max_sites=None):
        super().__init__(items)
        self.p = p
        self.q = q
        self.total = len(self) if total is None else total
        self.simple = simple
        self.max_sites = max_sites

    def _title(self):
        filters = []
        if self.simple is not None:
            filters.append("simple only" if self.simple else "multiple edges only")
        if self.max_sites is not None:
            filters.append(f"at most {self.max_sites} site{'' if self.max_sites == 1 else 's'}")
        shown = self.total if filters else len(self)
        count = f"{len(self)} of {self.total}" if filters else f"{len(self)}"
        noun = "lattice" if shown == 1 else "lattices"
        selection = f" ({', '.join(filters)})" if filters else ""
        return f"{{{self.p},{self.q}}}: {count} periodic {noun}{selection} from Conder's regular maps of genus 2 to 301"

    def __repr__(self):
        if not self:
            return self._title()
        rows = [("label", "genus", "sites", "multiplicity", "self-dual")]
        rows += [(m.label, str(m.genus), str(m.sites), str(m.multiplicity), "yes" if m.self_dual else "no") for m in self]
        widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
        lines = [self._title()]
        for row in rows:
            cells = [row[0].ljust(widths[0])]
            cells += [cell.rjust(width) for cell, width in zip(row[1:4], widths[1:4])]
            cells.append(row[4])
            lines.append("  ".join(cells))
        return "\n".join(lines)


def _read_table():
    """Read the data file shipped with the package into a list of ConderMap."""
    path = resources.files(__package__) / "data" / DATA_FILE
    with path.open("rb") as raw, gzip.open(raw, "rt", encoding="ascii") as f:
        lines = [line.rstrip("\n") for line in f if not line.startswith("#")]
    if tuple(lines[0].split("\t")) != COLUMNS:
        raise RuntimeError(f"[hypertiling] Error: {DATA_FILE} has unexpected columns {lines[0]!r}")
    maps = []
    for line in lines[1:]:
        label, genus, p, q, petrie, order, mV, mF, self_dual, relators = line.split("\t")
        maps.append(ConderMap(label, int(genus), int(p), int(q), int(petrie), int(order),
                              int(mV), int(mF), self_dual == "1", relators, False))
    return maps


def _dual(m):
    return m._replace(label=m.label + "*", p=m.q, q=m.p, mV=m.mF, mF=m.mV, dual=True)


def _menu_order(m):
    genus, index = _LABEL.match(m.label).groups()
    return (m.sites, m.multiplicity, int(genus), int(index), m.dual)


@lru_cache(maxsize=None)
def _index():
    """Map each (p, q) to its maps, listed ones and duals, in menu order."""
    index = {}
    for m in _read_table():
        index.setdefault((m.p, m.q), []).append(m)
        if not m.self_dual:
            index.setdefault((m.q, m.p), []).append(_dual(m))
    return {pq: tuple(sorted(maps, key=_menu_order)) for pq, maps in index.items()}


def _as_type(p, q):
    """Return p and q as ints, raising ValueError as hypertiling does for invalid types."""
    try:
        p, q = operator.index(p), operator.index(q)  # also accepts numpy integers
    except TypeError:
        raise ValueError("[hypertiling] Error: p and q must be integers >= 3.") from None
    _check_hyperbolic(p, q)
    return p, q


def conder_maps(p, q):
    """All maps of type {p,q}, listed ones and duals, in the order of :func:`pbc_menu`.

    Parameters
    ----------
    p, q : int
        Lattice type: sites are p-gons, and q of them meet at each vertex.

    Returns
    -------
    tuple of ConderMap
        Empty if Conder's census has no map of this type.

    Raises
    ------
    ValueError
        If p and q are not integers >= 3 with (p-2)(q-2) > 4.
    """
    return _index().get(_as_type(p, q), ())


def pbc_menu(p, q, *, simple=None, max_sites=None):
    """List the {p,q} lattices with periodic boundary conditions that keep every lattice symmetry.

    Each item is a regular orientable map from Conder's census of genus 2 to
    301, or the dual of one (label ending in ``*``).  Its sites are the
    p-gons of the lattice, and each site has p neighbours, counted with
    multiplicity.

    Parameters
    ----------
    p, q : int
        Lattice type: sites are p-gons, and q of them meet at each vertex.
    simple : bool or None, default None
        True keeps only lattices whose neighbouring sites share a single
        edge (multiplicity 1, no multiple edges), False only the others,
        and None keeps both.
    max_sites : int or None, default None
        If given, keep only lattices with at most this many sites.

    Returns
    -------
    PBCMenu
        A list of ``MenuItem(label, genus, sites, multiplicity, self_dual)``,
        sorted by sites, multiplicity, genus and entry number, with ties
        broken by putting a map before its dual.  ``multiplicity`` m is the
        adjacency-matrix entry of two neighbouring sites.  For two different
        sites it is the number of edges they share, so each site has p/m
        distinct neighbours.  (In a one-site lattice every edge borders the
        site on both sides, and m = p.)  The list prints as a table whose title gives the number of
        items, out of how many when a filter is active.

    Raises
    ------
    ValueError
        If p and q are not integers >= 3 with (p-2)(q-2) > 4, if simple is
        not True, False or None, or if max_sites is not an integer or None.

    Examples
    --------
    >>> pbc_menu(7, 3, max_sites=100)
    {7,3}: 2 of 10 periodic lattices (at most 100 sites) from Conder's regular maps of genus 2 to 301
    label  genus  sites  multiplicity  self-dual
    R3.1*      3     24             1  no
    R7.1*      7     72             1  no
    """
    p, q = _as_type(p, q)
    if simple is not None:
        if not isinstance(simple, (bool, np.bool_)):
            raise ValueError("[hypertiling] Error: simple must be True, False or None.")
        simple = bool(simple)
    if max_sites is not None:
        try:
            if isinstance(max_sites, (bool, np.bool_)):
                raise TypeError
            max_sites = operator.index(max_sites)
        except TypeError:
            raise ValueError("[hypertiling] Error: max_sites must be an integer or None.") from None
    maps = conder_maps(p, q)
    items = [MenuItem(m.label, m.genus, m.sites, m.multiplicity, m.self_dual) for m in maps
             if (simple is None or (m.multiplicity == 1) == simple)
             and (max_sites is None or m.sites <= max_sites)]
    return PBCMenu(p, q, items, total=len(maps), simple=simple, max_sites=max_sites)
