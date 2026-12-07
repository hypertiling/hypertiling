"""DRAFT: open-boundary {p,q} lattices from the relators of the PBC code.

This module is an experiment, not part of the public API.  It builds the same
kind of output as the GRC kernel (cell centres, vertices and neighbour lists
of a finite patch of the infinite {p,q} lattice), but with the machinery of
:mod:`hypertiling.pbc`: the lattice comes from a coset table of the triangle
group, and neighbours from the transport rule of :mod:`.graph`.

How it works
------------
The infinite lattice is the coset space of H = <R> in the rotation group

    G+ = <R, S | R^p, S^q, (R*S)^2>,

the triangle relators of :func:`.todd_coxeter.triangle_relators` without the
reflection T (``reflection=True`` uses all six relators and H = <R, T>, as the
PBC code does; the lattice is the same, the enumeration about twice as slow).
Without Conder's extra relators G+ is infinite, so the HLT enumeration of
:mod:`.todd_coxeter` never finishes.  Here it is simply stopped once the
table holds the requested number of sites:

1.  **Truncated HLT** (numba port of ``todd_coxeter._Enumeration``): cosets
    are closed in order of definition until the next closing could overflow
    a table sized to ``slack`` times the number of sites wanted.  Every
    relator cycle S^q closes a whole vertex star, so the table grows by
    complete *vertex layers* (sites that share a vertex with the previous
    layer), the layer convention of the SR kernels, see
    :func:`hypertiling.util.n_cell_centered`.  For q = 3 these are also the
    GRC layers (sites that share an edge with the previous layer).  When the
    enumeration stops, every inner layer is complete; only the outermost one
    is partial, and HLT fills it as an angular sweep, not evenly, which is
    why the result is cropped to complete layers (step 4).
2.  **Neighbours** by the rule of :func:`.graph._neighbour_lists`: site 0 has
    the neighbours 0*R*S*R^(k+1), and nbrs(c*x) = nbrs(c)*x for
    x in R, R^-1, S, S^-1, by a breadth-first search over the table.
3.  **Positions**: G acts on the map from the right, so site c*x is the image
    of site c under the isometry of x.  R is the rotation by 2*pi/p about the
    origin and S the rotation by 2*pi/q about the vertex r (r = the
    fundamental radius, GRC's convention); with both counter-clockwise,
    R*S is a half-turn.  The same search multiplies 2x2 SU(1,1) matrices,
    M(c*x) = M(x) M(c), and the centre and vertices of site c are M(c)
    applied to 0 and to r*exp(2*pi*i*k/p).
4.  **Layers**: a breadth-first search over vertex stars (walking around each
    vertex with the cyclic neighbour lists) assigns every site its vertex
    layer and checks that every star inside the patch closes after q sites.
    The patch is cropped to layers 0, ..., n-1 and renumbered layer by layer.

The enumeration is checked, not trusted: the number of sites in every layer
must equal the exact count and the adjacency must be symmetric; otherwise
the table is enlarged and the enumeration resumed.  In all cases tried,
``slack=1.02`` (2 % more cosets than sites) suffices, and the transported
lists already contain every edge inside the patch, also those between two
sites of the outermost layer, without enumerating the next layer.

Output conventions
------------------
``coords[i]`` is ``[centre, v_0, ..., v_{p-1}]`` with counter-clockwise
vertices, like GRC with ``sector=False``.  ``nbrs[i, k]`` is the site across
the side from ``v_k`` to ``v_{k+1}``, or -1 if that site is outside the patch,
so the lists are in cyclic order (GRC's are not).

The positions are plain double precision; they agree with GRC's double-double
coordinates to about 2e-15 for lattices of up to 5e5 cells.  For timings
against GRC, run ``tools/bench_obc_relators.py``.
"""

import math
import time

import numpy as np
from scipy import sparse

from .. import check_numba
from ..kernel_abc import Graph
from ..kernel.hyperpolygon import HyperPolygon
from ..util import _check_hyperbolic, fundamental_radius
from ..pbc import todd_coxeter

if check_numba.AVAILABLE:
    from numba import njit

    _jit = njit(cache=True)
else:  # pragma: no cover - pure Python fallback, very slow
    def _jit(f):
        return f

R, S, T = 1, 2, 3


# ------------------------------------------------------------------------------------------ truncated HLT, in numba
# A port of todd_coxeter._Enumeration to arrays.  table[c, x] is the coset c * x or -1, with the columns
# R, R^-1, S, S^-1 (, T, T^-1): the inverse of column x is x ^ 1.  parent[c] == c for a live coset.
# st[0] is the number of cosets defined (the next free row), st[1] the number of cosets killed by coincidences.

@_jit
def _rep(parent, c):
    root = c
    while parent[root] != root:
        root = parent[root]
    while c != root:
        nxt = parent[c]
        parent[c] = root
        c = nxt
    return root


@_jit
def _merge(parent, queue, qlen, a, b):
    a = _rep(parent, a)
    b = _rep(parent, b)
    if a == b:
        return qlen
    if b < a:
        a, b = b, a
    parent[b] = a
    queue[qlen] = b
    return qlen + 1


@_jit
def _coincidence(table, parent, queue, a, b):
    """Merge a and b and every pair this forces (COINCIDENCE); returns the number of cosets killed."""
    ncols = table.shape[1]
    qlen = _merge(parent, queue, 0, a, b)
    i = 0
    while i < qlen:
        g = queue[i]
        i += 1
        for x in range(ncols):
            d = table[g, x]
            if d < 0:
                continue
            xi = x ^ 1
            table[d, xi] = -1
            mu = _rep(parent, g)
            nu = _rep(parent, d)
            e = table[mu, x]
            if e >= 0:
                qlen = _merge(parent, queue, qlen, nu, e)
            else:
                e = table[nu, xi]
                if e >= 0:
                    qlen = _merge(parent, queue, qlen, mu, e)
                else:
                    table[mu, x] = nu
                    table[nu, xi] = mu
    return qlen


@_jit
def _scan(table, parent, queue, F, lo, hi, alpha, st):
    """Trace the relator F[lo:hi] from alpha, defining cosets to close it (SCANANDFILL)."""
    f = alpha
    b = alpha
    i = lo
    j = hi - 1
    while True:
        while i <= j:
            nx = table[f, F[i]]
            if nx < 0:
                break
            f = nx
            i += 1
        if i > j:
            if f != b:
                st[1] += _coincidence(table, parent, queue, f, b)
            return
        while j >= i:
            nx = table[b, F[j] ^ 1]
            if nx < 0:
                break
            b = nx
            j -= 1
        if j < i:
            st[1] += _coincidence(table, parent, queue, f, b)
            return
        if j == i:  # deduction
            table[f, F[i]] = b
            table[b, F[i] ^ 1] = f
            return
        n = st[0]
        table[f, F[i]] = n
        table[n, F[i] ^ 1] = f
        parent[n] = n
        st[0] = n + 1


@_jit
def _run(table, parent, queue, F, offs, alpha, st):
    """Close cosets in order from alpha on (HLT) until the next closing might overflow the table.

    Closing a coset defines at most len(F) + ncols cosets, so the table never overflows.  Returns the
    first coset not closed yet.
    """
    cap = table.shape[0]
    ncols = table.shape[1]
    nrel = offs.shape[0] - 1
    worst = F.shape[0] + ncols
    while alpha < st[0] and st[0] + worst <= cap:
        if parent[alpha] == alpha:
            for r in range(nrel):
                _scan(table, parent, queue, F, offs[r], offs[r + 1], alpha, st)
                if parent[alpha] != alpha:
                    break
            if parent[alpha] == alpha:
                for x in range(ncols):
                    if table[alpha, x] < 0:
                        n = st[0]
                        table[alpha, x] = n
                        table[n, x ^ 1] = alpha
                        parent[n] = n
                        st[0] = n + 1
        alpha += 1
    return alpha


def _columns(words):
    """Concatenated table columns of a list of words, and the offsets of the words."""
    F, offs = [], [0]
    for w in words:
        F.extend(2 * (abs(x) - 1) + (x < 0) for x in w)
        offs.append(len(F))
    return np.array(F, dtype=np.int64), np.array(offs, dtype=np.int64)


class TruncatedEnumeration:
    """HLT coset enumeration that may stop before it is complete, and be resumed with a larger table.

    Parameters
    ----------
    relators, subgroup : list of words
        As in :func:`.todd_coxeter.enumerate_cosets`, with the letters 1, 2, 3 (R, S, T) and inverses.
    ngens : int
        2 for words in R and S only, 3 if T occurs.
    cap : int
        Initial number of rows of the table.
    """

    def __init__(self, relators, subgroup, ngens, cap):
        self.F, self.offs = _columns(relators)
        self.worst = len(self.F) + 2 * ngens
        cap = max(int(cap), 2 * self.worst + 2)
        self.table = np.full((cap, 2 * ngens), -1, dtype=np.int32)
        self.parent = np.zeros(cap, dtype=np.int32)
        self.queue = np.zeros(cap, dtype=np.int32)
        self.st = np.array([1, 0], dtype=np.int64)
        self.alpha = 0
        sF, soffs = _columns(subgroup)
        for i in range(len(soffs) - 1):
            _scan(self.table, self.parent, self.queue, sF, soffs[i], soffs[i + 1], 0, self.st)

    @property
    def cap(self):
        return self.table.shape[0]

    @property
    def defined(self):
        """Number of cosets defined so far, coset 0 included."""
        return int(self.st[0])

    @property
    def killed(self):
        """Number of cosets found to coincide with others."""
        return int(self.st[1])

    def grow(self, cap):
        """Enlarge the table to cap rows; the enumeration resumes where it stopped."""
        old = self.cap
        if cap <= old:
            return
        table = np.full((cap, self.table.shape[1]), -1, dtype=np.int32)
        table[:old] = self.table
        parent = np.zeros(cap, dtype=np.int32)
        parent[:old] = self.parent
        self.table, self.parent, self.queue = table, parent, np.zeros(cap, dtype=np.int32)

    def run(self):
        """Close cosets until the table is (nearly) full; returns the first coset not closed."""
        self.alpha = _run(self.table, self.parent, self.queue, self.F, self.offs, self.alpha, self.st)
        return self.alpha

    def compact(self):
        """The table of the live cosets, renumbered 0, 1, ... in order of definition (-1: unknown)."""
        return _compact(self.table, self.parent, self.defined)


@_jit
def _compact(table, parent, n):
    newid = np.full(n, -1, np.int32)
    k = 0
    for c in range(n):
        if parent[c] == c:
            newid[c] = k
            k += 1
    out = np.full((k, table.shape[1]), -1, np.int32)
    for c in range(n):
        if parent[c] == c:
            for x in range(table.shape[1]):
                d = table[c, x]
                if d >= 0:
                    out[newid[c], x] = newid[d]
    return out


# ---------------------------------------------------------------------------------------- lattice from the table

@_jit
def _transport(tab, p, mats):
    """Neighbour lists and Moebius matrices of all cosets, by breadth-first search over R, R^-1, S, S^-1.

    nbrs[0, k] = 0 * R * S * R^(k+1) is the site across the side from vertex k to vertex k + 1 of site 0,
    and nbrs(c * x) = nbrs(c) * x, M(c * x) = mats[x] M(c) (see graph._neighbour_lists).
    """
    N = tab.shape[0]
    nbrs = np.full((N, p), -1, np.int32)
    M = np.zeros((N, 2, 2), np.complex128)
    seen = np.zeros(N, np.bool_)
    order = np.empty(N, np.int32)
    a = tab[0, 0]
    b = tab[a, 2] if a >= 0 else -1  # 0 * R * S
    nbrs[0, 0] = tab[b, 0] if b >= 0 else -1  # 0 * R * S * R
    for k in range(1, p):
        prev = nbrs[0, k - 1]
        nbrs[0, k] = tab[prev, 0] if prev >= 0 else -1
    M[0, 0, 0] = 1.0
    M[0, 1, 1] = 1.0
    seen[0] = True
    order[0] = 0
    head = 0
    tail = 1
    while head < tail:
        c = order[head]
        head += 1
        for x in range(4):
            d = tab[c, x]
            if d < 0 or seen[d]:
                continue
            seen[d] = True
            order[tail] = d
            tail += 1
            for k in range(p):
                e = nbrs[c, k]
                nbrs[d, k] = tab[e, x] if e >= 0 else -1
            m = mats[x]
            for i in range(2):
                for j in range(2):
                    M[d, i, j] = m[i, 0] * M[c, 0, j] + m[i, 1] * M[c, 1, j]
    return nbrs, M


@_jit
def _back(nbrs):
    """back[c, k] = j with nbrs[nbrs[c, k], j] == c, or -1 if that list does not have c (yet)."""
    N, p = nbrs.shape
    back = np.full((N, p), -1, np.int32)
    for c in range(N):
        for k in range(p):
            d = nbrs[c, k]
            if d >= 0:
                for j in range(p):
                    if nbrs[d, j] == c:
                        back[c, k] = j
                        break
    return back


@_jit
def _vertex_layers(nbrs, back, q, n):
    """Vertex layer of every site up to layer n - 1 (-1 beyond), the sites in breadth-first order, and
    whether every vertex star of the sites in layers 0, ..., n - 2 closes after q sites.

    Vertex k of site c lies between its sides k - 1 and k.  The walk around it crosses side k into
    d = nbrs[c, k], whose side back[c, k] faces c; the next side around the same vertex is back[c, k] + 1.
    """
    N, p = nbrs.shape
    dist = np.full(N, -1, np.int32)
    order = np.empty(N, np.int32)
    dist[0] = 0
    order[0] = 0
    head = 0
    tail = 1
    stars_ok = True
    while head < tail:
        c = order[head]
        head += 1
        if dist[c] >= n - 1:
            continue
        for k in range(p):
            cur = c
            side = k
            closed = True
            for _ in range(q - 1):
                d = nbrs[cur, side]
                j = back[cur, side]
                if d < 0 or j < 0:
                    closed = False
                    break
                if dist[d] < 0:
                    dist[d] = dist[c] + 1
                    order[tail] = d
                    tail += 1
                cur = d
                side = (j + 1) % p
            if not closed or nbrs[cur, side] != c:
                stars_ok = False
    return dist, order[:tail], stars_ok


@_jit
def _select(nbrs, back, dist, order, n):
    """Crop to layers < n in breadth-first order; returns the new lists and the number of one-sided edges."""
    N, p = nbrs.shape
    new = np.full(N, -1, np.int32)
    m = 0
    for c in order:
        if dist[c] < n:
            new[c] = m
            m += 1
    out = np.full((m, p), -1, np.int32)
    one_sided = 0
    for c in order:
        i = new[c]
        if i < 0:
            continue
        for k in range(p):
            d = nbrs[c, k]
            if d >= 0 and new[d] >= 0:
                out[i, k] = new[d]
                if back[c, k] < 0:
                    one_sided += 1
    return out, new, one_sided


@_jit
def _coords(M, sites, base):
    """[centre, vertices] of the given sites: their matrices applied to 0 and to the vertices of site 0."""
    m = sites.shape[0]
    p = base.shape[0]
    out = np.empty((m, p + 1), np.complex128)
    for i in range(m):
        c = sites[i]
        a = M[c, 0, 0]
        b = M[c, 0, 1]
        cc = M[c, 1, 0]
        d = M[c, 1, 1]
        out[i, 0] = b / d
        for k in range(p):
            z = base[k]
            out[i, k + 1] = (a * z + b) / (cc * z + d)
    return out


# ------------------------------------------------------------------------------------------------------- driver

def vertex_layer_sizes(p, q, n):
    """Number of sites in the vertex layers 0, ..., n - 1 of the cell-centred {p,q} lattice.

    The same numbers as :func:`hypertiling.util.n_cell_centered` (whose recursion takes exponential time
    in n), from the recursion of Mertens & Moore, PRE 96, 042116 (2017).
    """
    a = (p - 2) * (q - 2) - 2
    sizes = [1, (q - 2) * p]
    while len(sizes) < n:
        prev2 = sizes[-2] if len(sizes) > 2 else 0
        sizes.append(a * sizes[-1] - prev2)
    return sizes[:n]


def moebius_generators(p, q):
    """The fundamental radius r and SU(1,1) matrices of R, R^-1, S, S^-1 (rotations about 0 and about r)."""
    r = fundamental_radius(p, q)

    def rotation(theta):
        return np.array([[np.exp(.5j * theta), 0], [0, np.exp(-.5j * theta)]])

    shift = np.array([[1, r], [r, 1]], dtype=complex) / math.sqrt(1 - r * r)  # 0 -> r
    unshift = np.array([[1, -r], [-r, 1]], dtype=complex) / math.sqrt(1 - r * r)
    MR = rotation(2 * np.pi / p)
    MS = shift @ rotation(2 * np.pi / q) @ unshift
    return r, np.array([MR, MR.conj().T, MS, np.linalg.inv(MS)])


def group_relators(p, q, reflection=False):
    """Relators, subgroup generators and number of generators: the triangle relators of the PBC code.

    With reflection, all six relators of :func:`.todd_coxeter.triangle_relators` and the face stabiliser
    <R, T>, as in :func:`.graph.coset_graph`; without, only R^p, S^q, (R*S)^2 and <R>.
    """
    relators = todd_coxeter.triangle_relators(p, q)
    if reflection:
        return relators, [[R], [T]], 3
    return [w for w in relators if T not in w and -T not in w], [[R]], 2


def relator_lattice(p, q, n, *, reflection=False, slack=1.02, max_rounds=20):
    """Cell centres, vertices and neighbour lists of n vertex layers of the {p,q} lattice, from its relators.

    Parameters
    ----------
    p, q : int
        Lattice type.
    n : int
        Number of vertex layers (layer 0 is the central cell).  For q = 3 these are GRC's layers.
    reflection : bool, default False
        Enumerate with all six triangle relators and T, as the PBC code does, instead of R^p, S^q, (R*S)^2.
    slack : float, default 1.02
        The first table holds slack times the number of sites, plus a few rows.
    max_rounds : int, default 20
        How often a too-small table may be enlarged by 10 % before giving up.

    Returns
    -------
    dict
        ``coords`` (N, p+1) complex, ``nbrs`` (N, p) int32 with -1 outside, ``layer`` (N,) int32, ``sizes``
        (sites per layer), ``defined`` and ``killed`` cosets, ``rounds``, and ``times`` (seconds per step).
    """
    _check_hyperbolic(p, q)
    if not (isinstance(n, int) and n >= 1):
        raise ValueError("[hypertiling] Error: n must be an integer >= 1.")
    times = {}
    t0 = time.perf_counter()
    sizes = vertex_layer_sizes(p, q, n)
    target = sum(sizes)
    relators, subgroup, ngens = group_relators(p, q, reflection)
    enum = TruncatedEnumeration(relators, subgroup, ngens, 0)
    enum.grow(int(target * slack) + 2 * enum.worst + 2)
    r, mats = moebius_generators(p, q)
    times["enumerate"] = times["transport"] = times["layers"] = 0.0
    for rounds in range(1, max_rounds + 1):
        t = time.perf_counter()
        enum.run()
        tab = enum.compact()
        times["enumerate"] += time.perf_counter() - t
        t = time.perf_counter()
        nbrs, M = _transport(tab, p, mats)
        back = _back(nbrs)
        times["transport"] += time.perf_counter() - t
        t = time.perf_counter()
        dist, order, stars_ok = _vertex_layers(nbrs, back, q, n)
        found = np.bincount(dist[dist >= 0], minlength=n)[:n]
        ok = stars_ok and (found == sizes).all()
        if ok:
            out, new, one_sided = _select(nbrs, back, dist, order, n)
            ok = one_sided == 0
        times["layers"] += time.perf_counter() - t
        if ok:
            break
        enum.grow(int(enum.cap * 1.1) + 1)
    else:
        raise RuntimeError(f"[hypertiling] Error: {{{p},{q}}} with {n} layers is not complete after "
                           f"{max_rounds} rounds ({enum.defined} cosets).")
    t = time.perf_counter()
    sites = order[dist[order] < n]
    base = r * np.exp(2j * np.pi * np.arange(p) / p)
    coords = _coords(M, sites, base)
    times["coords"] = time.perf_counter() - t
    times["total"] = time.perf_counter() - t0
    return dict(coords=coords, nbrs=out, layer=dist[sites], sizes=sizes, defined=enum.defined,
                killed=enum.killed, rounds=rounds, times=times)


def adjacency_from_array(nbrs):
    """CSR adjacency matrix of padded neighbour lists (-1 = none), vectorised (operators.adjacency is O(N^2))."""
    N, p = nbrs.shape
    mask = nbrs >= 0
    rows = np.broadcast_to(np.arange(N, dtype=np.int64)[:, None], (N, p))[mask]
    cols = nbrs[mask].astype(np.int64)
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.int64), (rows, cols)), shape=(N, N))


class RelatorTiling(Graph):
    """DRAFT: open {p,q} lattice with n vertex layers, built from the triangle relators (see module docstring).

    Offers the basic interface of the GRC kernel: ``len``, iteration and indexing over ``[centre, vertices]``,
    ``get_center``, ``get_vertices``, ``get_angle``, ``get_layer``, ``get_polygon``, ``get_nbrs``,
    ``get_nbrs_list``, plus ``adjacency()``.  Neighbour lists are in cyclic order; ``nbrs`` keeps them as
    a padded (N, p) array with -1 for sides on the boundary of the patch.
    """

    def __init__(self, p: int, q: int, n: int, reflection: bool = False, slack: float = 1.02):
        super().__init__(p, q, n)
        res = relator_lattice(p, q, n, reflection=reflection, slack=slack)
        self.coords = res["coords"]
        self.nbrs = res["nbrs"]
        self.layer = res["layer"]
        self.lvls = np.cumsum(res["sizes"])
        self.stats = {k: res[k] for k in ("defined", "killed", "rounds", "times")}

    def __repr__(self):
        return f"RelatorTiling {{{self.p},{self.q}}}: {len(self)} sites in {self.n} vertex layers"

    def __len__(self):
        return self.coords.shape[0]

    def __getitem__(self, index):
        return self.coords[index]

    def __iter__(self):
        return iter(self.coords)

    def get_center(self, index: int) -> np.complex128:
        return self.coords[index, 0]

    def get_vertices(self, index: int) -> np.ndarray:
        return self.coords[index, 1:]

    def get_angle(self, index: int) -> float:
        return float(np.angle(self.coords[index, 0]))

    def get_layer(self, index: int) -> int:
        return int(self.layer[index])

    def get_sector(self, index: int) -> int:
        return 0

    def get_polygon(self, index: int) -> HyperPolygon:
        polygon = HyperPolygon(self.p)
        polygon.idx = index
        polygon.layer = self.get_layer(index)
        polygon.sector = 0
        polygon.angle = self.get_angle(index)
        polygon.orientation = None
        polygon.set_vertices(self.coords[index, 1:])  # HyperPolygon keeps the centre last
        polygon.set_center(self.coords[index, 0])
        return polygon

    def get_nbrs(self, index: int) -> np.ndarray:
        row = self.nbrs[index]
        return row[row >= 0]

    def get_nbrs_list(self) -> list:
        return [row[row >= 0].tolist() for row in self.nbrs]

    def adjacency(self):
        """Adjacency matrix as a scipy CSR matrix."""
        return adjacency_from_array(self.nbrs)
