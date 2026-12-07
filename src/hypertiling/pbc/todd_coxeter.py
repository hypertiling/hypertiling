"""Todd-Coxeter coset enumeration over the generators R, S and T.

The automorphism group G of a map is given by relators in R, S and T, and the
sites of its lattice are the cosets of a subgroup H: the stabiliser <R, T> of
a face, or <S, T> of a vertex for a dual.  Coset enumeration finds the cosets
of H in G and how R, S and T permute them, provided H has finite index.

The method is the HLT strategy (Haselgrove, Leech and Trotter) with
lookahead, following D. F. Holt, B. Eick and E. A. O'Brien, *Handbook of
Computational Group Theory* (2005), chapter 5.  The cosets are the rows of a
table with one column for each generator and each inverse, starting from
coset 0 = H.  Each subgroup generator is traced from coset 0, and then each
relator from every coset in turn.  Wherever a relator cannot be traced to its
end, new cosets are defined until its path closes.  A path that closes at a
different coset than it started from shows that the two cosets are the same
(a coincidence); merging them can force further coincidences, which are
processed at once.  When the table is full, a lookahead pass traces every
relator from the cosets not yet processed without defining new ones, which
may find coincidences that free space, or deduce entries.  The enumeration
gives up when a lookahead neither frees a coset nor deduces an entry, since
the table would then be full again at once, or when it is full again after
``MAX_LOOKAHEADS`` lookaheads; this bounds the work even for a subgroup of
infinite index.

The result is compressed (cosets found to coincide with others are dropped)
and standardised: the cosets are numbered in order of first appearance when
the rows are read in order, each in the column order R, R^-1, S, S^-1, T,
T^-1.  This numbering depends only on G, H and the generators, not on the
order of the relators or on how the enumeration went.
"""

import operator
from bisect import bisect_left
from typing import NamedTuple

from . import words

DEFAULT_MAX_COSETS = 1_000_000
# After this many lookaheads the enumeration gives up.  Each lookahead and the refill after it cost
# about as much as filling the table once, so this bounds the work for any input, including infinite
# groups whose lookaheads keep freeing a little space, or a lot of space that is redefined at once.
MAX_LOOKAHEADS = 16


class CosetTable(NamedTuple):
    """The cosets of a subgroup H of G = <R, S, T | relators>, found by :func:`enumerate_cosets`.

    The cosets are numbered 0, ..., index - 1, with H itself as coset 0, in
    the standardised order described in the module docstring.

    Attributes
    ----------
    perms : tuple of tuple of int
        One permutation per generator R, S, T: ``perms[0][c]`` is the
        number of the coset c * R, and likewise for S and T.
    defined : int
        Number of cosets defined during the enumeration, coset 0 included.
        It is at least the index; the excess counts cosets that later turned
        out to coincide with others.
    max_live : int
        Largest number of cosets that were alive at the same time.
    """

    perms: tuple
    defined: int
    max_live: int

    @property
    def index(self):
        """Number of cosets, the index of H in G."""
        return len(self.perms[0])

    def __repr__(self):
        return f"CosetTable(index={self.index}, defined={self.defined}, max_live={self.max_live})"


class _TableFull(Exception):
    """Raised when a new coset is needed but the table already holds max_cosets."""


def _letters(word):
    """Return a word as a list of letters, raising ValueError for anything else."""
    try:
        return [words._as_letter(letter) for letter in word]
    except TypeError:  # not iterable, such as a single letter given in place of a word
        raise ValueError(f"[hypertiling] Error: {word!r} is not a word; "
                         "use a list of letters such as [1, -2, 3] for R * S^-1 * T.") from None


def _words(name, value):
    """Iterate over a list of words, raising ValueError if it is not iterable, such as None."""
    try:
        return iter(value)
    except TypeError:
        raise ValueError(f"[hypertiling] Error: {name}={value!r} is not a list of words; "
                         "use for example [[1], [3]] for R and T, or [] for none.") from None


class _Enumeration:
    """One HLT enumeration: the coset table, and which cosets have been merged.

    ``table`` has one column per generator and inverse, in the order R, R^-1,
    S, S^-1, T, T^-1, and ``table[x][c]`` is the coset c * x, or -1 while
    that is unknown.  ``parent[c]`` is c for a live coset; for a dead one it
    is a smaller coset that c coincides with.  Compaction renumbers the
    columns in place, so that the column lists stored for each relator stay
    valid.
    """

    def __init__(self, relators, subgroup, max_cosets):
        self.max_cosets = max_cosets
        self.table = [[-1] for _ in range(2 * len(words.GENERATORS))]  # just coset 0, which is H
        self.pairs = [(column, self.table[x ^ 1]) for x, column in enumerate(self.table)]
        self.parent = [0]
        self.relators = [self.path(w) for w in _words("relators", relators)]
        self.subgroup = [self.path(w) for w in _words("subgroup", subgroup)]
        self.defined = self.live = self.max_live = 1
        self.deductions = self.lookaheads = 0

    def path(self, word):
        """The columns that trace a word forwards, and those that trace each letter backwards."""
        letters = _letters(word)
        column = {x: self.table[2 * (abs(x) - 1) + (x < 0)] for x in (1, 2, 3, -1, -2, -3)}
        return [column[x] for x in letters], [column[-x] for x in letters]

    def define(self, alpha, forward, backward):
        """Add a new coset as alpha * x, where forward and backward are the columns of x and x^-1."""
        beta = len(self.parent)
        if beta == self.max_cosets:
            raise _TableFull
        for column in self.table:
            column.append(-1)
        self.parent.append(beta)
        forward[alpha] = beta
        backward[beta] = alpha
        self.defined += 1
        self.live += 1
        self.max_live = max(self.max_live, self.live)

    def scan(self, alpha, forward, backward, fill):
        """Trace a relator from coset alpha, forwards and backwards (SCAN, or SCANANDFILL if fill).

        If both ends of the path are known and differ, they coincide.  If one
        entry is missing, it is deduced.  With fill, a longer gap is closed by
        defining new cosets; without it, the gap is left as it is.
        """
        f = b = alpha
        i, j = 0, len(forward) - 1
        while True:
            while i <= j and (nxt := forward[i][f]) >= 0:
                f = nxt
                i += 1
            if i > j:
                if f != b:
                    self.coincidence(f, b)
                return
            while j >= i and (nxt := backward[j][b]) >= 0:
                b = nxt
                j -= 1
            if j < i:
                self.coincidence(f, b)
                return
            if j == i:
                forward[i][f] = b
                backward[i][b] = f
                self.deductions += 1
                return
            if not fill:
                return
            self.define(f, forward[i], backward[i])

    def rep(self, c):
        """The live coset that c coincides with (REP), shortening the path to it on the way."""
        parent = self.parent
        root = c
        while parent[root] != root:
            root = parent[root]
        while c != root:
            parent[c], c = root, parent[c]
        return root

    def merge(self, a, b, queue):
        """Merge the classes of a and b (MERGE): the larger representative dies and is queued."""
        a, b = self.rep(a), self.rep(b)
        if a != b:
            a, b = min(a, b), max(a, b)
            self.parent[b] = a
            self.live -= 1
            queue.append(b)

    def coincidence(self, alpha, beta):
        """Merge alpha and beta and every pair of cosets this forces (COINCIDENCE).

        Each dead coset's row is moved to its representative: an entry
        gamma * x = delta becomes rep(gamma) * x = rep(delta), unless one of
        these two is already known, in which case the two values coincide.
        Afterwards no live row refers to a dead coset.
        """
        rep, merge = self.rep, self.merge
        queue = []
        merge(alpha, beta, queue)
        for gamma in queue:  # grows while it is processed
            for forward, backward in self.pairs:
                delta = forward[gamma]
                if delta < 0:
                    continue
                backward[delta] = -1  # the entry delta * x^-1 = gamma refers to the dead coset
                mu, nu = rep(gamma), rep(delta)
                if forward[mu] >= 0:
                    merge(nu, forward[mu], queue)
                elif backward[nu] >= 0:
                    merge(mu, backward[nu], queue)
                else:
                    forward[mu] = nu
                    backward[nu] = mu

    def close(self, alpha):
        """Fill in every relator from coset alpha, then complete its row (one HLT step)."""
        for forward, backward in self.relators:
            self.scan(alpha, forward, backward, fill=True)
            if self.parent[alpha] != alpha:
                return
        for forward, backward in self.pairs:
            if forward[alpha] < 0:
                self.define(alpha, forward, backward)

    def compact(self, alpha):
        """Drop the dead cosets and number the live ones 0, 1, ... in their old order.

        Returns the new number of the first live coset from alpha on.
        """
        parent = self.parent
        live = [c for c, p in enumerate(parent) if p == c]
        new = [-1] * len(parent)
        for k, c in enumerate(live):
            new[c] = k
        for column in self.table:
            column[:] = [new[column[c]] if column[c] >= 0 else -1 for c in live]
        parent[:] = range(len(live))
        return bisect_left(live, alpha)

    def lookahead(self, alpha):
        """Make room in a full table while coset alpha is being processed.

        Every relator is traced from every live coset from alpha on, without
        defining cosets; the cosets before alpha are closed already.  Then
        the table is compacted.  Returns the new number of the coset to
        process next.

        Holt, Eick and O'Brien give up when a lookahead frees no coset.  One
        that only deduces entries also changes the table, though, and the
        enumeration may then finish without a new coset, so it goes on.  Only
        a lookahead that changes nothing leaves the next step with the same
        full table.
        """
        if self.lookaheads == MAX_LOOKAHEADS:
            self.overflow(f"{MAX_LOOKAHEADS} lookaheads have not made enough room")
        self.lookaheads += 1
        deductions = self.deductions
        parent = self.parent
        for beta in range(alpha, len(parent)):
            for forward, backward in self.relators:
                if parent[beta] != beta:
                    break
                self.scan(beta, forward, backward, fill=False)
        alpha = self.compact(alpha)
        if len(parent) == self.max_cosets and self.deductions == deductions:
            self.overflow("a lookahead found no coset to free and no entry to deduce")
        return alpha

    def overflow(self, reason):
        raise RuntimeError(f"[hypertiling] Error: coset enumeration could not finish within "
                           f"max_cosets={self.max_cosets} cosets: the table is full, and {reason}.  The subgroup "
                           "may have infinite index; otherwise raise max_cosets.")

    def run(self):
        """Enumerate until every live coset is closed (HLT with lookahead)."""
        alpha = 0
        subgroup_traced = False
        while True:
            try:
                if not subgroup_traced:
                    for forward, backward in self.subgroup:
                        self.scan(0, forward, backward, fill=True)
                    subgroup_traced = True
                while alpha < len(self.parent):
                    if self.parent[alpha] == alpha:
                        self.close(alpha)
                    alpha += 1
                return
            except _TableFull:
                # The interrupted step is repeated from its start; what it has defined so far stays valid.
                alpha = self.lookahead(alpha)

    def standardised(self):
        """The permutations of R, S and T, with the live cosets renumbered in standard order."""
        new = [-1] * len(self.parent)
        new[0] = 0
        order = [0]
        for c in order:  # grows while it is read
            for column in self.table:
                d = column[c]
                if d < 0:  # run() completes every live row, so this would be a bug, not bad input
                    raise RuntimeError(f"[hypertiling] Error: internal error: coset {c} has an undefined entry.")
                if new[d] < 0:
                    new[d] = len(order)
                    order.append(d)
        return tuple(tuple(new[column[c]] for c in order) for column in self.table[::2])


def enumerate_cosets(relators, subgroup=(), *, max_cosets=DEFAULT_MAX_COSETS):
    """Enumerate the cosets of a subgroup H of the group G = <R, S, T | relators>.

    Parameters
    ----------
    relators : iterable of words
        Defining relators of G, as lists of letters: 1, 2, 3 for R, S, T and
        -1, -2, -3 for their inverses (see :mod:`.words`).  They are used as
        given; :func:`map_relators` adds the triangle relators for a map.
    subgroup : iterable of words, default ()
        Generators of H.  The default is the trivial subgroup, whose cosets
        are the elements of G.
    max_cosets : int, default 1_000_000
        Largest number of cosets the table may hold at one time, live and
        dead.  When it is full, a lookahead pass looks for coincidences
        and deductions without defining new cosets, and the enumeration
        goes on in the space this frees.  It gives up when a lookahead
        neither frees a coset nor deduces an entry, or when the table is
        full again after 16 lookaheads (``MAX_LOOKAHEADS``).  The largest
        groups in Conder's list need about 50,000 cosets; a table of a
        million takes a few hundred MB.

    Returns
    -------
    CosetTable
        The permutations of R, S and T on the cosets, with H as coset 0, in
        the standardised numbering.

    Raises
    ------
    ValueError
        If relators or subgroup is not a list of words in the letters
        1, 2, 3, -1, -2, -3, or if max_cosets is not a positive integer.
    RuntimeError
        If the table is full and a lookahead neither frees a coset nor
        deduces an entry, or if it is full again after ``MAX_LOOKAHEADS``
        lookaheads; for instance because H has infinite index in G.

    Examples
    --------
    >>> table = enumerate_cosets(triangle_relators(3, 3), [[1], [3]])  # the faces of a tetrahedron
    >>> table.index
    4
    >>> table.perms[1]  # the rotation S about a vertex
    (1, 2, 0, 3)
    """
    try:
        if isinstance(max_cosets, bool):
            raise TypeError
        max_cosets = operator.index(max_cosets)
    except TypeError:
        max_cosets = 0
    if max_cosets < 1:
        raise ValueError("[hypertiling] Error: max_cosets must be a positive integer.")
    enumeration = _Enumeration(relators, subgroup, max_cosets)
    enumeration.run()
    return CosetTable(enumeration.standardised(), enumeration.defined, enumeration.max_live)


def triangle_relators(p, q):
    """The relators R^p, S^q, T^2, (R * S)^2, (R * T)^2 and (S * T)^2 of the extended triangle group.

    Every map of type {p,q} satisfies them: R and S are rotations of order p
    and q, R * S is the half-turn about an edge, and the reflection T
    inverts both R and S.

    Parameters
    ----------
    p, q : int
        The orders of R and S, which must be positive.

    Returns
    -------
    list of list of int
        The six words, in the order above.

    Raises
    ------
    ValueError
        If p or q is not a positive integer.
    """
    try:
        if isinstance(p, bool) or isinstance(q, bool):
            raise TypeError
        p, q = operator.index(p), operator.index(q)
    except TypeError:
        p = q = 0
    if p < 1 or q < 1:
        raise ValueError("[hypertiling] Error: the orders p and q of R and S must be positive integers.")
    R, S, T = 1, 2, 3
    return [[R] * p, [S] * q, [T, T], [R, S, R, S], [R, T, R, T], [S, T, S, T]]


def map_relators(m):
    """Relators of the automorphism group of a :class:`~.conder.ConderMap`, with the triangle relators added.

    Conder's relators define the group on their own, but only 4,504 of the
    15,824 lists contain all six triangle relators (counting R^-p and S^-q;
    4,096 as exact words); most often R^p or S^q is missing and only implied.

    A dual record has the same group as the listed map, with p and q (the
    orders of its face and vertex rotations) swapped.  R and S keep their
    orders, so the triangle relators use the listed type: R^q and S^p in the
    dual's own terms.  Its p and q would add R^q to R^p and make R^gcd(p,q)
    trivial; for R2.1* this collapses the group of order 96 to order 2.

    Conder's relators come first.  The table is the same in any order, but
    HLT scans the relators in turn, and scanning the long R^p and S^q first
    defines many cosets that later coincide.  With the triangle relators
    first, the elements of R185.69 ({96,96}) and R233.55 ({120,120}) filled
    the default table of 10^6 cosets; with Conder's first they need 117,839
    and 177,270, and no map of order <= 2,000 needs more than 276,991.  The
    faces of all maps need 11.7 M cosets in total instead of 14.4 M, and the
    vertices 4.3 M instead of 5.5 M.

    Returns
    -------
    list of list of int
        Conder's relators in their order, then the six triangle relators,
        leaving out exact repeats (such as T^2, which Conder lists first),
        which would only be scanned twice.
    """
    p, q = (m.q, m.p) if m.dual else (m.p, m.q)
    relators = words.parse_relators(m.relators) + triangle_relators(p, q)
    return [list(w) for w in dict.fromkeys(map(tuple, relators))]
