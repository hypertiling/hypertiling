"""Check the shipped table of Conder's regular maps for consistency.

Developer tool only; end users never run this.  Usage::

    python tools/check_conder_table.py [processes]

For every map of the table it enumerates the elements of the automorphism
group G (the cosets of the trivial subgroup) from Conder's relators and checks

* that |G| is the order Conder states,
* that the map is self-dual exactly when Conder says so: the standardised
  coset table of (S, R, T) equals that of (R, S, T),
* that no two entries are the same map, and no entry is the dual of another:
  equal standardised coset tables mean equal normal subgroups of the extended
  triangle group, i.e. isomorphic maps.

Two maps can only coincide if they have the same type and the same |G|, hence
the same genus, so the check runs genus by genus, in parallel.  The whole
table (sum of |G| = 37 million) takes about 8 minutes on 7 cores.

This does not check that the list is complete; see ``pbc_beyond_conder.md``.
"""

import sys
import time
from multiprocessing import Pool

from hypertiling.pbc import conder, todd_coxeter


def standardise(perms):
    """Renumber a transitive action of R, S, T so that it depends only on the action, not on the numbering.

    Same order as :mod:`hypertiling.pbc.todd_coxeter`: points in order of first appearance, reading each
    row in the column order R, R^-1, S, S^-1, T, T^-1, starting from point 0.
    """
    inverses = []
    for perm in perms:
        inv = [0] * len(perm)
        for i, j in enumerate(perm):
            inv[j] = i
        inverses.append(inv)
    columns = [perms[0], inverses[0], perms[1], inverses[1], perms[2], inverses[2]]
    new, order = {0: 0}, [0]
    for c in order:  # grows while it is read
        for column in columns:
            d = column[c]
            if d not in new:
                new[d] = len(order)
                order.append(d)
    return tuple(tuple(new[perm[c]] for c in order) for perm in perms)


def check_genus(genus):
    """Problems among the maps of one genus, as a list of (label, message)."""
    maps = [m for m in conder._read_table() if m.genus == genus]
    seen, problems = {}, []
    for m in maps:
        perms = todd_coxeter.enumerate_cosets(todd_coxeter.map_relators(m), []).perms
        if len(perms[0]) != m.order:
            problems.append((m.label, f"|G| = {len(perms[0])}, not {m.order}"))
        table, dual = standardise(perms), standardise((perms[1], perms[0], perms[2]))
        if (table == dual) != m.self_dual:
            problems.append((m.label, f"self-dual is {table == dual}, not {m.self_dual}"))
        for key in (table, dual):
            if key in seen and seen[key] != m.label:
                problems.append((m.label, f"same map as {seen[key]} or its dual"))
        seen[table] = m.label
        seen.setdefault(dual, m.label)
    return genus, len(maps), problems


def main(processes=None):
    start = time.time()
    genera = sorted({m.genus for m in conder._read_table()}, reverse=True)  # largest groups first
    total, problems = 0, []
    with Pool(None if processes is None else int(processes)) as pool:
        for genus, n, found in pool.imap_unordered(check_genus, genera):
            total += n
            problems += found
            print(f"genus {genus}: {n} maps, {len(found)} problems  [{time.time() - start:.0f} s]", flush=True)
    for label, message in sorted(problems):
        print(f"{label}: {message}")
    print(f"checked {total} maps in {time.time() - start:.0f} s: {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
