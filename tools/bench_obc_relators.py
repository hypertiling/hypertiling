"""Benchmark: open {p,q} lattices from the PBC relators (hypertiling.experimental.obc, a draft) against GRC.

Every pipeline ends with the same two products: cell positions, an (N, p+1) complex array
[centre, vertices], and the adjacency matrix as scipy CSR.  Times are the best of a few runs after a
warm-up, so numba compilation is excluded.  Run with

    python tools/bench_obc_relators.py            # full run, about 2 minutes
    python tools/bench_obc_relators.py --quick    # small sizes only
"""

import argparse
import sys
import time

import numpy as np

import hypertiling.ion as ion

ion.htprint = lambda *args, **kwargs: None  # the kernels print status lines

from hypertiling import operators  # noqa: E402
from hypertiling.kernel import GRC_util  # noqa: E402
from hypertiling.kernel.GRC import GRC  # noqa: E402
from hypertiling.kernel.SRG import StaticRotationalGraph  # noqa: E402
from hypertiling.experimental import obc  # noqa: E402
from hypertiling.pbc import todd_coxeter  # noqa: E402


def best(f, repeat=3):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = f()
        times.append(time.perf_counter() - t0)
    return min(times), out


# ------------------------------------------------------------------------------------------------- pipelines

def grc_full(p, q, n):
    """GRC with sector=False: coordinates and padded neighbours for all cells, then a vectorised CSR."""
    g = GRC(p, q, n, sector=False, tiling=True, nbrs=True)
    nbrs = g.nbrs_[:, 1:]
    return g.coords, obc.adjacency_from_array(nbrs)


def grc_sector_expanded(p, q, n):
    """GRC with sector=True, expanded with numpy to all p sectors (the logic of GRC._map2sector)."""
    g = GRC(p, q, n, sector=True, tiling=True, nbrs=True)
    L = int(g.lvls[-1])
    jump, length = L - 1, g.length
    rot = np.exp(2j * np.pi * np.arange(p) / p)
    coords = np.empty((length, p + 1), dtype=np.complex128)
    coords[0] = g.coords[0]
    coords[1:] = (g.coords[None, 1:, :] * rot[:, None, None]).reshape(-1, p + 1)
    base = g.nbrs_[1:, 1:].astype(np.int64)
    valid = base >= 0
    nbrs = np.full((length, p), -1, dtype=np.int64)
    nbrs[0] = jump * np.arange(p) + 1
    for k in range(p):
        shifted = base + k * jump * (base > 0)
        ks, rest = np.divmod(shifted, length)
        nbrs[1 + k * jump:1 + (k + 1) * jump] = np.where(valid, rest + ks, -1)
    return coords, obc.adjacency_from_array(nbrs)


def grc_public_api(p, q, n):
    """What a user writes today: GRC tiling, get_nbrs_list(), operators.adjacency (quadratic in N)."""
    g = GRC(p, q, n, sector=True, tiling=True, nbrs=True)
    coords = np.array(list(g))
    return coords, operators.adjacency(g.get_nbrs_list()).tocsr()


def relator(p, q, n, reflection=False):
    res = obc.relator_lattice(p, q, n, reflection=reflection)
    return res["coords"], obc.adjacency_from_array(res["nbrs"])


def python_hlt_seconds(p, q, n):
    """Only the enumeration step, with the pure-Python HLT of todd_coxeter (as used by the PBC code)."""
    target = sum(obc.vertex_layer_sizes(p, q, n))
    relators, subgroup, _ = obc.group_relators(p, q, reflection=True)
    t0 = time.perf_counter()
    e = todd_coxeter._Enumeration(relators, subgroup, int(target * 1.02) + 100)
    try:
        for f, b in e.subgroup:
            e.scan(0, f, b, fill=True)
        alpha = 0
        while alpha < len(e.parent):
            if e.parent[alpha] == alpha:
                e.close(alpha)
            alpha += 1
    except todd_coxeter._TableFull:
        pass
    return time.perf_counter() - t0


def srg(p, q, n):
    g = StaticRotationalGraph(p, q, n)
    return g, None


def check_same(a, b):
    """Two pipelines built the same lattice: same set of centres and the same number of edges."""
    ca, Aa = a
    cb, Ab = b
    sa = np.sort_complex(np.round(ca[:, 0], 8))
    sb = np.sort_complex(np.round(cb[:, 0], 8))
    return len(sa) == len(sb) and np.allclose(sa, sb, atol=1e-7) and Aa.nnz == Ab.nnz


# ------------------------------------------------------------------------------------------------- tables

def row(cells, widths):
    return "  ".join(str(c).rjust(w) for c, w in zip(cells, widths))


def same_lattice_q3(cases, with_python, with_api_below):
    print("\n== q = 3: identical lattices (GRC layers = vertex layers) ==")
    print("   times in ms, (us/cell) for the relator pipeline; CSR adjacency + all positions in every column")
    widths = [7, 3, 9, 13, 13, 17, 17, 14, 12, 10]
    print(row(["{p,q}", "n", "cells", "GRC full", "GRC sector*", "relator <R,S>", "relator +T",
               "py-HLT enum", "public API", "same"], widths))
    for p, q, n in cases:
        N = int(GRC_util.n2polyN(p, q, n).sum())
        rep = 3 if N < 300_000 else 2
        t_full, a = best(lambda: grc_full(p, q, n), rep)
        t_sec, b = best(lambda: grc_sector_expanded(p, q, n), rep)
        t_rel, c = best(lambda: relator(p, q, n), rep)
        t_relT, d = best(lambda: relator(p, q, n, True), rep)
        same = check_same(a, c) and check_same(b, c) and check_same(c, d)
        t_py = f"{python_hlt_seconds(p, q, n) * 1e3:.0f}" if with_python and N <= 60_000 else "-"
        t_api = f"{best(lambda: grc_public_api(p, q, n), 1)[0] * 1e3:.0f}" if N <= with_api_below else "-"
        print(row([f"{{{p},{q}}}", n, N, f"{t_full * 1e3:.1f}", f"{t_sec * 1e3:.1f}",
                   f"{t_rel * 1e3:.1f} ({t_rel / N * 1e6:.2f})", f"{t_relT * 1e3:.1f} ({t_relT / N * 1e6:.2f})",
                   t_py, t_api, same], widths), flush=True)
    print("   * GRC sector=True, expanded to all sectors with numpy")


def other_q(cases):
    print("\n== q > 3: relator lattice grows by vertex layers (like SRS/SRG), GRC by edge layers ==")
    print("   comparable sizes; times in ms and us/cell")
    widths = [7, 10, 9, 18, 18, 10, 9, 18, 18]
    print(row(["{p,q}", "relator n", "cells", "relator <R,S>", "relator +T", "GRC n", "cells", "GRC full",
               "GRC sector*"], widths))
    for p, q, n_rel, n_grc in cases:
        N_rel = sum(obc.vertex_layer_sizes(p, q, n_rel))
        N_grc = int(GRC_util.n2polyN(p, q, n_grc).sum())
        rep = 3 if max(N_rel, N_grc) < 300_000 else 2
        t_rel, _ = best(lambda: relator(p, q, n_rel), rep)
        t_relT, _ = best(lambda: relator(p, q, n_rel, True), rep)
        t_full, _ = best(lambda: grc_full(p, q, n_grc), rep)
        t_sec, _ = best(lambda: grc_sector_expanded(p, q, n_grc), rep)
        print(row([f"{{{p},{q}}}", n_rel, N_rel, f"{t_rel * 1e3:.1f} ({t_rel / N_rel * 1e6:.2f})",
                   f"{t_relT * 1e3:.1f} ({t_relT / N_rel * 1e6:.2f})", n_grc, N_grc,
                   f"{t_full * 1e3:.1f} ({t_full / N_grc * 1e6:.2f})", f"{t_sec * 1e3:.1f} ({t_sec / N_grc * 1e6:.2f})"],
                  widths), flush=True)


def breakdown(cases):
    print("\n== where the time goes (ms) ==")
    widths = [7, 3, 9, 9, 9, 10, 10, 9, 8, 8]
    print(row(["{p,q}", "n", "cells", "cosets", "killed", "enumerate", "transport", "layers", "coords",
               "CSR"], widths))
    for p, q, n in cases:
        res = obc.relator_lattice(p, q, n)
        t_csr, _ = best(lambda: obc.adjacency_from_array(res["nbrs"]), 3)
        t = res["times"]
        print(row([f"{{{p},{q}}}", n, len(res["coords"]), res["defined"], res["killed"],
                   f"{t['enumerate'] * 1e3:.1f}", f"{t['transport'] * 1e3:.1f}", f"{t['layers'] * 1e3:.1f}",
                   f"{t['coords'] * 1e3:.1f}", f"{t_csr * 1e3:.1f}"], widths))
    print("   GRC for comparison (ms): neighbours only / neighbours + coordinates (sector=False)")
    for p, q, n in cases:
        if q == 3:
            t_nb, _ = best(lambda: GRC(p, q, n, sector=False, tiling=False, nbrs=True), 3)
            t_co, _ = best(lambda: GRC(p, q, n, sector=False, tiling=True, nbrs=True), 3)
            print(f"   {{{p},{q}}} n={n}: {t_nb * 1e3:.1f} / {t_co * 1e3:.1f}")


def sr_kernels(cases):
    print("\n== the SR kernels build the same vertex-layer lattices (pure Python) ==")
    for p, q, n in cases:
        N = sum(obc.vertex_layer_sizes(p, q, n))
        t_srg, _ = best(lambda: srg(p, q, n), 1)
        t_rel, _ = best(lambda: relator(p, q, n), 3)
        print(f"   {{{p},{q}}} n={n} ({N} cells): SRG {t_srg * 1e3:.0f} ms (no CSR), relator {t_rel * 1e3:.1f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="small sizes only")
    args = parser.parse_args()

    # warm-up: compile the numba kernels of both methods
    grc_full(7, 3, 4), grc_sector_expanded(7, 3, 4), relator(7, 3, 4), relator(7, 3, 4, True)

    if args.quick:
        same_lattice_q3([(7, 3, 8), (7, 3, 10), (12, 3, 5)], True, 10_000)
        other_q([(5, 4, 6, 8), (3, 7, 8, 18)])
        breakdown([(7, 3, 10), (5, 4, 7)])
        sr_kernels([(7, 3, 7), (5, 4, 5)])
        return
    same_lattice_q3([(7, 3, 8), (7, 3, 10), (7, 3, 12), (7, 3, 13), (8, 3, 9), (12, 3, 6)], True, 30_000)
    other_q([(5, 4, 9, 12), (4, 5, 8, 12), (3, 7, 10, 21), (4, 6, 6, 10), (7, 7, 4, 6), (3, 12, 6, 17)])
    breakdown([(7, 3, 12), (5, 4, 9), (3, 7, 10), (7, 7, 4)])
    sr_kernels([(7, 3, 8), (5, 4, 6), (4, 6, 4)])
    print(f"\npython {sys.version.split()[0]}, numpy {np.__version__}")


if __name__ == "__main__":
    main()
