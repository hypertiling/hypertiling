"""Draw a hyperbolic {p,q} lattice with periodic boundary conditions on its closed surface in 3D.

The lattice lives on a closed surface of genus g, drawn as a sphere with g handles: the sites sit on the
sphere, and the edges that wrap around the surface run over the handles.  The drawing keeps the order of
the neighbours around every site, and no two edges cross.  It shows the topology, not the geometry: the
tiles are stretched, most of all next to the handles.

Examples::

    python examples/pbc_plot3d.py 7 3                       # list the simple {7,3} lattices
    python examples/pbc_plot3d.py 7 3 'R3.1*' --out klein.html
    python examples/pbc_plot3d.py 3 8 R2.1 --eigenvector 1 --meridians --out R2.1.html
    python examples/pbc_plot3d.py 3 8 R2.1 --eigenvector 3 --edge-energy --out R2.1_bonds.html
    python examples/pbc_plot3d.py 4 5 R4.2 --colouring --out R4.2.png --net R4.2_net.png
    python examples/pbc_plot3d.py 7 3 'R7.1*' --rows 2 --out R7.1.html   # handles in two rows

An .html file is an interactive plotly page (needs ``pip install hypertiling[plot3d]``); any other
suffix (.png, .pdf, .svg) gives a static matplotlib picture.  Only simple lattices can be drawn
(``pbc_menu(p, q, simple=True)``); up to genus 10 or so the picture stays readable.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from hypertiling.graphics.pbc3d import plot_net, plot_pbc_graph_3d
from hypertiling.operators import adjacency, degree
from hypertiling.pbc import HyperbolicPBCGraph, pbc_menu, surface

# categorical colours for --colouring, told apart also by colour-blind readers (as the handles in pbc3d)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def laplacian_mode(nbrs, k):
    """The k-th eigenvector of the graph Laplacian D - A, by increasing eigenvalue (k = 0 is constant)."""
    laplacian = (degree(nbrs) - adjacency(nbrs)).toarray()
    values, vectors = np.linalg.eigh(laplacian)
    return values[k], vectors[:, k]


def describe(g):
    """How hypertiling names a lattice, as lines for a title: the {p,q} lattice, and the regular map it lives on.

    The sites of the {p,q} lattice are p-gons, q of them at every vertex, on a closed surface of genus g.
    ``HyperbolicPBCGraph(p, q, "Rg.n")`` builds it from Conder's census of regular maps, which lists every map once,
    as Rg.n of type {p,q} with p <= q; ``"Rg.n*"`` is its dual, of type {q,p}, whose sites are the vertices of Rg.n.
    """
    m = g.map
    listed = m.label.rstrip("*")
    if m.dual:
        source = f"the dual of the regular map {listed} {{{m.q},{m.p}}} in Conder's census"
    else:
        source = f"the regular map {listed} {{{m.p},{m.q}}} in Conder's census" + (", self-dual" if m.self_dual else "")
    return [f"{{{g.p},{g.q}}} lattice {m.label}: {g.n} sites ({g.p}-gons, {g.q} at every vertex) on a surface of "
            f"genus {m.genus}",
            f'HyperbolicPBCGraph({g.p}, {g.q}, "{m.label}"): {source}']


def colouring(nbrs):
    """A colour for every site such that neighbours differ (greedy, largest degree first), and how many it takes."""
    colour = [-1] * len(nbrs)
    for c in sorted(range(len(nbrs)), key=lambda c: -len(set(nbrs[c]))):
        used = {colour[d] for d in nbrs[c]}
        colour[c] = next(k for k in range(len(nbrs)) if k not in used)
    return colour, max(colour) + 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("p", type=int, help="sites are p-gons")
    parser.add_argument("q", type=int, help="q sites meet at every vertex")
    parser.add_argument("label", nargs="?", help="menu label, e.g. 'R3.1*'; without it, list the simple lattices")
    parser.add_argument("--out", help="output file: .html for plotly, .png/.pdf/.svg for matplotlib "
                                      "(default: pbc_<p>_<q>_<label>.html)")
    parser.add_argument("--eigenvector", type=int, metavar="K",
                        help="colour the sites by the K-th eigenvector of the graph Laplacian (K = 1: the first "
                             "non-constant one)")
    parser.add_argument("--edge-energy", action="store_true",
                        help="with --eigenvector: colour every edge by (v_c - v_d)^2, its share of the eigenvalue")
    parser.add_argument("--colouring", action="store_true",
                        help="colour the sites so that neighbours differ (a proper colouring, greedily)")
    parser.add_argument("--meridians", action="store_true", help="mark the meridian of every handle")
    parser.add_argument("--no-tiles", action="store_true", help="do not shade the tiles")
    parser.add_argument("--view", type=float, nargs=2, default=(35.0, -60.0), metavar=("ELEV", "AZIM"),
                        help="elevation and azimuth of the eye in degrees (default: 35 -60)")
    parser.add_argument("--net", metavar="PATH", help="also draw the surface cut open into a disk, with matplotlib")
    parser.add_argument("--refine", type=int, default=2, help="refinement of the surface mesh (default: 2)")
    parser.add_argument("--max-refine", type=int, default=2,
                        help="refine up to this level if the handles do not fit (default: 2)")
    parser.add_argument("--seed", type=int, default=0, help="seed for the search of the handles (default: 0)")
    parser.add_argument("--rows", type=int, help="rows of handles around the sphere (default: 1 up to genus 10)")
    parser.add_argument("--relax", type=int, default=16,
                        help="steps that even out the tiles on the sphere (default: 16; 0 for none)")
    parser.add_argument("--flare", type=float, default=0.3,
                        help="how much the tubes narrow from their holes, 0 to below 1 (default: 0.3; 0: no flare)")
    args = parser.parse_args(argv)
    if args.edge_energy and args.eigenvector is None:
        parser.error("--edge-energy needs --eigenvector")
    if args.colouring and args.eigenvector is not None:
        parser.error("--colouring and --eigenvector both colour the sites; choose one")

    if args.label is None:
        print(pbc_menu(args.p, args.q, simple=True))
        print("\nPick a label of genus up to about 10, e.g.:  python examples/pbc_plot3d.py "
              f"{args.p} {args.q} <label> --out lattice.html")
        return None

    g = HyperbolicPBCGraph(args.p, args.q, args.label)
    out = Path(args.out or f"pbc_{args.p}_{args.q}_{args.label.replace('*', '_dual')}.html")
    backend = "plotly" if out.suffix.lower() in (".html", ".htm") else "matplotlib"

    start = time.perf_counter()
    emb = surface.embed(g, refine=args.refine, max_refine=args.max_refine, seed=args.seed, rows=args.rows,
                        relax=args.relax, flare=args.flare)
    print(f"{g!r}: embedded in {time.perf_counter() - start:.1f} s")

    values, colours, energy = None, None, None
    lines, shown = describe(g), []
    if args.eigenvector is not None:
        eigenvalue, values = laplacian_mode(g.get_nbrs_list(), args.eigenvector)
        shown.append(f"sites: Laplacian eigenvector {args.eigenvector} (eigenvalue {eigenvalue:.4g})")
        if args.edge_energy:  # the shares of the edges add up to the eigenvalue: v.(D - A)v = sum (v_c - v_d)^2
            energy = (values[emb.edges[:, 0]] - values[emb.edges[:, 1]]) ** 2
            shown.append("edges: (v_c - v_d)^2, their shares of the eigenvalue")
    if args.colouring:
        colour, count = colouring(g.get_nbrs_list())
        colours = [PALETTE[k % len(PALETTE)] for k in colour]
        shown.append(f"sites: a colouring with {count} colours, neighbours differ")
    if shown:
        lines.append("; ".join(shown))

    picture = plot_pbc_graph_3d(emb, site_values=values, site_colors=colours, edge_values=energy,
                                tiles=not args.no_tiles, meridians=args.meridians, backend=backend,
                                title="\n".join(lines), view=args.view)
    if backend == "plotly":
        picture.write_html(out, include_plotlyjs=True)
    else:
        picture.figure.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")

    if args.net:
        import matplotlib.pyplot as plt

        ax = plot_net(emb.part.net, site_values=values)
        ax.set_title("\n".join(describe(g) + ["the surface cut open along the meridians and the chain into a disk"]),
                     fontsize=10)
        ax.figure.savefig(args.net, dpi=150, bbox_inches="tight")
        plt.close(ax.figure)
        print(f"wrote {args.net}")
    return picture


if __name__ == "__main__":
    import matplotlib

    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg"):
        matplotlib.use("Agg")  # files only; nothing is shown on screen
    main()
