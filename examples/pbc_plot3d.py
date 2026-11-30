"""Draw a hyperbolic {p,q} lattice with periodic boundary conditions on its closed surface in 3D.

The lattice lives on a closed surface of genus g, drawn as a sphere with g handles: the sites sit on the
sphere, and the edges that wrap around the surface run over the handles.  The drawing keeps the order of
the neighbours around every site, and no two edges cross.  It shows the topology, not the geometry: the
tiles are stretched, most of all next to the handles.

Examples::

    python examples/pbc_plot3d.py 7 3                       # list the simple {7,3} lattices
    python examples/pbc_plot3d.py 7 3 'R3.1*' --out klein.html
    python examples/pbc_plot3d.py 3 8 R2.1 --eigenvector 1 --meridians --out R2.1.html
    python examples/pbc_plot3d.py 4 5 R4.2 --out R4.2.png --net R4.2_net.png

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


def laplacian_mode(nbrs, k):
    """The k-th eigenvector of the graph Laplacian D - A, by increasing eigenvalue (k = 0 is constant)."""
    laplacian = (degree(nbrs) - adjacency(nbrs)).toarray()
    values, vectors = np.linalg.eigh(laplacian)
    return values[k], vectors[:, k]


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
    parser.add_argument("--meridians", action="store_true", help="mark the meridian of every handle")
    parser.add_argument("--no-tiles", action="store_true", help="do not shade the tiles")
    parser.add_argument("--view", type=float, nargs=2, default=(35.0, -60.0), metavar=("ELEV", "AZIM"),
                        help="elevation and azimuth of the eye in degrees (default: 35 -60)")
    parser.add_argument("--net", metavar="PATH", help="also draw the surface cut open into a disk, with matplotlib")
    parser.add_argument("--refine", type=int, default=2, help="refinement of the surface mesh (default: 2)")
    parser.add_argument("--max-refine", type=int, default=2,
                        help="refine up to this level if the handles do not fit (default: 2)")
    parser.add_argument("--seed", type=int, default=0, help="seed for the search of the handles (default: 0)")
    args = parser.parse_args(argv)

    if args.label is None:
        print(pbc_menu(args.p, args.q, simple=True))
        print("\nPick a label of genus up to about 10, e.g.:  python examples/pbc_plot3d.py "
              f"{args.p} {args.q} <label> --out lattice.html")
        return None

    g = HyperbolicPBCGraph(args.p, args.q, args.label)
    out = Path(args.out or f"pbc_{args.p}_{args.q}_{args.label.replace('*', '_dual')}.html")
    backend = "plotly" if out.suffix.lower() in (".html", ".htm") else "matplotlib"

    start = time.perf_counter()
    emb = surface.embed(g, refine=args.refine, max_refine=args.max_refine, seed=args.seed)
    print(f"{{{args.p},{args.q}}} {args.label}: genus {emb.genus}, {g.n} sites, "
          f"embedded in {time.perf_counter() - start:.1f} s")

    values, title = None, f"{args.label} {{{args.p},{args.q}}}: genus {emb.genus}, {g.n} sites"
    if args.eigenvector is not None:
        eigenvalue, values = laplacian_mode(g.get_nbrs_list(), args.eigenvector)
        title += f", Laplacian eigenvector {args.eigenvector} (eigenvalue {eigenvalue:.4g})"

    picture = plot_pbc_graph_3d(emb, site_values=values, tiles=not args.no_tiles, meridians=args.meridians,
                                backend=backend, title=title, view=args.view)
    if backend == "plotly":
        picture.write_html(out, include_plotlyjs=True)
    else:
        picture.figure.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")

    if args.net:
        import matplotlib.pyplot as plt

        ax = plot_net(emb.part.net, site_values=values)
        ax.set_title(f"{args.label}: the surface cut open along the meridians and the chain")
        ax.figure.savefig(args.net, dpi=150, bbox_inches="tight")
        plt.close(ax.figure)
        print(f"wrote {args.net}")
    return picture


if __name__ == "__main__":
    import matplotlib

    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg"):
        matplotlib.use("Agg")  # files only; nothing is shown on screen
    main()
