# Integrating `hypertiling.pbc` into hypertiling

Goal: PBC lattices should be created, simulated on and plotted exactly the way users already handle
open lattices.

## How hypertiling is used today

* **Two factories, one size argument.** `HyperbolicTiling(p, q, n, kernel=...)` gives cells with
  Poincaré-disk coordinates. `HyperbolicGraph(p, q, n, kernel=...)` gives neighbours only, which is
  faster and lighter. In both, `n` is the number of layers.
* **Simulation workflow.** `nbrs = G.get_nbrs_list()` goes into `operators.adjacency/degree/identity`,
  which give scipy sparse Laplacians and Helmholtz operators for the solvers. Alternatively, Monte Carlo
  loops call `get_nbrs(i)` (Ising, voter model). Open lattices need a `boundary=` mask, and about half of
  the sites lie on the boundary. That is the problem PBC removes.
* **Plotting** needs coordinates (`get_vertices`, `get_center`, `get_polygon`), via `graphics.plot.plot_tiling`
  and `graphics.svg.Tiling`. Graph kernels cannot be plotted.
* **Docs:** Sphinx with one API page per module. The notebooks in `examples/` are rendered into the docs
  and executed in CI (`hatch run test:nb`).

## Where `pbc` stands

`HyperbolicPBCGraph(p, q, label)` and `pbc_menu` already use hypertiling's neighbour format. The operators
work unchanged: for R3.1\*, `adjacency - degree` has zero row sums, and multi-edge counts add up in the
COO→CSR conversion. However, `pbc` cannot be reached from `import hypertiling` or the factory, is missing
from the docs, notebooks and changelog, and does not survive a normal install (step 1).

## Plan

### 1. Packaging (blocker)

* **The data file is missing from the wheel.** Building one shows `pbc/*.py` but not
  `data/regular_orientable_maps_301.tsv.gz`, so `pbc_menu` fails after `pip install`. Fix: add
  `[tool.setuptools.package-data] "hypertiling.pbc" = ["data/*.tsv.gz"]`. In CI `install-local`, run
  `python -c "import hypertiling as ht; ht.pbc_menu(7, 3)"` after `pip install .`.
* Set `requires-python = ">=3.10"`. The current `>=3.5` is wrong: `pbc` uses `importlib.resources.files`
  (3.9), the SVG code uses `tuple[...]` annotations, and CI tests 3.10 and later.
* Bump to 1.6.0 (new feature) in both `pyproject.toml` and `__init__.py`.

### 2. Public API: same entry point as every other lattice

```python
import hypertiling as ht
ht.pbc_menu(7, 3, simple=True)                       # what exists: label, genus, sites, multiplicity
G = ht.HyperbolicGraph(7, 3, 24, kernel="PBC")       # by number of sites
G = ht.HyperbolicGraph(7, 3, "R3.1*", kernel="PBC")  # by menu label
G = ht.HyperbolicPBCGraph(7, 3, 24)                  # the same, without the factory
```

* Add `GraphKernels.PBC = "PBC"` and `GRAPHS["PBC"] = HyperbolicPBCGraph`. The third argument stays
  "the size":
  * An int selects the first menu item with exactly that many sites. Menu order already puts simple
    lattices before multigraphs.
  * A str selects by label.
  * If nothing matches, raise a `ValueError` that names the nearest available sizes.

  `HyperbolicTiling(kernel="PBC")` keeps its "try HyperbolicGraph" error, since a PBC lattice has no
  coordinates. No test or notebook loops over all `GraphKernels`, so the new entry breaks nothing.
* In `hypertiling/__init__.py`, add `from . import pbc` and `from .pbc import HyperbolicPBCGraph, pbc_menu`,
  and extend `__all__`. The pbc modules import in about 2 ms, and the table is read lazily.
* Change the base class from `Graph` to `GraphExtended`. That gives `h`, `r` and `hr` (lattice spacing,
  radii) like the other graph kernels, which field-theory discretisations need. Locally, a PBC lattice is
  still {p,q}.
* Expose data that is already computed but private, for models beyond nearest neighbours (gauge fields,
  hyperbolic surface codes):
  * `get_edges()`: an (E, 2) array whose row is the edge id, from `sides`;
  * `get_vertex_cycles()`: the sites around each vertex, from `_vertex_cycles`;
  * `dual()`: the {q,p} lattice of the same map (label ± `*`; self-dual maps return themselves);
  * `genus`.
* For power users: export `coset_graph` from `hypertiling.pbc`, and add
  `HyperbolicPBCGraph.from_relators(p, q, relators)`. Groups outside Conder's list (tori, other censuses)
  then get the same class.

### 3. Docs, examples, CI, hygiene

* **Notebook `examples/pbc.ipynb`** replaces `examples/pbc_demo.py`, which imports the private
  `_other_sides`. Contents:
  * the menu;
  * building a lattice;
  * the Laplacian spectrum;
  * a short Ising Monte Carlo run;
  * open vs. periodic boundaries, comparing boundary fraction and spectrum.

  It is then executed in CI and rendered in the docs automatically. Move the demo's homology check
  (2g independent loops, `gf2_rank`) into `tests/test_pbc_graph.py`, since the tests only cover the Euler
  characteristic so far.
* **Docs.** Add a `doc/pbc.rst` page:
  * the text of `pbc_construction.md` (`sphinx-mdinclude` is already a doc extra);
  * `automodule` for `hypertiling.pbc`, `.conder` and `.graph`;
  * a new index caption "Periodic boundary conditions".

  Then delete the root copy of `pbc_construction.md`. `pbc_plot3d_plan.md` and this file stay dev notes
  until they are implemented.
* **README and CHANGELOG.** Add a README section with the snippet above, and a CHANGELOG v1.6 entry.
  Ask users to cite Conder's census, the data source, in the README, the docs and the
  `HyperbolicPBCGraph` docstring.
* **CI.** `unit-test-plain` runs hand-picked test modules, so add `tests/test_pbc*.py` there. pbc needs no
  numba, so the plain job is the right one. Run the `slow` sweep only on `workflow_dispatch`.
* **Branch.** Move the GRC odd-q fix (in d7d0e32 and f9e4804) into its own PR, unrelated to pbc. Keep
  `gap/Graph_from_relations.g` as `tools/gap/`: it is the reference for the cross-check in
  `pbc_construction.md`, and it is not shipped.

### 4. Plotting (after steps 1–3, cheapest first)

* **2D, by unfolding onto an ordinary tiling.** Do a breadth-first search over a GRC tiling from cell 0,
  tracking which tiling side is side 0 of the PBC site, to get `site_of[cell]`. The tiling side is found
  from shared vertices, and orientation from the vertex order. Then every existing tool works unchanged:
  `plot_tiling(T, field[site_of])`, `svg.Tiling(facecolors=...)` and the animations. The first n distinct
  sites in breadth-first order form a fundamental domain, which can be drawn with its glued boundary edges
  colour-paired. It is also a strong test: every adjacency in the tiling must map to an adjacency in the
  PBC lattice. API: `G.unfold(tiling) -> np.ndarray`.
* **3D, following `pbc_plot3d_plan.md`.** Keep the geometry in `pbc/surface.py`, but put the drawing in
  `graphics/pbc3d.py`, next to `graphics.plot` and `graphics.svg` (not in `pbc/plot3d.py`). plotly stays
  an optional extra and is imported lazily.

## Order

1. Packaging fix and version/Python bump: a small PR that fixes a real install bug.
2. Factory, top-level exports, `GraphExtended`, edges, vertex cycles, `dual`, with tests and doctests.
3. Notebook, docs, README and changelog. Release as v1.6.0, "Periodic boundary conditions".
4. 2D unfolding plots (v1.6.x).
5. 3D plots (`pbc_plot3d_plan.md`).
