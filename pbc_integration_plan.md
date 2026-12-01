# Integrating `hypertiling.pbc` into hypertiling

Goal: PBC lattices should be created, simulated on and plotted exactly the way users already handle
open lattices.

State: branch `pbc`, step 1 (packaging) done on 2026-12-01. The full suite passes (1,540 tests); 16
slow ones are deselected by default.

## How hypertiling is used today

* **Two factories, one size argument.** `HyperbolicTiling(p, q, n, kernel=...)` gives cells with
  Poincaré-disk coordinates. `HyperbolicGraph(p, q, n, kernel=...)` gives neighbours only. In both, `n` is
  the number of layers.
* **Simulations.** `get_nbrs_list()` goes into `operators.adjacency/degree/identity`, which give sparse
  Laplacians and Helmholtz operators. Alternatively, Monte Carlo loops call `get_nbrs(i)`. Open lattices
  need a `boundary=` mask, and about half of the sites are on the boundary. PBC removes that problem.
* **Plotting.** Functions in `hypertiling.graphics` take the lattice object, as in
  `plot_tiling(T, colors)` and `svg.Tiling(T, ...)`, and need Poincaré-disk coordinates.
* **Docs.** Sphinx with one API page per module. The notebooks in `examples/` are executed by the docs
  build (`nbsphinx_execute = 'always'`) and by CI (`hatch run test:nb`). They are committed without
  outputs: the `nbstripout` pre-commit hook strips them.

## What exists

| Part | Code | State |
|---|---|---|
| Lattices | `pbc/conder.py`, `todd_coxeter.py`, `words.py`, `graph.py`, `lattice.py` (`HyperbolicPBCGraph`, `pbc_menu`) | Done. Cross-checked against GAP; Conder's table checked (`tools/check_conder_table.py`). Works with `operators.*` unchanged. |
| 3D plots | `pbc/surface.py` (`embed`, `net`, …), `graphics/pbc3d.py` (`plot_pbc_graph_3d`, `plot_net`), `plot3d` extra, `examples/pbc_plot3d.py`, `examples/pbc-surface-plots.ipynb` | Done (milestones 0–7 of `pbc_plot3d_plan.md`). Simple lattices of genus ≥ 1 only. `plot_pbc_graph_3d(G)` takes the lattice directly, like `plot_tiling(T)`. |
| Open lattices from relators | `pbc/obc.py` (`RelatorTiling`) | A draft, not public API. It has the GRC interface plus cyclic neighbour lists. |
| Notes | `pbc_construction.md`, `pbc_plot3d_plan.md`, `pbc_beyond_conder.md` | Dev notes. |

Still missing: nothing is reachable from `import hypertiling` or the factory, there is no docs page, no
changelog entry and no README section.

## Plan

### 1. Packaging (done)

Done as listed below. The CI check runs `hypertiling.pbc.pbc_menu`, since the top-level export comes in
step 2. `obc.py` now lives in `hypertiling/experimental/` (still in the wheel, but behind the
experimental warning); `tools/bench_obc_relators.py` imports it from there.

* **Data file missing from the wheel** (rechecked at 0fd0916). The wheel has every pbc module but not
  `data/regular_orientable_maps_301.tsv.gz`, so `pbc_menu` fails after `pip install`. Fix: add
  `[tool.setuptools.package-data] "hypertiling.pbc" = ["data/*.tsv.gz"]`. In CI `install-local`, run
  `python -c "import hypertiling as ht; ht.pbc_menu(7, 3)"` after `pip install .`.
* **The draft `obc.py` ships in the wheel.** Move it to `hypertiling/experimental/` until parts of it are
  promoted (see step 4), and update the imports in `tests/test_pbc_obc.py`.
* **plotly where notebooks run.** Add the `plot3d` extra to the hatch `test` and `doc` envs. Both execute
  `pbc-surface-plots.ipynb`, whose plotly cell otherwise raises `ImportError`.
* Set `requires-python = ">=3.10"`: pbc needs 3.9, the SVG code uses `tuple[...]`, and CI tests 3.10 and
  later. Bump the version to 1.6.0 in `pyproject.toml` and `__init__.py`.

### 2. Public API: same entry point as every other lattice

```python
import hypertiling as ht
from hypertiling.graphics.pbc3d import plot_pbc_graph_3d

ht.pbc_menu(7, 3, simple=True)                       # what exists: label, genus, sites, multiplicity
G = ht.HyperbolicGraph(7, 3, 24, kernel="PBC")       # by number of sites
G = ht.HyperbolicGraph(7, 3, "R3.1*", kernel="PBC")  # by menu label
G = ht.HyperbolicPBCGraph(7, 3, 24)                  # the same, without the factory
plot_pbc_graph_3d(G, site_values=v).write_html("klein.html")
```

* **Factory.** Add `GraphKernels.PBC = "PBC"` and `GRAPHS["PBC"] = HyperbolicPBCGraph`. The third argument
  stays "the size":
  * an int selects the first menu item with exactly that many sites (simple lattices come first in menu
    order);
  * a str selects by label;
  * if nothing matches, raise a `ValueError` that names the nearest sizes.

  No test or notebook loops over all `GraphKernels`.
* **Top level.** Add `from . import pbc` and `from .pbc import HyperbolicPBCGraph, pbc_menu`, and extend
  `__all__`. Plot functions stay in `hypertiling.graphics.pbc3d`, as `plot_tiling` stays in
  `graphics.plot`.
* **Base class.** Change it from `Graph` to `GraphExtended`. That gives `h`, `r` and `hr` like the other
  graph kernels.
* **Lattice data on the lattice, not only on the embedding:**
  * `get_edges()`: an (E, 2) array from `sides`. Today it exists only as `SurfaceEmbedding.edges`, after
    a full embedding; let `surface` reuse the new method.
  * `get_vertex_cycles()`: the sites around each vertex, from `_vertex_cycles`.
  * `genus`: a property; today it is `G.map.genus`.
  * `dual()`: the {q,p} lattice of the same map, with `*` added to or removed from the label.
* **Lattices outside the menu.** Add `HyperbolicPBCGraph.from_relators(p, q, relators)`, built on
  `coset_graph`, which `pbc.__init__` should also export. That covers tori, such as the ones the surface
  tests already use, and other censuses. Add `from_permutations` later, when the recommendations of
  `pbc_beyond_conder.md` land.

### 3. Docs, examples, CI, hygiene

* **Notebooks:**
  * Strip the outputs of `pbc-surface-plots.ipynb`. It is 3.8 MB because the nbstripout hook isn't
    installed in this clone; running `pre-commit install` prevents a repeat.
  * Add a first-steps `examples/pbc.ipynb`: menu, lattice, Laplacian spectrum, a short Ising run, open
    vs. periodic boundaries. End it with a pointer to the surface-plot notebook.
  * Then delete `examples/pbc_demo.py`. It still imports the private `_other_sides`, and its homology
    check is now covered by the `tree_cotree` tests.
* **Docs:**
  * Add `doc/pbc.rst`: the text of `pbc_construction.md`, a short "how the 3D picture is made" from the
    "As built" notes of `pbc_plot3d_plan.md`, and `automodule` for `hypertiling.pbc`, `.conder`, `.graph`,
    `.surface` and `hypertiling.graphics.pbc3d`.
  * Add both notebooks to the index under a new caption, "Periodic boundary conditions".
  * The plan files and `pbc_beyond_conder.md` stay dev notes.
* **README and CHANGELOG.** Add a README section with the snippet above and `pip install
  hypertiling[plot3d]`, and a CHANGELOG v1.6 entry. Ask users to cite Conder's census in the README, the
  docs and the `HyperbolicPBCGraph` docstring.
* **CI:**
  * Add `test_pbc.py`, `test_pbc_graph.py`, `test_pbc_surface.py` and `test_pbc3d.py` to the plain job:
    they need no numba.
  * Add `test_pbc_obc.py` to the numba job; its pure-Python fallback is very slow.
  * Install `plot3d` in the coverage job.
  * Run the `slow` sweeps only on `workflow_dispatch`.
* **Tests.** `test_pbc3d.py` calls `pytest.importorskip("plotly...")` at module level. Without plotly it
  therefore also skips the matplotlib tests and the example-script test. Move the skip onto the plotly
  tests.
* **Branch.** Move the GRC odd-q fix (d7d0e32, f9e4804) into its own PR. (`Graph_from_relations.g`, the
  reference for the GAP cross-check, is now in `tools/gap/`.)

### 4. Plotting

* **3D: done.** Left for later (`pbc_plot3d_plan.md` §9): multigraphs and one-site lattices, and
  symmetric layouts. Neither blocks the release.
* **2D unfolding onto the Poincaré disk: still open, now cheaper through `obc.py`.**
  * `obc.py` builds an open patch by breadth-first search over a coset table, moving along R and S.
  * Carry the PBC site along in the same search: `site_of[c·x] = perms[x][site_of[c]]`, with R and S
    swapped for duals. This needs no geometric matching of sides, unlike the GRC-based plan.
  * The result is a patch with coordinates plus `site_of`. Then `plot_tiling(T, field[site_of])` and
    `svg.Tiling` draw PBC data with the geometry intact. Check that both accept a `RelatorTiling`.
  * The first occurrence of each site gives a fundamental domain.
  * Test: every adjacency in the patch maps to a PBC adjacency, and every site appears.
  * API: `G.unfold(n_layers) -> (tiling, site_of)`. This is the first piece of `obc.py` to promote out of
    `experimental/`.
  * It complements the 3D picture: 2D shows the geometry, 3D the topology.

## Order

1. Packaging PR: data file, `obc.py` out of the wheel, plotly in the hatch envs, Python and version bump.
2. Factory, top-level exports, `GraphExtended`, the lattice-data methods, and `from_relators`, with tests
   and doctests.
3. Notebooks, docs, README, changelog and CI. Release v1.6.0, "Periodic boundary conditions", with the 3D
   plots included.
4. 2D unfolding via `obc.py` (v1.6.x).
5. Beyond Conder (`pbc_beyond_conder.md`) and 3D plots for multigraphs.
