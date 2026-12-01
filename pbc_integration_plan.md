# Integrating `hypertiling.pbc` into hypertiling

Goal: PBC lattices should be created, simulated on and plotted exactly the way users already handle
open lattices.

State: branch `pbc`, steps 1 (packaging), 2 (public API) and 3 (docs, examples, CI) done on 2026-12-01,
except moving the GRC fix into its own PR. The full suite passes (1,709 tests); 16 slow ones are deselected
by default.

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
| Lattices | `pbc/conder.py`, `todd_coxeter.py`, `words.py`, `graph.py`, `lattice.py` (`HyperbolicPBCGraph`, `pbc_menu`) | Done. Cross-checked against GAP; Conder's table checked (`tools/check_conder_table.py`). Works with `operators.*` unchanged. Public since step 2: `ht.HyperbolicGraph(p, q, n, kernel="PBC")`, `ht.HyperbolicPBCGraph`, `ht.pbc_menu`. |
| 3D plots | `pbc/surface.py` (`embed`, `net`, …), `graphics/pbc3d.py` (`plot_pbc_graph_3d`, `plot_net`), `plot3d` extra, `examples/pbc_plot3d.py`, `examples/pbc-surface-plots.ipynb` | Done (milestones 0–7 of `pbc_plot3d_plan.md`). Simple lattices of genus ≥ 1 only. `plot_pbc_graph_3d(G)` takes the lattice directly, like `plot_tiling(T)`. |
| Open lattices from relators | `pbc/obc.py` (`RelatorTiling`) | A draft, not public API. It has the GRC interface plus cyclic neighbour lists. |
| Notes | `pbc_construction.md`, `pbc_plot3d_plan.md`, `pbc_beyond_conder.md` | Dev notes. |

Docs (`doc/pbc.rst`), the first-steps notebook `examples/pbc.ipynb`, a README section and a CHANGELOG entry
were added in step 3.

## Plan

### 1. Packaging (done)

Done as listed below. The CI check of the packaged data runs `ht.pbc_menu` and the factory since step 2. `obc.py` now lives in `hypertiling/experimental/` (still in the wheel, but behind the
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

### 2. Public API: same entry point as every other lattice (done)

Done as listed below, with tests in `tests/test_pbc_api.py`. Details settled on the way:

* `HyperbolicPBCGraph(p, q, n)` takes the size as `n`, like every kernel; the Status message of the
  factory says so, and another one names the other lattices of the same size.
* A self-dual map is listed once, but `"Rg.n*"` also selects its dual (an isomorphic lattice whose sites
  are the vertices of Rg.n), so `dual()` always toggles the `*`.
* `from_relators(p, q, relators, *, max_cosets)` also takes the flat and spherical types. `GraphExtended`
  has only hyperbolic lengths, so their `r`, `h`, `hd` and `hr` are nan. `label` and `map` are None, and
  `relators` keeps the relators; `dual()` works for these lattices too.
* `get_vertex_cycles()` numbers the vertices as the corners of `surface.flag_mesh`, in the same sense as
  the neighbour lists. `dual()` numbers its sites on its own.
* `get_edges()`, `graph._other_sides` and `surface.flag_mesh` share `graph._edge_sides`.
* `G[i]` gives `G.get_nbrs(i)`, as in the other graph kernels.
* CI (pulled forward from step 3): the CI-run `test_core.py` and `test_neighbours.py` build PBC lattices
  through the factory; the plain jobs (GitHub and GitLab) run the pbc tests, the numba jobs
  `test_pbc_api.py` and `test_pbc_obc.py`; the packaged-data check uses `ht.pbc_menu` and the factory.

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

### 3. Docs, examples, CI, hygiene (done, except the GRC PR)

Done as listed below. Details settled on the way:

* Citation: both papers and the list (Conder and Dobcsányi 2001, Conder 2009, the list of 2012/2013), in the
  README, `doc/pbc.rst`, the `HyperbolicPBCGraph` docstring and `pbc.ipynb`.
* `animations.ipynb`: the bug was in `AnimatorPath`, which passed `frames` as a numpy integer; matplotlib 3.7 and
  later make it the `maxlen` of a deque. Fixed, with `tests/test_animation.py`.
* `pbc.ipynb` compares R129.1\* (1536 sites) with an open {7,3} lattice of 7 layers (1625 sites, 62% on the
  boundary): the periodic Laplacian has a gap (0.77, 21-fold), the open one eigenvalues down to 0 (a line through
  the centre cuts it in two halves along 26 edges); the Ising model orders below T ≈ 5.5 on the periodic lattice
  and loses order at T ≈ 3.5 on the open one. It runs in about 30 s.
* The docs build (`hatch run doc:build`) had no notebooks: the toctrees name `../examples/x`, which Sphinx reads
  as `doc/examples/x`, and only the old GitLab job copied the notebooks there. `doc/conf.py` now copies them. It also
  skips the "Alias for field number" members of NamedTuples, which duplicated their Attributes sections.
* CI: the slow sweeps run in a job of their own, `slow-sweeps` (GitHub: `workflow_dispatch` only; GitLab: manual).
  The GitLab install jobs for Python 3.5, 3.7 and Debian bullseye (Python 3.9) were dropped for one on 3.10, since
  `requires-python` is `>=3.10`.
* `test_embed_of_a_relaxed_chain` sets `surface._WINDOW` empty, so that R5.1 gets a relaxed chain with every
  numpy and scipy; checked on Python 3.10 with numpy 2.2 and scipy 1.15.

* **Notebooks:**
  * Strip the outputs of `pbc-surface-plots.ipynb`. It is 3.8 MB because the nbstripout hook isn't
    installed in this clone; running `pre-commit install` prevents a repeat. Also set its kernelspec to
    `python3`, as in the other notebooks: it names the local kernel `hyper-venv`, so `hatch run test:nb`
    (the CI job `test-examples`) fails with `NoSuchKernel`. With `--nbmake-kernel=python3` it runs.
  * `animations.ipynb` fails in `matplotlib.animation.FuncAnimation` with matplotlib 3.11 ("an integer is
    required" for `save_count`), independent of pbc.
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
  * Done in step 2: the pbc tests in the plain job (they need no numba), `test_pbc_obc.py` in the numba
    job (its pure-Python fallback is very slow).
  * Install `plot3d` in the coverage job.
  * Run the `slow` sweeps only on `workflow_dispatch`.
* **Tests.** `test_pbc3d.py` calls `pytest.importorskip("plotly...")` at module level. Without plotly it
  therefore also skips the matplotlib tests and the example-script test. Move the skip onto the plotly
  tests.
* **Python 3.10.** `test_embed_of_a_relaxed_chain` fails on Python 3.10, with numpy 2.2 and scipy 1.15
  (the newest for 3.10) as well as with numpy 1.26 and scipy 1.11. There R5.1 gets a valid embedding
  without a relaxed chain, so the test's premise does not hold; it passes with numpy 2.5 and scipy 1.18
  on 3.12 and 3.14. Every other test passes on these stacks. GitHub CI runs the test on 3.12 and later
  only, but GitLab's `tests-full-cov` uses `python:3.10`.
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
   and doctests (done).
3. Notebooks, docs, README, changelog and CI (done). Then the GRC PR, and release v1.6.0, "Periodic boundary
   conditions", with the 3D plots included (set the date in the CHANGELOG).
4. 2D unfolding via `obc.py` (v1.6.x).
5. Beyond Conder (`pbc_beyond_conder.md`) and 3D plots for multigraphs.
