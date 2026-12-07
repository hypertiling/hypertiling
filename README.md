
  
<div align="center">

<!-- Project Logo -->
<img src="assets/logo_blank.svg" width="380" alt="hypertiling logo">

# hypertiling

[![PyPI](https://img.shields.io/pypi/v/hypertiling)](https://pypi.org/project/hypertiling/)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/hypertiling)](https://pypistats.org/packages/hypertiling)
[![Website](https://img.shields.io/website?down_message=offline&up_message=online&url=http%3A%2F%2Fwww.hypertiling.de%2F)](http://www.hypertiling.de)
[![Discord](https://img.shields.io/discord/990718743455883336?label=discord)](https://discord.gg/f9GW9B2Ezs)

[![CI/CD Pipeline](https://github.com/hypertiling/hypertiling/actions/workflows/pipeline.yml/badge.svg?branch=master)](https://github.com/hypertiling/hypertiling/actions/workflows/pipeline.yml)
[![badge_coverage][]]()
<a href="https://doi.org/10.5281/zenodo.7559393">
  <img src="https://zenodo.org/badge/DOI/10.5281/zenodo.7559393.svg" alt="DOI">
</a>

---
### A high-performance Python library for the generation and visualization of hyperbolic tilings


</div>

---

[badge_coverage]: https://git.physik.uni-wuerzburg.de/hypertiling/hypertiling/badges/master/coverage.svg
[badge_maintainability]: https://git.physik.uni-wuerzburg.de/hypertiling/hypertiling/-/jobs/298389/artifacts/raw/public/badges/maintainability.svg


**hypertiling** is a high-performance Python library for the generation and visualization of regular hyperbolic lattices embedded in the Poincare disk model. Using highly optimized, efficient algorithms, hyperbolic tilings with millions of vertices can be created in a matter of minutes on a single workstation computer. Facilities including computation of adjacent vertices, dynamic lattice manipulation, refinements, as well as powerful plotting and animation capabilities are provided to support advanced uses of hyperbolic graphs. 


## Installation

hypertiling is available in the [PyPI](https://pypi.org/) package index and can be installed using
```
$ pip install hypertiling
```

For optimal performance, we highly recommand to use hypertiling together with `python-numba`, which, if not already present on your system can be installed automatically using the `[numba]`-suffix, i.e.
```
$ pip install hypertiling[numba]
```
The package can also be locally installed from our public [git repository](https://git.physik.uni-wuerzburg.de/hypertiling/hypertiling) via
```
$ git clone https://git.physik.uni-wuerzburg.de/hypertiling/hypertiling
$ pip install .
```


## Quick Start

In Python, import tiling object from the **hypertiling** library

```python
from hypertiling import HyperbolicTiling
```
Set parameters, initialize and generate the tiling

```python
p = 7
q = 3
nlayers = 5

T = HyperbolicTiling(p,q,nlayers) 
```

## Periodic boundary conditions

An open hyperbolic lattice is mostly boundary. A periodic lattice closes onto itself on a surface of genus g ≥ 2, so it has no boundary, and every site has exactly p neighbours. hypertiling builds these lattices from Marston Conder's census of regular maps of genus 2 to 301, and they work like every other graph: `get_nbrs_list()` goes into `hypertiling.operators`, and Monte Carlo codes call `get_nbrs(i)`.

```python
import hypertiling as ht
from hypertiling.graphics.pbc3d import plot_pbc_graph_3d

ht.pbc_menu(7, 3, simple=True)                       # what exists: label, genus, sites, multiplicity
G = ht.HyperbolicGraph(7, 3, 24, kernel="PBC")       # by number of sites
G = ht.HyperbolicGraph(7, 3, "R3.1*", kernel="PBC")  # by menu label
G = ht.HyperbolicPBCGraph(7, 3, 24)                  # the same, without the factory
plot_pbc_graph_3d(G, site_values=v).write_html("klein.html")  # v: one value per site
```

The 3D plots draw the lattice on its surface, a sphere with g handles. They need plotly, an optional dependency:
```
$ pip install hypertiling[plot3d]
```
The notebooks `examples/pbc.ipynb` and `examples/pbc-surface-plots.ipynb` show how to use the periodic lattices. If you use them, please cite Conder's census (see [Citation](#citation)).

## Documentation

Further usage examples and a full API reference are available in our [documentation](https://gitpages.physik.uni-wuerzburg.de/hypertiling/hyperweb/doc/examples/quickstart.html).

## Authors
* Manuel Schrauth  
manuel.schrauth@iis.fraunhofer.de
* Yanick Thurn
* Florian Goth
* Jefferson S. E. Portela
* Dietmar Herdt
* Felix Dusel

This project is developed at:  
[Institute for Theoretical Physics and Astrophysics](https://www.physik.uni-wuerzburg.de/en/tp3/home/)  
[University of Wuerzburg](https://www.uni-wuerzburg.de/en/home/)



## Development

This project uses [Hatch](https://hatch.pypa.io/latest/) to manage environments and [pre-commit](https://pre-commit.com/) to keep the repository history clean.

### 1. Environment Setup
To initialize the development environment and all dependencies:
```bash
pip install hatch
hatch shell
```
**Important:** Upon first run, Hatch automatically installs a **git pre-commit hook**. This hook silently strips execution counts and cell outputs (like plots and heavy binary data) from your `.ipynb` files whenever you `git commit`. This ensures the repository remains lightweight and provides clean, readable code diffs.

### 2. Working with Examples
The notebooks in `examples/` are stored "clean" (without outputs). To populate them with results and plots on your local machine, run:
```bash
hatch run examples
```


### 3. Documentation Build
The documentation includes the rendered notebooks. To build the full Sphinx site locally:
```bash
hatch run doc:build
```
This command executes the notebooks in a temporary environment and generates the HTML at `doc/_build/html/index.html`.




## Citation

If you use _hypertiling_, we encourage you to cite or reference this work as you would any other scientific research. The package is a result of a huge amount of time and effort invested by the authors. Citing us allows us to measure the impact of the research and encourages others to use the library.

Codebase:
> Manuel Schrauth, Yanick Thurn, Florian Goth, Jefferson Portela, Dietmar Herdt and Felix Dusel. (2023). The _hypertiling_ project. Zenodo. https://doi.org/10.5281/zenodo.7559393

Release publication:
> Manuel Schrauth, Yanick Thurn, Florian Goth, Jefferson Portela, Dietmar Herdt and Felix Dusel. (2024). HYPERTILING - a high performance python library for the generation and visualization of hyperbolic lattices project. [SciPost Physics Codebases (2024): 034.](https://www.scipost.org/SciPostPhysCodeb.34)

Further publications:
> Yanick Thurn, Manuel Schrauth, Johanna Erdmenger. Hyperbolic tiling neighborhoods in O(1) time. [arXiv preprint](https://arxiv.org/abs/2508.04765)

Periodic boundary conditions: if you use the periodic lattices (`hypertiling.pbc`), please also cite Conder's census of regular maps, which they are built from:
> Marston Conder and Peter Dobcsányi. Determination of all regular maps of small genus. J. Combin. Theory Ser. B 81, 224–242 (2001). https://doi.org/10.1006/jctb.2000.2008

> Marston Conder. Regular maps and hypermaps of Euler characteristic −1 to −200. J. Combin. Theory Ser. B 99, 455–459 (2009). https://doi.org/10.1016/j.jctb.2008.09.003

> Marston Conder. Regular orientable maps of genus 2 to 301 (2012, corrected 2013). https://www.math.auckland.ac.nz/~conder/RegularOrientableMaps301.txt

## Examples


### Tilings

The core functionality of the package is the generation of regular hyperbolic tilings projected onto the Poincare disk. Tilings in the upper row are centered about a cell, in the lower row about a vertex.


<p align="center">   
 <img src="https://git.physik.uni-wuerzburg.de/hypertiling/hypertiling/-/raw/master/assets/tilings.png" width="700" />   
</p>



### Refinements

The hypertiling package allows to perform triangle refinements, such as shown here

<p align="center">   
 <img src="https://git.physik.uni-wuerzburg.de/hypertiling/hypertiling/-/raw/master/assets/refinments.png" width="700" />   
</p>




## Applications

### Hyperbolic Magnet
Simulation of a Ising-like Boltzmann spin model with anti-ferromagnetic interactions on a hyperbolic (7,3) tiling, quenched at low temperature. The hyperbolic antiferromagnet (left) exhibits geometrical frustration, whereas on a flat lattice (right) an ordered anti-parallel alignment can be observed.
<p align="center">                                                                                                                                                                                                                           
  <img src="https://git.physik.uni-wuerzburg.de/hypertiling/hypertiling/-/raw/master/assets/magnet.png" width="900" />                                                                                                                         
</p>


### Helmholtz Equation
Solution of an electrostatic Helmholtz problem on a refined (3,7) tiling, where boundary values have been fixed to either -1 (red) or +1 (blue). One readily recognizes a field value separation according to geodesic arcs in the Poincare disk representation of the hyperbolic plane.


<p align="center">                                                                                                                                                                                                                           
  <img src="https://git.physik.uni-wuerzburg.de/hypertiling/hypertiling/-/raw/master/assets/helmholtz.png" width="450" />                                                                                                                         
</p>


Further information and examples can be found in our Jupyter notebooks in /examples subfolder. 


## License
Every part of hypertiling is available under the MIT license.
