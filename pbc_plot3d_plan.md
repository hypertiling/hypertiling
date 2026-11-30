# 3D plots of PBC graphs on their genus-g surface: feasibility and plan

Status: milestones 0–7 done (`src/hypertiling/pbc/surface.py`: `flag_mesh`, `refine`, `tree_cotree`,
`homology_class`, `meridians`, `handles`, `cut`, `chain`, `floater`, `net`, `reference_surface`, `default_rows`,
`sphere_part`, `embed` with `Tube` and `SurfaceEmbedding`; `plot_net` and `plot_pbc_graph_3d` in
`src/hypertiling/graphics/pbc3d.py`; the script `examples/pbc_plot3d.py`; tests in `tests/test_pbc_surface.py` and
`tests/test_pbc3d.py`). Milestone 7 found that relaxation alone cannot make high-genus pictures even (§4.6), and that
several rows of holes help some lattices and harm others (§4.5); see the "As built (milestone 7)" notes. Scope: simple
lattices (`pbc_menu(p, q, simple=True)`), genus 1 to about 10.

## 1. What `hypertiling.pbc` already provides

`HyperbolicPBCGraph(p, q, label).lattice` is a `CosetGraph` (`src/hypertiling/pbc/graph.py:68`) with

* `nbrs[c]`: the p neighbours of site c **in cyclic order, all sites in the same sense**;
* `sides[c][k]`: the id of the edge on side k (the one shared with `nbrs[c][k]`), each edge on two sides.

This is a *rotation system*. It fixes not just the graph but a cellular embedding of it in a closed
orientable surface. The faces of that embedding are the vertex cycles of `_vertex_cycles`
(`graph.py:147`), each of length q, and n − np/2 + np/q = 2 − 2g with g = `HyperbolicPBCGraph.map.genus`.
In other words, the drawn graph is the 1-skeleton of the dual of the regular map. The surface and the
embedding are therefore already determined by our output: nothing has to be searched for, and the genus
does not have to be computed.

The simple lattices are exactly the ones with `simple=True` (multiplicity 1). They have no multi-edges and
no loops: loops occur only in one-site lattices, whose multiplicity is p. (In our adjacency matrix a loop
counts 2 on the diagonal, not 1.)

Census (stdlib count over the shipped table): 6,942 simple lattices, but only about 80 of genus ≤ 10:

| genus | simple lattices | sites |
|---|---|---|
| 2 | 1 (R2.1, {3,8}) | 16 |
| 3 | 7 | 8 – 56 |
| 4 – 5 | 16 | 12 – 64 |
| 6 – 10 | 56 | 10 – 168 |
| 11 – 20 | 90 | 14 – 364 |
| 21 – 301 | 6,772 | up to 4,096 |

No simple lattice has a single map vertex. This keeps the mesh of §4.1 free of degenerate triangles.

## 2. Obstructions

| Issue | Verdict |
|---|---|
| **Topology** | **None.** Every closed orientable surface embeds in R³, and the rotation system defines the embedding of the graph on it. |
| **Metric** | Distortion is unavoidable. Intrinsically, every site is the centre of a regular hyperbolic p-gon. A closed surface in R³ always has a point of positive Gaussian curvature (the point farthest from the origin), so no smooth isometric picture exists. Tiles will be stretched, most of all at the handles, where the total curvature −4π(g−1) has to go. The picture shows topology, not geometry. |
| **Symmetry** | Mostly invisible. The lattice has np rotations (168 for the Klein quartic R3.1\*), but a 3D picture can show at most a finite rotation group of R³ (cyclic, dihedral, A4, S4, A5; order ≤ 60). Symmetric renderings of regular maps were research work (van Wijk 2009/2014, Séquin 2010), and some maps resisted. Not attempted here. |
| **Straight edges / flat faces** | Avoid. Sites as points with straight edges and flat faces would be a polyhedral realisation. Some triangulations have none: none of the 59 12-vertex triangulations of genus 6 does (Schewe 2010), and there are genus-5 examples too. For {p,3} lattices our embedding *is* a triangulation. Even where a realisation exists, finding one is a hard nonconvex search. ⇒ Draw curved edges on a smooth surface. |
| **Generic graph layouts** | Useless. Spring or spectral layouts in 3D ignore the rotation system and produce no surface. The low Laplacian eigenspaces of these vertex-transitive graphs are degenerate, so spectral layouts are not even well defined. |
| **Readability** | Real but soft. Up to genus ≈ 10 and a few hundred sites the picture is readable with interactive rotation. Beyond that it is clutter. |
| **Rendering** | mplot3d depth-sorts whole artists, not pixels, so lines on a surface wrongly show through or vanish. Use plotly (WebGL z-buffer) as an optional dependency; keep matplotlib as a static fallback with a translucent surface. |
| **Non-uniqueness** | Any two drawings differ by a homeomorphism of Σ_g (Dehn twists etc.). Different choices of handles give different-looking but equally correct pictures. Make the construction deterministic and prefer short handles. |

## 3. Method

Realise Σ_g as a **sphere with g handles**:

```
CosetGraph ─► flag mesh (closed, genus g) ─► g disjoint meridians γ_i ─cut─► S = sphere with 2g holes
           ─► chain of 2g−1 paths between the holes ─cut─► disk D
D ─Floater─► unit disk ◄─Floater─ D_ref  (the same cut of a fixed reference sphere with 2g round holes)
           ─► 3D: sphere part through D_ref, plus one tube (handle) per γ_i
```

Why this route:

* Every step is plain combinatorics, plus sparse linear algebra (numpy/scipy) for the two disk maps.
* Floater's theorem (positive weights, strictly convex boundary ⇒ bijective) makes the result a
  certified embedding, not a heuristic.
* No canonical polygonal schema is needed (Lazarus et al. 2001), which is the fiddly part of the
  textbook "4g-gon → g-torus" route.

## 4. Steps

### 4.1 Flag mesh (from `nbrs`, `sides`)

* Sides s = c·p + k. `other = _other_sides(sides, p)` and `step = (other//p)*p + (other%p − 1) % p`, as in
  `_vertex_cycles`. Each orbit of `step` is one map vertex. The orbit of s is the corner between sides k and
  k+1 of site c: neighbouring lists run in the same sense, so a shared edge is traversed in opposite
  directions. Call it `corner[s]`.
* Mesh vertices: sites `0..n−1`, edge midpoints `n+e`, map vertices `n+E+v` (E = np/2, V = np/q).
* Two triangles per side, consistently oriented: `(c, corner[c,k−1], n+e)` and `(c, n+e, corner[c,k])`
  with e = `sides[c][k]`. That gives 2np = |G| triangles and χ = n − E + V.
* The triangles are distinct, but the edge (c, v) can be doubled when site c occurs twice around vertex v.
  Refine r times by 1-to-4 subdivision (default r = 2). This also leaves room for the cuts below. Assert
  that the refined mesh is simplicial and a manifold.
* Graph polylines: graph edge e (sites c and d) is the mesh path c → … → mid(e) → … → d, with 2·2^r segments.
* Intrinsic lengths (for weights): every flag triangle is the hyperbolic (π/p, π/2, π/q) triangle, so
  cosh|cm| = cos(π/q)/sin(π/p), cosh|mv| = cos(π/p)/sin(π/q) and cosh|cv| = cot(π/p)·cot(π/q).

### 4.2 Homology (tree–cotree, Eppstein 2003)

* Take a BFS tree T of the mesh and a spanning tree C of the dual graph that uses no edge of T. The leftover
  edges L number exactly 2g (assert).
* For each ℓ_j ∈ L, the dual loop δ_j is ℓ_j* plus its cotree path. Give every edge a bitmask `mask[e]`:
  bit j is set when δ_j crosses e. The Z2 homology class of a closed walk is the XOR of the masks of its
  edges.
* Sanity check: the 2g fundamental cycles have an intersection form of GF(2) rank 2g. Move `gf2_rank` from
  `examples/pbc_demo.py` into the module.
* As built: `mask` is a bool array, `mask[e, j]`, so any genus works. The intersection-form check runs in the
  tests, which count intersections on their own: push one walk off to its left, then count how often the other
  runs along the edges it crosses.

### 4.3 Meridians

For i = 1..g, greedily:

* Search graph H: the mesh minus the graph-polyline edges, minus the sites, minus γ_1..γ_{i−1} and their
  1-rings.
* For a few BFS roots, take the fundamental cycles of the non-tree edges of H. Keep those whose class is
  outside span(γ_1..γ_{i−1}) (GF(2) elimination) and pick the shortest by intrinsic length.

Disjoint simple closed curves with independent Z2 classes do not separate the surface, so the cut gives a
sphere with 2g holes. Sites stay off the handles, and graph edges cross the meridians transversally at
polyline vertices. If no candidate is found (mesh too coarse), refine once more and restart.

As built:

* Shortest-path trees (by intrinsic length) instead of BFS trees. Each tree offers the candidate with the
  shortest loop through its root.
* A candidate must cross every polyline it meets. Touching one from one side is rejected.
* Roots lie off the polylines: a short cycle through a root on a polyline, running parallel to it, touches
  it there. The 1-rings cut off single vertices, which wasted roots, so the roots go into every piece of H
  that has a cycle: 8 in the largest piece, one in each other piece. The first root of each piece comes from
  `seed`, the others by farthest-point sampling. On R2.1–R4.6, the first meridian then equals the result of
  searching from all roots, and the total length is within 2% of it.
* At refine 2, all 80 simple lattices of genus ≤ 10 get their meridians. 29 multigraphs of genus ≤ 10 need
  refine 3, and all succeed there. R3.5 at refine 1 raises `MeshTooCoarseError`.

### 4.4 Cuts → disk

* Duplicate each γ_i into a left and a right copy (A_i, B_i) by splitting the triangle fans at its vertices.
  Assert that S is connected, χ(S) = 2 − 2g, and S has 2g boundary loops.
* Chain: shortest paths in S from A_1 to B_1, B_1 to A_2, …, A_g to B_g. Each path avoids the other holes
  and the earlier paths with their 1-rings, and enters and leaves a hole at distinct vertices. Cut along
  each path to get D. Assert χ(D) = 1 and one boundary loop.
* Record D's boundary as an ordered list of labelled segments (hole arc or chain side), with the arc-length
  fraction of every vertex. Choose the pair order and A vs B greedily, to keep the chain short.

As built (milestone 3). The chain as planned above does not work beyond small genus, so the cut is built
differently:

* **Why the plan failed.** With the meridians of §4.3 fixed first, the shortest loop from A_k to B_k of one handle
  crosses the loops of others (R10.16: 24 of 45 pairs). Greedy paths then have to wind around everything built so
  far, hug it at one vertex distance, and close off room at the vertex level. The plain greedy chain of §4.4 fails
  for 44 of the 80 simple lattices of genus ≤ 10 at refine 2, and still for many at refine 3 (with or without the
  twin and window rules below, soft or hard 1-rings, spine first or interleaved, loops first).
* **Handles** (`handles`). Meridians are found one at a time as in §4.3, each followed at once by its loop: the
  shortest closed curve that crosses it once (from right to left) through one of 12 evenly spaced vertices, in the
  mesh cut along the meridians so far, off the other meridians, the loops and their 1-rings. The next meridian keeps
  off the loops and their 1-rings too. A handle is accepted only if the Z2 classes of the closed walks through the
  free vertices keep rank 2(g − k) after k handles; otherwise the next candidate (another tree's meridian, a longer
  loop) is tried. Without this check, the 1-rings of a handle can pinch off the room of a later one (R10.16: rank
  10 → 7 in one step) and the last meridian has nowhere to go. `meridians` stays as it was (same output).
* **Chain** (`chain`). The paths A_k → B_k are the loops. The paths B_k → A_{k+1} form one *spine*: greedy, nearest
  unvisited meridian, every handle tried as the first, shortest total kept. The spine arrives at A_{k+1} at a vertex x
  and leaves B_{k+1} from the other copy of x, and x lies in the middle third of the meridian counted from the loop's
  crossing. With both, the identification of A_k and B_k is the untwisted one of a planar arch, A(θ) ↔ B(π − θ),
  exactly for the middle handles and nearly for the first and last: §4.7 should then find (almost) no twist. If no
  spine fits, the window and twin rules are dropped, then the 1-rings become a penalty instead of a ban.
* **Disk** (`cut`, `net`). `cut` splits every vertex into one copy per wedge between cut edges; the boundary loops
  are walked from the triangle sides along cut edges. `net` cuts along meridians and chain, checks χ = 1 and one
  boundary loop, and labels the boundary in the order `segment_labels(g)` gives (8g − 4 segments: A_1 whole, path
  sides and the left arcs on the way up to B_g, B_g whole, right sides and arcs back), asserting that order.
* **Floater** (`floater`). Mean-value weights from the intrinsic (hyperbolic) angles and lengths, sparse LU, every
  triangle area checked > 0. For the net the boundary goes onto the unit circle by arc length; §4.6 replaces this
  by the intervals of D_ref. The tests also check that the areas add up to the boundary polygon's (no folds).
* **Refinement.** `net(lattice, refine=2, max_refine=2)` refines once more whenever handles or chain do not fit, up
  to refine 4. Lattices with few large sites (big q, e.g. {6,12}, {4,16}) need it: the full cut graph is about twice
  as long as the meridians alone (genus 10: ~150 in an area of 113).
* **Results** (simple lattices of genus ≤ 10): 76 of 80 get a net, all 38 of genus ≤ 8 among them. Final level:
  refine 2 for 30, refine 3 for 27, refine 4 for 19. Up to genus 8 a net takes under 1 s at refine 2 and up to
  12 s at refine 4. Some genus 9–10 lattices need refine 4 (up to 88k vertices, 10–40 s). 21 of the 76 needed the
  relaxed chain. (Counted by `Chain.level` in milestone 5: 35 relaxed, 24 at level 1 and 11 at level 2. 18 of them
  break the twin rule and twist a handle; the other 17 keep it anyway.) Not fitting at refine 4: R9.17, R10.13, R10.14 ({6,6}-like, few large sites) stop at the same
  number of handles even at refine 5, so the greedy handle order is the limit there, not resolution (next step:
  backtrack over earlier handles). R10.16 fits at refine 5 (78k vertices, 30 s). The slow test
  `test_sweep_nets_up_to_genus_10` keeps these four as known failures.
* `plot_net` lives in `graphics/pbc3d.py` (as `pbc_integration_plan.md` asks), not in `pbc/plot3d.py`.

As built (milestone 7):

* **The chain keeps off the sites.** The meridians never pass a site, but the loops and the spine did: R3.1 had 5 of
  its 56 sites on the chain, R4.2 8 of 30, R5.1 23 of 64, R7.1\* 30 of 72 (26 of them on the loops). A site on the
  chain is a vertex of D's boundary, which §4.6 pins to the chain on the sphere, so these sites sat on the short arcs
  between A_k and B_k and no relaxation could move them ("five sites at the mouth of one tube", §4.8). Now every path
  of `_CutGraph` pays a toll of 0.5 (`_SITE_TOLL`) for every site it passes, on top of its length. That takes every
  site off the chain of all the lattices above, for about 3% more length (R7.1\* loops 53.3 → 54.8); a toll of 3 gives
  the same chains. `handles` and `chain` take `avoid_sites=True`.
* Longer loops leave less room. R9.5 then finds only 7 of its 9 handles at every refinement, so `net` (via
  `_handles_and_chain`) tries all refinements with the toll first and then all again without it: R9.5 gets its old
  kind of net (15 sites on the chain, 42 s). R4.1 needs no relaxed chain any more; R5.1 (level 1, twist 2.69) is the
  fast test of one now.
* **Sweep** (`test_sweep_nets_up_to_genus_10`, all of milestone 7 at its defaults: one row, relax 16, flare 0.3): 78 of
  the 80 simple lattices of genus ≤ 10 get a net, a sphere part and an embedding that pass `_net_problems`,
  `_sphere_problems` and `_embedding_problems`. R10.13 and R10.16, too coarse until now even at refine 5, fit: the
  handles found with loops that keep off the sites leave room for the last ones. R9.17 and R10.14 still do not
  (`NETS_TOO_COARSE`). 22 minutes in one process (15 before: the relaxation, and R9.5 searching twice), peak about
  715 MB (R10.1\*: net 57 s, relaxed sphere part 14 s, embedding 7 s).

### 4.5 Reference surface (depends only on g; cache it)

* Unit sphere with 2g round holes of angular radius ρ on the equator, A_i next to B_i. The chain runs
  along the equator from A_1 to B_g.
* Handle i is a tube arching outward from A_i to B_i.
* Mesh of the holed sphere: sample points densely on the chain and the hole circles, with Fibonacci points
  elsewhere at a margin. `scipy.spatial.ConvexHull` of these points is the spherical Delaunay triangulation.
  Drop the triangles inside the holes and cut along the chain to get D_ref, with the same segment labels
  as D.
* Up to g ≈ 8 the holes fit on the equator comfortably; beyond that, use several rows (milestone 7).
* Shape: each arch lies in the equatorial plane, so every handle's opening faces up (along z). The
  surface looks like a ball with a ring of g ear-loops around its waist. All sites sit on the ball, and
  only edges that cross a meridian run over a handle. Any injective reshaping keeps the drawing valid:
  flattening z, wider or shorter handles, and so on. Squashed far enough, it becomes a pancake with g
  holes in a ring. A row-of-tori "pretzel" would need a different reference surface (§4.5 only).

As built (milestone 4):

* `reference_surface(genus, *, radius, longitudes, spacing, samples)` returns a `ReferenceSurface`. Default layout:
  pair k centred at longitude 2π(k + ½)/g − π, A_k and B_k at ∓δ around it with δ = min(π/(2g), ½), and holes of
  radius δ/2 (ρ = 0.25 up to g = 3, about 0.08 at g = 10). The uncut part of the equator, from B_g to A_1, is at the
  back (longitude π). `longitudes` and `radius` give any other layout with disjoint holes on the equator.
* Points: samples on the circles and along the chain, the 2g hole centres (for the cap fans), and Fibonacci points
  elsewhere, in levels of doubling spacing (s, 2s, … up to 0.08) further from the cuts. Every hole and every path
  keeps a margin clear, 0.7 × max(s, its widest gap between samples). Then the cap through a hole centre and two
  neighbouring circle samples, and the smallest cap through two neighbouring chain samples, are empty, so the hull keeps
  the circles and the chain as edges (asserted). `_cut` (from milestone 3) cuts the hull along circles and chain, and
  the fans go.
* Orientation: with the chain running east, the left side of a path is its northern side, and the boundary goes
  clockwise around every hole as seen from outside. Then the boundary, with the disk on its left, runs in the order of
  `segment_labels(g)`, as in the net. So the net's orientation becomes the outward one, and nothing needs mirroring
  (the last bullet of §4.6 is moot).
* Angles on a hole: counterclockwise from the east as seen from outside; path h leaves hole h at 0, path h − 1
  arrives at π.
* Size: about 2.5k points for g = 1, 9k for g = 10 (0.6 s). Up to g = 10 the single row of holes works.

As built (milestone 7):

* **Holes anywhere.** `ReferenceSurface` now stores `centers`, `east`, `north` (per hole, east × north = centre) and
  `paths` (the control points of every path) instead of the longitudes (`longitudes` is a property). The two holes of
  a pair lie on a great circle running east through both and share its pole as north, so the twist-free gluing
  A(θ) ↔ B(π − θ) of §4.6 holds for every pair. Every path leaves its hole straight away from the centre and enters the
  next straight towards it, as the projection of a cubic Bézier curve with its inner control points a third of the
  chord along these directions (`_path_controls`). Where the four control points lie in a plane through the centre, the
  path is a great-circle arc and is followed exactly (slerp; the loops always, and every path on the equator, which so
  gives the old points to rounding); otherwise it is measured along 4096 pieces (`_along`). `_clearance` measures the
  distance to a path analytically for arcs and by a KD-tree on its samples otherwise, only near the path and up to 0.5
  (a query of every point took 6 s for g = 10). `_layout_problem` rejects paths that bend more than 30° between 64
  samples or whose Bézier curve comes within ½ of the centre (they swing round the sphere and the hull loses them), that
  run within half a radius of another hole, or that come within a radius of another path.
* **Rows.** `reference_surface(..., rows=n)`: the pairs are spaced evenly along a spiral that winds n times eastwards
  around the sphere, from latitude (π/2)(1 − 1/n) down to its negative, with as much between B_k and A_(k+1) as between
  the centres of A_k and B_k (at most 1, as on the equator). n = 1 is the old layout exactly. In several rows the holes
  get a third of the half spacing as radius, not a half: the tubes stand out of the sphere in all directions (half
  made R7.1\* a tangle of thick tubes). g = 10 in two rows has holes of radius 0.14 against 0.08 in one; 1.1 s.
* **Why rows looked necessary.** Every point of these hyperbolic surfaces lies within about 1 of the cut (meridians and
  chain): the largest distance R is 0.86 for R2.1, 0.95–1.2 for g = 3–10, and the median site is 0.1–0.35 away. At an
  even scale λ = (area of the sphere / area of the surface)^½ = (g − 1)^−½, that is λR ≈ 49° at g = 2, 33° at g = 4 and
  22° at g = 7–10, while one row on the equator leaves the poles 90° from the cut. The boundary of D is also 2–7 times
  longer than that of D_ref at the scale λ (R4.2: λL = 63 against about 20). So one row forces tiles far from the cut
  into long strips (§4.6).
* **Measured, rows do not help in general.** The spread of tile areas, of edge lengths and the distances between
  neighbouring sites (§4.6), one row against two: at g = 4–8, two rows helped R6.1 (tile spread 5.2 → 4.1) and R7.1\*
  (5.6 → 3.4, neighbour distances at 5% 0.17 → 0.31) and harmed R4.6, R5.3 and R8.1 (20 → 50). Over all 37 lattices of
  genus 9 and 10 that get a net, two rows did better in 17 (tile areas), 13 (edge lengths) and 20 (neighbour distances),
  with median ratios 1.05, 1.11 and 1.09: a coin flip (R9.2: tile spread 11.6 → 5.9; three rows were worse than both).
  The tubes of several rows also stand in front of the sphere from most views. So `default_rows(g)` is 1 up to g = 10
  and 2 beyond (unchecked there); `rows` is an option of `reference_surface`, `sphere_part`, `embed` and the script.

### 4.6 Disk maps and composition

* Give each boundary segment the same interval of the unit circle for D and D_ref (proportional to the
  lengths in D_ref). Place boundary vertices by arc-length fraction. Both sides of a chain path then
  land on the same 3D point.
* Solve the Floater system (`scipy.sparse.linalg.spsolve`) with positive mean-value weights: from intrinsic
  lengths for D and from 3D geometry for D_ref. Certificate: every triangle area in the disk is > 0, for
  both disks.
* Composition: build `matplotlib.tri.TrapezoidMapTriFinder` on D_ref's disk triangulation. Interpolate 3D
  positions barycentrically and normalise onto the sphere. Hole arcs map to exact circle angles.
* If D comes out mirrored relative to D_ref, reflect one of the two disks. This is harmless: Conder's maps
  are reflexible, so the mirror image is the same lattice.

As built (milestone 4):

* `sphere_part(net)` returns a `SpherePart`: per vertex of the net, `xy` (the second Floater map of D, on the
  intervals of D_ref), `xyz` on the unit sphere, and for the vertices on a hole circle `hole` (numbered along the chain)
  and `angle`; plus the net and the reference surface.
* **D_ref depends on D after all** (no "depends only on g; cache it"): the boundary of D_ref has a vertex exactly where
  D has one. Two reasons. First, with extra samples in between, a boundary edge of D would map through the inside of
  D_ref: the two sides of a chain edge would come apart between their ends, and slivers would open along the holes.
  Second, the polygons of D and D_ref in the unit disk are then the same, so every inner point of D lies inside D_ref's
  polygon. The exception: gaps wider than π/4 on a circle (0.25 along a path) get evenly spaced extra samples, without
  which the cap fan degenerates. 31 of the 76 nets get some: a meridian arc of a few edges can get a whole half circle,
  most of all where a relaxed chain meets a meridian next to the loop. An edge of D across such a gap runs through the
  inside of D_ref, a little away from the hole; it is a meridian edge, never a lattice edge.
* A_1 and B_g, which the boundary goes around whole, are split at the copy of the vertex where the chain leaves B_1
  (reaches A_g); it goes to the angle π on A_1 (0 on B_g). With that, every vertex of a meridian lies at the angle a on
  A_k and π − a on B_k, for every handle and exactly (1e-15), whenever the chain keeps the twin rule. Handles of relaxed
  chains twist.
* Point location: matplotlib's `TrapezoidMapTriFinder` (matplotlib is a core dependency, imported lazily). It misses
  points on the boundary. These, and any point not inside the triangle it returns, walk there from a triangle at the
  nearest vertex, across edges with a negative barycentric coordinate (stochastic visibility walk), and stop at the
  boundary if they would leave the disk. Guessing the triangle from the nearest centroids is not enough: along crowded
  parts of the chain the triangles of D_ref are long and thin (R10.1 put an edge of a site on the wrong side that
  way). The vertices of D's boundary are not located but placed analytically.
* Certificates: both Floater maps positive, and D_ref's triangles face outwards and cover the sphere outside the
  holes once, so the composite map is one to one and keeps the orientation. The tests check from the geometry alone:
  D's boundary is part of D_ref's, vertex for vertex and in order, and points on the sides they share go onto the
  boundary (the equator, or the great circle through two vertices of a hole); no vertex of D lies inside the polygon of
  a hole; the copies of a vertex off the meridians coincide; the meridian vertices sit at their angles on their
  circles; around every site the edges leave in the order of `nbrs[c]`, counterclockwise from outside (directions a
  step of 1e-6 along each edge in the disk). D's flat triangles are not checked (next bullet).
* Finding: **flat triangles fold.** Drawn as flat triangles between their mapped corners, 2–13% of D's triangles fold
  (R2.1: 32 of 1536, R3.1\*: 139 of 5376, R4.2: 467 of 3840). Many of D's triangles are thin in the unit disk (aspect
  up to ~700) and straddle kinks of the piecewise-linear map of D_ref. Subdividing them in the disk does not help, and
  neither does a finer D_ref. The pointwise map is fine, so draw lattice edges as densified curves (§4.8) and the
  surface from D_ref's own mesh coloured by site, not from D's flat triangles. Relaxation (milestone 7) should remove
  most folds.
* Finding: **uneven spacing is strong for g ≥ 3.** For R3.1\*, lattice edges are stretched by factors from 0.3 to 2.4
  (5% to 95%), and edges bunch along the equator next to the holes. In D the loops are as long as the meridians
  (4.3 each); on D_ref a loop arc is a third as long as the circle of a hole (0.5 against 1.55). Other intervals leave
  the spread as it is and fold more: with D's own lengths 15–70% more (R4.2, R2.1), with the geometric mean of the two
  in between. A reference layout matched to D's lengths is mixed (folds of R3.1\* 139 → 55, of R2.1 32 → 44). Most of
  the distortion comes from putting a hyperbolic surface onto a sphere, not from the boundary. → milestone 7.
  The worst case is R10.3: one of its loops is 28 long (its meridians about 6), so on each side it takes 6.1% of D's
  boundary but 1.0% of D_ref's. Lattice edges are then stretched by 0.014 to 5 (5% to 95%), and single triangles of D
  span up to 160° of the sphere, whatever the intervals. Shorter loops (milestone 3's search) would help here.
* Sweep: every one of the 76 simple lattices of genus ≤ 10 that gets a net gets a sphere part that passes all the
  checks above, in at most 1.6 s (R10.1, 88k vertices in the net); the net dominates. The slow test
  `test_sweep_nets_up_to_genus_10` now checks the sphere parts too, but it fails already at fc8e87c (milestone 3):
  `_net_problems` asserts that the spine leaves B_k from the twin of its arrival at A_k, and the relaxed chains of 18
  lattices do not (`chain` drops that rule on purpose). Decided in milestone 5: `Chain.level` records the relaxation (0
  strict, 1 without the window and twin rules, 2 with the 1-ring penalty), and the twin rule is asserted only for
  strict chains. The rule is about quality, not correctness. Twisted handles are drawn correctly (§4.7), but on strict
  chains the assertion still guards against regressions. Strict chains are also checked to leave every tube with a
  twist of exactly 0. R4.1 is a fast test of a relaxed chain (level 1, a handle twisted by 2.47). Checked one
  lattice at a time on all 76: the 41 strict chains have no twist, and the 35 relaxed ones pass every check of
  `_net_problems`, `_sphere_problems` and `_embedding_problems`.

As built (milestone 7):

* **Measuring evenness.** The flat triangles between the mapped corners of D are no measure (§4.6 "flat triangles
  fold"): for R4.2 they add up to 27.7, 2.2 times the area of the sphere. The true tile areas come from points spread
  over D_ref's triangles, located in D's disk map (`_tile_areas` in the tests); lattice edges are measured through
  `_to_sphere` at 8 points per step. Reported below: the ratio of the 95th to the 5th percentile of the tile areas (all
  tiles of a regular lattice have the same intrinsic area), of the edge lengths, and the distance from every site to its
  nearest neighbour (5th percentile over the median).
* **Relaxation** (`sphere_part(..., relax=16)`, `_relax`): iteratively reweighted Floater maps. Floater's theorem holds
  for any positive weights, so every step is a certified bijection; `floater(..., scale)` multiplies the weight of
  every edge u → v by `scale[v]`. The area that a triangle of D covers on the sphere is its area in the disk times the
  ratio (area in space / area in the disk) of the triangle of D_ref under its centroid. Around every vertex, the
  triangles cover too much or too little against their intrinsic area (scaled to the sphere); the scale of the vertex
  is multiplied by the square root of that ratio, so a crowded vertex pulls its neighbours less, and the map is made
  again. Of the maps, the one with the narrowest spread of the ratios (5% to 95%) is kept; a fold by rounding stops the
  steps ("flip check"). Area-based per-vertex scales (as in Yoshizawa et al. 2004) converged better than per-edge length
  ratios, and an exponent of 1 better than ½. An approach on the sphere itself (moving D's vertices, flip-checked) was
  not taken: D's flat triangles fold from the start (§4.6), and the composition through D_ref keeps the curves exact.
* **Results** (tile spread, edge spread, nearest-neighbour 5%; plain → relaxed, chain off the sites): R2.1 5.9 → 1.4,
  2.4 → 4.6, 0.67 → 0.81; R3.1\* 5.6 → 2.2, 7.9 → 5.9, 0.25 → 0.37; R4.2 14.5 → 4.5, 16.3 → 11.7, 0.24 → 0.31; R7.1\*
  17.4 → 5.6, 37.5 → 25.3, 0.12 → 0.17; R5.1 16.1 → 4.9. More steps help little (R4.2 at 32: 3.2). The tiles move off
  the crowded equator onto the empty caps. The edge lengths stay uneven: the boundary of D_ref is 2–7 times too short
  (§4.5), so near the cut the tiles stay squeezed along it, and evening their areas stretches them across it; tiles far
  from the cut become long strips over the poles. That is the limit of a sphere with the cut on its equator, not of the
  relaxation. Cost: 16 sparse solves, R3.1\* 0.1 → 0.5 s, R10.1\* (88k vertices) 2 → 14 s, next to a net of 57 s.

### 4.7 Handles

* Each γ_i has become the cap circles A_i and B_i, with angles θ_A(x) and θ_B(x) for every vertex x on γ_i.
  Put γ_i back as an annulus: a tube T_i(t, θ) with a circular cross-section, swept along an outward arch
  with a rotation-minimising frame, matching the cap circles at t = 0 and t = 1.
* A graph polyline through x runs along the tube on θ(t) = (1−t)·θ_A(x) + t·θ̃_B(x). Here θ̃_B is the lift of
  the circle map θ_A ↦ θ_B with the least total twist. Assert that this map is orientation-preserving; the
  interpolation is then injective at every t, so curves on a tube never cross.

As built (milestone 5):

* `embed(lattice, *, refine, max_refine, roots, seed, radius, longitudes, spacing, height, samples=4, rings=32,
  around=48)` returns a `SurfaceEmbedding` (§5). It takes a lattice, a mesh, a net or a sphere part.
* **Tube** (`Tube`). The axis is a cubic Hermite curve in the equatorial plane, from the centre cos ρ·c_A of the circle of
  A_k with the tangent L·c_A to the centre of B_k with the tangent −L·c_B (c = the centre of the hole on the sphere). It
  leaves and enters the sphere radially and stays between the longitudes of A_k and B_k, so the tubes of different
  handles keep to their own sectors. L puts the middle of the axis at the height H above the sphere; by default H =
  max(3r, 0.6 × the distance between the centres of the holes). The cross-section is a circle of radius r = sin ρ, that
  of the holes. The frame is the in-plane normal towards the inside of the arch plus z. For a planar curve that frame
  is exactly rotation-minimising, so no frame correction is needed. At s = 0 it gives the circle of A_k with φ its
  angle, and at s = 1 the circle of B_k at π − φ. The rings are evenly spaced by arc length.
* **Twist** (`_least_twist`). For every meridian vertex: the angle a on A_k and π − b on B_k. The code checks that these
  keep their cyclic order (orientation-preserving, else an internal error) and lifts b with the least Σ|twist|. On the
  tube the vertex runs along φ = a + s·twist. As §4.6 predicted, every strict chain gives a twist of exactly 0. Relaxed
  chains twist by up to about half a turn (R9.5\*: 3.09).
* **Fit checks** (ValueError, for a custom `height`, `radius` or `longitudes`): r·κ ≤ 0.9 along the axis, points
  of the axis more than πr apart along it are more than 2r apart in space, the inner rings stay out of the sphere, and
  the longitude sectors of the tubes are disjoint. The defaults pass for every genus up to 10.
* **Curves on the sphere are exact.** First finding: uniformly densified curves (4 points per mesh edge) crossed and
  flipped the order of the edges at sites (R4.2: 2 crossings, 2 sites), with pieces up to 0.25 long where the map
  stretches. The sphere part is linear on every triangle of D_ref, followed by the radial projection. So the image of a
  straight step in D's disk map is a chain of great-circle arcs, with corners where the step crosses edges of D_ref.
  `_segment_images` finds these corners: it locates samples, bisects until consecutive samples lie in the same or
  neighbouring triangles, and adds the crossing of the common edge. With the corners, the curves are the exact images
  of the polylines. They cannot cross (the map is one to one), and the first piece at a site leaves in the exact
  direction. Second finding: an end of a step is often a corner of D_ref (sites on the chain, meridian vertices). A
  probe at t = 1e-9 from the end, as close as `_locate`'s tolerance, landed in the wrong triangle at that corner, and an
  edge then left its site on the wrong side (R6.1, R6.6, R7.1, R8.2, R9.14). Instead, the code bisects towards each end
  until the triangle of the nearest sample contains the end. Third finding: a step that runs through a corner of D_ref
  (to rounding) had its crossing rejected a hair beyond the edge's end, and the bisection piled a dozen points within
  1e-10 onto the corner (R4.2, R9.16: pieces of length 0). Now a crossing within 1e-9 of an edge's end counts as one
  at that end. Only the evenly spaced samples, the crossings and one point per corner passed through are drawn (the
  bisection samples only locate), and points closer than 1e-12 along the step to the previous one or to an end are
  dropped. "Exact" holds up to about 1e-10: `_locate` accepts points up to 1e-9 (barycentric) outside a triangle and
  clamps them. Near a corner, the triangles around it then give points within about 1e-12 of each other in no clear
  order (R10.5: five pieces totalling 3.5e-12). So a curve drops every point closer than 1e-9 to the one before.
  Sites, hole points and tube points always stay. Genuine corners a few 1e-9 apart (R10.2\*) are kept.
* **Surface.** D_ref's triangles with the chain closed (indexed by point, not by disk vertex). Each triangle gets the
  site of D's triangle under its centroid, located in D's disk map. Each tube adds a grid of rings × angles. The angles
  are D_ref's angles on A_k, π − its angles on B_k, and `around` evenly spaced ones. The end rings are moved onto
  D_ref's polygon on the hole (along rays from the centre), so the tubes close the holes without slivers. A tube cell
  takes the tile of the triangle beside the piece of meridian it lies on (following the twist): on A_k's side for
  s < ½ and on B_k's side beyond. `meridians` are the meridians as closed curves around the middle rings.
* **Tests** (`_embedding_problems`). Tubes: the ends are the hole circles, the frame, the meridian at its angles and in
  its order at every ring, the least twist, outside the sphere, no ring within 0.95r of the axis two rings away, tubes
  apart. Curves: each runs between its sites and leaves the sphere once per meridian crossing, along the tube line of
  its crossing vertex. On the sphere the curves stay out of D_ref's hole polygons, and no two pieces cross. Surface:
  every triangle faces outwards, and the tubes end on the rims. The test helpers are checked to notice a mirrored
  drawing and a rerouted curve.
* **The crossing test needs care** (`_crossings_on_the_sphere`, `_arcs_cross`). Candidate pairs are pieces whose
  midpoints are at most half of one length plus half of the other apart. In a first version, every piece searched
  within the longest piece's length. That gave 4.4 GB for R9.2 and 5.2 GB for R10.1\* (median piece 0.0025, longest
  0.073), enough to crash the editor. Now pieces are grouped into length classes within a factor of 2, and each piece
  searches each class within its own half length plus the class's longest half, a chunk at a time. R9.2 then peaks at
  350 MB, the same as `embed` itself. The sides of a great circle need a precise normal: p × q of two unit vectors
  4e-9 apart keeps only about 7 digits. That flagged a false crossing between pieces 397 and 399 of one curve of R10.2\*,
  with two pieces of 7e-9 and 4e-9 in between. p × (q − p) keeps full precision, because q − p is exact for nearby
  floats.
* **Sweep** (all simple lattices of genus ≤ 10 that get a net): all 76 pass `_embedding_problems`; the 4 of
  `NETS_TOO_COARSE` get no net. The first 58, up to R9.2\*, were checked before the last two fixes (the corner
  clusters and points closer than 1e-9) and with the first crossing test. The other 18, R9.2 and genus 10, were
  checked with the final code, one lattice per process. `embed` takes 0.5–3 s (3 s for R10.1\*, 83k vertices). The net
  dominates, up to 40 s at refine 4. A whole run, from net to checks, peaks at 510 MB (R10.1\*). Relaxed chains twist
  their handles by up to 3.12 (R10.3).
* Not yet (milestone 7): a tube meets the sphere along a crease (a flare that leaves the sphere tangentially would hide
  it). The curves are lifted off the surface for rendering since milestone 6 (§4.8).

As built (milestone 7):

* **Flare** (`embed(..., flare=0.3)`, `_flare`). The tube narrows from the radius of its holes, sin ρ, to r = (1 −
  flare) sin ρ along its arch. Between them, its profile (distance from the axis against height along the axis of the
  hole) is the arc of the circle that touches the sphere at the rim from outside and the cylinder of radius r: radius
  f = (sin ρ − r)/(1 − sin ρ), centre at the distance f along the sphere's normal at the rim, turning by π/2 − ρ. So the
  surface leaves the sphere tangentially (C¹, no crease), and the fillet lies outside the sphere (two circles touching
  from outside). The axis rises straight out of the hole along the flare and then follows the Hermite arch of §4.7 from
  (1 + f) cos ρ · c_A; every flare gets max(2, rings // 4) rings, evenly in angle. The flare is part of the tube, a
  surface of revolution around its straight axis, so the curves along the tube, the twist, the rims and the tiles stay
  as they were. `flare=0` gives the old tubes.
* `Tube` gains `radii`, `tangent` and `slope` per ring and `up` (the pole of its pair's great circle); `s` is now the
  fraction of the length along the profiles of the flares and the arch (evenly spaced on each). `Tube.normals` are the
  true normals, (across − slope · tangent)/(1 + slope²)^½, tilted on the flares and equal to the sphere's at the rims,
  where the curves' normals (the bisector of §4.8) then coincide with both. `Tube.across` is the old unit vector
  from the axis.
* Tubes of different pairs are checked by their axes (`_tubes_problem`): a tube is the boundary of the points within
  its radius of its axis, so two tubes miss each other where their axes keep further apart than the sum of their radii.
  This replaces the longitude sectors, which only hold on the equator.
* Tests (`_tube_problems`): the radius is that of the holes at both ends and least, evenly spaced, along the arch; the
  normals are perpendicular to the steps around every ring exactly and to the chords between rings to O(h²); a flared
  tube's normals at the rims are the sphere's.

### 4.8 Rendering

* Surface: plotly `Mesh3d`, made of the mapped mesh on the sphere part and T_i on the tubes. Optionally
  colour it by site, since every refined flag triangle knows its site, which shows the p-gon tiles. On a
  tube, colour t < ½ by the A-side tile and t > ½ by the B-side tile.
* Graph: `Scatter3d` lines for the edges (densified in the disk, projected onto the analytic surface and
  lifted by ε along the normal) and markers for the sites, coloured by a user array such as an eigenvector
  or a spin configuration. `fig.write_html(...)` gives an interactive file.
* matplotlib fallback: `Poly3DCollection` and `Line3DCollection` for static images.
* By-product: `plot_net` draws D in the unit disk with colour-coded boundary segments, a 2D net of the
  cut-open surface.

As built (milestone 6):

* `plot_pbc_graph_3d(emb, *, site_values=None, tiles=True, meridians=False, backend="plotly", cmap=None, title=None,
  view=(35, -60), ax=None)` returns a plotly `Figure` or a matplotlib 3D axes. `emb` may also be a lattice, which is
  embedded with the defaults. `view` is (elevation, azimuth) as in matplotlib's `view_init`, for both backends.
* **Lifting.** `SurfaceEmbedding.normals` gives the outward unit normal at every point of every curve: the point itself
  on the sphere, `Tube.normals` (new; `Tube.points` = axis + radius × normals) on a tube, and on the rim of a hole,
  where the surface has an edge, the unit bisector of the two. Curves are drawn 0.004 above the surface. That is well
  above the sag of the longest piece (0.073 long, 7e-4) and of the flat triangles below the sphere (about 1e-3), and
  under 5% of the thinnest tube (0.08 at g = 10). Sites are drawn 0.012 above it: plotly draws a marker as a disk at
  the depth of its centre, and at 0.004 the slope of the sphere cut off its lower half.
* **Sharp tiles** (`embed(..., tile_splits=3)`, `_sharp_tiles`). In the first pictures the tiles were jagged at the
  size of D_ref's triangles, because each triangle takes the tile at its centroid (5.5% of the area of R3.1\* was in
  the wrong tile). Now a triangle that the edge of a tile crosses is split in four, again and again. A triangle counts
  as crossed if the sites at the centroids of its four children and at three points near its corners differ, or, before
  the first split, if a neighbour has another site. The splits are flat: the midpoints of the chords in space are the
  images of the midpoints in the disk (the map is linear on each triangle of D_ref), so a split triangle meets an
  unsplit neighbour without a crack. The area in the wrong tile halves with every split: R3.1\* 5.5 → 2.7 → 1.4 →
  0.7%, R4.2 9.2 → 1.2% and R2.1 4.9 → 0.6% at 3. Without the samples near the corners it stalled at 0.7% (corner cuts
  were missed). Cost at 3 splits: R2.1 12k → 35k triangles, R3.1\* 23k → 55k, R4.2 28k → 91k, and +0.1–0.3 s.
  `tile_splits=0` gives the old surface. At high genus many small tiles crowd next to the holes, and splitting every
  crossed triangle there multiplied the sphere's triangles about twentyfold (R9.2: 18k → 334k; up to 674k triangles in
  all for R10.5, 782 MB for R10.1). Triangles whose longest side is at most 0.01 (2–3 pixels at the default framing)
  are no longer split. That changes nothing for R2.1–R4.2, whose reference triangles are all larger, but halves the
  totals at genus 9–10 (R9.2 420k → 272k, R10.5 674k → 327k). R9.2 then has 3% of its area in the wrong tile, against
  2.3% without the limit and 13.5% without splits.
* **plotly.** `Mesh3d` with smooth shading and a soft light from above. The tiles use a stepped intensity scale over
  six grays, one int8 per triangle instead of a colour string. Site values are a cell intensity. All edges form one
  `Scatter3d` with NaN gaps and hover text "edge e: sites c and d", the sites are markers with hover text, and the
  meridians are rings in `HANDLE_COLORS`, listed in the legend. The camera is perspective, at 1.3 × the view direction,
  with the aspect ratio set to the extents (largest side 1). With `aspectmode="data"` plotly scales the box differently
  for every shape, so a fixed eye distance clipped R2.1 and left R3.1\* small. Orthographic plotly ignores the eye
  distance for zoom and shades darker. Vertices are float32 and triangles int32: the R4.2 page holds 3 MB of data,
  plus 4.8 MB of plotly.js when it is inlined (`include_plotlyjs=True`, works offline).
* **Colours.** The tile grays have wider steps than `plot_net`'s, because the shading mutes them. Site values of both
  signs (eigenvectors, spins) get `DIVERGING`: blue below 0, red above, gray at 0, symmetric range, the two arms matched
  in OKLab lightness (0.82, 0.73, 0.59, 0.47, 0.37). Values of one sign get `SEQUENTIAL` blue, light to dark. `cmap`
  (any matplotlib colormap) replaces both.
* **matplotlib.** One `Poly3DCollection` for the whole surface, shaded by a light above and left of the eye. Its own
  depth sort is enough for one closed surface. But mplot3d sorts artists, not pixels, so lines and sites would show
  through the surface. `_visible` is an orthographic z-buffer instead: triangles are binned into a 256 × 256 grid by
  their bounding boxes, every point is tested against the triangles of its cell, and pieces and sites that the surface
  hides are left out. Orthographic projection, zoom 1.2. R4.2 (92k triangles) takes about 1 s.
* **Example** `examples/pbc_plot3d.py p q [label] [--out x.html | x.png] [--eigenvector K] [--meridians] [--no-tiles]
  [--view ELEV AZIM] [--net PATH] [--refine N] [--max-refine N] [--seed N]`. Without a label it prints the simple menu.
  `.html` gives plotly, any other suffix matplotlib. `--eigenvector K` colours the sites by the K-th eigenvector of
  `operators.degree − operators.adjacency`.
* **First pictures** (R2.1, R3.1\*, R4.2; with an eigenvector and the meridians too). They are correct and readable, and
  the spacing is as §4.6 predicted: large tiles on top of the sphere, edges crowded along the equator and fanning into
  the tubes (R4.2: five sites at the mouth of one tube). The crease where a tube meets the sphere shows as a sharp
  line, which is acceptable. At genus 7 (R7.1\*, 72 sites, 3.6 s at max_refine 4) the crowding dominates: most sites
  sit along the equator and by the tubes, and dozens of edges run side by side across the sphere into one tube. The
  picture is still correct but hard to read. So relaxation (milestone 7) comes first, before anything else makes
  pictures beyond genus 4 or so useful.
* **Sweep** (every simple lattice of genus ≤ 10, one per process, with the default parameters): all 76 that get a net
  pass `_net_problems`, `_sphere_problems` and `_embedding_problems`, including the new checks of the normals and of the
  split surface. The 4 of `NETS_TOO_COARSE` still get no net. With the size limit on splits, the largest surface has
  367k triangles (R10.1\*), and a whole run peaks at 675 MB.
* **Looking at plotly output without kaleido.** Headless Firefox's `--screenshot` captures no WebGL canvas. Instead,
  drive Firefox with selenium and the snap's geckodriver (`/snap/bin/geckodriver`), call `Plotly.toImage` in the page,
  and decode the data URL. The snap only reads files under `~/snap/firefox/common`.
* **Tests** (`tests/test_pbc3d.py`; `test_plot_net` moved there): the traces and collections, the lifted points, the
  hover data, neighbouring tiles in different shades, the value scales, the hidden-line test on a sphere and on one
  triangle, the errors (also a missing plotly), and the example script end to end. `_embedding_problems` now also
  checks the normals against the geometry (on a tube: the point minus the axis, over the radius), and that the sphere
  part of the surface starts with the points of the reference surface and has its area. `test_sharp_tiles` checks that
  the pieces lie in their parent triangles and fill them, and that the area in the wrong tile falls with the splits.

As built (milestone 7):

* **Colour options.** `plot_pbc_graph_3d(emb, *, site_values=None, site_colors=None, edge_values=None, edge_colors=None,
  tiles=True, meridians=False, backend="plotly", cmap=None, vmin=None, vmax=None, title=None, view=(35, -60), ax=None)`.
  `edge_values` colour the edges on a scale with a colour bar of their own (beside that of the sites), for bond data;
  `site_colors` and `edge_colors` take one matplotlib colour or one per site or edge, for categorical data (sublattices,
  a colouring), and shade the tiles with the site colours; `vmin`, `vmax` fix the range of the scale for both, so
  pictures can be compared (a range around 0 is made symmetric for the default diverging scale; with `cmap` it is used
  as given). Values and colours of one kind exclude each other. All checks happen in `_style`, before drawing.
* Edge values of one sign take `EDGE_SEQUENTIAL`, a green one-hue ramp (OKLCH steps of the categorical green, lightness
  0.74 → 0.37, validated as an ordinal ramp: light end 2.2:1 against white). In the first picture the edges took the
  sites' sequential blue and vanished on blue tiles; green is in neither site scale, and its light end keeps thin lines
  with small values visible. Edge values of both signs take `DIVERGING`, as sites do.
* plotly takes no list of colours for lines or cells, so categorical colours go in as an index on a stepped colour scale
  (`_categories`, as the tile shades already did; int16). Edge values are a colour array along the joined line; the
  hover text then shows the value. matplotlib colours every visible piece of an edge by its edge.
* Script: `--edge-energy` (with `--eigenvector K`) colours every edge by (v_c − v_d)², its share of the eigenvalue
  (they add up to it); `--colouring` colours the sites by a greedy proper colouring; `--rows`, `--relax` and `--flare`
  pass on to `embed`.
* Titles name the lattice and the map as hypertiling does (`describe` in the script): "{7,3} lattice R3.1\*: 24 sites
  (7-gons, 3 at every vertex) on a surface of genus 3", then 'HyperbolicPBCGraph(7, 3, "R3.1\*"): the dual of the
  regular map R3.1 {3,7} in Conder's census' (Conder lists every map once, with p ≤ q; a listed map reads "the regular
  map R2.1 {3,8} in Conder's census", self-dual ones say so), then what the colours show. The net gets the same lines.
  `plot_pbc_graph_3d` takes titles of several lines (`"\n"`); plotly sets the lines after the first smaller and makes
  room for them. The script prints `repr(g)`.

## 5. Code layout and API

* `src/hypertiling/pbc/surface.py` (numpy/scipy, plus matplotlib's triangle finder): `flag_mesh`, `refine`,
  `tree_cotree`, `meridians`, `cut`, `chain`, `reference_surface(g, *, radius, longitudes, rows, spacing, samples)`,
  `default_rows`, `floater(..., scale=None)`, `sphere_part(..., rows, relax=16)`, and the entry point
  `embed(lattice, *, refine=2, seed=0, rows=None, relax=16, flare=0.3, ...) -> SurfaceEmbedding` (all done; no `genus`
  argument, the genus is the lattice's). `embed` also accepts a `HyperbolicPBCGraph`, a mesh, a net or a sphere part.
* `SurfaceEmbedding` (NamedTuple), as built: `part` (the sphere part; `part.net` the net with its disk coordinates and
  boundary labels), `tubes`, `sites (n,3)`, `edges (E,2)` with `curves` (one xyz array per lattice edge, numbered as
  in `lattice.sides`) and `normals` (the outward normal at every point of every curve, milestone 6), the surface as
  `vertices`, `triangles` and `site` (the tile of every triangle; split along the edges of the tiles by `tile_splits`),
  `meridians` (for overlays), and `genus`.
* `src/hypertiling/graphics/pbc3d.py` (moved there from `pbc/plot3d.py`, see `pbc_integration_plan.md`):
  `plot_pbc_graph_3d(emb, *, site_values, site_colors, edge_values, edge_colors, tiles=True, meridians=False,
  backend="plotly", cmap=None, vmin=None, vmax=None, title=None, view=(35, -60), ax=None)` and `plot_net(net)` (done,
  see §4.8).
* `examples/pbc_plot3d.py`: a command-line script, e.g. `python examples/pbc_plot3d.py 7 3 'R3.1*' --out klein.html`
  (done).
* `pyproject.toml`: the optional extra `plot3d = ["plotly"]` (done). plotly is imported lazily, with an `ImportError`
  that names the extra when it is missing.
* Entry check: raise `ValueError` for multiplicity > 1 and for one-site lattices (the scope here). The
  pipeline would also handle multi-edges after refinement, so this restriction can be lifted later.

## 6. Tests (`tests/test_pbc_surface.py`, `tests/test_pbc3d.py` for the pictures; slow sweep over all simple items of genus ≤ 10 marked `slow`)

* Fixtures: `coset_graph(4, 4, "(R * S^-1)^L")` square tori (g = 1), plus R2.1, R3.1\*, R3.1, R3.5 and R4.2,
  including at least one dual and one self-dual item.
* Flag mesh: χ = 2 − 2g; every vertex link is one cycle; every undirected edge is used once in each
  direction; the mesh is simplicial after `refine`.
* Homology: 2g leftover edges; intersection form of rank 2g.
* Meridians: pairwise disjoint, off the sites, Z2-independent. Topology: S connected with χ = 2 − 2g and 2g
  boundaries; D with χ = 1 and one boundary.
* Floater: all disk-triangle areas > 0, for D and D_ref.
* End-to-end, **the drawing realises the rotation system**. At every site, sorting the tangent directions
  of its p edge curves by angle in the tangent plane must reproduce `nbrs[c]`, up to one global reversal.
  Also, edge curves are pairwise disjoint except at shared sites (sampled minimum distances).
* Determinism: the same seed gives the same coordinates.
* Milestone 7: no chain passes a site; `floater`'s scale (equal scales change nothing, a small one grows its
  triangles, random ones fold nothing); relaxation evens the tile areas (R2.1, R3.1\*, R4.2, measured independently) and
  `relax=0` is the plain map; reference surfaces in 2 and 3 rows (frames, paths against an independent Bézier, sides),
  `default_rows`, and the layouts rejected; embeddings in rows; flares of 0, 0.3, 0.6 and the bad values; the colour
  options of both backends and their errors; the script's new options.

## 7. Milestones

0. Environment: done. `~/venvs/hyper-venv` has the editable install with numpy, scipy, networkx,
   matplotlib and plotly 7.2.0. The `plot3d` extra (§5) is declared for other users.
1. Flag mesh, refinement and polylines; tests on tori and menu items. Done.
2. Tree–cotree and meridians. Done.
3. Cuts and chain → disk, plus `plot_net` (first visible output: a 2D net). Done, see "As built" in §4.4.
4. Reference surface, Floater maps and composition → the sphere part with holes. Done, see "As built" in §4.5 and
   §4.6.
5. Handles and the curves on them; the end-to-end rotation-system test. Done, see "As built" in §4.7.
6. Plotting and the example script; first 3D pictures (R2.1, R3.1\*, R4.2). Done, see "As built" in §4.8.
7. Polish: flip-checked tangential relaxation for even site spacing, several rows of holes for g > 8,
   colour options, a flare where a tube meets the sphere (§4.7). Done, see "As built (milestone 7)" in §4.4–4.8: the
   chain keeps off the sites, reweighted Floater maps even out the tile areas, rows are an option (no default up to
   g = 10, measured), tubes flare, and sites and edges take values or colours.

## 8. Risks and fallbacks

* **Uneven spacing** (Tutte/Floater crowding): use mean-value weights from intrinsic lengths, tune the
  boundary intervals, then relax in milestone 7. This affects looks, not correctness. Measured in milestone 4 (§4.6):
  strong for g ≥ 3, barely touched by the intervals, and the flat triangles of D fold where it is strongest. Milestone
  7: relaxation evens the tile areas 3–4 fold, not the edge lengths; the rest is the cut on the equator (§4.5). A
  layout that follows the surface (holes and chain where the hyperbolic cut graph puts them, as van Wijk does by hand)
  would be the next step.
* **Cut search fails on a coarse mesh:** refine and retry (bounded number of times), then fail with a
  clear message. Built into `net`; see §4.4 "As built" for which lattices still fail and how slow refine 4 is.
* **Handle twist:** short meridians and the least-twist lift keep it small. An edge may still wind once
  around a handle, and then that is simply its topology.
* **Large genus:** the equator gets crowded, which a multi-row layout fixes. Beyond g ≈ 10–15 or a few
  hundred sites the picture is unreadable anyway.
* **Symmetry:** not a goal. See van Wijk for what that takes.

## 9. Later

Multigraphs and one-site lattices (lift the entry check), symmetric layouts, animations, overlays of site
data (wave functions, spins).

## References

* J. J. van Wijk, *Symmetric tiling of closed surfaces: visualization of regular maps*, ACM TOG 28(3) (SIGGRAPH 2009); *Visualization of regular maps: the chase continues*, IEEE TVCG 20(12) (2014). https://www.win.tue.nl/~vanwijk/regularmaps/
* C. H. Séquin, *My search for symmetrical embeddings of regular maps*, Bridges 2010.
* L. Schewe, *Nonrealizable minimal vertex triangulations of surfaces*, Discrete Comput. Geom. 43 (2010) 289–302.
* D. Eppstein, *Dynamic generators of topologically embedded graphs*, SODA 2003 (tree–cotree decomposition).
* M. S. Floater, *Parametrization and smooth approximation of surface triangulations*, CAGD 14 (1997).
* S. Yoshizawa, A. Belyaev, H.-P. Seidel, *A fast and simple stretch-minimizing mesh parameterization*, Shape Modeling
  International 2004 (iteratively reweighted convex-combination maps).
* F. Lazarus, M. Pocchiola, G. Vegter, A. Verroust, *Computing a canonical polygonal schema of an orientable triangulated surface*, SoCG 2001.
