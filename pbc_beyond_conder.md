# Beyond Conder's list: larger {p,q} lattices with periodic boundary conditions

`hypertiling.pbc` builds a lattice from the defining relators of a regular map, and takes those
relators from Conder's list of regular orientable maps of genus 2 to 301. This note explains how to
get regular maps that are not in that list, and how to check the list itself.

Experiments were run with GAP 4.16.1 and its LINS package, on this machine (8 cores, 7 GB RAM). The
GAP installation is at `~/opt/gap-4.16.1/gap`; `/usr/local/bin/gap` currently points to a missing
`/opt/gap-4.16.1`.

## Why the list runs out

A map whose automorphism group has order |G| has |G|/2p sites and genus g = 1 + |G|(pq − 2p − 2q)/(8pq).
So genus ≤ 301 caps the number of sites at 1200 q/(pq − 2p − 2q). The cap is smallest for the "fat"
types:

| lattice | largest possible number of sites at genus ≤ 301 | largest in the list |
|---|---|---|
| {8,8} | 300 | 289 |
| {6,4} | 1,200 | 1,200 |
| {5,4} | 2,400 | 2,048 |
| {7,3} | 3,600 | 1,740 |
| {9,3} | 1,200 | 1,140 |

## The setting: a regular map is a normal subgroup

The infinite {p,q} lattice has the symmetry group

Δ = ⟨R, S, T | R^p, S^q, T², (RS)², (RT)², (ST)²⟩

(the extended triangle group). Its rotations form the index-2 subgroup Δ⁺ = ⟨R, S⟩. A regular
orientable map of type {p,q} corresponds to exactly one normal subgroup N ⊴ Δ of finite index such that

* N ≤ Δ⁺, so the surface is orientable (N contains no reflection), and
* R, S and RS keep their orders p, q and 2 in G = Δ/N.

The two conditions together say that N contains no element of finite order. N then acts freely on the
infinite lattice, and the quotient (the infinite lattice divided by N) is a closed surface that looks
like the {p,q} lattice everywhere: this is the periodic lattice. It keeps every symmetry of the
infinite lattice because N is normal: every element of Δ maps N-orbits to N-orbits and so acts on the
quotient. Its automorphism group is G = Δ/N, which acts regularly on the flags. Two maps are
isomorphic exactly when their subgroups N are equal. Conder's list therefore names every such N with
|Δ/N| up to the bound that genus 301 gives.

There are two ways to go further: find all such N up to a larger index (section A), or build new ones
from known ones (section B).

## A. Complete enumeration: low-index normal subgroups

The tool for this is the algorithm of Firth and Holt for low-index normal subgroups. Conder used
Magma's implementation; GAP has one in the package LINS (F. Rober). Given Δ and a bound n, it returns
every normal subgroup of index ≤ n. Filtering for N ≤ Δ⁺ and the exact orders of R, S and RS leaves
exactly the regular orientable maps of type {p,q} with |G| ≤ n. A bound on the number of sites is a
bound on the index (n = 2p · sites), so this answers the question physicists ask: *all* {p,q}
lattices with at most so many sites.

Roughly, LINS builds each finite quotient layer by layer along a chief series. It finds quotients
onto non-abelian simple groups (or direct products of them) with low-index subgroup searches. It
extends a known quotient by an elementary abelian layer by finding the submodules of a module over a
finite field (MeatAxe) and deciding which extensions exist.

**Can this be done in Python inside hypertiling?** In principle yes; in practice we should use GAP.

* The parts we already have are not enough. Our Todd–Coxeter (`todd_coxeter.py`) can enumerate cosets,
  and Sims' low-index *subgroups* algorithm could be written on top of it. Then one would enumerate
  every transitive action on m sites (every map, regular or not, with m faces) and keep the regular
  ones. But the number of subgroups of index m in a triangle group grows like a factorial in m. This
  is hopeless beyond a few dozen sites, while the maps we want have thousands.
* A real port of LINS needs subgroup presentations (Reidemeister–Schreier), p-quotients, the MeatAxe
  over finite fields, and the search for simple quotients. That is a research-software project of
  months, and it would be slower than GAP's C kernel.
* GAP is free (GPL) and LINS is installed here. On {3,9} up to the genus-301 bound (index 21,600) it
  finds exactly Conder's 17 maps, with the same group orders, in 42 s.
* Magma (Conder's tool) is commercial.

The sensible split is to keep the enumeration offline. A tool `tools/gap/` writes the normal subgroups
as coset tables or relators into a data file, in the same way as `tools/build_conder_table.py`
converts Conder's text file today. `hypertiling` then only reads the data and builds lattices with the
existing code. GAP should not become a runtime dependency.

**Cost.** The cost depends on the type, not only on the bound n:

| type | bound n | LINS time | normal subgroups | regular orientable maps of exact type |
|---|---|---|---|---|
| {3,7} | 10,000 | 11 s | 9 | 5 |
| {3,7} | 20,000 | 21 s | 11 | 6 |
| {3,7} | 50,400 | 126 s | 18 | 10 (= Conder) |
| {3,8} | 28,800 | 192 s | 54 | 34 (= Conder) |
| {4,5} | 24,000 | 110 s | 44 | 26 (= Conder) |
| {3,9} | 10,000 | 19 s | 17 | 9 |
| {3,9} | 21,600 | 42 s | 25 | 17 (= Conder) |
| {4,5} | 10,000 | 22 s | 28 | 12 |
| {18,26} | 2,808 | 39 s | 53 | 1 (= Conder) |
| {28,70} | 2,240 | 181 s | 256 | 1 (= Conder) |
| {4,456} | 3,648 | 518 s | 543 | 3 (= Conder) |
| {108,132} | 2,376 | > 10 min | | |

The triangle-like types grow about linearly in n. Types with large p and q have many normal subgroups
with abelian quotients, which LINS must all visit, so they are slow even at a small index. For the
lattices of interest in physics ({7,3}, {8,3}, {5,4}, {9,3}, {8,8}, ...) indices of 10⁴ to 10⁵ look
feasible. I have not measured where they become infeasible.

## B. Building larger maps from known ones

Both constructions below start from known normal subgroups and produce a smaller normal subgroup of Δ
that again satisfies the two conditions above. **So every result is again a regular map of the same
type {p,q}, keeps all lattice symmetries, and is a covering of the maps it was made from.**

### B1. Parallel product (common cover)

Let N₁, N₂ be two regular maps of type {p,q}, with groups G₁ = Δ/N₁ and G₂ = Δ/N₂. Take N = N₁ ∩ N₂.

* **Normal:** an intersection of normal subgroups is normal, so G = Δ/N is the automorphism group of
  a regular map.
* **Same type, orientable:** R^k ∈ N exactly when R^k ∈ N₁ and R^k ∈ N₂. So the order of R in G is
  lcm(p, p) = p, and likewise for S and RS. N ≤ N₁ ≤ Δ⁺.
* **The group:** the map g ↦ (gN₁, gN₂) embeds G into G₁ × G₂. So G is the subgroup of G₁ × G₂
  generated by the pairs (R₁,R₂), (S₁,S₂), (T₁,T₂). In practice this is the orbit of the pair of
  identities under the two regular permutation representations, which needs only the two coset tables
  and no relators.
* **The size:** |G| = |G₁| |G₂| / |Δ/N₁N₂|. Here Δ/N₁N₂ is the largest map that both cover, which has
  order at least 2 because both groups contain Δ⁺. If the rotation groups G₁⁺ and G₂⁺ are
  non-isomorphic simple groups, |G| = |G₁||G₂|/2.

Example ({7,3}, sites are heptagons):

| product | genus | sites | time (Python prototype) |
|---|---|---|---|
| R3.1\* × R7.1\* | 1,009 | 12,096 | 0.8 s |
| R3.1\* × R14.1\* | 2,185 | 26,208 | 1.8 s |
| R7.1\* × R14.1\* | 6,553 | 78,624 | 6 s |

All three are simple graphs.

### B2. Homological covers (the hyperbolic supercell)

N is the fundamental group of the closed surface of genus g, so its abelianisation is
N/[N,N] = H₁(S; ℤ) = ℤ^{2g}. For an integer m ≥ 2 let

N_m = [N, N] · N^m,

the subgroup generated by all commutators and m-th powers of elements of N.

* **Normal in Δ:** N_m is defined by a word condition, so every automorphism of N maps it to itself.
  Conjugation by any element of Δ is such an automorphism, because N is normal. Hence N_m ⊴ Δ.
* **Same type, orientable:** N_m ≤ N, so the argument of B1 applies.
* **The group:** N/N_m = H₁(S; ℤ_m) = (ℤ_m)^{2g}, so G_m = Δ/N_m is an extension of G by the deck group
  (ℤ_m)^{2g}, and |G_m| = |G| · m^{2g}.

This is the direct analogue of enlarging a Euclidean supercell. On a torus N = ℤ² is the group of
translations by the cell vectors, and N_m = mℤ² turns the L × L torus into the mL × mL torus. A
genus-g surface has 2g independent "translations", and the cover repeats the cell m times along each.

The full cover grows quickly: for R10.1\* (genus 10), m = 2 already multiplies the size by 2²⁰ ≈ 10⁶.
**Intermediate covers** fix this. G acts on V = H₁(S; F_ℓ) (ℓ prime) by conjugation. Every G-invariant
subspace U ⊂ V (a submodule) gives a normal subgroup N_U between N_ℓ and N with deck group V/U.
The smallest covers come from maximal submodules U, and GAP's MeatAxe finds them. For the two smallest
{9,3} maps:

| map | H₁ | F₂: composition factors → smallest cover | F₃ | F₅ | F₇ |
|---|---|---|---|---|---|
| R10.1\* (\|G\| = 648) | ℤ²⁰ | 6, 6, 8 → F₂⁶ | 1, 1, 3⁶ → F₃³ | 8, 12 → F₅⁸ | 8, 12 → F₇⁸ |
| R15.1\* (\|G\| = 1008) | ℤ³⁰ | 1, 1, 6, 6, 8, 8 → F₂⁶ | 1, 1, 7⁴ → F₃ | 7, 7, 8, 8 → F₅⁷ | 7, 7, 8, 8 → F₇⁷ |

Some maps in Conder's list are exactly such covers. GAP confirms that R244.3\* (|G| = 17,496 =
648 · 3³) covers R10.1\*, and R43.1\* (3,024 = 1008 · 3) covers R15.1\*. The F₂⁶ covers are new: from
R10.1\* one gets a {9,3} lattice with |G| = 648 · 64 = 41,472, so 2,304 sites at genus 577; from
R15.1\*, 3,584 sites at genus 897. Both are beyond genus 301.

Covers of covers give towers M ← M₁ ← M₂ ← ... of nested lattices, which is what finite-size scaling
needs. A cover is also never "smaller" locally than its base. A non-contractible cycle in the cover
projects to a non-contractible cycle in the base, so the shortest non-contractible cycle (the length
scale on which a site sees the periodicity) can only grow.

To build such a cover, take the base map's flags and an H₁ basis, which `surface.tree_cotree` already
computes. Every step across an edge gets a voltage: the class it adds in V/U. The lifted flags are
(flag, v ∈ V/U), and R, S, T act on them by the base action plus the voltage. This is the standard
voltage-graph construction, and it fits the permutation-based entry point suggested below.

### What "incomplete" means

Both constructions are exact, in the sense that every map they produce is a genuine regular map of
type {p,q}. They are incomplete because they do not produce every regular map:

1. **They only give covers of known maps.** Every result N lies inside some known N_i. Many large
   regular maps cover no smaller map of the same type at all. For example, if the rotation group G⁺ is
   simple (Hurwitz maps from PSL(2, ℓ), for instance), the only quotients of G⁺ are trivial, so the
   map cannot be obtained from a smaller one. LINS, or an explicit construction of that group, is
   needed for these.
2. **Not even all covers of known maps.** A cover whose deck group is non-abelian and not a product of
   known maps (for example a non-solvable deck group) is reached by neither construction.
3. **Only certain sizes.** The sizes jump by factors ℓ^d or by the order of a second map. So "all
   {p,q} lattices with at most n sites", or even "a lattice with about n sites", is not guaranteed.

So B gives large valid lattices quickly but no complete menu. A gives a complete menu but costs more
as the size grows.

## Example: the largest {9,3} lattice from the known maps

Here {9,3} means nonagons as sites, three of them at each vertex. Conder lists these maps as {3,9}
with triangles as faces, and the menu items are their duals R…\*. Conder's list has 17 of them, of
genus 10 to 286; the largest, R286.1–3\*, have 1,140 sites. LINS confirms that these are all of them.

The largest lattice that the parallel product makes from them is the common cover of all 17, Δ/⋂N_i.
GAP computes its order exactly, by adding the maps in order of |G|:

| maps included | \|G\| | sites = \|G\|/18 | genus = 1 + \|G\|/72 |
|---|---|---|---|
| R10.1\* | 648 | 36 | 10 |
| + R15.1\* | 326,592 | 18,144 | 4,537 |
| + R43.1\* | unchanged (it is covered already) | | |
| + one map of order 4,896 | 799,497,216 | 44,416,512 | 11,104,129 |
| + the other two of order 4,896 | 4.8 · 10¹⁵ | 2.7 · 10¹⁴ | 6.7 · 10¹³ |
| + the three of order 6,840 | 1.9 · 10²⁶ | 1.1 · 10²⁵ | 2.7 · 10²⁴ |
| + orders 12,096 and 14,688 (four maps) | unchanged | | |
| + R244.3\* (17,496) | 5.17 · 10²⁷ | 2.87 · 10²⁶ | 7.2 · 10²⁵ |
| + the three of order 20,520 | unchanged | | |

So the common cover of all known {9,3} maps has

|G| = 5,174,660,538,916,917,806,628,864,000 and 287,481,141,050,939,878,146,048,000 ≈ 2.9 · 10²⁶ sites.

It is a well-defined regular {9,3} lattice, but it cannot be built: that is the number of atoms in
about 500 moles. The homological covers of section B2 go beyond it too (there is no largest lattice,
since any cover of it is larger). The real limit is memory. A flag-level table holds 3 integers per
flag and |G| = 18 · sites flags, so 7 GB fits roughly 10⁸ to 5 · 10⁸ flags, which is 10⁷ sites at most.
The largest products that can actually be built here:

* R10.1\* × R15.1\*: 18,144 sites, genus 4,537 (|G| = 326,592, seconds);
* R10.1\* × R15.1\* × (an order-4,896 map): 44 million sites, |G| ≈ 8 · 10⁸ flags. That is too much
  at the flag level for 7 GB; it would need a site-level construction or a larger machine.

## Checking Conder's list

**Consistency (done).** `tools/check_conder_table.py` enumerates the full group of every one of the
15,824 maps from Conder's relators. It checks that |G| is the stated order, that the self-dual flag
is right, and that no two entries (or an entry and another's dual) are the same map, by comparing
canonical coset tables. All checks pass (8 minutes on 7 cores). Together with the slow sweep in
`tests/test_pbc_graph.py` (sites, genus, multiplicity, valid tiling), every entry is internally
consistent.

**Completeness (not done; estimate).** This needs LINS for every type {p,q} up to its genus-301 bound
n(p,q) = 2400 pq/(pq − 2p − 2q), comparing the counts with Conder's. Types without any map must be
checked too. Only types where V, E and F can be integers for some genus ≤ 301, and where q ≤ 4g + 2
(Wiman's bound on the order of an automorphism), can contain a map. That leaves 7,404 types:
3,728 with maps in the list and 3,676 without.

| part | types | measured | estimate |
|---|---|---|---|
| hard small types ({3,7} to 50,400, {3,8} to 28,800, {4,5} to 24,000, ...) | 19 with n > 10,000 | {3,7}: 126 s, {3,8}: 192 s, {4,5}: 110 s; all three = Conder (10, 34, 26 maps) | under an hour together |
| everything else, n ≤ 10,000 | 7,385 | random sample of 12: 5 s to > 10 min, typically 40–180 s | ≈ 7,400 × 2–3 min ≈ 250–400 core-hours |

On this machine memory, not cores, limits the parallelism: each GAP process needs about 1.5 GB, so
4–5 can run at once. **That makes a complete check about 3–4 days of wall time.** The heavy tail
(types like {108,132} that take more than 10 minutes) could stretch that. In the sample, all 11 types
that finished agree with Conder's counts, as do {3,7}, {3,8}, {3,9} and {4,5} in full. A cheaper first step is the full
check of the types people actually use ({7,3}, {8,3}, {9,3}, {5,4}, {6,4}, {8,8}, ...), which takes
minutes per type.

## Recommendation

1. Keep Conder's table as the default menu: lookups take milliseconds, and its labels are cited in
   papers.
2. Add an entry point that builds a lattice from the permutations of R, S, T on the flags, not only
   from relators. Products and covers then use the existing pipeline (neighbour lists, flag mesh,
   homology).
3. Add parallel products and homological covers as cheap Python constructions for large lattices.
   Label each result by its construction (e.g. `R10.1*×R15.1*`, `R10.1*[F2^6]`) and by a hash of its
   canonical coset table.
4. Add an offline GAP+LINS tool that writes extended tables for selected types up to a site bound.
   Check them with `tools/check_conder_table.py`, and with Conder's list where the two overlap.
