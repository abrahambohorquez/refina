# REFINA

REFINA moves every node of a tifxyz surface along its normal onto the nearest sheet of a binary sheet
prediction (for example the m7 surface model), under a hard smoothness cap. The problem is solved as a minimum
cut on an Ishikawa graph. A tifxyz goes in and a tifxyz with the same grid comes out, so the result opens in
VC3D like any other segment.

It was written to pull the windings of a spiral fit onto the papyrus, but it works on any tifxyz folder.

## Method

For each surface:

1. The native tifxyz grid is densified bilinearly by `--grid` (default ×2). Every dense node `p` gets the
   normal `n(p)` of its bilinear quad. A dense node is valid when the four corners of its native quad are valid.
2. The volume is sampled at `p + s·n(p)` for `s` from −8 to +8 voxels in steps of 0.5 (trilinear, value/255).
3. Along that profile, each run of consecutive samples ≥ 0.5 that does not touch the window border and is at
   most 8 voxels long is a sheet crossing. Its medial axis is the mass-weighted centroid of the run.
4. Each displacement label `d ∈ {−5, −4.5, …, +5}` voxels gets the unary cost

   `U_p(d) = min(distance from d to the nearest run centroid, 6) + 0.01·|d|`

5. The labels are chosen to minimise `Σ_p U_p(d(p))` subject to `|d(p) − d(q)| ≤ cap` (default 1 voxel) for
   every pair of 4-neighbours on the dense grid, by a minimum cut on the Ishikawa construction. Each node gets one
   graph node per threshold `[d(p) ≥ k]`. Column edges carry the unary, and infinite edges
   `[d(p) ≥ k] → [d(q) ≥ k − cap]` enforce the cap.

   The default max-flow solver (`--solver dinic`) is the package's own implementation of Dinic's algorithm. It
   uses float64 capacities and is compiled with numba; the first call compiles it, which takes a few seconds, and
   the compiled code is cached. The returned cut is the largest minimum-cut source set, which is unique for a
   given graph.

   `--solver mbk` uses `mbk_r.h` (a reimplementation of the Boykov–Kolmogorov algorithm, float64 capacities)
   through an optional compiled extension, `refina._mbk_ext`. It is the recommended back end when the extension is
   built: end to end it was 13 to 15 times faster than Dinic on typical and large instances (about 225 000 and 410 000
   nodes, 20 label steps, cap 2; median of 5 runs on a shared 32-core CPU), with the same cut value and the same
   labelling energy. If the extension is not built, `--solver mbk` stops with an error; it never falls back to
   another solver. `dinic` stays the default because it needs no compiler.

   `--solver pymaxflow` uses PyMaxflow (Boykov–Kolmogorov, float capacities) instead, if it is installed. It is
   faster than Dinic, and its cut is the same up to exact ties.
   When two solvers reach the same energy but return different labels (as happened with a scipy back end that was
   tried and dropped), the labels are alternative optima at ties, not an error.
6. Each native node moves by the label of its dense node, along that node's normal.

## Installation

```
pip install .                 # numpy, scipy, tifffile, zarr, numba (+ the optional mbk extension if a C++ compiler is found)
pip install .[remote]         # adds fsspec/aiohttp/s3fs for http(s):// and s3:// volumes
pip install .[pymaxflow]      # optional GPL back end for --solver pymaxflow
pip install .[test] && pytest
```

The `mbk` back end is a compiled extension (C++14, pybind11). `pip install .` builds it when pybind11 and a C++
compiler are available and installs the package without it otherwise; `python -c "import refina._mbk_ext"` tells
which case you are in. Everything except `--solver mbk` works without it.

Python ≥ 3.10. CPU only.

## Usage

```
refina --tifxyz IN_DIR --m7 VOLUME.zarr --out OUT_DIR [--cap 1.0 --labels=-5:5:0.5 --grid 2]
```

- `--tifxyz` takes a single tifxyz directory (`x.tif`, `y.tif`, `z.tif`, `meta.json`) or a directory that
  contains several. With several, each one is written to `OUT_DIR/<name>/`. Use `--include` / `--exclude` (globs
  on directory names) to choose surfaces, e.g. `--exclude '*_spliced'`.
- `--m7` takes a zarr array indexed `(z, y, x)`, as a local path or URL. For an OME-Zarr multiscale group, the
  level is chosen with `--level` (default `0`). Values are divided by `--scale` (default 255), and the sheet
  threshold is 0.5 of that.
- `--labels` takes `start:stop:step` in voxels, inclusive. It starts with a minus sign, so write it with `=`.
- `--zmin/--zmax` limit the solved domain to a z band. Nodes outside it are not moved.
- `--solver` chooses the max-flow back end: `dinic` (default), `mbk` (needs the compiled extension, see Installation) or
  `pymaxflow` (optional, installed separately).
- `--nproc` sets the number of processes for volume sampling. `--jobs` sets how many surfaces are solved in parallel.
- `--save-labels DIR` also writes the labels (`<name>.npy`, int8 on the dense grid, −1 outside the domain).

The output keeps the input grid and invalid nodes (−1). `meta.json` is copied, with its `bbox` recomputed and a
`refina` entry holding the parameters. `OUT_DIR/refina_summary.json` lists, per surface, the number of nodes,
the fraction of nodes with at least one sheet crossing, the fraction of nodes at the label bound (±5 voxels) and
the fraction of neighbour pairs at the cap.

Example on a remote volume:

```
refina --tifxyz paths/ --m7 https://example.org/scroll/m7.zarr --level 0 --out refined/ --nproc 8 --jobs 4
```

Measured on one public PHerc1203 segment (`auto_grown_20251005231446963`, cut to 9,406 vertices, 3.3 cm² at
9.362 µm) with an m7 prediction volume on local disk: 30 s wall time with `--nproc 4` (16 s in the solver, including
the numba compilation of the first call), 0.73 GB peak memory. 83 % of the vertices moved, median |d| 1.0 voxel,
1.5 % at the ±5 voxel bound; 265 vertices with no complete quad were left in place.

The same is available from Python:

```python
from refina.pipeline import Params, refine
refine("paths/", "m7.zarr", "refined/", Params(cap=1.0), nproc=8)
```

## REFINA-K: joint constraint between windings

With `--joint`, each surface is solved together with its neighbouring windings (w-1, w, w+1; the surface names must
end in the winding number, e.g. `w041`) in a single Ishikawa graph, and only the central winding's labels are kept.
For every node p of winding w with a partner q on winding w+1 (nearest node of w+1 within 64 voxels,
|n.m| >= 0.7), the cut must satisfy s(p) >= 0.5 x S_loc(p), where s is the distance along the normal between p moved
and the tangent plane of w+1 moved, and S_loc is the median input separation over the 8 x 8 tile of the refined grid
(tiles with fewer than 16 partnered nodes impose nothing). The requirement is encoded as extra implication arcs of
capacity BIG = 1e3. **It is a soft penalty, not a hard constraint**: each violated requirement costs 1e3 in the
objective, so the solver violates it wherever the unary saving is larger, and where it cannot be met at all. The
run summary and log report, per surface (its block), `joint.violated_in_block` (requirements violated, counted on the
labels) and `joint.big_arcs_paid` (= (flow - energy) / 1e3, the penalties paid). The neighbour cap, the unary and the labels are those of the
plain solve; a partner outside the solved domain is held at d = 0. The constraint is off by default (`--joint`
absent, or `Params(joint=True)` in Python) and works with all three `--solver` back ends. `--jobs` runs the blocks in
parallel. All surfaces are kept in memory at once (the `--batch-nodes` batching is bypassed).

**Recommended when several neighbouring windings are refined together.** On the development domain of PHerc1203, plain REFINA raises our sheet-repeat measure (share of nodes with a node of another winding within 2 voxels along the normal and 3 voxels laterally) from 5.2 % to 13.8 %; REFINA-K keeps it at 6.4 %, at a cost of 0.1-0.2 points of the within-2-voxel share. Zig-zag between neighbouring windings (~20 % of nodes) is unchanged.

Cost: about 1.2-1.5x the plain solve. On PHerc1203 (86 windings, 2 blocks in parallel) the full run took 4,435 s.

Development result: REFINA-K extends this to the upper part of PHerc1203 (z 10240-12288): 39.85 % -> 54.46 % on 124 patches looked at once before with another fit.

## Limits

- **±5 voxel reach.** A node more than 5 voxels from the sheet cannot reach it. It stops at the bound, or
  moves to whatever crossing lies within the window. The summary reports the fraction of nodes at the bound.
- **Holes in the prediction.** Where the volume has no sheet crossing within ±8 voxels, the unary is flat
  apart from the 0.01·|d| pull towards zero. Such nodes stay put, or follow their neighbours only as far as the
  cap forces them to. REFINA does not fill in missing prediction.
- **Neighbouring windings.** The unary only sees the nearest crossing. If the input surface is closer to the
  adjacent winding than to its own, REFINA snaps it onto the wrong sheet, and two input surfaces can end up on
  the same sheet. By default nothing in the cut enforces order or separation between surfaces; the optional
  `--joint` constraint (REFINA-K, below) does, and is off unless requested.
- **Cap saturation.** With a 1 voxel cap on the dense grid, steep corrections are spread over several nodes.
  The summary reports the fraction of neighbour pairs at the cap.
- **Nodes next to invalid ones.** A native node moves only if the native quad of which it is the first corner
  has four valid corners. Valid nodes just above or to the left of an invalid node therefore keep their input
  position.
- The normals are those of the input surface and are not recomputed during the solve.

## Layout

```
refina/      tifxyz I/O, densification, volume sampling, unary, Ishikawa solver, REFINA-K, exporter, pipeline, CLI
tests/       solver vs exhaustive enumeration, tifxyz round trip, synthetic flat-sheet recovery, REFINA-K vs enumeration
```

## Acknowledgements and data

- **m7 surface model.** The binary sheet volume used in development is the output of
  [`scrollprize/surface_m7_nnunet`](https://huggingface.co/scrollprize/surface_m7_nnunet) (Vesuvius Challenge,
  Apache-2.0). It is the nnU-Net component ("m7") of the 1st-place solution of the Kaggle *Vesuvius Challenge – Surface
  Detection* competition; credit goes to its original authors. REFINA works with any binary sheet volume.
- **ATLAS-15k.** [`Qualzz20/ATLAS-15k`](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) (revision `fabd0c5`,
  built from the Vesuvius Challenge open data) served only as an evaluation reference. The package never reads
  it, and nothing in REFINA was fitted to it.
- **Method.** The graph construction is that of H. Ishikawa, "Exact optimization for Markov random fields with
  convex priors", *IEEE Transactions on Pattern Analysis and Machine Intelligence* 25(10):1333–1336, 2003
  (doi:10.1109/TPAMI.2003.1233908). The hard smoothness constraint follows the optimal-surface formulation of K. Li,
  X. Wu, D. Z. Chen and M. Sonka, "Optimal surface segmentation in volumetric images — a graph-theoretic approach",
  *IEEE TPAMI* 28(1):119–134, 2006 (doi:10.1109/TPAMI.2006.19).
- **Max-flow.** The default solver implements E. A. Dinic, "Algorithm for solution of a problem of maximum flow
  in a network with power estimation", *Soviet Mathematics Doklady* 11:1277–1280, 1970 (English translation of
  *Doklady Akademii Nauk SSSR* 194(4):754–757, 1970, where the author is spelled Dinitz). It is compiled with
  [numba](https://numba.pydata.org) (BSD licence).
- **mbk back end.** `mbk_r.h` from [patmjen/maxflow_algorithms](https://github.com/patmjen/maxflow_algorithms)
  (MIT, Patrick M. Jensen & Niels Jeppesen; copyright line and licence text in `refina/_mbk/LICENSE.txt`, upstream
  commit in `refina/_mbk/UPSTREAM.txt`), a reimplementation of Boykov–Kolmogorov; Jensen et al. 2022 review. The
  header is included unmodified; `refina/_mbk/mbk_ext.cpp` is REFINA's own binding.
- **Optional back end.** [PyMaxflow](https://github.com/pmneila/PyMaxflow) by Pablo Márquez Neila wraps the max-flow
  code of Y. Boykov and V. Kolmogorov, "An experimental comparison of min-cut/max-flow algorithms for energy
  minimization in vision", *IEEE TPAMI* 26(9):1124–1137, 2004. PyMaxflow is distributed under the GPL. It is not
  a dependency of REFINA and is not included in this repository. It is imported only when `--solver pymaxflow`
  is requested.
- Data: Vesuvius Challenge open data (scrollprize.org).

## Continuous integration

`.github/workflows/ci.yml` installs the package with the optional C++ extension and runs the test suite (including the 40 cross-checks of `--solver mbk` against the Dinic solver, which are skipped where the extension is not built), and builds the Docker image with `docker/build_and_test.sh`.

## Licence

MIT (see `LICENSE`). Dependencies keep their own licences.
