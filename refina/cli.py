"""Command line: refina --tifxyz IN_DIR --m7 VOL.zarr --out OUT_DIR [--cap 1.0 --labels=-5:5:0.5 --grid 2]"""
from __future__ import annotations

import argparse
import json

from .pipeline import Params, refine
from .unary import DIST_CAP, EPS, MAX_RUN, THRESHOLD, parse_labels


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="refina", description=(
        "Move every node of tifxyz surfaces along its normal onto the medial axis of a binary sheet prediction "
        "(e.g. m7), with a hard smoothness cap, solved exactly by an Ishikawa graph cut."))
    ap.add_argument("--tifxyz", required=True, help="a tifxyz directory (x.tif, y.tif, z.tif, meta.json) or a directory of them")
    ap.add_argument("--m7", required=True, help="binary sheet volume: zarr array (z, y, x), local path or URL; OME-Zarr groups use --level")
    ap.add_argument("--out", required=True, help="output directory (one tifxyz per input surface)")
    ap.add_argument("--cap", type=float, default=1.0, help="max |d(p)-d(q)| between neighbours of the refined grid, voxels (default 1.0)")
    ap.add_argument("--labels", default="-5:5:0.5", help="displacements start:stop:step in voxels, inclusive (default -5:5:0.5; write --labels=-5:5:0.5)")
    ap.add_argument("--grid", type=int, default=2, help="densification factor of the native grid (default 2)")
    ap.add_argument("--level", default="0", help="array inside an OME-Zarr group (default 0)")
    ap.add_argument("--scale", type=float, default=255.0, help="volume value meaning 'sheet' (default 255)")
    ap.add_argument("--window", type=float, default=8.0, help="sampling window along the normal, +-voxels (default 8)")
    ap.add_argument("--sample-step", type=float, default=0.5, help="sampling step along the normal, voxels (default 0.5)")
    ap.add_argument("--max-run", type=float, default=MAX_RUN, help=f"longest run counted as a sheet, voxels (default {MAX_RUN})")
    ap.add_argument("--dist-cap", type=float, default=DIST_CAP, help=f"unary cap, voxels (default {DIST_CAP})")
    ap.add_argument("--eps", type=float, default=EPS, help=f"pull towards d = 0 per voxel (default {EPS})")
    ap.add_argument("--threshold", type=float, default=THRESHOLD, help=f"sheet threshold on value/scale (default {THRESHOLD})")
    ap.add_argument("--zmin", type=float, default=None, help="solve only nodes with z >= zmin (others are not moved)")
    ap.add_argument("--zmax", type=float, default=None, help="solve only nodes with z < zmax")
    ap.add_argument("--include", default="*", help="glob on surface directory names (default *)")
    ap.add_argument("--exclude", default=None, help="glob on surface directory names to skip, e.g. '*_spliced'")
    ap.add_argument("--solver", choices=["dinic", "mbk", "pymaxflow"], default="dinic",
                    help="max-flow back end: dinic (default; float64, numba), mbk (Boykov-Kolmogorov, MIT; needs the optional "
                         "compiled extension) or pymaxflow (optional, GPL, installed separately)")
    ap.add_argument("--joint", action="store_true",
                    help="REFINA-K: solve each surface together with its neighbouring windings (w-1, w, w+1; names must end in the "
                         "winding number) with a soft separation penalty (1e3 per violated requirement s >= 0.5 x local separation to the next winding; violations are reported in the summary). "
                         "Off by default; about 1.2-1.5x the plain solve; all surfaces are held in memory at once; --jobs then "
                         "runs blocks in parallel")
    ap.add_argument("--nproc", type=int, default=4, help="processes for volume sampling (default 4)")
    ap.add_argument("--jobs", type=int, default=1, help="surfaces solved in parallel (default 1)")
    ap.add_argument("--batch-nodes", type=int, default=20_000_000, help="refined-grid nodes sampled per batch (default 2e7)")
    ap.add_argument("--save-labels", default=None, help="also save the labels (<name>.npy, int8, -1 outside the domain) here")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    prm = Params(labels=parse_labels(a.labels).tolist(), cap=a.cap, grid=a.grid, window=a.window, sample_step=a.sample_step,
                 max_run=a.max_run, dist_cap=a.dist_cap, eps=a.eps, threshold=a.threshold, scale=a.scale, zmin=a.zmin, zmax=a.zmax, solver=a.solver, joint=a.joint)
    if len(prm.labels) < 2:
        raise SystemExit("--labels needs at least two labels")
    s = refine(a.tifxyz, a.m7, a.out, prm, include=a.include, exclude=a.exclude, nproc=a.nproc, jobs=a.jobs,
               batch_nodes=a.batch_nodes, labels_dir=a.save_labels, level=a.level)
    print(json.dumps(dict(surfaces=len(s["surfaces"]), nodes=s["nodes"], out=a.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
