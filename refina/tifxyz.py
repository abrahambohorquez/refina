"""Reading and writing tifxyz surfaces (x.tif, y.tif, z.tif + meta.json).

A tifxyz surface is a 2D grid of 3D points stored as three float32 TIFF images, one per
coordinate, in voxel units of the volume (x = fastest axis of the zarr, z = slowest).
Invalid grid nodes carry a non-positive or non-finite coordinate (VC3D writes -1).
"""
from __future__ import annotations

import fnmatch
import json
import os
from dataclasses import dataclass, field

import numpy as np
import tifffile

COORDS = "xyz"


@dataclass
class Surface:
    """One tifxyz surface.

    points: (R, C, 3) float32, (x, y, z) per node, exactly as read (invalid nodes keep their value).
    valid:  (R, C) bool, x > 0 and y > 0 and z > 0 and all finite.
    meta:   contents of meta.json ({} if absent).
    """

    points: np.ndarray
    valid: np.ndarray
    meta: dict = field(default_factory=dict)
    name: str = ""


def is_tifxyz_dir(path: str) -> bool:
    return all(os.path.isfile(os.path.join(path, k + ".tif")) for k in COORDS)


def read_tifxyz(path: str) -> Surface:
    x, y, z = (tifffile.imread(os.path.join(path, k + ".tif")).astype(np.float32) for k in COORDS)
    G = np.stack([x, y, z], -1)
    V = (x > 0) & (y > 0) & (z > 0) & np.isfinite(G).all(-1)
    meta = {}
    mp = os.path.join(path, "meta.json")
    if os.path.isfile(mp):
        with open(mp) as fh:
            meta = json.load(fh)
    return Surface(points=G, valid=V, meta=meta, name=os.path.basename(os.path.normpath(path)))


def write_tifxyz(path: str, points: np.ndarray, meta: dict | None = None, valid: np.ndarray | None = None,
                 update_bbox: bool = True) -> None:
    """Write (R, C, 3) points as x.tif, y.tif, z.tif (float32) and meta.json.

    If `valid` is given and meta has a "bbox", the bbox is recomputed from the valid points.
    """
    os.makedirs(path, exist_ok=True)
    P = np.asarray(points, np.float32)
    for i, k in enumerate(COORDS):
        tifffile.imwrite(os.path.join(path, k + ".tif"), np.ascontiguousarray(P[..., i]))
    meta = dict(meta or {})
    if update_bbox and valid is not None and "bbox" in meta and valid.any():
        q = P[valid]
        meta["bbox"] = [q.min(0).astype(float).tolist(), q.max(0).astype(float).tolist()]
    with open(os.path.join(path, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=4)


def find_surfaces(root: str, include: str = "*", exclude: str | None = None) -> list[str]:
    """`root` itself if it is a tifxyz directory, else its immediate subdirectories that are, sorted by name."""
    if is_tifxyz_dir(root):
        return [root]
    out = []
    for nm in sorted(os.listdir(root)):
        p = os.path.join(root, nm)
        if not os.path.isdir(p) or not is_tifxyz_dir(p):
            continue
        if not fnmatch.fnmatch(nm, include):
            continue
        if exclude and fnmatch.fnmatch(nm, exclude):
            continue
        out.append(p)
    return out
