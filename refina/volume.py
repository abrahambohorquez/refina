"""Sampling a binary sheet-prediction volume (e.g. m7) along surface normals.

The volume is a zarr array indexed (z, y, x), local or remote (anything `zarr.open` accepts: a path,
an http(s):// URL, an s3:// URL with s3fs installed). If the path points to an OME-Zarr multiscale
group, the level given by `level` is used. Points are (x, y, z).

Points are grouped by 384^3 tiles and each tile is read once with a 24-voxel halo. Every sample is a trilinear
interpolation (`map_coordinates`, order 1, constant 0 outside the volume) divided by `scale`, stored as float16.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time

import numpy as np
from scipy.ndimage import map_coordinates

TILE, HALO = 384, 24
_CHUNK = 20000
_vol_cache: dict = {}


def default_offsets(window: float = 8.0, step: float = 0.5) -> np.ndarray:
    """Sample positions along the normal: -window .. +window in `step` (default 33 samples)."""
    m = int(round(window / step))
    return (np.arange(-m, m + 1) * step).astype(np.float32)


def open_volume(src, level: str | None = "0", storage_options: dict | None = None):
    """Open `src` (path or URL) read-only as an array-like indexed (z, y, x). Array-likes pass through."""
    if not isinstance(src, (str, os.PathLike)):
        return src
    import zarr
    src = str(src)
    kw = {}
    if storage_options is None and src.startswith("s3://"):
        storage_options = {"anon": True}
    if storage_options:
        kw["storage_options"] = storage_options
    z = zarr.open(src, mode="r", **kw)
    if not hasattr(z, "shape"):          # group: OME-Zarr multiscale
        if level is None:
            raise ValueError(f"{src} is a zarr group; give the array level (e.g. '0')")
        z = z[level]
    if len(z.shape) != 3:
        raise ValueError(f"volume must be 3D (z, y, x), got shape {z.shape}")
    return z


def _get_volume(spec):
    src, level, so = spec
    key = (str(src), level)
    if key not in _vol_cache:
        try:
            import zarr
            zarr.config.set({"threading.max_workers": 1})
        except Exception:
            pass
        _vol_cache[key] = open_volume(src, level, so)
    return _vol_cache[key]


def _sample_tile(vol, key, p, nn, offsets, scale):
    sh = np.array(vol.shape)
    o = np.array([key[0] * TILE - HALO, key[1] * TILE - HALO, key[2] * TILE - HALO])
    lo = np.maximum(o, 0); hi = np.minimum(o + TILE + 2 * HALO, sh)
    arr = np.asarray(vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
    out = np.empty((len(p), len(offsets)), np.float16)
    for s in range(0, len(p), _CHUNK):
        pp = p[s:s + _CHUNK]; n2 = nn[s:s + _CHUNK]
        pos = pp[:, None, :] + offsets[None, :, None] * n2[:, None, :]
        c = np.stack([pos[..., 2] - lo[0], pos[..., 1] - lo[1], pos[..., 0] - lo[2]], 0).reshape(3, -1)
        v = map_coordinates(arr, c, order=1, mode="constant", cval=0.0, output=np.float32)
        out[s:s + _CHUNK] = (v.reshape(len(pp), -1) / scale).astype(np.float16)
    return out


def _work(args):
    spec, key, sel, p, nn, offsets, scale = args
    return sel, _sample_tile(_get_volume(spec), key, p, nn, offsets, scale)


def sample_stack(P, N, volume, offsets=None, scale: float = 255.0, nproc: int = 1, level: str | None = "0",
                 storage_options: dict | None = None, log=None) -> np.ndarray:
    """Stack volume/scale at P + s N for s in `offsets`. P, N: (n, 3) in (x, y, z). Returns (n, len(offsets)) float16.

    `volume` is a path/URL (opened in each worker) or an array-like (sampled in this process).
    """
    offsets = default_offsets() if offsets is None else np.asarray(offsets, np.float32)
    P = np.ascontiguousarray(P, np.float32); N = np.ascontiguousarray(N, np.float32)
    prof = np.zeros((len(P), len(offsets)), np.float16)
    if len(P) == 0:
        return prof
    t = np.stack([(P[:, 2] // TILE), (P[:, 1] // TILE), (P[:, 0] // TILE)], 1).astype(np.int64)
    u, inv = np.unique(t, axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    st = np.searchsorted(inv[order], np.arange(len(u)))
    en = np.r_[st[1:], len(order)]
    groups = [(tuple(int(x) for x in u[k]), order[a:b]) for k, (a, b) in enumerate(zip(st, en))]
    groups.sort(key=lambda g: -len(g[1]))
    if log:
        log(f"sampling volume: {len(P)} points, {len(groups)} tiles")
    is_path = isinstance(volume, (str, os.PathLike))
    if nproc <= 1 or not is_path:
        vol = open_volume(volume, level, storage_options)
        for key, sel in groups:
            prof[sel] = _sample_tile(vol, key, P[sel], N[sel], offsets, scale)
        return prof
    spec = (str(volume), level, storage_options)
    tasks = ((spec, key, sel, P[sel], N[sel], offsets, scale) for key, sel in groups)
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")
    t0 = time.time()
    with ctx.Pool(nproc) as pool:
        for i, (sel, out) in enumerate(pool.imap_unordered(_work, tasks, chunksize=1)):
            prof[sel] = out
            if log and i % 100 == 0:
                log(f"  tiles {i}/{len(groups)} ({time.time() - t0:.0f} s)")
    return prof
