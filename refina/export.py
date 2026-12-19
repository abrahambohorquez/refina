"""Apply the cut labels to the native tifxyz grid.

The labels live on the xf grid; native node (i, j) is xf node (f i, f j). A native node moves by
d = labels_value[l] along the xf normal at that node, if it is valid and inside the solved domain; every other
node keeps its input coordinates, and invalid nodes keep their input value (VC3D writes -1).
"""
from __future__ import annotations

import numpy as np


def displacement_field(L: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """xf grid of displacements (voxels): labels[L] where L >= 0, else 0."""
    SL = np.asarray(labels, np.float32)
    start, step = float(SL[0]), float(SL[1] - SL[0]) if len(SL) > 1 else 0.0
    return np.where(L >= 0, start + step * L.astype(np.float32), 0.0).astype(np.float32)


def apply_labels(G: np.ndarray, V: np.ndarray, N2: np.ndarray, L: np.ndarray, labels: np.ndarray, f: int):
    """Returns (refined native points (R, C, 3) float32, moved mask (R, C), displacement at native nodes (R, C))."""
    d = displacement_field(L, labels)
    dn = d[::f, ::f]; nn = N2[::f, ::f]
    assert dn.shape == V.shape, (dn.shape, V.shape)
    mover = V & (L[::f, ::f] >= 0)
    X = G.copy()
    X[mover] = G[mover] + dn[mover][:, None] * nn[mover]
    return X.astype(np.float32), mover, np.where(mover, dn, 0.0).astype(np.float32)
