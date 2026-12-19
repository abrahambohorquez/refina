"""Bilinear densification of a tifxyz grid and per-node normals.

"""
from __future__ import annotations

import numpy as np


def valid_quads(V: np.ndarray) -> np.ndarray:
    """(R-1, C-1): quad (i, j) is valid if its four corners are valid."""
    return V[:-1, :-1] & V[1:, :-1] & V[:-1, 1:] & V[1:, 1:]


def dense_indices(R: int, C: int, f: int):
    """For the xf grid (f(R-1)+1, f(C-1)+1): native quad index (i, j) and bilinear coordinates (u, v)."""
    a = np.arange(f * (R - 1) + 1); b = np.arange(f * (C - 1) + 1)
    i = np.minimum(a // f, R - 2); j = np.minimum(b // f, C - 2)
    return i, j, ((a - i * f) / f).astype(np.float32), ((b - j * f) / f).astype(np.float32)


def dense_mask(V: np.ndarray, f: int) -> np.ndarray:
    R, C = V.shape
    i, j, _, _ = dense_indices(R, C, f)
    return valid_quads(V)[i[:, None], j[None, :]]


def densify(G: np.ndarray, V: np.ndarray, f: int, rows=None, tangents: bool = False):
    """xf bilinear grid of shape (f(R-1)+1, f(C-1)+1).

    A dense node is valid if the native quad containing it has four valid corners.
    Normal = dP/du x dP/dv of the quad's bilinear patch, normalised. `rows`: optional subset of xf rows.
    Returns P (.., 3) float32, N (.., 3) float32, M bool [, dU/f, dV/f].
    """
    R, C = V.shape
    i, j, u, v = dense_indices(R, C, f)
    if rows is not None:
        i, u = i[rows], u[rows]
    I = i[:, None]; J = j[None, :]; U = u[:, None, None]; W = v[None, :, None]
    P00 = G[I, J]; P10 = G[I + 1, J]; P01 = G[I, J + 1]; P11 = G[I + 1, J + 1]
    P = (1 - U) * (1 - W) * P00 + U * (1 - W) * P10 + (1 - U) * W * P01 + U * W * P11
    dU = (1 - W) * (P10 - P00) + W * (P11 - P01)
    dW = (1 - U) * (P01 - P00) + U * (P11 - P10)
    N = np.cross(dU, dW)
    nn = np.linalg.norm(N, axis=-1)
    M = valid_quads(V)[I, J] & (nn > 1e-6)
    N = N / np.maximum(nn, 1e-9)[..., None]
    if tangents:
        return P.astype(np.float32), N.astype(np.float32), M, (dU / f).astype(np.float32), (dW / f).astype(np.float32)
    return P.astype(np.float32), N.astype(np.float32), M
