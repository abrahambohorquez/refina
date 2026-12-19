"""Exact minimisation of  sum_p U_p(l_p)  s.t. |l_p - l_q| <= cap  for 4-neighbours p, q on a masked 2D grid.

Ishikawa construction (Ishikawa 2003; Li, Wu, Chen and Sonka 2006) solved with PyMaxflow (Boykov-Kolmogorov).
Each node p with K + 1 labels gets K graph nodes "l_p >= k", k = 1..K. Column edges carry the unary
(minus its per-node minimum); infinite reverse edges keep each column monotone; the hard cap is the pair of
infinite edges  [l_p >= k] -> [l_q >= k - cap]  and the symmetric one. The label is the number of graph nodes
of the column on the source side.

"""
from __future__ import annotations

from dataclasses import dataclass

import maxflow
import numpy as np

INF = 1e9


@dataclass
class CutResult:
    labels: np.ndarray       # (n,) int, in the row-major order of the domain mask
    energy: float            # sum of the shifted unary at the solution (= max-flow value)
    flow: float
    pi: np.ndarray           # neighbour pairs (indices into labels)
    pj: np.ndarray


def neighbour_pairs(dom: np.ndarray):
    """4-neighbour pairs of the True cells of `dom`, as indices in row-major order (horizontal first)."""
    H, W = dom.shape; n = int(dom.sum())
    idx = np.full((H, W), -1, np.int64); idx[dom] = np.arange(n)
    pares = []
    a, b = idx[:, :-1], idx[:, 1:]; m = (a >= 0) & (b >= 0); pares.append((a[m], b[m]))
    a, b = idx[:-1, :], idx[1:, :]; m = (a >= 0) & (b >= 0); pares.append((a[m], b[m]))
    return np.concatenate([p[0] for p in pares]), np.concatenate([p[1] for p in pares])


def solve(dom: np.ndarray, U: np.ndarray, cap: int = 2) -> CutResult:
    """dom (H, W) bool; U (n, NL) unary in row-major order of dom; cap = max label difference between neighbours.

    Raises AssertionError if the cut is not monotone, violates the cap, or energy != flow (sanity checks).
    """
    n = int(dom.sum()); NL = U.shape[1]; K = NL - 1
    assert U.shape[0] == n, (U.shape, n)
    pi, pj = neighbour_pairs(dom)
    if n == 0:
        return CutResult(np.zeros(0, np.int8), 0.0, 0.0, pi, pj)
    Us = (U - U.min(1, keepdims=True)).astype(np.float64)
    if K == 0:
        return CutResult(np.zeros(n, np.int8), 0.0, 0.0, pi, pj)
    g = maxflow.Graph[float](n * K, n * (K - 1) + 2 * len(pi) * max(K - cap, 0))
    g.add_nodes(n * K)
    base = np.arange(n, dtype=np.int64) * K
    g.add_grid_tedges(base, Us[:, 0], np.zeros(n))
    g.add_grid_tedges(base + K - 1, np.zeros(n), Us[:, K])
    ci = (base[:, None] + np.arange(K - 1)[None, :]).ravel()
    g.add_edges(ci, ci + 1, Us[:, 1:K].ravel(), np.full(ci.size, INF))
    ks = np.arange(cap + 1, K + 1)                 # [l_x >= k] => [l_y >= k - cap], node index k - 1
    if len(ks) and len(pi):
        for x, y in ((pi, pj), (pj, pi)):
            src = (x[:, None] * K + (ks - 1)[None, :]).ravel(); dst = (y[:, None] * K + (ks - 1 - cap)[None, :]).ravel()
            g.add_edges(src, dst, np.full(src.size, INF), np.zeros(src.size))
    flujo = g.maxflow()
    seg = g.get_grid_segments(np.arange(n * K, dtype=np.int64)).reshape(n, K)   # True = sink side
    fuente = ~seg
    lab = fuente.sum(1)
    assert (fuente == (np.arange(K)[None, :] < lab[:, None])).all(), "labels not monotone"
    e = float(Us[np.arange(n), lab].sum())
    assert abs(e - flujo) <= 1e-6 * max(1.0, flujo) + 1e-3, f"energy {e} != flow {flujo}"
    assert (np.abs(lab[pi].astype(int) - lab[pj]) <= cap).all() and lab.min() >= 0 and lab.max() <= K
    dt = np.int8 if NL <= 127 else np.int32
    return CutResult(lab.astype(dt), e, float(flujo), pi, pj)
