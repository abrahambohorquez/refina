"""Exact minimisation of  sum_p U_p(l_p)  s.t. |l_p - l_q| <= cap  for 4-neighbours p, q on a masked 2D grid.

Ishikawa construction (Ishikawa 2003; Li, Wu, Chen and Sonka 2006). Each node p with K + 1 labels gets K graph
nodes "l_p >= k", k = 1..K. Column edges carry the unary (minus its per-node minimum); infinite reverse edges keep
each column monotone; the hard cap is the pair of infinite edges  [l_p >= k] -> [l_q >= k - cap]  and the symmetric
one. The label is the number of graph nodes of the column on the source side.

Max-flow back ends:

- ``"dinic"`` (default): Dinic's algorithm with float64 capacities, part of this package (``refina.dinic``, numba).
  The source side is the largest minimum-cut source set (every node that cannot reach the sink in the residual
  graph), which is unique for a given graph.
- ``"mbk"``: Boykov-Kolmogorov, ``mbk_r.h`` of Jensen and Jeppesen (MIT), float64 capacities, through the optional
  compiled extension ``refina._mbk_ext``. If the extension is not built, requesting it raises ``ImportError``; there
  is no silent fallback. The cut is a minimum cut but not always the same one as Dinic's when there are ties.
- ``"pymaxflow"``: PyMaxflow (Boykov-Kolmogorov, GPL), float capacities. Optional: imported only when requested,
  not a dependency of this package.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SOLVERS = ("dinic", "mbk", "pymaxflow")
TOL = 0.0                 # dinic: an arc is usable while its residual capacity is > TOL (exact float64 test)


def instance_inf(Us: np.ndarray) -> float:
    """"Infinite" capacity of one instance: 10 x (sum of the finite capacities) + 1, so that no minimum cut can
    pay for an infinite arc and the value is never larger than the instance needs (float64 precision)."""
    tot = float(np.sum(Us, dtype=np.float64))
    if not np.isfinite(tot) or (Us < 0).any():
        raise ValueError("unary costs must be finite and, after the per-node shift, non-negative")
    return 10.0 * tot + 1.0


@dataclass
class CutResult:
    labels: np.ndarray       # (n,) int, in the row-major order of the domain mask
    energy: float            # sum of the shifted float unary at the solution (= max-flow value)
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


def energy(U: np.ndarray, labels: np.ndarray) -> float:
    """Float energy sum_p U_p(l_p) (no pairwise term: the cap is a hard constraint)."""
    U = np.asarray(U, np.float64)
    return float(U[np.arange(len(labels)), np.asarray(labels, np.int64)].sum())


def _constraint_edges(pi, pj, K, cap):
    ks = np.arange(cap + 1, K + 1)                 # [l_x >= k] => [l_y >= k - cap], node index k - 1
    out = []
    if len(ks) and len(pi):
        for x, y in ((pi, pj), (pj, pi)):
            out.append(((x[:, None] * K + (ks - 1)[None, :]).ravel(), (y[:, None] * K + (ks - 1 - cap)[None, :]).ravel()))
    return out


def _labels_from_source_side(fuente, n, K):
    f = fuente.reshape(n, K)
    lab = f.sum(1)
    assert (f == (np.arange(K)[None, :] < lab[:, None])).all(), "labels not monotone"
    return lab


def _solve_pymaxflow(Us, n, K, pi, pj, cap, INF, extra=None):
    import maxflow                                  # optional (GPL); only on request
    n_extra = 0 if extra is None else len(extra["arcs"][0])
    g = maxflow.Graph[float](n * K, n * (K - 1) + 2 * len(pi) * max(K - cap, 0) + n_extra)
    g.add_nodes(n * K)
    base = np.arange(n, dtype=np.int64) * K
    g.add_grid_tedges(base, Us[:, 0], np.zeros(n))
    g.add_grid_tedges(base + K - 1, np.zeros(n), Us[:, K])
    ci = (base[:, None] + np.arange(K - 1)[None, :]).ravel()
    g.add_edges(ci, ci + 1, Us[:, 1:K].ravel(), np.full(ci.size, INF))
    for src, dst in _constraint_edges(pi, pj, K, cap):
        g.add_edges(src, dst, np.full(src.size, INF), np.zeros(src.size))
    if extra is not None:                           # REFINA-K separation arcs (see refina_k.py)
        big = extra["big"]; a, b = extra["arcs"]
        if len(a):
            g.add_edges(a, b, np.full(len(a), big), np.zeros(len(a)))
        if len(extra["source"]):
            g.add_grid_tedges(extra["source"], np.full(len(extra["source"]), big), np.zeros(len(extra["source"])))
        if len(extra["sink"]):
            g.add_grid_tedges(extra["sink"], np.zeros(len(extra["sink"])), np.full(len(extra["sink"]), big))
    flujo = g.maxflow()
    seg = g.get_grid_segments(np.arange(n * K, dtype=np.int64))   # True = sink side
    return _labels_from_source_side(~seg, n, K), float(flujo)


def _build_graph(Us, n, K, pi, pj, cap, INF, extra=None):
    """Edge list of the Ishikawa graph: (src, dst, cap_fwd, cap_rev, n_nodes, S, T), zero-capacity arcs dropped.

    `extra` (REFINA-K only): dict with ``arcs`` = (a, b) graph-node ids of arcs a -> b, ``source`` / ``sink`` = graph-node
    ids with an arc S -> v / v -> T, and ``big`` = their finite capacity. None for the plain solve."""
    N = n * K; S, T = N, N + 1
    base = np.arange(n, dtype=np.int64) * K
    ci = (base[:, None] + np.arange(K - 1)[None, :]).ravel()
    parts = [(np.full(n, S), base, Us[:, 0], np.zeros(n)),            # source -> [l >= 1]: cost of label 0
             (base + K - 1, np.full(n, T), Us[:, K], np.zeros(n)),    # [l >= K] -> sink: cost of label K
             (ci, ci + 1, Us[:, 1:K].ravel(), np.full(ci.size, INF))]  # column: cost of label k / monotone
    for a, b in _constraint_edges(pi, pj, K, cap):
        parts.append((a, b, np.full(a.size, INF), np.zeros(a.size)))
    if extra is not None:
        big = extra["big"]; a, b = extra["arcs"]
        parts.append((a, b, np.full(len(a), big), np.zeros(len(a))))
        v = extra["source"]; parts.append((np.full(len(v), S), v, np.full(len(v), big), np.zeros(len(v))))
        v = extra["sink"]; parts.append((v, np.full(len(v), T), np.full(len(v), big), np.zeros(len(v))))
    src, dst, cf, cr = (np.concatenate([p[i] for p in parts]) for i in range(4))
    keep = (cf > 0) | (cr > 0)
    return src[keep], dst[keep], cf[keep], cr[keep], N + 2, S, T


def _solve_dinic(Us, n, K, pi, pj, cap, INF, extra=None):
    from .dinic import min_cut
    src, dst, cf, cr, nn, S, T = _build_graph(Us, n, K, pi, pj, cap, INF, extra)
    flujo, fuente = min_cut(src, dst, cf, cr, nn, S, T, TOL)
    return _labels_from_source_side(fuente[:n * K], n, K), flujo


def _solve_mbk(Us, n, K, pi, pj, cap, INF, extra=None):
    try:
        from . import _mbk_ext
    except ImportError as e:
        raise ImportError("solver 'mbk' needs the compiled extension refina._mbk_ext, which is not built in this "
                          "installation (it needs a C++ compiler and pybind11 at install time; reinstall with "
                          "`pip install .` after installing them). Use solver='dinic' instead.") from e
    src, dst, cf, cr, nn, S, T = _build_graph(Us, n, K, pi, pj, cap, INF, extra)
    flujo, fuente = _mbk_ext.min_cut(src, dst, cf, cr, nn, S, T)
    return _labels_from_source_side(fuente[:n * K], n, K), float(flujo)


def solve(dom: np.ndarray, U: np.ndarray, cap: int = 2, solver: str = "dinic") -> CutResult:
    """dom (H, W) bool; U (n, NL) unary in row-major order of dom; cap = max label difference between neighbours.

    Raises AssertionError if the cut is not monotone, violates the cap, or its energy differs from the flow.
    """
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}")
    n = int(dom.sum()); NL = U.shape[1]; K = NL - 1
    assert U.shape[0] == n, (U.shape, n)
    pi, pj = neighbour_pairs(dom)
    dt = np.int8 if NL <= 127 else np.int32
    if n == 0 or K == 0:
        return CutResult(np.zeros(n, dt), 0.0, 0.0, pi, pj)
    Us = (U - U.min(1, keepdims=True)).astype(np.float64)
    fn = {"dinic": _solve_dinic, "mbk": _solve_mbk, "pymaxflow": _solve_pymaxflow}[solver]
    lab, flujo = fn(Us, n, K, pi, pj, cap, instance_inf(Us))
    e = float(Us[np.arange(n), lab].sum())
    assert abs(e - flujo) <= 1e-6 * max(1.0, flujo) + 1e-3, f"energy {e} != flow {flujo}"
    assert (np.abs(lab[pi].astype(int) - lab[pj]) <= cap).all() and lab.min() >= 0 and lab.max() <= K
    return CutResult(lab.astype(dt), e, flujo, pi, pj)
