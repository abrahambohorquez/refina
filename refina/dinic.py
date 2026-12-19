"""Dinic's maximum-flow algorithm with float64 capacities, compiled with numba (MIT, part of REFINA).

Arcs are stored in CSR order by tail, each with its paired reverse arc. After the max-flow, the source side
returned is the complement of the nodes that can still reach the sink in the residual graph, i.e. the largest
minimum-cut source set. That set is unique for a given graph, so with exact arithmetic every max-flow algorithm
returns the same cut.
"""
from __future__ import annotations

import numpy as np

try:
    import numba
    _njit = numba.njit(cache=True, nogil=True)
    HAVE_NUMBA = True
except ImportError:          # pragma: no cover
    numba = None
    HAVE_NUMBA = False

    def _njit(f):
        return f


@_njit
def _bfs_levels(start, head, cap, level, queue, S, T, tol):
    level[:] = -1
    level[S] = 0
    qh = 0; qt = 0
    queue[qt] = S; qt += 1
    while qh < qt:
        u = queue[qh]; qh += 1
        if level[T] >= 0 and level[u] >= level[T]:
            break                                   # deeper nodes cannot lie on a shortest S-T path
        for a in range(start[u], start[u + 1]):
            v = head[a]
            if level[v] < 0 and cap[a] > tol:
                level[v] = level[u] + 1
                queue[qt] = v; qt += 1
    return level[T] >= 0


@_njit
def _blocking_flow(start, head, cap, rev, level, it, path_arc, S, T, tol):
    """Iterative DFS with current-arc pointers. Returns the flow pushed in this phase."""
    total = 0.0
    depth = 0
    u = S
    while True:
        if u == T:
            # bottleneck along the path
            b = np.inf
            for d in range(depth):
                c = cap[path_arc[d]]
                if c < b:
                    b = c
            first_sat = -1
            for d in range(depth):
                a = path_arc[d]
                cap[a] -= b
                cap[rev[a]] += b
                if first_sat < 0 and cap[a] <= tol:
                    first_sat = d
            total += b
            depth = first_sat                       # restart from the tail of the first saturated arc
            u = S if depth == 0 else head[path_arc[depth - 1]]
            continue
        advanced = False
        while it[u] < start[u + 1]:
            a = it[u]
            v = head[a]
            if cap[a] > tol and level[v] == level[u] + 1:
                path_arc[depth] = a; depth += 1
                u = v
                advanced = True
                break
            it[u] += 1
        if not advanced:
            if u == S:
                break
            level[u] = -1                           # dead end: never visit again in this phase
            depth -= 1
            u = S if depth == 0 else head[path_arc[depth - 1]]
            it[u] += 1
    return total


@_njit
def _maxflow(start, head, cap, rev, S, T, tol):
    N = len(start) - 1
    level = np.empty(N, np.int64); queue = np.empty(N, np.int64)
    it = np.empty(N, np.int64); path_arc = np.empty(N, np.int64)
    flow = 0.0
    while _bfs_levels(start, head, cap, level, queue, S, T, tol):
        for i in range(N):
            it[i] = start[i]
        flow += _blocking_flow(start, head, cap, rev, level, it, path_arc, S, T, tol)
    return flow


@_njit
def _reaches_sink(start, head, cap, rev, T, tol):
    """Nodes from which T is reachable in the residual graph (backward BFS from T)."""
    N = len(start) - 1
    seen = np.zeros(N, np.bool_); queue = np.empty(N, np.int64)
    seen[T] = True; queue[0] = T; qh = 0; qt = 1
    while qh < qt:
        v = queue[qh]; qh += 1
        for b in range(start[v], start[v + 1]):
            u = head[b]
            if not seen[u] and cap[rev[b]] > tol:   # arc u -> v has residual capacity
                seen[u] = True
                queue[qt] = u; qt += 1
    return seen


def build_csr(src, dst, cap_fwd, cap_rev, N):
    """Arc arrays (start, head, cap, rev) for N nodes from paired arcs src->dst (cap_fwd) / dst->src (cap_rev)."""
    E = len(src)
    tail = np.concatenate([src, dst]).astype(np.int64)
    head = np.concatenate([dst, src]).astype(np.int64)
    cap = np.concatenate([cap_fwd, cap_rev]).astype(np.float64)
    order = np.argsort(tail, kind="stable")
    pos = np.empty(2 * E, np.int64); pos[order] = np.arange(2 * E)
    partner = np.concatenate([np.arange(E, 2 * E), np.arange(E)])
    rev = pos[partner[order]]
    start = np.zeros(N + 1, np.int64)
    np.add.at(start, tail + 1, 1)
    start = np.cumsum(start)
    return start, head[order], cap[order], rev


def min_cut(src, dst, cap_fwd, cap_rev, N, S, T, tol):
    """Max-flow value and boolean source side (largest min-cut source set) of an N-node graph."""
    if not HAVE_NUMBA:
        raise ImportError("the 'dinic' solver needs numba (pip install numba)")
    start, head, cap, rev = build_csr(src, dst, cap_fwd, cap_rev, N)
    flow = _maxflow(start, head, cap, rev, S, T, tol)
    return float(flow), ~_reaches_sink(start, head, cap, rev, T, tol)
