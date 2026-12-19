"""Unary cost of REFINA from a stack of binary-prediction samples along the normal.

For every node, the stack is split into runs of consecutive samples >= `threshold`. A run counts if it does
not touch either end of the sampling window, is at most `max_run` voxels long and has positive mass; its
medial axis is the mass-weighted centroid of the samples in it. The unary of label s (a displacement in
voxels) is

    U(s) = min(distance from s to the nearest run centroid, dist_cap) + eps * |s|

so a node with no run has a flat unary (dist_cap) plus the small pull towards s = 0.
"""
from __future__ import annotations

import numpy as np

DIST_CAP, EPS, THRESHOLD, MAX_RUN = 6.0, 0.01, 0.5, 8.0


def label_values(start: float = -5.0, stop: float = 5.0, step: float = 0.5) -> np.ndarray:
    """Displacements (voxels) of the labels, start..stop inclusive. Default: 21 labels -5 .. +5."""
    nl = int(round((stop - start) / step)) + 1
    return (start + step * np.arange(nl)).astype(np.float32)


def parse_labels(spec: str) -> np.ndarray:
    a, b, c = (float(x) for x in spec.split(":"))
    return label_values(a, b, c)


def runs(stack, offsets, sample_step: float = 0.5, threshold: float = THRESHOLD, max_run: float = MAX_RUN):
    """Runs with profile >= threshold that do not touch the window border and are <= max_run voxels.

    Returns (row, centroid in voxels along the normal)."""
    OF = np.asarray(offsets, np.float32)
    pr = stack.astype(np.float32)
    b = pr >= threshold
    n, L = b.shape
    pad = np.zeros((n, L + 2), np.int8); pad[:, 1:-1] = b
    dif = np.diff(pad, axis=1)
    rs, cs = np.nonzero(dif == 1); re_, ce = np.nonzero(dif == -1)
    assert (rs == re_).all()
    w = pr * b
    cw0 = np.concatenate([np.zeros((n, 1), np.float32), np.cumsum(w, 1)], 1)
    cw1 = np.concatenate([np.zeros((n, 1), np.float32), np.cumsum(w * OF[None, :], 1)], 1)
    peso = cw0[rs, ce] - cw0[rs, cs]; mom = cw1[rs, ce] - cw1[rs, cs]
    ok = (cs > 0) & (ce < L) & ((ce - cs) * sample_step <= max_run) & (peso > 0)
    return rs[ok], (mom[ok] / peso[ok]).astype(np.float32)


def unary(stack, offsets, labels=None, dist_cap: float = DIST_CAP, eps: float = EPS, sample_step: float = 0.5,
          threshold: float = THRESHOLD, max_run: float = MAX_RUN):
    """(n, n_labels) float32 unary and (n,) number of runs per node."""
    SL = label_values() if labels is None else np.asarray(labels, np.float32)
    n = len(stack); NL = len(SL)
    dist = np.full((n, NL), dist_cap, np.float32)
    r, c = runs(stack, offsets, sample_step, threshold, max_run)
    for a in range(0, len(r), 2_000_000):
        rr, cc = r[a:a + 2_000_000], c[a:a + 2_000_000]
        dd = np.minimum(np.abs(SL[None, :] - cc[:, None]), dist_cap)
        np.minimum.at(dist, rr, dd)
    return dist + eps * np.abs(SL)[None, :], np.bincount(r, minlength=n)
