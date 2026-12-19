"""The Ishikawa cut against exhaustive enumeration on small masked grids."""
import itertools

import numpy as np
import pytest

from refina.solver import neighbour_pairs, solve


def brute_force(dom, U, cap):
    pi, pj = neighbour_pairs(dom)
    n, NL = U.shape
    best, arg = np.inf, None
    for lab in itertools.product(range(NL), repeat=n):
        lab = np.array(lab)
        if len(pi) and (np.abs(lab[pi] - lab[pj]) > cap).any():
            continue
        e = U[np.arange(n), lab].sum()
        if e < best - 1e-12:
            best, arg = e, lab
    return best, arg


def energy(U, lab):
    return float(U[np.arange(len(lab)), lab.astype(int)].sum())


@pytest.mark.parametrize("seed", range(150))
def test_cut_equals_brute_force(seed):
    rng = np.random.default_rng(seed)
    H, W = int(rng.integers(1, 3)), int(rng.integers(2, 4))
    dom = rng.random((H, W)) < 0.85
    if not dom.any():
        dom[0, 0] = True
    n = int(dom.sum())
    NL = int(rng.integers(2, 7))
    while NL ** n > 60_000:
        NL -= 1
    cap = int(rng.integers(0, NL + 1))
    U = rng.random((n, NL)).astype(np.float32)
    if seed % 3 == 0:                      # REFINA-like: capped distance to one centre + small pull to the middle
        c = rng.uniform(0, NL - 1, size=n)
        U = (np.minimum(np.abs(np.arange(NL)[None, :] - c[:, None]), 2.0) + 0.01 * np.abs(np.arange(NL) - NL // 2)).astype(np.float32)
    r = solve(dom, U, cap)
    e_bf, _ = brute_force(dom, U.astype(np.float64), cap)
    assert abs(energy(U.astype(np.float64), r.labels) - e_bf) < 1e-5
    pi, pj = neighbour_pairs(dom)
    if len(pi):
        assert np.abs(r.labels[pi].astype(int) - r.labels[pj]).max() <= cap


def test_cap_binds():
    """Two neighbours wanting labels 0 and 6 with cap 2 end up 2 apart."""
    dom = np.ones((1, 2), bool)
    NL = 7
    U = np.stack([np.arange(NL), NL - 1 - np.arange(NL)]).astype(np.float32)   # node 0 wants 0, node 1 wants 6
    r = solve(dom, U, cap=2)
    assert int(r.labels[1]) - int(r.labels[0]) == 2


def test_default_grid_runs():
    rng = np.random.default_rng(1)
    dom = np.ones((30, 40), bool); dom[10:15, 5:20] = False
    U = rng.random((int(dom.sum()), 21)).astype(np.float32)
    r = solve(dom, U, cap=2)
    pi, pj = neighbour_pairs(dom)
    assert np.abs(r.labels[pi].astype(int) - r.labels[pj]).max() <= 2
