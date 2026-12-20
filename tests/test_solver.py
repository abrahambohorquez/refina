"""The Ishikawa cut against exhaustive enumeration on small masked grids, for both max-flow back ends."""
import importlib.util
import itertools

import numpy as np
import pytest

from refina.solver import neighbour_pairs, solve

HAVE_MBK = importlib.util.find_spec("refina._mbk_ext") is not None
SOLVERS = ["dinic"] + (["mbk"] if HAVE_MBK else []) + (["pymaxflow"] if importlib.util.find_spec("maxflow") else [])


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


def _case(seed, decimals):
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
    U = rng.random((n, NL))
    if seed % 3 == 0:                      # REFINA-like: capped distance to one centre + small pull to the middle
        c = rng.uniform(0, NL - 1, size=n)
        U = np.minimum(np.abs(np.arange(NL)[None, :] - c[:, None]), 2.0) + 0.01 * np.abs(np.arange(NL) - NL // 2)
    if decimals is not None:
        U = U.round(decimals)
    return dom, U.astype(np.float32), cap


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(150))
def test_cut_equals_brute_force(seed, solver):
    """Unary rounded to 3 decimals (exact ties are common): every back end must reach the exact optimum."""
    dom, U, cap = _case(seed, decimals=3)
    U64 = U.astype(np.float64).round(3)
    r = solve(dom, U64, cap, solver=solver)
    e_bf, _ = brute_force(dom, U64, cap)
    assert abs(energy(U64, r.labels) - e_bf) < 1e-9
    pi, pj = neighbour_pairs(dom)
    if len(pi):
        assert np.abs(r.labels[pi].astype(int) - r.labels[pj]).max() <= cap


@pytest.mark.parametrize("seed", range(150, 300))
def test_dinic_exact_on_float_unary(seed):
    """Arbitrary float unary: the float64 Dinic cut reaches the exact optimum."""
    dom, U, cap = _case(seed, decimals=None)
    U64 = U.astype(np.float64)
    r = solve(dom, U64, cap, solver="dinic")
    e_bf, _ = brute_force(dom, U64, cap)
    assert abs(energy(U64, r.labels) - e_bf) < 1e-9


@pytest.mark.parametrize("solver", SOLVERS)
def test_cap_binds(solver):
    """Two neighbours wanting labels 0 and 6 with cap 2 end up 2 apart."""
    dom = np.ones((1, 2), bool)
    NL = 7
    U = np.stack([np.arange(NL), NL - 1 - np.arange(NL)]).astype(np.float32)   # node 0 wants 0, node 1 wants 6
    r = solve(dom, U, cap=2, solver=solver)
    assert int(r.labels[1]) - int(r.labels[0]) == 2


@pytest.mark.parametrize("solver", SOLVERS)
def test_default_grid_runs(solver):
    rng = np.random.default_rng(1)
    dom = np.ones((30, 40), bool); dom[10:15, 5:20] = False
    U = rng.random((int(dom.sum()), 21)).astype(np.float32)
    r = solve(dom, U, cap=2, solver=solver)
    pi, pj = neighbour_pairs(dom)
    assert np.abs(r.labels[pi].astype(int) - r.labels[pj]).max() <= 2


def test_backends_agree_on_grid():
    """Unary rounded to 3 decimals: same optimal energy from both back ends on a 30 x 40 grid."""
    if "pymaxflow" not in SOLVERS:
        pytest.skip("PyMaxflow not installed")
    rng = np.random.default_rng(2)
    dom = np.ones((30, 40), bool)
    c = rng.uniform(0, 20, size=int(dom.sum()))
    U = (np.minimum(np.abs(np.arange(21)[None, :] - c[:, None]), 12) + 0.02 * np.abs(np.arange(21) - 10)).round(3)
    b = solve(dom, U, 2, "pymaxflow"); c = solve(dom, U, 2, "dinic")
    assert abs(c.energy - b.energy) < 1e-6   # many exact ties: energies only


def test_dinic_matches_pymaxflow_labels():
    """Continuous float32 unary (few exact ties): the float64 Dinic labels equal PyMaxflow's."""
    if "pymaxflow" not in SOLVERS:
        pytest.skip("PyMaxflow not installed")
    rng = np.random.default_rng(3)
    H, W = 120, 90
    yy, xx = np.mgrid[0:H, 0:W]
    c = 10 + 6 * np.sin(yy / 30) * np.cos(xx / 25) + rng.normal(0, 1.5, (H, W))
    d = np.minimum(np.abs(np.arange(21)[None, :] - c.ravel()[:, None]) * 0.5, 6.0)
    d[rng.random(H * W) > 0.66] = 6.0
    U = (d + 0.01 * np.abs(-5 + 0.5 * np.arange(21))[None, :]).astype(np.float32)
    dom = np.ones((H, W), bool)
    np.testing.assert_array_equal(solve(dom, U, 2, "dinic").labels, solve(dom, U, 2, "pymaxflow").labels)


def test_default_path_does_not_import_pymaxflow():
    """The default (dinic) path must not import PyMaxflow."""
    import os
    import subprocess
    import sys
    code = ("import sys, numpy as np; from refina.cli import main; from refina.solver import solve; "
            "solve(np.ones((2, 3), bool), np.random.default_rng(0).random((6, 5)), 1); "
            "print('maxflow' in sys.modules)")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


@pytest.mark.parametrize("seed", range(40))
def test_mbk_matches_dinic_random(seed):
    """mbk and Dinic: same cut value and same labelling energy on random masked grids (labels may differ at ties)."""
    if not HAVE_MBK:
        pytest.skip("compiled extension refina._mbk_ext not built")
    rng = np.random.default_rng(1000 + seed)
    H, W = int(rng.integers(2, 25)), int(rng.integers(2, 25))
    dom = rng.random((H, W)) < 0.85
    dom[0, 0] = True
    n = int(dom.sum()); NL = int(rng.integers(2, 22)); cap = int(rng.integers(0, 4))
    U = rng.random((n, NL))
    if seed % 2:
        U = U.round(2)                                  # many exact ties
    a = solve(dom, U, cap, solver="dinic"); b = solve(dom, U, cap, solver="mbk")
    assert abs(a.flow - b.flow) <= 1e-9 * max(1.0, a.flow)
    assert abs(energy(U, a.labels) - energy(U, b.labels)) <= 1e-9 * max(1.0, a.flow)


def test_mbk_without_extension_raises(monkeypatch):
    """Requesting mbk when the extension is missing is an error, never a silent fallback to another back end."""
    import sys
    import refina
    monkeypatch.setitem(sys.modules, "refina._mbk_ext", None)
    monkeypatch.delattr(refina, "_mbk_ext", raising=False)     # the attribute set by an earlier successful import
    with pytest.raises(ImportError, match="_mbk_ext"):
        solve(np.ones((2, 2), bool), np.random.default_rng(0).random((4, 4)), 1, solver="mbk")


@pytest.mark.parametrize("solver", SOLVERS)
def test_large_unary_values_keep_the_cap_hard(solver):
    """With cap 0 the nodes must agree. Unary costs of ~5e9 per end node would make a fixed INF of 1e9 cheaper to
    violate than to obey; INF is computed per instance, so the constraint stays hard."""
    dom = np.ones((1, 6), bool)
    NL = 5
    U = np.zeros((6, NL))
    U[0] = 5e9 * np.arange(NL)[::-1] / (NL - 1)         # node 0 wants label NL-1
    U[5] = 5e9 * np.arange(NL) / (NL - 1)               # node 5 wants label 0
    r = solve(dom, U, cap=0, solver=solver)
    assert len(set(r.labels.tolist())) == 1
    assert abs(energy(U, r.labels) - 5e9) <= 1e-6 * 5e9


def test_instance_inf_bounds_every_finite_cut():
    from refina.solver import instance_inf
    Us = np.random.default_rng(0).random((50, 8)) * 1e6
    assert instance_inf(Us) > 10 * Us.sum()
    with pytest.raises(ValueError):
        instance_inf(np.array([[0.0, np.inf]]))
    with pytest.raises(ValueError):
        solve(np.ones((1, 2), bool), np.array([[0.0, np.nan], [0.0, 1.0]]), 1)
