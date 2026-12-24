"""REFINA-K: joint solve of neighbouring windings against exhaustive enumeration, the plain solver, and an end-to-end case."""
import itertools

import numpy as np
import pytest
import zarr

from refina.cli import main
from refina.refina_k import FRAC, block_window, separation, solve_block, solve_joint
from refina.solver import neighbour_pairs, solve

SL5 = np.arange(-1.0, 1.01, 0.5)          # 5 labels, d = -1 .. 1
LF5 = 2                                    # index of d = 0


def _sep(dp, dq, t, nm):
    """s of the REFINA-K definition, written out directly (independent of refina_k.separation)."""
    return np.sign(t) * (t + (dq - dp * nm) / nm)


def _brute(Us, pairs, SL, cap, lfijo, n_per, n_wind):
    """Exhaustive minimum of the shifted unary s.t. cap inside each winding row and every separation requirement."""
    n = n_per * n_wind
    nl = len(SL)
    allab = np.array(list(itertools.product(range(nl), repeat=n)))
    ok = np.ones(len(allab), bool)
    for w in range(n_wind):                                   # each winding is a 1 x n_per row
        for k in range(n_per - 1):
            ok &= np.abs(allab[:, w * n_per + k] - allab[:, w * n_per + k + 1]) <= cap
    for p, q, t, nm, c in pairs:
        dp = SL[allab[:, p]]
        dq = SL[allab[:, q]] if q >= 0 else np.full(len(allab), SL[lfijo])
        ok &= _sep(dp, dq, t, nm) >= c - 1e-9
    if not ok.any():
        return None
    U = np.concatenate(Us); U = U - U.min(1, keepdims=True)
    E = U[np.arange(n)[None, :], allab[ok]].sum(1)
    i = int(np.argmin(E))
    return allab[ok][i], float(E[i])


def test_joint_equals_bruteforce():
    """2 windings x 3 nodes x 5 labels: labels of the joint solver = optimum of the enumeration (with partners held at d = 0 too)."""
    rng = np.random.default_rng(20261223)
    doms = [np.ones((1, 3), bool)] * 2
    checked = 0
    for case in range(120):
        Us = [rng.uniform(0, 3, (3, len(SL5))) for _ in range(2)]
        pairs = []
        for k in range(3):
            q = 3 + k if not (case % 3 == 0 and k == 2) else -1
            t = rng.choice([-1, 1]) * rng.uniform(0.2, 3.0); nm = rng.uniform(0.7, 1.0); c = rng.uniform(0.3, 2.0)
            pairs.append((k, q, t, nm, c))
        P = tuple(np.array([d[i] for d in pairs]) for i in range(5))
        bf = _brute(Us, pairs, SL5, 1, LF5, 3, 2)
        if bf is None:
            continue
        r = solve_joint(doms, Us, [P], SL5, cap=1, lfijo=LF5)
        np.testing.assert_array_equal(r.labels, bf[0])
        assert abs(r.energy - bf[1]) < 1e-6 and abs(r.flow - r.energy) < 1e-6 and r.n_infeasible == 0
        checked += 1
    assert checked >= 60, checked


def test_disabled_equals_plain_solver():
    rng = np.random.default_rng(7)
    doms, Us = [], []
    for _ in range(3):
        d = rng.random((6, 7)) < 0.9; d[0, 0] = True
        doms.append(d); Us.append(rng.uniform(0, 5, (int(d.sum()), 21)).astype(np.float32))
    SL = -5.0 + 0.5 * np.arange(21)
    r = solve_joint(doms, Us, [], SL, cap=2, lfijo=10)
    for k, (d, U) in enumerate(zip(doms, Us)):
        np.testing.assert_array_equal(r.labels[r.offsets[k]:r.offsets[k + 1]], solve(d, U, 2).labels)
    # through solve_block without partner constraints
    ds = {0: doms[0], 1: doms[1], 2: doms[2]}; us = {0: Us[0], 1: Us[1], 2: Us[2]}
    res, info = solve_block(1, [0, 1, 2], ds, us, {}, {}, SL, use_pairs=False)
    np.testing.assert_array_equal(res.labels, solve(doms[1], Us[1], 2).labels)
    assert info["constraints"] == 0 and info["violated_in_block"] == 0


def test_plain_violates_joint_does_not():
    """One node per winding; the unaries pull the node of w to d = +2 and the partner stays at 0: the plain solve gives s = 1 < c = 2."""
    SL = -2.0 + 0.5 * np.arange(9); lf = 4
    dom = np.ones((1, 1), bool)
    k = np.arange(9)                                     # small slopes break ties between equal-cost labels
    Up = (5.0 + 0.2 * (8 - k))[None, :]; Up[0, 8] = 0.0   # wants d = +2
    Uq = (5.0 + 0.1 * np.abs(k - 4))[None, :]; Uq[0, 4] = 0.0   # wants d = 0
    t, nm, c = 3.0, 1.0, 2.0
    pair = (np.array([0]), np.array([1]), np.array([t]), np.array([nm]), np.array([c]))
    plain = [solve(dom, U, 2).labels[0] for U in (Up, Uq)]
    s_plain = separation(np.array([plain[0]]), np.array([plain[1]]), np.array([t]), np.array([nm]), SL, lf)[0]
    assert s_plain < c
    r = solve_joint([dom, dom], [Up, Uq], [pair], SL, cap=8, lfijo=lf)
    s_joint = separation(r.labels[:1], r.labels[1:], np.array([t]), np.array([nm]), SL, lf)[0]
    assert s_joint >= c - 1e-9 and r.n_infeasible == 0
    bf = _brute([Up, Uq], [(0, 1, t, nm, c)], SL, 8, lf, 1, 2)
    np.testing.assert_array_equal(r.labels, bf[0])
    assert r.flow - r.energy < 1e-6          # satisfied with no BIG paid


def test_block_window():
    assert block_window(0, 5) == [0, 1, 2] and block_window(2, 5) == [1, 2, 3] and block_window(4, 5) == [2, 3, 4]
    assert block_window(1, 2) == [0, 1]


# ---------------------------------------------------------------- end to end through the CLI
SHAPE = (80, 80, 100); X0 = 50.0


def _volume(path):
    z = zarr.open(str(path), mode="w", shape=SHAPE, chunks=(32, 32, 32), dtype="u1")
    a = np.zeros(SHAPE, np.uint8); a[:, :, 49:52] = 255
    z[:] = a
    return str(path)


def _mesh(path, off):
    from refina.tifxyz import write_tifxyz
    R = C = 15
    r, c = np.meshgrid(np.arange(R), np.arange(C), indexing="ij")
    P = np.stack([np.full(r.shape, X0 + off), 10.0 + 4.0 * c, 10.0 + 4.0 * r], -1).astype(np.float32)
    write_tifxyz(str(path), P, {"format": "tifxyz", "scale": [0.25, 0.25], "bbox": [[0, 0, 0], [1, 1, 1]]})


def test_cli_joint_keeps_windings_apart(tmp_path):
    """Two windings 1.5 voxels apart, both nearest to the one sheet: plain REFINA stacks them, --joint keeps s >= 0.5 x 1.5."""
    vol = _volume(tmp_path / "m7.zarr")
    _mesh(tmp_path / "in" / "w001", 2.0); _mesh(tmp_path / "in" / "w002", 3.5)
    SL = -5.0 + 0.5 * np.arange(21)
    d = {}
    for mode, extra in (("plain", []), ("joint", ["--joint"])):
        assert main(["--tifxyz", str(tmp_path / "in"), "--m7", vol, "--out", str(tmp_path / mode), "--nproc", "1",
                     "--save-labels", str(tmp_path / ("L" + mode))] + extra) == 0
        L1 = np.load(tmp_path / ("L" + mode) / "w001.npy"); L2 = np.load(tmp_path / ("L" + mode) / "w002.npy")
        assert (L1 >= 0).all() and (L2 >= 0).all()
        d[mode] = 1.5 - SL[L2] + SL[L1]             # s = sign(t) (t + d_q - d_p), t = -1.5, n = m = -x
    assert d["plain"].min() < FRAC * 1.5 - 0.25
    assert d["joint"].min() >= FRAC * 1.5 - 1e-9


def test_requirement_is_soft_and_violations_are_counted():
    """When satisfying s >= c costs more than BIG the solver violates it, pays BIG, and the count is reported."""
    SL = -2.0 + 0.5 * np.arange(9); lf = 4
    dom = np.ones((1, 1), bool)
    Up = np.full((1, 9), 5000.0); Up[0, 8] = 0.0        # only d = +2 is cheap
    Uq = np.full((1, 9), 5000.0); Uq[0, 4] = 0.0        # only d = 0 is cheap; s = 3 + 0 - 2 = 1 < c = 2
    partners = {0: dict(ok=np.array([True]), q=np.array([0]), t=np.array([3.0]), nm=np.array([1.0]),
                        Sl=np.array([2.0 / FRAC], np.float32))}
    res, info = solve_block(0, [0, 1], {0: dom, 1: dom}, {0: Up, 1: Uq}, partners, {0: 1}, SL, cap=8, lfijo=lf)
    assert res.labels[0] == 8                                   # violated, not moved to satisfy
    assert info["constraints"] == 1 and info["violated_in_block"] == 1 and info["infeasible"] == 0
    assert info["big_arcs_paid"] >= 1
    assert abs(info["flow_minus_energy"] - info["big_arcs_paid"] * 1e3) < 1e-6
    # with a cheap enough alternative (unary gap < BIG) it is met instead
    Up2 = np.full((1, 9), 500.0); Up2[0, 8] = 0.0
    res2, info2 = solve_block(0, [0, 1], {0: dom, 1: dom}, {0: Up2, 1: Uq}, partners, {0: 1}, SL, cap=8, lfijo=lf)
    assert info2["violated_in_block"] == 0 and info2["big_arcs_paid"] == 0
