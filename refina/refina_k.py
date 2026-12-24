"""REFINA-K: neighbouring windings solved jointly in one Ishikawa graph, with a minimum separation between them.

Plain REFINA solves each surface on its own, so two neighbouring windings can be pulled onto the same sheet. REFINA-K
puts K = 3 consecutive windings in one graph (the central one is kept) and adds, for every node p of winding w with a
partner q on winding w + 1, the requirement

    s(p) >= c(p),   s = sign(t) * (t + (d_q - d_p * (n.m)) / (n.m)),   c(p) = 0.5 * S_loc(p)

where d_p, d_q are the displacements along the (fixed) normals, n and m are the normals at p and q, and t is the signed
distance from p to the tangent plane of w + 1 at q, measured along n, in the input surfaces. S_loc(p) is the median
of |t| over the 8 x 8 tile of the refined grid that contains p (tiles with fewer than 16 partnered nodes give no
constraint). s is the distance, along n, between p moved and the plane of w + 1 moved. Each requirement is a set of
implications [l_p >= i] => [l_q >= j(i)] between graph nodes of the Ishikawa construction; they are added as arcs of
finite capacity BIG = 1e3: the requirement is a SOFT penalty of BIG per violated implication, not a hard constraint.
The solver violates it wherever the unary saving exceeds the penalty (and when it cannot be met at all). The number of
violated requirements is reported per block (``violated_in_block``, counted directly on the labels; and
``big_arcs_paid`` = (flow - energy) / BIG, the penalty actually paid, which can exceed the direct count when one node
breaks several implications).

A partner q that lies outside the solved domain of its winding is held at the label ``lfijo`` (d = 0). The
neighbour cap and the unary are those of the plain solve, so with no partner pairs the labels equal the plain solve.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .solver import CutResult, SOLVERS, _build_graph, _labels_from_source_side, _solve_dinic, _solve_mbk, \
    _solve_pymaxflow, instance_inf, neighbour_pairs

TOPE = 2          # max |l_p - l_q| between neighbours of the same winding (labels); 1 voxel at step 0.5
LFIJO = 10        # label index of d = 0 for the default labels (-5:5:0.5); used for partners outside the domain
BIG = 1e3         # capacity of a separation arc
TES = 8           # tile side (refined-grid nodes) for S_loc
MINTES = 16       # minimum partnered nodes in a tile
MIN_NM = 0.7      # |n.m| of a valid pair
MAX_Q_DIST = 64.0  # search radius for the partner, voxels
FRAC = 0.5        # c = FRAC * S_loc


# ---------------------------------------------------------------- separation constraints -> Ishikawa implications
def constraints(p, q, t, nm, c, SL, lfijo):
    """Translate s >= c into Ishikawa implications.

    p: global index of the node on winding w; q: global index of its partner on w + 1, or -1 (partner held at d = 0).
    Returns (E, FS, FK, n_infeasible): E = [a_node, a_label, b_node, b_label] (arc [l_a >= a_label] -> [l_b >= b_label]);
    FS = [node, label] forced to the source side ([l_node >= label] = true); FK = [node, label] forced to the sink side.
    """
    nl = len(SL); step = SL[1] - SL[0]
    E = [[], [], [], []]; FS = [[], []]; FK = [[], []]; ninf = 0
    sg = np.sign(t)
    for sig in (1.0, -1.0):
        m = (sg == sig) & (nm > 0)
        if not m.any():
            continue
        pp, qq, tt, nn, cc = p[m], q[m], t[m], nm[m], c[m]
        fixed = qq < 0
        if sig > 0:   # d_q >= nm (c - t + d_p): [l_p >= i] => [l_q >= j(i)]
            req = nn[:, None] * (cc[:, None] - tt[:, None] + SL[None, :])
            J = np.ceil((req - SL[0]) / step - 1e-6).astype(np.int64)
            if fixed.any():                              # q fixed: satisfied while j(i) <= lfijo
                Jf = J[fixed]; bad = Jf > lfijo
                i0 = np.where(bad.any(1), bad.argmax(1), -1)
                ninf += int((i0 == 0).sum())
                s = i0 >= 1; FK[0].append(pp[fixed][s]); FK[1].append(i0[s])
            v = ~fixed
            Jv = J[v]; pv, qv = pp[v], qq[v]
            j0 = Jv[:, 0]; ninf += int((j0 > nl - 1).sum())
            okp = j0 <= nl - 1
            s = okp & (j0 >= 1); FS[0].append(qv[s]); FS[1].append(j0[s])
            for i in range(1, nl):
                ji, jp = Jv[:, i], Jv[:, i - 1]
                new = okp & (ji > jp) & (ji >= 1)
                a = new & (ji <= nl - 1)
                E[0].append(pv[a]); E[1].append(np.full(a.sum(), i)); E[2].append(qv[a]); E[3].append(ji[a])
                b = new & (ji > nl - 1) & (jp <= nl - 1)
                FK[0].append(pv[b]); FK[1].append(np.full(b.sum(), i))
        else:         # d_q <= nm (d_p - c - t): [l_q >= j] => [l_p >= i(j)]
            I = np.ceil((SL[None, :] / nn[:, None] + cc[:, None] + tt[:, None] - SL[0]) / step - 1e-6).astype(np.int64)
            if fixed.any():
                i10 = I[fixed, lfijo]; ninf += int((i10 > nl - 1).sum())
                s = (i10 >= 1) & (i10 <= nl - 1); FS[0].append(pp[fixed][s]); FS[1].append(i10[s])
            v = ~fixed
            Iv = I[v]; pv, qv = pp[v], qq[v]
            i0 = Iv[:, 0]; ninf += int((i0 > nl - 1).sum())
            okp = i0 <= nl - 1
            s = okp & (i0 >= 1); FS[0].append(pv[s]); FS[1].append(i0[s])
            for j in range(1, nl):
                ij, ipv = Iv[:, j], Iv[:, j - 1]
                new = okp & (ij > ipv) & (ij >= 1)
                a = new & (ij <= nl - 1)
                E[0].append(qv[a]); E[1].append(np.full(a.sum(), j)); E[2].append(pv[a]); E[3].append(ij[a])
                b = new & (ij > nl - 1) & (ipv <= nl - 1)
                FK[0].append(qv[b]); FK[1].append(np.full(b.sum(), j))
    cat = lambda L: np.concatenate(L).astype(np.int64) if L and sum(len(x) for x in L) else np.zeros(0, np.int64)
    return [cat(x) for x in E], [cat(x) for x in FS], [cat(x) for x in FK], ninf


def separation(lab_p, lab_q, t, nm, SL, lfijo=LFIJO):
    """s of the formula in the module docstring, for labels lab_p and lab_q (lab_q < 0: partner held at label lfijo)."""
    SL = np.asarray(SL, np.float64)
    dq = np.where(lab_q >= 0, SL[np.maximum(lab_q, 0)], SL[lfijo]); dp = SL[lab_p]
    with np.errstate(all="ignore"):
        return np.sign(t) * (t + (dq - dp * nm) / nm)


# ---------------------------------------------------------------- the joint solve
@dataclass
class JointResult:
    labels: np.ndarray       # (n_total,) int, the windings one after the other, each in row-major order of its mask
    offsets: np.ndarray      # (len(doms) + 1,) start of each winding in `labels`
    energy: float            # sum of the shifted unary at the solution
    flow: float              # max-flow value; flow - energy = BIG x (separation arcs paid for)
    n_infeasible: int        # requirements that cannot be met by any labels (they cost BIG)
    n_arcs: int              # separation arcs added (implications + forced terminals)
    pi: np.ndarray           # within-winding neighbour pairs (global indices)
    pj: np.ndarray


def solve_joint(doms, Us, pairs, SL, cap: int = TOPE, lfijo: int = LFIJO, solver: str = "dinic",
                big: float = BIG) -> JointResult:
    """Joint exact solve of several windings.

    doms: list of (H, W) bool masks; Us: list of (n_k, NL) unaries (row-major order of each mask); pairs: list of tuples
    (p, q, t, nm, c) of equal-length arrays, p and q global indices (windings concatenated in the order of `doms`),
    q = -1 for a partner held at label lfijo; SL: label displacements (voxels); cap: neighbour cap in labels.
    With `pairs` empty the labels are those of the plain solve on each winding.
    """
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}")
    SL = np.asarray(SL, np.float64)
    NL = len(SL); K = NL - 1
    sizes = [int(d.sum()) for d in doms]
    off = np.cumsum([0] + sizes); n = int(off[-1])
    pi, pj = [], []
    for k, dom in enumerate(doms):
        a, b = neighbour_pairs(dom)
        pi.append(a + off[k]); pj.append(b + off[k])
    pi = np.concatenate(pi) if pi else np.zeros(0, np.int64); pj = np.concatenate(pj) if pj else np.zeros(0, np.int64)
    if n == 0 or K == 0:
        return JointResult(np.zeros(n, np.int64), off, 0.0, 0.0, 0, 0, pi, pj)
    U = np.concatenate(Us).astype(np.float64)
    assert U.shape == (n, NL), (U.shape, n, NL)
    Us0 = U - U.min(1, keepdims=True)
    ninf = 0; extra = None; n_arcs = 0
    if pairs:
        P = [np.concatenate([x[i] for x in pairs]) for i in range(5)]
        E, FS, FK, ninf = constraints(P[0].astype(np.int64), P[1].astype(np.int64), P[2], P[3], P[4], SL, lfijo)
        n_arcs = len(E[0]) + len(FS[0]) + len(FK[0])
        extra = dict(arcs=(E[0] * K + E[1] - 1, E[2] * K + E[3] - 1), source=FS[0] * K + FS[1] - 1,
                     sink=FK[0] * K + FK[1] - 1, big=float(big))
    INF = instance_inf(Us0) + 10.0 * big * n_arcs        # still larger than any cut that may pay for a separation arc
    fn = {"dinic": _solve_dinic, "mbk": _solve_mbk, "pymaxflow": _solve_pymaxflow}[solver]
    lab, flow = fn(Us0, n, K, pi, pj, cap, INF, extra)
    lab = lab.astype(np.int64)
    e = float(Us0[np.arange(n), lab].sum())
    assert (np.abs(lab[pi] - lab[pj]) <= cap).all() and lab.min() >= 0 and lab.max() <= K, "cap violated"
    return JointResult(lab, off, e, float(flow), ninf, n_arcs, pi, pj)


# ---------------------------------------------------------------- partners from the input geometry
def winding_number(name: str) -> int:
    """Trailing integer of a surface name (e.g. 'w041' -> 41); REFINA-K needs it to know which winding follows."""
    m = re.search(r"(\d+)\s*$", name)
    if not m:
        raise ValueError(f"--joint needs surface names ending in the winding number (e.g. w041): {name!r}")
    return int(m.group(1))


def find_partners(P, N, dom, Pn, Nn, Mn, zmin_q: float = -1e9, workers: int = 1):
    """Partner q on the next winding for every node of `dom` on this one, and the base separation.

    P, N (H, W, 3) refined-grid points / normals of this winding, dom (H, W) the solved mask; Pn, Nn, Mn the same for
    the next winding (Mn = its valid mask). Only nodes of the next winding with z >= zmin_q are candidates.
    Returns a dict with, per node of dom (row-major): ok, q (flat index into the next winding's grid), t, nm, Sl
    (S_loc, NaN when the tile has fewer than MINTES partnered nodes), and h.
    """
    from scipy.spatial import cKDTree
    n = int(dom.sum())
    vq = Mn & (Pn[..., 2] >= zmin_q)
    if n == 0 or not vq.any():
        return dict(ok=np.zeros(n, bool), q=np.zeros(n, np.int64), t=np.zeros(n), nm=np.zeros(n),
                    Sl=np.full(n, np.nan, np.float32), h=0.0)
    ea = np.linalg.norm(Pn[:, 1:] - Pn[:, :-1], axis=-1)[Mn[:, 1:] & Mn[:, :-1]]
    h = float(np.median(ea))
    Q = Pn[vq]; Mq = Nn[vq]; qflat = np.flatnonzero(vq.ravel())
    p = P[dom]; nrm = N[dom]
    dd, ii = cKDTree(Q).query(p, k=1, distance_upper_bound=MAX_Q_DIST, workers=workers)
    ok = np.isfinite(dd); ii = np.where(ok, ii, 0)
    q = Q[ii]; m = Mq[ii]
    nm = np.einsum("ij,ij->i", nrm, m)
    with np.errstate(all="ignore"):
        t = np.einsum("ij,ij->i", q - p, m) / nm
    pie = p + t[:, None] * nrm
    ok &= (np.abs(nm) >= MIN_NM) & (np.linalg.norm(pie - q, axis=1) <= 2 * h)
    ri, ci = np.nonzero(dom)
    tk = (ri // TES).astype(np.int64) * (dom.shape[1] // TES + 1) + ci // TES
    at = np.abs(t)
    o = np.lexsort((at[ok], tk[ok])); kk = tk[ok][o]; vv = at[ok][o]
    uk, st, cnt = np.unique(kk, return_index=True, return_counts=True)
    med = 0.5 * (vv[st + (cnt - 1) // 2] + vv[st + cnt // 2])
    Sl = np.full(len(p), np.nan, np.float32)
    if len(uk):
        pos = np.minimum(np.searchsorted(uk, tk), len(uk) - 1)
        sel = (uk[pos] == tk) & (cnt[pos] >= MINTES); Sl[sel] = med[pos[sel]]
    return dict(ok=ok, q=qflat[ii].astype(np.int64), t=t.astype(np.float64), nm=nm.astype(np.float64), Sl=Sl, h=h)


# ---------------------------------------------------------------- blocks of three windings
def block_window(ic: int, n_windings: int) -> list:
    """Positions (in the winding order) of the three windings solved with winding `ic`: ic - 1 .. ic + 1, shifted at the ends."""
    lo = max(0, min(ic - 1, n_windings - 3))
    return list(range(lo, min(lo + 3, n_windings)))


def solve_block(ic: int, ws: list, doms: dict, Us: dict, partners: dict, nxt: dict, SL, cap: int = TOPE,
                lfijo: int = LFIJO, solver: str = "dinic", use_pairs: bool = True):
    """Solve the windings `ws` (positions, ascending) jointly and return the result for winding `ic` only.

    doms/Us/partners are dicts by position; partners[w] = output of find_partners for w -> nxt[w] (position of the
    winding with number + 1, or None). Windings with an empty domain are dropped from the block, as are partner links
    that leave it. Returns (CutResult for ic, info dict).
    """
    ws = [w for w in ws if doms[w].any()]
    dl = [doms[w] for w in ws]; ul = [Us[w] for w in ws]
    off = np.cumsum([0] + [int(d.sum()) for d in dl])
    pairs = []
    if use_pairs:
        for k, w in enumerate(ws):
            z = partners.get(w)
            if z is None or nxt.get(w) not in ws:
                continue
            kb = ws.index(nxt[w])
            pl = np.flatnonzero(z["ok"] & np.isfinite(z["Sl"]))
            idx = np.full(dl[kb].size, -1, np.int64); idx[dl[kb].ravel()] = off[kb] + np.arange(int(dl[kb].sum()))
            pairs.append((off[k] + pl, idx[z["q"][pl]], z["t"][pl], z["nm"][pl], FRAC * z["Sl"][pl].astype(np.float64)))
    r = solve_joint(dl, ul, pairs, SL, cap, lfijo, solver)
    viol = 0
    for pp, qg, t, nm, c in pairs:
        s = separation(r.labels[pp], np.where(qg >= 0, r.labels[np.maximum(qg, 0)], -1), t, nm, SL, lfijo)
        viol += int((s < c - 1e-9).sum())
    kc = ws.index(ic)
    lab = r.labels[r.offsets[kc]:r.offsets[kc + 1]]
    a, b = neighbour_pairs(doms[ic])
    Uc = np.asarray(Us[ic], np.float64)
    e = float((Uc - Uc.min(1, keepdims=True))[np.arange(len(lab)), lab].sum())
    dt = np.int8 if len(SL) <= 127 else np.int32
    info = dict(windings=len(ws), nodes=int(off[-1]), constraints=int(sum(len(x[0]) for x in pairs)), arcs=r.n_arcs,
                infeasible=r.n_infeasible, violated_in_block=viol, flow_minus_energy=r.flow - r.energy,
                big_arcs_paid=int(round((r.flow - r.energy) / BIG)))
    return CutResult(lab.astype(dt), e, r.flow, a, b), info
