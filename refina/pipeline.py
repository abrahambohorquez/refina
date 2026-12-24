"""REFINA end to end: tifxyz in, binary sheet volume sampled along the normals, Ishikawa cut, tifxyz out."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from . import __version__
from .export import apply_labels
from .grid import densify
from .refina_k import block_window, find_partners, solve_block, winding_number
from .solver import CutResult, neighbour_pairs, solve
from .tifxyz import find_surfaces, read_tifxyz, write_tifxyz
from .unary import DIST_CAP, EPS, MAX_RUN, THRESHOLD, label_values, unary
from .volume import default_offsets, sample_stack


@dataclass
class Params:
    labels: list = field(default_factory=lambda: label_values().tolist())   # displacements in voxels
    cap: float = 1.0            # max |d(p) - d(q)| between xf-grid neighbours, voxels
    grid: int = 2               # densification factor of the native tifxyz grid
    window: float = 8.0         # sampling window along the normal, +-voxels
    sample_step: float = 0.5
    max_run: float = MAX_RUN
    dist_cap: float = DIST_CAP
    eps: float = EPS
    threshold: float = THRESHOLD
    scale: float = 255.0        # volume value that means "sheet" (stack = value / scale)
    zmin: float | None = None   # optional z band of the solved domain [zmin, zmax)
    zmax: float | None = None
    solver: str = "dinic"       # max-flow back end: "dinic" (default), "mbk" (optional compiled extension) or "pymaxflow" (optional, GPL)
    joint: bool = False         # REFINA-K: solve neighbouring windings jointly with a minimum separation (see refina_k.py)

    def cap_labels(self) -> int:
        SL = np.asarray(self.labels, np.float32)
        step = float(SL[1] - SL[0]) if len(SL) > 1 else 1.0
        return int(round(self.cap / step))


def _log(*a):
    print(f"[refina {time.strftime('%H:%M:%S')}]", *a, flush=True)


def domain(P2, M2, prm: Params):
    dom = M2.copy()
    if prm.zmin is not None:
        dom &= P2[..., 2] >= prm.zmin
    if prm.zmax is not None:
        dom &= P2[..., 2] < prm.zmax
    return dom


def _solve_task(args):
    name, dom, U, cap, solver = args
    t0 = time.time()
    r = solve(dom, U, cap, solver=solver)
    return name, r, time.time() - t0


def _joint_task(args):
    name, ic, ws, doms, Us, partners, nxt, SL, cap, lfijo, solver = args
    t0 = time.time()
    if not doms[ic].any():
        a, b = neighbour_pairs(doms[ic])
        return name, CutResult(np.zeros(0, np.int8), 0.0, 0.0, a, b), 0.0, {}
    r, info = solve_block(ic, ws, doms, Us, partners, nxt, SL, cap, lfijo, solver)
    return name, r, time.time() - t0, info


def _joint_tasks(items, tasks, prm: Params, SL, cap, nproc, log):
    """One REFINA-K task per surface: its block of up to three consecutive windings (needs names ending in the winding number)."""
    order = sorted(range(len(items)), key=lambda i: winding_number(items[i][1].name))
    nums = [winding_number(items[i][1].name) for i in order]
    if len(set(nums)) != len(nums):
        raise ValueError("--joint: two surfaces have the same winding number")
    pos_of = {num: k for k, num in enumerate(nums)}
    doms = {k: items[i][3] for k, i in enumerate(order)}
    Us = {k: tasks[i][2] for k, i in enumerate(order)}
    nxt = {k: pos_of.get(num + 1) for k, num in enumerate(nums)}
    lfijo = int(np.argmin(np.abs(SL)))
    zq = prm.zmin if prm.zmin is not None else -1e9
    partners = {}
    for k, i in enumerate(order):
        j = nxt[k]
        if j is None or not doms[k].any():
            continue
        _, _, N2, dom, P2, _ = items[i]
        jj = order[j]
        partners[k] = find_partners(P2, N2, dom, items[jj][4], items[jj][2], items[jj][5], zq, workers=nproc)
        z = partners[k]
        log("partners", items[i][1].name, "->", items[jj][1].name, f"pairs with S_loc: {int((z['ok'] & np.isfinite(z['Sl'])).sum())} of {len(z['ok'])}")
    out = []
    for k, i in enumerate(order):
        ws = [w for w in block_window(k, len(order)) if doms[w].any() or w == k]
        sub = lambda d: {w: d[w] for w in ws if w in d}          # only what this block needs (it is pickled per task)
        out.append((len(Us[k]), (items[i][1].name, k, ws, sub(doms), sub(Us), sub(partners), sub(nxt), SL, cap, lfijo, prm.solver)))
    out.sort(key=lambda x: -x[0])               # largest blocks first
    return [a for _, a in out]


def refine(in_dir: str, volume, out_dir: str, prm: Params | None = None, include: str = "*", exclude: str | None = None,
           nproc: int = 4, jobs: int = 1, batch_nodes: int = 20_000_000, labels_dir: str | None = None,
           level: str | None = "0", log=_log) -> dict:
    """Refine every tifxyz surface found in `in_dir` (one tifxyz dir, or a dir of them) and write them to `out_dir`.

    `volume`: path/URL of the zarr array (z, y, x) or an array-like. Returns the run summary (also written to
    out_dir/refina_summary.json). With `labels_dir`, the per-surface labels are saved as <name>.npy (int8 on the xf
    grid, -1 outside the solved domain).
    """
    prm = prm or Params()
    SL = np.asarray(prm.labels, np.float32)
    cap = prm.cap_labels()
    offsets = default_offsets(prm.window, prm.sample_step)
    paths = find_surfaces(in_dir, include, exclude)
    if not paths:
        raise FileNotFoundError(f"no tifxyz surface (x.tif, y.tif, z.tif) in {in_dir}")
    single = len(paths) == 1 and os.path.normpath(paths[0]) == os.path.normpath(in_dir)
    os.makedirs(out_dir, exist_ok=True)
    if labels_dir:
        os.makedirs(labels_dir, exist_ok=True)
    summary = dict(version=__version__, params=asdict(prm), cap_labels=cap, volume=str(volume) if isinstance(volume, (str, os.PathLike)) else "array",
                   surfaces={})

    # batches of whole surfaces so that each volume tile is decompressed once per batch
    batches, cur, ncur = [], [], 0
    for p in paths:
        cur.append(p)
        S = read_tifxyz(p)
        ncur += prm.grid ** 2 * int(S.valid.sum())
        if ncur >= batch_nodes:
            batches.append(cur); cur, ncur = [], 0
    if cur:
        batches.append(cur)
    if prm.joint and len(batches) > 1:
        log(f"joint: all {len(paths)} surfaces are kept in one batch (a block needs its neighbouring windings); --batch-nodes ignored")
        batches = [paths]

    for batch in batches:
        items, Ps, Ns = [], [], []
        for p in batch:
            S = read_tifxyz(p)
            if S.valid.shape[0] < 2 or S.valid.shape[1] < 2:
                raise ValueError(f"{p}: grid {S.valid.shape} too small")
            P2, N2, M2 = densify(S.points, S.valid, prm.grid)
            dom = domain(P2, M2, prm)
            items.append((p, S, N2, dom, P2 if prm.joint else None, M2 if prm.joint else None)); Ps.append(P2[dom]); Ns.append(N2[dom])
        P = np.concatenate(Ps); N = np.concatenate(Ns); del Ps, Ns
        stack = sample_stack(P, N, volume, offsets, prm.scale, nproc=nproc, level=level, log=log)
        del P, N
        tasks, a = [], 0
        for p, S, N2, dom, _P2, _M2 in items:
            n = int(dom.sum())
            U, nruns = unary(stack[a:a + n], offsets, SL, prm.dist_cap, prm.eps, prm.sample_step, prm.threshold, prm.max_run)
            a += n
            summary["surfaces"][S.name] = dict(nodes=n, frac_nodes_with_run=float((nruns > 0).mean()) if n else 0.0)
            tasks.append((S.name, dom, U.astype(np.float32), cap, prm.solver))
        del stack
        fn, tasks = (_solve_task, tasks) if not prm.joint else (_joint_task, _joint_tasks(items, tasks, prm, SL, cap, nproc, log))
        if jobs > 1 and len(tasks) > 1:
            ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")
            with ctx.Pool(jobs, maxtasksperchild=1) as pool:
                res = {r[0]: r for r in pool.imap_unordered(fn, tasks, chunksize=1)}
        else:
            res = {t[0]: fn(t) for t in tasks}
        for p, S, N2, dom, _P2, _M2 in items:
            _, r, secs = res[S.name][:3]
            lab, pi, pj = r.labels, r.pi, r.pj
            L = np.full(dom.shape, -1, np.int8 if len(SL) <= 127 else np.int32); L[dom] = lab
            if labels_dir:
                np.save(os.path.join(labels_dir, S.name + ".npy"), L)
            X, moved, dn = apply_labels(S.points, S.valid, N2, L, SL, prm.grid)
            meta = dict(S.meta); meta["refina"] = dict(version=__version__, source=os.path.abspath(p), params=asdict(prm))
            o = out_dir if single else os.path.join(out_dir, S.name)
            write_tifxyz(o, X, meta, valid=S.valid)
            st = summary["surfaces"][S.name]
            nl = len(SL)
            st.update(solver=prm.solver, seconds_solver=secs, energy=r.energy, native_nodes_moved=int(moved.sum()),
                      abs_d_max=float(np.abs(dn[moved]).max()) if moved.any() else 0.0,
                      frac_nodes_at_label_bound=float(((lab == 0) | (lab == nl - 1)).mean()) if len(lab) else 0.0,
                      frac_edges_at_cap=float((np.abs(lab[pi].astype(int) - lab[pj]) == cap).mean()) if len(pi) else 0.0)
            if prm.joint:
                st["joint"] = res[S.name][3]
            log(S.name, json.dumps(st))
    tot_n = sum(s["nodes"] for s in summary["surfaces"].values())
    summary["nodes"] = tot_n
    with open(os.path.join(out_dir, "refina_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    return summary
