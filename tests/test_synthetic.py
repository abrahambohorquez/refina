"""Synthetic end-to-end case: a flat sheet in a synthetic binary volume and a tifxyz mesh displaced from it.

The sheet is the slab x in {49, 50, 51} (medial plane x = 50) of a uint8 zarr volume (0 / 255). The mesh lies at
x = 50 + off(r, c) with off between 1.5 and 3.5 voxels and a few invalid nodes. REFINA has to bring every node it
moves to within 0.5 voxels of x = 50 and leave the rest untouched. A native node is moved only if the native quad of
which it is the first corner has four valid corners (see export.py), so the valid nodes just above and
to the left of an invalid node stay where they were.
"""
import json

import numpy as np
import pytest
import zarr

from refina.cli import main
from refina.grid import dense_mask
from refina.tifxyz import read_tifxyz, write_tifxyz

SHAPE = (80, 80, 100)   # (z, y, x)
X0 = 50.0


def _volume(path, sheet=True):
    z = zarr.open(str(path), mode="w", shape=SHAPE, chunks=(32, 32, 32), dtype="u1")
    a = np.zeros(SHAPE, np.uint8)
    if sheet:
        a[:, :, 49:52] = 255
    z[:] = a
    return str(path)


def _mesh(path):
    R = C = 15
    r, c = np.meshgrid(np.arange(R), np.arange(C), indexing="ij")
    off = 2.5 + 1.0 * np.sin(r / 4.0) * np.cos(c / 5.0)
    P = np.stack([X0 + off, 10.0 + 4.0 * c, 10.0 + 4.0 * r], -1).astype(np.float32)
    P[7, 7] = -1.0
    P[0, 14] = -1.0
    write_tifxyz(str(path), P, {"format": "tifxyz", "scale": [0.25, 0.25], "bbox": [[0, 0, 0], [1, 1, 1]]})
    return P


@pytest.mark.parametrize("nproc", [1, 2])
def test_recovers_flat_sheet(tmp_path, nproc):
    vol = _volume(tmp_path / "m7.zarr")
    P = _mesh(tmp_path / "in" / "w001")
    out = tmp_path / "out"
    assert main(["--tifxyz", str(tmp_path / "in"), "--m7", vol, "--out", str(out), "--nproc", str(nproc),
                 "--save-labels", str(tmp_path / "labels")]) == 0
    S = read_tifxyz(str(out / "w001"))
    V = (P > 0).all(-1)
    moved = V & dense_mask(V, 2)[::2, ::2]
    assert moved.sum() >= 0.95 * V.sum() - 8
    err = np.abs(S.points[moved][:, 0] - X0)
    before = np.abs(P[moved][:, 0] - X0)
    assert before.min() >= 1.5
    assert err.max() <= 0.5, err.max()
    np.testing.assert_array_equal(S.points[~moved], P[~moved])   # invalid nodes keep -1; unmoved nodes keep input
    L = np.load(tmp_path / "labels" / "w001.npy")
    assert L.shape == (29, 29) and L.dtype == np.int8
    summ = json.loads((out / "refina_summary.json").read_text())
    assert summ["surfaces"]["w001"]["frac_nodes_with_run"] > 0.9
    assert S.meta["refina"]["params"]["cap"] == 1.0


def test_no_prediction_no_move(tmp_path):
    """Where the volume has no sheet the unary is flat except for the pull to d = 0: nothing moves."""
    vol = _volume(tmp_path / "m7.zarr", sheet=False)
    P = _mesh(tmp_path / "w001")
    out = tmp_path / "out"
    main(["--tifxyz", str(tmp_path / "w001"), "--m7", vol, "--out", str(out), "--nproc", "1"])
    S = read_tifxyz(str(out))
    np.testing.assert_array_equal(S.points, P)


def test_zrange_limits_domain(tmp_path):
    vol = _volume(tmp_path / "m7.zarr")
    P = _mesh(tmp_path / "w001")
    out = tmp_path / "out"
    main(["--tifxyz", str(tmp_path / "w001"), "--m7", vol, "--out", str(out), "--nproc", "1", "--zmin", "30", "--zmax", "50"])
    S = read_tifxyz(str(out))
    V = (P > 0).all(-1)
    z = P[..., 2]
    outside = V & ((z < 29) | (z > 51))
    np.testing.assert_array_equal(S.points[outside], P[outside])
    inside = V & dense_mask(V, 2)[::2, ::2] & (z >= 30) & (z < 50)
    assert inside.sum() > 20
    assert np.abs(S.points[inside][:, 0] - X0).max() <= 0.5
