"""tifxyz round trip and the exporter's handling of invalid nodes."""
import json

import numpy as np

from refina.tifxyz import find_surfaces, read_tifxyz, write_tifxyz


def _grid(R=7, C=9):
    rng = np.random.default_rng(0)
    P = np.stack(np.meshgrid(np.arange(C) * 20.0 + 100, np.arange(R) * 20.0 + 200, indexing="xy"), -1)
    P = np.concatenate([P, np.full((R, C, 1), 300.0)], -1).astype(np.float32)
    P += rng.normal(0, 0.3, P.shape).astype(np.float32)
    P[2, 3] = -1.0                          # VC3D invalid node
    P[0, 0, 1] = np.nan
    return P


def test_round_trip(tmp_path):
    P = _grid()
    meta = {"format": "tifxyz", "scale": [0.05, 0.05], "bbox": [[0, 0, 0], [1, 1, 1]], "uuid": "x"}
    valid = (P > 0).all(-1) & np.isfinite(P).all(-1)
    d = tmp_path / "w001"
    write_tifxyz(str(d), P, meta, valid=valid)
    S = read_tifxyz(str(d))
    assert S.name == "w001"
    np.testing.assert_array_equal(np.isnan(S.points), np.isnan(P))
    np.testing.assert_array_equal(np.nan_to_num(S.points, nan=7.0), np.nan_to_num(P, nan=7.0))
    np.testing.assert_array_equal(S.valid, valid)
    assert S.points.dtype == np.float32
    assert S.meta["uuid"] == "x" and S.meta["scale"] == [0.05, 0.05]
    q = P[valid]
    np.testing.assert_allclose(S.meta["bbox"], [q.min(0), q.max(0)], rtol=0, atol=1e-3)
    assert json.loads((d / "meta.json").read_text())["format"] == "tifxyz"


def test_find_surfaces(tmp_path):
    P = _grid()
    for nm in ("w002", "w001", "w001_spliced"):
        write_tifxyz(str(tmp_path / nm), P, {})
    (tmp_path / "notes").mkdir()
    assert [p.rsplit("w0", 1)[-1] for p in find_surfaces(str(tmp_path), exclude="*_spliced")] == ["01", "02"]
    assert len(find_surfaces(str(tmp_path))) == 3
    assert find_surfaces(str(tmp_path / "w001")) == [str(tmp_path / "w001")]
