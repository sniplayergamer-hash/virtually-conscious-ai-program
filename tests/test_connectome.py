from pathlib import Path

import numpy as np
from scipy import sparse

from soma.connectome import load_connectome


def test_synthetic_fallback_connectome(tmp_path: Path):
    conn = load_connectome(tmp_path, max_neurons=120)
    assert conn["source"] == "synthetic"
    w = conn["weights"]
    assert sparse.issparse(w)
    assert w.shape == (120, 120)
    assert w.dtype == np.float32
    assert len(conn["roles"]) == 120
    assert set(conn["roles"]).issubset({"sensory", "inter", "motor"})
    assert "sensory" in conn["roles"] and "motor" in conn["roles"]
    coords = conn["coords"]
    assert coords.shape == (120, 2)
    assert float(coords.min()) >= -1.01 and float(coords.max()) <= 1.01


def test_flywire_connectome_loads_when_present():
    data_dir = Path(__file__).resolve().parent.parent / "data"
    if not (data_dir / "neurons.csv.gz").exists():
        return
    conn = load_connectome(data_dir, max_neurons=300)
    assert conn["source"] == "flywire"
    w = conn["weights"]
    assert sparse.issparse(w)
    assert w.shape == (300, 300)
    assert w.nnz > 0
    assert len(conn["roles"]) == 300
    assert conn["coords"].shape == (300, 2)
