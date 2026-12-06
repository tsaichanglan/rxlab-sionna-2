"""The Sionna 2.2 / PyTorch port in rxlab/_torch (and rxlab/train): provenance,
paths, weight-path resolution and model sizes. CPU only."""

import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
TF_REPO = Path(os.environ.get("RXLAB_TF_REPO", ROOT.parent / "rxlab"))


def _code(f):
    """Source without comments and docstrings."""
    return re.sub(r"#.*|\"\"\"[\s\S]*?\"\"\"", "", f.read_text())


def test_port_keeps_nvidia_headers():
    """Every file of the TF rxlab/_tf with the NVIDIA header keeps it in its
    torch counterpart (same file name in rxlab/_torch)."""
    src = TF_REPO / "rxlab/_tf"
    if not src.exists():
        pytest.skip(f"TF repo not found at {TF_REPO} (set RXLAB_TF_REPO)")
    dst = ROOT / "rxlab/_torch"
    checked = 0
    for f in src.glob("*.py"):
        g = dst / f.name
        if g.exists() and "NVIDIA CORPORATION" in f.read_text():
            assert "NVIDIA CORPORATION" in g.read_text(), f.name
            checked += 1
    assert checked > 5


def test_no_cwd_relative_paths():
    """The TF code opened ../weights etc. relative to scripts/; the port must not."""
    for d in ("rxlab/_torch", "rxlab/train", "rxlab/_nrx"):
        for f in (ROOT / d).rglob("*.py"):
            code = _code(f)
            assert "'../" not in code and '"../' not in code, f


def test_transfer_path_resolves_in_weights_dir(tmp_path):
    """Configs write transfer_weights_path as ../weights/<file>: it is looked
    up by name in the weights directory; absolute existing paths are kept."""
    from rxlab.receivers.adapters import _candidates, _transfer_path
    w = tmp_path / "weights"
    p = _transfer_path(SimpleNamespace(transfer_weights_path="../weights/x.h5"), w)
    assert p == w / "x.h5"
    assert _transfer_path(SimpleNamespace(), w) is None
    assert _transfer_path(SimpleNamespace(transfer_weights_path=""), w) is None
    a = tmp_path / "abs.h5"
    a.write_bytes(b"")
    assert _transfer_path(SimpleNamespace(transfer_weights_path=str(a)), w) == a
    q = _transfer_path(SimpleNamespace(ara_front_end_weights="../weights/ara"), w,
                       "ara_front_end_weights")
    assert q == w / "ara"
    c = [x.name for x in _candidates(w / "x.h5")]
    assert c[0] == "x_weights.pt" or c[0].endswith(".pt"), c


def test_train_weights_roundtrip(tmp_path):
    import torch
    from rxlab.train import weights as W
    m = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    f = W.weights_file("lbl", tmp_path)
    assert f == tmp_path / "lbl_weights.pt"
    W.save_weights(m, f)
    assert f.exists() and not f.with_suffix(".pt.tmp").exists()
    m2 = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 5))
    keys = W.transfer_weights(m2, f, verbose=False)
    assert keys == {"0.weight", "0.bias"}       # layer 1 has another shape
    assert torch.equal(m2[0].weight, m[0].weight)
    mul = W.lr_multipliers(m2, keys, 0.01)
    assert mul[m2[0].weight] == 0.01 and mul[m2[1].weight] == 1.0
    assert W.all_finite(m2)


@pytest.mark.parametrize("preset,n_params", [("chea", 36290), ("cheaxl", 273794)])
def test_chea_parameter_counts(preset, n_params):
    """CHEA / CHEA-XL sizes as in the TF models (Keras count_params), on a
    4-PRB grid with DMRS on symbols 2 and 11 (the count does not depend on it)."""
    import torch
    from rxlab._torch.chea_estimator import CHEA_PRESETS, CHEAStack
    m = CHEAStack(**CHEA_PRESETS[preset]).eval()
    with torch.no_grad():
        y = m(torch.randn(3, 48, 14, 2))
    assert y.shape == (3, 48, 14, 2)
    assert sum(p.numel() for p in m.parameters()) == n_params
