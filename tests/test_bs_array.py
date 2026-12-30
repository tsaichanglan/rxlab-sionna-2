"""Panel array, street placement and the RT channel that uses them (CPU)."""

import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from rxlab._torch.bs_array import BSArray
from rxlab.config.geo import GeoConfig, save_geo_config
from rxlab.data import street

PANEL = dict(num_rows=12, num_cols=8, polarization="cross", vertical_spacing=0.7,
             horizontal_spacing=0.5, pattern="tr38901", subarray_rows=3, downtilt_deg=8.0)
UE = dict(region="street", num_ue=300, min_spacing=1.0, min_wall_distance=1.0, height=1.5,
          sector_deg=60.0, min_distance=20.0, max_distance=60.0, min_path_gain_db=-120.0)


def _dirs(*shape, seed=0):
    d = torch.randn(*shape, 3, generator=torch.Generator().manual_seed(seed)).double()
    return d / d.norm(dim=-1, keepdim=True)


def test_panel_size_and_config_checks():
    a = BSArray.from_config(PANEL, 64)
    assert (a.num_elements, a.num_trx, a.trx_rows, a.trx_cols) == (192, 64, 4, 8)
    with pytest.raises(ValueError, match="64 TRX"):
        BSArray.from_config(PANEL, 4)
    with pytest.raises(KeyError):
        BSArray.from_config(dict(PANEL, tilt=3), 64)
    with pytest.raises(ValueError):
        BSArray.from_config(dict(PANEL, subarray_rows=5), 64)


def test_response_equals_explicit_sum_over_elements():
    a, d = BSArray(**PANEL), _dirs(5)
    r = a.response(d).reshape(5, 4, 8)
    row, col = 2, 5
    want = 0
    for m in range(3):
        z = 0.7 * (5.5 - (3 * row + m))
        w = np.exp(2j * np.pi * 0.7 * (1 - m) * np.sin(np.radians(8))) / np.sqrt(3)
        want = want + w * np.exp(2j * np.pi * (z * d[:, 2] + 0.5 * (col - 3.5) * d[:, 1]).numpy())
    np.testing.assert_allclose(r[:, row, col].numpy(), want, atol=1e-5)


def test_subarray_gain_peaks_at_the_downtilt():
    e = np.radians(np.linspace(-40, 40, 801))
    d = torch.from_numpy(np.stack([np.cos(e), 0 * e, np.sin(e)], -1))
    g = BSArray(**PANEL).response(d)[:, 0].abs().square().numpy()
    assert g.max() == pytest.approx(3, abs=1e-3)
    assert np.degrees(e[g.argmax()]) == pytest.approx(-8, abs=0.2)


def _raster():
    """120 x 120 m of street with one 40 x 40 m block that has a closed courtyard."""
    from scipy import ndimage
    o = np.ones((240, 240), bool)
    o[80:160, 80:160] = False
    o[100:140, 100:140] = True
    return dict(lo=np.zeros(2), open=o, street=street.street_from_open(o),
                wall=ndimage.distance_transform_edt(o) * street.RES)


def test_ues_are_on_the_street_apart_and_in_the_sector():
    m, site = _raster(), dict(bs_position=[5., 60., 20.], yaw=0.0)
    assert m["open"][120, 120] and not m["street"][120, 120]                 # courtyard
    xy = street.place_ues(m, site, UE, np.random.default_rng(0), 300)
    assert len(xy) == 300
    dist = np.hypot(*(xy[:, None] - xy[None]).T) + 1e9 * np.eye(300)
    assert dist.min() >= 1.0
    i = (xy / street.RES).astype(int)
    assert m["street"][i[:, 0], i[:, 1]].all()
    out = np.maximum(np.abs(xy - 60).max(1) - 20, 0)                   # distance to the block
    assert out.min() >= 1.0
    r = np.hypot(xy[:, 0] - 5, xy[:, 1] - 60)
    az = np.degrees(np.arctan2(xy[:, 1] - 60, xy[:, 0] - 5))
    assert r.min() > 19 and r.max() < 61 and np.abs(az).max() < 62


@pytest.fixture
def channel(tmp_path, monkeypatch):
    from sionna.phy.ofdm import ResourceGrid

    from rxlab._torch import paths
    from rxlab._torch.rt_channel import RTChannel
    monkeypatch.setattr(paths, "DATA_DIR", str(tmp_path))
    (tmp_path / "rt").mkdir()
    r = np.random.default_rng(0)
    p = tmp_path / "s0.yaml"
    pts = np.concatenate([r.uniform(-9, 9, (10, 3)), np.ones((10, 2))], 1)
    save_geo_config(p, GeoConfig("s0", pts, dict(frequency=2.14e9)))
    a = r.normal(size=(6, 2, 2, 5)) + 1j * r.normal(size=(6, 2, 2, 5))
    np.savez(street._file(p, "paths"), a=(1e-5 * a).astype(np.complex64),
             tau=r.uniform(0, 3e-7, (6, 5)).astype(np.float32),
             k=_dirs(6, 5).numpy().astype(np.float32), d=_dirs(6, 5).numpy().astype(np.float32),
             meta=json.dumps(dict(frequency=2.14e9, pattern="tr38901", polarization="cross")))
    rg = ResourceGrid(num_ofdm_symbols=14, fft_size=48, subcarrier_spacing=30e3, num_tx=4)

    def make(ray_tracing=None, **kw):
        return RTChannel([p], rg, 64, 2, kw.pop("frequency", 2.14e9), ray_tracing=ray_tracing,
                         bs_array=dict(PANEL, **kw))
    return make


def test_channel_has_64_trx_unit_power_and_distinct_users(channel):
    ch = channel()
    x = torch.zeros(300, 4, 2, 14, 48, dtype=torch.complex64)
    y, h = ch(x, torch.tensor(1.0))
    assert y.shape == (300, 1, 64, 14, 48) and h.shape == (300, 1, 64, 4, 2, 14, 48)
    assert h.abs().square().mean().item() == pytest.approx(1, abs=0.1)
    g = h[:, 0, 0, :, 0, 0, 0]
    same = (g[:, :, None] - g[:, None]).abs() < 1e-6
    assert (same.sum((1, 2)) == 4).all()                       # only equal to itself


def test_paths_must_match_the_config(channel):
    with pytest.raises(ValueError, match="does not match"):
        channel(polarization="VH")
    channel(ray_tracing=dict(ue_polarization="V"))              # what older files have
    for rt in (dict(wall_thickness=30.0), dict(ue_polarization="cross")):
        with pytest.raises(ValueError, match="does not match"):
            channel(ray_tracing=rt)
    with pytest.raises(KeyError):
        channel(ray_tracing=dict(thickness=30.0))


def test_statistical_channels_reject_the_panel():
    from rxlab._torch.parameters import Parameters
    sp = Parameters("geowm_64x4.cfg", training=False)
    sp.channel_type_eval, sp.system = "UMi", "baseline_lslin_lmmse"
    with pytest.raises(ValueError, match="bs_array"):
        sp.re_init()


def test_the_32trx_panel_has_96_elements():
    from rxlab._torch.bs_array import BSArray
    from rxlab._torch.parameters import Parameters
    sp = Parameters("geowm_32x4_n78.cfg", system="dummy")
    arr = BSArray.from_config(sp.bs_array, sp.num_rx_antennas)
    assert (arr.num_elements, arr.num_trx, arr.trx_rows, arr.trx_cols) == (96, 32, 2, 8)
    assert sp.carrier_frequency == 3.5e9
    assert tuple(sp.geowm_net["ant_shape"]) == (2, arr.trx_rows, arr.trx_cols)
