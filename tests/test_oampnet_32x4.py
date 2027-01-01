"""Single-antenna UEs and OAMP-Net2 on the 32TRX panel config (CPU, no traces needed)."""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from rxlab._torch.oampnet_detector import OAMPNet2Detector
from rxlab.data.street import single_antenna


def test_config_has_four_single_antenna_single_layer_users():
    from rxlab._torch.parameters import Parameters
    sp = Parameters("oampnet_32x4_n78.cfg", system="dummy")
    assert (sp.num_rx_antennas, sp.num_antenna_ports, sp.dmrs_port_sets) == \
        (32, 1, [[0], [1], [2], [3]])
    assert not set(sp.geo_config) & set(sp.geo_config_eval_sites)
    assert len(sp.oampnet_training["ebno_db"]) == len(sp.mcs_index)


def test_single_antenna_is_a_fixed_rotation_per_location():
    r = np.random.default_rng(0)
    a = (r.normal(size=(500, 2, 2, 3)) + 1j * r.normal(size=(500, 2, 2, 3))).astype(np.complex64)
    b = single_antenna(a, "site")
    assert b.shape == (500, 2, 1, 3) and b.dtype == np.complex64
    np.testing.assert_array_equal(b, single_antenna(a, "site"))
    assert not np.allclose(b, single_antenna(a, "other"))
    # a rotation: the power is that of one of the two antennas on average
    assert (abs(b) ** 2).sum() / (abs(a) ** 2).sum() == pytest.approx(0.5, abs=0.03)


@pytest.mark.parametrize("per_stream", [False, True])
def test_oampnet_detects_and_all_used_scalars_get_gradients(per_stream):
    torch.manual_seed(0)
    det = OAMPNet2Detector(constellation_type="qam", num_bits_per_symbol=4,
                           per_stream=per_stream)
    n = 40
    h = torch.randn(n, 32, 4, dtype=torch.complex64)
    pts = det.constellation.points
    i = torch.randint(16, (n, 4))
    y = (h @ pts[i][..., None])[..., 0] + 0.1 * torch.randn(n, 32, dtype=torch.complex64)
    s = 0.01 * torch.eye(32, dtype=torch.complex64).expand(n, 32, 32)
    llr = det(y, h, s)
    bits = (i[..., None] >> torch.arange(3, -1, -1)) & 1
    assert ((llr > 0) == bits.bool()).float().mean() > 0.999
    det(y + 0.5 * torch.randn_like(y), h, 0.26 * s / 0.01).square().mean().backward()
    for name, used in (("_gamma", 4), ("_theta", 4), ("_phi", 3), ("_xi", 3)):
        assert getattr(det, name).grad[:used].abs().min() > 0       # phi, xi: not the last


def _link(n, num_bits, no, seed=0):
    from sionna.phy.mapping import Constellation
    torch.manual_seed(seed)
    pts = Constellation("qam", num_bits).points
    h = torch.randn(n, 32, 4, dtype=torch.complex64)
    h[:, :, 1] = 0.95 * h[:, :, 0] + 0.3 * h[:, :, 1]                # two similar users
    i = torch.randint(len(pts), (n, 4))
    y = (h @ pts[i][..., None])[..., 0] + no ** .5 * torch.randn(n, 32, dtype=torch.complex64)
    bits = (i[..., None] >> torch.arange(num_bits - 1, -1, -1)) & 1
    return y, h, no * torch.eye(32, dtype=torch.complex64).expand(n, 32, 32), bits.bool()


@pytest.mark.parametrize("no", [1e-2, 0.3, 30.])
def test_oampep_with_one_layer_is_the_lmmse_detector(no):
    from sionna.phy.mimo import LinearDetector

    from rxlab._torch.oamp_ep_detector import OAMPEPDetector
    y, h, s, _ = _link(50, 4, no)
    want = LinearDetector("lmmse", "bit", "maxlog", constellation_type="qam",
                          num_bits_per_symbol=4)(y, h, s)
    got = OAMPEPDetector(1, num_bits_per_symbol=4)(y, h, s)
    torch.testing.assert_close(got, want, rtol=2e-3, atol=1e-3)


def test_oampep_beats_lmmse_on_similar_users_and_trains():
    from rxlab._torch.oamp_ep_detector import OAMPEPDetector
    y, h, s, bits = _link(600, 2, 1.0)
    det = OAMPEPDetector(6, num_bits_per_symbol=2)
    err = [((d(y, h, s) > 0) != bits).float().mean().item()
           for d in (OAMPEPDetector(1, num_bits_per_symbol=2), det)]
    assert err[1] < 0.8 * err[0]
    perm = [2, 0, 3, 1]                                             # user order is irrelevant
    torch.testing.assert_close(det(y, h[..., perm], s), det(y, h, s)[:, perm], rtol=1e-2,
                               atol=1e-2)
    det(y, h, s).square().mean().backward()
    assert all(p.grad.isfinite().all() and (p.grad != 0).all() for p in det.parameters())


def test_oampep_is_registered():
    from rxlab.config.presets import legacy_recipe, preset
    assert preset("baseline_multistage_oampep").detector == "oampep"
    assert "oampep" in legacy_recipe("baseline_multistage_oampep").weights[0].candidates[0]
