"""Panel covariances, joint LMMSE and the paired baseline comparison (CPU)."""

import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from rxlab._torch.joint_lmmse import JointLMMSEEstimator
from rxlab.config.geo import GeoConfig, save_geo_config


class _Pattern:
    """4 users, 2 CDM groups on alternate subcarriers, 2 DMRS symbols."""

    def __init__(self, s=4, f=8, syms=(0, 2)):
        x = np.zeros((4, 1, s, f), np.complex64)
        q = np.exp(2j * np.pi * np.random.default_rng(3).integers(4, size=(s, f)) / 4) * 2 ** .5
        for u in range(4):
            for t in syms:
                k = np.arange(u // 2, f, 2)
                x[u, 0, t, k] = q[t, k] * (-1.) ** (np.arange(len(k)) * (u % 2))
        mask = np.zeros(x.shape, bool)
        mask[:, :, list(syms)] = True
        self.grid = torch.from_numpy(x)
        self.mask = torch.from_numpy(mask)
        self.pilots = torch.from_numpy(np.stack([x[u][mask[u]][None] for u in range(4)]))


def _cov(n, rho, seed):
    d = torch.arange(n)
    ph = torch.exp(1j * seed * 0.7 * (d[:, None] - d[None]).double())
    return rho ** (d[:, None] - d[None]).abs().double() * ph


def _setup(a=3):
    p, rt, rf, rs = _Pattern(), _cov(4, .97, 0), _cov(8, .9, 1), 1.3 * _cov(a, .8, 2)
    r = torch.kron(rs, torch.kron(rt, rf))                         # antenna, symbol, subc.
    return p, rt, rf, rs, r


def test_joint_lmmse_equals_the_dense_solution():
    p, rt, rf, rs, r = _setup()
    y = torch.randn(2, 1, 3, 4, 8, dtype=torch.complex64)
    no = torch.tensor([0.1, 2.0])
    h, ev = JointLMMSEEstimator(p, rt, rf, rs)(y, no)
    assert h.shape == ev.shape == (2, 1, 3, 4, 1, 4, 8)
    d = [torch.diag(p.grid[u].reshape(-1).repeat(3)).to(torch.complex128) for u in range(4)]
    c = sum(x @ r @ x.mH for x in d)
    on = (p.grid[0] + p.grid[2]).abs().reshape(-1).repeat(3) > 0   # both combs
    for b in range(2):
        inv = torch.linalg.inv((c + no[b] * torch.eye(len(c)))[on][:, on])
        for u in range(4):
            g = (r @ d[u].mH)[:, on]
            want = g @ inv @ y[b].reshape(-1)[on].to(torch.complex128)
            torch.testing.assert_close(h[b, 0, :, u].reshape(-1).to(want), want, atol=1e-4,
                                       rtol=1e-4)
            v = (r - g @ inv @ g.mH).diagonal().real
            torch.testing.assert_close(ev[b, 0, :, u].reshape(-1).double(), v, atol=1e-4,
                                       rtol=1e-4)


def test_joint_lmmse_error_variance_is_the_measured_error():
    p, rt, rf, rs, r = _setup()
    gen = torch.Generator().manual_seed(0)
    n = 4000
    w = torch.randn(n, 4, len(r), dtype=torch.complex128, generator=gen)
    h = (w @ torch.linalg.cholesky(r).mT).reshape(n, 4, 3, 4, 8)
    y = (h * p.grid[None, :, 0][:, :, None]).sum(1)
    y = y + 0.5 ** .5 * torch.randn(y.shape, dtype=y.dtype, generator=gen)
    hh, ev = JointLMMSEEstimator(p, rt, rf, rs)(y[:, None].to(torch.complex64), 0.5)
    mse = (hh[:, 0, :, :, 0] - h.transpose(1, 2)).abs().square().mean(0)
    assert (mse / ev[0, 0, :, :, 0]).mean().item() == pytest.approx(1, abs=0.02)
    assert mse.mean() < 0.5 * h.abs().square().mean()


def test_accumulate_matches_the_definition():
    from rxlab.cov.rt import accumulate
    h = torch.randn(5, 3, 4, 6, dtype=torch.complex128)
    f, t, s = accumulate(h)
    torch.testing.assert_close(f[1, 4], (h[..., 1] * h[..., 4].conj()).mean())
    torch.testing.assert_close(t[0, 2], (h[:, :, 0] * h[:, :, 2].conj()).mean())
    torch.testing.assert_close(s[2, 1], (h[:, 2] * h[:, 1].conj()).mean())


def test_snr_at_bler():
    from rxlab.eval.panel_baselines import snr_at_bler
    assert snr_at_bler([-8, -4, 0], [1, .1 ** .5, .1 ** 1.5]) == pytest.approx(-2)
    assert snr_at_bler([-8, -4], [1, .5]) is None
    assert snr_at_bler([-8, -4], [.05, .01]) is None


@pytest.fixture
def root(tmp_path, monkeypatch):
    """Two random sites with the real 64 TRX config: s0 for training, s1 for testing."""
    from rxlab._torch import paths
    from rxlab.data import street
    src = Path(paths.CONFIG_DIR) / "geowm_64x4.cfg"
    lines = [ln for ln in src.read_text().splitlines()
             if not ln.startswith(("geo_config", "cov_label"))]
    i = lines.index("[geometry]")
    lines[i + 1:i + 1] = ["geo_config = ['s0.yaml']", "geo_config_eval_sites = ['s1.yaml']",
                          "geo_config_eval = 's1.yaml'"]
    (tmp_path / "g.cfg").write_text("\n".join(lines).replace("'geowm_64x4'", "'g'"))
    for n in ("CONFIG_DIR", "DATA_DIR", "WEIGHTS_DIR"):
        monkeypatch.setattr(paths, n, str(tmp_path))
    (tmp_path / "rt").mkdir()
    r = np.random.default_rng(0)

    def unit(*s):
        d = r.normal(size=(*s, 3)) + [3, 0, 0]
        return (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)
    for n in ("s0", "s1"):
        p = tmp_path / f"{n}.yaml"
        save_geo_config(p, GeoConfig(n, np.ones((10, 5)), dict(frequency=2.14e9)))
        a = r.normal(size=(40, 2, 2, 5)) + 1j * r.normal(size=(40, 2, 2, 5))
        np.savez(street._file(p, "paths"), a=(1e-5 * a).astype(np.complex64),
                 tau=r.uniform(0, 3e-7, (40, 5)).astype(np.float32), k=unit(40, 5),
                 d=unit(40, 5),
                 meta=json.dumps(dict(frequency=2.14e9, pattern="tr38901",
                                      polarization="cross")))
    return tmp_path


def test_beam_reduction():
    from rxlab._torch.bs_array import BSArray
    from rxlab._torch.fronthaul import BeamReduction
    arr = BSArray(12, 8, subarray_rows=3, vertical_spacing=.7)
    red = BeamReduction.from_config(dict(num_streams=16), arr)
    w = red.weights(torch.tensor([[0, 3, 5, 9, 12, 20, 30, 31]]))
    assert w.shape == (1, 64, 16)
    torch.testing.assert_close(w.mH @ w, torch.eye(16, dtype=w.dtype)[None], atol=1e-5, rtol=0)
    # users that arrive exactly on beams: those are chosen, and no energy is lost
    on = torch.tensor([2, 7, 17, 28])
    h = red._d[:, on].to(torch.complex64) + red._d[:, on + 32].to(torch.complex64)
    h = h[None, :, :, None].repeat(3, 1, 1, 24)                    # [B, A, T, F]
    b = red.select(h, 1e-3)
    assert b.shape == (3, 8) and all(set(on.tolist()) <= set(x.tolist()) for x in b)
    y = red.reduce(h[:, None], b)
    torch.testing.assert_close(y.abs().square().sum(), h.abs().square().sum())
    r = _cov(64, .9, 1)
    torch.testing.assert_close(red.covariance(r, b)[1], (lambda v: v.mH @ r @ v)(
        red.weights(b)[1].to(torch.complex128)))
    for bad in (dict(num_streams=15), dict(num_streams=66)):
        with pytest.raises(ValueError):
            BeamReduction.from_config(bad, arr)
    with pytest.raises(KeyError):
        BeamReduction.from_config(dict(num_streams=16, beams=2), arr)


def test_joint_lmmse_with_a_covariance_per_slot():
    p, rt, rf, rs, _ = _setup()
    y, no = torch.randn(2, 1, 3, 4, 8, dtype=torch.complex64), torch.tensor([.3, 1.])
    est, other = JointLMMSEEstimator(p, rt, rf, rs), _cov(3, .5, 1)
    h, ev = est(y, no, torch.stack([rs, other]))
    for b, c in enumerate((rs, other)):
        want = JointLMMSEEstimator(p, rt, rf, c)(y[b:b + 1], no[b])
        torch.testing.assert_close(h[b:b + 1], want[0], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(ev[b:b + 1], want[1], atol=1e-5, rtol=1e-4)


def test_geo_config_at_another_frequency():
    from rxlab.config.geo import at_frequency
    pts = [[1, 2, 3, 0.0055 * 2.14 ** 0.9262, 7.074], [4, 5, 6, 1e7, 1.0]]
    g = at_frequency(GeoConfig("s", np.array(pts, np.float32), dict(frequency=2.14e9)), 3.5e9)
    np.testing.assert_allclose(g.points[:, 3], [0.0055 * 3.5 ** 0.9262, 1e7], rtol=1e-5)
    assert g.site["frequency"] == 3.5e9
    with pytest.raises(ValueError, match="unknown materials"):
        at_frequency(GeoConfig("s", np.array([[1, 2, 3, .1, 4.4]]), dict(frequency=2e9)), 3e9)


def _with_streams(root):
    s = (root / "g.cfg").read_text().replace("num_rx_antennas = 64 ", "num_rx_antennas = 16 ")
    (root / "g.cfg").write_text(s.replace("[baseline]", "fronthaul = {'num_streams': 16}\n\n"
                                          "[baseline]"))


def test_comparison_on_beam_streams(root):
    from rxlab._torch.parameters import Parameters
    from rxlab.cov import rt
    from rxlab.eval.panel_baselines import Baselines, run
    from rxlab.train.geowm import effective_channel
    _with_streams(root)
    with pytest.raises(ValueError, match="beams change per slot"):
        Parameters("g.cfg", system="baseline_lmmse_lmmse", training=False)
    rt.main(["g.cfg", "--ues-per-site", "200", "--batch-size", "10", "--device", "cpu"])
    assert np.load(root / "g_space_cov_mat.npy").shape == (64, 64)
    m = Baselines("g.cfg", "s1.yaml", 1, "cpu", num_tx=2)
    b = m.source.sample(2, 0.)
    assert b.y.shape == (2, 1, 16, 14, 48) and b.h.shape == (2, 1, 16, 2, 2, 14, 48)
    ch = m.channel
    torch.testing.assert_close(b.y, ch.reduction.reduce(ch.full[0], ch.beams))
    # streams carry part of the energy, and y = H x + white noise of the same variance
    h, full = effective_channel(b.h, m.tx), effective_channel(ch.full[1], m.tx)
    assert 0.2 < h.abs().square().sum() / full.abs().square().sum() < 1
    n = b.y - (b.h * b.x[:, None, None]).sum((3, 4))
    assert (n.abs().square().mean() / b.no).item() == pytest.approx(1, abs=0.05)
    rows = run("g.cfg", root / "o", ebno_dbs=[-8], slots=4, batch_size=2, device="cpu", num_tx=2)
    r = {x["estimator"]: x for x in rows}
    assert set(r) == {"ls", "lmmse_joint", "perfect", "ls_trx", "lmmse_trx", "lmmse_joint_trx",
                      "perfect_trx"} and r["ls"]["blocks"] == 8
    assert r["lmmse_joint"]["nmse_db"] < r["ls"]["nmse_db"]
    with pytest.raises(ValueError, match="DMRS ports"):
        run("g.cfg", root / "p", ebno_dbs=[-8], slots=2, batch_size=2, device="cpu", num_tx=8)


def _eight_layers(root):
    s = (root / "g.cfg").read_text().replace("dmrs_length = 1", "dmrs_length = 2")
    i = s.index("dmrs_port_sets = ")
    s = s[:i] + "dmrs_port_sets = [[0],[1],[2],[3],[4],[5],[6],[7]]" + s[s.index("\n", i):]
    (root / "g.cfg").write_text(s.replace("max_num_tx = 4 ", "max_num_tx = 8 "))


def test_eight_layers_on_double_symbol_dmrs(root):
    from rxlab.cov import rt
    from rxlab.eval.panel_baselines import Baselines
    _with_streams(root)
    _eight_layers(root)
    rt.main(["g.cfg", "--ues-per-site", "200", "--batch-size", "5", "--device", "cpu"])
    m = Baselines("g.cfg", "s1.yaml", 1, "cpu")
    assert m.sp.max_num_tx == 8 and sorted(map(len, m._joint._groups)) == [4, 4]
    pp = m.tx.resource_grid.pilot_pattern
    assert pp.mask[0, 0].any(-1).nonzero().ravel().tolist() == [2, 3, 10, 11]
    # flat, static channels without noise: every port is recovered exactly
    from rxlab._torch.noise_est import _pilot_grid
    x = torch.from_numpy(_pilot_grid(pp)[0])[:, 0]
    h = torch.randn(1, 1, 16, 8, dtype=torch.complex64)
    y = torch.einsum("brat,tsf->brasf", h, x)
    h_ls, _ = m._trx["ls"](y, torch.tensor(1e-9))
    torch.testing.assert_close(h_ls, h[..., None, None, None].expand_as(h_ls), atol=1e-4, rtol=0)
    out = m.batch(2, 0.)
    assert all(v[0].shape == (2, 8) for v in out.values())
    nmse = {n: (e.sum() / p.sum()).item() for n, (_, e, p) in out.items()}
    assert nmse["lmmse_joint"] < nmse["ls"] and nmse["lmmse_joint_trx"] < nmse["ls_trx"]


def test_repository_configs_define_their_layers():
    from rxlab._torch.parameters import Parameters
    for name, n in (("geowm_64x4.cfg", 4), ("geowm_64t16s.cfg", 4), ("geowm_64t16s_8l.cfg", 8),
                    ("geowm_32x4_n78.cfg", 4)):
        sp = Parameters(name, system="dummy")
        assert len(sp.dmrs_port_sets) == sp.max_num_tx == n
        assert not set(sp.geo_config) & set(sp.geo_config_eval_sites)


def test_covariances_and_comparison(root):
    from rxlab.cov import rt
    from rxlab.eval.panel_baselines import ESTIMATORS, run
    with pytest.raises(FileNotFoundError):
        run("g.cfg", root / "o", ebno_dbs=[0], slots=2, batch_size=2, device="cpu")
    rt.main(["g.cfg", "--ues-per-site", "200", "--batch-size", "10", "--device", "cpu"])
    s = np.load(root / "g_space_cov_mat.npy")
    assert s.shape == (64, 64) and np.load(root / "g_freq_cov_mat.npy").shape == (48, 48)
    assert np.linalg.eigvalsh(s).min() > -1e-4
    assert json.loads((root / "g_cov_mat.json").read_text())["sites"] == ["s0"]
    kw = dict(ebno_dbs=[-8, 8], slots=6, batch_size=3, device="cpu")
    rows = run("g.cfg", root / "o", **kw)
    r = {(x["ebno_db"], x["estimator"]): x for x in rows}
    assert len(r) == 2 * len(ESTIMATORS) and rows[0]["blocks"] == 24
    # noise-limited; at high SNR the random sites s0 and s1 are too different to assert more
    assert r[-8, "lmmse_joint"]["nmse_db"] < r[-8, "ls"]["nmse_db"] - 3
    for snr in (-8, 8):
        assert r[snr, "perfect"]["nmse_db"] < -100
    assert r[8, "perfect"]["bler"] == 0
    # the same point again, alone: identical; with other settings: refused
    again = run("g.cfg", root / "p", **dict(kw, ebno_dbs=[8]))
    assert again == [x for x in rows if x["ebno_db"] == 8]
    with pytest.raises(ValueError, match="other settings"):
        run("g.cfg", root / "o", **dict(kw, slots=9))
    with pytest.raises(ValueError, match="come from these sites"):
        run("g.cfg", root / "q", sites=["s0.yaml"], **kw)
