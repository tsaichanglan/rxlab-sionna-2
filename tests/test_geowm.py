"""Geometry-aware estimator, geo configs and the ray-tracing channel (CPU)."""

import ast
import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from rxlab.config.geo import GeoConfig, load_geo_config, save_geo_config
from rxlab.config.presets import legacy_recipe, preset

NET = dict(patch=(2, 4), d_model=32, num_heads=2, num_stages=2, num_geo_tokens=16, geo_group_size=8,
           head_channels=8, num_experts=2)
FREQ = 2.14e9


def _cloud(n=200, seed=0):
    r = np.random.default_rng(seed)
    return np.concatenate([r.uniform(-100, 100, (n, 3)), r.uniform(0, 1, (n, 1)),
                           r.uniform(1, 8, (n, 1))], 1).astype(np.float32)


@pytest.fixture
def rt_root(tmp_path, monkeypatch):
    """Config/data dirs with two synthetic sites (no ray tracer needed)."""
    from rxlab._torch import paths
    from rxlab.data.rt import paths_file
    src = open(os.path.join(paths.CONFIG_DIR, "geowm_4x2.cfg")).read()
    weights = paths.WEIGHTS_DIR
    monkeypatch.setattr(paths, "CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(paths, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(paths, "WEIGHTS_DIR", weights)
    (tmp_path / "data" / "rt").mkdir(parents=True)
    r = np.random.default_rng(1)
    for i in range(2):
        p = tmp_path / "config" / "geo" / f"s{i}.yaml"
        save_geo_config(p, GeoConfig(f"s{i}", _cloud(seed=i), dict(frequency=FREQ)))
        k = r.normal(size=(20, 6, 3))
        np.savez(paths_file(p, 4),
                 a=(r.normal(size=(20, 4, 2, 6)) + 1j * r.normal(size=(20, 4, 2, 6))
                    ).astype(np.complex64),
                 tau=r.uniform(0, 3e-7, (20, 6)).astype(np.float32),
                 k=(k / np.linalg.norm(k, axis=-1, keepdims=True)).astype(np.float32))
    out = []
    for line in src.splitlines():
        if line.startswith("geo_config ="):
            line = "geo_config = ['geo/s0.yaml', 'geo/s1.yaml']"
        elif line.startswith("geo_config_eval_sites"):
            line = ""
        elif line.startswith("geo_config_eval ="):
            line = "geo_config_eval = 'geo/s0.yaml'"
        elif line.startswith("geowm_net"):
            line = f"geowm_net = {NET}"
        out.append(line)
    (tmp_path / "config" / "g.cfg").write_text("\n".join(out))
    return tmp_path


def _params(training=True, **attrs):
    from rxlab._torch.parameters import Parameters
    sp = Parameters("g.cfg", system="dummy", training=training)
    for k, v in attrs.items():
        setattr(sp, k, v)
    sp.system = "baseline_geowm_lmmse"
    sp.re_init()
    return sp


def _task(**attrs):
    from rxlab.eval.evaluator import seed_all
    from rxlab.train.geowm import GeoWMTask
    seed_all(0)
    return GeoWMTask(_params(**attrs), torch.device("cpu"))


# ---------------------------------------------------------------- geo config

def test_geo_config_round_trip(tmp_path):
    g = GeoConfig("a", _cloud(), {"scene": "munich"})
    save_geo_config(tmp_path / "a.yaml", g)
    h = load_geo_config(tmp_path / "a.yaml")
    assert h.name == "a" and h.site == {"scene": "munich"} and h.points.shape == (200, 5)
    np.testing.assert_allclose(h.points, g.points, rtol=1e-3)


@pytest.mark.parametrize("text", [
    "name: a", "points: [[1, 2, 3]]", "points: []",
    "points: [[1, 2, 3, -1, 2]]", "points: [[1, 2, 3, 0, 0.5]]", "points: [[1, 2, .nan, 0, 2]]",
    "columns: [y, x, height, conductivity, permittivity]\npoints: [[1, 2, 3, 0, 2]]"])
def test_geo_config_rejects_bad_files(tmp_path, text):
    (tmp_path / "a.yaml").write_text(text)
    with pytest.raises(ValueError):
        load_geo_config(tmp_path / "a.yaml")


def test_bs_frame_x_is_boresight():
    from rxlab.data.rt import _to_bs_frame
    p = _to_bs_frame(np.array([[10., 25., 3.], [5., 20., 3.]]), [10., 20., 13.], np.pi / 2)
    np.testing.assert_allclose(p, [[5, 0, -10], [0, 5, -10]], atol=1e-9)


# -------------------------------------------------------------------- network

def test_default_dimensions():
    from rxlab._torch.geo_wm_estimator import GeoWMNet
    with torch.device("meta"):
        n = GeoWMNet(num_ant=4)
    assert len(n.backbone.local_blocks) == len(n.backbone.global_blocks) == 24
    assert n.num_ant * n.nt * n.nf == 4 * 14 * 48 and n.geo.num_groups == 256
    assert n.grid is None


def test_net_shapes_zero_init_and_token_layout():
    from rxlab._torch.geo_wm_estimator import GeoWMNet
    torch.manual_seed(0)
    net = GeoWMNet(num_ant=4, **NET)
    x = torch.randn(3, 4, 4, 14, 48)
    pts = torch.from_numpy(_cloud())
    assert net.geo(pts).shape == (16, 32)
    assert net.tokenize_csi(x).shape == (3, 4 * 84, 32)
    out = net(x, pts)
    assert out.shape == (3, 4, 3, 14, 48) and out.abs().max() == 0
    # a CSI token holds exactly its antenna's 2 x 4 patch
    y = x.clone()
    y[:, 1, :, 2:4, 4:8] += 1
    changed = (net.tokenize_csi(y) != net.tokenize_csi(x)).any(-1).any(0).nonzero().ravel()
    assert changed.tolist() == [84 + 12 + 1]


def test_output_depends_on_cloud_not_on_point_order():
    from rxlab._torch.geo_wm_estimator import GeoWMNet
    torch.manual_seed(0)
    net = GeoWMNet(num_ant=4, **NET)
    for e in net.head.moe_fus.experts:
        torch.nn.init.normal_(e[-1].weight)
    # float64: in a small untrained network the cloud's effect is weak
    net = net.double()
    x, p = torch.randn(2, 4, 4, 14, 48).double(), torch.from_numpy(_cloud()).double()
    a = net(x, p)

    def diff(cloud):
        return (net(x, cloud) - a).abs().max().item()
    assert diff(p[torch.randperm(len(p))]) < 1e-10
    assert diff(torch.from_numpy(_cloud(seed=9)).double()) > 1e-7
    assert diff(None) > 1e-7


def _grid(n, seed=0):
    """Height grid in the layout of rxlab.data.rt.scene_grid."""
    ax = (np.arange(n) + 0.5) / n * 400 - 200
    x, y = (g.ravel() for g in np.meshgrid(ax + 200, ax, indexing="ij"))
    r = np.random.default_rng(seed)
    return np.column_stack([x, y, r.uniform(-12, 14, n * n), r.uniform(0, 1, n * n),
                            r.uniform(1, 8, n * n)]).astype(np.float32)


def test_config_with_grid_has_one_token_per_csi_entry_and_1369_grid_patches():
    from rxlab._torch.geo_wm_estimator import GeoWMNet
    from rxlab._torch import paths
    line = next(s for s in open(os.path.join(paths.CONFIG_DIR, "geowm_4x2_grid.cfg"))
                if s.startswith("geowm_net"))
    kw = ast.literal_eval(line.split("=", 1)[1].strip())
    with torch.device("meta"):
        n = GeoWMNet(num_ant=4, **kw)
    assert n.patch == (1, 1) and n.nt * n.nf == 14 * 48
    assert n.grid.num_tokens == 1369 and n.geo.num_groups == 256


def test_unpatched_csi_token_is_one_entry_and_grid_token_is_one_patch():
    from rxlab._torch.geo_wm_estimator import GeoWMNet
    torch.manual_seed(0)
    net = GeoWMNet(num_ant=4, **dict(NET, patch=(1, 1), grid_size=28, grid_patch=7))
    x = torch.randn(2, 4, 4, 14, 48)
    y = x.clone()
    y[:, 1, :, 3, 5] += 1
    changed = (net.tokenize_csi(y) != net.tokenize_csi(x)).any(-1).any(0).nonzero().ravel()
    assert changed.tolist() == [14 * 48 + 3 * 48 + 5]
    pts, g = torch.from_numpy(_cloud()), torch.from_numpy(_grid(28))
    a = net.tokenize_geo(pts, grid=net.grid.prepare(g))
    assert a.shape == (16 + 16, 32)
    h = g.clone()
    h[8 * 28 + 15, 4] += 1                          # x cell 8, y cell 15 -> patch (1, 2)
    b = net.tokenize_geo(pts, grid=net.grid.prepare(h))
    assert (a != b).any(-1).nonzero().ravel().tolist() == [16 + 1 * 4 + 2]
    cen = net.grid.prepare(g)[1]
    np.testing.assert_allclose(cen[6, :2], [150, 50], atol=1e-3)
    assert net(x, pts, grid=net.grid.prepare(g)).shape == (2, 4, 3, 14, 48)
    with pytest.raises(ValueError, match="height grid"):
        net(x, pts)


def test_grad_checkpoint_changes_nothing():
    from rxlab._torch.geo_wm_estimator import GeoWMNet
    grads = []
    for ck in (False, True):
        torch.manual_seed(0)
        net = GeoWMNet(num_ant=4, **NET, grad_checkpoint=ck)
        for e in net.head.moe_fus.experts:
            torch.nn.init.normal_(e[-1].weight)
        net(torch.ones(1, 4, 4, 14, 48), torch.from_numpy(_cloud())).square().sum().backward()
        grads.append(net.csi_embed.weight.grad)
    assert torch.allclose(*grads)


def _mirror_reference(sd, x, pos, h):
    """Block of HunyuanWorld-Mirror, written out from its published code."""
    from torch.nn.functional import gelu, layer_norm, linear
    def ln(n, v):
        return layer_norm(v, v.shape[-1:], sd[n + ".weight"], sd[n + ".bias"])
    def lin(n, v):
        return linear(v, sd[n + ".weight"], sd[n + ".bias"])
    b, n, d = x.shape
    q, k, v = lin("attn.qkv", ln("norm1", x)).reshape(b, n, 3, h, -1).permute(2, 0, 3, 1, 4)
    def rope(u):
        out = []
        for axis, w in enumerate(u.chunk(2, -1)):
            m = w.shape[-1]
            a = pos[:, axis, None] / 100 ** (torch.arange(0, m, 2) / m)
            c, s = torch.cat([a, a], -1).cos(), torch.cat([a, a], -1).sin()
            out.append(w * c + torch.cat([-w[..., m // 2:], w[..., :m // 2]], -1) * s)
        return torch.cat(out, -1)
    q, k = rope(ln("attn.q_norm", q)), rope(ln("attn.k_norm", k))
    o = (q @ k.transpose(-1, -2) / (d // h) ** 0.5).softmax(-1) @ v
    x = x + sd["ls1.gamma"] * lin("attn.proj", o.transpose(1, 2).reshape(b, n, d))
    return x + sd["ls2.gamma"] * lin("mlp.fc2", gelu(lin("mlp.fc1", ln("norm2", x))))


def test_mirror_backbone_loads_the_checkpoint_and_computes_the_same(tmp_path):
    from rxlab._torch.geo_wm_estimator import (WorldModelBackbone, load_mirror_backbone,
                                               rope_table)
    torch.manual_seed(0)
    d, h = 32, 2
    shapes = {"norm1.weight": (d,), "norm1.bias": (d,), "norm2.weight": (d,), "norm2.bias": (d,),
              "attn.qkv.weight": (3 * d, d), "attn.qkv.bias": (3 * d,), "attn.proj.weight": (d, d),
              "attn.proj.bias": (d,), "attn.q_norm.weight": (16,), "attn.q_norm.bias": (16,),
              "attn.k_norm.weight": (16,), "attn.k_norm.bias": (16,), "ls1.gamma": (d,),
              "ls2.gamma": (d,), "mlp.fc1.weight": (4 * d, d), "mlp.fc1.bias": (4 * d,),
              "mlp.fc2.weight": (d, 4 * d), "mlp.fc2.bias": (d,)}
    sd = {f"visual_geometry_transformer.{s}_blocks.{i}.{k}": torch.randn(v)
          for s in ("frame", "global") for i in range(2) for k, v in shapes.items()}
    fn = tmp_path / "model.safetensors"
    head, data = {"__metadata__": {"format": "pt"}}, b""
    for k, v in dict(sd, **{"depth_head.norm.weight": torch.zeros(3)}).items():
        raw = v.numpy().tobytes()
        head[k] = dict(dtype="F32", shape=list(v.shape), data_offsets=[len(data), len(data) + len(raw)])
        data += raw
    head = json.dumps(head).encode()
    head += b" " * (-len(head) % 8)
    fn.write_bytes(len(head).to_bytes(8, "little") + head + data)
    bb = WorldModelBackbone(d, h, 2, mirror=True, lora_rank=4)
    load_mirror_backbone(bb, fn)
    assert {n.rsplit(".", 1)[1] for n, p in bb.named_parameters() if p.requires_grad} \
        == {"lora_a", "lora_b"}
    pos = torch.tensor([[0, 0], [1, 1], [1, 2], [3, 1], [2, 5]])
    x = torch.randn(2, 5, d)
    for side, blocks in (("frame", bb.local_blocks), ("global", bb.global_blocks)):
        for i, blk in enumerate(blocks):
            pre = f"visual_geometry_transformer.{side}_blocks.{i}."
            ref = _mirror_reference({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)},
                                    x, pos, h)
            assert torch.allclose(blk(x, rope_table(pos, 16)), ref, rtol=1e-4, atol=1e-4)
    load_mirror_backbone(bb, fn, shuffle=True)
    a = bb.local_blocks[1].proj.weight
    b = sd["visual_geometry_transformer.frame_blocks.1.attn.proj.weight"]
    assert not torch.equal(a, b) and torch.equal(a.flatten().sort()[0], b.flatten().sort()[0])
    with pytest.raises(ValueError, match="not in"):
        load_mirror_backbone(WorldModelBackbone(d, h, 3, mirror=True), fn)


# ------------------------------------------------------- estimator and channel

def test_ls_matches_effective_channel_at_high_snr(rt_root):
    """The target (after precoding) is what the DMRS measure."""
    task = _task(max_ut_velocity=0.)
    (_, _, csi, scale), h = task.batch(4, 60.)
    assert h.shape == (4, 1, 4, 2, 1, 14, 48) and csi.shape == (8, 4, 4, 14, 48)
    assert torch.allclose(h.abs().square().mean(), torch.tensor(1.), atol=0.7)
    mask = csi[:, 0, 2]
    assert sorted(mask.sum(-1).nonzero()[:, 1].unique().tolist()) == [2, 11]
    assert (mask.sum((-2, -1)) == 48).all()
    m = mask.bool()
    ls = torch.complex(csi[:, :, 0], csi[:, :, 1]) * scale.reshape(8, 1, 1, 1)
    t = h[:, 0].permute(0, 2, 1, 3, 4, 5).reshape(8, 4, 14, 48)
    sel = m[:, None].expand_as(t)
    nmse = ((ls - t)[sel].abs().square().sum() / t[sel].abs().square().sum()).item()
    assert nmse < 5e-3            # floor: cover-code averaging over 60 kHz, delays to 300 ns
    assert (ls[~sel] == 0).all()


@pytest.mark.parametrize("csi_input", ["ls", "wiener"])
def test_untrained_estimator_equals_classical(rt_root, csi_input):
    task = _task(geowm_csi_input=csi_input)
    cl, h = task.batch(2, 10.)
    task.use_cloud(task.site)
    h_hat, ev = task.est.refine(*cl)
    assert h_hat.shape == h.shape == ev.shape
    assert torch.allclose(h_hat, cl[0]) and torch.allclose(ev, cl[1])
    if csi_input == "ls":
        from sionna.phy.nr import PUSCHLSChannelEstimator
        b = task.source.sample(2, 10., mcs_arr_eval_idx=0)
        ref = PUSCHLSChannelEstimator(task.tx.resource_grid, 1, 1, 2, "lin")(b.y, b.no)[0]
        assert torch.allclose(task.est(b.y, b.no)[0], ref)


def test_windows_cover_a_band_that_is_no_multiple(rt_root):
    task = _task(n_size_bwp=22)                     # 264 = 5.5 windows of 48
    assert task.est._starts == [0, 48, 96, 144, 192, 216]
    class Tag(torch.nn.Module):                     # returns its input
        def forward(self, x, *env):
            return x[:, :, :3]
    cl, _ = task.batch(1, 10.)
    task.est._net = Tag()
    assert torch.equal(task.est._run_net(cl[2]), cl[2][:, :, :3])


def test_training_step_reduces_loss_and_reaches_geometry(rt_root, request):
    from rxlab.train.geowm import estimation_loss
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)                        # tiny tensors: threads only slow it down
    request.addfinalizer(lambda: torch.set_num_threads(n_threads))
    task = _task()
    cl, h = task.batch(4, -5.)
    task.use_cloud(task.site)
    opt = torch.optim.Adam(task.est._net.parameters(), 3e-3)
    first = None
    for _ in range(30):
        loss, terms = estimation_loss(*task.est.refine(*cl), h, cl[1], 0.01)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else terms["nmse"].item()
    print(f"nmse {first:.4f} -> {terms['nmse'].item():.4f}")
    assert terms["nmse"].item() < 0.9 * first
    assert all(p.grad is not None and p.grad.abs().sum() > 0
               for p in task.est._net.geo.parameters())


def test_panel_options_group_beams_and_keep_the_antenna_order():
    from rxlab._torch.geo_wm_estimator import GeoWMNet
    torch.manual_seed(0)
    kw = dict(NET, ant_shape=(2, 4, 8), ant_patch=(2, 2, 2))
    net = GeoWMNet(num_ant=64, beam_domain=True, **kw)
    x = torch.randn(2, 64, 4, 14, 48)
    assert net.tokenize_csi(x[:, net._order]).shape == (2, 8 * 84, 32)
    out = net(x, torch.from_numpy(_cloud()))
    assert out.shape == (2, 64, 3, 14, 48) and out.abs().max() < 1e-6
    # a plane wave ends up in one beam, and the transform is undone
    c = torch.arange(8).repeat(8) * 2 * np.pi * 3 / 8
    w = torch.stack([c.cos(), c.sin()], -1)[None, :, :, None, None].expand(1, -1, -1, 14, 48)
    b = net._beams(w)
    p = b.square().sum(2)[0, :, 0, 0].reshape(2, 4, 8)
    assert p[:, 0, 3].sum() == pytest.approx(64, rel=1e-4)
    torch.testing.assert_close(net._beams(b, inverse=True), w.contiguous(), atol=1e-5, rtol=0)
    # token group 0: both polarisations, rows 0-1, columns 0-1
    assert sorted(net._order[:8].tolist()) == [0, 1, 8, 9, 32, 33, 40, 41]
    assert torch.equal(net._order[net._unorder], torch.arange(64))
    # without beams: a change in one antenna's CSI reaches the same antenna of the output
    net = GeoWMNet(num_ant=64, **kw)
    for e in net.head.moe_fus.experts:
        torch.nn.init.normal_(e[-1].weight, std=1.)
    net.head.moe_tok = torch.nn.Identity()
    net.head.token_proj = torch.nn.Module()
    net.head.token_proj.forward = torch.zeros_like
    y = x.clone()
    y[:, 13] += 1
    d = (net(y) - net(x)).abs().amax((0, 2, 3, 4))
    assert d.nonzero().ravel().tolist() == [13]
    for bad in (dict(ant_shape=(2, 4, 4)), dict(ant_shape=(2, 4, 8), ant_patch=(1, 3, 1)),
                dict(beam_domain=True)):
        with pytest.raises(ValueError):
            GeoWMNet(num_ant=64, **{**NET, **bad})


def test_grid_reaches_the_estimator_and_follows_the_site(rt_root):
    from rxlab._torch.baseline_rx import BaselineReceiver
    from rxlab.train.geowm import estimation_loss, validate
    kw = dict(geowm_net=dict(NET, patch=(1, 1), grid_size=28, grid_patch=7))
    with pytest.raises(FileNotFoundError, match="--grid 28"):
        _task(**kw)
    (rt_root / "data" / "geo").mkdir()
    for i in range(2):
        np.savez(rt_root / "data" / "geo" / f"s{i}_grid28.npz", grid=_grid(28, i), cloud=_cloud(seed=5 + i))
    task = _task(**kw)
    cl, h = task.batch(1, 10.)
    imgs = []
    for i in (0, 1, 0):
        task.use_cloud(i)
        imgs.append(task.est._env[2][0])
    np.testing.assert_array_equal(task.est._env[0], _cloud(seed=5))     # not the geo config's
    assert torch.equal(imgs[0], imgs[2]) and not torch.equal(imgs[0], imgs[1])
    for e in task.est._net.head.moe_fus.experts:
        torch.nn.init.normal_(e[-1].weight, std=1e-2)
    estimation_loss(*task.est.refine(*cl), h, cl[1], 0.01)[0].backward()
    assert all(p.grad.abs().sum() > 0 for p in task.est._net.grid.parameters())
    assert {"net", "no_cloud", "wrong_cloud"} <= set(validate(task, [10.], 1, 1)[0])
    rx = BaselineReceiver(_params(training=False, n_size_bwp_eval=4, **kw))
    assert torch.equal(rx._est._env[2][0], imgs[0])


def test_validation_task_shares_the_net_but_not_the_pilots(rt_root):
    from rxlab.train.geowm import GeoWMTask, validate
    a = _task()
    b = GeoWMTask(_params(), torch.device("cpu"), net=a.est._net)
    assert b.est._net is a.est._net
    for _ in range(3):                              # moves a's random pilots away from b's
        a.batch(1, 10.)
    row = validate(b, [30.], 2, 2)[0]
    assert row["base"] < -15
    assert row["net"] == pytest.approx(row["base"], abs=1e-3)       # untrained


def test_loss_is_bounded_for_a_cancelled_link():
    from rxlab.train.geowm import estimation_loss
    torch.manual_seed(0)
    h = torch.randn(1, 1, 4, 2, 1, 14, 48, dtype=torch.complex64)
    h[:, :, :, 1] *= 1e-4
    ev = torch.full(h.shape, 0.5)
    est = h + 0.5 ** 0.5 * torch.randn_like(h)
    assert estimation_loss(est, ev, h, ev)[1]["nmse"] < 1.5


def test_receiver_needs_one_site_and_decodes(rt_root):
    from rxlab._torch.baseline_rx import BaselineReceiver
    from rxlab._nrx.sim_source import SimSource
    sp = _params(training=False, n_size_bwp_eval=4)
    rx, src = BaselineReceiver(sp), SimSource(sp)
    b = src.sample(4, 25.)
    assert rx(b.y, b.no).shape == b.bits.shape
    sp.geo_config_eval = ["geo/s0.yaml", "geo/s1.yaml"]
    with pytest.raises(ValueError, match="exactly one"):
        BaselineReceiver(sp)


def test_presets():
    for det in ("lmmse", "kbest"):
        s = preset(f"baseline_geowm_{det}")
        assert (s.estimator, s.detector) == ({"type": "geowm"}, det)
        assert legacy_recipe(f"baseline_geowm_{det}").weights[0].target == "_receiver._est._net"
