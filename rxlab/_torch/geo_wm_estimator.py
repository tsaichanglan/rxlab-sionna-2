"""Geometry-aware world-model channel estimator (``baseline_geowm_*``).

Backbone and head follow the EMWM (arXiv:2608.17769, Figs. 3 and 4); the camera
images are replaced by the point cloud of the buildings and obstacles around
the BS (ChannelFM-GT, arXiv:2612.12853, Eqs. (3)-(4)), read from a geo config::

    DMRS CSI (LS or Wiener) -> CSI tokenization --+
                                                  +-> 24 x (local, global) -> CSI head -> H
    point cloud [N_pc, 5]   -> geo tokenization --+
    height grid [n * n, 5]  -> 14 x 14 patches ---+   (optional)

Shapes, with B' = batch x users (x frequency windows), A BS antennas:

==================  =======================================================
CSI input           ``[B', A, 4, S, F]`` Re, Im, pilot mask, log10 error var.
CSI tokens          ``[B', A * (S/pt) * (F/pf), d]``
geo tokens          ``[N_g (+ (n/14)^2), d]`` (one site per BS, shared by the batch)
backbone output     ``[B', N, 2d]`` = [local ; global] of the last stage
head output         ``[B', A, 3, S, F]`` correction (Re, Im), log err_var ratio
==================  =======================================================

As in the EMWM (Eq. (12)), every CSI entry is one token (``patch=(1, 1)``), and
only the image-like input is cut into patches: with ``grid_size=518`` the height
grid of the site (:func:`rxlab.data.rt.scene_grid`) takes the place of a 518 x
518 camera image and gives 37 x 37 = 1369 tokens. It holds no walls, so the point
cloud stays as a second geometry input. ``patch=(2, 4)`` groups the CSI entries
of pt symbols x pf subcarriers instead, which is cheaper.

Large panels: ``ant_shape=(pol, rows, cols)`` gives the layout of the A antennas
(polarisation slowest, column fastest). ``beam_domain`` transforms Re/Im to beams
(orthonormal 2-D DFT over rows and columns) for the network and its correction
back to antennas. ``ant_patch`` groups neighbouring antennas or beams, e.g.
``(2, 2, 2)``, into one token, and a group takes the place of an antenna in the
local attention: A * nt * nf tokens become A / prod(ant_patch) * nt * nf.

Differences from the EMWM: the pilot
mask and the error variance are extra input channels; the head predicts a
correction to the classical estimate, zero at initialisation, so an untrained
network returns the LS/Wiener estimate; no depth head, no LoRA (the backbone is
trained from scratch). The EMWM does not say how tokens are grouped for local
attention; here each BS antenna is a group and the geometry (cloud and grid
together) is one more.

The UE position is not known and not an input.
"""

import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from sionna.phy.nr import PUSCHLSChannelEstimator
from torch import nn
from torch.utils.checkpoint import checkpoint

__all__ = ["GeoWMNet", "GeoWMChannelEstimator", "farthest_point_groups",
           "load_mirror_backbone"]

NUM_CSI_CHANNELS = 4


def _material(sigma, eps):
    """Network features of a material; sigma spans 0 .. 1e7 S/m (metal), eps 1 .. ~30."""
    return torch.stack([torch.log10(sigma + 1e-4) / 4.0, torch.log2(eps) / 2.0], -1)


# ---------------------------------------------------------------- tokenization

def farthest_point_groups(xyz, num_groups, group_size):
    """Farthest-point centres and their nearest neighbours.

    ``xyz`` [N, 3] -> centre indices [G], neighbour indices [G, K]. Starts at the
    point closest to the BS (the origin), so the result is deterministic. Clouds
    with fewer than G (or K) points repeat points."""
    n = xyz.shape[0]
    idx = torch.empty(num_groups, dtype=torch.long, device=xyz.device)
    dist = torch.full((n,), float("inf"), device=xyz.device)
    cur = xyz.square().sum(-1).argmin()
    for g in range(num_groups):
        idx[g] = cur
        dist = torch.minimum(dist, (xyz - xyz[cur]).square().sum(-1))
        cur = dist.argmax()
    knn = torch.cdist(xyz[idx], xyz).topk(min(group_size, n), largest=False).indices
    return idx, knn


class GeoTokenizer(nn.Module):
    """[N_pc, 5] (x, y, height, sigma, eps) -> [N_g, d]: PointNet per local group
    plus an embedding of the group centre relative to the BS."""

    def __init__(self, d_model, num_groups=256, group_size=32, num_freqs=8,
                 coord_scale=100.0):
        super().__init__()
        self.num_groups, self.group_size = int(num_groups), int(group_size)
        self._scale = float(coord_scale)
        self.register_buffer("_freqs", math.pi * 2.0 ** torch.arange(-2, num_freqs - 2),
                             persistent=False)
        self.point_mlp = nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, 128),
                                       nn.GELU(), nn.Linear(128, d_model))
        self.center_mlp = nn.Sequential(nn.Linear(4 + 6 * num_freqs, d_model), nn.GELU(),
                                        nn.Linear(d_model, d_model))
        self.norm = nn.LayerNorm(d_model)

    def groups(self, points):
        return farthest_point_groups(points[:, :3], self.num_groups, self.group_size)

    def embed_position(self, xyz):
        """Positions [G, 3] in metres relative to the BS -> [G, d]."""
        c = xyz / self._scale
        ang = (c[..., None] * self._freqs).flatten(1)
        return self.center_mlp(torch.cat([c, c.norm(dim=-1, keepdim=True),
                                          ang.sin(), ang.cos()], -1))

    def forward(self, points, groups=None):
        idx, knn = groups if groups is not None else self.groups(points)
        xyz = points[:, :3]
        mat = _material(points[:, 3], points[:, 4])
        local = (xyz[knn] - xyz[idx][:, None]) * (10.0 / self._scale)
        feat = self.point_mlp(torch.cat([local, mat[knn]], -1)).amax(1)
        return self.norm(feat + self.embed_position(xyz[idx]))


class GridTokenizer(nn.Module):
    """Height grid [n * n, 5] (rows as in :func:`rxlab.data.rt.scene_grid`) ->
    [(n / patch)^2, d]: one linear projection per patch x patch cells, the image
    tokenization of the EMWM (Eqs. (9)-(10)) with channels height, sigma, eps."""

    def __init__(self, d_model, grid_size=518, patch=14, height_scale=20.0):
        super().__init__()
        if grid_size % patch:
            raise ValueError(f"grid_size {grid_size} is not a multiple of grid_patch {patch}")
        self.grid_size, self.patch = int(grid_size), int(patch)
        self.num_tokens = (self.grid_size // self.patch) ** 2
        self._scale = float(height_scale)
        self.proj = nn.Conv2d(3, d_model, self.patch, stride=self.patch)
        self.norm = nn.LayerNorm(d_model)

    def prepare(self, grid):
        """-> image [3, n, n] and patch centres [(n / patch)^2, 3] (mean position)."""
        n = self.grid_size
        if grid.ndim != 2 or tuple(grid.shape) != (n * n, 5):
            raise ValueError(f"height grid must be [{n * n}, 5], got {tuple(grid.shape)}")
        g = grid.reshape(n, n, 5)
        img = torch.cat([g[..., 2:3] / self._scale, _material(g[..., 3], g[..., 4])], -1)
        cen = F.avg_pool2d(g[..., :3].permute(2, 0, 1), self.patch).flatten(1).T
        return img.permute(2, 0, 1), cen

    def forward(self, prepared, embed_position):
        img, cen = prepared
        return self.norm(self.proj(img[None])[0].flatten(1).T + embed_position(cen))


# -------------------------------------------------------------------- backbone

def rope_table(pos, head_dim, base=100.0):
    """2-D rotary embedding for integer positions ``pos`` [N, 2]: (cos, sin), each
    [N, head_dim/2]; half of the angles per axis. Position (0, 0) is no rotation."""
    q = head_dim // 4
    inv = base ** (-torch.arange(q, device=pos.device, dtype=torch.float32) / q)
    ang = (pos.float()[..., None] * inv).flatten(-2)
    return ang.cos(), ang.sin()


def _rotate(x, rope):
    cos, sin = (r.to(x.dtype) for r in rope)
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank term, zero at the start
    (EMWM Eq. (17)): W0 + alpha / rank * B A."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self._k = alpha / rank

    def forward(self, x):
        return self.base(x) + self._k * F.linear(F.linear(x, self.lora_a), self.lora_b)


class Block(nn.Module):
    """LayerNorm -> attention -> + ; LayerNorm -> feed-forward -> + (EMWM Fig. 3).

    ``mirror``: the block of HunyuanWorld-Mirror (arXiv:2510.10726), so that its
    weights can be loaded: q and k are normalised, each residual has a learned
    scale, and the rotary embedding pairs features within each axis's half."""

    def __init__(self, d_model, num_heads, mlp_ratio=4, mirror=False):
        super().__init__()
        self._h = num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, mlp_ratio * d_model), nn.GELU(),
                                 nn.Linear(mlp_ratio * d_model, d_model))
        self._mirror = bool(mirror)
        if mirror:
            self.q_norm = nn.LayerNorm(d_model // num_heads)
            self.k_norm = nn.LayerNorm(d_model // num_heads)
            self.scale1 = nn.Parameter(torch.full((d_model,), 0.01))
            self.scale2 = nn.Parameter(torch.full((d_model,), 0.01))

    def forward(self, x, rope):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, n, 3, self._h, -1).permute(2, 0, 3, 1, 4)
        if self._mirror:
            # (axis, pair, freq) -> (pair, axis, freq), the order _rotate expects; the
            # attention weights only see q.k, so the order need not be restored
            q, k = (norm(u).unflatten(-1, (2, 2, -1)).transpose(-3, -2).flatten(-3)
                    for norm, u in ((self.q_norm, q), (self.k_norm, k)))
        o = F.scaled_dot_product_attention(_rotate(q, rope), _rotate(k, rope), v)
        o = self.proj(o.transpose(1, 2).reshape(b, n, d))
        if self._mirror:
            x = x + self.scale1 * o
            return x + self.scale2 * self.mlp(self.norm2(x))
        x = x + o
        return x + self.mlp(self.norm2(x))


class WorldModelBackbone(nn.Module):
    """``num_stages`` x (local block, global block); returns the CSI and geo
    tokens' [local ; global] features of the last stage (EMWM Eq. (16))."""

    def __init__(self, d_model, num_heads, num_stages=24, grad_checkpoint=False,
                 mirror=False, lora_rank=0, lora_alpha=32):
        super().__init__()
        self._ckpt = bool(grad_checkpoint)      # less memory, about one more forward pass
        self.local_blocks = nn.ModuleList(Block(d_model, num_heads, mirror=mirror)
                                          for _ in range(num_stages))
        self.global_blocks = nn.ModuleList(Block(d_model, num_heads, mirror=mirror)
                                           for _ in range(num_stages))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        for blk in [*self.local_blocks, *self.global_blocks]:      # GPT-2 residual scaling
            for lin in (blk.proj, blk.mlp[-1]):
                nn.init.trunc_normal_(lin.weight, std=0.02 / math.sqrt(4 * num_stages))
        if lora_rank:                           # everything else in the backbone is frozen
            self.requires_grad_(False)
            for blk in [*self.local_blocks, *self.global_blocks]:
                blk.qkv = LoRALinear(blk.qkv, int(lora_rank), float(lora_alpha))

    def forward(self, x, num_ant, num_csi, rope):
        """``x`` [B, A*num_csi + N_g, d]; ``rope`` tables for that sequence."""
        b, n, d = x.shape
        nc = num_ant * num_csi
        r_ant = tuple(r[:num_csi] for r in rope)
        r_geo = tuple(r[nc:] for r in rope)


        def stage(local, glob, x):
            csi = local(x[:, :nc].reshape(b * num_ant, num_csi, d), r_ant).reshape(b, nc, d)
            loc = torch.cat([csi, local(x[:, nc:], r_geo)], 1) if n > nc else csi
            return loc, glob(loc, rope)
        loc = x
        for blocks in zip(self.local_blocks, self.global_blocks):
            if self._ckpt and torch.is_grad_enabled():
                loc, x = checkpoint(stage, *blocks, x, use_reentrant=False)
            else:
                loc, x = stage(*blocks, x)
        return torch.cat([loc, x], -1)


def _read_safetensors(path):
    """{name: tensor} of a .safetensors file with F32 tensors, memory-mapped."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(n))
    head.pop("__metadata__", None)
    raw = np.memmap(path, np.uint8, "c", offset=8 + n)      # "c": writes stay in memory
    out = {}
    for k, v in head.items():
        if v["dtype"] != "F32":
            raise ValueError(f"{path}: {k} is {v['dtype']}, only F32 is supported")
        i, j = v["data_offsets"]
        out[k] = torch.from_numpy(raw[i:j]).view(torch.float32).reshape(v["shape"])
    return out


def load_mirror_backbone(backbone, path, shuffle=False, seed=0):
    """Copy the frame and global blocks of the HunyuanWorld-Mirror checkpoint
    ``path`` (model.safetensors) into a ``mirror`` backbone; strict.

    ``shuffle``: permute the entries of every tensor. This keeps each tensor's
    distribution but nothing that was learned: the control for pretraining."""
    names = {"attn.qkv": "qkv", "attn.proj": "proj", "attn.q_norm": "q_norm",
             "attn.k_norm": "k_norm", "norm1": "norm1", "norm2": "norm2",
             "mlp.fc1": "mlp.0", "mlp.fc2": "mlp.2", "ls1.gamma": "scale1", "ls2.gamma": "scale2"}
    want = {k.replace("qkv.base.", "qkv."): v for k, v in backbone.state_dict().items()
            if ".lora_" not in k}
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for src, t in sorted(_read_safetensors(path).items()):
            part = src.split(".")
            if part[0] != "visual_geometry_transformer" or part[1] not in ("frame_blocks",
                                                                          "global_blocks"):
                continue
            rest = ".".join(part[3:])
            old = next(n for n in names if rest == n or rest.startswith(n + "."))
            side = "local_blocks" if part[1] == "frame_blocks" else "global_blocks"
            dst = want.pop(f"{side}.{part[2]}.{names[old]}{rest[len(old):]}")
            if t.shape != dst.shape:
                raise ValueError(f"{src}: {tuple(t.shape)}, expected {tuple(dst.shape)}")
            if shuffle:
                t = t.flatten()[torch.randperm(t.numel(), generator=gen)].reshape(t.shape)
            dst.copy_(t)
    if want:
        raise ValueError(f"not in {path}: {sorted(want)[:5]} ...")


# ------------------------------------------------------------------------ head

def _conv(i, o, k=3):
    return nn.Conv2d(i, o, k, padding=k // 2)


class _ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(_conv(c, c), nn.ReLU(), _conv(c, c), nn.ReLU())

    def forward(self, x):
        return x + self.body(x)


class MoE(nn.Module):
    """Gated mixture of convolutional experts (EMWM Eqs. (21)-(22), Fig. 4)."""

    def __init__(self, c_in, c, num_experts=5, c_out=None):
        super().__init__()
        self.gate = nn.Sequential(_conv(c_in, c, 5), nn.ReLU(), _conv(c, c), nn.ReLU())
        self.gate_mlp = nn.Sequential(nn.Linear(c, c), nn.ReLU(), nn.Linear(c, num_experts))

        def expert():
            layers = [_conv(c_in, c), nn.ReLU(), _ResBlock(c), _conv(c, c), nn.ReLU()]
            if c_out is not None:
                last = _conv(c, c_out)
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)
                layers.append(last)
            return nn.Sequential(*layers)
        self.experts = nn.ModuleList(expert() for _ in range(num_experts))

    def forward(self, x):
        pi = self.gate_mlp(self.gate(x).mean((-2, -1))).softmax(-1)
        return sum(pi[:, k, None, None, None] * e(x) for k, e in enumerate(self.experts))


class CSIHead(nn.Module):
    """CSI tokens + input CSI -> correction and log error-variance ratio
    (EMWM Eq. (23)); antennas are in the batch dimension."""

    def __init__(self, d_in, patch, channels=32, num_experts=5, ants_per_token=1):
        super().__init__()
        self._patch, self._c, self._apt = patch, channels, ants_per_token
        self.norm = nn.LayerNorm(d_in)
        self.unpatch = nn.Linear(d_in, ants_per_token * channels * patch[0] * patch[1])
        self.token_proj = nn.Sequential(_conv(channels, channels), nn.ReLU(),
                                        _conv(channels, channels))
        self.moe_csi = MoE(NUM_CSI_CHANNELS, channels, num_experts)
        self.moe_tok = MoE(channels, channels, num_experts)
        self.moe_fus = MoE(2 * channels, channels, num_experts, c_out=3)

    def forward(self, z, csi, nt, nf):
        pt, pf = self._patch
        z = self.unpatch(self.norm(z)).reshape(-1, nt, nf, self._apt, self._c, pt, pf)
        z = z.permute(0, 3, 4, 1, 5, 2, 6).reshape(-1, self._c, nt * pt, nf * pf)
        return self.moe_fus(torch.cat([self.moe_csi(csi), self.moe_tok(self.token_proj(z))], 1))


# --------------------------------------------------------------------- network

class GeoWMNet(nn.Module):
    def __init__(self, num_ant, num_sym=14, num_sub=48, patch=(1, 1), d_model=384,
                 num_heads=6, num_stages=24, num_geo_tokens=256, geo_group_size=32,
                 head_channels=32, num_experts=5, grid_size=None, grid_patch=14,
                 grad_checkpoint=False, mirror=False, lora_rank=0, lora_alpha=32,
                 ant_shape=None, beam_domain=False, ant_patch=(1, 1, 1)):
        super().__init__()
        pt, pf = patch
        if ant_shape is None:
            if beam_domain or tuple(ant_patch) != (1, 1, 1):
                raise ValueError("beam_domain and ant_patch need ant_shape")
            ant_shape = (1, 1, num_ant)
        self.ant_shape = tuple(int(v) for v in ant_shape)
        self.ant_patch = tuple(int(v) for v in ant_patch)
        if math.prod(self.ant_shape) != num_ant:
            raise ValueError(f"ant_shape {self.ant_shape} is not {num_ant} antennas")
        if any(n % p for n, p in zip(self.ant_shape, self.ant_patch)):
            raise ValueError(f"ant_shape {self.ant_shape} is not a multiple of ant_patch "
                             f"{self.ant_patch}")
        self.beam_domain = bool(beam_domain)
        apt = math.prod(self.ant_patch)
        self.num_groups = int(num_ant) // apt
        if num_sym % pt or num_sub % pf:
            raise ValueError(f"grid {num_sym}x{num_sub} is not a multiple of patch {patch}")
        if d_model % num_heads or (d_model // num_heads) % 4:
            raise ValueError("d_model / num_heads must be a multiple of 4")
        self.num_ant, self.num_sym, self.num_sub = int(num_ant), int(num_sym), int(num_sub)
        self.patch = (int(pt), int(pf))
        self.nt, self.nf = num_sym // pt, num_sub // pf
        self.head_dim = d_model // num_heads
        self.csi_embed = nn.Linear(NUM_CSI_CHANNELS * apt * pt * pf, d_model)
        self.pos_grid = nn.Parameter(0.02 * torch.randn(1, 1, self.nt * self.nf, d_model))
        self.pos_ant = nn.Parameter(0.02 * torch.randn(1, self.num_groups, 1, d_model))
        # CSI, cloud (, grid)
        self.type_embed = nn.Parameter(0.02 * torch.randn(3 if grid_size else 2, d_model))
        self.geo = GeoTokenizer(d_model, num_geo_tokens, geo_group_size)
        self.grid = GridTokenizer(d_model, grid_size, grid_patch) if grid_size else None
        self.backbone = WorldModelBackbone(d_model, num_heads, num_stages, grad_checkpoint,
                                           mirror, lora_rank, lora_alpha)
        self._mirror = bool(mirror)
        self.head = CSIHead(2 * d_model, self.patch, head_channels, num_experts, apt)
        t, f = torch.meshgrid(torch.arange(self.nt), torch.arange(self.nf), indexing="ij")
        self.register_buffer("_pos", torch.stack([t, f], -1).reshape(-1, 2), persistent=False)
        # antennas in token order: group by group
        (p, m, n), (pp, pm, pn) = self.ant_shape, self.ant_patch
        order = torch.arange(num_ant).reshape(p // pp, pp, m // pm, pm, n // pn, pn)
        order = order.permute(0, 2, 4, 1, 3, 5).reshape(-1)
        self.register_buffer("_order", order, persistent=False)
        self.register_buffer("_unorder", order.argsort(), persistent=False)

    def _beams(self, x, inverse=False):
        """Orthonormal DFT of [B, A, 2 (Re, Im), S, F] over panel rows and columns."""
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            z = torch.complex(x[:, :, 0], x[:, :, 1]).unflatten(1, self.ant_shape)
            z = (torch.fft.ifft2 if inverse else torch.fft.fft2)(z, dim=(2, 3), norm="ortho")
            z = z.flatten(1, 3)
            return torch.stack([z.real, z.imag], 2)

    def tokenize_csi(self, x):
        """[B, A, 4, S, F] in token order -> [B, num_groups * nt * nf, d]"""
        b, a, c = x.shape[:3]
        pt, pf = self.patch
        g, c = self.num_groups, c * (a // self.num_groups)
        x = x.reshape(b, g, c, self.nt, pt, self.nf, pf).permute(0, 1, 3, 5, 2, 4, 6)
        z = self.csi_embed(x.reshape(b, g, self.nt * self.nf, c * pt * pf))
        return (z + self.pos_grid + self.pos_ant + self.type_embed[0]).flatten(1, 2)

    def tokenize_geo(self, points, groups=None, grid=None):
        """Cloud tokens, then the grid tokens if the network has a grid input:
        [N_g (+ num_grid_tokens), d]. ``grid``: output of ``self.grid.prepare``."""
        if (self.grid is None) != (grid is None):
            raise ValueError("a height grid is needed for, and only for, a network with "
                             "grid_size")
        geo = self.geo(points, groups) + self.type_embed[1]
        if grid is None:
            return geo
        return torch.cat([geo, self.grid(grid, self.geo.embed_position) + self.type_embed[2]])

    def forward(self, csi, points=None, groups=None, grid=None):
        """``csi`` [B, A, 4, S, F]; ``points`` [N_pc, 5] or None (no geometry);
        ``grid``: see :meth:`tokenize_geo` -> [B, A, 3, S, F]."""
        b, a = csi.shape[:2]
        n_csi, g = self.nt * self.nf, self.num_groups
        if self.beam_domain:
            csi = torch.cat([self._beams(csi[:, :, :2]), csi[:, :, 2:]], 2)
        csi = csi[:, self._order]
        tok = self.tokenize_csi(csi)
        # HunyuanWorld-Mirror counts patches from 1; (0, 0) is for tokens without a position
        pos = self._pos.repeat(g, 1) + int(self._mirror)
        if points is not None:
            geo = self.tokenize_geo(points, groups, grid)
            tok = torch.cat([tok, geo[None].expand(b, -1, -1)], 1)          # Eq. (13)
            pos_geo = pos.new_zeros(geo.shape[0], 2)
            if self._mirror and self.grid is not None:
                m = self.grid.grid_size // self.grid.patch
                i = torch.arange(m * m, device=pos.device)
                pos_geo[-m * m:] = torch.stack([i // m, i % m], -1) + 1
            pos = torch.cat([pos, pos_geo])
        out = self.backbone(tok, g, n_csi, rope_table(pos, self.head_dim))
        z = out[:, :g * n_csi].reshape(b * g, n_csi, -1)                    # Eq. (20)
        y = self.head(z, csi.flatten(0, 1), self.nt, self.nf)
        y = y.reshape(b, a, 3, self.num_sym, self.num_sub)[:, self._unorder]
        if not self.beam_domain:
            return y
        # the DFT spreads the error of every beam evenly over the antennas of its
        # polarisation: an antenna's variance ratio is the mean over those beams
        v = y[:, :, 2].float().clamp(-10., 10.).exp().unflatten(1, self.ant_shape)
        v = v.mean((2, 3), keepdim=True).log().expand(-1, -1, *self.ant_shape[1:], -1, -1)
        return torch.cat([self._beams(y[:, :, :2], inverse=True),
                          v.flatten(1, 3)[:, :, None]], 2)


# ------------------------------------------------------------------- estimator

class GeoWMChannelEstimator(PUSCHLSChannelEstimator):
    """Drop-in for ``PUSCHLSChannelEstimator``.

    ``csi_input="ls"``: the network sees the LS estimates at the DMRS and zeros
    elsewhere, and corrects the LS + linear estimate. ``"wiener"``: it sees and
    corrects the output of ``interpolator`` (an LMMSE interpolator).

    The band is processed in windows of ``window_prb`` PRB. ``points`` is the
    cloud of the geo config and ``grid`` its height grid [n * n, 5], for a network
    with ``grid_size``; :meth:`set_environment` changes them.
    """

    def __init__(self, resource_grid, dmrs_length, dmrs_additional_position,
                 num_cdm_groups_without_data, num_rx_ant, points=None, csi_input="ls",
                 interpolator=None, window_prb=4, max_windows=256, net_kwargs=None, grid=None,
                 **kwargs):
        if csi_input not in ("ls", "wiener"):
            raise ValueError(f"csi_input must be 'ls' or 'wiener', got {csi_input!r}")
        if (csi_input == "wiener") != (interpolator is not None):
            raise ValueError("an interpolator is needed for, and only for, csi_input='wiener'")
        super().__init__(resource_grid=resource_grid, dmrs_length=dmrs_length,
                         dmrs_additional_position=dmrs_additional_position,
                         num_cdm_groups_without_data=num_cdm_groups_without_data,
                         interpolation_type="lin", interpolator=interpolator, **kwargs)
        rg = resource_grid
        self._csi_input = csi_input
        self._num_sym = int(rg.num_ofdm_symbols)
        self._num_eff_sub = int(rg.num_effective_subcarriers)
        self._win = 12 * int(window_prb)
        self._max_windows = int(max_windows)
        if self._num_eff_sub < self._win:
            raise ValueError(f"{self._num_eff_sub} subcarriers < window of {self._win}")
        starts = list(range(0, self._num_eff_sub - self._win + 1, self._win))
        if starts[-1] + self._win < self._num_eff_sub:
            starts.append(self._num_eff_sub - self._win)     # last window overlaps
        self._starts = starts
        self._net = GeoWMNet(num_ant=num_rx_ant, num_sym=self._num_sym, num_sub=self._win,
                             **(net_kwargs or {})).to(self.device)
        self._env = (None, None, None)          # points, their groups, prepared grid
        self._env_cache = {}
        self.set_environment(points, grid=grid)

    def set_environment(self, points, key=None, grid=None):
        """Use the cloud ``points`` [N_pc, 5] and, for a network with ``grid_size``,
        the height grid ``grid`` [n * n, 5] (``points`` None: no geometry at all).
        The prepared input is kept per ``key``, so switching sites is cheap."""
        if points is None:
            self._env = (None, None, None)
            return
        if key is not None and key in self._env_cache:
            self._env = self._env_cache[key]
            return
        net = self._net
        if (net.grid is None) != (grid is None):
            raise ValueError("a height grid is needed for, and only for, a network with "
                             "grid_size")

        def tensor(v):
            return torch.as_tensor(v, dtype=torch.float32, device=net.pos_ant.device)
        p = tensor(points)
        self._env = (p, net.geo.groups(p),
                     None if grid is None else net.grid.prepare(tensor(grid)))
        if key is not None:
            self._env_cache[key] = self._env

    def _environment(self, device):
        p, grp, grid = self._env
        if p is not None and p.device != device:
            self._env = (p.to(device), tuple(g.to(device) for g in grp),
                         None if grid is None else tuple(g.to(device) for g in grid))
        return self._env

    def _pilot_grid(self, v):
        """[..., T, S, P] at the pilots -> [..., T, S, sym, sub], zeros elsewhere."""
        out = v.new_zeros(*v.shape[:-1], self._num_sym * self._num_eff_sub)
        ind = self._pilot_ind.to(v.device).expand(v.shape)
        return out.scatter_(-1, ind, v).unflatten(-1, (self._num_sym, self._num_eff_sub))

    def classical(self, y, no):
        """Classical estimate and the network's CSI input:
        ``(h_base, err_base, csi [N, A, 4, S, F], scale)``."""
        h_p, ev_p = self.estimate_at_pilot_locations(self._extract_pilots(y), no)
        ev_p = ev_p.expand(h_p.shape)
        h_base, ev_base = self._interpol(h_p, ev_p)
        ev_base = ev_base.real.clamp_min(1e-12).expand(h_base.shape)
        pil = self._pilot_pattern.pilots.to(h_p.device).abs() > 0
        mask = self._pilot_grid(pil.expand(h_p.shape).to(ev_p.dtype))
        # one scale per user, over its antennas and the grid: [B, R, 1, T, S, 1, 1]
        scale = h_base.abs().square().mean((2, 5, 6), keepdim=True).sqrt().clamp_min(1e-9)
        if self._csi_input == "ls":
            h_in, ev_in = self._pilot_grid(h_p), self._pilot_grid(ev_p)
            known = mask
        else:
            h_in, ev_in, known = h_base, ev_base, torch.ones_like(mask)
        h_in = h_in / scale
        lev = known * (ev_in / scale.square()).clamp(1e-8, 1e4).log10()
        csi = torch.stack([h_in.real, h_in.imag, mask, lev], dim=5)   # [B,R,A,T,S,4,sym,sub]
        csi = csi.permute(0, 1, 3, 4, 2, 5, 6, 7).flatten(0, 3)
        return h_base, ev_base, csi.float(), scale

    def _run_net(self, csi):
        env = self._environment(csi.device)
        w = self._win
        x = torch.stack([csi[..., s:s + w] for s in self._starts], 1).flatten(0, 1)
        chunks = [x] if torch.is_grad_enabled() else x.split(self._max_windows)
        out = torch.cat([self._net(c, *env).float() for c in chunks])
        out = out.unflatten(0, (-1, len(self._starts)))
        if len(self._starts) == 1:
            return out[:, 0]
        full = out.new_zeros(*out.shape[:1], *out.shape[2:-1], self._num_eff_sub)
        for i, s in enumerate(self._starts):
            full[..., s:s + w] = out[:, i]
        return full

    def refine(self, h_base, ev_base, csi, scale):
        b, r, a, t, s = h_base.shape[:5]
        out = self._run_net(csi).unflatten(0, (b, r, t, s)).permute(0, 1, 4, 2, 3, 5, 6, 7)
        h_hat = h_base + torch.complex(out[..., 0, :, :], out[..., 1, :, :]) * scale
        err_var = ev_base * out[..., 2, :, :].clamp(-10., 10.).exp()
        return h_hat.to(h_base.dtype), err_var

    def call(self, y, no):
        return self.refine(*self.classical(y, no))
