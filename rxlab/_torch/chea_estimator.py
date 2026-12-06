# Mahdi Abdollahpour
# 2026
# mahdi.abdollahpour@studio.unibo.it
#
# Sionna 2.2 port (PyTorch) of rxlab/_tf/chea_estimator.py, which copies
# CHEA / CHEAStage / CHEAStack from ~/Git/deep-echo blocks/chea.py
# (commit 97c89cb). The computation is a line-by-line translation; see the TF
# module for the architecture description.

"""CHEA: Channel Estimation Attention -- ported from DeepEcho.

    input  [N, F, 14, 2]  LS+linear estimate per (batch, rx-ant, user, stream)
    pilots = x[:, ::pilot_stride, pilot_syms, :]           -> [N, F', 2 sym, 2]
    HR branch : 12-subcarrier patches in windows of hr_prbs PRBs -> encoder
    LR branch : avg-pool by pool_factor, windows of lr_prbs PRBs -> encoder
    decoder   : every HR patch group cross-attends to its LR tokens
    residual  : refined = pilots + s * (decoded - pilots), s init 1e-3
    upsample  : per-PRB Dense (method I) pilot grid -> 12 x 14 x 2 full grid

Not identity-at-init: an untrained CHEA emits garbage, so evaluation refuses
to run without weights.

Weight order. Keras saves only the weights of layers that were called. The TF
classes create layers they never call (CHEAStack inherits CHEA's whole
encoder/decoder but only uses ``_ups_fc`` and its stages; the default
``lr_cross_attn`` decoder never calls ``_hr_out``, ``_lr_out`` or
``_dec_skip_proj``; the ``fc3`` decoder never calls ``_fc3_1``). The torch
classes create exactly the layers that are called, in the TF assignment order,
so a TF weight file loads strictly by position.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from sionna.phy.nr import PUSCHLSChannelEstimator
from torch import nn

from .err_var import MeasuredErrVarMixin
from .keras_layers import Conv2D, Dense, LayerNormalization, get_activation


def _ceil_to_multiple(value: int, multiple: int) -> int:
    assert multiple > 0, f"multiple must be positive, got {multiple}"
    return ((int(value) + multiple - 1) // multiple) * multiple


def _lcm(a: int, b: int) -> int:
    a, b = int(a), int(b)
    assert a > 0 and b > 0, f"lcm inputs must be positive, got {a}, {b}"
    return abs(a * b) // math.gcd(a, b)


def _gelu_tanh(x):
    return F.gelu(x, approximate="tanh")


def _apply_token_mask(x, mask):
    """Zero masked tokens."""
    if mask is None:
        return x
    return x * mask[..., None].to(x.dtype)


class PosEncoding(nn.Module):
    """Learnable additive positional encoding [1, seq, d_model] (init zeros)."""

    def __init__(self, seq_len: int, d_model: int, **kwargs):
        super().__init__()
        self.embed = nn.Parameter(torch.zeros(1, seq_len, d_model))

    def forward(self, x):
        return x + self.embed


class _MHA(nn.Module):
    """Scaled dot-product multi-head attention with additive -1e9 masking."""

    def __init__(self, d_model: int, n_heads: int, **kwargs):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model, self.n_heads = d_model, n_heads
        self.d_head = d_model // n_heads
        self.scale = float(self.d_head) ** -0.5
        self.q_proj = Dense(d_model)
        self.k_proj = Dense(d_model)
        self.v_proj = Dense(d_model)
        self.out = Dense(d_model)

    def forward(self, x, kv=None, q_mask=None, kv_mask=None):
        src = x if kv is None else kv
        if kv is None and kv_mask is None:
            kv_mask = q_mask
        B, Sq, Sk = x.shape[0], x.shape[1], src.shape[1]
        H, D = self.n_heads, self.d_head

        def split(t, S):
            return t.reshape(B, S, H, D).transpose(1, 2)

        q = split(self.q_proj(x), Sq)
        k = split(self.k_proj(src), Sk)
        v = split(self.v_proj(src), Sk)
        scores = q @ k.transpose(-1, -2) * self.scale
        if kv_mask is not None:
            m = kv_mask[:, None, None, :].to(scores.dtype)
            scores = scores + (1.0 - m) * -1e9
        attn = torch.softmax(scores, dim=-1) @ v
        attn = attn.transpose(1, 2).reshape(B, Sq, self.d_model)
        return _apply_token_mask(self.out(attn), q_mask)


class _FFN(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, depth: int = 2, **kwargs):
        super().__init__()
        assert depth >= 2, f"ffn_depth must be >= 2, got {depth}"
        self._fcs = nn.ModuleList([Dense(ffn_dim) for _ in range(depth - 1)]
                                  + [Dense(d_model)])

    def forward(self, x):
        for fc in self._fcs[:-1]:
            x = _gelu_tanh(fc(x))
        return self._fcs[-1](x)


class _EncoderBlock(nn.Module):
    """Pre-LN transformer encoder block."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, ffn_depth: int = 2, **kwargs):
        super().__init__()
        self.ln1 = LayerNormalization(epsilon=1e-5)
        self.attn = _MHA(d_model, n_heads)
        self.ln2 = LayerNormalization(epsilon=1e-5)
        self.ffn = _FFN(d_model, ffn_dim, depth=ffn_depth)

    def forward(self, x, token_mask=None):
        x = _apply_token_mask(x, token_mask)
        x = x + self.attn(self.ln1(x), q_mask=token_mask, kv_mask=token_mask)
        x = _apply_token_mask(x, token_mask)
        x = x + self.ffn(self.ln2(x))
        return _apply_token_mask(x, token_mask)


class _DecoderBlock(nn.Module):
    """Pre-LN transformer decoder block."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, ffn_depth: int = 2, **kwargs):
        super().__init__()
        self.ln1 = LayerNormalization(epsilon=1e-5)
        self.self_attn = _MHA(d_model, n_heads)
        self.ln2 = LayerNormalization(epsilon=1e-5)
        self.cross_attn = _MHA(d_model, n_heads)
        self.ln3 = LayerNormalization(epsilon=1e-5)
        self.ffn = _FFN(d_model, ffn_dim, depth=ffn_depth)

    def forward(self, x, memory, q_mask=None, memory_mask=None):
        x = _apply_token_mask(x, q_mask)
        x = x + self.self_attn(self.ln1(x), q_mask=q_mask, kv_mask=q_mask)
        x = _apply_token_mask(x, q_mask)
        x = x + self.cross_attn(self.ln2(x), kv=memory, q_mask=q_mask, kv_mask=memory_mask)
        x = _apply_token_mask(x, q_mask)
        x = x + self.ffn(self.ln3(x))
        return _apply_token_mask(x, q_mask)


class TokenProcessor(nn.Module):
    """MLP over each flattened pilot patch before tokenization."""

    def __init__(self, hidden_dims=(), activation: str = "gelu", use_bias: bool = True,
                 **kwargs):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = ()
        if isinstance(hidden_dims, int):
            hidden_dims = (hidden_dims,)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        assert all(d > 0 for d in self.hidden_dims)
        self._act = get_activation(activation)
        self._hidden = nn.ModuleList([Dense(d, use_bias=use_bias) for d in self.hidden_dims])
        self._use_bias = bool(use_bias)
        self._out = None          # Dense(flat_dim), created at the first call

    def forward(self, x):
        shp = x.shape
        flat = shp[-3] * shp[-2] * shp[-1]
        if self._out is None:
            self._out = Dense(flat, use_bias=self._use_bias).to(x.device)
        y = x.reshape(shp[0], shp[1], shp[2], flat)
        for fc in self._hidden:
            y = self._act(fc(y))
        return self._out(y).reshape(shp)


PILOT_PER_PRB = 6   # Legacy stride-2 patch size; the current default is 12.


class CHEA(nn.Module):
    """Channel Estimation Attention Transformer.

    ``_refiner=False`` (used by :class:`CHEAStack`) creates no encoder /
    decoder layers: the stack never calls its own."""

    def __init__(self, d_model: int = 16, n_heads: int = 2, enc_layers: int = 1,
                 dec_layers: int = 1, decoder_type: str = "lr_cross_attn",
                 fuse_mode: str = "sum", upsample_method: str = "I", hr_prbs: int = 6,
                 lr_prbs: int = 24, pool_factor: int = 4, ffn_mult: int = 2,
                 ffn_depth: int = 2, pilot_stride: int = 1, patch_size: int = 12,
                 pilot_syms: tuple = (2, 11), enable_token_processor: bool = False,
                 token_processor_hidden_dims: tuple = (), decoder_out_proj: bool = True,
                 enable_upsampling: bool = True, name: str = "chea", _refiner: bool = True,
                 **kwargs):
        super().__init__()
        assert decoder_type in ("cross_attn", "lr_cross_attn", "fc3")
        assert fuse_mode in ("sum", "concat")
        assert upsample_method in ("I", "II")
        assert d_model % n_heads == 0
        assert int(pilot_stride) >= 1 and int(patch_size) >= 1 and int(pool_factor) >= 1
        assert int(ffn_depth) >= 2
        assert int(lr_prbs) % int(pool_factor) == 0

        self.d_model, self.n_heads = int(d_model), int(n_heads)
        self.enc_layers, self.dec_layers = int(enc_layers), int(dec_layers)
        self.decoder_type, self.fuse_mode = decoder_type, fuse_mode
        self.upsample_method = upsample_method
        self.hr_prbs, self.lr_prbs = int(hr_prbs), int(lr_prbs)
        self.pool_factor, self.ffn_mult = int(pool_factor), int(ffn_mult)
        self.ffn_depth, self.pilot_stride = int(ffn_depth), int(pilot_stride)
        self.patch_size = int(patch_size)
        self.pilot_syms = list(pilot_syms)
        self.decoder_out_proj = bool(decoder_out_proj)
        self.enable_upsampling = bool(enable_upsampling)
        if token_processor_hidden_dims is None:
            token_processor_hidden_dims = ()
        if isinstance(token_processor_hidden_dims, int):
            token_processor_hidden_dims = (token_processor_hidden_dims,)
        self.token_processor_hidden_dims = tuple(int(d) for d in token_processor_hidden_dims)
        self.enable_token_processor = bool(enable_token_processor
                                           or len(self.token_processor_hidden_dims) > 0)
        if not self.decoder_out_proj:
            assert self.d_model % self.patch_size == 0

        self._W_h = self.hr_prbs * self.patch_size
        self._W_l = self.lr_prbs * self.patch_size
        self._N_ph = self.hr_prbs
        self._N_pl = self.lr_prbs // self.pool_factor
        ffn_dim = self.d_model * self.ffn_mult
        lrx = decoder_type == "lr_cross_attn"
        P, dm = self.patch_size, self.d_model

        # sublayers in the TF assignment order; only those that are called
        self._hr_token_processor = self._lr_token_processor = None
        self._hr_proj = self._lr_proj = None
        self._hr_out = self._lr_out = self._fuse_conv = None
        self._dec_skip_proj = self._dec_out_proj = self._hr_skip_proj = None
        # (None placeholders do not register: a module assigned later takes
        # its registration slot then, as in Keras)
        self._dec_pos = self._fc3_2 = self._dec_blocks = None
        if _refiner:
            if self.enable_token_processor:
                self._hr_token_processor = TokenProcessor(self.token_processor_hidden_dims)
            else:
                self._hr_proj = Dense(dm)
            self._hr_pos = PosEncoding(self._N_ph * 4, dm)
            self._hr_enc = nn.ModuleList([_EncoderBlock(dm, n_heads, ffn_dim, self.ffn_depth)
                                          for _ in range(enc_layers)])
            if not lrx:
                self._hr_out = Dense(P)
            if self.enable_token_processor:
                self._lr_token_processor = TokenProcessor(self.token_processor_hidden_dims)
            else:
                self._lr_proj = Dense(dm)
            self._lr_pos = PosEncoding(self._N_pl * 4, dm)
            self._lr_enc = nn.ModuleList([_EncoderBlock(dm, n_heads, ffn_dim, self.ffn_depth)
                                          for _ in range(enc_layers)])
            if not lrx:
                self._lr_out = Dense(P)
                if fuse_mode == "concat":
                    self._fuse_conv = Conv2D(2, (1, 1), padding="same")
            self._dec_in_proj = Dense(dm)
            if self.decoder_out_proj:
                if not lrx:
                    self._dec_skip_proj = Dense(P)
                self._dec_out_proj = Dense(P)
            if decoder_type in ("cross_attn", "lr_cross_attn"):
                pos_len = self.pool_factor * 4 if lrx else self.hr_prbs * 4
                self._dec_pos = PosEncoding(pos_len, dm)
                self._dec_blocks = nn.ModuleList([
                    _DecoderBlock(dm, n_heads, ffn_dim, self.ffn_depth)
                    for _ in range(dec_layers)])
                if lrx and self.decoder_out_proj:
                    self._hr_skip_proj = Dense(P)
            else:
                self._fc3_2 = Dense(dm)          # TF's _fc3_1 is never called
        self._ups_fc = None
        if self.enable_upsampling:
            self._ups_fc = Dense(12 * 14 * 2 if upsample_method == "I" else 12 * 7)
        self._input_has_prb_mask = False

    # ---------------- shape state (TF: build) ----------------
    def _configure_shape_state(self, raw_F: int, raw_S: int, context: str = "CHEA"):
        raw_F, raw_S = int(raw_F), int(raw_S)
        assert raw_F > 0 and raw_F % self.pilot_stride == 0 and raw_F % 12 == 0, (
            f"{context}: F={raw_F}")
        raw_F_half = raw_F // self.pilot_stride
        window_multiple = _lcm(self._W_h, self._W_l)
        padded_F_half = _ceil_to_multiple(raw_F_half, window_multiple)
        padded_F = padded_F_half * self.pilot_stride
        assert padded_F % 12 == 0, f"{context}: padded F={padded_F}"
        self._input_F, self._input_S = raw_F, raw_S
        self._input_F_half, self._input_N_prbs = raw_F_half, raw_F // 12
        self._F, self._S, self._F_half = padded_F, raw_S, padded_F_half
        self._pad_subcarriers = padded_F - raw_F
        self._pad_pilot_subcarriers = padded_F_half - raw_F_half
        self._N_wh = padded_F_half // self._W_h
        self._N_wl = padded_F_half // self._W_l
        self._N_p_hr = self._N_wh * self._N_ph * 4
        self._N_p_lr = self._N_wl * self._N_pl * 4
        self._N_prbs = padded_F // 12
        assert self._N_wh >= 1 and self._N_wl >= 1
        assert padded_F_half % self._N_prbs == 0

    def _pad_full_grid_inputs(self, x, prb_mask=None):
        if self._pad_subcarriers <= 0:
            return x, prb_mask
        pad = (0, 0, 0, 0, 0, self._pad_subcarriers)       # [N, F, S, C]: pad F
        x = F.pad(x, pad)
        if prb_mask is not None:
            prb_mask = F.pad(prb_mask.to(torch.bool), pad)
        return x, prb_mask

    def _pad_pilot_grid(self, pilots):
        if self._pad_pilot_subcarriers <= 0:
            return pilots
        return F.pad(pilots, (0, 0, 0, 0, 0, self._pad_pilot_subcarriers))

    def _pad_prb_mask(self, prb_mask):
        if prb_mask is None or self._pad_subcarriers <= 0:
            return prb_mask
        return F.pad(prb_mask.to(torch.bool), (0, 0, 0, 0, 0, self._pad_subcarriers))

    def _crop_full_grid(self, y):
        return y if self._pad_subcarriers <= 0 else y[:, :self._input_F]

    def _crop_pilot_grid(self, y):
        if self._pad_pilot_subcarriers <= 0:
            return y
        assert y.shape[1] % self._F_half == 0
        return y[:, :self._input_F_half * (y.shape[1] // self._F_half)]

    def _extract_pilots(self, x):
        return x[:, ::self.pilot_stride][:, :, self.pilot_syms]

    # ---------------- masks ----------------
    def _make_validity_masks(self, prb_mask, B, device):
        F_half = self._F_half
        pilots_per_prb = F_half // self._N_prbs
        ar = torch.arange(self._N_prbs, device=device)[None, :]
        if prb_mask is None:
            prb_valid = (ar < self._input_N_prbs).expand(B, self._N_prbs)
            output_mask = None
        else:
            prb_mask = prb_mask.to(torch.bool)
            n_sc = prb_mask[:, :, 0, 0].sum(1)
            assert bool((n_sc % 12 == 0).all()), "prb_mask must mark a whole number of PRBs"
            prb_valid = ar < (n_sc // 12)[:, None]
            output_mask = prb_mask
        pilot_valid = prb_valid.repeat_interleave(pilots_per_prb, dim=1)[:, :F_half]
        return self._make_masks_from_pilot_valid(pilot_valid, B, output_mask)

    def _make_masks_from_pilot_valid(self, pilot_valid, B, output_mask=None):
        pv = pilot_valid.to(torch.bool)
        P, f_p = self.patch_size, self.pool_factor
        hr_tok = pv.reshape(B, self._N_wh * self._N_ph, P).any(-1).repeat_interleave(4, dim=1)
        W_pooled = self._W_l // f_p
        lr_pool = pv.reshape(B * self._N_wl, W_pooled, f_p).any(-1)
        lr_tok = lr_pool.reshape(B, self._N_wl * self._N_pl, P).any(-1)
        lr_tok = lr_tok.repeat_interleave(4, dim=1)
        return {"output": output_mask, "pilot_valid": pv,
                "pilot_grid": pv[:, :, None, None].to(torch.float32),
                "hr_global": hr_tok,
                "hr_win": hr_tok.reshape(B * self._N_wh, self._N_ph * 4),
                "lr_global": lr_tok,
                "lr_win": lr_tok.reshape(B * self._N_wl, self._N_pl * 4)}

    def _reverse_pilot_masks(self, masks, B):
        return self._make_masks_from_pilot_valid(masks["pilot_valid"].flip(1), B,
                                                 output_mask=masks.get("output"))

    def _masked_lr_avg_pool(self, x, pilot_valid, B):
        N_wl, W_l, f_p = self._N_wl, self._W_l, self.pool_factor
        x = x.reshape(B * N_wl, W_l // f_p, f_p, 2, 2)
        m = pilot_valid.reshape(B * N_wl, W_l // f_p, f_p, 1, 1).to(x.dtype)
        x_sum = (x * m).sum(2)
        count = m.sum(2)
        pooled = x_sum / count.clamp_min(1.0)
        return pooled * (count > 0).to(pooled.dtype)

    # ---------------- tokens ----------------
    def _to_tokens(self, pilots, B, N_win, N_p, W, token_processor=None):
        P = self.patch_size
        x = pilots.reshape(B, N_win, N_p, P, 2, 2)
        if token_processor is not None:
            x = token_processor(x)
        return x.permute(0, 1, 2, 4, 5, 3).reshape(B * N_win, N_p * 4, P)

    def _from_tokens(self, tokens, B, N_win, N_p, F_half):
        P = self.patch_size
        tw = tokens.shape[-1]
        assert tw % P == 0
        M = tw // P
        x = tokens.reshape(B, N_win, N_p, 2, 2, tw).permute(0, 1, 2, 5, 3, 4)
        return x.reshape(B, F_half * M, 2, 2)

    # ---------------- branches ----------------
    def _hr_branch(self, pilots, B, masks):
        N_wh, N_ph, W_h = self._N_wh, self._N_ph, self._W_h
        tm = masks["hr_win"]
        x = pilots.reshape(B, N_wh, W_h, 2, 2)
        tokens = _apply_token_mask(
            self._to_tokens(x, B, N_wh, N_ph, W_h, self._hr_token_processor), tm)
        if not self.enable_token_processor:
            tokens = self._hr_proj(tokens)
        tokens = _apply_token_mask(self._hr_pos(tokens), tm)
        for blk in self._hr_enc:
            tokens = blk(tokens, token_mask=tm)
        memory = _apply_token_mask(tokens.reshape(B, self._N_p_hr, self.d_model),
                                   masks["hr_global"])
        if self.decoder_type == "lr_cross_attn":
            return None, memory
        out = _apply_token_mask(self._hr_out(tokens), tm)
        grid = self._from_tokens(out, B, N_wh, N_ph, self._F_half)
        return grid * masks["pilot_grid"].to(grid.dtype), memory

    def _lr_branch(self, pilots, B, masks):
        N_wl, N_pl, W_l, f_p = self._N_wl, self._N_pl, self._W_l, self.pool_factor
        tm = masks["lr_win"]
        x = self._masked_lr_avg_pool(pilots.reshape(B, N_wl, W_l, 2, 2),
                                     masks["pilot_valid"], B)
        W_pooled = W_l // f_p
        x = x.reshape(B, N_wl, W_pooled, 2, 2)
        tokens = _apply_token_mask(
            self._to_tokens(x, B, N_wl, N_pl, W_pooled, self._lr_token_processor), tm)
        if not self.enable_token_processor:
            tokens = self._lr_proj(tokens)
        tokens = _apply_token_mask(self._lr_pos(tokens), tm)
        for blk in self._lr_enc:
            tokens = blk(tokens, token_mask=tm)
        if self.decoder_type == "lr_cross_attn":
            lr_tokens = tokens.reshape(B, self._N_p_lr, self.d_model)
            return None, _apply_token_mask(lr_tokens, masks["lr_global"])
        out = _apply_token_mask(self._lr_out(tokens), tm)
        P = self.patch_size
        BN, Nseq = B * N_wl, N_pl * 4
        # tf.image.resize bilinear (half-pixel centres) along one axis
        out = F.interpolate(out.reshape(BN * Nseq, 1, P), size=P * f_p, mode="linear",
                            align_corners=False)
        out = out.reshape(B, N_wl, N_pl, 2, 2, P * f_p).permute(0, 1, 2, 5, 3, 4)
        out = out.reshape(B, self._F_half, 2, 2)
        return out * masks["pilot_grid"].to(out.dtype), None

    def _decoder(self, fused, hr_memory, lr_memory, B, masks):
        F_half, N_wh, N_ph = self._F_half, self._N_wh, self._N_ph
        if self.decoder_type == "lr_cross_attn":
            f_p = self.pool_factor
            N_groups = B * self._N_wl * self._N_pl
            qg = masks["hr_global"]
            q_mask = qg.reshape(N_groups, f_p * 4)
            kv_mask = masks["lr_global"].reshape(N_groups, 4)
            x = _apply_token_mask(self._dec_in_proj(hr_memory), qg)
            x = _apply_token_mask(self._dec_pos(x.reshape(N_groups, f_p * 4, self.d_model)),
                                  q_mask)
            lr_loc = lr_memory.reshape(N_groups, 4, self.d_model)
            for blk in self._dec_blocks:
                x = blk(x, lr_loc, q_mask=q_mask, memory_mask=kv_mask)
            x = _apply_token_mask(x.reshape(B, self._N_p_hr, self.d_model), qg)
            if self._dec_out_proj is not None:
                out_tok = self._dec_out_proj(x) + self._hr_skip_proj(hr_memory)
                out_tok = _apply_token_mask(out_tok, qg)
            else:
                out_tok = x
            out = self._from_tokens(out_tok, B, N_wh, N_ph, F_half)
            return out * masks["pilot_grid"].to(out.dtype)

        P = self.patch_size
        tg = masks["hr_global"]
        fused = fused * masks["pilot_grid"].to(fused.dtype)
        fused_tok = fused.reshape(B, N_wh, N_ph, P, 2, 2).permute(0, 1, 2, 4, 5, 3)
        fused_tok = _apply_token_mask(fused_tok.reshape(B, self._N_p_hr, P), tg)
        skip = self._dec_skip_proj(fused_tok) if self._dec_out_proj is not None else None
        if self.decoder_type == "cross_attn":
            N_groups = B * N_wh
            local = tg.reshape(N_groups, N_ph * 4)
            x = _apply_token_mask(self._dec_in_proj(fused_tok), tg)
            x = _apply_token_mask(self._dec_pos(x.reshape(N_groups, N_ph * 4, self.d_model)),
                                  local)
            hr_loc = hr_memory.reshape(N_groups, N_ph * 4, self.d_model)
            for blk in self._dec_blocks:
                x = blk(x, hr_loc, q_mask=local, memory_mask=local)
            x = _apply_token_mask(x.reshape(B, self._N_p_hr, self.d_model), tg)
        else:
            x = _apply_token_mask(_gelu_tanh(self._dec_in_proj(fused_tok)), tg)
            x = _apply_token_mask(_gelu_tanh(self._fc3_2(x)), tg)
        out_tok = self._dec_out_proj(x) if self._dec_out_proj is not None else x
        if self._dec_out_proj is not None:
            out_tok = _apply_token_mask(out_tok + skip, tg)
        out = self._from_tokens(out_tok, B, N_wh, N_ph, F_half)
        return out * masks["pilot_grid"].to(out.dtype)

    def _refine_pilots(self, pilots, B, masks):
        pilots = pilots * masks["pilot_grid"].to(pilots.dtype)
        hr_out, hr_memory = self._hr_branch(pilots, B, masks)
        lr_pilot, lr_memory = self._lr_branch(pilots, B, masks)
        if self.decoder_type == "lr_cross_attn":
            return self._decoder(None, hr_memory, lr_memory, B, masks)
        if self.fuse_mode == "sum":
            fused = hr_out + lr_pilot
        else:
            fused = self._fuse_conv(torch.cat([hr_out, lr_pilot], dim=-1))
            fused = fused * masks["pilot_grid"].to(fused.dtype)
        return self._decoder(fused, hr_memory, None, B, masks)

    def _upsample(self, x, B):
        N_prbs, N_wh, N_ph, F_half = self._N_prbs, self._N_wh, self._N_ph, self._F_half
        assert x.shape[1] % F_half == 0
        M = x.shape[1] // F_half
        if self.upsample_method == "I":
            ppp = F_half // N_prbs
            x = self._ups_fc(x.reshape(B, N_prbs, ppp * M * 4))
            return x.reshape(B, N_prbs * 12, 14, 2)
        assert self.pilot_stride * self.patch_size == 12
        P = self.patch_size
        x = x.reshape(B, N_wh, N_ph, P * M, 2, 2).permute(0, 1, 2, 4, 5, 3)
        x = self._ups_fc(x.reshape(B, N_prbs * 4, P * M))
        x = x.reshape(B, N_prbs, 2, 2, 12, 7).permute(0, 1, 4, 5, 2, 3)
        return x.reshape(B, N_prbs * 12, 14, 2)

    def forward(self, inputs):
        if isinstance(inputs, (list, tuple)):
            x, prb_mask = inputs
        else:
            x, prb_mask = inputs, None
        self._configure_shape_state(x.shape[1], x.shape[2], context="CHEA")
        x, prb_mask = self._pad_full_grid_inputs(x, prb_mask)
        B = x.shape[0]
        masks = self._make_validity_masks(prb_mask, B, x.device)
        pilots = self._extract_pilots(x) * masks["pilot_grid"].to(x.dtype)
        refined = self._refine_pilots(pilots, B, masks)
        if not self.enable_upsampling:
            return self._crop_pilot_grid(refined)
        y = self._upsample(refined, B)
        if masks["output"] is not None:
            y = y * masks["output"].to(y.dtype)
        return self._crop_full_grid(y)


class CHEAStage(CHEA):
    """Single CHEA refinement stage that operates on the pilot grid."""

    def __init__(self, *args, residual_refine: bool = True, residual_scale_init: float = .001,
                 trainable_residual_scale: bool = True, window_alignment: str = "left",
                 name: str = "chea_stage", **kwargs):
        assert window_alignment in ("left", "right")
        kwargs["enable_upsampling"] = False
        kwargs["decoder_out_proj"] = True
        super().__init__(*args, name=name, **kwargs)
        self.window_alignment = window_alignment
        self.residual_refine = bool(residual_refine)
        self.residual_scale_init = float(residual_scale_init)
        self.trainable_residual_scale = bool(trainable_residual_scale)
        self._residual_scale = None
        if self.residual_refine:
            s = torch.tensor(self.residual_scale_init)
            if self.trainable_residual_scale:
                self._residual_scale = nn.Parameter(s)   # own weight: first in Keras order
            else:
                self.register_buffer("_residual_scale", s)
                self._keras_nontrainable = ("_residual_scale",)

    def forward(self, inputs, validity_masks=None):
        if isinstance(inputs, (list, tuple)):
            pilots, prb_mask = inputs
        else:
            pilots, prb_mask = inputs, None
        self._configure_shape_state(pilots.shape[1] * self.pilot_stride, 14,
                                    context="CHEAStage")
        if validity_masks is None:
            pilots = self._pad_pilot_grid(pilots)
            prb_mask = self._pad_prb_mask(prb_mask)
        B = pilots.shape[0]
        masks = validity_masks
        if masks is None:
            masks = self._make_validity_masks(prb_mask, B, pilots.device)
        original_masks = masks
        if self.window_alignment == "right":
            pilots = pilots.flip(1)
            masks = self._reverse_pilot_masks(masks, B)
        pilots = pilots * masks["pilot_grid"].to(pilots.dtype)
        refined = self._refine_pilots(pilots, B, masks)
        if self.residual_refine:
            refined = pilots + self._residual_scale.to(refined.dtype) * (refined - pilots)
            refined = refined * masks["pilot_grid"].to(refined.dtype)
        if self.window_alignment == "right":
            refined = refined.flip(1) * original_masks["pilot_grid"].to(refined.dtype)
        return self._crop_pilot_grid(refined)


class CHEAStack(CHEA):
    """Repeat distinct CHEAStage refiners, then upsample once."""

    def __init__(self, num_stages: int = 2, residual_refine: bool = True,
                 residual_scale_init: float = 0.001, trainable_residual_scale: bool = True,
                 stage_window_alignment="alternate", name: str = "chea_stack", **kwargs):
        kwargs["enable_upsampling"] = True
        kwargs["decoder_out_proj"] = True
        super().__init__(name=name, _refiner=False, **kwargs)
        assert int(num_stages) >= 1
        self.num_stages = int(num_stages)
        self.residual_refine = bool(residual_refine)
        self.residual_scale_init = float(residual_scale_init)
        self.trainable_residual_scale = bool(trainable_residual_scale)
        self.stage_window_alignment = self._normalize_stage_window_alignment(
            stage_window_alignment)
        stage_cfg = dict(
            d_model=self.d_model, n_heads=self.n_heads, enc_layers=self.enc_layers,
            dec_layers=self.dec_layers, decoder_type=self.decoder_type,
            fuse_mode=self.fuse_mode, upsample_method=self.upsample_method,
            hr_prbs=self.hr_prbs, lr_prbs=self.lr_prbs, pool_factor=self.pool_factor,
            ffn_mult=self.ffn_mult, ffn_depth=self.ffn_depth, pilot_stride=self.pilot_stride,
            patch_size=self.patch_size, pilot_syms=tuple(self.pilot_syms),
            residual_refine=self.residual_refine,
            residual_scale_init=self.residual_scale_init,
            trainable_residual_scale=self.trainable_residual_scale)
        self._stages = nn.ModuleList([
            CHEAStage(**stage_cfg, window_alignment=self._stage_window_alignment_for_index(i),
                      name=f"stage_{i}")
            for i in range(self.num_stages)])

    @staticmethod
    def _normalize_stage_window_alignment(a):
        if isinstance(a, str):
            assert a in ("left", "right", "alternate")
            return a
        a = tuple(a)
        assert a and all(v in ("left", "right") for v in a)
        return a

    def _stage_window_alignment_for_index(self, index: int) -> str:
        a = self.stage_window_alignment
        if a == "alternate":
            return "right" if index % 2 else "left"
        if isinstance(a, str):
            return a
        return a[index % len(a)]

    def forward(self, inputs):
        if isinstance(inputs, (list, tuple)):
            x, prb_mask = inputs
        else:
            x, prb_mask = inputs, None
        self._configure_shape_state(x.shape[1], x.shape[2], context="CHEA")
        x, prb_mask = self._pad_full_grid_inputs(x, prb_mask)
        B = x.shape[0]
        masks = self._make_validity_masks(prb_mask, B, x.device)
        refined = self._extract_pilots(x) * masks["pilot_grid"].to(x.dtype)
        for stage in self._stages:
            refined = stage(refined, validity_masks=masks)
        y = self._upsample(refined, B)
        if masks["output"] is not None:
            y = y * masks["output"].to(y.dtype)
        return self._crop_full_grid(y)

    def load_tf_weights(self, path):
        from rxlab.weights.tf_convert import load_tf_weights_into
        return load_tf_weights_into(self, path)


# ---------------------------------------------------------------------------
# Sionna-compatible channel estimator (this repo's addition)
# ---------------------------------------------------------------------------

def dmrs_occasion_symbols(resource_grid):
    """First OFDM symbol of each DMRS occasion, e.g. [2,3,10,11] -> (2, 10)."""
    mask = resource_grid.pilot_pattern.mask.cpu().numpy()
    sym = np.where(mask.reshape(-1, mask.shape[-2], mask.shape[-1]).sum(axis=(0, 2)) > 0)[0]
    return tuple(int(s) for i, s in enumerate(sym) if i == 0 or sym[i - 1] != s - 1)


CHEA_PRESETS = {
    "chea": dict(d_model=16, num_stages=2, pilot_stride=1, patch_size=12),
    "cheaxl": dict(d_model=64, n_heads=2, num_stages=2, residual_refine=True,
                   pilot_stride=1, patch_size=12),
}


class CHEAChannelEstimator(MeasuredErrVarMixin, PUSCHLSChannelEstimator):
    """LS + linear interpolation refined by a CHEAStack (DeepEcho); same role
    as ARAChannelEstimator. Each (batch, rx antenna, user, stream) plane is an
    independent sample. See the TF module for ``prb_partition`` /
    ``prb_window``."""

    def __init__(self, resource_grid, dmrs_length, dmrs_additional_position,
                 num_cdm_groups_without_data, variant="chea", chea_kwargs=None,
                 prb_partition=None, prb_window=None, **kwargs):
        super().__init__(resource_grid=resource_grid, dmrs_length=dmrs_length,
                         dmrs_additional_position=dmrs_additional_position,
                         num_cdm_groups_without_data=num_cdm_groups_without_data,
                         interpolation_type="lin", **kwargs)
        self._init_err_var_geometry(resource_grid)
        self._num_sym = int(resource_grid.num_ofdm_symbols)
        self._num_sub = int(resource_grid.num_effective_subcarriers)
        assert self._num_sym == 14, "CHEA's upsampler emits 14 OFDM symbols"
        pilot_syms = dmrs_occasion_symbols(resource_grid)
        assert len(pilot_syms) == 2, (
            f"CHEA tokenises exactly 2 pilot symbols; DMRS occasions start at "
            f"{pilot_syms} (needs dmrs_additional_position = 1)")
        assert variant in CHEA_PRESETS, f"variant must be one of {list(CHEA_PRESETS)}"
        cfg = dict(CHEA_PRESETS[variant])
        cfg.update(chea_kwargs or {})
        cfg["pilot_syms"] = pilot_syms
        self._chea_cfg = cfg
        self._chea = CHEAStack(**cfg).to(self.device)
        self._prb_partition = prb_partition
        if prb_partition:
            assert self._num_sub % (12 * prb_partition) == 0
        self._prb_window = None
        if prb_window:
            n_in, n_out = (int(v) for v in prb_window)
            num_prb = self._num_sub // 12
            assert self._num_sub % 12 == 0
            assert 1 <= n_out <= n_in <= num_prb, (n_in, n_out, num_prb)
            assert (n_in - n_out) % 2 == 0, "n_in - n_out must be even"
            edge = (n_in - n_out) // 2
            n_win = -(-num_prb // n_out)
            win_idx, out_idx = [], np.zeros(self._num_sub, np.int64)
            for c in range(n_win):
                p0 = min(max(c * n_out - edge, 0), num_prb - n_in)
                win_idx.append(np.arange(12 * p0, 12 * (p0 + n_in)))
                for prb in range(c * n_out, min((c + 1) * n_out, num_prb)):
                    for k in range(12):
                        out_idx[12 * prb + k] = c * 12 * n_in + 12 * (prb - p0) + k
            self._prb_window = (n_in, n_out)
            self.register_buffer("_win_idx", torch.tensor(np.stack(win_idx)), persistent=False)
            self.register_buffer("_win_out_idx", torch.tensor(out_idx), persistent=False)

    @staticmethod
    def to_planes(h):
        """[B,R,A,T,S,sym,sub] complex -> [N, sub, sym, 2] float."""
        x = h.transpose(-1, -2)
        x = x.reshape(-1, x.shape[-2], x.shape[-1])
        return torch.stack([x.real, x.imag], dim=-1)

    def _from_planes(self, z, shp):
        c = torch.complex(z[..., 0], z[..., 1])
        return c.reshape(*shp[:5], self._num_sub, self._num_sym).transpose(-1, -2)

    def _denoise(self, h_hat):
        x = self.to_planes(h_hat)
        S = self._num_sym
        if self._prb_window:
            C, Fin = self._win_idx.shape
            xw = x[:, self._win_idx]                                   # [N, C, Fin, sym, 2]
            yw = self._chea(xw.reshape(-1, Fin, S, 2)).reshape(-1, C * Fin, S, 2)
            y = yw[:, self._win_out_idx]
        elif self._prb_partition:
            Fc = 12 * self._prb_partition
            y = self._chea(x.reshape(-1, Fc, S, 2)).reshape(-1, self._num_sub, S, 2)
        else:
            y = self._chea(x)
        return self._from_planes(y, h_hat.shape).to(h_hat.dtype)

    def call(self, y, no):
        h_hat, err_var = super().call(y, no)
        return self._denoise(h_hat), self._replace_err_var(err_var)
