# Deep-learned channel estimator: Attentive Residual Autoencoder (ARA) network.
#
# Implements the channel-estimation network of
#   Y. Wei et al., "Deep-Learned Channel Estimation for MIMO-OFDM System by
#   Exploiting Frequency-Space Correlation", Electronics Letters, 2026.
#
# Sionna 2.2 port (PyTorch) of rxlab/_tf/ara_estimator.py.

"""LS despreading + linear interpolation (Sionna ``PUSCHLSChannelEstimator``),
then ARA denoising over the frequency-space plane (num_rx_ant x subcarriers).

Keras weight order is kept: a ``ResModule``'s skip projection, which the TF
layer creates in ``build()`` when the channel count changes, is registered
after its other layers; the channel counts are known statically here.
"""

import numpy as np
import torch
import torch.nn.functional as F
from sionna.phy.nr import PUSCHLSChannelEstimator
from torch import nn

from .err_var import MeasuredErrVarMixin
from .keras_layers import Conv2D, GroupNormalization


def _groupnorm(channels):
    """GroupNorm over groups of 4 channels (paper, Sec. 1)."""
    groups = max(1, channels // 4)
    while channels % groups != 0:
        groups -= 1
    return GroupNormalization(groups=groups, axis=-1)


class ResModule(nn.Module):
    """GN-ReLU-Conv -> GN-ReLU-Conv -> Dropout, residual (1x1 projection on
    the skip path when ``in_channels != channels``)."""

    def __init__(self, channels, dropout_rate=0.0, in_channels=None, **kwargs):
        super().__init__()
        self._channels = channels
        # TF: groups from the OUTPUT channel count, applied to the input
        self._gn1 = _groupnorm(channels)
        self._conv1 = Conv2D(channels, 3, padding="same")
        self._gn2 = _groupnorm(channels)
        self._conv2 = Conv2D(channels, 3, padding="same")
        self._dropout = nn.Dropout(dropout_rate)
        self._proj = Conv2D(channels, 1, padding="same") \
            if in_channels is not None and in_channels != channels else None

    def forward(self, x):
        shortcut = x if self._proj is None else self._proj(x)
        h = self._conv1(torch.relu(self._gn1(x)))
        h = self._conv2(torch.relu(self._gn2(h)))
        return shortcut + self._dropout(h)


class FIRBlur(nn.Module):
    """Depthwise 3x3 binomial smoothing (fixed, no weights)."""

    def __init__(self):
        super().__init__()
        k1 = np.array([1., 2., 1.], dtype=np.float32)
        k2 = np.outer(k1, k1)
        self.register_buffer("_k", torch.tensor(k2 / k2.sum()), persistent=False)

    def forward(self, x):
        c = x.shape[-1]
        w = self._k.to(x.dtype)[None, None].expand(c, 1, 3, 3)
        z = F.conv2d(x.permute(0, 3, 1, 2), w, padding=1, groups=c)
        return z.permute(0, 2, 3, 1)


class ResDown(nn.Module):
    def __init__(self, channels, dropout_rate=0.0, in_channels=None, **kwargs):
        super().__init__()
        self._res = ResModule(channels, dropout_rate, in_channels)
        self._fir = FIRBlur()
        self._down = Conv2D(channels, 3, strides=2, padding="same")

    def forward(self, x):
        return self._down(self._fir(self._res(x)))


class ResUp(nn.Module):
    def __init__(self, channels, dropout_rate=0.0, in_channels=None, **kwargs):
        super().__init__()
        self._res = ResModule(channels, dropout_rate, in_channels)
        self._fir = FIRBlur()
        self._conv = Conv2D(channels, 3, padding="same")

    def forward(self, x, target_hw=None):
        x = self._res(x)
        # Keras UpSampling2D(bilinear) = tf.image.resize: half-pixel centres
        x = F.interpolate(x.permute(0, 3, 1, 2), scale_factor=2, mode="bilinear",
                          align_corners=False).permute(0, 2, 3, 1)
        x = self._conv(self._fir(x))
        if target_hw is not None:
            x = x[:, :target_hw[0], :target_hw[1], :]
        return x


class SpatialAttention(nn.Module):
    """Frequency-space (self/cross) attention over the H x W plane; identity
    when H*W > max_tokens."""

    def __init__(self, channels, max_tokens=8192, **kwargs):
        super().__init__()
        self._channels = channels
        self._max_tokens = max_tokens
        self._gn_q = _groupnorm(channels)
        self._gn_k = _groupnorm(channels)
        self._gn_v = _groupnorm(channels)
        self._q = Conv2D(channels, 1)
        self._k = Conv2D(channels, 1)
        self._v = Conv2D(channels, 1)
        self._proj = Conv2D(channels, 1, kernel_initializer="zeros")

    def forward(self, x, context=None):
        if context is None:
            context = x
        b, h, w, c = x.shape
        if h * w > self._max_tokens:
            # identity on wide grids (as TF). Build the layers on one token so
            # the trained weights still load (TF never created them here).
            if self._q.has_uninitialized_params():
                self.forward(x[:1, :1, :1], None if context is x else context[:1, :1, :1])
            if not getattr(self, "_warned", False):
                print(f"[ARA] attention skipped: {h}x{w} plane > max_tokens={self._max_tokens}")
                self._warned = True
            return x
        q = self._q(self._gn_q(x)).reshape(b, h * w, c)
        k = self._k(self._gn_k(context)).reshape(b, h * w, c)
        v = self._v(self._gn_v(context)).reshape(b, h * w, c)
        # softmax(q k' / sqrt(c)) v, without storing the (h w)^2 matrix where possible
        o = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])
        return x + self._proj(o.reshape(b, h, w, c))


class ARANetwork(nn.Module):
    """[N, A, F, 2] -> [N, A, F, 2]; zero-initialised residual read-out."""

    def __init__(self, base_channels=16, dropout_rate=0.0, use_attention=True, **kwargs):
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self._use_attention = use_attention
        att = (lambda c: SpatialAttention(c)) if use_attention else (lambda c: None)
        self._in_conv = Conv2D(c1, 3, padding="same")
        self._enc1_a = ResModule(c1, dropout_rate, c1)
        self._enc1_b = ResModule(c1, dropout_rate, c1)
        self._att1 = att(c1)
        self._down1 = ResDown(c2, dropout_rate, c1)
        self._enc2_a = ResModule(c2, dropout_rate, c2)
        self._att2 = att(c2)
        self._down2 = ResDown(c3, dropout_rate, c2)
        self._bott = ResModule(c3, dropout_rate, c3)
        self._up2 = ResUp(c2, dropout_rate, c3)
        self._catt2 = att(c2)
        self._dec2 = ResModule(c2, dropout_rate, c2)
        self._up1 = ResUp(c1, dropout_rate, c2)
        self._catt1 = att(c1)
        self._dec1 = ResModule(c1, dropout_rate, c1)
        self._out_gn = _groupnorm(c1)
        self._out_conv = Conv2D(2, 3, padding="same", kernel_initializer="zeros")

    def forward(self, x):
        h, w = x.shape[1], x.shape[2]
        xin = F.pad(x, (0, 0, 0, (-w) % 4, 0, (-h) % 4))
        s = self._in_conv(xin)
        e1 = self._enc1_b(self._enc1_a(s))
        if self._att1 is not None:
            e1 = self._att1(e1)
        e2 = self._enc2_a(self._down1(e1))
        if self._att2 is not None:
            e2 = self._att2(e2)
        b = self._bott(self._down2(e2))
        u2 = self._up2(b, target_hw=e2.shape[1:3])
        if self._catt2 is not None:
            u2 = self._catt2(u2, context=e2)
        u2 = self._dec2(u2 + e2)
        u1 = self._up1(u2, target_hw=e1.shape[1:3])
        if self._catt1 is not None:
            u1 = self._catt1(u1, context=e1)
        u1 = self._dec1(u1 + e1)
        res = self._out_conv(torch.relu(self._out_gn(u1)))
        return x + res[:, :h, :w, :]

    def load_tf_weights(self, path):
        from rxlab.weights.tf_convert import load_tf_weights_into
        return load_tf_weights_into(self, path)


def channel_to_freqspace(h):
    """[B, R, A, T, S, O, F] complex -> [N, A, F, 2] float."""
    A, F_ = h.shape[2], h.shape[6]
    hp = h.permute(0, 1, 3, 4, 5, 2, 6).reshape(-1, A, F_)
    return torch.stack([hp.real, hp.imag], dim=-1)


class ARAChannelEstimator(MeasuredErrVarMixin, PUSCHLSChannelEstimator):
    """Drop-in for ``PUSCHLSChannelEstimator`` (``baseline_ara_*``).
    ``prb_partition``: run ARA on independent chunks of this many PRBs."""

    def __init__(self, resource_grid, dmrs_length, dmrs_additional_position,
                 num_cdm_groups_without_data, base_channels=16, dropout_rate=0.0,
                 use_attention=True, prb_partition=None, **kwargs):
        super().__init__(resource_grid=resource_grid, dmrs_length=dmrs_length,
                         dmrs_additional_position=dmrs_additional_position,
                         num_cdm_groups_without_data=num_cdm_groups_without_data,
                         interpolation_type="lin", **kwargs)
        self._init_err_var_geometry(resource_grid)
        self._prb_partition = prb_partition
        self._num_sub = int(resource_grid.num_effective_subcarriers)
        if prb_partition:
            assert self._num_sub % (12 * prb_partition) == 0, (
                f"{self._num_sub} subcarriers not divisible into {prb_partition}-PRB chunks")
        self._ara = ARANetwork(base_channels=base_channels, dropout_rate=dropout_rate,
                               use_attention=use_attention)

    def _denoise(self, h_hat):
        B, R, A, T, S, O, F_ = h_hat.shape
        x = channel_to_freqspace(h_hat)
        if self._prb_partition:
            C = self._num_sub // (12 * self._prb_partition)
            Fc = self._num_sub // C
            xc = x.reshape(-1, A, C, Fc, 2).permute(0, 2, 1, 3, 4).reshape(-1, A, Fc, 2)
            yc = self._ara(xc).reshape(-1, C, A, Fc, 2).permute(0, 2, 1, 3, 4)
            y = yc.reshape(-1, A, F_, 2)
        else:
            y = self._ara(x)
        out = torch.complex(y[..., 0], y[..., 1]).reshape(B, R, T, S, O, A, F_)
        return out.permute(0, 1, 5, 2, 3, 4, 6)

    def call(self, y, no):
        h_hat, err_var = super().call(y, no)
        return self._denoise(h_hat), self._replace_err_var(err_var)
