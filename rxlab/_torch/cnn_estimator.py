# Deep-learned channel estimator: 1D residual CNN in the delay domain.
#
# Port of the PUSCH DMRS channel-estimation CNN from NVIDIA pyAerial
# (pyaerial/notebooks/channel_estimation, channel_est_models.py), via the TF
# version rxlab/_tf/cnn_estimator.py; Sionna 2.2 / PyTorch.

"""LS + linear interpolation, refined by a 1D residual CNN per antenna over the
subcarrier axis (optionally in the delay domain):

    [FFT] -> Conv1D(2->C)+ReLU -> ResBlock(d=1) -> ResBlock(d=3) -> Conv1D(C->2) -> [IFFT]

The read-out conv is zero-initialised, so an untrained CNN reproduces the
LS+linear estimate. Keras layer order is kept for the TF weight files.
"""

import os

import numpy as np
import torch
from sionna.phy.nr import PUSCHLSChannelEstimator
from torch import nn

from .err_var import MeasuredErrVarMixin
from .keras_layers import Conv1D, LayerNormalization


def _sfft(x):
    return torch.fft.fftshift(torch.fft.fft(x), dim=-1)


def _isfft(x):
    return torch.fft.ifft(torch.fft.ifftshift(x, dim=-1))


def _to_ri(xc):
    return torch.stack([xc.real, xc.imag], dim=-1)


def _to_complex(xr):
    return torch.complex(xr[..., 0], xr[..., 1])


class CNNResidualBlock(nn.Module):
    """Conv1D-LN-ReLU-Conv1D-LN-(+skip)-ReLU, dilated 3-tap convolutions."""

    def __init__(self, channels, dilation, **kwargs):
        super().__init__()
        self._conv1 = Conv1D(channels, 3, padding="same", dilation_rate=dilation, use_bias=False)
        self._norm1 = LayerNormalization(axis=-1)
        self._conv2 = Conv1D(channels, 3, padding="same", dilation_rate=dilation, use_bias=False)
        self._norm2 = LayerNormalization(axis=-1)

    def forward(self, x):
        z = torch.relu(self._norm1(self._conv1(x)))
        z = self._norm2(self._conv2(z))
        return torch.relu(z + x)


class CNNChannelEstimatorNet(nn.Module):
    """[N, F, 2] -> [N, F, 2]; residual added in the frequency domain."""

    def __init__(self, num_conv_channels=32, do_fft=True, **kwargs):
        super().__init__()
        self._do_fft = do_fft
        self._input_conv = Conv1D(num_conv_channels, 3, padding="same", use_bias=False,
                                  activation="relu")
        self._res1 = CNNResidualBlock(num_conv_channels, dilation=1)
        self._res2 = CNNResidualBlock(num_conv_channels, dilation=3)
        self._output_conv = Conv1D(2, 3, padding="same", use_bias=False,
                                   kernel_initializer="zeros")

    def forward(self, z):
        zc = _to_complex(z)
        proc_in = _to_ri(_sfft(zc)) if self._do_fft else z
        h = self._res2(self._res1(self._input_conv(proc_in)))
        oc = _to_complex(self._output_conv(h))
        if self._do_fft:
            oc = _isfft(oc)
        return _to_ri(zc + oc)

    def load_tf_weights(self, path):
        from rxlab.weights.tf_convert import load_tf_weights_into
        return load_tf_weights_into(self, path)


def channel_to_subcarrier(h):
    """[..., F] complex -> [N, F, 2] float (N packs all other dims)."""
    flat = h.reshape(-1, h.shape[-1])
    return torch.stack([flat.real, flat.imag], dim=-1)


def linear_time_weights(n_sym, a0, a1):
    """Hold / ramp / hold weights that rebuild LinearInterpolator's time
    interpolation from the two DMRS anchors (a0, a1)."""
    lo, hi = a0 + 1, a1
    return [0.0 if s <= lo else 1.0 if s >= hi else (s - lo) / float(hi - lo)
            for s in range(n_sym)]


class CNNChannelEstimator(MeasuredErrVarMixin, PUSCHLSChannelEstimator):
    """Drop-in for ``PUSCHLSChannelEstimator`` (``baseline_cnn_*``)."""

    def __init__(self, resource_grid, dmrs_length, dmrs_additional_position,
                 num_cdm_groups_without_data, num_conv_channels=32, do_fft=True, **kwargs):
        super().__init__(resource_grid=resource_grid, dmrs_length=dmrs_length,
                         dmrs_additional_position=dmrs_additional_position,
                         num_cdm_groups_without_data=num_cdm_groups_without_data,
                         interpolation_type="lin", **kwargs)
        self._init_err_var_geometry(resource_grid)
        self._dmrs_only = bool(int(os.environ.get("MDX_CNN_DMRS", "0")))
        m = np.asarray(resource_grid.pilot_pattern.mask.cpu())
        ds = np.where(m[0, 0].sum(axis=-1) > 0)[0]
        self._ev_anchor_syms = (int(ds[0]), int(ds[2])) if len(ds) >= 4 \
            else (int(ds[0]), int(ds[-1]))
        self._cnn = CNNChannelEstimatorNet(num_conv_channels=num_conv_channels, do_fft=do_fft)

    def _denoise(self, h_hat):
        y = self._cnn(channel_to_subcarrier(h_hat))
        return torch.complex(y[..., 0], y[..., 1]).reshape(h_hat.shape)

    def _denoise_dmrs_then_interp(self, h_hat):
        """Denoise only the two DMRS anchors, then redo the linear time
        interpolation (MDX_CNN_DMRS=1)."""
        a0, a1 = self._ev_anchor_syms
        d = self._denoise(torch.stack([h_hat[..., a0, :], h_hat[..., a1, :]], dim=-2))
        d0, d1 = d[..., 0, :], d[..., 1, :]
        w = torch.tensor(linear_time_weights(self._ev_num_sym, a0, a1), dtype=d0.real.dtype,
                         device=d0.device).to(d0.dtype)[:, None]
        return d0[..., None, :] * (1.0 - w) + d1[..., None, :] * w

    def call(self, y, no):
        h_hat, err_var = super().call(y, no)
        h_hat = self._denoise_dmrs_then_interp(h_hat) if self._dmrs_only else self._denoise(h_hat)
        return h_hat, self._replace_err_var(err_var)
