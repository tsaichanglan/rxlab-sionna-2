# Comb-based CNN channel estimator -- the faithful pyAerial architecture.
#
# Port of FusedChannelEstimator from NVIDIA pyAerial
# (pyaerial/notebooks/channel_estimation, channel_est_models.py), via the TF
# version rxlab/_tf/comb_cnn_estimator.py; Sionna 2.2 / PyTorch.

"""LS at the DMRS comb -> learned frequency interpolation (``comb_size``
branch CNNs whose outputs are interleaved onto the full grid) -> classical
time interpolation (nearest or linear). See the TF module for how this differs
from :mod:`cnn_estimator` (a denoiser) and why the comb offset is read per user
from the pilot pattern.

Sionna 2.2's LS estimator has no "no interpolation" mode, so :meth:`call`
runs the pilot extraction and the pilot-position estimate itself.
"""

import numpy as np
import torch
from sionna.phy.nr import PUSCHLSChannelEstimator
from torch import nn

from .cnn_estimator import CNNResidualBlock, _isfft, _sfft, _to_complex, _to_ri
from .err_var import MeasuredErrVarMixin
from .keras_layers import Conv1D


class CombBranchNet(nn.Module):
    """One branch: comb estimates [N, num_res, 2] -> one output phase."""

    def __init__(self, num_conv_channels=32, do_fft=True, zero_init=False, **kwargs):
        super().__init__()
        self._do_fft = do_fft
        self._input_conv = Conv1D(num_conv_channels, 3, padding="same", use_bias=False,
                                  activation="relu")
        self._res1 = CNNResidualBlock(num_conv_channels, dilation=1)
        self._res2 = CNNResidualBlock(num_conv_channels, dilation=3)
        self._output_conv = Conv1D(2, 3, padding="same", use_bias=False,
                                   kernel_initializer="zeros" if zero_init else None)

    def forward(self, z):
        if self._do_fft:
            z = _to_ri(_sfft(_to_complex(z)))
        out = self._output_conv(self._res2(self._res1(self._input_conv(z))))
        if self._do_fft:
            out = _to_ri(_isfft(_to_complex(out)))
        return out


class CombCNNNet(nn.Module):
    """[N, num_res, 2] -> [N, comb_size*num_res, 2] (phases interleaved)."""

    def __init__(self, comb_size=2, num_conv_channels=32, do_fft=True, residual=True,
                 **kwargs):
        super().__init__()
        assert comb_size in (2, 4), "reference supports comb_size 2 or 4"
        self._comb_size = int(comb_size)
        self._residual = bool(residual)
        self._branches = nn.ModuleList(
            [CombBranchNet(num_conv_channels=num_conv_channels, do_fft=do_fft,
                           zero_init=residual) for _ in range(self._comb_size)])

    def forward(self, z):
        scale = z.square().sum(-1).sqrt().amax(-1, keepdim=True)[..., None].clamp_min(1e-9)
        zn = z / scale
        zout = torch.stack([b(zn) for b in self._branches], dim=2)   # [N, R, C, 2]
        zout = zout.reshape(zout.shape[0], -1, 2)
        if self._residual:
            zout = zout + zn.repeat_interleave(self._comb_size, dim=1)
        return zout * scale

    def load_tf_weights(self, path):
        from rxlab.weights.tf_convert import load_tf_weights_into
        return load_tf_weights_into(self, path)


class CombCNNChannelEstimator(MeasuredErrVarMixin, PUSCHLSChannelEstimator):
    """Drop-in for ``PUSCHLSChannelEstimator`` (``baseline_combcnn_*``)."""

    def __init__(self, resource_grid, dmrs_length, dmrs_additional_position,
                 num_cdm_groups_without_data, comb_size=None, num_conv_channels=32,
                 do_fft=True, residual=True, time_interp="nn", **kwargs):
        super().__init__(resource_grid=resource_grid, dmrs_length=dmrs_length,
                         dmrs_additional_position=dmrs_additional_position,
                         num_cdm_groups_without_data=num_cdm_groups_without_data,
                         interpolation_type="nn", **kwargs)   # unused: see call()
        self._init_err_var_geometry(resource_grid)
        rg = resource_grid
        self._num_sym = int(rg.num_ofdm_symbols)
        self._num_eff_sub = int(rg.num_effective_subcarriers)
        self._time_interp = time_interp
        # _pilot_ind: flat indices into (num_ofdm_symbols * num_effective_subcarriers)
        ind = self._pilot_ind.cpu().numpy()
        sym = ind // self._num_eff_sub
        sub = ind % self._num_eff_sub
        self._dmrs_syms = np.sort(np.unique(sym[0, 0])).astype(np.int64)
        self._n_dmrs_sym = len(self._dmrs_syms)
        n_per_sym = sub[0, 0][sym[0, 0] == self._dmrs_syms[0]].size
        pilots = np.asarray(rg.pilot_pattern.pilots.cpu())
        self._comb = int(comb_size or 2)
        sub0 = sub[0, 0]
        offs = []
        for t in range(pilots.shape[0]):
            nz = np.abs(pilots[t, 0]) > 0
            offs.append(int(sub0[np.argmax(nz)] % self._comb) if nz.any() else 0)
        self._offsets = np.asarray(offs, np.int64)
        self._num_res = n_per_sym // self._comb
        gi = np.stack([np.arange(o, o + self._comb * self._num_res, self._comb)
                       for o in self._offsets])
        self.register_buffer("_gather_idx", torch.tensor(gi), persistent=False)
        self.register_buffer("_syms_t", torch.tensor(self._dmrs_syms, dtype=torch.float32),
                             persistent=False)
        self._cnn = CombCNNNet(comb_size=self._comb, num_conv_channels=num_conv_channels,
                               do_fft=do_fft, residual=residual)

    def _interpolate(self, h_hat):
        """[B,R,A,T,S,P] at the pilots -> [B,R,A,T,S,sym,sub]."""
        lead = h_hat.shape[:5]
        h = h_hat.reshape(*lead, self._n_dmrs_sym, -1)
        hp = h.permute(3, 0, 1, 2, 4, 5, 6)                    # [T,B,R,A,S,sym,P]
        idx = self._gather_idx[:, None, None, None, None, None, :].expand(
            *hp.shape[:-1], self._gather_idx.shape[-1])
        hp = torch.gather(hp, -1, idx)
        h = hp.permute(1, 2, 3, 0, 4, 5, 6)
        y = _to_complex(self._cnn(_to_ri(h.reshape(-1, self._num_res))))
        h_f = y.reshape(*lead, self._n_dmrs_sym, self._comb * self._num_res)
        syms = self._syms_t
        t = torch.arange(self._num_sym, dtype=torch.float32, device=h_f.device)[:, None]
        if self._time_interp == "nn" or self._n_dmrs_sym == 1:
            h_t = h_f[..., (t - syms[None]).abs().argmin(-1), :]
        else:
            d = t - syms[None]
            lo = ((d >= 0).long() * torch.arange(self._n_dmrs_sym, device=d.device)[None]
                  ).argmax(-1)
            hi = (lo + 1).clamp_max(self._n_dmrs_sym - 1)
            t_lo, t_hi = syms[lo], syms[hi]
            den = t_hi - t_lo
            w = torch.where(den != 0, (t[:, 0] - t_lo) / torch.where(den != 0, den, 1.), 0.)
            w = w.clamp(0., 1.).to(h_f.dtype)[..., None]
            h_t = h_f[..., lo, :] * (1 - w) + h_f[..., hi, :] * w
        return h_t[..., :self._num_eff_sub]

    def call(self, y, no):
        h_hat, err_var = self.estimate_at_pilot_locations(self._extract_pilots(y), no)
        h_hat = self._interpolate(h_hat)
        err_var = err_var.mean(-1, keepdim=True)
        err_var = torch.ones_like(h_hat.real) * err_var[..., None]
        return h_hat, self._replace_err_var(err_var)
