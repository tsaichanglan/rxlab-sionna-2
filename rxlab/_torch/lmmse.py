#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# rxlab: Sionna 0.19's LMMSEInterpolator rebuilt on Sionna 2.2's
# LMMSEChannelEstimator (Sionna 2 removed the interpolator class).

"""``LMMSEInterpolator`` for Sionna 2.2.

Sionna 0.19 had an ``LMMSEInterpolator`` that plugged into
``LSChannelEstimator(interpolator=...)``. Sionna 2 merged it with the LS stage
into :class:`sionna.phy.ofdm.LMMSEChannelEstimator`, which takes ``y``
instead of pilot estimates. The TF receivers use the interpolator form
(behind the CDM-aware PUSCH LS estimator, inside the low-complexity per-band
LMMSE, inside MultiStage's delay-centring and frequency windows), so this
class restores it: it builds an ``LMMSEChannelEstimator`` on a resource grid
made from the pilot pattern and runs only its scatter and filter stages.

Differences from 0.19: the Wiener filters are Sionna 2.2's, which solve with
Cholesky plus a small diagonal loading instead of ``tf.linalg.lstsq`` (the
TF code's ``xla_safe_lstsq`` patch did the same, so that patch is a no-op here).
"""

from typing import Tuple

import torch
from sionna.phy.ofdm import BaseChannelInterpolator, LMMSEChannelEstimator, ResourceGrid
from sionna.phy.utils import expand_to_rank

__all__ = ["LMMSEInterpolator"]


class LMMSEInterpolator(BaseChannelInterpolator):
    """LMMSEInterpolator(pilot_pattern, cov_mat_time, cov_mat_freq,
    cov_mat_space=None, order="t-f", precision=None, device=None)

    Input ``(h_hat, err_var)`` at the pilot positions
    ``[batch, num_rx, num_rx_ant, num_tx, num_streams, num_pilots]``
    (``err_var`` broadcastable); output the full-grid estimates
    ``[..., num_ofdm_symbols, num_effective_subcarriers]`` and error variances.
    """

    def __init__(self, pilot_pattern, cov_mat_time, cov_mat_freq, cov_mat_space=None,
                 order="t-f", precision=None, device=None):
        super().__init__(precision=precision, device=device)
        num_tx, num_str, num_sym, num_sc = pilot_pattern.mask.shape
        rg = ResourceGrid(num_ofdm_symbols=num_sym, fft_size=num_sc, subcarrier_spacing=30e3,
                          num_tx=num_tx, num_streams_per_tx=num_str,
                          pilot_pattern=pilot_pattern, precision=self.precision,
                          device=self.device)

        def _t(m):
            return None if m is None else torch.as_tensor(m, device=self.device).to(self.cdtype)
        self._est = LMMSEChannelEstimator(rg, _t(cov_mat_time), _t(cov_mat_freq),
                                          _t(cov_mat_space), order=order,
                                          precision=self.precision, device=self.device)
        # names of the 0.19 attributes that rxlab code reads
        self._order = list(self._est._order)
        self._interpolators = list(self._est._filters)
        self._err_var_masks = list(self._est._err_var_masks)
        self._num_ofdm_symbols = num_sym
        self._num_effective_subcarriers = num_sc

    def scatter(self, h_hat, err_var) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pilot estimates -> zero-filled grids (pilots with value 0 dropped,
        as in Sionna)."""
        e = self._est
        err_var = torch.broadcast_to(err_var, h_hat.shape)
        shape = (*h_hat.shape[:-1], self._num_ofdm_symbols, self._num_effective_subcarriers)
        h_rg = h_hat.new_zeros(shape)
        e_rg = err_var.new_zeros(shape)
        tx, st, p = e._scatter_tx, e._scatter_st, e._scatter_p
        sb, sc = e._scatter_sb, e._scatter_sc
        h_rg[:, :, :, tx, st, sb, sc] = h_hat[:, :, :, tx, st, p]
        e_rg[:, :, :, tx, st, sb, sc] = err_var[:, :, :, tx, st, p]
        return h_rg, e_rg

    @staticmethod
    def apply_stage(o, lmmse_filter, err_var_mask, h_hat, err_var):
        """One filter stage on the grids, with the same transposes as Sionna."""
        if o == "f":
            h_hat, err_var = lmmse_filter(h_hat, err_var)
        elif o == "t":
            h_hat, err_var = lmmse_filter(h_hat.transpose(-1, -2), err_var.transpose(-1, -2))
            h_hat, err_var = h_hat.transpose(-1, -2), err_var.transpose(-1, -2)
        else:  # "s": antennas innermost
            h_hat = h_hat.permute(0, 1, 3, 4, 5, 6, 2)
            err_var = err_var.permute(0, 1, 3, 4, 5, 6, 2)
            h_hat, err_var = lmmse_filter(h_hat, err_var)
            h_hat = h_hat.permute(0, 1, 6, 2, 3, 4, 5)
            err_var = err_var.permute(0, 1, 6, 2, 3, 4, 5)
        err_var = err_var * expand_to_rank(err_var_mask, err_var.dim(), 0)
        return h_hat, err_var

    @torch.compiler.disable
    def __call__(self, h_hat, err_var):
        h, ev = self.scatter(h_hat, err_var)
        for o, f, m in zip(self._order, self._interpolators, self._err_var_masks):
            h, ev = self.apply_stage(o, f, m, h, ev)
        return h, torch.clamp_min(ev, 0.0)
