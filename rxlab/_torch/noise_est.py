"""Receiver-side noise variance from the DMRS (cuPHY style).

Sionna 2.2 port (PyTorch) of rxlab/_tf/noise_est.py; see that module for the
method and its biases. Only y, h_hat and the known pilots are used.

* :class:`DmrsResidualNoiseVarEstimator`: mean |y - sum_layers h_hat x|^2 over
  the DMRS REs (per batch element). Biased low by the share of the noise the
  channel estimate absorbs; identically 0 at full CDM load
  (``ls_residual_fraction == 0``).
* :class:`DmrsOccasionDiffNoiseCovEstimator`: R_ww from the difference of the
  despread LS estimates of two DMRS occasions; works at full load.
"""

import numpy as np
import torch
from sionna.phy.ofdm import RemoveNulledSubcarriers
from torch import nn

__all__ = ["DmrsResidualNoiseVarEstimator", "DmrsOccasionDiffNoiseCovEstimator"]


def _pilot_grid(pp):
    """Full-grid pilot symbols [tx, str, sym, sub] and the mask (bool)."""
    mask = pp.mask.cpu().numpy().astype(bool)
    pil = pp.pilots.cpu().numpy()
    x = np.zeros(mask.shape, np.complex64)
    for t in range(mask.shape[0]):
        for s in range(mask.shape[1]):
            x[t, s][mask[t, s]] = pil[t, s]
    return x, mask, pil


class DmrsResidualNoiseVarEstimator(nn.Module):
    """``(y, h_hat)`` -> no_hat [batch]."""

    def __init__(self, resource_grid, scale=1.0, floor=1e-8, dmrs_length=1, **kwargs):
        super().__init__()
        self._remove_nulled = RemoveNulledSubcarriers(resource_grid)
        self._scale = float(scale)
        self._floor = float(floor)
        x, mask, _ = _pilot_grid(resource_grid.pilot_pattern)
        idx = np.argwhere(np.any(mask, axis=(0, 1)))         # [N, 2] (sym, sub)
        self.register_buffer("_sym", torch.tensor(idx[:, 0]), persistent=False)
        self.register_buffer("_sub", torch.tensor(idx[:, 1]), persistent=False)
        xs = x[:, :, idx[:, 0], idx[:, 1]]                   # [tx, str, N]
        self.register_buffer("_x", torch.tensor(xs), persistent=False)
        self.num_dmrs_re = len(idx)
        n_occ = 2 * int(dmrs_length)
        m = (np.abs(xs) > 0).sum(axis=(0, 1))
        self.ls_residual_fraction = float(np.mean(1.0 - np.minimum(m, n_occ) / n_occ))

    def forward(self, y, h_hat):
        y = self._remove_nulled(y)                            # [b, rx, ant, sym, sub]
        y_p = y[..., self._sym, self._sub]                    # [b, rx, ant, N]
        h_p = h_hat[..., self._sym, self._sub]                # [b, rx, ant, tx, str, N]
        w = y_p - (h_p * self._x.to(h_p.dtype)).sum(dim=(-3, -2))
        no_hat = w.abs().square().mean(dim=(1, 2, 3))
        return (self._scale * no_hat).clamp_min(self._floor)


class DmrsOccasionDiffNoiseCovEstimator(nn.Module):
    """``y`` -> (r_ww [batch, ant, ant], no_hat [batch], n_samples)."""

    def __init__(self, resource_grid, dmrs_length, dmrs_additional_position,
                 num_cdm_groups_without_data, floor=1e-8, **kwargs):
        super().__init__()
        from sionna.phy.nr import PUSCHLSChannelEstimator
        self._ls = PUSCHLSChannelEstimator(
            resource_grid=resource_grid, dmrs_length=dmrs_length,
            dmrs_additional_position=dmrs_additional_position,
            num_cdm_groups_without_data=num_cdm_groups_without_data, interpolation_type="nn")
        self._floor = float(floor)
        x, mask, pil = _pilot_grid(resource_grid.pilot_pattern)
        x, mask, pil = x[:, 0], mask[:, 0], pil[:, 0]
        dmrs_sym = np.flatnonzero(np.any(mask, axis=(0, 2)))
        L = int(dmrs_length)
        occ = [dmrs_sym[i:i + L] for i in range(0, len(dmrs_sym), L)]
        if len(occ) < 2:
            raise ValueError("need >= 2 DMRS occasions (additional positions)")
        self._s1, self._s2 = int(occ[0][0]), int(occ[1][0])
        tones = [np.flatnonzero(np.abs(x[t, self._s1]) > 0)[::2] for t in range(x.shape[0])]
        assert len({len(v) for v in tones}) == 1, "unequal tone counts per layer"
        self.register_buffer("_tones", torch.tensor(np.stack(tones)), persistent=False)
        p2 = float(np.mean(np.abs(pil[np.abs(pil) > 0]) ** 2))
        self.c = 1.0 / (p2 * 2 * L)
        self.n_samples = x.shape[0] * len(tones[0])
        self.occasions = [o.tolist() for o in occ]

    def forward(self, y):
        b = y.shape[0]
        h, _ = self._ls(y, torch.ones(b, device=y.device))
        h = h[:, 0, :, :, 0]                                  # [b, ant, tx, sym, sub]
        d = h[..., self._s1, :] - h[..., self._s2, :]         # [b, ant, tx, sub]
        d = d.permute(2, 3, 0, 1)                             # [tx, sub, b, ant]
        t = torch.arange(d.shape[0], device=d.device)[:, None]
        d = d[t, self._tones]                                 # [tx, K, b, ant]
        d = d.permute(2, 0, 1, 3).reshape(b, -1, d.shape[-1])
        r = (d.mH @ d) / d.shape[1] / (2.0 * self.c)
        r = r.transpose(1, 2)
        no_hat = (r.diagonal(dim1=-2, dim2=-1).real.sum(-1) / r.shape[-1]).clamp_min(self._floor)
        return r, no_hat, self.n_samples
