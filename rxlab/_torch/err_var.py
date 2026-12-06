"""Receiver-side measurement of the channel-estimation error variance.

Sionna 2.2 port (PyTorch) of rxlab/_tf/err_var.py; see that module for the
derivation. In short: Sionna's analytic ``err_var`` is thermal-noise only and
flat over the grid; this mixin measures the frequency- and time-interpolation
error from the despread DMRS estimates (no genie information) and reports

    err_var(s) = sigma_est^2 + w(s) * sigma_drift^2 + sigma_freq^2

with ``w`` a Brownian-bridge profile between the two DMRS pair centres. At
full load the noise term cannot be measured (the cover codes consume all the
redundancy), so it stays analytic.

OFF by default (``measured_err_var=True`` per estimator, or
``MDX_MEASURED_ERRVAR=1``).
"""

import os

import numpy as np
import torch


def _masked_mean_sq(z, mask):
    num = (z.abs() ** 2 * mask).sum(-1)
    den = mask.sum(-1).clamp_min(1e-9)
    return num / den


def bridge_profile(num_ofdm_symbols, anchors, dtype=torch.float32, device=None):
    """w(s): 0 at the anchors, t(1-t) between them, linear growth outside."""
    a0, a1 = float(min(anchors)), float(max(anchors))
    gap = max(a1 - a0, 1e-6)
    s = np.arange(num_ofdm_symbols, dtype=np.float64)
    t = (s - a0) / gap
    w = np.where((t >= 0.0) & (t <= 1.0), t * (1.0 - t),
                 np.minimum(np.abs(np.where(t < 0.0, t, t - 1.0)), 1.0))
    return torch.tensor(w, dtype=dtype, device=device)


def measure_err_var(h_pilots, pilots, base_err_var, num_dmrs_syms, num_ofdm_symbols,
                    num_effective_subcarriers, anchors, freq_stride):
    """Measured err_var [sym, sub] (broadcastable to h_hat), or None when the
    DMRS layout is not two adjacent pairs."""
    if num_dmrs_syms < 4 or num_dmrs_syms % 2 != 0:
        return None
    sig_est = base_err_var

    def split(z, n):
        return z.reshape(*z.shape[:-1], n, z.shape[-1] // n)

    h = split(h_pilots, num_dmrs_syms)
    m = (split(pilots.to(h_pilots.dtype), num_dmrs_syms).abs() > 0).to(torch.float32)
    p1 = (h[..., 0, :] + h[..., 1, :]) / 2
    p2 = (h[..., 2, :] + h[..., 3, :]) / 2
    mp = m[..., 0, :] * m[..., 1, :] * m[..., 2, :] * m[..., 3, :]
    sig_across = _masked_mean_sq(p1 - p2, mp)
    sig_drift = (sig_across.mean() - 2.0 * sig_est).clamp_min(0.0)

    d = int(freq_stride)
    sub = p1[..., ::d]
    msub = mp[..., ::d]
    if sub.shape[-1] >= 3:
        second = sub[..., 1:-1] - (sub[..., :-2] + sub[..., 2:]) / 2
        m2 = msub[..., 1:-1] * msub[..., :-2] * msub[..., 2:]
        sig_freq = (_masked_mean_sq(second, m2).mean() - 1.5 * sig_est).clamp_min(0.0)
    else:
        sig_freq = torch.zeros((), device=h_pilots.device)

    w = bridge_profile(num_ofdm_symbols, anchors, device=h_pilots.device)
    ev = (sig_est + sig_drift * w)[:, None] + sig_freq
    return ev.expand(num_ofdm_symbols, num_effective_subcarriers)


class MeasuredErrVarMixin:
    """Mix into a ``PUSCHLSChannelEstimator`` subclass to report a measured
    err_var. Call ``_init_err_var_geometry(resource_grid)`` from ``__init__``
    after ``super().__init__``."""

    def _init_err_var_geometry(self, resource_grid, measured_err_var=None):
        if measured_err_var is None:
            measured_err_var = bool(int(os.environ.get("MDX_MEASURED_ERRVAR", "0")))
        self._measured_err_var = bool(measured_err_var)
        self._ev_num_sym = int(resource_grid.num_ofdm_symbols)
        self._ev_num_sub = int(resource_grid.num_effective_subcarriers)
        mask = np.asarray(resource_grid.pilot_pattern.mask.cpu())
        dmrs_sym = np.where(mask[0, 0].sum(axis=-1) > 0)[0]
        self._ev_num_dmrs = int(len(dmrs_sym))
        if self._ev_num_dmrs >= 4 and self._ev_num_dmrs % 2 == 0:
            pairs = dmrs_sym.reshape(-1, 2).mean(axis=1)
            self._ev_anchors = (float(pairs[0]), float(pairs[-1]))
        else:
            self._ev_anchors = None
            if self._measured_err_var:
                print(f"[err_var] {self.__class__.__name__}: DMRS layout "
                      f"{dmrs_sym.tolist()} is not adjacent pairs; measured "
                      f"err_var disabled, using the analytic value.")
                self._measured_err_var = False
        self._ev_pilots = np.asarray(resource_grid.pilot_pattern.pilots.cpu())
        self._ev_freq_stride = int(2 * getattr(self, "_num_cdm_groups_without_data", 2))
        nz = np.abs(self._ev_pilots[:, 0, :]) > 0
        users_per_re = int(nz.sum(axis=0).max()) if nz.size else 1
        self._ev_spare = self._ev_freq_stride / max(users_per_re, 1)
        if self._measured_err_var and self._ev_spare <= 1.0:
            print(f"[err_var] {self.__class__.__name__}: {users_per_re} users share each "
                  f"pilot RE and the despreading gain is {self._ev_freq_stride} -> no spare "
                  "redundancy. Noise term stays ANALYTIC; only the interpolation terms "
                  "are measured.")

    def estimate_at_pilot_locations(self, y_pilots, no):
        h_p, ev = super().estimate_at_pilot_locations(y_pilots, no)
        if getattr(self, "_measured_err_var", False):
            self._ev_y_pilots = h_p
            self._ev_base = ev.mean().to(torch.float32)
        return h_p, ev

    def _replace_err_var(self, err_var):
        if not getattr(self, "_measured_err_var", False):
            return err_var
        y_p = getattr(self, "_ev_y_pilots", None)
        if y_p is None or self._ev_anchors is None:
            return err_var
        ev = measure_err_var(
            y_p, torch.as_tensor(self._ev_pilots, device=y_p.device), self._ev_base,
            self._ev_num_dmrs, self._ev_num_sym, self._ev_num_sub, self._ev_anchors,
            self._ev_freq_stride)
        return err_var if ev is None else ev
