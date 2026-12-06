"""Multi-stage MMSE channel estimator with delay estimation.

Sionna 2.2 port (PyTorch) of rxlab/_tf/multistage_estimator.py; see that file
(and docs/multistage-estimator.md in the TF repo) for the full derivation.

Follows the multi-stage scheme of NVIDIA Aerial cuPHY's PUSCH channel
estimator (``PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST``). Written
from the algorithm, not ported from that source.

    [1] LS despreading at DMRS REs           (inherited, identical to LS/lin)
    [2] delay estimation  tau_hat            per user, from the phase ramp
    [3] delay-domain centring                de-rotate the pilot estimates
    [4] interpolation across the grid        the inner interpolator
    [5] undo the rotation                    re-apply the ramp

Port notes: ``xla_safe_lstsq`` is gone (Sionna 2.2's Wiener filters already
solve with Cholesky plus diagonal loading); ``xla_safe`` is accepted and
ignored.
"""

import numpy as np
import torch
from sionna.phy.nr import PUSCHLSChannelEstimator
from sionna.phy.ofdm import BaseChannelInterpolator, LinearInterpolator, PilotPattern
from sionna.phy.utils import flatten_last_dims

from .lmmse import LMMSEInterpolator

__all__ = ["centre_freq_cov", "DelayCentredInterpolator", "parse_order",
           "NoTimeLMMSEInterpolator", "TimeLinearInterpolator", "make_lmmse_interpolator",
           "cuphy_freq_window", "multistage_settings", "WindowedInterpolator",
           "MultiStageChannelEstimator"]


def centre_freq_cov(cov_mat_freq):
    """Remove the mean-delay phase ramp from a frequency covariance matrix:
    theta = angle(sum_k R[k+1, k]); R_c[k,k'] = R[k,k'] exp(-j theta (k - k'))."""
    r = torch.as_tensor(cov_mat_freq)
    theta = torch.angle(torch.diagonal(r, offset=-1).sum())
    k = torch.arange(r.shape[0], dtype=theta.dtype, device=r.device)
    ang = -theta * (k[:, None] - k[None, :])
    return r * torch.polar(torch.ones_like(ang), ang).to(r.dtype)


class DelayCentredInterpolator(BaseChannelInterpolator):
    """Wraps an interpolator with delay estimation, de-rotation and re-rotation.

    Parameters
    ----------
    interpolator : callable (h_hat, err_var) -> grids
    pilot_ind : [num_tx, num_streams, num_pilots] int, indices into the
        flattened (num_ofdm_symbols * num_eff_sub) grid (Sionna 2.2)
    fft_size, num_ofdm_symbols, num_eff_sub : int
    pilot_spacing : int, spacing of DISTINCT channel estimates
        (2 * num_cdm_groups_without_data, cuPHY's rule)
    """

    def __init__(self, interpolator, pilot_ind, fft_size, num_ofdm_symbols, num_eff_sub,
                 pilot_spacing, xla_safe=True, precision=None, device=None):
        super().__init__(precision=precision, device=device)
        self._interpol = interpolator
        self._fft_size = int(fft_size)
        self._num_ofdm_symbols = int(num_ofdm_symbols)
        self._num_eff_sub = int(num_eff_sub)
        ind = np.asarray(pilot_ind)
        # Sionna 2.2 pilot indices run over the EFFECTIVE subcarriers
        # (0.19: fft_size; the same when there are no guard/DC carriers)
        sub = ind % self._num_eff_sub
        sym = ind // self._num_eff_sub
        self.register_buffer("_pilot_sub", torch.tensor(sub, dtype=self.dtype,
                                                        device=self.device))
        self._P = int(pilot_spacing)
        assert self._P >= 1, "pilot_spacing must be >= 1"
        pos = {(int(sy), int(sb)): i for i, (sy, sb) in enumerate(zip(sym[0, 0], sub[0, 0]))}
        pairs = [(i, pos[(int(sy), int(sb) + self._P)])
                 for i, (sy, sb) in enumerate(zip(sym[0, 0], sub[0, 0]))
                 if (int(sy), int(sb) + self._P) in pos]
        self._has_pairs = len(pairs) > 0
        if self._has_pairs:
            self.register_buffer("_ia", torch.tensor([a for a, _ in pairs], device=self.device))
            self.register_buffer("_ib", torch.tensor([b for _, b in pairs], device=self.device))

    def estimate_phi(self, h_hat):
        """Mean phase rotation per P subcarriers, one value per user:
        [b, rx, ant, tx, str, P] -> [b, rx, 1, tx, str, 1]."""
        ha = h_hat[..., self._ia]
        hb = h_hat[..., self._ib]
        accum = (hb * ha.conj()).sum(dim=-1, keepdim=True).sum(dim=2, keepdim=True)
        return torch.angle(accum)

    def __call__(self, h_hat, err_var):
        if not self._has_pairs:
            return self._interpol(h_hat, err_var)
        rate = self.estimate_phi(h_hat) / self._P            # rad / subcarrier
        sub = self._pilot_sub.reshape(1, 1, 1, *self._pilot_sub.shape)
        ang = -rate * sub
        h_rot = h_hat * torch.polar(torch.ones_like(ang), ang)
        h_int, err_var = self._interpol(h_rot, err_var)
        n = torch.arange(self._num_eff_sub, dtype=rate.dtype, device=rate.device)
        ang_g = rate.reshape(*rate.shape[:-1], 1, 1) * n.reshape([1] * 6 + [-1])
        h_int = h_int * torch.polar(torch.ones_like(ang_g), ang_g)
        return h_int, err_var


def parse_order(order):
    """Validate a MultiStage smoothing order such as "f", "s-f" or "s-f-t"."""
    o = order.split("-") if isinstance(order, str) else list(order)
    assert o and all(x in ("s", "f", "t") for x in o) and len(set(o)) == len(o), \
        f"invalid multistage order {order!r}: use letters s, f, t joined by '-'"
    assert "f" in o, f"multistage order {order!r} must contain 'f'"
    return o


def _np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


class NoTimeLMMSEInterpolator:
    """Space / frequency Wiener stages WITHOUT a time Wiener stage, run on the
    DMRS symbols only. Output: grid [b, rx, ant, tx, str, num_dmrs_sym, sub]
    -- follow it with :class:`TimeLinearInterpolator`."""

    def __init__(self, pilot_pattern, cov_mat_time, cov_mat_freq, cov_mat_space=None,
                 order="f"):
        o = parse_order(order)
        assert "t" not in o, "use LMMSEInterpolator when order contains 't'"
        mask = _np(pilot_pattern.mask)
        num_sym = mask.shape[2]
        dmrs_sym = np.flatnonzero(mask.reshape(-1, num_sym, mask.shape[3]).any(axis=(0, 2)))
        self.dmrs_sym = dmrs_sym
        red_pp = PilotPattern(mask[:, :, dmrs_sym, :], _np(pilot_pattern.pilots))
        cov_t = torch.as_tensor(cov_mat_time)
        idx = torch.as_tensor(dmrs_sym, device=cov_t.device)
        cov_t = cov_t[idx][:, idx]
        # stages built with last_step=False, as in the chain ending in "t"
        self._lmmse = LMMSEInterpolator(red_pp, cov_mat_time=cov_t, cov_mat_freq=cov_mat_freq,
                                        cov_mat_space=cov_mat_space, order="-".join(o + ["t"]))
        l = self._lmmse
        self._stages = list(zip(o, l._interpolators[:-1], l._err_var_masks[:-1]))

    def __call__(self, h_hat, err_var):
        h, e = self._lmmse.scatter(h_hat, err_var)
        for o, interp, mask in self._stages:
            h, e = LMMSEInterpolator.apply_stage(o, interp, mask, h, e)
        return h, e


class TimeLinearInterpolator:
    """Linear interpolation across OFDM symbols between the DMRS symbols
    (input: grid holding the DMRS symbols only)."""

    def __init__(self, pilot_pattern):
        mask = _np(pilot_pattern.mask)
        num_tx, num_str, num_sym, num_sub = mask.shape
        dmrs_sym = np.flatnonzero(mask.reshape(-1, num_sym, num_sub).any(axis=(0, 2)))
        assert len(dmrs_sym) > 0
        for t in range(num_tx):
            for s in range(num_str):
                got = np.flatnonzero(mask[t, s].any(axis=-1))
                assert np.array_equal(got, dmrs_sym), "DMRS symbols differ between streams"
        full = np.zeros(mask.shape, np.int32)
        full[:, :, dmrs_sym, :] = 1
        pilots = np.ones([num_tx, num_str, len(dmrs_sym) * num_sub], np.complex64)
        self._lin = LinearInterpolator(PilotPattern(full, pilots))

    def __call__(self, h_grid, ev_grid):
        ev_grid = torch.broadcast_to(ev_grid, h_grid.shape)
        return self._lin(flatten_last_dims(h_grid, 2), flatten_last_dims(ev_grid, 2))


def make_lmmse_interpolator(pilot_pattern, cov_mat_time, cov_mat_freq, cov_mat_space=None,
                            order="f"):
    """Full-grid interpolator for one block of subcarriers and any order."""
    o = parse_order(order)
    n_sc = pilot_pattern.num_effective_subcarriers
    cov_f = torch.as_tensor(cov_mat_freq)
    assert cov_f.shape[0] >= n_sc, \
        f"frequency covariance {cov_f.shape[0]} narrower than block {n_sc}"
    cov_f = cov_f[:n_sc, :n_sc]
    if "s" in o:
        assert cov_mat_space is not None, f"order {order!r} needs space cov"
    if "t" in o:
        return LMMSEInterpolator(pilot_pattern, cov_mat_time=cov_mat_time, cov_mat_freq=cov_f,
                                 cov_mat_space=cov_mat_space, order="-".join(o))
    f = NoTimeLMMSEInterpolator(pilot_pattern, cov_mat_time, cov_f, cov_mat_space, order)
    t = TimeLinearInterpolator(pilot_pattern)
    return lambda h_hat, err_var: t(*f(h_hat, err_var))


def cuphy_freq_window(num_prb):
    """(PRBs in, PRBs out) per frequency window, as cuPHY's cluster sizes."""
    if num_prb <= 3:
        return num_prb, num_prb
    if num_prb >= 8 and num_prb % 4 == 0:
        return 8, 4
    return 4, 2


def multistage_settings(sys_parameters, num_prb):
    """Resolve the MultiStage config keys into (order, freq_window or None).
    See the TF docstring for the keys (multistage_order,
    multistage_freq_window, multistage_freq_only)."""
    order = getattr(sys_parameters, "multistage_order", None)
    legacy = order is None and not getattr(sys_parameters, "multistage_freq_only", True)
    if order is None:
        order = "s-f-t" if legacy else "f"
    order = "-".join(parse_order(order))
    win = getattr(sys_parameters, "multistage_freq_window", None)
    if win is None:
        win = "full" if legacy else "cuphy"
    if isinstance(win, str):
        if win == "cuphy":
            win = cuphy_freq_window(num_prb)
        elif win == "full":
            win = None
        else:
            raise ValueError(f"multistage_freq_window {win!r}: use 'cuphy', "
                             "'full' or [n_in, n_out]")
    else:
        win = (int(win[0]), int(win[1]))
    return order, win


class WindowedInterpolator(BaseChannelInterpolator):
    """Short, fixed-length Wiener smoothing per PRB window (cuPHY style).

    Window c outputs PRBs [c*n_out, (c+1)*n_out) from the n_in PRBs centred on
    them (edge windows pinned to the band edges). All windows are stacked into
    the batch dimension and processed by one inner call.
    """

    def __init__(self, pilot_pattern, pilot_ind, num_prb, n_in, n_out, cov_mat_time,
                 cov_mat_freq, cov_mat_space=None, order="s-f-t", freq_only=False,
                 precision=None, device=None):
        super().__init__(precision=precision, device=device)
        if freq_only:
            order = "f"
        order = "-".join(parse_order(order))
        n_in, n_out = int(n_in), int(n_out)
        assert 1 <= n_out <= n_in <= num_prb, (n_in, n_out, num_prb)
        assert (n_in - n_out) % 2 == 0, "n_in - n_out must be even"
        mask = _np(pilot_pattern.mask)
        pil = _np(pilot_pattern.pilots)
        num_tx, num_str, num_sym, num_sub = mask.shape
        assert num_sub == 12 * num_prb, (num_sub, num_prb)
        n_sc = 12 * n_in
        edge = (n_in - n_out) // 2
        n_win = -(-num_prb // n_out)
        full = np.zeros(mask.shape, np.complex64)
        for t in range(num_tx):
            for st in range(num_str):
                full[t, st][mask[t, st].astype(bool)] = pil[t, st]
        ind = np.asarray(pilot_ind)
        slot_of = {}
        for t in range(num_tx):
            for st in range(num_str):
                for j, flat in enumerate(ind[t, st]):
                    slot_of[(t, st, int(flat) // num_sub, int(flat) % num_sub)] = j
        starts, keep_lo, keep_hi, gather = [], [], [], []
        sub_mask = sub_pil = sub_z = None
        for c in range(n_win):
            p0 = min(max(c * n_out - edge, 0), num_prb - n_in)
            lo = c * n_out - p0
            hi = min((c + 1) * n_out, num_prb) - p0
            s0 = 12 * p0
            m_c = mask[..., s0:s0 + n_sc]
            z_c = np.abs(full[..., s0:s0 + n_sc]) > 0
            if sub_mask is None:
                sub_mask, sub_z = m_c, z_c
                sub_pil = np.stack([np.stack(
                    [full[t, st, :, s0:s0 + n_sc][m_c[t, st].astype(bool)]
                     for st in range(num_str)]) for t in range(num_tx)])
            assert np.array_equal(m_c, sub_mask) and np.array_equal(z_c, sub_z), \
                "DMRS layout differs between frequency windows"
            g = np.zeros(sub_pil.shape, np.int64)
            for t in range(num_tx):
                for st in range(num_str):
                    rc = np.argwhere(m_c[t, st].astype(bool))
                    g[t, st] = [slot_of[(t, st, r, s0 + k)] for r, k in rc]
            gather.append(g)
            starts.append(p0)
            keep_lo.append(lo)
            keep_hi.append(hi)
        self._n_win, self._n_sc = n_win, n_sc
        self.register_buffer("_gather", torch.tensor(np.concatenate(gather, axis=-1),
                                                     device=self.device))
        self._p_w = sub_pil.shape[-1]
        out_idx = np.full(num_sub, -1, np.int64)
        for c in range(n_win):
            for prb in range(keep_lo[c], keep_hi[c]):
                for k in range(12):
                    out_idx[12 * (starts[c] + prb) + k] = c * n_sc + 12 * prb + k
        assert (out_idx >= 0).all(), "frequency windows do not cover the band"
        self.register_buffer("_out_idx", torch.tensor(out_idx, device=self.device))
        self.windows = list(zip(starts, keep_lo, keep_hi))
        sub_pp = PilotPattern(sub_mask, sub_pil)
        cov_f = torch.as_tensor(cov_mat_freq)
        assert cov_f.shape[0] >= n_sc, \
            f"frequency covariance {cov_f.shape[0]} narrower than window {n_sc}"
        self.order = order
        self._time_lin = None
        if "t" in parse_order(order):
            self._inner = LMMSEInterpolator(sub_pp, cov_mat_time=cov_mat_time,
                                            cov_mat_freq=cov_f[:n_sc, :n_sc],
                                            cov_mat_space=cov_mat_space, order=order)
        else:
            self._inner = NoTimeLMMSEInterpolator(sub_pp, cov_mat_time, cov_f[:n_sc, :n_sc],
                                                  cov_mat_space, order)
            self._time_lin = TimeLinearInterpolator(pilot_pattern)

    def _to_windows(self, x):
        """[b, rx, ant, tx, str, P] -> [W*b, rx, ant, tx, str, P_w]"""
        xt = x.permute(3, 4, 0, 1, 2, 5)                  # [tx, str, b, rx, ant, P]
        g = self._gather[:, :, None, None, None, :].expand(*xt.shape[:5], -1)
        xt = torch.gather(xt, -1, g)
        xt = xt.reshape(*xt.shape[:5], self._n_win, self._p_w)
        xt = xt.permute(5, 2, 3, 4, 0, 1, 6)              # [W, b, rx, ant, tx, str, P_w]
        return xt.reshape(-1, *xt.shape[2:])

    def _from_windows(self, z, batch):
        """[W*b, rx, ant, tx, str, sym, n_sc] -> [b, rx, ant, tx, str, sym, N_sc]"""
        z = z.reshape(self._n_win, batch, *z.shape[1:])
        z = z.permute(1, 2, 3, 4, 5, 6, 0, 7)
        z = z.reshape(*z.shape[:6], self._n_win * self._n_sc)
        return z[..., self._out_idx]

    def __call__(self, h_hat, err_var):
        err_var = torch.broadcast_to(err_var, h_hat.shape)
        batch = h_hat.shape[0]
        h_int, ev = self._inner(self._to_windows(h_hat), self._to_windows(err_var))
        ev = torch.broadcast_to(ev, h_int.shape)
        h_out = self._from_windows(h_int, batch)
        ev_out = self._from_windows(ev, batch)
        if self._time_lin is not None:
            h_out, ev_out = self._time_lin(h_out, ev_out)
        return h_out, ev_out


class MultiStageChannelEstimator(PUSCHLSChannelEstimator):
    """LS + delay-centred interpolation. Drop-in for PUSCHLSChannelEstimator:
    inputs ``(y, no)``, same output layout."""

    def __init__(self, resource_grid, dmrs_length, dmrs_additional_position,
                 num_cdm_groups_without_data, interpolation_type="lin", interpolator=None,
                 pilot_spacing=None, xla_safe=True, freq_window=None, window_cov=None,
                 freq_only=False, order=None, **kwargs):
        super().__init__(resource_grid=resource_grid, dmrs_length=dmrs_length,
                         dmrs_additional_position=dmrs_additional_position,
                         num_cdm_groups_without_data=num_cdm_groups_without_data,
                         interpolation_type=interpolation_type if interpolator is None
                         else "nn", interpolator=interpolator, **kwargs)
        rg = resource_grid
        inner = self._interpol if (interpolator is not None or interpolation_type) else None
        if freq_only and order is None:
            order = "f"
        pilot_ind = self._pilot_ind.cpu().numpy()
        if freq_window is not None:
            assert window_cov is not None, "freq_window needs window_cov"
            num_prb = rg.num_effective_subcarriers // 12
            wc = list(window_cov)
            if order is not None:
                wc = (wc + [None, None])[:3] + [order]
            inner = WindowedInterpolator(rg.pilot_pattern, pilot_ind, num_prb,
                                         freq_window[0], freq_window[1], *wc,
                                         precision=self.precision, device=self.device)
            self.freq_windows = inner.windows
            self.freq_window_prb = (int(freq_window[0]), int(freq_window[1]))
        elif order is not None:
            assert window_cov is not None, "order needs window_cov"
            wc = (list(window_cov) + [None, None])[:3]
            inner = make_lmmse_interpolator(rg.pilot_pattern, *wc, order=order)
        self.order = None if order is None else "-".join(parse_order(order))
        if inner is None:
            inner = LinearInterpolator(rg.pilot_pattern)
        if pilot_spacing is None:
            pilot_spacing = 2 * int(num_cdm_groups_without_data)
        self._interpol = DelayCentredInterpolator(
            inner, pilot_ind=pilot_ind, fft_size=rg.fft_size,
            num_ofdm_symbols=rg.num_ofdm_symbols, num_eff_sub=rg.num_effective_subcarriers,
            pilot_spacing=pilot_spacing, xla_safe=xla_safe, precision=self.precision,
            device=self.device)
        self._interpolation_type = "delay_centred"
