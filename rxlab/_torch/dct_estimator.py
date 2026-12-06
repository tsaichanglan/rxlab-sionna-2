"""DCT-denoising channel estimator after FlexRAN 24.03, delay-centred.

Sionna 2.2 port (PyTorch) of rxlab/_tf/dct_estimator.py; see that module for
the FlexRAN mapping and the deviations. Systems ``baseline_dct_{lmmse,kbest}``:

    [1] LS + OCC despreading at the DMRS REs
    [2]-[3] per-user timing offset, delay centring    (DelayCentredInterpolator)
    [4a] per DMRS symbol / layer / antenna: DCT-II, keep taps < nWindow (and
         above kappa x the out-of-window power), IDCT
    [4b] interpolation: linear (default) or a Wiener smoother
    [5] restore the delay

DCT index n of M samples spaced d Hz corresponds to delay n / (2 M d).
"""

import math

import numpy as np
import torch
from sionna.phy.nr import PUSCHLSChannelEstimator
from sionna.phy.ofdm import LinearInterpolator
from sionna.phy.ofdm.channel_estimation import BaseChannelInterpolator

from .multistage_estimator import DelayCentredInterpolator


def dct_matrix(n):
    """Orthonormal DCT-II matrix C [n, n]: c = C @ x, x = C.T @ c."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    c[0] /= np.sqrt(2.0)
    return c


def dct_lowpass_projector(n, k):
    c = dct_matrix(n)
    return c[:k].T @ c[:k]


class BlockDCTLowpass:
    """Per-block DCT denoiser along the last axis (see the TF docstring).
    Returns (x_denoised, kept_frac)."""

    def __init__(self, n_total, n_blk, num_keep=None, max_delay=None, spacing_hz=None,
                 threshold=0.0, cp_ratio=144 / 2048, n_layer_grp=1, multi_layer=False):
        n_blk = min(int(n_blk), int(n_total))
        self.n_total, self.n_blk = int(n_total), n_blk
        self.nb = n_total // n_blk
        self.n_rem = n_total - self.nb * n_blk
        self.threshold = float(threshold)
        self.n_layer_grp = max(1, int(n_layer_grp))

        def keep_for(n):
            if num_keep is not None:
                return max(1, min(n, round(int(num_keep) * n / n_blk)))
            if max_delay is not None:
                assert spacing_hz is not None
                return min(n, int(math.ceil(2 * n * spacing_hz * max_delay)) + 1)
            return max(1, int(math.floor(cp_ratio * n / (2 if multi_layer else 1))))

        self.num_keep = keep_for(n_blk)
        self._c = torch.tensor(dct_matrix(n_blk), dtype=torch.float32)
        if self.n_rem:
            self.num_keep_rem = keep_for(self.n_rem)
            self._c_rem = torch.tensor(dct_matrix(self.n_rem), dtype=torch.float32)

    @staticmethod
    def _mm(x, a):
        a = a.to(x.device)
        return torch.complex(x.real @ a, x.imag @ a)

    def _block(self, x, c, k):
        n = c.shape[0]
        coef = self._mm(x, c.T)
        keep = (torch.arange(n, device=x.device) < k).expand(coef.shape)
        n_len = n // self.n_layer_grp
        if self.threshold > 0 and k < n_len:
            pw = coef.abs().square()
            p_out = pw[..., k:n_len].mean(-1, keepdim=True)
            keep = keep & (pw >= self.threshold * p_out)
        coef = torch.where(keep, coef, torch.zeros_like(coef))
        frac = keep.to(torch.float32).sum(-1, keepdim=True) / max(n_len, 1)
        return self._mm(coef, c), frac.expand(coef.shape)

    def __call__(self, h):
        lead = h.shape[:-1]
        n_full = self.nb * self.n_blk
        hf, ff = self._block(h[..., :n_full].reshape(*lead, self.nb, self.n_blk), self._c,
                             self.num_keep)
        hf, ff = hf.reshape(*lead, n_full), ff.reshape(*lead, n_full)
        if not self.n_rem:
            return hf, ff
        hr, fr = self._block(h[..., n_full:], self._c_rem, self.num_keep_rem)
        return torch.cat([hf, hr], -1), torch.cat([ff, fr], -1)


class PilotDCTDenoiser(BaseChannelInterpolator):
    """[4a] then [4b]: DCT-denoise each user's non-zero pilot tones, then
    call ``inner``."""

    def __init__(self, inner, pilot_pattern, pilot_ind, num_prb, n_prb, subcarrier_spacing,
                 num_keep=None, max_delay=None, scale_err_var=True, threshold=None,
                 n_layer_grp=1, dmrs_length=1, cp_ratio=144 / 2048):
        super().__init__()
        self._inner = inner
        pil = pilot_pattern.pilots.cpu().numpy()
        mask = pilot_pattern.mask.cpu().numpy()
        num_sub = mask.shape[-1]
        ind = np.asarray(pilot_ind)
        num_tx, num_str, num_p = ind.shape
        sel, sub_sel, n_sym = [], [], None
        for t in range(num_tx):
            for s in range(num_str):
                full = np.zeros(mask.shape[2:], np.complex64)
                full[mask[t, s].astype(bool)] = pil[t, s]
                nz = np.abs(full.reshape(-1)[ind[t, s]]) > 0
                j = np.where(nz)[0]
                sym = ind[t, s][j] // num_sub
                sub = ind[t, s][j] % num_sub
                order = np.lexsort((sub, sym))
                j, sym, sub = j[order], sym[order], sub[order]
                syms = np.unique(sym)
                per = np.bincount(sym)[syms]
                assert (per == per[0]).all(), "pilots per DMRS symbol differ"
                if n_sym is None:
                    n_sym, m = len(syms), int(per[0])
                assert (len(syms), int(per[0])) == (n_sym, m), "pilot layout differs between users"
                sel.append(j)
                sub_sel.append(sub[:m])
        assert m % num_prb == 0, (m, num_prb)
        per_prb = m // num_prb
        d = np.diff(sub_sel[0])
        assert (d == d[0]).all(), "pilot comb is not uniform"
        self.pilot_step_tones = int(d[0])
        self.pilots_per_symbol = m
        self._n_sym, self._m = n_sym, m
        sel = np.stack(sel).reshape(num_tx, num_str, -1)
        self.register_buffer("_sel", torch.tensor(sel, dtype=torch.long), persistent=False)
        back = np.empty((num_tx, num_str, num_p), np.int64)
        for t in range(num_tx):
            for s in range(num_str):
                back[t, s] = n_sym * m + np.arange(num_p)
                back[t, s][sel[t, s]] = np.arange(n_sym * m)
        self.register_buffer("_back", torch.tensor(back), persistent=False)
        multi = int(n_layer_grp) > 4 * int(dmrs_length)
        if threshold is None:
            threshold = 5.0 if multi else 3.0
        n_blk = per_prb * (num_prb if not n_prb else min(int(n_prb), num_prb))
        self.dct = BlockDCTLowpass(m, n_blk, num_keep=num_keep, max_delay=max_delay,
                                   spacing_hz=self.pilot_step_tones * subcarrier_spacing,
                                   threshold=threshold, cp_ratio=cp_ratio,
                                   n_layer_grp=n_layer_grp, multi_layer=multi)
        self.multi_layer = multi
        self._scale_err_var = bool(scale_err_var)

    @staticmethod
    def _sel_dims(x):            # [b, rx, ant, tx, str, P] -> [tx, str, b, rx, ant, P]
        return x.permute(3, 4, 0, 1, 2, 5)

    @staticmethod
    def _unsel_dims(x):
        return x.permute(2, 3, 4, 0, 1, 5)

    @staticmethod
    def _gather(x, idx):         # x [tx, str, b, rx, ant, P]; idx [tx, str, K]
        i = idx[:, :, None, None, None, :].expand(*x.shape[:-1], idx.shape[-1])
        return torch.gather(x, -1, i)

    def __call__(self, h_hat, err_var):
        err_var = err_var.expand(h_hat.shape)
        ht = self._sel_dims(h_hat)
        hp = self._gather(ht, self._sel)
        lead = hp.shape[:-1]
        hp, frac = self.dct(hp.reshape(*lead, self._n_sym, self._m))
        hp = hp.reshape(*lead, -1)
        h_hat = self._unsel_dims(self._gather(torch.cat([hp, ht], -1), self._back))
        if self._scale_err_var:
            et = self._sel_dims(err_var)
            ep = self._gather(et, self._sel) * frac.reshape(*lead, -1).to(et.dtype)
            err_var = self._unsel_dims(self._gather(torch.cat([ep, et], -1), self._back))
        return self._inner(h_hat, err_var)


class GridDCTInterpolator(BaseChannelInterpolator):
    """domain="grid": linear interpolation, then the block DCT on all tones."""

    def __init__(self, pilot_pattern, num_sub, n_prb, subcarrier_spacing, num_keep=None,
                 max_delay=None, scale_err_var=True, threshold=0.0):
        super().__init__()
        self._lin = LinearInterpolator(pilot_pattern)
        self.dct = BlockDCTLowpass(num_sub, 12 * int(n_prb) if n_prb else num_sub,
                                   num_keep=num_keep, max_delay=max_delay,
                                   spacing_hz=subcarrier_spacing, threshold=threshold)
        self._scale_err_var = bool(scale_err_var)

    def __call__(self, h_hat, err_var):
        h, ev = self._lin(h_hat, err_var)
        h, frac = self.dct(h)
        if self._scale_err_var:
            ev = ev.expand(h.shape) * frac
        return h, ev


class DCTChannelEstimator(PUSCHLSChannelEstimator):
    """LS -> delay centring -> n-PRB DCT denoising (+ smoother) -> un-centring.

    ``interpolator``: the [4b] smoother for domain="pilot" (an interpolator, or
    a callable ``f(pilot_ind) -> interpolator``); None -> linear.
    """

    def __init__(self, resource_grid, dmrs_length, dmrs_additional_position,
                 num_cdm_groups_without_data, n_prb=0, num_keep=None, max_delay=None,
                 domain="pilot", interpolator=None, scale_err_var=True, centre_delay=True,
                 pilot_spacing=None, threshold=None, n_layer_grp=1, xla_safe=True, **kwargs):
        rg = resource_grid
        super().__init__(resource_grid=rg, dmrs_length=dmrs_length,
                         dmrs_additional_position=dmrs_additional_position,
                         num_cdm_groups_without_data=num_cdm_groups_without_data,
                         interpolation_type="lin", **kwargs)
        pilot_ind = self._pilot_ind.cpu().numpy()
        num_sub = rg.num_effective_subcarriers
        scs = rg.subcarrier_spacing
        if domain == "pilot":
            if callable(interpolator) and not isinstance(interpolator, BaseChannelInterpolator):
                interpolator = interpolator(pilot_ind)
            if interpolator is None:
                interpolator = LinearInterpolator(rg.pilot_pattern)
            inner = PilotDCTDenoiser(interpolator, rg.pilot_pattern, pilot_ind, num_sub // 12,
                                     n_prb, scs, num_keep=num_keep, max_delay=max_delay,
                                     scale_err_var=scale_err_var, threshold=threshold,
                                     n_layer_grp=n_layer_grp, dmrs_length=dmrs_length)
        elif domain == "grid":
            inner = GridDCTInterpolator(
                rg.pilot_pattern, num_sub, n_prb, scs, num_keep=num_keep,
                max_delay=max_delay if max_delay is not None or num_keep else 2.5e-6,
                scale_err_var=scale_err_var, threshold=threshold or 0.0)
        else:
            raise ValueError(f"domain {domain!r}")
        self.dct = inner.dct
        self.domain = domain
        self._interpol = inner
        if centre_delay:
            if pilot_spacing is None:
                pilot_spacing = 2 * int(num_cdm_groups_without_data)
            self._interpol = DelayCentredInterpolator(
                inner, pilot_ind=pilot_ind, fft_size=rg.fft_size,
                num_ofdm_symbols=rg.num_ofdm_symbols, num_eff_sub=num_sub,
                pilot_spacing=pilot_spacing, xla_safe=xla_safe, precision=self.precision,
                device=self.device)
        self._interpolation_type = "dct"
