"""Genie data-aided channel estimator with interference cancellation.

Sionna 2.2 port (PyTorch) of rxlab/_tf/genie_da_estimator.py; see that module
for the scheme. NOT DEPLOYABLE: it uses the TRUE transmitted symbols (an upper
bound beside perfect CSI). The caller sets ``x_true`` [B, T, sym, sub] before
each call (:class:`rxlab.receivers.adapters.BaselineAdapter` does).

1. LS at the DMRS; 2. linear (or frequency-Wiener) interpolation;
3-4. ``n_it`` times on non-DMRS symbols: per-RE interference cancellation and
division by X(t), then a masked ``avg_freq x avg_time`` block mean (or a
per-symbol frequency Wiener smoother).
"""

import numpy as np
import torch
from sionna.phy.nr import PUSCHLSChannelEstimator

from .err_var import MeasuredErrVarMixin

_CDT = torch.complex64


class GenieDAChannelEstimator(MeasuredErrVarMixin, PUSCHLSChannelEstimator):
    def __init__(self, resource_grid, dmrs_length, dmrs_additional_position,
                 num_cdm_groups_without_data, init_interp="lin", n_it=1, avg_freq=2,
                 avg_time=2, regularized=False, second_refine="avg", freq_cov_mat=None,
                 **kwargs):
        super().__init__(resource_grid=resource_grid, dmrs_length=dmrs_length,
                         dmrs_additional_position=dmrs_additional_position,
                         num_cdm_groups_without_data=num_cdm_groups_without_data,
                         interpolation_type="lin", **kwargs)
        self._init_err_var_geometry(resource_grid)
        rg = resource_grid
        self._n_it = int(n_it)
        self._avg_f, self._avg_t = int(avg_freq), int(avg_time)
        self._reg = bool(regularized)
        self._init_interp = init_interp
        assert second_refine in ("avg", "wiener_freq")
        self._second = second_refine
        self._num_sym = int(rg.num_ofdm_symbols)
        self._num_sub = int(rg.num_effective_subcarriers)
        m = np.asarray(rg.pilot_pattern.mask.cpu())
        ds = np.where(m[0, 0].sum(axis=-1) > 0)[0]
        keep = np.ones([self._num_sym], np.bool_)
        keep[ds] = False
        self._dmrs_syms = ds
        self.register_buffer("_sym_keep", torch.tensor(keep), persistent=False)
        self.x_true = None
        if init_interp == "wiener" or second_refine == "wiener_freq":
            assert freq_cov_mat is not None, (
                "init_interp='wiener' / second_refine='wiener_freq' need freq_cov_mat")
            R = np.asarray(freq_cov_mat)[:self._num_sub, :self._num_sub]
            R = R / np.mean(np.real(np.diag(R)))
            self.register_buffer("_R", torch.tensor(R, dtype=_CDT), persistent=False)
            self._stride = 2 * int(num_cdm_groups_without_data)
            self.register_buffer("_p_idx", torch.arange(0, self._num_sub, self._stride),
                                 persistent=False)
        elif init_interp != "lin":
            raise ValueError("init_interp must be 'lin' or 'wiener'")

    def _freq_wiener(self, h_full, err_var):
        """Frequency MMSE from the distinct despread samples, per symbol."""
        hp = h_full[..., self._p_idx]
        Rpp = self._R[self._p_idx][:, self._p_idx]
        Rhp = self._R[:, self._p_idx]
        A = Rpp + err_var.mean().to(_CDT) * torch.eye(Rpp.shape[0], dtype=_CDT,
                                                      device=Rpp.device)
        L = torch.linalg.cholesky(A)
        W = torch.cholesky_solve(Rhp.mH, L).mH
        return torch.einsum("sp,...p->...s", W, hp)

    def _freq_wiener_smooth(self, h, sig_eff):
        n = self._R.shape[0]
        A = self._R + sig_eff.to(_CDT) * torch.eye(n, dtype=_CDT, device=h.device)
        W = torch.cholesky_solve(self._R.mH, torch.linalg.cholesky(A)).mH
        h_s = torch.einsum("st,...t->...s", W, h)
        keep = self._sym_keep.reshape(1, 1, 1, 1, 1, self._num_sym, 1)
        return torch.where(keep, h_s, h)

    def _cancel_and_divide(self, h, y_re, x_re):
        h_ = h.squeeze(4)                                     # [B,R,A,T,sym,sub]
        x = x_re.to(h_.dtype)
        tot = torch.einsum("bratfs,btfs->brafs", h_, x)
        xt = x[:, None, None]
        resid = y_re[:, :, :, None] - tot[:, :, :, None] + h_ * xt
        if self._reg:
            s2 = self._last_sig.to(h_.dtype)
            h_new = resid * xt.conj() / (xt.abs().square().to(h_.dtype) + s2)
        else:
            nz = xt != 0
            h_new = torch.where(nz, resid / torch.where(nz, xt, torch.ones_like(xt)),
                                torch.zeros_like(resid))
        sym_ok = self._sym_keep.reshape(1, 1, 1, 1, self._num_sym, 1)
        valid = (xt.abs() > 0) & sym_ok
        h_new = torch.where(valid, h_new, h_)
        return h_new.unsqueeze(4), valid.unsqueeze(4)

    def _block_average(self, h, valid=None):
        nf, nt = self._avg_f, self._avg_t
        sub, sym = self._num_sub, self._num_sym
        if sub % nf or sym % nt:
            return h
        shp = h.shape
        blk = (*shp[:5], sym // nt, nt, sub // nf, nf)
        x = h.reshape(blk)
        plain = x.mean(dim=(-3, -1), keepdim=True)
        if valid is None:
            m = plain
        else:
            w = valid.expand(shp).reshape(blk).to(x.dtype)
            num = (x * w).sum(dim=(-3, -1), keepdim=True)
            den = w.sum(dim=(-3, -1), keepdim=True)
            m = torch.where(den.abs() > 0, num / torch.where(den.abs() > 0, den,
                                                             torch.ones_like(den)), plain)
        return m.expand(blk).reshape(shp)

    def call(self, y, no):
        h_hat, err_var = super().call(y, no)
        self._last_sig = err_var.mean()
        self._last_no = torch.as_tensor(no, dtype=torch.float32).mean()
        if self._init_interp == "wiener":
            h_hat = self._freq_wiener(h_hat, err_var)
        if self.x_true is not None and self._n_it > 0:
            y_re = self._remove_nulled_scs(y)
            x_re = self.x_true
            nt_users = h_hat.shape[3]
            for _ in range(self._n_it):
                h_hat, valid = self._cancel_and_divide(h_hat, y_re, x_re)
                if self._second == "wiener_freq":
                    sig_eff = self._last_no + (nt_users - 1) * self._last_sig
                    h_hat = self._freq_wiener_smooth(h_hat, sig_eff)
                else:
                    h_hat = self._block_average(h_hat, valid)
        return h_hat, self._replace_err_var(err_var)
