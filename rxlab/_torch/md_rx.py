# Mahdi Abdollahpour (mahdi.abdollahpour@unibo.it)
# 2025
#
# Some functions (CGNN, CGNNOFDM, MDNeuralPUSCHReceiver) from 'neural_rx.py'
# modified and used here.
#
# Sionna 2.2 port (PyTorch) of rxlab/_tf/md_rx.py.

"""Model-driven receiver (MDX): iterative LMMSE detection + data-aided channel
refinement with small residual CNNs (CHNN).

Same parameters, registration order and op order as the TF version, so the TF
h5 weights load by position (:meth:`MDNeuralPUSCHReceiver.load_tf_weights`).
Keras tracks a list attribute when it is assigned, not when it is filled, so
the torch modules register their ``ModuleList``/``ParameterList`` at the same
point as the TF list assignment; weights a TF layer creates in ``build()`` are
created in ``__init__`` here (their shapes do not depend on the input).

Differences from TF:

* ``Conv3D`` with a ``(3, 3, 1)`` kernel runs as a 2-D convolution with the
  antenna axis folded into the batch (one call instead of one per antenna;
  the weights are shared across antennas in TF too).
* The ground-truth ``x`` and ``h`` the TF call took are not used: they only fed
  a debug tensor (``x``) or a zero placeholder (``h``). Pass ``None``.
* At inference the "dummy" LMMSE and the LMMSE-init LLRs are not demapped
  (their LLRs only entered the training losses).
* ``tf.debugging.assert_all_finite`` checks are dropped (set
  ``MDX_CHECK_FINITE=1`` to raise on non-finite LMMSE outputs).
"""

import os

import numpy as np
import torch
from sionna.phy.mapping import Demapper
from sionna.phy.nr import LayerDemapper, PUSCHLSChannelEstimator, TBDecoder
from sionna.phy.ofdm import ResourceGridDemapper
from sionna.phy.utils import expand_to_rank, flatten_dims, flatten_last_dims, insert_dims, split_dim
from torch import nn

from .keras_layers import BatchNormalization, Conv3D, LayerNormalization
from .neural_rx import _nearest_pilot_dist

__all__ = ["BDemapper", "LMMSE", "LS", "ResBlock", "CHNN", "CGNN", "CGNNOFDM",
           "MDNeuralPUSCHReceiver", "nearest_pilot_distance"]

_CHECK_FINITE = os.environ.get("MDX_CHECK_FINITE", "0") == "1"


def nearest_pilot_distance(rg, max_num_tx):
    """MDX positional encoding (NRX default), [max_num_tx, F, T, 2]."""
    return _nearest_pilot_dist(rg, max_num_tx)


def _check_finite(name, *ts):
    if _CHECK_FINITE:
        for t in ts:
            if not torch.isfinite(torch.view_as_real(t) if t.is_complex() else t).all():
                raise FloatingPointError(f"{name} contains non-finite values")


def _scalar(v):
    return nn.Parameter(torch.tensor(float(v)))


def _prb_map(p, num_subcarriers, trailing):
    """(12, 14) per-PRB map -> [1, F, 14, 1 x trailing] (TF broadcast+reshape)."""
    num_prbs = num_subcarriers // 12
    p = p.unsqueeze(0).expand(num_prbs, -1, -1).reshape(1, num_subcarriers, p.shape[-1])
    return p.reshape(p.shape + (1,) * trailing)


class BDemapper(nn.Module):
    def __init__(self, num_bits_per_symbol, demapping_type, **kwargs):
        super().__init__()
        self._demapper = Demapper(demapping_type, "qam", int(num_bits_per_symbol),
                                  hard_out=False)

    def forward(self, inputs):
        x, no = inputs           # [B, num_tx, F, T] complex / real
        shape = x.shape
        llrs = self._demapper(flatten_last_dims(x, 2), flatten_last_dims(no, 2))
        return llrs.reshape(*shape, -1)


class LMMSE(nn.Module):
    """Per-RE LMMSE with trainable noise/output multipliers."""

    # Relative ridge before the Cholesky (see the TF code); MDX_CHOL_LOAD=0
    # reproduces the pre-fix numerics.
    _chol_diag_load = float(os.environ.get("MDX_CHOL_LOAD", 1e-4))

    def __init__(self, num_units_agg=((2,), (1,), (1,), (0,), (1,), (1,), (1,), (1,), (1,)),
                 num_mcs=1, name_suffix="", **kwargs):
        super().__init__()
        self._name_suffix = name_suffix
        self._num_mcs = num_mcs
        self._num_units_agg = num_units_agg
        self._gamma = self._theta = None
        if num_units_agg[1][0] == 2:
            self._gamma = nn.Parameter(torch.ones(12, 14))
        elif num_units_agg[1][0] == 1:
            self._gamma = _scalar(1.)
        if num_units_agg[2][0] == 2:
            self._theta = nn.Parameter(torch.ones(12, 14))
        elif num_units_agg[2][0] == 1:
            self._theta = _scalar(1.)
        self._zeta = _scalar(1.)
        self._mcs_mul = nn.ParameterList(
            [_scalar(1.) for _ in range(num_mcs)]
            if num_units_agg[5][0] == 0 and num_mcs > 1 else [])

    def cholesky_inverse(self, m):
        m = (m + m.mH) / 2
        if self._chol_diag_load > 0.0:
            scale = m.diagonal(dim1=-2, dim2=-1).real.abs().mean(-1, keepdim=True)[..., None]
            m = m + (scale * self._chol_diag_load).to(m.dtype) * torch.eye(
                m.shape[-1], dtype=m.dtype, device=m.device)
        L = torch.linalg.cholesky(m)
        eye = torch.eye(L.shape[-1], dtype=L.dtype, device=L.device).expand_as(L)
        return torch.cholesky_solve(eye, L)

    def lmmse(self, y, h, s):
        # y [B, F, T, A]; h [B, F, T, A, Ntx]; s [B, F, T, A, A]
        num_subcarriers = y.shape[1]
        cdt = y.dtype
        if self._num_units_agg[1][0] == 1:
            s = self._gamma.to(cdt) * s
        if self._num_units_agg[1][0] == 2:
            s = _prb_map(self._gamma, num_subcarriers, 2).to(cdt) * s
        e = 1e-5
        s = (torch.relu(s.real) + e).to(cdt)
        g = h @ h.mH + s
        g_inv = self.cholesky_inverse(g)
        g = h.mH @ g_inv
        gy = (g @ y.unsqueeze(-1)).squeeze(-1)
        gh = g @ h
        d = gh.diagonal(dim1=-2, dim2=-1)
        x_hat = torch.where(d != 0, gy / torch.where(d != 0, d, torch.ones_like(d)),
                            torch.zeros_like(gy))
        x_hat = self._zeta.to(cdt) * x_hat
        d = d.real
        no_eff = torch.where(d != 0, 1. / torch.where(d != 0, d, torch.ones_like(d)),
                             torch.zeros_like(d)) - 1.
        if self._num_units_agg[2][0] == 1:
            no_eff = self._theta * no_eff
        if self._num_units_agg[2][0] == 2:
            no_eff = _prb_map(self._theta, num_subcarriers, 1) * no_eff
        no_eff = torch.relu(no_eff) + e
        if self._num_units_agg[8][0] == 0:
            no_eff = d
        _check_finite(f"LMMSE_{self._name_suffix}", x_hat, no_eff)
        return x_hat, no_eff

    def forward(self, inputs, mcs_ue_mask):
        y, h_hat, active_tx_x, s = inputs
        re, im = h_hat.chunk(2, dim=-1)
        h_hat = torch.complex(re, im).permute(0, 2, 3, 4, 1)    # [B, F, T, A, Ntx]
        x_hat, no_eff = self.lmmse(y, h_hat, s)
        x_hat = x_hat.permute(0, 3, 1, 2)                        # [B, Ntx, F, T]
        no_eff = no_eff.permute(0, 3, 1, 2)
        if self._num_mcs > 1 and self._num_units_agg[5][0] == 0:
            acc = torch.zeros_like(no_eff)
            for i in range(self._num_mcs):
                acc = acc + self._mcs_mul[i] * mcs_ue_mask[:, :, i, None, None] * no_eff
            no_eff = acc
        return active_tx_x * x_hat, no_eff


class LS(nn.Module):
    """Data-aided LS: plain (y x*) or with the other users' contribution
    removed (``res=True``)."""

    def __init__(self, num_tx, **kwargs):
        super().__init__()
        self._num_tx = num_tx

    @staticmethod
    def ls_res(y, x, h):
        re, im = h.chunk(2, dim=-1)
        h = torch.complex(re, im).permute(0, 2, 3, 4, 1)        # [B, F, T, A, Ntx]
        x = x.permute(0, 2, 3, 1).unsqueeze(3)                   # [B, F, T, 1, Ntx]
        hxs = h * x
        res_tx = hxs.sum(-1, keepdim=True) - hxs
        h_ls_d = (y.unsqueeze(-1) - res_tx) * x.conj()
        h_ls_d = h_ls_d.permute(0, 4, 1, 2, 3)
        return torch.cat([h_ls_d.real, h_ls_d.imag], dim=-1)

    def forward(self, inputs, res=False):
        y, x, pilot_mask, h = inputs[:4]
        if res:
            return pilot_mask * self.ls_res(y, x, h)
        ls = y.unsqueeze(1) * x.unsqueeze(-1).conj()             # [B, Ntx, F, T, A]
        ls = torch.cat([ls.real, ls.imag], dim=-1)
        return pilot_mask * ls


class ResBlock(nn.Module):
    def __init__(self, num_units, num_rx_ant, name_suffix="", h_k0=6, pe_k0=2, pe_type=0,
                 input_relu=0, input_norm=0, num_skip_connections=1, **kwargs):
        super().__init__()
        self._pe_type = pe_type
        self._num_rx_ant = num_rx_ant
        self._num_units = num_units
        self._input_relu = input_relu
        self._input_norm = input_norm
        self._num_skip_connections = num_skip_connections
        if input_norm:
            self._BN = BatchNormalization(axis=-1)
            self._BN1 = BatchNormalization(axis=-1)
        k_last = num_units
        self._input_vert_h = nn.ModuleList()
        self._input_horz_h = nn.ModuleList()
        self._input_vert_pe = nn.ModuleList()
        self._input_horz_pe = nn.ModuleList()
        self._input_horz_h.append(Conv3D(h_k0, (3, 3, 1), padding="same", groups=h_k0))
        self._input_vert_h.append(Conv3D(k_last, (1, 1, 1), padding="valid"))
        self._input_horz_pe.append(Conv3D(pe_k0, (3, 3, 1), padding="same", groups=pe_k0))
        self._input_vert_pe.append(Conv3D(k_last, (1, 1, 1), padding="valid"))
        self._outpt_vert_h = nn.ModuleList()
        self._outpt_horz_h = nn.ModuleList()
        for _ in range(2 if num_skip_connections == 2 else 1):
            self._outpt_horz_h.append(Conv3D(k_last, (3, 3, 1), padding="same", groups=k_last))
            self._outpt_vert_h.append(Conv3D(2, (1, 1, 1), padding="same"))

    def forward(self, h1, h2, pe):
        # h1, h2 [B', F, T, A, 2]; pe [B', F, T, pe_k0] (pe_type 0/3) or [12, 14, pe_k0]
        if self._input_norm:
            h1 = self._BN(h1)
            h2 = self._BN1(h2)
        if self._input_relu:
            h1 = torch.relu(h1)
            h2 = torch.relu(h2)
        h = torch.cat([h2, h1], dim=-1)
        nb, F, T, A, C = h.shape
        pe = self._input_vert_pe[0](self._input_horz_pe[0](pe))  # [B'|1?, F|12, T, k]
        # the antenna axis (TF: Conv3D depth axis, kernel depth 1) -> batch
        z = h.permute(0, 3, 1, 2, 4).reshape(nb * A, F, T, C)
        z = self._input_vert_h[0](self._input_horz_h[0](z))
        z = z.reshape(nb, A, F, T, self._num_units)
        if self._pe_type in (1, 2):
            z = z.reshape(nb, A, F // 12, 12, T, self._num_units) + pe
            z = z.reshape(nb, A, F, T, self._num_units)
        else:
            z = z + pe.unsqueeze(1)
        z = torch.relu(z).reshape(nb * A, F, T, self._num_units)

        def out(i):
            o = self._outpt_vert_h[i](self._outpt_horz_h[i](z))
            return o.reshape(nb, A, F, T, 2).permute(0, 2, 3, 1, 4)
        h_1 = out(1) if self._num_skip_connections == 2 else []
        return out(0), h_1


_H_K0 = {1: 2, 2: 3, 3: 4, 4: 6, 5: 10, 6: 2, 7: 3, 8: 9}


class CHNN(nn.Module):
    """Channel refinement: preprocessing + residual blocks with skip multipliers."""

    def __init__(self, num_units_state, arch="2D", layer_type="sepconv", num_rx_ant=4,
                 norm="batch_norm", name_suffix="", h_k0=6, pe_k0=2, pe_type=0, d_s=1,
                 num_units_init=(5,), num_units_agg=((2,),), num_mcs=1, **kwargs):
        super().__init__()
        if "res_blocks" not in arch:
            raise NotImplementedError(f"CHNN arch {arch!r}: only res_blocks*")
        self._num_mcs = num_mcs
        self._h_k0 = h_k0 = _H_K0.get(d_s, h_k0)
        self._arch = arch
        self._norm = norm
        self._num_rx_ant = num_rx_ant
        self._pe_k0 = pe_k0
        self._input_type = d_s
        self._pe_type = pe_type
        self._num_units = num_units_state
        self._num_units_init = num_units_init
        self._num_units_agg = num_units_agg
        self._num_res_blocks = len(num_units_init)
        self._num_skip_connections = 2 if "2" in arch else 1

        # weights the TF layer creates in build(), in its order
        nua = num_units_agg
        self._gamma_real_sclr = self._gamma_imag_sclr = None
        self._gamma_real = self._gamma_imag = self._gamma_tilde = None
        if nua[0][0] == 0:
            self._gamma_real_sclr = _scalar(1e-4)
            self._gamma_imag_sclr = _scalar(1e-4)
        if nua[0][0] == 1:
            self._gamma_real = nn.Parameter(torch.full((12, 14), 1e-4))
        if "res_blocks2" in arch and nua[3][0] > 0:
            self._gamma_tilde = nn.Parameter(torch.full((12, 14), 1e-4))
        if nua[0][0] == 2:
            self._gamma_real = nn.Parameter(torch.full((12, 14), 1e-4))
            self._gamma_imag = nn.Parameter(torch.full((12, 14), 1e-4))
        self._gamma_list = nn.ParameterList(
            [nn.Parameter(torch.full((12, 14), 1e-4)) for _ in range(self._num_res_blocks)]
            if nua[0][0] == 3 else [])
        self._mcs_mul = nn.ParameterList(
            [_scalar(1.) for _ in range(num_mcs)] if nua[9][0] == 0 and num_mcs > 1 else [])

        self._norm_layer = nn.ModuleList()
        if norm is not None:
            layer = {"batch_norm": BatchNormalization, "layer_norm": LayerNormalization}[norm]
            for _ in range(3):
                self._norm_layer.append(layer(axis=-1))
        self._res_blocks = nn.ModuleList()
        for i in range(self._num_res_blocks):
            first = i == 0
            nsc = self._num_skip_connections if i < self._num_res_blocks - 1 else 1
            self._res_blocks.append(ResBlock(
                num_units_init[i], num_rx_ant, name_suffix=f"_{i}", h_k0=h_k0, pe_k0=pe_k0,
                pe_type=pe_type, input_relu=not first, input_norm=not first,
                num_skip_connections=nsc))

    def _skip_gammas(self, i):
        m = self._num_units_agg[0][0]
        if m == 0:
            return self._gamma_real_sclr, self._gamma_real_sclr
        if m == 1:
            g = self._gamma_real
            return g, g
        if m == 2:
            return self._gamma_real, self._gamma_imag
        if m == 3:
            g = self._gamma_list[i]
            return g, g
        raise ValueError(f"num_units_agg[0] = {m}")

    def resNN(self, h_hat, hdres, pe, batch_size, num_tx, mcs_ue_mask):
        nb, F, T, A, _ = h_hat.shape
        last = len(self._res_blocks) - 1
        for i, block in enumerate(self._res_blocks):
            h_hat_new, hdres_new = block(h_hat, hdres, pe)
            gr, gi = self._skip_gammas(i)
            if gr.dim() == 2:
                gr = gr[None, None, :, :, None, None]
                gi = gi[None, None, :, :, None, None]
            hn = h_hat_new.reshape(nb, F // 12, 12, T, A, 2)
            hn = torch.cat([hn[..., :1] * gr, hn[..., 1:] * gi], dim=-1)
            h_hat_new = hn.reshape(nb, F, T, A, 2)
            if self._num_units_agg[9][0] == 0 and self._num_mcs > 1:
                hn = split_dim(h_hat_new, [batch_size, num_tx], 0)
                acc = torch.zeros_like(hn)
                for j in range(self._num_mcs):
                    acc = acc + self._mcs_mul[j] * mcs_ue_mask[:, :, j, None, None, None, None] * hn
                h_hat_new = flatten_dims(acc, 2, 0)
            h_hat = h_hat + h_hat_new
            if self._num_skip_connections == 2:
                if i == last and self._num_units_agg[3][0] > 0:
                    g = self._gamma_tilde[None, None, :, :, None, None]
                    hdres_new = (hdres_new.reshape(nb, F // 12, 12, T, A, 2) * g
                                 ).reshape(nb, F, T, A, 2)
                if i < last:
                    hdres = hdres + hdres_new
        if self._num_skip_connections == 1:
            hdres = h_hat
        return h_hat, hdres

    def preprocess(self, h1, h2, h3):
        def c2stack(h):
            re, im = h.chunk(2, dim=-1)
            return torch.stack([re, im], dim=-1)
        h1, h2, h3 = c2stack(h1), c2stack(h2), c2stack(h3)
        if self._norm is not None:
            h1 = self._norm_layer[0](h1)
            h2 = self._norm_layer[1](h2)
            h3 = self._norm_layer[2](h3)
        return torch.cat([h2, h1], dim=-1)

    def forward(self, inputs, mcs_ue_mask=None):
        h_hat, h2, h3, pe, active_tx_h = inputs
        batch_size, num_tx = h_hat.shape[0], h_hat.shape[1]
        h1 = flatten_dims(h_hat * active_tx_h, 2, 0)
        h2 = flatten_dims(h2 * active_tx_h, 2, 0)
        h3 = flatten_dims(h3 * active_tx_h, 2, 0)
        if self._pe_type in (0, 3):
            pe = flatten_dims(pe.unsqueeze(0).expand(batch_size, *pe.shape), 2, 0)
        hp = self.preprocess(h1, h2, h3)
        h_hat, h_tilde = self.resNN(hp[..., 2:4], hp[..., 0:2], pe, batch_size, num_tx,
                                    mcs_ue_mask)

        def back(h):
            h = torch.cat([h[..., 0], h[..., 1]], dim=-1)
            return split_dim(h, [batch_size, num_tx], 0)
        return back(h_hat), back(h_tilde)


class CGNN(nn.Module):
    """Joint channel estimation and detection iterations (LS -> CHNN -> LMMSE)."""

    def __init__(self, num_bits_per_symbol, num_rx_ant, num_it, arch, d_s, num_units_init,
                 num_units_agg, num_units_state, num_units_readout, layer_type_dense,
                 layer_type_conv, layer_type_readout, pilot_mask, constellation,
                 demapping_type, max_num_tx, training=False, apply_multiloss=False,
                 var_mcs_masking=False, pe_d=2, pe_type=False, **kwargs):
        super().__init__()
        self._training = training
        self._apply_multiloss = apply_multiloss
        self._var_mcs_masking = var_mcs_masking
        self.register_buffer("_pilot_mask", pilot_mask, persistent=False)
        self._num_units_agg = num_units_agg
        self._pe_type = pe_type
        self._num_mcs = len(num_bits_per_symbol)
        # registration order = TF attribute order (_chnn list first)
        self._chnn = nn.ModuleList()
        self._lmmse0 = LMMSE(name_suffix="dummy")
        if num_units_agg[4][0] > 0:
            self._lmmse_init = LMMSE(num_mcs=self._num_mcs, name_suffix="init")
        else:
            self._lmmse_init = LMMSE(num_mcs=self._num_mcs, num_units_agg=num_units_agg,
                                     name_suffix="init")
        self._lmmse = nn.ModuleList()
        for i in range(num_it):
            self._lmmse.append(LMMSE(num_mcs=self._num_mcs, num_units_agg=num_units_agg,
                                     name_suffix=f"{i}"))
            self._chnn.append(CHNN(num_units_state[i], arch=arch, num_rx_ant=num_rx_ant,
                                   name_suffix=f"{i}", pe_k0=pe_d, d_s=d_s,
                                   num_units_init=num_units_init, num_units_agg=num_units_agg,
                                   pe_type=pe_type, num_mcs=self._num_mcs))
        self._bdemapper = nn.ModuleList(
            [BDemapper(nb, demapping_type) for nb in num_bits_per_symbol])
        self._ls = LS(num_tx=max_num_tx)
        self._num_it = num_it
        self._num_mcss_supported = len(num_bits_per_symbol)
        self._num_bits_per_symbol = num_bits_per_symbol

    @property
    def apply_multiloss(self):
        return self._apply_multiloss

    @apply_multiloss.setter
    def apply_multiloss(self, val):
        assert isinstance(val, bool), "apply_multiloss must be bool."
        self._apply_multiloss = val

    @property
    def num_it(self):
        return self._num_it

    @num_it.setter
    def num_it(self, val):
        assert 1 <= val <= len(self._chnn), "Invalid number of iterations"
        self._num_it = val

    def _demap_all(self, x_hat, no_eff):
        return [self._bdemapper[i]([x_hat, no_eff]) for i in range(self._num_mcss_supported)]

    def forward(self, inputs):
        y, pe, h_hat, active_tx, mcs_ue_mask, no, err_var = inputs
        active_tx_h = expand_to_rank(active_tx, h_hat.dim(), axis=-1)
        h_ls = h_hat
        pilot_mask = self._pilot_mask
        active_tx_x = expand_to_rank(active_tx, 4, axis=-1).to(torch.complex64)
        re, im = y.chunk(2, dim=-1)
        y = torch.complex(re, im)                                 # [B, F, T, A]
        batch_size, num_rx_ant = y.shape[0], y.shape[-1]

        err_var_ = torch.diag_embed(err_var.squeeze(1)).to(y.dtype)
        no_ = expand_to_rank(no, 2, -1).expand(batch_size, num_rx_ant)
        no_ = torch.diag_embed(insert_dims(no_, 2, 1)).to(y.dtype)
        s = no_ + err_var_

        llrs, h_hats, h_tildes, x_hats = [], [], [], []
        maxlog_debug = self._num_units_agg[8][0] == 1 and self._training
        if maxlog_debug:
            x_dbg, no_dbg = self._lmmse0([y, h_ls, active_tx_x, s], mcs_ue_mask)
            llrs.append(self._demap_all(x_dbg, no_dbg))
            h_hats.append(h_ls)
            h_tildes.append(h_ls)
            x_hats.append(x_dbg)
        x_hat, no_eff = self._lmmse_init([y, h_hat, active_tx_x, s], mcs_ue_mask)
        if maxlog_debug:
            llrs.append(self._demap_all(x_hat, no_eff))

        for i in range(self._num_it):
            h_d_res = self._ls([y, x_hat, pilot_mask, h_hat], res=True)
            h_d = self._ls([y, x_hat, pilot_mask, h_hat], res=False)
            h_hat, h_tilde = self._chnn[i]([h_hat, h_d_res, h_d, pe, active_tx_h],
                                           mcs_ue_mask=mcs_ue_mask)
            x_hat, no_eff = self._lmmse[i]([y, h_hat, active_tx_x, s], mcs_ue_mask)
            if self._training or i == self._num_it - 1:
                h_hats.append(h_hat)
                h_tildes.append(h_tilde)
                x_hats.append(x_hat)
                llrs.append(self._demap_all(x_hat, no_eff))
        return llrs, h_hats, x_hats, no_eff, h_tildes


class CGNNOFDM(nn.Module):
    def __init__(self, sys_parameters, max_num_tx, training, num_it=5, d_s=1,
                 num_units_init=(64,), num_units_agg=((64,),), num_units_state=((64,),),
                 num_units_readout=(64,), layer_demappers=None, layer_type_dense="dense",
                 layer_type_conv="sepconv", layer_type_readout="dense",
                 nrx_dtype=torch.float32, **kwargs):
        super().__init__()
        sp = sys_parameters
        self._num_units_agg = num_units_agg
        self._training = training
        self._max_num_tx = max_num_tx
        self._layer_demappers = layer_demappers
        self._sys_parameters = sp
        self._nrx_dtype = nrx_dtype
        self._num_it = num_it
        self._num_mcss_supported = len(sp.mcs_index)
        self._rg = sp.transmitters[0].resource_grid
        self._num_bits_per_symbol = [sp.pusch_configs[i][0].tb.num_bits_per_symbol
                                     for i in range(self._num_mcss_supported)]
        self._rg_demapper = ResourceGridDemapper(self._rg, sp.sm)
        self._num_data_symbols = int(self._rg.pilot_pattern.num_data_symbols)
        self.register_buffer("_nearest_pilot_dist", nearest_pilot_distance(self._rg, max_num_tx),
                             persistent=False)
        if sp.pe_type in (1, 2, 3):
            self.register_buffer("_PE", torch.as_tensor(sp.PE, dtype=torch.float32),
                                 persistent=False)
        self.register_buffer("_rg_type", self._rg.build_type_grid().unsqueeze(0),
                             persistent=False)
        # [1, num_tx, F, T, 1], 0 at pilots
        mask = 1 - self._rg.pilot_pattern.mask[:, 0].to(torch.float32)
        pilot_mask = mask.permute(0, 2, 1)[None, ..., None]
        if num_units_agg[8][0] == -1:
            layer_type_readout = "sepconv"
        self._cgnn = CGNN(self._num_bits_per_symbol, sp.num_rx_antennas, num_it, sp.arch, d_s,
                          num_units_init, num_units_agg, num_units_state, num_units_readout,
                          pilot_mask=pilot_mask, constellation=None,
                          demapping_type=sp.demapping_type, max_num_tx=sp.max_num_tx,
                          training=training, layer_type_dense=layer_type_dense,
                          layer_type_conv=layer_type_conv,
                          layer_type_readout=layer_type_readout, var_mcs_masking=None,
                          pe_d=sp.pe_d, pe_type=sp.pe_type)

    @property
    def num_it(self):
        return self._cgnn.num_it

    @num_it.setter
    def num_it(self, val):
        self._cgnn.num_it = val

    def _pe(self, num_tx, num_prbs):
        pt = self._sys_parameters.pe_type
        if pt == 0:
            return self._nearest_pilot_dist[:num_tx]
        if pt in (1, 2):
            return self._PE
        if pt == 3:
            pe = self._PE[None, None].expand(num_tx, num_prbs, 12, 14, 2)
            pe = pe.reshape(num_tx, num_prbs * 12, 14, 2)
            return torch.cat([pe, self._nearest_pilot_dist[:num_tx]], dim=-1)
        raise ValueError(f"pe_type {pt}")

    def forward(self, inputs, mcs_arr_eval, mcs_ue_mask_eval=None, no=None):
        if self._training:
            y, h_hat_init, active_tx, bits, h, mcs_ue_mask, no, err_var = inputs
        else:
            y, h_hat_init, active_tx, no, err_var = inputs
            if mcs_ue_mask_eval is None:
                mcs_ue_mask = torch.nn.functional.one_hot(
                    torch.tensor(mcs_arr_eval[0], device=y.device),
                    self._num_mcss_supported).to(torch.float32)
            else:
                mcs_ue_mask = mcs_ue_mask_eval
            mcs_ue_mask = expand_to_rank(mcs_ue_mask, 3, axis=0)
        batch_size = y.shape[0]
        num_tx = active_tx.shape[1]
        num_prbs = y.shape[4] // 12
        if self._sys_parameters.mask_pilots:
            y = torch.where(self._rg_type.expand(y.shape) == 1, torch.zeros_like(y), y)
        y = y[:, 0].permute(0, 3, 2, 1)
        y = torch.cat([y.real, y.imag], dim=-1).to(self._nrx_dtype)
        pe = self._pe(num_tx, num_prbs).to(self._nrx_dtype)
        if h_hat_init is not None:
            h_hat_init = h_hat_init.to(self._nrx_dtype)
        active_tx = active_tx.to(self._nrx_dtype)

        llrs_all, h_hats_, x_hats_, _, h_tildes_ = self._cgnn(
            [y, pe, h_hat_init, active_tx, mcs_ue_mask, no, err_var])

        llrs = []
        for llrs_ in llrs_all:
            out = []
            for idx in mcs_arr_eval:
                l = llrs_[idx].to(torch.float32).permute(0, 1, 3, 2, 4).unsqueeze(1)
                l = self._rg_demapper(l)[:, :num_tx]
                l = l.reshape(batch_size, self._max_num_tx, 1,
                              self._num_data_symbols * self._num_bits_per_symbol[idx])
                if self._layer_demappers is None:
                    l = l.squeeze(-2)
                else:
                    l = self._layer_demappers[idx](l)
                out.append(l)
            llrs.append(out)
        h_hats = [t.to(torch.float32) for t in h_hats_]
        h_tildes = [t.to(torch.float32) for t in h_tildes_]
        if not self._training:
            return llrs[-1][0], h_hats[-1]
        return self._losses(llrs, h_hats, h_tildes, bits, h, mcs_ue_mask, active_tx, no,
                            list(mcs_arr_eval), batch_size, num_tx)

    def _losses(self, llrs, h_hats, h_tildes, bits, h, mcs_ue_mask, active_tx, no, indices,
                batch_size, num_tx):
        """The TF training losses: (loss_data, loss_chest, l0_rel, l1,
        loss_tilde, l1t)."""
        nua = self._num_units_agg
        dev = active_tx.device
        zero = torch.zeros((), device=dev)
        mcs_mul = torch.tensor([10., 1., 1 / 5], device=dev)
        exclude_n = 1 if nua[8][0] >= 1 else 0
        n_it = self._sys_parameters.num_nrx_iter
        bce = torch.nn.functional.binary_cross_entropy_with_logits

        def snr_weight():
            snr = torch.log2(1 + 1 / no)
            return snr

        loss_data = zero
        l0 = [zero] * (n_it + 2)
        l0_rel = [zero] * (n_it + 2)
        ref = zero
        for i, llrs_ in enumerate(llrs, start=1):
            for k in range(len(indices)):
                # Keras BCE(reduction=NONE): mean over the last axis
                ld = bce(llrs_[k], bits[k].to(llrs_[k].dtype), reduction="none").mean(-1)
                ld = ld * expand_to_rank(mcs_ue_mask[:, :, indices[k]], ld.dim(), axis=-1)
                ld = ld * expand_to_rank(active_tx, ld.dim(), axis=-1)
                l0_ = ld
                if nua[6][0] == 1:
                    w = expand_to_rank(snr_weight(), 2, -1).expand(batch_size, num_tx)
                    ld = ld * torch.log2(1 + w)
                if nua[7][0] == 1 and len(indices) > 1:
                    ld = mcs_mul[i - 1] * ld
                l0_ = l0_.mean()
                ld = ld.mean()
                if i == 1:
                    ref = l0_
                if i > exclude_n:
                    loss_data = loss_data + ld
                l0[i - 1] = l0_
                l0_rel[i - 1] = l0_ - ref

        loss_chest = zero
        loss_tilde = zero
        l1 = [zero] * (n_it + 1)
        l1t = [zero] * (n_it + 1)
        if h is not None:
            def mse(a, b):
                return (a - b).square().mean(-1)
            snr_w = None
            if nua[6][0] == 1:
                snr_w = expand_to_rank(snr_weight(), 4, -1).expand(*h.shape[:4])
                snr_w = torch.log2(1 + snr_w)
            for i, (h_hat_, h_tilde_) in enumerate(zip(h_hats, h_tildes), start=1):
                if i > exclude_n:
                    lc = mse(h, h_hat_)
                    if snr_w is not None:
                        lc = lc * snr_w
                    if nua[7][0] == 1 and len(indices) > 1:
                        acc = 0.
                        for j in range(min(3, len(indices))):
                            acc = acc + mcs_mul[j] * mcs_ue_mask[:, :, j, None, None] * lc
                        lc = acc
                    loss_chest = loss_chest + lc
                    lt = mse(h, h_tilde_)
                    if snr_w is not None:
                        lt = lt * snr_w
                    loss_tilde = loss_tilde + lt
                l1[i - 1] = mse(h, h_hat_)
                l1t[i - 1] = mse(h, h_tilde_)
        act = expand_to_rank(active_tx, 4, axis=-1)
        loss_chest = (loss_chest * act).mean()
        loss_tilde = (loss_tilde * act).mean()
        l1 = [(t * act).mean() for t in l1]
        l1t = [(t * act).mean() for t in l1t]
        return loss_data, loss_chest, l0_rel, l1, loss_tilde, l1t


class MDNeuralPUSCHReceiver(nn.Module):
    """MDX for 5G NR PUSCH.

    Inference input ``(y, active_tx, no, mcs_ue_mask, x, h, batch_size)`` as in
    TF (``x``, ``h`` and ``batch_size`` are ignored); returns
    ``(b_hat, h_hat_refined, h_hat_init, tb_crc_status)``.
    Training input ``(y, active_tx, b, h, mcs_ue_mask, x, no, batch_size)``.
    """

    def __init__(self, sys_parameters, training=False, **kwargs):
        super().__init__()
        sp = sys_parameters
        self._sys_parameters = sp
        self._training = training
        self._num_mcss_supported = len(sp.mcs_index)
        self._tb_encoders = [sp.transmitters[i]._tb_encoder
                             for i in range(self._num_mcss_supported)]
        self._tb_decoders = nn.ModuleList(
            [TBDecoder(enc, num_bp_iter=sp.num_bp_iter, cn_update=sp.cn_type)
             for enc in self._tb_encoders])
        precoder = getattr(sp.transmitters[0], "_precoder", None)
        w = precoder._w if precoder is not None else torch.ones(
            [sp.max_num_tx, sp.num_antenna_ports, 1], dtype=torch.complex64)
        self.register_buffer("_precoding_mat", torch.as_tensor(w), persistent=False)

        rg = sp.transmitters[0].resource_grid
        pc = sp.pusch_configs[0][0]
        ic = sp.initial_chest
        if ic in ("multistage", "multistage_ft"):
            from .multistage_estimator import (MultiStageChannelEstimator, centre_freq_cov,
                                               multistage_settings)
            num_prb = rg.num_effective_subcarriers // 12
            order, win = multistage_settings(sp, num_prb)
            cov_f = sp.freq_cov_mat
            if getattr(sp, "multistage_centre_cov", False):
                cov_f = centre_freq_cov(cov_f)
            print("MDX initial estimate: MultiStage order " + order + ", "
                  + (f"windows {win[0]} PRB in / {win[1]} out" if win is not None
                     else "full band")
                  + f" over {num_prb} PRB" + ("" if "t" in order else ", linear in time"))
            self._ls_est = MultiStageChannelEstimator(
                resource_grid=rg, dmrs_length=pc.dmrs.length,
                dmrs_additional_position=pc.dmrs.additional_position,
                num_cdm_groups_without_data=pc.dmrs.num_cdm_groups_without_data,
                freq_window=win, window_cov=(sp.time_cov_mat, cov_f, sp.space_cov_mat),
                order=order)
        elif ic in ("ls", "lslin"):
            self._ls_est = PUSCHLSChannelEstimator(
                resource_grid=rg, dmrs_length=pc.dmrs.length,
                dmrs_additional_position=pc.dmrs.additional_position,
                num_cdm_groups_without_data=pc.dmrs.num_cdm_groups_without_data,
                interpolation_type="nn" if ic == "ls" else "lin")
        elif ic is not None:
            raise ValueError(f"unknown initial_chest {ic!r}")

        self._layer_demappers = nn.ModuleList(
            [LayerDemapper(sp.transmitters[i]._layer_mapper,
                           sp.transmitters[i]._num_bits_per_symbol)
             for i in range(self._num_mcss_supported)])
        self._neural_rx = CGNNOFDM(
            sp, max_num_tx=sp.max_num_tx, training=training, num_it=sp.num_nrx_iter,
            d_s=sp.d_s, num_units_init=sp.num_units_init, num_units_agg=sp.num_units_agg,
            num_units_state=sp.num_units_state, num_units_readout=sp.num_units_readout,
            layer_demappers=self._layer_demappers, layer_type_dense=sp.layer_type_dense,
            layer_type_conv=sp.layer_type_conv, layer_type_readout=sp.layer_type_readout,
            nrx_dtype=sp.nrx_dtype)

    def estimate_channel(self, y, num_tx, no):
        """(h_hat [B, num_tx, F, T, 2A], err_var [B, num_rx, F, T, A])."""
        if self._sys_parameters.initial_chest is None:
            raise ValueError("MDX needs an initial channel estimate (err_var)")
        if self._sys_parameters.mask_pilots:
            raise ValueError("Cannot use initial channel estimator if pilots are masked.")
        h_hat, err_var = self._ls_est(y, no)
        ev = err_var.expand(h_hat.shape).permute(0, 1, 5, 6, 2, 3, 4)
        err_var = flatten_last_dims(ev, 2).sum(-1).permute(0, 1, 3, 2, 4)
        h_hat = h_hat[:, 0, :, :num_tx, 0].permute(0, 2, 4, 3, 1)
        return torch.cat([h_hat.real, h_hat.imag], dim=-1), err_var

    def preprocess_channel_ground_truth(self, h):
        h = h.squeeze(1).permute(0, 2, 5, 4, 1, 3)
        w = insert_dims(self._precoding_mat.unsqueeze(0), 2, 2)
        h = (h @ w).squeeze(-1)
        return torch.cat([h.real, h.imag], dim=-1)

    def forward(self, inputs, mcs_arr_eval=(0,), mcs_ue_mask_eval=None, h_ls=None):
        mcs_arr_eval = list(mcs_arr_eval)
        if self._training:
            y, active_tx, b, h, mcs_ue_mask, _x, no, _bs = inputs
            if len(mcs_arr_eval) == 1 and not isinstance(b, (list, tuple)):
                b = [b]
            bits = [self._sys_parameters.transmitters[m]._tb_encoder(b[i])
                    for i, m in enumerate(mcs_arr_eval)]
            h_hat, err_var = self.estimate_channel(y, active_tx.shape[1], no)
            if h_ls is not None:
                h_hat = h_ls
            if h is not None:
                h = self.preprocess_channel_ground_truth(h)
            return self._neural_rx((y, h_hat, active_tx, bits, h, mcs_ue_mask, no, err_var),
                                   mcs_arr_eval)
        y, active_tx, no = inputs[:3]
        h_hat, err_var = self.estimate_channel(y, active_tx.shape[1], no)
        if h_ls is not None:
            h_hat = h_ls
        llr, h_hat_refined = self._neural_rx((y, h_hat, active_tx, no, err_var),
                                             [mcs_arr_eval[0]],
                                             mcs_ue_mask_eval=mcs_ue_mask_eval, no=no)
        b_hat, tb_crc_status = self._tb_decoders[mcs_arr_eval[0]](llr)
        return b_hat, h_hat_refined, h_hat, tb_crc_status

    def load_tf_weights(self, path):
        """TF weights of the E2E model (h5 ``md_neural_pusch_receiver`` layer, or
        a pickled ``get_weights()`` list). Only the CGNN has weights."""
        from rxlab.weights.tf_convert import load_tf_weights_into
        p = str(path)
        return load_tf_weights_into(self._neural_rx._cgnn, p,
                                    h5_layer="md_neural_pusch_receiver"
                                    if p.endswith(".h5") else None)
