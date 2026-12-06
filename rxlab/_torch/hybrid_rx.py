# Dual-head, single-iteration hybrid receiver for the MDX project.
#
# Sionna 2.2 port (PyTorch) of rxlab/_tf/hybrid_rx.py; see that module for the
# design (tables/step09-receiver-redesign.md of research-neural-rx):
#
#   y, N0, DMRS -> [P0] LS -> H_ls
#               -> [P1] matched filter z = H_ls^H y, Gram G = H_ls^H H_ls
#   StateInit(z, G, H_ls, P_u, N0) -> S0 -> Psi -> CGNNit x 1
#     -> ReadoutChEst (H_nn), ReadoutNoiseVar (sigma2_eff), ReadoutLLRs (llr_nn)
#   path A: llr_nn -> LDPC
#   path B: H_nn -> classical LMMSE -> demap -> LDPC
#
# Weight order: HybridCGNN registers CGNN's layers first, then _psi and
# _readout_noise_var, as the TF subclass does, so TF weights load by position.

import torch
from sionna.phy.ofdm import LinearDetector
from sionna.phy.utils import expand_to_rank
from torch import nn

from .keras_layers import Dense
from .neural_rx import CGNN, CGNNOFDM, NeuralPUSCHReceiver


def real_to_complex(x):
    """[..., 2n] real -> [..., n] complex (real half first, as in neural_rx)."""
    n = x.shape[-1] // 2
    return torch.complex(x[..., :n], x[..., n:])


def complex_to_real(x):
    """[..., n] complex -> [..., 2n] real."""
    return torch.cat([x.real, x.imag], dim=-1)


def matched_filter_features(y, h_hat):
    r"""z = H^H y and the user's Gram row G_u = h_u^H H (step09 section 3.1).

    y [b, S, T, 2B], h_hat [b, U, S, T, 2B] (float) ->
    z [b, U, S, T, 2], g [b, U, S, T, 2U]."""
    y_c = real_to_complex(y)                                   # [b, S, T, B]
    h_c = real_to_complex(h_hat)                               # [b, U, S, T, B]
    z_c = (h_c.conj() * y_c.unsqueeze(1)).sum(-1)              # [b, U, S, T]
    z = complex_to_real(z_c.unsqueeze(-1))
    g_c = torch.einsum("buscr,bvscr->buscv", h_c.conj(), h_c)
    return z, complex_to_real(g_c)


def gram_diagonal(g):
    """Own gain G_uu: [b, U, S, T, 2U] -> [b, U, S, T] real."""
    g_c = real_to_complex(g).permute(0, 2, 3, 1, 4)            # [b, S, T, U, U]
    d = g_c.diagonal(dim1=-2, dim2=-1).real                    # [b, S, T, U]
    return d.permute(0, 3, 1, 2)


class ChannelNormScaling(nn.Module):
    r"""Learnable scaling :math:`\Psi` (step09 section 3.2):
    ``s * (1 + psi(G_uu, log G_uu, N0))``. Identity at init."""

    def __init__(self, d_s, num_units=(32,), **kwargs):
        super().__init__()
        self._hidden = nn.ModuleList([Dense(n, activation="relu") for n in num_units])
        self._out = Dense(d_s, kernel_initializer="zeros")

    def forward(self, inputs):
        s, g, no = inputs
        g_uu = gram_diagonal(g)
        feat = torch.stack([g_uu, g_uu.clamp_min(1e-9).log()], dim=-1)
        no_b = expand_to_rank(no, feat.dim(), axis=1).expand(*feat.shape[:-1], 1)
        z = torch.cat([feat, no_b.to(feat.dtype)], dim=-1)
        for layer in self._hidden:
            z = layer(z)
        return s * (1.0 + self._out(z))


class ReadoutNoiseVar(nn.Module):
    """Read-out head for the effective post-equalisation noise variance
    (softplus keeps it positive)."""

    def __init__(self, num_units, **kwargs):
        super().__init__()
        self._hidden = nn.ModuleList([Dense(n, activation="relu") for n in num_units])
        self._out = Dense(1)

    def forward(self, s):
        z = s
        for layer in self._hidden:
            z = layer(z)
        return nn.functional.softplus(self._out(z))


class HybridCGNN(CGNN):
    """CGNN with matched-filter preprocessing, Psi and a noise-variance head.
    Same call contract as :class:`CGNN`; the predicted noise variance is kept
    in ``last_noise_var``."""

    def __init__(self, *args, psi_num_units=(32,), use_psi=True, use_noise_var_readout=True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        d_s, num_units_readout = args[3], args[7]
        self._use_psi = use_psi
        self._psi = ChannelNormScaling(d_s, psi_num_units) if use_psi else None
        self._use_noise_var_readout = use_noise_var_readout
        if use_noise_var_readout:
            self._readout_noise_var = ReadoutNoiseVar(list(num_units_readout))
        self.last_noise_var = None

    def forward(self, inputs):
        y, pe, h_hat, active_tx, mcs_ue_mask = inputs
        norm_scaling = y.square().mean(dim=(1, 2, 3), keepdim=True)
        norm_scaling = torch.where(norm_scaling > 0, torch.rsqrt(norm_scaling),
                                   torch.zeros_like(norm_scaling))
        y = y * norm_scaling
        if h_hat is not None:
            h_hat = h_hat * norm_scaling.unsqueeze(1)
            z_mf, g_mf = matched_filter_features(y, h_hat)
            h_feat = torch.cat([z_mf, g_mf, h_hat], dim=-1)
        else:
            z_mf = g_mf = h_feat = None
        no_map = norm_scaling.clamp_min(1e-9).log()                   # [b, 1, 1, 1]
        y_shared = no_map.expand(*y.shape[:3], 1) if h_feat is not None else y

        if self._var_mcs_masking:
            s = self._s_init[0]((y_shared, pe, h_feat))
        else:
            s = self._s_init[0]((y_shared, pe, h_feat)) * expand_to_rank(
                mcs_ue_mask[:, :, 0], 5, axis=-1)
            for idx in range(1, self._num_mcss_supported):
                s = s + self._s_init[idx]((y_shared, pe, h_feat)) * expand_to_rank(
                    mcs_ue_mask[:, :, idx], 5, axis=-1)

        llrs, h_hats = [], []
        for i in range(self._num_it):
            if self._use_psi and g_mf is not None:
                s = self._psi((s, g_mf, no_map))
            s = self._iterations[i]([s, pe, active_tx])
            if (self._training and self._apply_multiloss) or i == self._num_it - 1:
                llrs_ = []
                for idx in range(self._num_mcss_supported):
                    if self._var_mcs_masking:
                        llrs__ = self._readout_llrs[0](s)[..., :self._num_bits_per_symbol[idx]]
                    else:
                        llrs__ = self._readout_llrs[idx](s)
                    llrs_.append(llrs__)
                llrs.append(llrs_)
                h_hats.append(self._readout_chest(s))
        if self._use_noise_var_readout:
            self.last_noise_var = self._readout_noise_var(s)
        return llrs, h_hats


class HybridCGNNOFDM(CGNNOFDM):
    """:class:`CGNNOFDM` with the hybrid CGNN swapped in."""

    def __init__(self, sys_parameters, max_num_tx, training, num_it=5, d_s=32,
                 num_units_init=(64,), num_units_agg=((64,),), num_units_state=((64,),),
                 num_units_readout=(64,), layer_demappers=None, layer_type_dense="dense",
                 layer_type_conv="sepconv", layer_type_readout="dense",
                 nrx_dtype=torch.float32, use_psi=True, use_noise_var_readout=True, **kwargs):
        super().__init__(sys_parameters, max_num_tx, training, num_it=num_it, d_s=d_s,
                         num_units_init=num_units_init, num_units_agg=num_units_agg,
                         num_units_state=num_units_state, num_units_readout=num_units_readout,
                         layer_demappers=layer_demappers, layer_type_dense=layer_type_dense,
                         layer_type_conv=layer_type_conv, layer_type_readout=layer_type_readout,
                         nrx_dtype=nrx_dtype, **kwargs)
        c = self._cgnn
        self._cgnn = HybridCGNN(
            c._num_bits_per_symbol, sys_parameters.num_rx_antennas, num_it, d_s,
            num_units_init, num_units_agg, num_units_state, num_units_readout,
            layer_type_dense, layer_type_conv, layer_type_readout, training=training,
            apply_multiloss=c._apply_multiloss, var_mcs_masking=c._var_mcs_masking,
            psi_num_units=(32,), use_psi=use_psi,
            use_noise_var_readout=use_noise_var_readout)

    @property
    def last_noise_var(self):
        return self._cgnn.last_noise_var


class HybridPUSCHReceiver(NeuralPUSCHReceiver):
    r"""Hybrid receiver with two inference paths sharing one set of weights:
    ``hybrid_path="a"`` decodes the neural LLRs (NRX); ``"b"`` feeds the
    refined channel estimate to a classical LMMSE detector."""

    def __init__(self, sys_parameters, training=False, **kwargs):
        super().__init__(sys_parameters, training=training, **kwargs)
        sp = sys_parameters
        self._path = getattr(sp, "hybrid_path", "a").lower()
        num_it = getattr(sp, "hybrid_num_it", sp.num_nrx_iter)
        self._neural_rx = HybridCGNNOFDM(
            sp, max_num_tx=sp.max_num_tx, training=training, num_it=num_it, d_s=sp.d_s,
            num_units_init=sp.num_units_init, num_units_agg=sp.num_units_agg,
            num_units_state=sp.num_units_state, num_units_readout=sp.num_units_readout,
            layer_demappers=self._layer_demappers, layer_type_dense=sp.layer_type_dense,
            layer_type_conv=sp.layer_type_conv, layer_type_readout=sp.layer_type_readout,
            nrx_dtype=sp.nrx_dtype, use_psi=getattr(sp, "hybrid_use_psi", True),
            use_noise_var_readout=getattr(sp, "hybrid_use_noise_var_readout", True))
        # path B: Sionna's LinearDetector, so the LLR layout matches the baselines
        self._lmmse_detectors = nn.ModuleList([
            LinearDetector("lmmse", "bit", "maxlog", sp.transmitters[i].resource_grid, sp.sm,
                           constellation_type="qam",
                           num_bits_per_symbol=sp.transmitters[i]._num_bits_per_symbol)
            for i in range(len(sp.mcs_index))])
        self.current_no = None

    @property
    def path(self):
        return self._path

    @property
    def noise_var_loss(self):
        r"""MSE between the predicted and the true noise variance (0 when the
        head is ablated or ``current_no`` is unset)."""
        sigma2 = getattr(self._neural_rx, "last_noise_var", None)
        no = self.current_no
        if sigma2 is None or no is None:
            return torch.zeros(())
        target = expand_to_rank(torch.as_tensor(no, dtype=sigma2.dtype, device=sigma2.device),
                                sigma2.dim(), axis=-1)
        return (sigma2 - target).square().mean()

    @staticmethod
    def _to_sionna_layout(h_nn):
        """[b, U, S, T, 2B] -> [b, 1, B, U, 1, T, S] complex (inverse of
        :meth:`NeuralPUSCHReceiver.estimate_channel`)."""
        h_c = real_to_complex(h_nn).permute(0, 4, 1, 3, 2)       # [b, B, U, T, S]
        return h_c.unsqueeze(1).unsqueeze(4)

    def forward(self, inputs, mcs_arr_eval=(0,), mcs_ue_mask_eval=None, h_ls=None):
        mcs_arr_eval = list(mcs_arr_eval)
        if self._training or self._path == "a":
            return super().forward(inputs, mcs_arr_eval, mcs_ue_mask_eval, h_ls=h_ls)
        # ----- path B
        y, active_tx = inputs
        h_hat = self.estimate_channel(y, active_tx.shape[1]) if h_ls is None else h_ls
        _, h_hat_refined = self._neural_rx((y, h_hat, active_tx), [mcs_arr_eval[0]],
                                           mcs_ue_mask_eval=mcs_ue_mask_eval)
        sigma2 = self._neural_rx.last_noise_var
        if sigma2 is None:
            no = torch.tensor(1e-3, device=y.device)
        else:
            no = sigma2.squeeze(-1).mean(dim=(1, 2, 3))
        h_det = self._to_sionna_layout(h_hat_refined).to(y.dtype)
        err_var = torch.zeros_like(h_det.real)
        m = mcs_arr_eval[0]
        llr = self._lmmse_detectors[m](y, h_det, err_var, no)
        if self._layer_demappers[m] is not None:
            llr = self._layer_demappers[m](llr)
        b_hat, tb_crc_status = self._tb_decoders[m](llr)
        return b_hat, h_hat_refined, h_hat, tb_crc_status
