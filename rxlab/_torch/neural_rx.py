# Modified to support MDX & Extra features
# Mahdi Abdollahpour (mahdi.abdollahpour@unibo.it)
# 2025
#
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#
# Sionna 2.2 port (PyTorch) of rxlab/_tf/neural_rx.py.

"""Neural receiver (NRX): convolutional graph neural network on the OFDM grid.

Same architecture, attribute order and op order as the TF version, built from
:mod:`rxlab._torch.keras_layers` (channels-last), so the pickled TF weight
lists load by position (:meth:`NeuralPUSCHReceiver.load_tf_weights`).

Not ported: ``NRPreprocessing`` and ``NeuralReceiverONNX`` (ONNX/TRT export,
plan step 5g).
"""

import numpy as np
import torch
from sionna.phy.nr import LayerDemapper, PUSCHLSChannelEstimator, TBDecoder
from sionna.phy.ofdm import ResourceGridDemapper
from sionna.phy.utils import expand_to_rank, flatten_dims, flatten_last_dims, insert_dims, split_dim
from torch import nn

from .keras_layers import Conv2D, Dense, SeparableConv2D

__all__ = ["StateInit", "AggregateUserStates", "UpdateState", "CGNNIt", "ReadoutLLRs",
           "ReadoutChEst", "CGNN", "CGNNOFDM", "NeuralPUSCHReceiver"]


def _conv_layer(layer_type):
    if layer_type == "sepconv":
        return SeparableConv2D
    if layer_type == "conv":
        return Conv2D
    raise NotImplementedError("Unknown layer_type selected.")


def _dense_layer(layer_type):
    if layer_type == "dense":
        return Dense
    raise NotImplementedError("Unknown layer_type selected.")


class StateInit(nn.Module):
    """Initial state from y, positional encoding and (optional) initial
    channel estimate. Input ``(y, pe, h_hat)``:
    y [B, F, T, 2*num_rx_ant], pe [num_tx, F, T, 2], h_hat [B, num_tx, F, T, 2*num_rx_ant].
    Output s0 [B, num_tx, F, T, d_s]."""

    def __init__(self, d_s, num_units, layer_type="sepconv", **kwargs):
        super().__init__()
        layer = _conv_layer(layer_type)
        self._hidden_conv = nn.ModuleList(
            [layer(n, (3, 3), padding="same", activation="relu") for n in num_units])
        self._output_conv = layer(d_s, (3, 3), activation=None, padding="same")

    def forward(self, inputs):
        y, pe, h_hat = inputs
        batch_size, num_tx = y.shape[0], pe.shape[0]
        y = y.unsqueeze(1).expand(-1, num_tx, -1, -1, -1)
        y = flatten_dims(y, 2, 0)
        pe = pe.unsqueeze(0).expand(batch_size, -1, -1, -1, -1)
        pe = flatten_dims(pe, 2, 0)
        if h_hat is not None:
            h_hat = flatten_dims(h_hat, 2, 0)
            z = torch.cat([y, pe, h_hat], dim=-1)
        else:
            z = torch.cat([y, pe], dim=-1)
        for conv in self._hidden_conv:
            z = conv(z)
        z = self._output_conv(z)
        return split_dim(z, [batch_size, num_tx], 0)


class AggregateUserStates(nn.Module):
    """Mean of the (transformed) states of the other active users."""

    def __init__(self, d_s, num_units, layer_type="dense", **kwargs):
        super().__init__()
        layer = _dense_layer(layer_type)
        self._hidden_layers = nn.ModuleList([layer(n, activation="relu") for n in num_units])
        self._output_layer = layer(d_s, activation=None)

    def forward(self, inputs):
        s, active_tx = inputs
        sp = s
        for layer in self._hidden_layers:
            sp = layer(sp)
        sp = self._output_layer(sp)
        active_tx = expand_to_rank(active_tx, sp.dim(), axis=-1)
        sp = sp * active_tx
        a = sp.sum(dim=1, keepdim=True) - sp
        p = torch.relu(active_tx.sum(dim=1, keepdim=True) - 1.)
        p = torch.where(p == 0., torch.ones_like(p), 1. / torch.where(p == 0., 1., p))
        return a * p


class UpdateState(nn.Module):
    """Residual state update from (aggregated states, state, pe)."""

    def __init__(self, d_s, num_units, layer_type="sepconv", **kwargs):
        super().__init__()
        layer = _conv_layer(layer_type)
        self._hidden_conv = nn.ModuleList(
            [layer(n, (3, 3), padding="same", activation="relu") for n in num_units])
        self._output_conv = layer(d_s, (3, 3), padding="same", activation=None)

    def forward(self, inputs):
        s, a, pe = inputs
        batch_size, num_tx = s.shape[0], s.shape[1]
        pe = pe.unsqueeze(0).expand(batch_size, -1, -1, -1, -1)
        pe = flatten_dims(pe, 2, 0)
        s = flatten_dims(s, 2, 0)
        a = flatten_dims(a, 2, 0)
        z = torch.cat([a, s, pe], dim=-1)
        for conv in self._hidden_conv:
            z = conv(z)
        z = self._output_conv(z) + s
        return split_dim(z, [batch_size, num_tx], 0)


class CGNNIt(nn.Module):
    """One CGNN iteration: aggregate then update."""

    def __init__(self, d_s, num_units_agg, num_units_state_update, layer_type_dense="dense",
                 layer_type_conv="sepconv", **kwargs):
        super().__init__()
        self._state_aggreg = AggregateUserStates(d_s, num_units_agg, layer_type_dense)
        self._state_update = UpdateState(d_s, num_units_state_update, layer_type_conv)

    def forward(self, inputs):
        s, pe, active_tx = inputs
        a = self._state_aggreg((s, active_tx))
        return self._state_update((s, a, pe))


class ReadoutLLRs(nn.Module):
    def __init__(self, num_bits_per_symbol, num_units, layer_type="dense", **kwargs):
        super().__init__()
        layer = _dense_layer(layer_type)
        self._hidden_layers = nn.ModuleList([layer(n, activation="relu") for n in num_units])
        self._output_layer = layer(int(num_bits_per_symbol), activation=None)

    def forward(self, s):
        z = s
        for layer in self._hidden_layers:
            z = layer(z)
        return self._output_layer(z)


class ReadoutChEst(nn.Module):
    def __init__(self, num_rx_ant, num_units, layer_type="dense", **kwargs):
        super().__init__()
        layer = _dense_layer(layer_type)
        self._hidden_layers = nn.ModuleList([layer(n, activation="relu") for n in num_units])
        self._output_layer = layer(2 * num_rx_ant, activation=None)

    def forward(self, s):
        z = s
        for layer in self._hidden_layers:
            z = layer(z)
        return self._output_layer(z)


class CGNN(nn.Module):
    """Convolutional graph neural network (state init, iterations, readouts)."""

    def __init__(self, num_bits_per_symbol, num_rx_ant, num_it, d_s, num_units_init,
                 num_units_agg, num_units_state, num_units_readout, layer_type_dense,
                 layer_type_conv, layer_type_readout, training=False, apply_multiloss=False,
                 var_mcs_masking=False, dtype=torch.float32, **kwargs):
        super().__init__()
        self._training = training
        self._apply_multiloss = apply_multiloss
        self._var_mcs_masking = var_mcs_masking
        n_init = 1 if var_mcs_masking else len(num_bits_per_symbol)
        self._s_init = nn.ModuleList(
            [StateInit(d_s, num_units_init, layer_type=layer_type_conv) for _ in range(n_init)])
        self._iterations = nn.ModuleList(
            [CGNNIt(d_s, num_units_agg[i], num_units_state[i],
                    layer_type_dense=layer_type_dense, layer_type_conv=layer_type_conv)
             for i in range(num_it)])
        self._num_it = num_it
        if var_mcs_masking:
            self._readout_llrs = nn.ModuleList([ReadoutLLRs(
                np.max(num_bits_per_symbol), num_units_readout, layer_type=layer_type_readout)])
        else:
            self._readout_llrs = nn.ModuleList(
                [ReadoutLLRs(nb, num_units_readout, layer_type=layer_type_readout)
                 for nb in num_bits_per_symbol])
        self._readout_chest = ReadoutChEst(num_rx_ant, num_units_readout,
                                           layer_type=layer_type_readout)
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
        assert 1 <= val <= len(self._iterations), "Invalid number of iterations"
        self._num_it = val

    def forward(self, inputs):
        y, pe, h_hat, active_tx, mcs_ue_mask = inputs
        norm_scaling = y.square().mean(dim=(1, 2, 3), keepdim=True)
        norm_scaling = torch.where(norm_scaling > 0, torch.rsqrt(norm_scaling),
                                   torch.zeros_like(norm_scaling))
        y = y * norm_scaling
        norm_scaling = norm_scaling.unsqueeze(1)
        if h_hat is not None:
            h_hat = h_hat * norm_scaling
        if self._var_mcs_masking:
            s = self._s_init[0]((y, pe, h_hat))
        else:
            s = self._s_init[0]((y, pe, h_hat)) * expand_to_rank(mcs_ue_mask[:, :, 0], 5, axis=-1)
            for idx in range(1, self._num_mcss_supported):
                s = s + self._s_init[idx]((y, pe, h_hat)) * expand_to_rank(
                    mcs_ue_mask[:, :, idx], 5, axis=-1)
        llrs, h_hats = [], []
        for i in range(self._num_it):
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
        return llrs, h_hats


def _nearest_pilot_dist(rg, max_num_tx):
    """Distance of every RE to the nearest pilot (time, freq), normalised;
    [num_tx, fft_size, num_ofdm_symbols, 2]."""
    rg_type = rg.build_type_grid()[:, 0].cpu().numpy()        # [num_tx, sym, fft]
    pilots = flatten_last_dims(rg.pilot_pattern.pilots, 3).cpu().numpy()
    pilots_only = np.zeros(rg_type.shape, np.complex64)
    pilots_only[rg_type == 1] = pilots
    pilot_ind = np.argwhere(np.abs(pilots_only) > 1e-3)
    pilot_ind_sorted = [[] for _ in range(max_num_tx)]
    for p_ind in pilot_ind:
        pilot_ind_sorted[p_ind[0]].append(p_ind[1:])
    pilot_ind_sorted = np.array(pilot_ind_sorted)
    T, F = rg.num_ofdm_symbols, rg.fft_size
    dist_t = np.zeros([max_num_tx, T, F, pilot_ind_sorted.shape[1]])
    dist_f = np.zeros([max_num_tx, T, F, pilot_ind_sorted.shape[1]])
    t_ind, f_ind = np.arange(T), np.arange(F)
    for tx_ind in range(max_num_tx):
        for i, p_ind in enumerate(pilot_ind_sorted[tx_ind]):
            dist_t[tx_ind, :, :, i] = np.expand_dims(np.abs(p_ind[0] - t_ind), axis=1)
            dist_f[tx_ind, :, :, i] = np.expand_dims(np.abs(p_ind[1] - f_ind), axis=0)
    nt = np.min(dist_t, axis=-1)
    nf = np.min(dist_f, axis=-1)
    nt -= np.mean(nt, axis=1, keepdims=True)
    std_ = np.std(nt, axis=1, keepdims=True)
    nt = np.where(std_ > 0., nt / np.where(std_ > 0, std_, 1), nt)
    nf -= np.mean(nf, axis=2, keepdims=True)
    std_ = np.std(nf, axis=2, keepdims=True)
    nf = np.where(std_ > 0., nf / np.where(std_ > 0, std_, 1), nf)
    d = torch.tensor(np.stack([nt, nf], axis=-1), dtype=torch.float32)
    return d.permute(0, 2, 1, 3)


class CGNNOFDM(nn.Module):
    """Wraps the CGNN for the OFDM resource grid: pre-processing of y, the
    positional encoding, resource-grid and layer demapping of the LLRs, and the
    training losses."""

    def __init__(self, sys_parameters, max_num_tx, training, num_it=5, d_s=32,
                 num_units_init=(64,), num_units_agg=((64,),), num_units_state=((64,),),
                 num_units_readout=(64,), layer_demappers=None, layer_type_dense="dense",
                 layer_type_conv="sepconv", layer_type_readout="dense",
                 nrx_dtype=torch.float32, **kwargs):
        super().__init__()
        self._training = training
        self._max_num_tx = max_num_tx
        self._layer_demappers = layer_demappers
        self._sys_parameters = sys_parameters
        self._nrx_dtype = nrx_dtype
        self._num_mcss_supported = len(sys_parameters.mcs_index)
        self._rg = sys_parameters.transmitters[0].resource_grid
        if sys_parameters.mask_pilots:
            print("Masking pilots for pilotless communications.")
        self._mcs_var_mcs_masking = getattr(sys_parameters, "mcs_var_mcs_masking", False)
        if hasattr(sys_parameters, "mcs_var_mcs_masking"):
            print("Var-MCS NRX with masking.")
        elif len(sys_parameters.mcs_index) > 1:
            print("Var-MCS NRX with MCS-specific IO layers.")
        num_bits_per_symbol = [sys_parameters.pusch_configs[i][0].tb.num_bits_per_symbol
                               for i in range(self._num_mcss_supported)]
        self._cgnn = CGNN(num_bits_per_symbol, sys_parameters.num_rx_antennas, num_it, d_s,
                          num_units_init, num_units_agg, num_units_state, num_units_readout,
                          training=training, layer_type_dense=layer_type_dense,
                          layer_type_conv=layer_type_conv,
                          layer_type_readout=layer_type_readout,
                          var_mcs_masking=self._mcs_var_mcs_masking)
        self._rg_demapper = ResourceGridDemapper(self._rg, sys_parameters.sm)
        self.register_buffer("_nearest_pilot_dist", _nearest_pilot_dist(self._rg, max_num_tx),
                             persistent=False)
        self.register_buffer("_rg_type", self._rg.build_type_grid().unsqueeze(0),
                             persistent=False)

    @property
    def num_it(self):
        return self._cgnn.num_it

    @num_it.setter
    def num_it(self, val):
        self._cgnn.num_it = val

    def forward(self, inputs, mcs_arr_eval, mcs_ue_mask_eval=None):
        if self._training:
            y, h_hat_init, active_tx, bits, h, mcs_ue_mask = inputs
        else:
            y, h_hat_init, active_tx = inputs
            if mcs_ue_mask_eval is None:
                mcs_ue_mask = torch.nn.functional.one_hot(
                    torch.tensor(mcs_arr_eval[0], device=y.device),
                    self._num_mcss_supported).to(torch.float32)
            else:
                mcs_ue_mask = mcs_ue_mask_eval
            mcs_ue_mask = expand_to_rank(mcs_ue_mask, 3, axis=0)
        num_tx = active_tx.shape[1]
        if self._sys_parameters.mask_pilots:
            y = torch.where(self._rg_type.expand(y.shape) == 1, torch.zeros_like(y), y)
        y = y[:, 0].permute(0, 3, 2, 1)                     # [B, F, T, ant]
        y = torch.cat([y.real, y.imag], dim=-1).to(self._nrx_dtype)
        pe = self._nearest_pilot_dist[:num_tx].to(self._nrx_dtype)
        if h_hat_init is not None:
            h_hat_init = h_hat_init.to(self._nrx_dtype)
        active_tx = active_tx.to(self._nrx_dtype)
        llrs_all, h_hats_all = self._cgnn([y, pe, h_hat_init, active_tx, mcs_ue_mask])

        llrs, h_hats = [], []
        for llrs_, h_hat_ in zip(llrs_all, h_hats_all):
            h_hat_ = h_hat_.to(torch.float32)
            out = []
            for idx in mcs_arr_eval:
                l = llrs_[idx].to(torch.float32).permute(0, 1, 3, 2, 4).unsqueeze(1)
                l = self._rg_demapper(l)[:, :num_tx]
                l = flatten_last_dims(l, 2)
                if self._layer_demappers is None:
                    l = l.squeeze(-2)
                else:
                    l = self._layer_demappers[idx](l)
                out.append(l)
            llrs.append(out)
            h_hats.append(h_hat_)

        if not self._training:
            return llrs[-1][0], h_hats[-1]

        bce = torch.nn.functional.binary_cross_entropy_with_logits
        loss_data = torch.zeros((), device=y.device)
        for llrs_ in llrs:
            for i, idx in enumerate(mcs_arr_eval):
                ld = bce(llrs_[i], bits[i].to(llrs_[i].dtype), reduction="none")
                ld = ld * expand_to_rank(mcs_ue_mask[:, :, idx], ld.dim(), axis=-1)
                ld = ld * expand_to_rank(active_tx, ld.dim(), axis=-1)
                loss_data = loss_data + ld.mean()
        loss_chest = torch.zeros((), device=y.device)
        if h is not None:
            lc = 0.
            for h_hat_ in h_hats:
                # Keras MeanSquaredError(reduction=NONE): mean over the last axis
                lc = lc + (h - h_hat_).square().mean(dim=-1)
            lc = lc * expand_to_rank(active_tx, lc.dim(), axis=-1)
            loss_chest = lc.mean()
        return loss_data, loss_chest


class NeuralPUSCHReceiver(nn.Module):
    """NRX for 5G NR PUSCH: LS initial estimate, CGNN-OFDM, TB decoding.

    Inference input ``(y, active_tx)``; returns
    ``(b_hat, h_hat_refined, h_hat_init, tb_crc_status)``.
    Training input ``(y, active_tx, b, h, mcs_ue_mask)``; returns the losses.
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
        if precoder is not None:
            w = precoder._w
        else:
            w = torch.ones([sp.max_num_tx, sp.num_antenna_ports, 1], dtype=torch.complex64)
        self.register_buffer("_precoding_mat", torch.as_tensor(w), persistent=False)
        rg = sp.transmitters[0].resource_grid
        pc = sp.pusch_configs[0][0]
        self._ls_est = PUSCHLSChannelEstimator(
            resource_grid=rg, dmrs_length=pc.dmrs.length,
            dmrs_additional_position=pc.dmrs.additional_position,
            num_cdm_groups_without_data=pc.dmrs.num_cdm_groups_without_data,
            interpolation_type="nn")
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

    def estimate_channel(self, y, num_tx):
        if self._sys_parameters.initial_chest == "ls":
            if self._sys_parameters.mask_pilots:
                raise ValueError("Cannot use initial channel estimator if pilots are masked.")
            h_hat, _ = self._ls_est(y, torch.tensor(1e-1, device=y.device))
            h_hat = h_hat[:, 0, :, :num_tx, 0].permute(0, 2, 4, 3, 1)
            return torch.cat([h_hat.real, h_hat.imag], dim=-1)
        if self._sys_parameters.initial_chest is None:
            return None
        raise ValueError(f"initial_chest {self._sys_parameters.initial_chest!r}")

    def preprocess_channel_ground_truth(self, h):
        h = h.squeeze(1).permute(0, 2, 5, 4, 1, 3)
        w = insert_dims(self._precoding_mat.unsqueeze(0), 2, 2)
        h = (h @ w).squeeze(-1)
        return torch.cat([h.real, h.imag], dim=-1)

    def forward(self, inputs, mcs_arr_eval=(0,), mcs_ue_mask_eval=None, h_ls=None):
        mcs_arr_eval = list(mcs_arr_eval)
        if self._training:
            y, active_tx, b, h, mcs_ue_mask = inputs
            if len(mcs_arr_eval) == 1 and not isinstance(b, (list, tuple)):
                b = [b]
            bits = [self._sys_parameters.transmitters[m]._tb_encoder(b[i])
                    for i, m in enumerate(mcs_arr_eval)]
            h_hat = self.estimate_channel(y, active_tx.shape[1]) if h_ls is None else h_ls
            if h is not None:
                h = self.preprocess_channel_ground_truth(h)
            return self._neural_rx((y, h_hat, active_tx, bits, h, mcs_ue_mask), mcs_arr_eval)
        y, active_tx = inputs
        h_hat = self.estimate_channel(y, active_tx.shape[1]) if h_ls is None else h_ls
        llr, h_hat_refined = self._neural_rx((y, h_hat, active_tx), [mcs_arr_eval[0]],
                                             mcs_ue_mask_eval=mcs_ue_mask_eval)
        b_hat, tb_crc_status = self._tb_decoders[mcs_arr_eval[0]](llr)
        return b_hat, h_hat_refined, h_hat, tb_crc_status

    def load_tf_weights(self, path):
        """TF weights saved from the E2E model: pickled ``get_weights()`` list
        (NRX default) or h5. Only the CGNN has weights."""
        from rxlab.weights.tf_convert import load_tf_weights_into
        return load_tf_weights_into(self._neural_rx._cgnn, path)
