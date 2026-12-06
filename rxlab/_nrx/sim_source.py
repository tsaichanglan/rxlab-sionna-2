# Derived from legacy/mdx_alan/utils/e2e_model.py (E2E_Model.call up to the
# channel, and E2E_Model._active_dmrs_mask / _set_transmitter_random_pilots),
# plus the frequency-offset step of legacy/deep_echo/ext/neural_rx/utils/e2e_model.py.
#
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
# Sionna 2.2 port (PyTorch).

"""SimSource: bits -> PUSCH TX per MCS -> channel -> y (design 3.4).

Built on a :class:`rxlab._torch.parameters.Parameters` object, which owns the
transmitters and the channel. The ops run in the same order as in the TF
``SimSource`` (and the legacy ``E2E_Model.call``). Random numbers come from
Sionna's generators (``sionna.phy.config.seed``), so seeded runs are
reproducible among themselves, but not bit-identical to the TF runs.
"""

import torch
from sionna.phy.channel import gen_single_sector_topology
from sionna.phy.mapping import BinarySource
from sionna.phy.utils import ebnodb2no, expand_to_rank, flatten_dims, randint, split_dim, uniform

from rxlab.data.base import Batch

__all__ = ["SimSource"]


class SimSource(torch.nn.Module):
    """Simulated PUSCH data source.

    Parameters
    ----------
    sys_parameters : :class:`~rxlab._torch.parameters.Parameters` (eval mode)
    mcs_arr_eval_idx : int
        Index into ``sys_parameters.mcs_index`` of the evaluated MCS.
    training : bool
        If True, pilots are re-drawn per batch (legacy training behaviour).
    """

    capabilities = frozenset({"true_channel", "tx_grid", "snr_control"})

    def __init__(self, sys_parameters, mcs_arr_eval_idx=0, training=False):
        super().__init__()
        if not isinstance(mcs_arr_eval_idx, int):
            raise TypeError("SimSource evaluates one MCS; mixed MCS is not "
                            "ported yet (legacy E2E_Model_Mixed_MCS)")
        self._p = sys_parameters
        self._training = training
        self.mcs_arr_eval_idx = mcs_arr_eval_idx
        self._source = BinarySource()
        # ModuleList so .to(device) reaches the transmitters and the channel
        self._transmitters = torch.nn.ModuleList(sys_parameters.transmitters)
        self._channel = sys_parameters.channel

    # -- static description ------------------------------------------------
    @property
    def max_num_tx(self):
        return self._p.max_num_tx

    @property
    def num_tx(self):
        return self._p.max_num_tx

    @property
    def tb_size(self):
        return self._transmitters[self.mcs_arr_eval_idx]._tb_size

    @property
    def transmitters(self):
        return self._transmitters

    @property
    def device(self):
        return self._transmitters[0].device

    # -- helpers (legacy E2E_Model) ----------------------------------------
    def _active_dmrs_mask(self, batch_size, num_tx, max_num_tx):
        """[B, max_num_tx] float, ``num_tx`` ones per row at random positions
        (TF: tf.map_fn(tf.random.shuffle))."""
        r = torch.arange(max_num_tx, device=self.device).unsqueeze(0).expand(batch_size, -1)
        x = (r < num_tx).to(torch.float32)
        perm = torch.argsort(uniform([batch_size, max_num_tx], device=self.device), dim=1)
        return torch.gather(x, 1, perm)

    def _set_transmitter_random_pilots(self):
        pilot_set = self._p.pilots
        idx = int(randint(0, pilot_set.shape[0], [], device="cpu"))
        pilots = pilot_set[idx]
        for mcs_list_idx in range(len(self._p.mcs_index)):
            self._transmitters[mcs_list_idx].pilot_pattern.pilots = pilots

    # -- sampling ----------------------------------------------------------
    def sample(self, batch_size, snr_db, num_tx=None, mcs_ue_mask=None,
               active_dmrs=None, mcs_arr_eval_idx=None):
        """One batch. ``snr_db`` is Eb/N0 when the config sets ``ebno=True``."""
        p = self._p
        dev = self.device
        ebno_db = torch.as_tensor(snr_db, dtype=torch.float32, device=dev)
        batch_size = int(batch_size)
        if num_tx is None:
            num_tx = p.max_num_tx
        if mcs_arr_eval_idx is None:
            mcs_arr_eval_idx = self.mcs_arr_eval_idx

        if active_dmrs is None:
            active_dmrs = self._active_dmrs_mask(batch_size, num_tx, p.max_num_tx)

        if mcs_ue_mask is None:
            assert isinstance(mcs_arr_eval_idx, int), \
                "Pre-defined MCS UE mask only works if mcs_arr_eval_idx is an integer"
            mcs_ue_mask = torch.nn.functional.one_hot(
                torch.tensor(mcs_arr_eval_idx, device=dev), len(p.mcs_index)).to(torch.float32)
            mcs_ue_mask = mcs_ue_mask.reshape(1, 1, -1).expand(batch_size, p.max_num_tx, -1)
            mcs_arr_eval = [mcs_arr_eval_idx]
        elif isinstance(mcs_arr_eval_idx, (list, tuple)):
            assert len(mcs_arr_eval_idx) == len(p.mcs_index), \
                "mcs_arr_eval_idx list not compatible with length of mcs_index array"
            mcs_arr_eval = list(mcs_arr_eval_idx)
        else:
            mcs_arr_eval = list(range(len(p.mcs_index)))

        # Transmitters: one per supported MCS
        b = [self._source([batch_size, p.max_num_tx,
                           self._transmitters[m]._tb_size]) for m in mcs_arr_eval]

        if self._training:
            self._set_transmitter_random_pilots()

        def ue_mask(m):
            return expand_to_rank(mcs_ue_mask[..., m], 5, axis=-1).to(torch.complex64)

        x = ue_mask(mcs_arr_eval[0]) * self._transmitters[mcs_arr_eval[0]](b[0])
        for idx in range(1, len(mcs_arr_eval)):
            x = x + ue_mask(mcs_arr_eval[idx]) * self._transmitters[mcs_arr_eval[idx]](b[idx])

        # mask non-active DMRS ports
        x = x * expand_to_rank(active_dmrs, x.dim(), axis=-1).to(torch.complex64)

        frequency_offset = getattr(p, "frequency_offset", None)
        if frequency_offset is not None:
            x = frequency_offset(x)

        # Noise variance
        tx0 = self._transmitters[mcs_arr_eval[0]]
        if p.ebno:
            if p.mask_pilots:
                rg = self._transmitters[0].resource_grid
                ebno_db = ebno_db - 10. * torch.log10(torch.tensor(
                    1. - rg.num_pilot_symbols / rg.num_resource_elements, device=dev))
            no = ebnodb2no(ebno_db, tx0._num_bits_per_symbol, tx0._target_coderate,
                           tx0.resource_grid)
        else:
            no = 10 ** (-ebno_db / 10)

        # Topology update for 3GPP UMi/UMa
        if p.channel_type in ("UMi", "UMa"):
            topology = gen_single_sector_topology(
                batch_size, p.max_num_tx, "umi" if p.channel_type == "UMi" else "uma",
                min_ut_velocity=p.min_ut_velocity, max_ut_velocity=p.max_ut_velocity,
                indoor_probability=0.)
            # Sionna 2.2 keeps the topology in fixed-shape buffers; a new batch
            # size (e.g. the warm-up batch of 1, then training) needs a reset.
            # TF Sionna 0.19 accepted any shape.
            if getattr(self, "_topology_batch", None) != batch_size:
                if getattr(self, "_topology_batch", None) is not None:
                    p.channel_model.reset_topology()
                self._topology_batch = batch_size
            p.channel_model.set_topology(*topology)

        # Channel
        if p.channel_type == "AWGN":
            y = self._channel(x, no)
            h = torch.ones_like(y)
            max_num_tx, num_tx_ant = y.shape[1], y.shape[2]
            y = flatten_dims(y, num_dims=2, axis=1).unsqueeze(1)
            h = flatten_dims(h, num_dims=2, axis=1)
            h = torch.diag_embed(h.permute(0, 2, 3, 1))
            h = h.permute(0, 4, 3, 1, 2)
            h = split_dim(h, [max_num_tx, num_tx_ant], axis=2).unsqueeze(1)
        else:
            y, h = self._channel(x, no)

        return Batch(y=y, no=no, bits=b[0], active_dmrs=active_dmrs,
                     mcs_ue_mask=mcs_ue_mask, h=h, x=x, bits_all_mcs=tuple(b))
