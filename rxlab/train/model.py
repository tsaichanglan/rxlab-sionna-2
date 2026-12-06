# Derived from rxlab/_tf/e2e_model.py (E2E_Model, training branches) and
# legacy/mdx_alan/scripts/train_neural_rx.py.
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

"""Training-mode end-to-end model: simulated batch -> receiver losses.

``TrainModel(batch_size, snr_db, num_tx, mcs_ue_mask=, active_dmrs=,
mcs_arr_eval_idx=)`` returns the receiver's training losses, as the TF
``E2E_Model(training=True)`` call did:

* ``nrx`` / ``hybrid``: ``(loss_data, loss_chest)``
* ``mdx`` / ``mdx_ablation``: ``(loss_data, loss_chest, bce_rel, loss_chest_all,
  loss_tilde, loss_tilde_all)``

The source draws new pilots per batch (``SimSource(training=True)``).
"""

from __future__ import annotations

import torch

from rxlab._nrx.sim_source import SimSource

__all__ = ["TRAINABLE_SYSTEMS", "TrainModel", "build_training_receiver"]

TRAINABLE_SYSTEMS = ("nrx", "mdx", "mdx_ablation", "hybrid")


def build_training_receiver(sys_parameters, system):
    """The receiver of ``system`` in training mode (returns losses)."""
    if system == "nrx":
        from rxlab._torch.neural_rx import NeuralPUSCHReceiver
        return NeuralPUSCHReceiver(sys_parameters, training=True)
    if system == "mdx":
        from rxlab._torch.md_rx import MDNeuralPUSCHReceiver
        return MDNeuralPUSCHReceiver(sys_parameters, training=True)
    if system == "mdx_ablation":
        from rxlab._torch.ablation_rx import AblationReceiver
        rx = AblationReceiver(sys_parameters, training=True)
        if rx.combo != "mdx":
            # AblationCGNN.forward is eval-only (see ablation_rx.py)
            raise ValueError("mdx_ablation trains only with ablation_combo='mdx' "
                             f"(got {rx.combo!r}); the front end may differ")
        return rx
    if system == "hybrid":
        from rxlab._torch.hybrid_rx import HybridPUSCHReceiver
        return HybridPUSCHReceiver(sys_parameters, training=True)
    raise ValueError(f"cannot train {system!r}; trainable: {TRAINABLE_SYSTEMS}")


class TrainModel(torch.nn.Module):
    def __init__(self, sys_parameters, system, mcs_arr_eval_idx=0):
        super().__init__()
        self.sys_parameters = sys_parameters
        self.system = system
        self.mcs_arr_eval_idx = mcs_arr_eval_idx
        self.source = SimSource(sys_parameters, mcs_arr_eval_idx=mcs_arr_eval_idx,
                                training=True)
        self.receiver = build_training_receiver(sys_parameters, system)

    @property
    def neural_rx(self):
        """The CGNN-OFDM wrapper (``num_it`` lives here)."""
        return self.receiver._neural_rx

    @property
    def cgnn(self):
        return self.receiver._neural_rx._cgnn

    def forward(self, batch_size, snr_db, num_tx=None, mcs_ue_mask=None, active_dmrs=None,
                mcs_arr_eval_idx=None):
        sp = self.sys_parameters
        if mcs_arr_eval_idx is None:
            mcs_arr_eval_idx = self.mcs_arr_eval_idx
        # E2E_Model's rule: no mask -> that one MCS; mask -> all MCSs in order
        if mcs_ue_mask is None:
            mcs_arr_eval = [int(mcs_arr_eval_idx)]
        elif isinstance(mcs_arr_eval_idx, (list, tuple)):
            mcs_arr_eval = list(mcs_arr_eval_idx)
        else:
            mcs_arr_eval = list(range(len(sp.mcs_index)))
        batch = self.source.sample(batch_size, snr_db, num_tx=num_tx, mcs_ue_mask=mcs_ue_mask,
                                   active_dmrs=active_dmrs, mcs_arr_eval_idx=mcs_arr_eval_idx)
        b = list(batch.bits_all_mcs)
        rx = self.receiver
        if self.system in ("nrx", "hybrid"):
            if self.system == "hybrid":
                rx.current_no = batch.no      # target of the noise-variance head
            return rx((batch.y, batch.active_dmrs, b, batch.h, batch.mcs_ue_mask),
                      mcs_arr_eval)
        return rx((batch.y, batch.active_dmrs, b, batch.h, batch.mcs_ue_mask, batch.x,
                   batch.no, int(batch_size)), mcs_arr_eval)
