# Derived from legacy/mdx_alan/utils/e2e_model.py (E2E_Model._mask_active_dmrs).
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

"""Keep only the active DMRS ports of b, b_hat (and the TB CRC)."""

#
# Sionna 2.2 port (PyTorch).

"""Keep only the active DMRS ports of b, b_hat (and the TB CRC)."""

import torch

__all__ = ["mask_active_dmrs"]


def mask_active_dmrs(b, b_hat, num_tx, active_dmrs, tb_size, tb_crc_status=None):
    """[B, max_num_tx, tb_size] -> [B, num_tx, tb_size] for the active ports.

    ``active_dmrs`` [B, max_num_tx] (0/1) has exactly ``num_tx`` ones per row.
    Boolean indexing keeps the port order, as ``tf.boolean_mask`` did.
    """
    batch_size = b.shape[0]
    m = active_dmrs.to(torch.bool)
    b_hat = b_hat[m].reshape(batch_size, num_tx, tb_size)
    b = b[m].reshape(batch_size, num_tx, tb_size)
    if tb_crc_status is not None:
        tb_crc_status = tb_crc_status[m].reshape(batch_size, num_tx)
        return b, b_hat, tb_crc_status
    return b, b_hat
