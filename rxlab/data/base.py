"""Batch and DataSource interface (design 3.4).

A :class:`DataSource` produces :class:`Batch` es. Simulated, TFRecord and Data
Lake sources implement the same interface; ``capabilities`` says which genie
fields they can fill, and :func:`rxlab.receivers.base.check_capabilities`
uses it to fail at build time.
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Protocol

import torch

__all__ = ["Batch", "DataSource", "CAPABILITIES"]

CAPABILITIES = frozenset({"true_channel", "tx_grid", "snr_control", "precomputed_ls"})


class Batch(NamedTuple):
    # NamedTuple: handled by torch.compile and pytree utilities
    y: torch.Tensor                       # [B, num_rx, num_rx_ant, num_ofdm_sym, fft_size]
    no: torch.Tensor                      # [B] or scalar
    bits: torch.Tensor                    # [B, max_num_tx, tb_size] labels (evaluated MCS)
    active_dmrs: torch.Tensor             # [B, max_num_tx]
    mcs_ue_mask: torch.Tensor             # [B, max_num_tx, num_mcs]
    h: Optional[torch.Tensor] = None      # true channel (sim only)
    h_eff: Optional[torch.Tensor] = None  # post-precoding target for estimators
    x: Optional[torch.Tensor] = None      # transmitted grid (sim only)
    h_ls: Optional[torch.Tensor] = None   # precomputed LS (Data Lake TFRecords)
    bits_all_mcs: tuple = ()           # bits of every simulated MCS (training)


class DataSource(Protocol):
    capabilities: frozenset
    num_tx: int                        # active DMRS ports per sample
    max_num_tx: int
    tb_size: int                       # TB size of the evaluated MCS

    def sample(self, batch_size, snr_db) -> Batch: ...
