"""Receiver protocol: one input type, one output type (design 3.5).

Every receiver takes an :class:`RxInput` and returns an :class:`RxOutput`, so
:class:`rxlab.e2e.E2EModel` never branches on the receiver type. Both are
``NamedTuple``s, which ``torch.compile`` handles (design Part 5).

Genie inputs (true channel, transmitted grid) are passed only when the receiver
lists them in ``needs``; :func:`check_capabilities` raises at build time when
a source cannot provide them.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch

__all__ = ["RxInput", "RxOutput", "Receiver", "GENIE_KEYS", "check_capabilities"]

# genie key -> DataSource capability that provides it
GENIE_KEYS = {"h_true": "true_channel", "x_true": "tx_grid", "h_ls": "precomputed_ls"}


class RxInput(NamedTuple):
    y: torch.Tensor                      # [B, num_rx, num_rx_ant, num_ofdm_sym, fft_size]
    no: torch.Tensor                     # noise variance, [B] or scalar
    active_dmrs: torch.Tensor            # [B, max_num_tx], float 0/1
    mcs_ue_mask: torch.Tensor            # [B, max_num_tx, num_mcs]
    genie: dict = {}                  # only the keys in Receiver.needs

    @classmethod
    def from_batch(cls, batch, needs=frozenset()):
        src = {"h_true": batch.h, "x_true": batch.x, "h_ls": batch.h_ls}
        genie = {k: src[k] for k in sorted(needs) if k in GENIE_KEYS}
        missing = [k for k, v in genie.items() if v is None]
        if missing:
            raise ValueError(f"receiver needs {missing}, but the batch has none")
        return cls(batch.y, batch.no, batch.active_dmrs, batch.mcs_ue_mask, genie)


class RxOutput(NamedTuple):
    b_hat: torch.Tensor                  # [B, max_num_tx, tb_size] decoded bits, all ports
    tb_crc: Optional[torch.Tensor] = None      # [B, max_num_tx]
    llr: Optional[torch.Tensor] = None
    h_hat: Optional[torch.Tensor] = None       # final channel estimate
    h_hat_init: Optional[torch.Tensor] = None  # initial (e.g. LS) estimate
    err_var: Optional[torch.Tensor] = None
    aux_losses: dict = {}


class Receiver(torch.nn.Module):
    """Base class. Subclasses set ``needs`` and implement :meth:`call`.

    ``result_name`` is the display label the legacy code used as result key;
    it is kept for comparison with old pickles, never as a key in new results.
    """
    needs: frozenset = frozenset()
    result_name: str = ""

    @property
    def trainable_parts(self) -> dict:
        return {}

    def call(self, inp: RxInput, training=False) -> RxOutput:  # pragma: no cover
        raise NotImplementedError

    def forward(self, inp: RxInput, training=False) -> RxOutput:
        return self.call(inp, training=training)


def check_capabilities(source, receiver):
    """Fail at build time when ``source`` cannot provide what ``receiver`` needs."""
    lacking = sorted(k for k in receiver.needs
                     if k in GENIE_KEYS and GENIE_KEYS[k] not in source.capabilities)
    if lacking:
        raise ValueError(
            f"{type(receiver).__name__} needs {lacking}, which "
            f"{type(source).__name__} cannot provide "
            f"(capabilities: {sorted(source.capabilities)})")
