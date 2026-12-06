"""E2EModel: DataSource + Receiver, no receiver-specific branches (design 3.6).

``E2EModel(batch_size, ebno_db)`` returns ``(b, b_hat)`` (and the TB CRC with
``return_tb_status``) restricted to the active DMRS ports, which is what
:func:`rxlab.eval.sim_metrics.simulate` and Sionna's ``sim_ber`` expect.
:meth:`E2EModel.step` returns the full ``(Batch, RxOutput)`` for metrics that
need more (NMSE, per-port results).
"""

from __future__ import annotations

import torch

from rxlab._nrx.masking import mask_active_dmrs
from rxlab.receivers.base import Receiver, RxInput, check_capabilities

__all__ = ["E2EModel"]


class E2EModel(torch.nn.Module):
    def __init__(self, source, receiver: Receiver, return_tb_status=False):
        super().__init__()
        check_capabilities(source, receiver)
        self.source = source
        self.receiver = receiver
        self._return_tb_status = return_tb_status

    @property
    def result_name(self):
        return self.receiver.result_name

    def step(self, batch_size, snr_db, training=False):
        batch = self.source.sample(batch_size, snr_db)
        out = self.receiver(RxInput.from_batch(batch, self.receiver.needs),
                            training=training)
        return batch, out

    def forward(self, batch_size, ebno_db, training=False, return_channel=False):
        if return_channel:
            raise NotImplementedError("channel outputs: use E2EModel.step()")
        batch, out = self.step(batch_size, ebno_db, training=training)
        tb_crc = out.tb_crc if self._return_tb_status else None
        if self._return_tb_status and tb_crc is None:
            raise ValueError(f"{type(self.receiver).__name__} returns no TB CRC")
        return mask_active_dmrs(batch.bits, out.b_hat, self.source.num_tx,
                                batch.active_dmrs, self.source.tb_size, tb_crc)
