"""RxInput / RxOutput / capability checks and active-port masking (CPU)."""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from rxlab._nrx.masking import mask_active_dmrs
from rxlab.data.base import Batch
from rxlab.e2e import E2EModel
from rxlab.receivers.base import Receiver, RxInput, RxOutput, check_capabilities


def _batch(h=True):
    B, T, N = 2, 3, 5
    return Batch(y=torch.zeros([B, 1, 4, 14, 12], dtype=torch.complex64), no=torch.ones([B]),
                 bits=torch.arange(B * T * N, dtype=torch.float32).reshape(B, T, N),
                 active_dmrs=torch.tensor([[1., 0., 1.], [0., 1., 1.]]),
                 mcs_ue_mask=torch.ones([B, T, 1]),
                 h=torch.ones([1]) if h else None, x=torch.ones([1]))


class _Source:
    capabilities = frozenset({"tx_grid"})
    num_tx, max_num_tx, tb_size = 2, 3, 5

    def sample(self, batch_size, snr_db):
        return _batch(h=False)


class _Echo(Receiver):
    """b_hat = the transmitted bits (reads them from the genie grid slot)."""
    def __init__(self, needs=frozenset()):
        super().__init__()
        self.needs = needs

    def call(self, inp, training=False):
        return RxOutput(b_hat=self.bits)


def test_from_batch_passes_only_declared_needs():
    inp = RxInput.from_batch(_batch(), needs={"x_true"})
    assert set(inp.genie) == {"x_true"}
    assert RxInput.from_batch(_batch()).genie == {}
    with pytest.raises(ValueError):
        RxInput.from_batch(_batch(h=False), needs={"h_true"})


def test_check_capabilities_fails_at_build_time():
    with pytest.raises(ValueError, match="h_true"):
        check_capabilities(_Source(), _Echo(frozenset({"h_true"})))
    check_capabilities(_Source(), _Echo(frozenset({"x_true"})))
    with pytest.raises(ValueError):
        E2EModel(_Source(), _Echo(frozenset({"h_true"})))


def test_mask_active_dmrs_keeps_active_ports_in_order():
    b = _batch().bits
    b2, bh2 = mask_active_dmrs(b, b + 100, 2, _batch().active_dmrs, 5)
    assert b2.shape == (2, 2, 5)
    assert torch.equal(b2[0, 0], b[0, 0])
    assert torch.equal(b2[0, 1], b[0, 2])
    assert torch.equal(b2[1, 0], b[1, 1])
    assert torch.equal(bh2, b2 + 100)


def test_e2e_returns_masked_bits():
    rx = _Echo()
    rx.bits = _batch().bits
    b, b_hat = E2EModel(_Source(), rx)(2, 0.0)
    assert b.shape == (2, 2, 5)
    assert torch.equal(b, b_hat)
