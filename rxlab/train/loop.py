# Derived from rxlab/_tf/utils.py (training_loop, TriangularDistributionSampler)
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

"""The training loop (PyTorch port of the TF ``training_loop``).

Per schedule stage ``i`` (``training_schedule[...][i]``), ``num_iter``
iterations of: draw the number of active users (triangular), per-UE MCSs
(uniform or ``mcs_training_probs``), per-sample SNR in
``[min_training_snr_db, max_training_snr_db]`` (+ MCS offsets), compute the
receiver losses, one Adam step. Every ``num_iter_step`` iterations the losses
are logged; every ``num_iter_train_save`` iterations the weights are saved
(only if finite, else the last save is reloaded) and the eval losses at
``eval_ebno_db_arr`` are logged.

Behaviour kept from TF on purpose:

* **BatchNorm runs on its moving statistics.** TF called the model without
  ``training=``, so Keras BatchNorm ran in inference mode during training: the
  trained MDX h5 still holds moving mean 0 / variance 1. The modules therefore
  stay in ``eval()`` mode here (gradients are still computed).
* Adam with the Keras defaults (epsilon 1e-7), one optimizer for all stages
  (its state carries over; only the learning rate changes).
* ``lr_mul`` multiplies the *gradients* of transferred tensors, as TF did.
  Adam is nearly invariant to a constant gradient scale, so this has little
  effect; it is kept so the two implementations agree.
* ``MDX_GRAD_CLIP`` (global-norm bound) and ``MDX_GRAD_DEBUG`` env vars.
* ``num_iter`` is rounded down to a multiple of ``num_iter_train_save``.

Logs: ``<logdir>/<label>-<time>/log.csv`` (always) and TensorBoard events when
``torch.utils.tensorboard`` is available.
"""

from __future__ import annotations

import csv
import datetime
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from rxlab.train import weights as W

__all__ = ["TriangularDistributionSampler", "training_loop"]


class TriangularDistributionSampler:
    """Samples ``floor(a + sqrt(u) (b - a))`` (integers) or the float value:
    more weight on the upper end (= more users)."""

    def __init__(self, minimum, maximum, integer=True, generator=None):
        self._a, self._b = float(minimum), float(maximum)
        self._integer = integer
        self._g = generator

    def __call__(self):
        u = torch.rand((), generator=self._g).item()
        x = self._a + math.sqrt(u) * (self._b - self._a)
        return int(math.floor(x)) if self._integer else x


class _Log:
    def __init__(self, logdir, config_str=None):
        self.dir = Path(logdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._f = open(self.dir / "log.csv", "a", newline="")
        self._w = csv.writer(self._f)
        if self._f.tell() == 0:
            self._w.writerow(["step", "tag", "value", "time"])
        self._tb = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self._tb = SummaryWriter(str(self.dir))
            if config_str:
                self._tb.add_text("config", config_str, 0)
        except Exception:                       # tensorboard not installed
            pass
        if config_str:
            (self.dir / "config.txt").write_text(config_str)

    def scalar(self, tag, value, step):
        v = float(value)
        self._w.writerow([int(step), tag, v, f"{time.time():.1f}"])
        if self._tb is not None:
            self._tb.add_scalar(tag, v, int(step))

    def flush(self):
        self._f.flush()
        if self._tb is not None:
            self._tb.flush()

    def close(self):
        self.flush()
        self._f.close()
        if self._tb is not None:
            self._tb.close()


def _sample_mcs(batch_size, max_num_tx, mcs_idx, probs, num_tx, min_num_tx, g):
    """[batch, max_num_tx] MCS array indices."""
    idx = torch.tensor(mcs_idx, dtype=torch.long)
    if probs is None:
        r = torch.randint(0, len(mcs_idx), (batch_size, max_num_tx), generator=g)
        return idx[r]
    p = torch.tensor(probs, dtype=torch.float32)[num_tx - min_num_tx]
    p = torch.cat([torch.zeros(1), p])
    cdf = torch.cumsum(p / p.sum(), 0)
    u = torch.rand((batch_size, max_num_tx), generator=g)[..., None]
    cond = (u >= cdf[:-1]) & (u < cdf[1:])
    return (idx * cond.long()).sum(-1)


def _snr_for_eval(sp, model, ebno_db, mcs_idx):
    if sp.ebno:
        return float(ebno_db)
    from sionna.phy.utils import ebnodb2no
    tx = model.source.transmitters[mcs_idx]
    no = ebnodb2no(torch.tensor(float(ebno_db)), tx._num_bits_per_symbol,
                   tx._target_coderate, tx.resource_grid)
    return float(-10.0 * torch.log10(torch.as_tensor(no)))


def training_loop(model, label, filename, training_logdir, training_seed, training_schedule,
                  eval_ebno_db_arr, min_num_tx, max_num_tx, sys_parameters,
                  mcs_arr_training_idx, mcs_training_snr_db_offset=None,
                  mcs_training_probs=None, weight_saving_schedule=None, lr_mul_fn=None,
                  device=None, verbose=True):
    """Train ``model`` (:class:`rxlab.train.model.TrainModel`); weights are saved
    to ``filename`` (``.pt``). ``lr_mul_fn(stage) -> {param: multiplier}`` or
    None replaces TF's ``transfer_loaded`` + ``compute_lr_multipliers``."""
    sp = sys_parameters
    system = model.system
    is_mdx = system in ("mdx", "mdx_ablation")
    rx = model.receiver
    dev = device or torch.device("cpu")
    print(f"Training with mixed MCS from arr. idx {mcs_arr_training_idx}. "
          f"Eval EbNo at {eval_ebno_db_arr} dB.")

    torch.manual_seed(training_seed)
    g = torch.Generator().manual_seed(int(training_seed))
    num_tx_sampler = TriangularDistributionSampler(min_num_tx, max_num_tx + 1, generator=g)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=1e-3, eps=1e-7)
    offsets = (torch.tensor(mcs_training_snr_db_offset, dtype=torch.float32)
               if mcs_training_snr_db_offset is not None else None)
    clip = os.environ.get("MDX_GRAD_CLIP")
    grad_debug = bool(os.environ.get("MDX_GRAD_DEBUG"))
    step = int(getattr(sp, "num_iter_step", 100))
    model.eval()                                    # BatchNorm: moving stats (see above)

    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log = _Log(os.path.join(training_logdir, f"{label}-{current_time}"),
               getattr(sp, "config_str", None))
    log.scalar("training_seed", training_seed, 0)

    def one_iteration(batch_size, min_snr, max_snr, double_readout, g1, g2, lr_muls):
        num_tx = num_tx_sampler()
        mcs_arr_idx = _sample_mcs(batch_size, sp.max_num_tx, mcs_arr_training_idx,
                                  mcs_training_probs, num_tx, min_num_tx, g)
        mcs_ue_mask = torch.nn.functional.one_hot(mcs_arr_idx, len(sp.mcs_index)).float()
        k = num_tx - min_num_tx
        snr_db = min_snr[k] + torch.rand(batch_size, generator=g) * (max_snr[k] - min_snr[k])
        active_dmrs = None
        if offsets is not None:
            active_dmrs = model.source._active_dmrs_mask(batch_size, num_tx, sp.max_num_tx)
            off = offsets[num_tx - 1][mcs_arr_idx]           # TF indexes by num_tx - 1
            snr_db = snr_db + (off * active_dmrs.cpu()).sum(1)
        out = model(batch_size, snr_db.to(dev), num_tx, mcs_ue_mask=mcs_ue_mask.to(dev),
                    active_dmrs=None if active_dmrs is None else active_dmrs.to(dev))
        loss_data, loss_chest = out[0], out[1]
        loss = loss_data + g1 * loss_chest if double_readout else loss_data
        if system == "hybrid" and g2 > 0.:
            loss = loss + g2 * rx.noise_var_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(params, float(clip))
        if grad_debug:
            gn = torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in params
                                if p.grad is not None))
            print(f"  [dbg] loss {loss.item():.5g}  grad_norm {gn.item():.5g}",
                  file=sys.stderr)
        if lr_muls is not None:
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(lr_muls.get(p, 1.0))
        optimizer.step()
        return out, loss

    global_iter = 0
    sched = training_schedule
    for i, num_iterations in enumerate(sched["num_iter"]):
        num_iterations = int(num_iterations)
        lr = float(sched["learning_rate"][i])
        batch_size = int(sched["batch_size"][i])
        if sched["train_tx"][i]:
            raise NotImplementedError("train_tx (trainable constellation) is not supported: "
                                      "Sionna 2.2's Constellation has no trainable flag")
        double_readout = bool(sched["double_readout"][i])
        model.cgnn.apply_multiloss = bool(sched["apply_multiloss"][i])
        w = np.atleast_1d(np.asarray(sched["weighting_double_readout"][i], dtype=np.float32))
        g1, g2 = (float(w[0]), float(w[0])) if w.size == 1 else (float(w[0]), float(w[1]))
        min_snr = [float(v) for v in sched["min_training_snr_db"][i]]
        max_snr = [float(v) for v in sched["max_training_snr_db"][i]]

        if "cgnn_steps" in sched:
            cgnn_step = int(sched["cgnn_steps"][i])
            if cgnn_step > 0:
                model.neural_rx.num_it = 1
            elif cgnn_step == 0:
                model.neural_rx.num_it = int(np.random.randint(1, sp.num_nrx_iter + 1))
            else:
                model.neural_rx.num_it = sp.num_nrx_iter
        else:
            model.neural_rx.num_it = sp.num_nrx_iter
            cgnn_step = -1

        lr_muls = lr_mul_fn(i) if lr_mul_fn is not None else None
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        t0 = time.time()
        for _ in range(num_iterations // sp.num_iter_train_save):
            for _ in range(int(sp.num_iter_train_save / step)):
                for _ in range(step):
                    out, loss = one_iteration(batch_size, min_snr, max_snr, double_readout,
                                              g1, g2, lr_muls)
                global_iter += step
                loss_data, loss_chest = out[0], out[1]
                log.scalar("Loss", loss_data.item(), global_iter)
                log.scalar("Loss Ch. Est.", loss_chest.item(), global_iter)
                log.scalar("Total Loss", loss.item(), global_iter)
                if is_mdx:
                    for j, v in enumerate(out[2]):
                        log.scalar(f"BCE rel. PerfCh {j}", torch.as_tensor(v).item(), global_iter)
                    for j, v in enumerate(out[3]):
                        log.scalar(f"CHEst {j}", torch.as_tensor(v).item(), global_iter)
                if verbose:
                    print(f"[{label}] stage {i} iter {global_iter}: loss {loss.item():.5f} "
                          f"(data {loss_data.item():.5f}, chest {loss_chest.item():.5f}) "
                          f"{(time.time() - t0) / step:.2f} s/iter", flush=True)
                    t0 = time.time()
                if weight_saving_schedule is not None and global_iter in weight_saving_schedule:
                    snap = Path(filename).with_name(
                        Path(filename).stem + f"_{global_iter}_iter.pt")
                    print(f"Saving weights after {global_iter} iterations -> {snap.name}")
                    W.save_weights(rx, snap)

            if W.all_finite(rx):
                W.save_weights(rx, filename)
            else:
                print("Warning: Model contains NaN or Inf weights, not saving.", flush=True)
                if Path(filename).exists():
                    rx.load_state_dict(torch.load(filename, map_location="cpu",
                                                  weights_only=True))

            with torch.no_grad():
                for mcs_arr_idx in mcs_arr_training_idx:
                    snr = _snr_for_eval(sp, model, eval_ebno_db_arr[mcs_arr_idx], mcs_arr_idx)
                    ev = model(batch_size, snr, num_tx=max_num_tx, mcs_arr_eval_idx=mcs_arr_idx)
                    log.scalar(f"Eval CE loss / mcs_arr_idx={mcs_arr_idx}", ev[0].item(),
                               global_iter)
                    log.scalar(f"Eval CHEst loss/ mcs_arr_idx={mcs_arr_idx}", ev[1].item(),
                               global_iter)
                    if is_mdx:
                        for j, v in enumerate(ev[2]):
                            log.scalar(f"Eval BCE rel. PerfCh {j} mcs:{mcs_arr_idx}",
                                       torch.as_tensor(v).item(), global_iter)
                        for j, v in enumerate(ev[3]):
                            log.scalar(f"Eval CHEst {j} mcs:{mcs_arr_idx}",
                                       torch.as_tensor(v).item(), global_iter)
            log.flush()

            if cgnn_step > 0:
                n = model.neural_rx.num_it
                model.neural_rx.num_it = n + 1 if n + 1 <= sp.num_nrx_iter else 1
            elif cgnn_step == 0:
                model.neural_rx.num_it = int(np.random.randint(1, sp.num_nrx_iter + 1))
    log.close()
    return global_iter
