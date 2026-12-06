# Derived from legacy/mdx_alan/scripts/train_neural_rx.py.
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

"""Train a receiver from a config (``rxlab train``).

    rxlab train nrx_large_var_mcs_64qam_masking.cfg nrx
    rxlab train cdl_16x8_mu_mdxtrain.cfg mdx --device cuda
    rxlab train hybrid_16x8_mu.cfg hybrid --iters 2000 --out-dir /tmp/w

What the TF ``train_neural_rx.py`` did, in the same order:

1. ``Parameters(config, system, training=True)``; build the training model and
   run it once (creates the lazy layers).
2. ``transfer_weights_path`` set and present -> partial transfer
   (:func:`rxlab.train.weights.transfer_weights`); otherwise resume from
   ``<label>_weights.pt`` (or the TF file of that name) if it exists.
3. ``copy_stage0_to_new_stages``; for ``mdx_ablation`` with the ARA front end,
   load ``ara_front_end_weights`` and freeze it.
4. :func:`rxlab.train.loop.training_loop`; weights go to
   ``<out_dir>/<label>_weights.pt``, which evaluation loads directly.

Differences: the seed is ``--seed`` (TF drew a random one and ignored
``-seed``; the default here is also random, and it is logged); weights are
PyTorch state_dicts; ``MDX_SNAPSHOT_EVERY`` works as before. ``--iters``,
``--batch-size``, ``--save-every`` and ``--log-every`` override the schedule for
short runs.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

__all__ = ["train", "main"]


def train(config_name, system, seed=None, device=None, out_dir=None, logdir=None,
          iters=None, batch_size=None, save_every=None, log_every=None, verbose=True):
    from rxlab._torch import paths
    from rxlab._torch.parameters import Parameters
    from rxlab.eval.evaluator import seed_all
    from rxlab.receivers.adapters import _candidates, _transfer_path
    from rxlab.train import weights as W
    from rxlab.train.loop import training_loop
    from rxlab.train.model import TrainModel

    if seed is None:
        seed = int(np.random.randint(0, 2**31 - 1))
    seed_all(seed)
    dev = torch.device(device) if device else torch.device("cpu")
    sp = Parameters(config_name, system=system, training=True)
    sched = {k: list(v) for k, v in sp.training_schedule.items()}
    if iters is not None:
        sched["num_iter"] = [int(iters)] * len(sched["num_iter"])
    if batch_size is not None:
        sched["batch_size"] = [int(batch_size)] * len(sched["batch_size"])
    if save_every is not None:
        sp.num_iter_train_save = int(save_every)
    if log_every is not None:
        sp.num_iter_step = int(log_every)
    step = int(getattr(sp, "num_iter_step", 100))
    if sp.num_iter_train_save % step:
        raise ValueError(f"num_iter_train_save ({sp.num_iter_train_save}) must be a multiple "
                         f"of num_iter_step ({step})")

    label = sp.label
    out_dir = Path(out_dir or paths.WEIGHTS_DIR)
    filename = W.weights_file(label, out_dir)
    logdir = logdir or os.path.join(os.path.dirname(paths.ROOT), "logs", "train")

    model = TrainModel(sp, system).to(dev)
    model.eval()
    with torch.no_grad():                   # build the lazy layers (TF: sys_training(1, 1.))
        model(1, 1.)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{system}: {n_par} parameters in "
          f"{sum(1 for _ in model.receiver.parameters())} tensors")

    rx = model.receiver
    transferred = None
    tw = getattr(sp, "transfer_weights_path", None)
    if tw:
        p = _transfer_path(sp, Path(paths.WEIGHTS_DIR))
        found = next((c for c in _candidates(p) if c.exists()), None)
        if found is not None:
            print("\nTransfer weights exist - transferring.")
            transferred = W.transfer_weights(rx, found)
        else:
            print(f"\nTransfer weights path specified but does not exist: {p}")
    if transferred is None:
        W.load_existing(rx, label, out_dir)

    if transferred is not None and getattr(sp, "copy_stage0_to_new_stages", False):
        W.copy_stage0_to_new_stages(rx, sp.num_nrx_iter)
    if system == "mdx_ablation" and getattr(sp, "ablation_front_end", "lsnn") == "ara":
        W.load_frozen_front_end(rx, sp)

    lr_mul_fn = None
    if transferred is not None and hasattr(sp, "lr_mul"):
        def lr_mul_fn(i):
            return W.lr_multipliers(rx, transferred, sp.lr_mul[i])

    snap_sched = None
    snap = os.environ.get("MDX_SNAPSHOT_EVERY")
    if snap:
        n_total = int(sched["num_iter"][0])
        snap_sched = list(range(int(snap), n_total + 1, int(snap)))
        print(f"snapshot schedule: {snap_sched}")

    training_loop(model, label=label, filename=filename, training_logdir=logdir,
                  training_seed=seed, training_schedule=sched,
                  eval_ebno_db_arr=sp.eval_ebno_db_arr, min_num_tx=sp.min_num_tx,
                  max_num_tx=sp.max_num_tx, sys_parameters=sp,
                  mcs_arr_training_idx=list(range(len(sp.mcs_index))),
                  mcs_training_snr_db_offset=getattr(sp, "mcs_training_snr_db_offset", None),
                  mcs_training_probs=getattr(sp, "mcs_training_probs", None),
                  weight_saving_schedule=snap_sched, lr_mul_fn=lr_mul_fn, device=dev,
                  verbose=verbose)
    return filename


def main(argv=None):
    a = argparse.ArgumentParser(prog="rxlab train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("config")
    a.add_argument("system", help="nrx | mdx | mdx_ablation | hybrid")
    a.add_argument("--seed", type=int, default=None)
    a.add_argument("--device", default=None, help="cpu (default), cuda, cuda:1, ...")
    a.add_argument("--out-dir", default=None, help="where <label>_weights.pt is written "
                   "and resumed from (default: the weights directory)")
    a.add_argument("--logdir", default=None, help="default: <repo>/logs/train")
    a.add_argument("--iters", type=int, default=None, help="num_iter of every stage")
    a.add_argument("--batch-size", type=int, default=None)
    a.add_argument("--save-every", type=int, default=None, help="num_iter_train_save")
    a.add_argument("--log-every", type=int, default=None, help="num_iter_step")
    args = a.parse_args(argv)
    train(args.config, args.system, seed=args.seed, device=args.device, out_dir=args.out_dir,
          logdir=args.logdir, iters=args.iters, batch_size=args.batch_size,
          save_every=args.save_every, log_every=args.log_every)


if __name__ == "__main__":
    main()
