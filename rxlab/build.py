"""Build an evaluable model for one receiver (was ``rxlab.legacy.runner``).

``build`` = ``Parameters`` -> :class:`SimSource` + receiver adapter ->
:class:`E2EModel`, with the eval overrides and the weight loads of the
system's recipe (:func:`rxlab.config.presets.legacy_recipe`).

Compared with the TF runner: there is no legacy repo to activate, no throw-away
``Parameters(system='dummy')`` to align a TF random stream, and no
``xla_compat`` switch. The warm-up call ``e2e(1, 1.)`` stays (``recipe.warmup``):
the Keras-compatible layers are lazy, so their parameters exist only after one
forward pass, and weights are loaded after it, as in TF. ``recipe.graph_mode`` maps to ``torch.compile``
only when asked for (``compile_mode``); the default is eager.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rxlab._nrx.eval_params import apply_eval_overrides
from rxlab.config.presets import LegacyEvalRecipe, legacy_recipe, preset
from rxlab.data.sim import SimSource
from rxlab.e2e import E2EModel
from rxlab.receivers.adapters import build_receiver, load_receiver_weights

__all__ = ["Built", "build", "set_tf32"]


@dataclass
class Built:
    e2e: E2EModel
    recipe: LegacyEvalRecipe
    sys_parameters: object
    weights: list


def set_tf32(allow: bool):
    """TF32 off by default (the TF evaluate.py did the same: MDX's LMMSE loses
    precision with it on Ampere+ GPUs). Override with MDX_ALLOW_TF32=1."""
    torch.backends.cuda.matmul.allow_tf32 = allow
    torch.backends.cudnn.allow_tf32 = allow


def build(config_name, system, eval_overrides=None, num_tx_eval=None, mcs_arr_eval_idx=0,
          verbose=True, device=None) -> Built:
    import os

    from rxlab._torch.parameters import Parameters

    set_tf32(os.environ.get("MDX_ALLOW_TF32", "0") == "1")
    spec = preset(system)
    recipe = legacy_recipe(system, "rxlab")
    params = Parameters(config_name, training=False, num_tx_eval=num_tx_eval,
                        system=spec.legacy_system)
    apply_eval_overrides(params, dict(eval_overrides or {}))

    source = SimSource(params, mcs_arr_eval_idx=mcs_arr_eval_idx)
    receiver = build_receiver(params, spec, mcs_arr_eval_idx)
    e2e = E2EModel(source, receiver)
    if device is not None:
        e2e = e2e.to(device)
    e2e.eval()
    if recipe.warmup:
        with torch.no_grad():
            e2e(1, 1.)
    weights = load_receiver_weights(receiver, recipe, params, mcs_arr_eval_idx,
                                    verbose=verbose)
    if recipe.set_num_it:
        receiver.inner._neural_rx.num_it = params.num_nrx_iter_eval
    return Built(e2e, recipe, params, weights)
