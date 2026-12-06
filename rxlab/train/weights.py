# Derived from rxlab/_tf/utils.py (save_weights / load_weights),
# rxlab/_tf/model_weights.py (transfer_weights_from_h5, compute_lr_multipliers)
# and legacy/mdx_alan/scripts/train_neural_rx.py.
#
# Mahdi Abdollahpour (mahdi.abdollahpour@unibo.it)
# 2025

"""Weights during training (PyTorch state_dicts).

* The receiver is saved as ``<weights_dir>/<label>_weights.pt``: the full
  ``state_dict`` of the receiver, which is exactly what
  :func:`rxlab.receivers.adapters.load_receiver_weights` loads for evaluation
  (it prefers the ``.pt`` next to the TF file name).
* :func:`transfer_weights` replaces the TF ``transfer_weights_from_h5``. TF
  matched Keras variable names and skipped mismatching shapes; here a ``.pt``
  file is matched by torch key and shape, which gives the same partial
  transfer (e.g. a 1-iteration MDX into a 2-iteration one: ``_chnn.0`` loads,
  ``_chnn.1`` stays at its initial value). A TF file is loaded only when it
  fits the receiver exactly (positional, strict); otherwise convert it first
  with ``rxlab weights convert <its config> <system>`` and transfer the
  ``.pt``.
* :func:`lr_multipliers`: per-parameter gradient multipliers, ``lr_mul`` for
  transferred tensors and 1 otherwise (TF ``compute_lr_multipliers``).
"""

from __future__ import annotations

from pathlib import Path

import torch

__all__ = ["weights_file", "save_weights", "all_finite", "load_existing",
           "transfer_weights", "lr_multipliers", "copy_stage0_to_new_stages",
           "load_frozen_front_end"]


def weights_file(label, weights_dir=None) -> Path:
    from rxlab._torch import paths
    return Path(weights_dir or paths.WEIGHTS_DIR) / f"{label}_weights.pt"


def save_weights(receiver, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in receiver.state_dict().items()}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)                       # never leave a half-written file


def all_finite(module):
    return all(bool(torch.isfinite(t).all()) for t in module.state_dict().values()
               if t.is_floating_point() or t.is_complex())


def _tf_candidates(label, weights_dir):
    d = Path(weights_dir)
    return [d / f"{label}_weights", d / f"{label}_weights.h5"]


def load_existing(receiver, label, weights_dir=None, verbose=True):
    """Resume: load ``<label>_weights.pt`` (strict), else the TF file of the
    same name (positional, strict). Returns the path loaded, or None."""
    from rxlab._torch import paths
    weights_dir = Path(weights_dir or paths.WEIGHTS_DIR)
    pt = weights_file(label, weights_dir)
    if pt.exists():
        receiver.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True))
        if verbose:
            print(f"weights loaded from {pt}")
        return pt
    for p in _tf_candidates(label, weights_dir):
        if p.exists():
            n = receiver.load_tf_weights(str(p))
            if verbose:
                print(f"TF weights loaded from {p} ({n} tensors)")
            return p
    if verbose:
        print(f"weights do not exist: {pt}")
    return None


def transfer_weights(receiver, path, verbose=True):
    """Partial transfer. Returns the set of transferred state_dict keys."""
    path = Path(path)
    pt = path if path.suffix == ".pt" else path.with_name(
        (path.name[:-3] if path.name.endswith(".h5") else path.name) + ".pt")
    own = receiver.state_dict()
    if pt.exists():
        src = torch.load(pt, map_location="cpu", weights_only=True)
        hit = {k: v for k, v in src.items() if k in own and tuple(v.shape) == tuple(own[k].shape)}
        receiver.load_state_dict(hit, strict=False)
        n_par = sum(1 for k in own if k in hit)
        if verbose:
            miss = [k for k in own if k not in hit]
            print(f"transfer: {n_par}/{len(own)} tensors from {pt.name}"
                  + (f" ({len(miss)} not transferred, e.g. {miss[0]})" if miss else ""))
            if n_par == 0:
                print("*** transfer: nothing matched; the model is UNTRAINED")
        return set(hit)
    from rxlab.weights.tf_convert import TFWeightError
    try:
        receiver.load_tf_weights(str(path))
    except TFWeightError as e:
        raise TFWeightError(
            f"{path} does not fit this receiver exactly ({e}). For a partial transfer, "
            "convert it with its own config first (rxlab weights convert <config> "
            "<system>) and transfer the .pt file.") from None
    if verbose:
        print(f"transfer: all tensors from {path.name} (TF, strict)")
    # the TF loaders fill the CGNN (and a frozen ARA front end); count those
    return {k for k in own if k.startswith("_neural_rx._cgnn.") or k.startswith("_ls_est.")}


def lr_multipliers(receiver, transferred_keys, lr_mul):
    """{parameter: multiplier} for the trainable parameters."""
    out = {}
    for name, p in receiver.named_parameters():
        if p.requires_grad:
            out[p] = float(lr_mul) if name in transferred_keys else 1.0
    return out


def copy_stage0_to_new_stages(receiver, num_it):
    """MDX fine-tuning from a 1-iteration checkpoint: initialise stage i >= 1
    CHNN / LMMSE as copies of stage 0 (config ``copy_stage0_to_new_stages``)."""
    cg = receiver._neural_rx._cgnn
    n = 0
    for i in range(1, num_it):
        for dst, src in ((cg._chnn[i], cg._chnn[0]), (cg._lmmse[i], cg._lmmse[0])):
            sd = src.state_dict()
            assert set(sd) == set(dst.state_dict()), "stage layouts differ"
            dst.load_state_dict(sd)
            n += len(sd)
    assert n > 0, "copy_stage0_to_new_stages: nothing copied"
    print(f"initialised {n} stage>=1 CHNN/LMMSE tensors from stage 0")


def load_frozen_front_end(receiver, sys_parameters, weights_dir=None):
    """mdx_ablation with ablation_front_end='ara': load the pre-trained ARA
    (``ara_front_end_weights``) and freeze it."""
    from rxlab._torch import paths
    from rxlab.receivers.adapters import _candidates, _transfer_path
    weights_dir = Path(weights_dir or paths.WEIGHTS_DIR)
    p = _transfer_path(sys_parameters, weights_dir, "ara_front_end_weights")
    if p is None:
        raise FileNotFoundError("ara_front_end_weights is not set in the config")
    found = next((c for c in _candidates(p) if c.exists()), None)
    if found is None:
        raise FileNotFoundError(f"{p} not found: ARA+MDX would train on an identity-at-init "
                                "(LS/lin) front end")
    net = receiver.front_end_net
    if found.suffix == ".pt":
        net.load_state_dict(torch.load(found, map_location="cpu", weights_only=True))
    else:
        net.load_tf_weights(str(found))
    n_tr = sum(1 for q in receiver.parameters() if q.requires_grad)
    for q in receiver._ls_est.parameters():
        q.requires_grad_(False)
    print(f"ARA front end loaded from {found} and frozen: trainable tensors "
          f"{n_tr} -> {sum(1 for q in receiver.parameters() if q.requires_grad)}")
