"""Convert TF/Keras weights (pickled ``get_weights()`` lists, Keras h5 files)
to the PyTorch modules of :mod:`rxlab._torch`.

Keras orders a model's weights as ``trainable_weights + non_trainable_weights``,
each gathered depth-first: a layer's own variables first, then its sublayers'
in tracking (attribute) order. The torch ports register their modules in the
same attribute order and use :mod:`rxlab._torch.keras_layers`, so
:func:`keras_order` reproduces that order, and :func:`assign_tf_weights` copies
the arrays in with the layout change of each layer type:

=================  ==========================  =========================
layer              Keras kernel                torch weight
=================  ==========================  =========================
Dense              ``[in, out]``               ``[out, in]``
Conv2D             ``[kh, kw, in/g, out]``     ``[out, in/g, kh, kw]``
DepthwiseConv2D    ``[kh, kw, C, m]``          ``[C*m, 1, kh, kw]``
Conv1D             ``[k, in/g, out]``          ``[out, in/g, k]``
Conv3D (depth 1)   ``[kh, kw, 1, in/g, out]``  ``[out, in/g, kh, kw]``
=================  ==========================  =========================

Everything else (biases, LayerNorm/BatchNorm vectors, bare variables) keeps
its shape. The assignment is strict: the number of arrays must equal the number
of slots and every shape must match after the layout change, so a wrong
architecture fails instead of loading partly (the TF h5 by-name load skipped
mismatching layers silently).

Modules holding bare ``tf.Variable``-style parameters (``nn.Parameter`` set
directly on a non-Keras module) are covered: a module's own parameters come
before its children's, as in Keras. Non-trainable state is a module's buffers
listed in its ``_keras_nontrainable`` attribute, plus BatchNorm statistics.

This module does not import TensorFlow; h5 files are read with ``h5py``.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn

__all__ = ["keras_order", "assign_tf_weights", "read_tf_weights", "h5_layer_weights",
           "load_tf_weights_into", "TFWeightError"]


class TFWeightError(RuntimeError):
    pass


def _kind(module, name):
    from rxlab._torch import keras_layers as kl
    if name != "weight":
        return "plain"
    if isinstance(module, kl.Dense):
        return "dense"
    if isinstance(module, kl.DepthwiseConv2D):
        return "depthwise"
    if isinstance(module, kl.Conv3D):
        return "conv3d"
    if isinstance(module, kl.Conv2D):
        return "conv2d"
    if isinstance(module, kl.Conv1D):
        return "conv1d"
    return "plain"


def keras_order(module: nn.Module):
    """[(qualified name, tensor, kind)] in Keras ``get_weights()`` order."""
    from rxlab._torch import keras_layers as kl
    trainable, nontrainable, seen = [], [], set()

    def visit(m, prefix):
        for name, p in m.named_parameters(recurse=False):
            if p is None or id(p) in seen:
                continue
            seen.add(id(p))
            trainable.append((prefix + name, p, _kind(m, name)))
        bufs = list(getattr(m, "_keras_nontrainable", ()))
        if isinstance(m, kl.BatchNormalization):
            bufs = ["running_mean", "running_var"]
        for name in bufs:
            b = getattr(m, name)
            if id(b) not in seen:
                seen.add(id(b))
                nontrainable.append((prefix + name, b, "plain"))
        for cname, child in m.named_children():
            visit(child, prefix + cname + ".")

    visit(module, "")
    return trainable + nontrainable


def _to_torch_layout(a: np.ndarray, kind: str) -> np.ndarray:
    if kind == "dense":
        return a.T
    if kind == "conv2d":
        return a.transpose(3, 2, 0, 1)
    if kind == "depthwise":
        kh, kw, c, m = a.shape
        return a.reshape(kh, kw, c * m).transpose(2, 0, 1)[:, None]
    if kind == "conv1d":
        return a.transpose(2, 1, 0)
    if kind == "conv3d":       # depth-1 kernel, run as Conv2D
        if a.shape[2] != 1:
            raise TFWeightError(f"Conv3D kernel {a.shape}: depth must be 1")
        return a[:, :, 0].transpose(3, 2, 0, 1)
    return a


def assign_tf_weights(module: nn.Module, arrays, strict=True):
    """Copy Keras-ordered ``arrays`` into ``module``. Returns the number of
    tensors assigned. The module must be built (lazy layers materialised)."""
    slots = keras_order(module)
    uninit = [n for n, t, _ in slots if isinstance(t, nn.parameter.UninitializedTensorMixin)]
    if uninit:
        raise TFWeightError(f"{type(module).__name__} is not built (run one forward "
                            f"pass first); uninitialised: {uninit[:3]} ...")
    if strict and len(slots) != len(arrays):
        raise TFWeightError(f"{type(module).__name__}: {len(arrays)} TF arrays for "
                            f"{len(slots)} torch tensors")
    with torch.no_grad():
        for (name, t, kind), a in zip(slots, arrays):
            a = _to_torch_layout(np.asarray(a), kind)
            if tuple(a.shape) != tuple(t.shape):
                if a.size == t.numel() and (a.ndim == 0 or t.dim() == 0 or a.size == 1):
                    a = a.reshape(t.shape)
                else:
                    raise TFWeightError(f"{name}: TF shape {a.shape} (as torch, {kind}) "
                                        f"!= torch {tuple(t.shape)}")
            # ascontiguousarray makes 0-d arrays 1-d: reshape back
            t.copy_(torch.as_tensor(np.ascontiguousarray(a), dtype=t.dtype).reshape(t.shape))
    return min(len(slots), len(arrays))


def h5_layer_weights(path, layer=None):
    """Arrays of a Keras h5 weights file, per top-level layer, in each layer's
    ``weights`` order (the ``weight_names`` attributes).

    Returns ``{layer_name: [arrays]}``, or the list of one layer."""
    import h5py
    out = {}
    with h5py.File(path, "r") as f:
        g = f["model_weights"] if "model_weights" in f else f
        names = [n.decode() if isinstance(n, bytes) else n for n in g.attrs["layer_names"]]
        for ln in names:
            wn = [n.decode() if isinstance(n, bytes) else n
                  for n in g[ln].attrs.get("weight_names", [])]
            out[ln] = [np.asarray(g[ln][w]) for w in wn]
    if layer is not None:
        return out[layer]
    return out


def read_tf_weights(path):
    """Arrays of a TF weight file: a pickled ``get_weights()`` list (no
    extension) or a Keras h5 file (``{layer: [arrays]}``)."""
    p = Path(path)
    if p.suffix == ".h5":
        return h5_layer_weights(p)
    with open(p, "rb") as f:
        return pickle.load(f)


def load_tf_weights_into(module: nn.Module, path, h5_layer=None):
    """Load a TF weight file into ``module`` (strict). For h5 files, the arrays
    of ``h5_layer`` are used; with ``h5_layer=None`` the file must have exactly
    one layer with weights."""
    w = read_tf_weights(path)
    if isinstance(w, dict):
        if h5_layer is None:
            with_w = {k: v for k, v in w.items() if v}
            if len(with_w) != 1:
                raise TFWeightError(f"{path}: layers with weights {list(with_w)}; "
                                    "pass h5_layer")
            w = next(iter(with_w.values()))
        else:
            w = w[h5_layer]
    return assign_tf_weights(module, w)
