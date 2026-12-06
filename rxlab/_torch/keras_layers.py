"""Keras-compatible layers in PyTorch (channels-last, lazily built).

The TF receivers are written with Keras layers on channels-last tensors and
let Keras infer input sizes at the first call. These modules keep both
properties, so the ported code can keep the TF reshapes unchanged:

- inputs and outputs are channels-last (``[..., H, W, C]`` for convolutions,
  ``[..., C]`` for dense layers); convolutions permute to channels-first
  internally;
- parameters are registered at construction (as ``UninitializedParameter``)
  and materialised on the first call, like Keras ``build``. Registration order
  is construction order, which matches the order of Keras ``get_weights()``,
  so pickled weight lists can be assigned by position
  (:func:`rxlab.weights.tf_convert.assign_tf_weights`).

Defaults follow Keras: ``padding="valid"``, Glorot-uniform kernels, zero
biases, LayerNorm / BatchNorm epsilon 1e-3, BatchNorm momentum 0.99.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.modules.lazy import LazyModuleMixin
from torch.nn.parameter import UninitializedBuffer, UninitializedParameter

__all__ = ["Conv3D", "GroupNormalization", "get_activation", "Dense", "Conv2D", "DepthwiseConv2D", "SeparableConv2D",
           "Conv1D", "LayerNormalization", "BatchNormalization", "keras_layers"]


def _gelu_exact(x):
    return F.gelu(x)


_ACT = {None: None, "linear": None, "relu": torch.relu, "sigmoid": torch.sigmoid,
        "tanh": torch.tanh, "gelu": _gelu_exact, "elu": F.elu, "swish": F.silu,
        "silu": F.silu, "softplus": F.softplus, "leaky_relu": F.leaky_relu,
        "softmax": lambda x: torch.softmax(x, dim=-1)}


def get_activation(a):
    """Keras activation name (or callable) -> callable or None."""
    if callable(a):
        return a
    if a not in _ACT:
        raise ValueError(f"unsupported activation {a!r}")
    return _ACT[a]


def _glorot_(w, fan_in, fan_out):
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    with torch.no_grad():
        w.uniform_(-limit, limit)


class _Lazy(LazyModuleMixin, nn.Module):
    """Base: subclasses register UninitializedParameters in __init__ and
    implement ``_materialize(in_channels)``."""

    cls_to_become = None

    def initialize_parameters(self, x, *args, **kwargs):  # LazyModuleMixin hook
        if self.has_uninitialized_params():
            with torch.no_grad():
                self._materialize(x.shape[-1], x.device, x.dtype)
                if getattr(self, "_kernel_init", None) == "zeros":   # Keras kernel_initializer
                    self.weight.zero_()

    def _new(self, shape, device, dtype):
        return torch.empty(shape, device=device, dtype=dtype)


class Dense(_Lazy):
    """Keras ``Dense``: ``y = act(x @ W + b)`` on the last axis.
    ``weight``: torch layout ``[units, in]`` (Keras kernel ``[in, units]``)."""

    def __init__(self, units, activation=None, use_bias=True, dtype=None, **_):
        super().__init__()
        self._kernel_init = _.get("kernel_initializer")
        self.units = int(units)
        self.activation = get_activation(activation)
        self.use_bias = use_bias
        self.weight = UninitializedParameter()
        self.bias = UninitializedParameter() if use_bias else None

    def _materialize(self, in_features, device, dtype):
        self.weight.materialize((self.units, in_features), device=device, dtype=dtype)
        _glorot_(self.weight, in_features, self.units)
        if self.use_bias:
            self.bias.materialize((self.units,), device=device, dtype=dtype)
            nn.init.zeros_(self.bias)

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        return self.activation(y) if self.activation is not None else y


def _same_or_valid(padding):
    padding = padding.lower()
    if padding not in ("same", "valid"):
        raise ValueError(f"padding {padding!r}")
    return padding


def _pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


def _tf_same_pad(hw, kernel, strides, dilation):
    """F.pad argument reproducing TF 'SAME' padding (extra after) for strides > 1."""
    out = []
    for n, k, st, d in zip(hw, kernel, strides, dilation):
        o = -(-n // st)
        total = max((o - 1) * st + (k - 1) * d + 1 - n, 0)
        out.append((total // 2, total - total // 2))
    (ht, hb), (wl, wr) = out
    return (wl, wr, ht, hb)


def _depthwise_shift(x, weight, bias, padding, dilation):
    """Depthwise conv (multiplier 1, stride 1) on channels-last ``[..., H, W, C]``
    as a sum of shifted products: ~8x faster than ``F.conv2d(groups=C)`` on CPU
    for the NRX/MDX grids. Padding as TF ``same`` (extra row/column after)."""
    c, _, kh, kw = weight.shape
    dh, dw = dilation
    if padding == "same":
        th, tw = dh * (kh - 1), dw * (kw - 1)
        x = F.pad(x, (0, 0, tw // 2, tw - tw // 2, th // 2, th - th // 2))
    H = x.shape[-3] - dh * (kh - 1)
    W = x.shape[-2] - dw * (kw - 1)
    wk = weight[:, 0].permute(1, 2, 0)                     # [kh, kw, C]
    out = None
    for i in range(kh):
        for j in range(kw):
            term = x[..., i * dh:i * dh + H, j * dw:j * dw + W, :] * wk[i, j]
            out = term if out is None else out.add_(term)
    if bias is not None:
        out = out + bias
    return out


class Conv2D(_Lazy):
    """Keras ``Conv2D`` on ``[..., H, W, C]``; ``weight`` is torch OIHW
    (Keras HWIO). ``groups`` as Keras ``groups``."""

    def __init__(self, filters, kernel_size, strides=1, padding="valid", dilation_rate=1,
                 activation=None, use_bias=True, groups=1, dtype=None, **_):
        super().__init__()
        self._kernel_init = _.get("kernel_initializer")
        self.filters = int(filters)
        self.kernel_size = _pair(kernel_size)
        self.strides = _pair(strides)
        self.padding = _same_or_valid(padding)
        self.dilation = _pair(dilation_rate)
        self.groups = int(groups)
        self.activation = get_activation(activation)
        self.use_bias = use_bias
        self.weight = UninitializedParameter()
        self.bias = UninitializedParameter() if use_bias else None

    def _materialize(self, in_ch, device, dtype):
        kh, kw = self.kernel_size
        self.weight.materialize((self.filters, in_ch // self.groups, kh, kw), device=device,
                                dtype=dtype)
        _glorot_(self.weight, in_ch // self.groups * kh * kw, self.filters * kh * kw)
        if self.use_bias:
            self.bias.materialize((self.filters,), device=device, dtype=dtype)
            nn.init.zeros_(self.bias)

    def forward(self, x):
        if self.kernel_size == (1, 1) and self.strides == (1, 1) and self.groups == 1:
            # pointwise on channels-last = matmul (the CPU conv path, NNPACK,
            # is ~10x slower here: the NRX pointwise convs)
            z = F.linear(x, self.weight[:, :, 0, 0], self.bias)
            return self.activation(z) if self.activation is not None else z
        if self.strides == (1, 1) and self.weight.shape[1] == 1 and \
                self.groups == self.filters == x.shape[-1]:
            z = _depthwise_shift(x, self.weight, self.bias, self.padding, self.dilation)
            return self.activation(z) if self.activation is not None else z
        lead = x.shape[:-3]
        z = x.reshape(-1, *x.shape[-3:]).permute(0, 3, 1, 2)
        pad = self.padding
        if pad == "same" and self.strides != (1, 1):
            z = F.pad(z, _tf_same_pad(z.shape[-2:], self.kernel_size, self.strides,
                                      self.dilation))
            pad = "valid"
        z = F.conv2d(z, self.weight, self.bias, self.strides, pad, self.dilation,
                     self.groups)
        z = z.permute(0, 2, 3, 1)
        z = z.reshape(*lead, *z.shape[1:])
        return self.activation(z) if self.activation is not None else z


class Conv3D(Conv2D):
    """Keras ``Conv3D`` with a depth-1 kernel ``(kh, kw, 1)`` (MDX ResBlock):
    on a depth axis of size 1 it is a 2-D convolution, so it runs as
    :class:`Conv2D` on ``[..., H, W, C]`` (fold the depth axis into the batch).
    Keras kernel ``[kh, kw, 1, in/g, out]``; torch ``weight`` OIHW."""

    def __init__(self, filters, kernel_size, strides=1, padding="valid", **kw):
        kernel_size = tuple(kernel_size)
        if len(kernel_size) != 3 or kernel_size[2] != 1:
            raise NotImplementedError("Conv3D: only (kh, kw, 1) kernels")
        strides = tuple(strides) if not isinstance(strides, int) else (strides,) * 3
        if strides[2] != 1:
            raise NotImplementedError("Conv3D: depth stride must be 1")
        super().__init__(filters, kernel_size[:2], strides[:2], padding, **kw)


class DepthwiseConv2D(_Lazy):
    """Keras ``DepthwiseConv2D`` on ``[..., H, W, C]``. ``weight``: torch
    ``[C*m, 1, kh, kw]`` (Keras ``[kh, kw, C, m]``)."""

    def __init__(self, kernel_size, strides=1, padding="valid", depth_multiplier=1,
                 dilation_rate=1, activation=None, use_bias=True, dtype=None, **_):
        super().__init__()
        self._kernel_init = _.get("kernel_initializer")
        self.kernel_size = _pair(kernel_size)
        self.strides = _pair(strides)
        self.padding = _same_or_valid(padding)
        self.depth_multiplier = int(depth_multiplier)
        self.dilation = _pair(dilation_rate)
        self.activation = get_activation(activation)
        self.use_bias = use_bias
        self.weight = UninitializedParameter()
        self.bias = UninitializedParameter() if use_bias else None

    def _materialize(self, in_ch, device, dtype):
        kh, kw = self.kernel_size
        m = self.depth_multiplier
        self.weight.materialize((in_ch * m, 1, kh, kw), device=device, dtype=dtype)
        _glorot_(self.weight, kh * kw * in_ch, kh * kw * m)
        if self.use_bias:
            self.bias.materialize((in_ch * m,), device=device, dtype=dtype)
            nn.init.zeros_(self.bias)

    def forward(self, x):
        if self.strides == (1, 1) and self.depth_multiplier == 1:
            z = _depthwise_shift(x, self.weight, self.bias, self.padding, self.dilation)
            return self.activation(z) if self.activation is not None else z
        lead = x.shape[:-3]
        z = x.reshape(-1, *x.shape[-3:]).permute(0, 3, 1, 2)
        z = F.conv2d(z, self.weight, self.bias, self.strides, self.padding, self.dilation,
                     groups=z.shape[1])
        z = z.permute(0, 2, 3, 1).reshape(*lead, *z.shape[2:], z.shape[1])
        return self.activation(z) if self.activation is not None else z


class SeparableConv2D(nn.Module):
    """Keras ``SeparableConv2D`` = depthwise (no bias) + pointwise 1x1 (bias)."""

    def __init__(self, filters, kernel_size, strides=1, padding="valid", depth_multiplier=1,
                 dilation_rate=1, activation=None, use_bias=True, dtype=None, **_):
        super().__init__()
        self._kernel_init = _.get("kernel_initializer")
        self.depthwise = DepthwiseConv2D(kernel_size, strides, padding, depth_multiplier,
                                         dilation_rate, use_bias=False)
        self.pointwise = Conv2D(filters, 1, use_bias=use_bias)
        self.activation = get_activation(activation)

    def forward(self, x):
        z = self.pointwise(self.depthwise(x))
        return self.activation(z) if self.activation is not None else z


class Conv1D(_Lazy):
    """Keras ``Conv1D`` on ``[..., L, C]``; ``weight`` torch ``[O, I/g, k]``
    (Keras ``[k, I/g, O]``)."""

    def __init__(self, filters, kernel_size, strides=1, padding="valid", dilation_rate=1,
                 activation=None, use_bias=True, groups=1, dtype=None, **_):
        super().__init__()
        self._kernel_init = _.get("kernel_initializer")
        self.filters = int(filters)
        self.kernel_size = int(kernel_size if isinstance(kernel_size, int) else kernel_size[0])
        self.strides = int(strides if isinstance(strides, int) else strides[0])
        self.padding = _same_or_valid(padding)
        self.dilation = int(dilation_rate if isinstance(dilation_rate, int)
                            else dilation_rate[0])
        self.groups = int(groups)
        self.activation = get_activation(activation)
        self.use_bias = use_bias
        self.weight = UninitializedParameter()
        self.bias = UninitializedParameter() if use_bias else None

    def _materialize(self, in_ch, device, dtype):
        k = self.kernel_size
        self.weight.materialize((self.filters, in_ch // self.groups, k), device=device,
                                dtype=dtype)
        _glorot_(self.weight, in_ch // self.groups * k, self.filters * k)
        if self.use_bias:
            self.bias.materialize((self.filters,), device=device, dtype=dtype)
            nn.init.zeros_(self.bias)

    def forward(self, x):
        lead = x.shape[:-2]
        z = x.reshape(-1, *x.shape[-2:]).transpose(1, 2)
        z = F.conv1d(z, self.weight, self.bias, self.strides, self.padding, self.dilation,
                     self.groups)
        z = z.transpose(1, 2).reshape(*lead, z.shape[2], z.shape[1])
        return self.activation(z) if self.activation is not None else z


class LayerNormalization(_Lazy):
    """Keras ``LayerNormalization`` over the last axis (``axis=-1`` only)."""

    def __init__(self, axis=-1, epsilon=1e-3, center=True, scale=True, dtype=None, **_):
        super().__init__()
        self._kernel_init = _.get("kernel_initializer")
        if axis not in (-1, [-1], (-1,)):
            raise NotImplementedError("LayerNormalization over axis != -1")
        self.epsilon = float(epsilon)
        self.weight = UninitializedParameter() if scale else None     # gamma
        self.bias = UninitializedParameter() if center else None      # beta

    def _materialize(self, c, device, dtype):
        if self.weight is not None:
            self.weight.materialize((c,), device=device, dtype=dtype)
            nn.init.ones_(self.weight)
        if self.bias is not None:
            self.bias.materialize((c,), device=device, dtype=dtype)
            nn.init.zeros_(self.bias)

    def forward(self, x):
        return F.layer_norm(x, x.shape[-1:], self.weight, self.bias, self.epsilon)


class GroupNormalization(_Lazy):
    """Keras ``GroupNormalization`` on ``[B, ..., C]`` (axis=-1): statistics
    over all non-batch axes within each group of ``C // groups`` channels.
    Weights gamma (``weight``), beta (``bias``); eps 1e-3."""

    def __init__(self, groups=32, axis=-1, epsilon=1e-3, center=True, scale=True,
                 dtype=None, **_):
        super().__init__()
        if axis != -1:
            raise NotImplementedError("GroupNormalization: axis=-1 only")
        self.groups = int(groups)
        self.epsilon = epsilon
        self.weight = UninitializedParameter() if scale else None
        self.bias = UninitializedParameter() if center else None

    def _materialize(self, c, device, dtype):
        if self.weight is not None:
            self.weight.materialize((c,), device=device, dtype=dtype)
            nn.init.ones_(self.weight)
        if self.bias is not None:
            self.bias.materialize((c,), device=device, dtype=dtype)
            nn.init.zeros_(self.bias)

    def forward(self, x):
        c = x.shape[-1]
        z = x.reshape(x.shape[0], -1, self.groups, c // self.groups)
        mean = z.mean(dim=(1, 3), keepdim=True)
        var = z.var(dim=(1, 3), keepdim=True, unbiased=False)
        z = ((z - mean) * torch.rsqrt(var + self.epsilon)).reshape(x.shape)
        if self.weight is not None:
            z = z * self.weight
        if self.bias is not None:
            z = z + self.bias
        return z


class BatchNormalization(_Lazy):
    """Keras ``BatchNormalization`` over the last axis. Keras weight order:
    gamma, beta, moving_mean, moving_variance (the last two non-trainable)."""

    def __init__(self, axis=-1, momentum=0.99, epsilon=1e-3, center=True, scale=True,
                 dtype=None, **_):
        super().__init__()
        self._kernel_init = _.get("kernel_initializer")
        if axis not in (-1, [-1], (-1,)):
            raise NotImplementedError("BatchNormalization over axis != -1")
        self.momentum = float(momentum)
        self.epsilon = float(epsilon)
        self.weight = UninitializedParameter() if scale else None
        self.bias = UninitializedParameter() if center else None
        self.register_buffer("running_mean", UninitializedBuffer())
        self.register_buffer("running_var", UninitializedBuffer())

    def _materialize(self, c, device, dtype):
        if self.weight is not None:
            self.weight.materialize((c,), device=device, dtype=dtype)
            nn.init.ones_(self.weight)
        if self.bias is not None:
            self.bias.materialize((c,), device=device, dtype=dtype)
            nn.init.zeros_(self.bias)
        self.running_mean.materialize((c,), device=device, dtype=dtype)
        self.running_var.materialize((c,), device=device, dtype=dtype)
        nn.init.zeros_(self.running_mean)
        nn.init.ones_(self.running_var)

    def forward(self, x, training=None):
        training = self.training if training is None else training
        if training:
            dims = tuple(range(x.dim() - 1))
            mean = x.mean(dim=dims)
            var = x.var(dim=dims, unbiased=False)
            with torch.no_grad():
                self.running_mean.mul_(self.momentum).add_((1 - self.momentum) * mean)
                self.running_var.mul_(self.momentum).add_((1 - self.momentum) * var)
        else:
            mean, var = self.running_mean, self.running_var
        y = (x - mean) * torch.rsqrt(var + self.epsilon)
        if self.weight is not None:
            y = y * self.weight
        if self.bias is not None:
            y = y + self.bias
        return y


def keras_layers(module: nn.Module):
    """Leaf Keras-compatible layers of ``module`` in registration order."""
    return [m for m in module.modules()
            if isinstance(m, (Dense, Conv2D, DepthwiseConv2D, Conv1D, LayerNormalization,
                              BatchNormalization, GroupNormalization))]
