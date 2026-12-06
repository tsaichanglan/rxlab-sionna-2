"""Unified-Transformer channel estimator (SoftBank, arXiv:2508.17960).

Sionna 2.2 port (PyTorch) of rxlab/_tf/transformer_estimator.py; see that
module for the architecture notes and the two deliberate deviations from the
paper (input is the LS+linear estimate; residual, zero-initialised read-out).

    Reshape -> Dense (per-RE embedding) -> + Positional Embedding
    -> [ LayerNorm -> MHA -> (+skip) -> LayerNorm -> MLP -> (+skip) ] x L
    -> LayerNorm -> MLP -> Dense -> Reshape

One token per resource element, one RB (12 x 14 = 168 tokens) per sequence,
antennas folded into the batch.

Weights follow Keras ``get_weights()`` order so TF weights load by position:
the network's own ``pos_embedding`` first, then embed, blocks, ln_out,
mlp_out, proj. :class:`MultiHeadAttention` keeps the Keras ``EinsumDense``
kernel layouts (query/key/value ``[d, heads, key_dim]``, output
``[heads, key_dim, d]``) so they need no transposes.
"""

import math

import torch
from sionna.phy.nr import PUSCHLSChannelEstimator
from torch import nn

from .err_var import MeasuredErrVarMixin
from .keras_layers import Dense, LayerNormalization


class MultiHeadAttention(nn.Module):
    """Keras ``MultiHeadAttention`` (self-attention use, no mask, dropout 0)."""

    def __init__(self, d_model, num_heads, key_dim):
        super().__init__()
        self._h, self._k = int(num_heads), int(key_dim)
        d, h, k = int(d_model), self._h, self._k

        def kernel(*shape, fan_in, fan_out):
            w = torch.empty(shape)
            lim = math.sqrt(6.0 / (fan_in + fan_out))
            return nn.Parameter(w.uniform_(-lim, lim))

        # Keras order: query, key, value, output (kernel, bias each)
        self.query_kernel = kernel(d, h, k, fan_in=d, fan_out=h * k)
        self.query_bias = nn.Parameter(torch.zeros(h, k))
        self.key_kernel = kernel(d, h, k, fan_in=d, fan_out=h * k)
        self.key_bias = nn.Parameter(torch.zeros(h, k))
        self.value_kernel = kernel(d, h, k, fan_in=d, fan_out=h * k)
        self.value_bias = nn.Parameter(torch.zeros(h, k))
        self.output_kernel = kernel(h, k, d, fan_in=h * k, fan_out=d)
        self.output_bias = nn.Parameter(torch.zeros(d))

    def forward(self, query, value):
        q = torch.einsum("btd,dhk->bthk", query, self.query_kernel) + self.query_bias
        kk = torch.einsum("btd,dhk->bthk", value, self.key_kernel) + self.key_bias
        v = torch.einsum("btd,dhk->bthk", value, self.value_kernel) + self.value_bias
        # [b, h, t, k]; Keras scales the query by 1/sqrt(key_dim)
        o = nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), kk.transpose(1, 2), v.transpose(1, 2))
        o = o.transpose(1, 2)                                          # [b, t, h, k]
        return torch.einsum("bthk,hkd->btd", o, self.output_kernel) + self.output_bias


class TransformerBlock(nn.Module):
    """Pre-norm block: LN -> MHA -> +skip -> LN -> MLP -> +skip (Fig. 1)."""

    def __init__(self, d_model, num_heads, mlp_ratio=2, dropout=0.0, **kwargs):
        super().__init__()
        self._ln1 = LayerNormalization(epsilon=1e-6)
        self._mha = MultiHeadAttention(d_model, num_heads, max(d_model // num_heads, 1))
        self._ln2 = LayerNormalization(epsilon=1e-6)
        self._mlp = nn.Sequential(Dense(d_model * mlp_ratio, activation="gelu"),
                                  Dense(d_model))

    def forward(self, x):
        h = self._ln1(x)
        x = x + self._mha(h, h)
        return x + self._mlp(self._ln2(x))


class UnifiedTransformerNet(nn.Module):
    """Paper Fig. 1. Input/output [N, T, 2] with T = tokens per RB (168)."""

    def __init__(self, num_tokens, d_model=64, num_layers=2, num_heads=4, mlp_ratio=2,
                 zero_init=True, **kwargs):
        super().__init__()
        pos = torch.empty(1, num_tokens, d_model)
        nn.init.trunc_normal_(pos, std=0.02, a=-0.04, b=0.04)          # Keras TruncatedNormal
        self._pos = nn.Parameter(pos)
        # no LayerNorm before the embedding (paper Sec. III-A)
        self._embed = Dense(d_model)
        self._blocks = nn.ModuleList([TransformerBlock(d_model, num_heads, mlp_ratio)
                                      for _ in range(num_layers)])
        self._ln_out = LayerNormalization(epsilon=1e-6)
        self._mlp_out = Dense(d_model, activation="gelu")
        self._proj = Dense(2, kernel_initializer="zeros" if zero_init else None)

    def forward(self, x):
        z = self._embed(x) + self._pos
        for b in self._blocks:
            z = b(z)
        z = self._proj(self._mlp_out(self._ln_out(z)))
        return x + z                      # residual; zero-init => identity

    def load_tf_weights(self, path):
        from rxlab.weights.tf_convert import load_tf_weights_into
        return load_tf_weights_into(self, path)


class TransformerChannelEstimator(MeasuredErrVarMixin, PUSCHLSChannelEstimator):
    """LS + linear interpolation refined by the unified Transformer
    (systems ``baseline_tfm_*``); same role as ARAChannelEstimator."""

    def __init__(self, resource_grid, dmrs_length, dmrs_additional_position,
                 num_cdm_groups_without_data, d_model=64, num_layers=2, num_heads=4,
                 sc_per_rb=12, **kwargs):
        super().__init__(resource_grid=resource_grid, dmrs_length=dmrs_length,
                         dmrs_additional_position=dmrs_additional_position,
                         num_cdm_groups_without_data=num_cdm_groups_without_data,
                         interpolation_type="lin", **kwargs)
        self._init_err_var_geometry(resource_grid)
        rg = resource_grid
        self._num_sym = int(rg.num_ofdm_symbols)
        self._num_sub = int(rg.num_effective_subcarriers)
        self._sc_per_rb = int(sc_per_rb)
        assert self._num_sub % self._sc_per_rb == 0, (
            f"num_effective_subcarriers ({self._num_sub}) must be a multiple "
            f"of sc_per_rb ({self._sc_per_rb})")
        self._num_rb = self._num_sub // self._sc_per_rb
        self._tokens = self._sc_per_rb * self._num_sym       # 12 x 14 = 168
        self._tfm = UnifiedTransformerNet(self._tokens, d_model=d_model, num_layers=num_layers,
                                          num_heads=num_heads).to(self.device)

    def _to_tokens(self, h_hat):
        """[B,R,A,T,S,sym,sub] complex -> [N, tokens, 2] float."""
        shp = h_hat.shape
        x = h_hat.reshape(*shp[:6], self._num_rb, self._sc_per_rb)
        x = x.permute(0, 1, 2, 3, 4, 6, 5, 7).reshape(-1, self._tokens)
        return torch.stack([x.real, x.imag], dim=-1), shp

    def _from_tokens(self, z, shp):
        c = torch.complex(z[..., 0], z[..., 1])
        x = c.reshape(*shp[:5], self._num_rb, self._num_sym, self._sc_per_rb)
        return x.permute(0, 1, 2, 3, 4, 6, 5, 7).reshape(shp)

    def _denoise(self, h_hat):
        z, shp = self._to_tokens(h_hat)
        return self._from_tokens(self._tfm(z), shp).to(h_hat.dtype)

    def call(self, y, no):
        h_hat, err_var = super().call(y, no)
        return self._denoise(h_hat), self._replace_err_var(err_var)
