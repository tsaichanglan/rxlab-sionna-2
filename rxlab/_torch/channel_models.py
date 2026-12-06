# Modified to support MDX & Extra features
# NTDL added in graph mode with random delay-spread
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
#
# Sionna 2.2 port (PyTorch) of rxlab/_tf/channel_models.py.

"""Channel models for performance evaluation (NTDL, DoubleTDL, multi-user CDL)."""

import numpy as np
import torch
from sionna.phy import SPEED_OF_LIGHT, Block
from sionna.phy.channel import (ApplyOFDMChannel, GenerateOFDMChannel, cir_to_ofdm_channel,
                                exp_corr_mat, subcarrier_frequencies)
from sionna.phy.channel.tr38901 import CDL
from sionna.phy.utils import uniform

from .tdl import TDL

__all__ = ["ScaledCDL", "gnb_correlation_matrix", "ue_correlation_matrix", "NTDLChannel",
           "GenerateOFDMChannel_", "MultiUserCDLChannel", "DoubleTDLChannel",
           "DatasetChannel"]


def _wrap(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


class ScaledCDL(CDL):
    """Sionna CDL with the receive-side azimuth angles scaled and translated
    (TR 38.901 Sec. 7.7.5.1)::

        phi' = mu + angle_scale * wrap(phi - mu) + aoa_offset

    mu is the power-weighted circular mean of the cluster AoAs. In uplink the
    receive side is the BS, i.e. the CDL table's AoD column (Sionna swaps them).
    With ``normalize_power=True`` the CIR is rescaled to the mean power of the
    unscaled CDL (Monte-Carlo estimate at construction).
    """

    def __init__(self, *args, angle_scale=1.0, aoa_offset_deg=0.0,
                 normalize_power=True, num_power_samples=4000, **kwargs):
        super().__init__(*args, **kwargs)
        self._power_gain = None
        if angle_scale == 1.0 and aoa_offset_deg == 0.0:
            self.angle_scale, self.aoa_offset_deg = 1.0, 0.0
            return
        if normalize_power:
            p_ref = self._mean_power(num_power_samples)
        aoa = self._aoa                                   # [C, R] rad
        p = self._powers.real.to(aoa.dtype)               # [C]
        phi_c = aoa.mean(dim=-1)
        mu = torch.atan2((p * torch.sin(phi_c)).sum(), (p * torch.cos(phi_c)).sum())
        off = float(np.deg2rad(aoa_offset_deg))
        self._aoa = _wrap(mu + angle_scale * _wrap(aoa - mu) + off)
        self._los_aoa = _wrap(mu + angle_scale * _wrap(self._los_aoa - mu) + off)
        self.angle_scale = angle_scale
        self.aoa_offset_deg = aoa_offset_deg
        if normalize_power:
            g = p_ref / self._mean_power(num_power_samples)
            self._power_gain = float(np.sqrt(g))
            print(f"  ScaledCDL(scale {angle_scale}, offset {aoa_offset_deg} "
                  f"deg): power renormalised by {10 * np.log10(g):+.2f} dB")

    def _mean_power(self, n):
        a, _ = super().__call__(n, 1, 1.0)
        return float((a.abs() ** 2).mean())

    def __call__(self, batch_size, num_time_steps, sampling_frequency):
        a, tau = super().__call__(batch_size, num_time_steps, sampling_frequency)
        if self._power_gain is not None:
            a = a * self._power_gain
        return a, tau


def gnb_correlation_matrix(num_ant, alpha):
    assert num_ant in [1, 2, 4, 8]
    exponents = {1: [0], 2: [0, 1], 4: [0, 1 / 9, 4 / 9, 1],
                 8: [0, 1 / 49, 4 / 49, 9 / 49, 16 / 49, 25 / 49, 36 / 49, 1]}[num_ant]
    row = alpha ** np.array(exponents)
    col = np.conj(row)
    # Toeplitz with first column col and first row row
    n = len(row)
    r = np.array([[row[j - i] if j >= i else col[i - j] for j in range(n)]
                  for i in range(n)])
    return torch.tensor(r, dtype=torch.complex64)


def ue_correlation_matrix(num_ant, beta):
    assert num_ant in [1, 2, 4]
    return gnb_correlation_matrix(num_ant, beta)


def _corr_levels(correlation):
    assert correlation in ["low", "medium", "high"]
    return {"low": (0., 0.), "medium": (0.9, 0.3), "high": (0.9, 0.9)}[correlation]


class GenerateOFDMChannel_:
    """GenerateOFDMChannel that forwards a ``delay_spread`` to the channel
    model (for :class:`~rxlab._torch.tdl.TDL`)."""

    def __init__(self, channel_model, resource_grid, normalize_channel=False,
                 precision=None, device=None):
        self._cir_sampler = channel_model
        self._num_ofdm_symbols = resource_grid.num_ofdm_symbols
        self._normalize_channel = normalize_channel
        self._sampling_frequency = 1. / resource_grid.ofdm_symbol_duration
        self._frequencies = subcarrier_frequencies(resource_grid.fft_size,
                                                   resource_grid.subcarrier_spacing,
                                                   precision=precision, device=device)

    def __call__(self, batch_size=None, delay_spread=None):
        h, tau = self._cir_sampler(batch_size, self._num_ofdm_symbols,
                                   self._sampling_frequency, delay_spread)
        return cir_to_ofdm_channel(self._frequencies, h, tau, self._normalize_channel)


class NTDLChannel(Block):
    """One TDL per user with a random delay spread per batch; the users are a
    random selection of the TDL instances.

    Input ``(x, no)``; output ``(y, h)`` with
    ``h: [batch, 1, num_rx_ant, num_tx, num_tx_ant, num_ofdm_symbols, fft_size]``.
    """

    def __init__(self, carrier_frequency, resource_grid, num_rx_ant=16, num_tx_ant=2,
                 max_num_tx=4, norm_channel=False, correlation="low", tdl_models=("A",),
                 delay_spread_min=10, delay_spread_max=300, doppler_shift_max=325,
                 precision=None, device=None):
        super().__init__(precision=precision, device=device)
        alpha, beta = _corr_levels(correlation)
        tdl_models = list(tdl_models)
        print(f"Loading NTDL {tdl_models} with {correlation} correlation.\n")
        self._tx_corr_mat = exp_corr_mat(beta, num_tx_ant, precision=precision, device=device)
        self._rx_corr_mat = exp_corr_mat(alpha, num_rx_ant, precision=precision, device=device)
        self._max_num_tx = max_num_tx
        self._delay_spread_min = delay_spread_min
        self._delay_spread_max = delay_spread_max
        self._doppler_shift_max = doppler_shift_max
        self._carrier_frequency = carrier_frequency
        self._tdl_models = tdl_models
        self._apply_channel = ApplyOFDMChannel(precision=precision, device=device)
        self._speed = doppler_shift_max * SPEED_OF_LIGHT / carrier_frequency
        self._num_tdls = len(tdl_models)
        if len(tdl_models) < max_num_tx:
            tdl_models = tdl_models * ((max_num_tx // len(tdl_models)) + 1)
        self._gens = []
        self._tdls = []
        for model in tdl_models:
            tdl = TDL(model, delay_spread_max * 1e-9, carrier_frequency,
                      max_speed=self._speed, num_tx_ant=num_tx_ant, num_rx_ant=num_rx_ant,
                      rx_corr_mat=self._rx_corr_mat, tx_corr_mat=self._tx_corr_mat,
                      precision=precision, device=device)
            self._tdls.append(tdl)
            self._gens.append(GenerateOFDMChannel_(tdl, resource_grid,
                                                   normalize_channel=norm_channel,
                                                   precision=precision, device=device))

    def call(self, x, no):
        batch_size, num_tx = x.shape[0], x.shape[1]
        k = len(self._gens)
        outputs = [gen(batch_size,
                       delay_spread=float(uniform([], low=self._delay_spread_min,
                                                  high=self._delay_spread_max,
                                                  dtype=self.dtype, device=self.device)) * 1e-9)
                   for gen in self._gens]
        all_outputs = torch.stack(outputs, dim=0)
        perm = torch.argsort(uniform([k], dtype=self.dtype, device=self.device))
        selected = all_outputs[perm[:num_tx]]
        h = torch.cat(list(selected.unbind(0)), dim=3)
        y = self._apply_channel(x, h, no)
        return y, h


class MultiUserCDLChannel(Block):
    """One (Scaled)CDL per user, concatenated along ``num_tx``.

    Input ``(x, no)``; output ``(y, h)``.
    """

    def __init__(self, carrier_frequency, resource_grid, ut_array, bs_array, max_num_tx=4,
                 cdl_models=("C",), delay_spread=300e-9, min_speed=0., max_speed=3.,
                 norm_channel=False, angle_scale=1.0, aoa_offsets=None,
                 precision=None, device=None):
        super().__init__(precision=precision, device=device)
        cdl_models = list(cdl_models)
        print(f"Loading multi-user CDL {cdl_models} for {max_num_tx} users.\n")
        self._max_num_tx = max_num_tx
        self._apply_channel = ApplyOFDMChannel(precision=precision, device=device)
        models = [cdl_models[i % len(cdl_models)] for i in range(max_num_tx)]
        aoa_offsets = aoa_offsets or [0.0]
        offs = [float(aoa_offsets[i % len(aoa_offsets)]) for i in range(max_num_tx)]
        if angle_scale != 1.0 or any(o != 0.0 for o in offs):
            print(f"  BS-side AoA scale {angle_scale}, offsets {offs} deg")
        self._gens = []
        for model, off in zip(models, offs):
            cdl = ScaledCDL(model=model, delay_spread=delay_spread,
                            carrier_frequency=carrier_frequency, ut_array=ut_array,
                            bs_array=bs_array, direction="uplink", min_speed=min_speed,
                            max_speed=max_speed, angle_scale=angle_scale,
                            aoa_offset_deg=off, precision=precision, device=device)
            self._gens.append(GenerateOFDMChannel(cdl, resource_grid,
                                                  normalize_channel=norm_channel,
                                                  precision=precision, device=device))

    def call(self, x, no):
        batch_size, num_tx = x.shape[0], x.shape[1]
        h = torch.cat([gen(batch_size) for gen in self._gens], dim=3)
        h = h[:, :, :, :num_tx]
        y = self._apply_channel(x, h, no)
        return y, h


class DoubleTDLChannel(Block):
    """TDL-B100 (400 Hz Doppler) and TDL-C300 (100 Hz) stacked as two users.

    Input ``(x, no)``; output ``(y, h)``.
    """

    def __init__(self, carrier_frequency, resource_grid, num_rx_ant=4, num_tx_ant=2,
                 norm_channel=False, correlation="low", precision=None, device=None):
        super().__init__(precision=precision, device=device)
        alpha, beta = _corr_levels(correlation)
        print(f"Loading DoubleTDL with {correlation} correlation.")
        tx_corr_mat = exp_corr_mat(beta, num_tx_ant, precision=precision, device=device)
        rx_corr_mat = exp_corr_mat(alpha, num_rx_ant, precision=precision, device=device)
        kw = dict(num_tx_ant=num_tx_ant, num_rx_ant=num_rx_ant, rx_corr_mat=rx_corr_mat,
                  tx_corr_mat=tx_corr_mat, precision=precision, device=device)
        tdl1 = TDL("B100", 100e-9, carrier_frequency,
                   max_speed=400 * SPEED_OF_LIGHT / carrier_frequency, **kw)
        tdl2 = TDL("C300", 300e-9, carrier_frequency,
                   max_speed=100 * SPEED_OF_LIGHT / carrier_frequency, **kw)
        self._gen_channel_1 = GenerateOFDMChannel_(tdl1, resource_grid, norm_channel,
                                                   precision=precision, device=device)
        self._gen_channel_2 = GenerateOFDMChannel_(tdl2, resource_grid, norm_channel,
                                                   precision=precision, device=device)
        self._apply_channel = ApplyOFDMChannel(precision=precision, device=device)

    def call(self, x, no):
        batch_size = x.shape[0]
        h = torch.cat([self._gen_channel_1(batch_size), self._gen_channel_2(batch_size)], dim=3)
        y = self._apply_channel(x, h, no)
        return y, h


class DatasetChannel:
    """Channel model from a TFRecord dataset (NRX ``DatasetChannel``).

    Not ported: it read the file with ``tf.data``, and no TFRecords are
    available to test a reader against. Convert the dataset once to ``.npz``
    (``a``, ``tau``) and add a reader here (design 5.2, Data).
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "DatasetChannel (TFRecord) is not ported to Sionna 2; convert the dataset "
            "to .npz and add a reader (docs/sionna2-migration-plan.md, 2.4)")
