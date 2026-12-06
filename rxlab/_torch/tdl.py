#
# SPDX-FileCopyrightText: Copyright (c) 2021-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Modified (Abdollahpour, 2025): per-call ``delay_spread`` (NTDL with random
# delay spread). Sionna 2.2 port (PyTorch) of rxlab/_tf/tdl.py.
"""Tapped delay line (TDL) channel model from 3GPP TR38.901.

This is the TDL of Sionna 0.19 with one change: ``__call__`` takes a
``delay_spread`` argument, so :class:`~rxlab._torch.channel_models.NTDLChannel`
can draw a new delay spread per batch. It is ported instead of using
Sionna 2.2's ``TDL`` because 2.2 changed the defaults (LoS angle of arrival
``arccos(0.7)`` instead of ``pi/4``, ``spec_version="19.2"``), which would
change the channel the goldens were recorded on.
"""

import json
from importlib.resources import files

import numpy as np
import torch
from sionna.phy import PI, SPEED_OF_LIGHT
from sionna.phy.channel import ChannelModel
from sionna.phy.utils import expand_to_rank, flatten_last_dims, insert_dims, split_dim, uniform

from . import models

__all__ = ["TDL", "matrix_sqrt"]


def matrix_sqrt(m: torch.Tensor) -> torch.Tensor:
    """Hermitian PSD matrix square root (``sionna.utils.matrix_sqrt`` in 0.19,
    removed in Sionna 2): ``U diag(sqrt(lambda)) U^H``."""
    e, u = torch.linalg.eigh(m)
    e = torch.sqrt(torch.clamp(e, min=0)).to(m.dtype)
    return (u * e.unsqueeze(-2)) @ u.mH


_FILES = {"A": "TDL-A.json", "B": "TDL-B.json", "C": "TDL-C.json", "D": "TDL-D.json",
          "E": "TDL-E.json", "A30": "TDL-A30.json", "B100": "TDL-B100.json",
          "C300": "TDL-C300.json"}
_FIXED_DS = {"A30": 30e-9, "B100": 100e-9, "C300": 300e-9}


class TDL(ChannelModel):
    """TDL(model, delay_spread, carrier_frequency, num_sinusoids=20,
    los_angle_of_arrival=PI/4, min_speed=0., max_speed=None, num_rx_ant=1,
    num_tx_ant=1, spatial_corr_mat=None, rx_corr_mat=None, tx_corr_mat=None,
    precision=None, device=None)

    Output of ``__call__(batch_size, num_time_steps, sampling_frequency,
    delay_spread=None)``:

    a : [batch, 1, num_rx_ant, 1, num_tx_ant, num_clusters, num_time_steps], complex
    tau : [batch, 1, 1, num_clusters], float
    """

    def __init__(self, model, delay_spread, carrier_frequency, num_sinusoids=20,
                 los_angle_of_arrival=PI / 4., min_speed=0., max_speed=None,
                 num_rx_ant=1, num_tx_ant=1, spatial_corr_mat=None, rx_corr_mat=None,
                 tx_corr_mat=None, precision=None, device=None):
        super().__init__(precision=precision, device=device)
        assert model in _FILES, "Invalid TDL model"
        if model in _FIXED_DS and delay_spread != _FIXED_DS[model]:
            print(f"Warning: Delay spread is set to {_FIXED_DS[model] * 1e9:.0f}ns "
                  "with this model")
            delay_spread = _FIXED_DS[model]
        self._load_parameters(_FILES[model])

        rdt, dev = self.dtype, self.device
        self._num_rx_ant = num_rx_ant
        self._num_tx_ant = num_tx_ant
        self._carrier_frequency = torch.tensor(carrier_frequency, dtype=rdt, device=dev)
        self._num_sinusoids = int(num_sinusoids)
        self._los_angle_of_arrival = torch.tensor(los_angle_of_arrival, dtype=rdt,
                                                  device=dev)
        self._delay_spread = torch.tensor(delay_spread, dtype=rdt, device=dev)
        self._min_speed = torch.tensor(min_speed, dtype=rdt, device=dev)
        if max_speed is None:
            self._max_speed = self._min_speed
        else:
            assert max_speed >= min_speed, "min_speed cannot be larger than max_speed"
            self._max_speed = torch.tensor(max_speed, dtype=rdt, device=dev)
        self._min_doppler = self._compute_doppler(self._min_speed)
        self._max_doppler = self._compute_doppler(self._max_speed)

        alpha_const = 2. * PI / num_sinusoids * torch.arange(
            1., self._num_sinusoids + 1, 1., dtype=rdt, device=dev)
        self._alpha_const = alpha_const.reshape([1] * 7 + [num_sinusoids])

        def _sqrt(m):
            m = torch.as_tensor(m, device=dev).to(self.cdtype)
            return expand_to_rank(matrix_sqrt(m), 7, 0)

        self._spatial_corr_mat_sqrt = None
        self._rx_corr_mat_sqrt = None
        self._tx_corr_mat_sqrt = None
        if spatial_corr_mat is not None:
            self._spatial_corr_mat_sqrt = _sqrt(spatial_corr_mat)
        else:
            if rx_corr_mat is not None:
                self._rx_corr_mat_sqrt = _sqrt(rx_corr_mat)
            if tx_corr_mat is not None:
                self._tx_corr_mat_sqrt = _sqrt(tx_corr_mat)

    # -- properties ---------------------------------------------------------
    @property
    def num_clusters(self):
        return self._num_clusters

    @property
    def los(self):
        return self._los

    @property
    def k_factor(self):
        assert self._los, "This property is only available for LoS models"
        return (self._los_power / self._mean_powers[0]).real

    @property
    def delays(self):
        if self._scale_delays:
            return self._delays * self._delay_spread
        return self._delays * 1e-9

    @property
    def mean_powers(self):
        if self._los:
            mp = torch.cat([self._mean_powers[:1] + self._los_power, self._mean_powers[1:]])
        else:
            mp = self._mean_powers
        return mp.real

    @property
    def mean_power_los(self):
        assert self._los, "This property is only available for LoS models"
        return self._los_power.real

    @property
    def delay_spread(self):
        return self._delay_spread

    @delay_spread.setter
    def delay_spread(self, value):
        if self._scale_delays:
            self._delay_spread = value
        else:
            print("Warning: The delay spread cannot be set with this model")

    # -- sampling -------------------------------------------------------------
    def __call__(self, batch_size, num_time_steps, sampling_frequency, delay_spread=None):
        # As in the TF code: a per-call delay spread replaces the stored one.
        # The TF code assigned it even when None; here None keeps the stored
        # value (the TF behaviour for None was a crash in delays * None).
        if self._scale_delays:
            if delay_spread is not None:
                self._delay_spread = torch.as_tensor(delay_spread, dtype=self.dtype,
                                                     device=self.device)
        elif delay_spread is not None:
            print("Warning: The delay spread cannot be set with this model")

        rdt, dev = self.dtype, self.device
        ns, nc = self._num_sinusoids, self._num_clusters
        sample_times = torch.arange(num_time_steps, dtype=rdt, device=dev) / sampling_frequency
        sample_times = insert_dims(sample_times, 6, 0).unsqueeze(-1)

        doppler = uniform([batch_size, 1, 1, 1, 1, 1, 1, 1],
                          low=float(self._min_doppler), high=float(self._max_doppler),
                          dtype=rdt, device=dev)
        theta = uniform([batch_size, 1, 1, 1, 1, nc, 1, ns],
                        low=-PI / ns, high=PI / ns, dtype=rdt, device=dev)
        alpha = self._alpha_const + theta
        phi = uniform([batch_size, 1, self._num_rx_ant, 1, self._num_tx_ant, nc, 1, ns],
                      low=-PI, high=PI, dtype=rdt, device=dev)

        argument = doppler * sample_times * torch.cos(alpha) + phi
        h = torch.complex(torch.cos(argument), torch.sin(argument))
        h = (1. / np.sqrt(ns)) * h.sum(dim=-1)
        mean_powers = insert_dims(self._mean_powers, 5, 0).unsqueeze(-1)
        h = torch.sqrt(mean_powers) * h

        if self._los:
            phi_0 = uniform([batch_size, 1, 1, 1, 1, 1, 1], low=-PI, high=PI,
                            dtype=rdt, device=dev)
            doppler = doppler.squeeze(-1)
            sample_times = sample_times.squeeze(-1)
            arg_spec = doppler * sample_times * torch.cos(self._los_angle_of_arrival) + phi_0
            h_spec = torch.complex(torch.cos(arg_spec), torch.sin(arg_spec))
            h = torch.cat([h_spec * torch.sqrt(self._los_power) + h[:, :, :, :, :, :1, :],
                           h[:, :, :, :, :, 1:, :]], dim=5)

        if self._scale_delays:
            delays = self._delays * self._delay_spread
        else:
            delays = self._delays * 1e-9
        delays = insert_dims(delays, 3, 0).expand(batch_size, 1, 1, -1)

        if self._spatial_corr_mat_sqrt is not None:
            h = h.permute(0, 1, 3, 5, 6, 2, 4)
            h = flatten_last_dims(h, 2).unsqueeze(-1)
            h = (self._spatial_corr_mat_sqrt @ h).squeeze(-1)
            h = split_dim(h, [self._num_rx_ant, self._num_tx_ant], h.dim() - 1)
            h = h.permute(0, 1, 5, 2, 6, 3, 4)
        elif self._rx_corr_mat_sqrt is not None or self._tx_corr_mat_sqrt is not None:
            h = h.permute(0, 1, 3, 5, 6, 2, 4)
            if self._rx_corr_mat_sqrt is not None:
                h = self._rx_corr_mat_sqrt @ h
            if self._tx_corr_mat_sqrt is not None:
                h = h @ self._tx_corr_mat_sqrt
            h = h.permute(0, 1, 5, 2, 6, 3, 4)

        return h.detach(), delays.detach()

    def _compute_doppler(self, speed):
        """Maximum radian Doppler frequency 2 pi v / c f_c."""
        return 2. * PI * speed / SPEED_OF_LIGHT * self._carrier_frequency

    def _load_parameters(self, fname):
        with files(models).joinpath(fname).open() as f:
            params = json.load(f)
        dev = self.device
        self._los = bool(params["los"])
        self._scale_delays = bool(params["scale_delays"])
        self._num_clusters = int(params["num_clusters"])
        delays = torch.tensor(params["delays"], dtype=self.dtype, device=dev)
        mean_powers = torch.tensor(np.power(10.0, np.array(params["powers"]) / 10.0),
                                   device=dev).to(self.cdtype)
        if self._los:
            self._los_power = mean_powers[0]
            mean_powers = mean_powers[1:]
            delays = delays[1:]
            norm = mean_powers.sum() + self._los_power
            self._los_power = self._los_power / norm
            mean_powers = mean_powers / norm
        else:
            mean_powers = mean_powers / mean_powers.sum()
        self._delays = delays
        self._mean_powers = mean_powers
