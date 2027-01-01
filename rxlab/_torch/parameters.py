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
#
# Sionna 2.2 port (PyTorch) of rxlab/_tf/parameters.py.

"""Simulation parameters read from a ``.cfg`` file (NRX ``Parameters``).

Same attributes and the same ``re_init`` overrides as the TF version. The
config values are Python expressions; the only TF object the configs use is
``tf.float32`` (``nrx_dtype``), which evaluates to ``torch.float32`` here.
"""

import configparser
import types
from os.path import exists, isabs

import numpy as np
import torch
from sionna.phy.channel import AWGN, OFDMChannel
from sionna.phy.channel.tr38901 import TDL, UMa, UMi, PanelArray
from sionna.phy.mimo import StreamManagement
from sionna.phy.nr import (CarrierConfig, PUSCHConfig, PUSCHDMRSConfig, PUSCHPilotPattern,
                           PUSCHTransmitter, TBConfig)

from . import paths as _paths
from .channel_models import (DatasetChannel, DoubleTDLChannel, MultiUserCDLChannel,
                             NTDLChannel, ScaledCDL)

__all__ = ["Parameters", "COV_SYSTEMS"]

# what the configs may refer to in their expressions
_CFG_NAMESPACE = {"tf": types.SimpleNamespace(float32=torch.float32, float64=torch.float64,
                                              complex64=torch.complex64),
                  "np": np, "torch": torch}

# systems whose receivers need the covariance matrices
COV_SYSTEMS = ("baseline_lmmse_kbest", "baseline_lmmse_lmmse",
               "baseline_multistage_lmmse", "baseline_multistage_kbest",
               "baseline_multistage_oampnet", "baseline_multistage_oampep",
               "baseline_dct_lmmse", "baseline_dct_kbest",
               "baseline_genie_da_lmmse")


def _cfg_eval(s):
    return eval(s, dict(_CFG_NAMESPACE))  # noqa: S307 (trusted repo configs)


class Parameters:
    r"""Simulation parameters.

    Parameters
    ----------
    config_name : str
        Name of the config file in ``paths.CONFIG_DIR``.
    system : str
        Receiver (``"mdx"``, ``"nrx"``, ``"baseline_<est>_<det>"``, ...);
        ``"dummy"`` stops after reading the config.
    training : bool
        If True, training parameters are used; otherwise the ``*_eval`` ones.
    verbose : bool
    compute_cov : bool
        If True, the UMi channel is used (covariance computation).
    num_tx_eval : int or None
        Limit evaluation to the first ``num_tx_eval`` DMRS port sets.
    """

    def __init__(self, config_name, system="dummy", training=False, verbose=False,
                 compute_cov=False, num_tx_eval=None):
        assert isinstance(verbose, bool), "verbose must be bool."
        assert isinstance(training, bool), "training must be bool."
        assert isinstance(config_name, str), "config_name must be str."
        assert isinstance(system, str), "system must be str."
        assert isinstance(compute_cov, bool), "compute_cov must be bool."
        self.system = system

        fn = f"{_paths.CONFIG_DIR}/{config_name}"
        if not exists(fn):
            raise FileNotFoundError(f"Unknown config file {fn}.")
        config = configparser.RawConfigParser()
        config.read(fn)

        self.config_str = ""
        for section in config.sections():
            s = f"\n---- {section} ----- "
            self.config_str += s + "<br />"
            if verbose:
                print(s)
            for option in config.options(section):
                value = _cfg_eval(config.get(section, option))
                setattr(self, f"{option}", value)
                s = f"{option}: {value}"
                self.config_str += s + "<br />"
                if verbose:
                    print(s)

        self._training = training
        self._verbose = verbose
        self._compute_cov = compute_cov
        self._num_tx_eval = num_tx_eval
        self.re_init(training, verbose, compute_cov, num_tx_eval)

    def re_init(self, training=None, verbose=None, compute_cov=None, num_tx_eval=None,
                n_size_bwp_eval=None, batch_size_eval=None, batch_size_eval_small=None,
                max_ut_velocity_eval=None, min_ut_velocity_eval=None,
                channel_norm_eval=None, channel_type_eval=None, tdl_models=None):
        if training is None:
            training = self._training
        if verbose is None:
            verbose = self._verbose
        if compute_cov is None:
            compute_cov = self._compute_cov
        if num_tx_eval is None:
            num_tx_eval = self._num_tx_eval
        self._training_mode = training

        if n_size_bwp_eval is not None:
            self.n_size_bwp_eval = n_size_bwp_eval
        if batch_size_eval is not None:
            self.batch_size_eval = batch_size_eval
        if batch_size_eval_small is not None:
            self.batch_size_eval_small = batch_size_eval_small
        if max_ut_velocity_eval is not None:
            self.max_ut_velocity_eval = max_ut_velocity_eval
        if min_ut_velocity_eval is not None:
            self.min_ut_velocity_eval = min_ut_velocity_eval
        if channel_norm_eval is not None:
            self.channel_norm_eval = channel_norm_eval

        # inference: the *_eval parameters replace the training ones
        if not training:
            self.channel_type = self.channel_type_eval
            self.n_size_bwp = self.n_size_bwp_eval
            self.max_ut_velocity = self.max_ut_velocity_eval
            self.min_ut_velocity = self.min_ut_velocity_eval
            self.channel_norm = self.channel_norm_eval
            self.cfo_offset_ppm = self.cfo_offset_ppm_eval
            self.tfrecord_filename = self.tfrecord_filename_eval
            if self.channel_type == "Dataset":
                self.random_subsampling = self.random_subsampling_eval

        if self.system == "dummy":
            return

        # ----- PUSCH configurations -----
        carrier_config = CarrierConfig(
            n_cell_id=self.n_cell_id,
            cyclic_prefix=self.cyclic_prefix,
            subcarrier_spacing=int(self.subcarrier_spacing / 1e3),
            n_size_grid=self.n_size_bwp,
            n_start_grid=self.n_start_grid,
            slot_number=self.slot_number,
            frame_number=self.frame_number)

        pusch_dmrs_config = PUSCHDMRSConfig(
            config_type=self.dmrs_config_type,
            type_a_position=self.dmrs_type_a_position,
            additional_position=self.dmrs_additional_position,
            length=self.dmrs_length,
            dmrs_port_set=self.dmrs_port_sets[0],
            n_scid=self.n_scid,
            num_cdm_groups_without_data=self.num_cdm_groups_without_data)

        mcs_list = self.mcs_index
        self.pusch_configs = []   # [MCS][UE]
        for mcs_list_idx, mcs_index in enumerate(mcs_list):
            self.pusch_configs.append([])
            tb_config = TBConfig(mcs_index=mcs_index, mcs_table=self.mcs_table,
                                 channel_type="PUSCH")
            kw = dict(carrier_config=carrier_config, pusch_dmrs_config=pusch_dmrs_config,
                      tb_config=tb_config, num_antenna_ports=self.num_antenna_ports,
                      symbol_allocation=self.symbol_allocation,
                      mapping_type=self.dmrs_mapping_type)
            if self.num_antenna_ports > 1:
                kw.update(precoding=self.precoding, tpmi=self.tpmi)
            pc = PUSCHConfig(**kw)
            for idx, _ in enumerate(self.dmrs_port_sets):
                p = pc.clone()
                p.dmrs.dmrs_port_set = self.dmrs_port_sets[idx]
                self.pusch_configs[mcs_list_idx].append(p)

        assert self.num_nrx_iter_eval <= self.num_nrx_iter, \
            "num_nrx_iter_eval must be smaller or equal num_nrx_iter."

        if not training:
            if num_tx_eval is None:
                num_tx_eval = len(self.dmrs_port_sets)
            self.max_num_tx = num_tx_eval
            self.min_num_tx = num_tx_eval

        for mcs_list_idx in range(len(mcs_list)):
            self.pusch_configs[mcs_list_idx] = self.pusch_configs[mcs_list_idx][:self.max_num_tx]
        print(f"Evaluating the first {self.max_num_tx} port sets.")

        # ----- transmitters -----
        # DMRS for all slot numbers (random pilots during training)
        pilots = []
        for slot_num in range(carrier_config.num_slots_per_frame):
            for pcs in self.pusch_configs:
                for pc_ in pcs:
                    pc_.carrier.slot_number = slot_num
            pilot_pattern = PUSCHPilotPattern(self.pusch_configs[0])
            pilots.append(torch.as_tensor(pilot_pattern.pilots))
        self.pilots = torch.stack(pilots, dim=0)
        for pcs in self.pusch_configs:
            for pc_ in pcs:
                pc_.carrier.slot_number = self.slot_number

        if self.custom_constellation:
            raise NotImplementedError("trainable custom constellations are not ported "
                                      "to Sionna 2 (no config uses them)")
        self.transmitters = []
        for mcs_list_idx in range(len(mcs_list)):
            tx = PUSCHTransmitter(self.pusch_configs[mcs_list_idx], return_bits=False,
                                  output_domain="freq", verbose=self.verbose)
            tx._mapper.constellation.center = True
            self.transmitters.append(tx)

        if self.mask_pilots and self.initial_chest in ("ls", "nn", "lslin", "multistage",
                                                       "multistage_ft"):
            print("Warning: initial_chest will fail with masked pilots.")

        # StreamManagement required for KBestDetector
        self.sm = StreamManagement(np.ones([1, self.max_num_tx], int), 1)

        self.points_list = [t._mapper.constellation.points for t in self.transmitters]

        # ----- channel -----
        self.tdl_models = ["A"]
        self._pc = pc
        if tdl_models is not None:
            self.tdl_models = tdl_models
        if channel_type_eval is not None:
            self.initialize_channel(compute_cov=compute_cov,
                                    channel_type_eval=channel_type_eval,
                                    tdl_models=tdl_models)
        else:
            self.initialize_channel(compute_cov=compute_cov)

        # ----- positional encoding (MDX, CHNN-A) -----
        if hasattr(self, "pe_type"):
            if self.system in ("mdx", "mdx_ablation") or \
                    self.system.startswith("baseline_chnna"):
                if self.pe_type == 0:
                    self.pe_d = 2
                if self.pe_type == 1:
                    seq_len, d, n = 12 * 14, self.pe_d, self.pe_n
                    PE = np.zeros((seq_len, d))
                    for k in range(seq_len):
                        for i in np.arange(int(d / 2)):
                            den = np.power(n, 2 * i / d)
                            PE[k, 2 * i] = np.sin(k / den)
                            PE[k, 2 * i + 1] = np.cos(k / den)
                    self.PE = torch.tensor(PE, dtype=torch.float32).reshape(12, 14, d)
                if self.pe_type in (2, 3):
                    rows = torch.arange(12, dtype=torch.float32) / 11.0
                    cols = torch.arange(14, dtype=torch.float32) / 13.0
                    A_0 = rows.unsqueeze(1).expand(12, 14)
                    A_1 = cols.unsqueeze(0).expand(12, 14)
                    self.PE = torch.stack([A_0, A_1], dim=-1)   # [12, 14, 2]
                    self.pe_d = 2
                if self.pe_type == 3:
                    self.pe_d = self.pe_d + 2

        # ----- covariance matrices -----
        if self.system in COV_SYSTEMS or \
                (self.system.startswith("baseline_geowm")
                 and getattr(self, "geowm_csi_input", "ls") == "wiener") or \
                getattr(self, "initial_chest", None) in ("multistage", "multistage_ft"):
            if getattr(self, "fronthaul", None) is not None:
                raise ValueError(f"{self.system} uses one spatial covariance for all slots, but "
                                 "with fronthaul the beams change per slot; see "
                                 "rxlab.eval.panel_baselines (lmmse_joint)")
            self.load_cov_mats()

    def geo_config_paths(self):
        """Geo config files (rxlab.config.geo) of this run: ``geo_config`` in
        training, ``geo_config_eval`` otherwise; one name or a list, relative to
        ``CONFIG_DIR``. Empty if the config sets none."""
        v = getattr(self, "geo_config" if self._training_mode else "geo_config_eval", None)
        names = [v] if isinstance(v, str) else list(v or [])
        return [n if isabs(n) else f"{_paths.CONFIG_DIR}/{n}" for n in names]

    def load_cov_mats(self):
        """``{cov_label}_{space,time,freq}_cov_mat.npy`` from ``WEIGHTS_DIR``
        (``cov_label`` defaults to the config label)."""
        cov_label = getattr(self, "cov_label", self.label)
        fn = f"{_paths.WEIGHTS_DIR}/{cov_label}_time_cov_mat.npy"
        if not exists(fn):
            raise FileNotFoundError(
                f"{fn} not found. Generate the covariance matrices for this config "
                f"first: `rxlab cov {cov_label}` (rxlab.cov).")

        def load(kind):
            return torch.as_tensor(np.load(f"{_paths.WEIGHTS_DIR}/{cov_label}_{kind}_cov_mat.npy")
                                   ).to(torch.complex64)
        self.space_cov_mat = load("space")
        self.time_cov_mat = load("time")
        self.freq_cov_mat = load("freq")

    def initialize_channel(self, channel_type_eval=None, tdl_models=None, compute_cov=False,
                           delay_spread_min=10, delay_spread_max=300, doppler_shift_max=325):
        if channel_type_eval is not None:
            self.channel_type = channel_type_eval
        if tdl_models is not None:
            self.tdl_models = tdl_models
        if compute_cov and self.channel_type not in ("UMi", "UMa"):
            print("Setting channel type to UMi for covariance computation.")
            self.channel_type = "UMi"

        if self.channel_type in ("DoubleTDLlow", "DoubleTDLmedium", "DoubleTDLhigh") \
                and self.max_num_tx == 1:
            print("Warning: SelectedDoubleTDL model only defined for 2 users. "
                  "Selecting TDL-B100 instead.")
            self.channel_type = "TDL-B100"

        if getattr(self, "bs_array", None) is not None and self.channel_type != "RT":
            raise ValueError(f"bs_array is only supported by channel_type 'RT', not "
                             f"{self.channel_type!r} (which would use one row of antennas)")

        rg = self.transmitters[0].resource_grid   # independent of the MCS
        ofdm = dict(add_awgn=True, normalize_channel=self.channel_norm, return_channel=True)

        if self.channel_type in ("UMi", "UMa"):
            if self.num_rx_antennas == 1:
                print("Using vertical polarization for single antenna setup.")
                cols, pol, pol_type = 1, "single", "V"
            else:
                cols, pol, pol_type = self.num_rx_antennas // 2, "dual", "cross"
            bs_array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=cols,
                                  polarization=pol, polarization_type=pol_type,
                                  antenna_pattern="38.901",
                                  carrier_frequency=self.carrier_frequency)
            ut_array = PanelArray(num_rows_per_panel=1,
                                  num_cols_per_panel=self._pc.num_antenna_ports,
                                  polarization="single", polarization_type="V",
                                  antenna_pattern="omni",
                                  carrier_frequency=self.carrier_frequency)
            cls = UMi if self.channel_type == "UMi" else UMa
            self.channel_model = cls(carrier_frequency=self.carrier_frequency,
                                     o2i_model="low", bs_array=bs_array, ut_array=ut_array,
                                     direction="uplink", enable_pathloss=False,
                                     enable_shadow_fading=False)
            self.channel = OFDMChannel(channel_model=self.channel_model, resource_grid=rg,
                                       **ofdm)

        elif self.channel_type in ("TDL-B100", "TDL-C300"):
            model = self.channel_type.split("-")[1]
            # Sionna's TDL; the fixed delay spread of these profiles is set
            # explicitly (Sionna 2 defaults differ from 0.19: LoS AoA, spec version)
            tdl = TDL(model=model, delay_spread={"B100": 100e-9, "C300": 300e-9}[model],
                      carrier_frequency=self.carrier_frequency,
                      min_speed=self.min_ut_velocity, max_speed=self.max_ut_velocity,
                      num_tx_ant=self._pc.num_antenna_ports,
                      num_rx_ant=self.num_rx_antennas)
            self.channel = OFDMChannel(tdl, rg, **ofdm)

        elif self.channel_type in ("CDL-A", "CDL-B", "CDL-C", "CDL-D", "CDL-E"):
            cdl_model = self.channel_type.split("-")[1]
            delay_spread = getattr(self, "cdl_delay_spread", 300e-9)
            if self.num_rx_antennas == 1:
                cols, pol, pol_type = 1, "single", "V"
            else:
                cols, pol, pol_type = self.num_rx_antennas // 2, "dual", "cross"
            bs_array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=cols,
                                  polarization=pol, polarization_type=pol_type,
                                  antenna_pattern="38.901",
                                  carrier_frequency=self.carrier_frequency)
            ut_array = PanelArray(num_rows_per_panel=1,
                                  num_cols_per_panel=self._pc.num_antenna_ports,
                                  polarization="single", polarization_type="V",
                                  antenna_pattern="omni",
                                  carrier_frequency=self.carrier_frequency)
            if self.max_num_tx > 1:
                self.channel = MultiUserCDLChannel(
                    carrier_frequency=self.carrier_frequency, resource_grid=rg,
                    ut_array=ut_array, bs_array=bs_array, max_num_tx=self.max_num_tx,
                    cdl_models=getattr(self, "cdl_models", [cdl_model]),
                    delay_spread=delay_spread, min_speed=self.min_ut_velocity,
                    max_speed=self.max_ut_velocity, norm_channel=self.channel_norm,
                    angle_scale=getattr(self, "cdl_angle_scale", 1.0),
                    aoa_offsets=getattr(self, "cdl_aoa_offsets", None))
            else:
                self.channel_model = ScaledCDL(
                    angle_scale=getattr(self, "cdl_angle_scale", 1.0),
                    aoa_offset_deg=float((getattr(self, "cdl_aoa_offsets", None)
                                          or [0.0])[0]),
                    model=cdl_model, delay_spread=delay_spread,
                    carrier_frequency=self.carrier_frequency, ut_array=ut_array,
                    bs_array=bs_array, direction="uplink",
                    min_speed=self.min_ut_velocity, max_speed=self.max_ut_velocity)
                self.channel = OFDMChannel(channel_model=self.channel_model,
                                           resource_grid=rg, **ofdm)

        elif self.channel_type in ("DoubleTDLlow", "DoubleTDLmedium", "DoubleTDLhigh"):
            corr = self.channel_type[len("DoubleTDL"):]
            kw = dict(num_rx_ant=self.num_rx_antennas) if corr == "low" else {}
            # (as in the TF code, medium/high keep the default num_rx_ant=4)
            self.channel = DoubleTDLChannel(self.carrier_frequency, rg, correlation=corr,
                                            num_tx_ant=self._pc.num_antenna_ports,
                                            norm_channel=self.channel_norm, **kw)

        elif self.channel_type == "NTDLlow":
            self.channel = NTDLChannel(carrier_frequency=self.carrier_frequency,
                                       resource_grid=rg, correlation="low",
                                       num_tx_ant=self._pc.num_antenna_ports,
                                       num_rx_ant=self.num_rx_antennas,
                                       max_num_tx=self.max_num_tx,
                                       norm_channel=self.channel_norm,
                                       tdl_models=self.tdl_models,
                                       delay_spread_min=delay_spread_min,
                                       delay_spread_max=delay_spread_max,
                                       doppler_shift_max=doppler_shift_max)

        elif self.channel_type == "RT":
            from .rt_channel import RTChannel
            self.channel = RTChannel(self.geo_config_paths(), rg,
                                     num_rx_ant=self.num_rx_antennas,
                                     num_tx_ant=self._pc.num_antenna_ports,
                                     carrier_frequency=self.carrier_frequency,
                                     min_speed=self.min_ut_velocity,
                                     max_speed=self.max_ut_velocity,
                                     bs_array=getattr(self, "bs_array", None),
                                     fronthaul=getattr(self, "fronthaul", None),
                                     ray_tracing=getattr(self, "ray_tracing", None),
                                     precoder=getattr(getattr(self.transmitters[0], "_precoder",
                                                              None), "_w", None))

        elif self.channel_type == "AWGN":
            self.channel = AWGN()

        elif self.channel_type == "Dataset":
            DatasetChannel(_paths.DATA_DIR + "/" + self.tfrecord_filename)  # raises

        else:
            raise ValueError("Unknown Channel type.")
