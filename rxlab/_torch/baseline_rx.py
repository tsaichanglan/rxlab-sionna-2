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
# Sionna 2.2 port (PyTorch) of rxlab/_tf/baseline_rx.py.

"""Baseline receivers (``baseline_<estimator>_<detector>``) for evaluation.

Same systems, options and config keys as the TF version. Port notes:

- Sionna 2 calls take positional arguments: ``receiver(y, no)``,
  ``receiver(y, no, h)`` for perfect CSI (TF: ``receiver([y, h, no])``),
  ``estimator(y, no)``, ``detector(y, h_hat, err_var, no)``.
- ``LMMSEInterpolator`` comes from :mod:`rxlab._torch.lmmse` (removed from
  Sionna 2).
- ``TBDecoder(cn_type=...)`` is ``TBDecoder(cn_update=...)``.
- The low-complexity LMMSE estimators no longer pin the batch size
  (``tf.ensure_shape`` was for XLA); any batch size works.
- Learned estimators / detectors are imported where they are used.
"""

from itertools import combinations

import numpy as np
import torch
from sionna.phy import Block
from sionna.phy.nr import PUSCHLSChannelEstimator, PUSCHReceiver, PUSCHTransmitter, TBDecoder
from sionna.phy.ofdm import KBestDetector, LinearDetector, LSChannelEstimator
from sionna.phy.utils import flatten_dims, flatten_last_dims, split_dim

from .lmmse import LMMSEInterpolator

__all__ = ["BaselineReceiver", "LowComplexityLMSEEstimator",
           "LowComplexityPUSCHLMSEEstimator"]

_KBEST = ('baseline_lmmse_kbest', 'baseline_perf_csi_kbest', 'baseline_lslin_kbest',
          'baseline_ara_kbest', 'baseline_cnn_kbest', 'baseline_multistage_kbest',
          'baseline_combcnn_kbest', 'baseline_tfm_kbest', 'baseline_chea_kbest',
          'baseline_cheaxl_kbest', 'baseline_dct_kbest', 'baseline_cnn_nofft_kbest',
          'baseline_geowm_kbest')
_LMMSE_DET = ('baseline_lmmse_lmmse', 'baseline_lsnn_lmmse', 'baseline_lslin_lmmse',
              'baseline_ara_lmmse', 'baseline_cnn_lmmse', 'baseline_cnn_nofft_lmmse',
              'baseline_multistage_lmmse', 'baseline_combcnn_lmmse', 'baseline_tfm_lmmse',
              'baseline_chea_lmmse', 'baseline_cheaxl_lmmse', 'baseline_dct_lmmse',
              'baseline_genie_da_lmmse', 'baseline_chnna_lmmse', 'baseline_perf_csi_lmmse',
              'baseline_geowm_lmmse')
_OAMP = ('baseline_lslin_oampnet', 'baseline_ara_oampnet', 'baseline_cnn_oampnet',
         'baseline_multistage_oampnet', 'baseline_perf_csi_oampnet')
_PERF = ('baseline_perf_csi_lmmse', 'baseline_perf_csi_kbest', 'baseline_perf_csi_oampnet')


class _LLRScaledDetector(Block):
    """Multiplies a bit-output MIMO detector's LLRs by a constant (corrects a
    mis-reported post-equalisation SNR; see the TF docstring)."""

    def __init__(self, detector, llr_scale, **kwargs):
        super().__init__(**kwargs)
        self._inner = detector
        self._llr_scale = float(llr_scale)

    def call(self, y, h_hat, err_var, no):
        return self._inner(y, h_hat, err_var, no) * self._llr_scale


def _geowm_estimator(sp, rg, dmrs):
    """GeoWMChannelEstimator from the ``geowm_*`` and ``geo_config*`` options."""
    from rxlab.config.geo import load_geo_config

    from rxlab.data.rt import load_grid

    from .geo_wm_estimator import GeoWMChannelEstimator
    clouds = sp.geo_config_paths()
    if not sp._training_mode and len(clouds) != 1:
        raise ValueError("baseline_geowm_* needs exactly one geo_config_eval: a receiver "
                         f"serves one base station (got {len(clouds)})")
    csi_input = getattr(sp, "geowm_csi_input", "ls")
    interpolator = None
    if csi_input == "wiener":
        n = rg.num_effective_subcarriers
        if sp.freq_cov_mat.shape[0] < n:
            raise ValueError(f"frequency covariance covers {sp.freq_cov_mat.shape[0]} "
                             f"subcarriers, the grid has {n}")
        interpolator = LMMSEInterpolator(
            rg.pilot_pattern, cov_mat_time=sp.time_cov_mat,
            cov_mat_freq=sp.freq_cov_mat[:n, :n], cov_mat_space=sp.space_cov_mat,
            order="s-f-t")
    net_kwargs = getattr(sp, "geowm_net", None) or {}
    n = net_kwargs.get("grid_size")
    points = grid = None
    if clouds:
        points, grid = load_grid(clouds[0], n) if n else (load_geo_config(clouds[0]).points,
                                                          None)
    return GeoWMChannelEstimator(
        resource_grid=rg, **dmrs, num_rx_ant=sp.num_rx_antennas,
        points=points, grid=grid,
        csi_input=csi_input, interpolator=interpolator,
        window_prb=getattr(sp, "geowm_window_prb", 4),
        net_kwargs=net_kwargs)


def _auto_lmmse_split(n_size_bwp, cov_tones):
    """Sub-band width (PRBs) for the low-complexity LMMSE: a divisor of the
    BWP slightly above 20 PRB that fits the covariance (heuristic of the TF code)."""
    n = n_size_bwp
    prime_factors, i, x = [], 2, n
    while i < n:
        if x % i == 0:
            prime_factors.append(i)
            x /= i
        else:
            i += 1
    best_product = 1e6
    max_prbs = cov_tones // 12
    divisors = {1}
    for r in range(1, len(prime_factors) + 1):
        for subset in combinations(prime_factors, r):
            product = int(np.prod(subset))
            divisors.add(product)
            if 20 < product < best_product and product <= max_prbs:
                best_product = product
    if best_product == 1e6:
        best_product = max(d for d in divisors if d <= max_prbs)
        print(f"No split above 20 PRB fits {cov_tones} tones; using the widest "
              "divisor that does.")
    print(f"LMMSE sub-band: {best_product} PRB ({12 * best_product} tones)")
    return best_product


class BaselineReceiver(Block):
    """Sionna baseline receiver for the ``baseline_*`` systems.

    Input ``(y, no)``, or ``(y, h, no)`` for ``baseline_perf_csi_*``;
    output ``b_hat`` [batch, num_tx, tb_size] (and the TB CRC status with
    ``return_tb_status``).
    """

    def __init__(self, sys_parameters, return_tb_status=False, mcs_arr_eval_idx=0,
                 precision=None, device=None, **kwargs):
        super().__init__(precision=precision, device=device, **kwargs)
        sp = sys_parameters
        self._sys_parameters = sp
        self._return_tb_status = return_tb_status
        system = sp.system
        tx = sp.transmitters[mcs_arr_eval_idx]
        rg = tx.resource_grid
        pc = sp.pusch_configs[mcs_arr_eval_idx][0]
        dmrs = dict(dmrs_length=pc.dmrs.length,
                    dmrs_additional_position=pc.dmrs.additional_position,
                    num_cdm_groups_without_data=pc.dmrs.num_cdm_groups_without_data)

        # ---------------- channel estimation ----------------
        if system in ('baseline_lmmse_kbest', 'baseline_lmmse_lmmse'):
            cov_tones = int(sp.freq_cov_mat.shape[0])
            grid_tones = 12 * sp.n_size_bwp
            if sp.n_size_bwp > 100 or cov_tones < grid_tones:
                print("Applying low complexity LMMSE interpolation with reduced number "
                      "of PRBs.")
                if sp.lmmse_num_prbs == -1:
                    print("Using automatic LMMSE splitting.")
                    best = _auto_lmmse_split(sp.n_size_bwp, cov_tones)
                    reduction = sp.n_size_bwp / best
                    print(f"Using reduction factor of {reduction}")
                else:
                    reduction = sp.n_size_bwp / sp.lmmse_num_prbs
                if int(reduction) != reduction:
                    raise ValueError("n_size_bwp must be multiple of lmmse_num_prbs.")
                reduction = int(reduction)
                pcs = []
                for p in sp.pusch_configs[mcs_arr_eval_idx]:
                    p = p.clone()
                    p.carrier.n_size_grid = int(sp.n_size_bwp // reduction)
                    pcs.append(p)
                self._pusch_transmitter_small = PUSCHTransmitter(pcs)
                rg_small = self._pusch_transmitter_small.resource_grid
                n = rg_small.fft_size
                interpolator = LMMSEInterpolator(
                    rg_small.pilot_pattern, cov_mat_time=sp.time_cov_mat,
                    cov_mat_freq=sp.freq_cov_mat[:n, :n], cov_mat_space=sp.space_cov_mat,
                    order="s-f-t")
                self._est = LowComplexityPUSCHLMSEEstimator(
                    resource_grid=rg, interpolator=interpolator, sys_parameters=sp,
                    reduction=reduction, **dmrs)
            else:
                interpolator = LMMSEInterpolator(
                    rg.pilot_pattern, cov_mat_time=sp.time_cov_mat,
                    cov_mat_freq=sp.freq_cov_mat[:grid_tones, :grid_tones],
                    cov_mat_space=sp.space_cov_mat, order="s-f-t")
                self._est = PUSCHLSChannelEstimator(resource_grid=rg,
                                                    interpolator=interpolator, **dmrs)
        elif system == 'baseline_lsnn_lmmse':
            self._est = PUSCHLSChannelEstimator(resource_grid=rg, interpolation_type="nn",
                                                **dmrs)
        elif system in ('baseline_lslin_lmmse', 'baseline_lslin_oampnet',
                        'baseline_lslin_mmnet', 'baseline_lslin_kbest'):
            self._est = PUSCHLSChannelEstimator(resource_grid=rg, interpolation_type="lin",
                                                **dmrs)
        elif system in ('baseline_ara_lmmse', 'baseline_ara_kbest', 'baseline_ara_oampnet'):
            from .ara_estimator import ARAChannelEstimator
            self._est = ARAChannelEstimator(
                resource_grid=rg, **dmrs,
                base_channels=getattr(sp, "ara_base_channels", 16),
                dropout_rate=getattr(sp, "ara_dropout_rate", 0.0),
                use_attention=getattr(sp, "ara_use_attention", True),
                prb_partition=getattr(sp, "ara_prb_partition", None))
        elif system in ('baseline_combcnn_lmmse', 'baseline_combcnn_kbest'):
            from .comb_cnn_estimator import CombCNNChannelEstimator
            self._est = CombCNNChannelEstimator(
                resource_grid=rg, **dmrs,
                comb_size=getattr(sp, "combcnn_comb_size", None),
                do_fft=getattr(sp, "combcnn_do_fft", True),
                residual=getattr(sp, "combcnn_residual", True),
                time_interp=getattr(sp, "combcnn_time_interp", "nn"))
        elif system == 'baseline_genie_da_lmmse':
            from .genie_da_estimator import GenieDAChannelEstimator
            self._est = GenieDAChannelEstimator(
                resource_grid=rg, **dmrs,
                init_interp=getattr(sp, "genie_init", "wiener"),
                n_it=getattr(sp, "genie_n_it", 2),
                avg_freq=getattr(sp, "genie_avg_f", 4),
                avg_time=getattr(sp, "genie_avg_t", 7),
                freq_cov_mat=sp.freq_cov_mat.cpu().numpy())
        elif system in ('baseline_chea_lmmse', 'baseline_chea_kbest',
                        'baseline_cheaxl_kbest', 'baseline_cheaxl_lmmse'):
            from .chea_estimator import CHEAChannelEstimator
            self._est = CHEAChannelEstimator(
                resource_grid=rg, **dmrs,
                variant="cheaxl" if "cheaxl" in system else "chea",
                chea_kwargs=getattr(sp, "chea_kwargs", None),
                prb_partition=getattr(sp, "chea_prb_partition", None),
                prb_window=getattr(sp, "chea_prb_window", None))
        elif system in ('baseline_tfm_lmmse', 'baseline_tfm_kbest'):
            from .transformer_estimator import TransformerChannelEstimator
            self._est = TransformerChannelEstimator(
                resource_grid=rg, **dmrs,
                d_model=getattr(sp, "tfm_d_model", 64),
                num_layers=getattr(sp, "tfm_num_layers", 2),
                num_heads=getattr(sp, "tfm_num_heads", 4))
        elif system in ('baseline_geowm_lmmse', 'baseline_geowm_kbest'):
            self._est = _geowm_estimator(sp, rg, dmrs)
        elif system in ('baseline_multistage_lmmse', 'baseline_multistage_kbest',
                        'baseline_multistage_oampnet', 'baseline_multistage_oampep'):
            from .multistage_estimator import (MultiStageChannelEstimator, centre_freq_cov,
                                               multistage_settings)
            cov_freq = sp.freq_cov_mat
            if getattr(sp, "multistage_centre_cov", False):
                cov_freq = centre_freq_cov(cov_freq)
            num_prb = rg.num_effective_subcarriers // 12
            order, win = multistage_settings(sp, num_prb)
            print("MultiStage: order " + order + ", "
                  + (f"frequency windows {win[0]} PRB in / {win[1]} PRB out"
                     if win is not None else "full band")
                  + f" over {num_prb} PRB" + ("" if "t" in order else ", linear in time"))
            self._est = MultiStageChannelEstimator(
                resource_grid=rg, **dmrs, freq_window=win,
                window_cov=(sp.time_cov_mat, cov_freq, sp.space_cov_mat), order=order,
                xla_safe=getattr(sp, "multistage_xla_safe", True))
        elif system in ('baseline_dct_lmmse', 'baseline_dct_kbest'):
            from .dct_estimator import DCTChannelEstimator
            from .multistage_estimator import WindowedInterpolator, cuphy_freq_window
            domain = getattr(sp, "dct_domain", "pilot")
            interp = getattr(sp, "dct_interp", "lin")
            ports = [q for p in sp.pusch_configs[mcs_arr_eval_idx]
                     for q in p.dmrs.dmrs_port_set]
            inner = None
            if domain == "pilot" and interp == "wiener":
                num_prb = rg.num_effective_subcarriers // 12
                win = getattr(sp, "multistage_freq_window", None)
                if win == "full":
                    win = None
                elif isinstance(win, str):
                    win = cuphy_freq_window(num_prb)
                if win is None:
                    inner = LMMSEInterpolator(rg.pilot_pattern, cov_mat_time=sp.time_cov_mat,
                                              cov_mat_freq=sp.freq_cov_mat,
                                              cov_mat_space=sp.space_cov_mat, order="s-f-t")
                else:
                    w = tuple(win)
                    inner = lambda pind: WindowedInterpolator(  # noqa: E731
                        rg.pilot_pattern, pind, num_prb, w[0], w[1], sp.time_cov_mat,
                        sp.freq_cov_mat, sp.space_cov_mat, "s-f-t")
            elif interp not in ("wiener", "lin"):
                raise ValueError(f"dct_interp {interp!r}")
            self._est = DCTChannelEstimator(
                resource_grid=rg, **dmrs,
                n_prb=getattr(sp, "dct_nprb", 0),
                num_keep=getattr(sp, "dct_num_keep", None),
                max_delay=getattr(sp, "dct_max_delay", None),
                threshold=getattr(sp, "dct_threshold", None),
                n_layer_grp=len(ports), domain=domain, interpolator=inner,
                scale_err_var=getattr(sp, "dct_scale_err_var", True),
                centre_delay=getattr(sp, "dct_centre_delay", True),
                xla_safe=getattr(sp, "multistage_xla_safe", True))
            d = self._est.dct
            print(f"DCT estimator: domain={domain}, interp="
                  f"{interp if domain == 'pilot' else 'lin'}, blocks of {d.n_blk} samples, "
                  f"window {d.num_keep}/{d.n_blk}, threshold {d.threshold}, "
                  f"N_L,grp {len(ports)}")
        elif system == 'baseline_chnna_lmmse':
            from .chnna_estimator import CHNNAChannelEstimator
            self._est = CHNNAChannelEstimator(
                resource_grid=rg, **dmrs, num_rx_ant=sp.num_rx_antennas,
                max_num_tx=sp.max_num_tx, prb_pe=sp.PE,
                num_units_init=getattr(sp, "chnna_num_units", (8, 8, 8, 8)))
        elif system in ('baseline_cnn_lmmse', 'baseline_cnn_kbest', 'baseline_cnn_oampnet',
                        'baseline_cnn_nofft_lmmse', 'baseline_cnn_nofft_kbest'):
            from .cnn_estimator import CNNChannelEstimator
            do_fft = False if "nofft" in system else getattr(sp, "cnn_do_fft", True)
            self._est = CNNChannelEstimator(
                resource_grid=rg, **dmrs,
                num_conv_channels=getattr(sp, "cnn_num_conv_channels", 32), do_fft=do_fft)
        elif system in _PERF:
            self._est = "perfect"
        else:
            raise ValueError(f"unknown baseline system {system!r}")

        # ---------------- detection ----------------
        nbps = tx._num_bits_per_symbol
        if system in _KBEST:
            self._detector = KBestDetector("bit", sp.max_num_tx, 64, rg, sp.sm,
                                           constellation_type="qam", num_bits_per_symbol=nbps)
        elif system in _LMMSE_DET:
            self._detector = LinearDetector("lmmse", "bit", sp.demapping_type, rg, sp.sm,
                                            constellation_type="qam", num_bits_per_symbol=nbps)
        elif system in _OAMP:
            from .oampnet_detector import OFDMOAMPNet2Detector
            self._detector = OFDMOAMPNet2Detector(
                "bit", rg, sp.sm, num_iter=getattr(sp, "oampnet_num_iter", 4),
                demapping_method=sp.demapping_type, constellation_type="qam",
                num_bits_per_symbol=nbps, diag_load=getattr(sp, "oampnet_diag_load", 1e-6),
                per_stream=getattr(sp, "oampnet_per_stream", False))
        elif system == 'baseline_multistage_oampep':
            from .oamp_ep_detector import OFDMOAMPEPDetector
            self._detector = OFDMOAMPEPDetector(
                rg, sp.sm, nbps, num_iter=getattr(sp, "oampep_num_iter", 6),
                demapping_method=sp.demapping_type)
        elif system == 'baseline_lslin_mmnet':
            from .mmnet_detector import OFDMMMNetDetector
            self._detector = OFDMMMNetDetector(
                "bit", rg, sp.sm, num_iter=getattr(sp, "mmnet_num_iter", 10),
                linear_type=getattr(sp, "mmnet_linear_type", "iid"),
                num_online_iter=getattr(sp, "mmnet_online_iter", 4),
                online_lr=getattr(sp, "mmnet_online_lr", 1e-3),
                num_online_samples=getattr(sp, "mmnet_online_samples", 4),
                demapping_method=sp.demapping_type, constellation_type="qam",
                num_bits_per_symbol=nbps)
        else:
            raise ValueError(f"no detector for {system!r}")

        self._llr_scale = float(getattr(sp, "llr_scale", 1.0))
        if self._llr_scale != 1.0:
            self._detector = _LLRScaledDetector(self._detector, self._llr_scale)

        # ---------------- decoding ----------------
        self._decoder = TBDecoder(tx._tb_encoder, num_bp_iter=sp.num_bp_iter,
                                  cn_update=sp.cn_type)
        self._receiver = PUSCHReceiver(tx, channel_estimator=self._est,
                                       mimo_detector=self._detector, tb_decoder=self._decoder,
                                       stream_management=None, input_domain="freq",
                                       return_tb_crc_status=self._return_tb_status)

        # ---------------- noise variance given to the detector ----------------
        self._noise_var_est = getattr(sp, "noise_var_est", "genie")
        if self._noise_var_est not in ("genie", "dmrs_residual", "dmrs_occasion_diff"):
            raise ValueError(f"unknown noise_var_est {self._noise_var_est!r}")
        if self._noise_var_est != "genie" and isinstance(self._est, str):
            self._noise_var_est = "genie"
        self._err_var_cal = getattr(sp, "err_var_cal", None)
        if self._noise_var_est == "dmrs_occasion_diff":
            from .noise_est import DmrsOccasionDiffNoiseCovEstimator
            self._no_occ = DmrsOccasionDiffNoiseCovEstimator(rg, **dmrs)
            self._chest_no = "occasion_diff"
            self._err_var_mode = "keep"
        if self._noise_var_est == "dmrs_residual":
            from .noise_est import DmrsResidualNoiseVarEstimator
            if DmrsResidualNoiseVarEstimator(
                    rg, dmrs_length=pc.dmrs.length).ls_residual_fraction <= 0:
                raise ValueError(
                    "noise_var_est='dmrs_residual' at FULL CDM load: the DMRS residual "
                    "carries no noise. Use 'dmrs_occasion_diff'.")
            self._no_est = DmrsResidualNoiseVarEstimator(
                rg, scale=getattr(sp, "noise_var_est_scale", 1.0), dmrs_length=pc.dmrs.length)
            self._chest_no = getattr(sp, "noise_var_est_chest", "genie")
            if self._chest_no not in ("genie", "ls_prepass"):
                raise ValueError("noise_var_est_chest must be 'genie' or 'ls_prepass', "
                                 f"got {self._chest_no!r}")
            if self._chest_no == "ls_prepass":
                frac = DmrsResidualNoiseVarEstimator(
                    rg, dmrs_length=pc.dmrs.length).ls_residual_fraction
                self._no_pre = DmrsResidualNoiseVarEstimator(rg, scale=1.0 / frac,
                                                             dmrs_length=pc.dmrs.length)
                self._ls_pre = PUSCHLSChannelEstimator(resource_grid=rg,
                                                       interpolation_type="nn", **dmrs)
            self._err_var_mode = getattr(sp, "noise_var_est_err_var", "scale")
            if self._err_var_mode not in ("scale", "keep"):
                raise ValueError("noise_var_est_err_var must be 'scale' or 'keep', "
                                 f"got {self._err_var_mode!r}")

    @property
    def est(self):
        return self._est

    def _call_estimated_no(self, y, no):
        """PUSCHReceiver.call with the detector fed an estimated noise variance."""
        rx = self._receiver
        if self._chest_no == "occasion_diff":
            _, no_chest, _ = self._no_occ(y)
        elif self._chest_no == "ls_prepass":
            h_ls, _ = self._ls_pre(y, torch.ones([y.shape[0]], device=y.device))
            no_chest = self._no_pre(y, h_ls)
        else:
            no_chest = no
        h_hat, err_var = rx._channel_estimator(y, no_chest)
        no_hat = no_chest if self._chest_no == "occasion_diff" else self._no_est(y, h_hat)
        if self._err_var_mode == "scale" and self._chest_no == "genie":
            ratio = no_hat / torch.as_tensor(no, dtype=no_hat.dtype, device=no_hat.device)
            err_var = err_var * ratio.reshape([-1] + [1] * (err_var.dim() - 1))
        if self._err_var_cal is not None:
            a, b = (float(v) for v in self._err_var_cal)
            err_var = a * err_var + b
        llr = rx._mimo_detector(y, h_hat, err_var, no_hat)
        llr = rx._layer_demapper(llr)
        b_hat, tb_crc_status = rx._tb_decoder(llr)
        if self._return_tb_status:
            return b_hat, tb_crc_status
        return b_hat

    def call(self, *inputs):
        if self._sys_parameters.system in _PERF:
            y, h, no = inputs
            return self._receiver(y, no, h)
        y, no = inputs
        if self._noise_var_est != "genie":
            return self._call_estimated_no(y, no)
        return self._receiver(y, no)


def _split_bands(x, reduction):
    """[b, rx, ant, tx, l, P] -> [reduction*b, rx, ant, tx, l, P/reduction]
    (pilots of the 2 DMRS symbols, each cut into `reduction` sub-bands)."""
    x = split_dim(x, [2, -1], axis=x.dim() - 1)
    x = split_dim(x, [reduction, -1], axis=x.dim() - 1)
    x = x.permute(6, 0, 1, 2, 3, 4, 5, 7)
    x = flatten_last_dims(x, 2)
    return flatten_dims(x, 2, 0)


def _merge_bands(x, reduction):
    """Inverse of :func:`_split_bands` on the interpolated grids."""
    x = split_dim(x, [reduction, -1], 0)
    x = x.permute(1, 2, 3, 4, 5, 6, 0, 7)
    return flatten_last_dims(x, 2)


class _LowComplexityMixin:
    """LMMSE on ``reduction`` sub-bands stacked in the batch dimension
    (assumes 2 DMRS symbols, as the TF code)."""

    def call(self, y, no):
        y_pilots = self._extract_pilots(y)
        h_hat, err_var = self.estimate_at_pilot_locations(y_pilots, no)
        err_var = torch.broadcast_to(err_var, h_hat.shape)
        h, e = self._interpol(_split_bands(h_hat, self._reduction),
                              _split_bands(err_var, self._reduction))
        e = torch.clamp_min(e, 0)
        return _merge_bands(h, self._reduction), _merge_bands(e, self._reduction)


class LowComplexityLMSEEstimator(_LowComplexityMixin, LSChannelEstimator):
    """Scalable LMMSE: the LMMSE interpolation runs on sub-bands only."""

    def __init__(self, resource_grid, interpolator, sys_parameters, reduction=4, **kwargs):
        super().__init__(resource_grid, interpolator=interpolator, **kwargs)
        self._reduction = reduction
        self._sys_parameters = sys_parameters


class LowComplexityPUSCHLMSEEstimator(_LowComplexityMixin, PUSCHLSChannelEstimator):
    """Scalable LMMSE for 5G PUSCH (CDM-aware LS, FOCC)."""

    def __init__(self, resource_grid, dmrs_length, dmrs_additional_position,
                 num_cdm_groups_without_data, interpolator, sys_parameters, reduction=4,
                 **kwargs):
        super().__init__(resource_grid=resource_grid, dmrs_length=dmrs_length,
                         dmrs_additional_position=dmrs_additional_position,
                         num_cdm_groups_without_data=num_cdm_groups_without_data,
                         interpolator=interpolator, **kwargs)
        self._reduction = reduction
        self._sys_parameters = sys_parameters
