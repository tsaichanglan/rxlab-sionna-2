# Derived from legacy/mdx_alan/scripts/evaluate.py (set_eval_params) and
# legacy/deep_echo/scripts/evaluate_metrics.py (set_eval_params).
#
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

"""Apply evaluation overrides to a ``Parameters`` object (framework-neutral).

The same steps, in the same order, as ``set_eval_params`` in the repo's
evaluation script; the overrides use the names of its CLI flags (without the
leading dash). Keys left out or set to None keep the script's default.
"""

__all__ = ["EVAL_DEFAULTS", "apply_eval_overrides"]

# evaluate.py's argparse defaults for the flags that set_eval_params reads
EVAL_DEFAULTS = dict(
    n_size_bwp_eval=132, batch_size_eval=30, batch_size_eval_small=3,
    max_ut_velocity_eval=34., channel_type_eval="NTDLlow", tdl_models=["A"],
)

_OPTIONAL = ("cov_label", "initial_chest", "cdl_delay_spread_eval",
             "cdl_angle_scale_eval", "cdl_aoa_offsets_eval", "cdl_models_eval",
             "noise_var_est", "noise_var_est_scale", "noise_var_est_chest",
             "err_var_cal", "llr_scale", "multistage_freq_window", "dct_nprb",
             "dct_num_keep", "dct_max_delay", "dct_domain", "dct_interp",
             "dct_threshold", "ara_prb_partition", "chea_prb_partition",
             "chea_prb_window", "multistage_order", "multistage_freq_only",
             "multistage_centre_cov", "ablation_combo", "ablation_front_end",
             "geo_config_eval", "geowm_csi_input")


def apply_eval_overrides(sys_parameters, overrides):
    unknown = set(overrides) - set(EVAL_DEFAULTS) - set(_OPTIONAL)
    if unknown:
        raise KeyError(f"unknown eval override(s): {sorted(unknown)}")
    a = dict(EVAL_DEFAULTS)
    a.update({k: None for k in _OPTIONAL})
    a.update(overrides)

    # read by re_init (covariance loading, initialize_channel), so set first
    for _k, _v in (("cov_label", a["cov_label"]),
                   ("initial_chest", a["initial_chest"]),
                   ("cdl_delay_spread", a["cdl_delay_spread_eval"]),
                   ("cdl_angle_scale", a["cdl_angle_scale_eval"]),
                   ("cdl_aoa_offsets", a["cdl_aoa_offsets_eval"]),
                   ("cdl_models", a["cdl_models_eval"]),
                   ("geo_config_eval", a["geo_config_eval"]),
                   ("geowm_csi_input", a["geowm_csi_input"])):
        if _v is not None:
            setattr(sys_parameters, _k, _v)

    sys_parameters.re_init(n_size_bwp_eval=a["n_size_bwp_eval"],
                           batch_size_eval=a["batch_size_eval"],
                           batch_size_eval_small=a["batch_size_eval_small"],
                           max_ut_velocity_eval=a["max_ut_velocity_eval"],
                           channel_type_eval=a["channel_type_eval"],
                           tdl_models=a["tdl_models"])
    for _k in ("noise_var_est", "noise_var_est_scale", "noise_var_est_chest",
               "llr_scale"):
        if a[_k] is not None:
            setattr(sys_parameters, _k, a[_k])
    if a["err_var_cal"] is not None:
        v = a["err_var_cal"]
        sys_parameters.err_var_cal = [float(x) for x in
                                      (v.split(",") if isinstance(v, str) else v)]
    if a["multistage_freq_window"] is not None:
        _w = a["multistage_freq_window"]
        sys_parameters.multistage_freq_window = (
            _w if _w in ("cuphy", "full") else
            [int(v) for v in (_w.split(",") if isinstance(_w, str) else _w)])
    for _k in ("dct_nprb", "dct_num_keep", "dct_max_delay", "dct_domain",
               "dct_interp", "dct_threshold", "ara_prb_partition",
               "chea_prb_partition"):
        if a[_k] is not None:
            setattr(sys_parameters, _k, a[_k])
    if a["chea_prb_window"] is not None:
        v = a["chea_prb_window"]
        sys_parameters.chea_prb_window = [int(x) for x in
                                          (v.split(",") if isinstance(v, str) else v)]
    if a["multistage_order"] is not None:
        sys_parameters.multistage_order = a["multistage_order"]
    if a["multistage_freq_only"] is not None:
        sys_parameters.multistage_freq_only = bool(a["multistage_freq_only"])
    if a["multistage_centre_cov"] is not None:
        sys_parameters.multistage_centre_cov = bool(a["multistage_centre_cov"])
    # mdx_ablation: evaluate.py chose these through its method names
    # (mdx_ablation_<combo>[_<front end>]); here they are overrides
    for _k in ("ablation_combo", "ablation_front_end"):
        if a[_k] is not None:
            setattr(sys_parameters, _k, str(a[_k]))
    return sys_parameters
