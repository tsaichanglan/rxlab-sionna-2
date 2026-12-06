"""Golden cases for phase 0 (design Part 4).

Each case is one receiver evaluated with a fixed seed and a fixed Monte Carlo
budget. ``record.py`` runs them through the legacy scripts (``--via legacy``,
writes ``goldens.csv``) or through the rxlab phase 1 path (``--via rxlab``).
Both read the same structured fields; ``legacy_args`` turns them into the
legacy CLI flags.

Common setup, taken from ``legacy/mdx_alan/eval_4x2_tdla`` so the numbers can be
checked against the curves produced there under Sionna 0.18:
4 rx antennas, 2 active UEs (DMRS ports), NTDLlow TDL-A, 56 m/s, 273 PRB,
MCS array index 1 (MCS 14, 16-QAM). Each SNR point runs exactly
``max_mc_iter * batch_size`` slots: the block-error target is set out of reach,
so the sample count does not depend on the outcome.

This file must not import TensorFlow.
"""

SEED = 42

# evaluate.py flags that set_eval_params reads (rxlab: apply_eval_overrides)
_EVAL_4X2_TDLA = dict(channel_type_eval="NTDLlow", tdl_models=["A"],
                      max_ut_velocity_eval=56.0, n_size_bwp_eval=273,
                      batch_size_eval=30, batch_size_eval_small=3)

_COMMON = dict(channel="NTDLlow-A", num_tx=2, mcs_arr_eval_idx=1, n_prb=273,
               num_target_block_errors=1_000_000_000, target_bler=0.0)


def _case(case_id, repo, config, method, snr_dbs, mc_iter=100):
    """mc_iter: 100 x 30 slots x 2 UEs = 6000 blocks per point. Receivers that
    evaluate with batch_size_eval_small (3 slots; LMMSE estimation at 273 PRB)
    get 1000 iterations for the same 6000 blocks."""
    script = {"mdx_alan": ("legacy/mdx_alan/scripts", "evaluate.py", "pickle"),
              "deep_echo": ("legacy/deep_echo/scripts", "evaluate_metrics.py",
                            "capture")}[repo]
    return dict(case_id=case_id, repo=repo, script_dir=script[0], script=script[1],
                result=script[2], config=config, method=method, snr_dbs=snr_dbs,
                max_mc_iter=mc_iter, eval_overrides=dict(_EVAL_4X2_TDLA), **_COMMON)


def legacy_args(case):
    """CLI flags of the legacy evaluate script for ``case``."""
    args = ["-config_name", case["config"], "-gpu", "0", "-methods", case["method"]]
    if case["repo"] == "deep_echo":
        args += ["-eval_mode", "ber"]
    args += ["-num_tx_eval", str(case["num_tx"]),
             "-mcs_arr_eval_idx", str(case["mcs_arr_eval_idx"])]
    for k, v in case["eval_overrides"].items():
        args += [f"-{k}", *(map(str, v) if isinstance(v, list) else [str(v)])]
    args += ["-max_mc_iter", str(case["max_mc_iter"]),
             "-num_target_block_errors", str(case["num_target_block_errors"]),
             "-target_bler", str(case["target_bler"]),
             "-snr_dbs", *map(str, case["snr_dbs"]), "-dont_load"]
    return args


# SNR points: about BLER 0.5 / 0.15 / 0.04 on the Sionna 0.18 curves
# (eval_4x2_tdla/*_results, MCS index 1).
CASES = [
    _case("baseline_lslin_lmmse", "mdx_alan", "baselines_4x2.cfg",
          "baseline_lslin_lmmse", [3.0, 4.0, 5.0]),
    _case("baseline_lmmse_lmmse", "mdx_alan", "baselines_4x2.cfg",
          "baseline_lmmse_lmmse", [1.0, 2.0, 3.0], mc_iter=1000),
    _case("baseline_multistage_lmmse", "mdx_alan", "baselines_4x2.cfg",
          "baseline_multistage_lmmse", [2.0, 3.0, 4.0]),
    _case("mdx", "mdx_alan", "mdx_res_blocks2_var_mcs_it1_ext.cfg", "mdx",
          [1.0, 2.0, 3.0]),
    _case("nrx", "mdx_alan", "nrx_large_var_mcs_64qam_masking.cfg", "nrx",
          [1.0, 2.0, 3.0]),
    # The same receivers, run from the deep-echo copies of the code: the
    # comparison the phase 3 selection needs. They stand in until the trained
    # deep-echo models (chea16d, mdx_ntn) are available.
    # deep_echo/baseline_multistage_lmmse is left out: the deep-echo MultiStage
    # (delay_centred_interpolator) runs out of memory at 273 PRB on a 48 GB GPU
    # even with 3-slot batches. Its own evals use it at 10 and 22 PRB only.
    _case("deep_echo/baseline_lslin_lmmse", "deep_echo", "baselines_4x2.cfg",
          "baseline_lslin_lmmse", [3.0, 4.0, 5.0]),
    _case("deep_echo/mdx", "deep_echo", "mdx_res_blocks2_var_mcs_it1_ext.cfg", "mdx",
          [1.0, 2.0, 3.0]),
]

CASES_BY_ID = {c["case_id"]: c for c in CASES}
