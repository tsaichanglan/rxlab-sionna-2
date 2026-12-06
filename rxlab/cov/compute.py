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
# Sionna 2.2 port of legacy/mdx_alan/scripts/compute_cov_mat.py.

"""Estimate the frequency, time and space covariance matrices of a config.

Empirical second-order statistics of the normalised OFDM channel, as the TF
``compute_cov_mat.py``: UMi drops by default (a new topology per batch
example), or a (Scaled)CDL source for mismatch studies. Writes
``{label}_{freq,time,space}_cov_mat.npy`` to ``paths.WEIGHTS_DIR`` and a
``{label}_cov_mat.json`` provenance record next to them.

    rxlab cov baselines_4x2.cfg --n-prb 132 --num-samples 20000
"""

from __future__ import annotations

import datetime as dt
import importlib.metadata as md
import json
from pathlib import Path

import numpy as np
import torch

__all__ = ["estimate_cov_mats", "main"]


def estimate_cov_mats(config_name, n_prb=132, num_samples=20000, batch_size=None,
                      cov_channel_type=None, cov_delay_spread=None, cov_angle_scale=1.0,
                      cov_aoa_offset=0.0, cov_max_ut_velocity=None, verbose=True):
    """Returns (freq, time, space, info): complex64 numpy covariances and a
    provenance dict."""
    from sionna.phy.channel import GenerateOFDMChannel, gen_single_sector_topology
    from sionna.phy.channel.tr38901 import PanelArray

    from rxlab._torch.channel_models import ScaledCDL
    from rxlab._torch.parameters import Parameters

    p = Parameters(config_name, training=False, num_tx_eval=1, system="nrx", compute_cov=True)
    if cov_max_ut_velocity is not None:
        p.max_ut_velocity_eval = cov_max_ut_velocity
    p.re_init(n_size_bwp_eval=n_prb)
    if verbose:
        print(f"covariance UE speed: {p.min_ut_velocity} .. {p.max_ut_velocity} m/s")
    batch_size = batch_size or getattr(p, "batch_size_cov", p.batch_size_eval)
    num_it = int(num_samples // batch_size) + 1

    channel_model = p.channel_model
    cdl = cov_channel_type is not None and cov_channel_type.startswith("CDL-")
    if cdl:
        nr = p.num_rx_antennas
        bs = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1 if nr == 1 else nr // 2,
                        polarization="single" if nr == 1 else "dual",
                        polarization_type="V" if nr == 1 else "cross",
                        antenna_pattern="38.901", carrier_frequency=p.carrier_frequency)
        ut = PanelArray(num_rows_per_panel=1, num_cols_per_panel=p._pc.num_antenna_ports,
                        polarization="single", polarization_type="V", antenna_pattern="omni",
                        carrier_frequency=p.carrier_frequency)
        ds = cov_delay_spread if cov_delay_spread is not None else \
            getattr(p, "cdl_delay_spread", 300e-9)
        channel_model = ScaledCDL(model=cov_channel_type.split("-")[1], delay_spread=ds,
                                  carrier_frequency=p.carrier_frequency, ut_array=ut,
                                  bs_array=bs, direction="uplink",
                                  min_speed=p.min_ut_velocity, max_speed=p.max_ut_velocity,
                                  angle_scale=cov_angle_scale, aoa_offset_deg=cov_aoa_offset)
    elif cov_channel_type not in (None, "UMi"):
        raise ValueError(f"cov_channel_type {cov_channel_type}: use UMi or CDL-A..CDL-E")

    rg = p.transmitters[0].resource_grid
    gen = GenerateOFDMChannel(channel_model, rg, normalize_channel=True)
    nf, nt, ns = rg.fft_size, rg.num_ofdm_symbols, p.num_rx_antennas
    freq = torch.zeros(nf, nf, dtype=torch.complex128)
    time = torch.zeros(nt, nt, dtype=torch.complex128)
    space = torch.zeros(ns, ns, dtype=torch.complex128)
    with torch.inference_mode():
        for i in range(num_it):
            if not cdl:
                channel_model.set_topology(*gen_single_sector_topology(
                    batch_size, 1, "umi", min_ut_velocity=p.min_ut_velocity,
                    max_ut_velocity=p.max_ut_velocity))
            h = gen(batch_size)[:, 0, :, 0, 0].to(torch.complex128)  # [b, ant, sym, sc]
            hf = h.transpose(-1, -2)                                   # [b, ant, sc, sym]
            freq += (hf @ hf.mH).mean(dim=(0, 1)).cpu()
            time += (h @ h.mH).mean(dim=(0, 1)).cpu()
            hs = h.permute(0, 2, 1, 3)                                 # [b, sym, ant, sc]
            space += (hs @ hs.mH).mean(dim=(0, 1)).cpu()
            if verbose and (i + 1) % max(1, num_it // 10) == 0:
                print(f"  {i + 1}/{num_it} batches", flush=True)
    freq /= nt * num_it
    time /= nf * num_it
    space /= nf * num_it
    info = dict(config=config_name, label=p.label, n_prb=n_prb,
                num_samples=num_it * batch_size, source=cov_channel_type or "UMi",
                cov_delay_spread=cov_delay_spread, cov_angle_scale=cov_angle_scale,
                cov_aoa_offset=cov_aoa_offset,
                ue_speed=[float(p.min_ut_velocity), float(p.max_ut_velocity)])
    return (freq.numpy().astype(np.complex64), time.numpy().astype(np.complex64),
            space.numpy().astype(np.complex64), info)


def main(argv=None):
    import argparse

    from rxlab._torch import paths
    a = argparse.ArgumentParser(prog="rxlab cov", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("config")
    a.add_argument("--n-prb", type=int, default=132)
    a.add_argument("--num-samples", type=int, default=20000)
    a.add_argument("--batch-size", type=int, default=None)
    a.add_argument("--channel", default=None, help="UMi (default) or CDL-A..CDL-E")
    a.add_argument("--delay-spread", type=float, default=None)
    a.add_argument("--angle-scale", type=float, default=1.0)
    a.add_argument("--aoa-offset", type=float, default=0.0)
    a.add_argument("--max-ut-velocity", type=float, default=None)
    a.add_argument("--out-label", default=None)
    a.add_argument("--seed", type=int, default=1)
    args = a.parse_args(argv)
    import sionna.phy
    sionna.phy.config.seed = args.seed
    f, t, s, info = estimate_cov_mats(
        args.config, args.n_prb, args.num_samples, args.batch_size, args.channel,
        args.delay_spread, args.angle_scale, args.aoa_offset, args.max_ut_velocity)
    out = args.out_label or info["label"]
    d = Path(paths.WEIGHTS_DIR)
    for name, m in (("freq", f), ("time", t), ("space", s)):
        np.save(d / f"{out}_{name}_cov_mat.npy", m)
    info.update(seed=args.seed, sionna=md.version("sionna"),
                created=dt.datetime.now().isoformat(timespec="seconds"))
    (d / f"{out}_cov_mat.json").write_text(json.dumps(info, indent=1))
    print(f"saved {d}/{out}_{{freq,time,space}}_cov_mat.npy (+ .json provenance)")


if __name__ == "__main__":
    main()
