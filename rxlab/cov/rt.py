"""Covariances of a panel's ray-traced channels, for LMMSE channel estimation.

    python -m rxlab.cov.rt geowm_64x4.cfg

``rxlab cov`` draws UMi channels for a single row of antennas. This module samples
:class:`rxlab._torch.rt_channel.RTChannel` instead: the traced sites of ``geo_config``
(training sites only), every site with the same weight, UE speeds of the evaluation.
The covariances are those of the **effective** channel (after the UE precoder), which
is what a DMRS estimator estimates. The spatial one is always that of all TRX, also with a
``fronthaul`` option: the beams change per slot, and ``W^H R W`` follows from it. Same files as ``rxlab cov``:
``{cov_label}_{freq,time,space}_cov_mat.npy`` and a ``.json`` with their origin.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import torch

__all__ = ["accumulate", "site_parameters", "estimate", "main"]


def site_parameters(config_name, site, system="baseline_lslin_lmmse", num_tx=None):
    """Evaluation-mode ``Parameters`` whose channel is the single geo config ``site``."""
    from rxlab._torch.parameters import Parameters
    sp = Parameters(config_name, system="dummy", training=False)
    if getattr(sp, "bs_array", None) is None or sp.channel_type != "RT":
        raise ValueError(f"{config_name}: needs bs_array and channel_type_eval 'RT'")
    if num_tx is not None and not 1 <= num_tx <= len(sp.dmrs_port_sets):
        raise ValueError(f"{num_tx} layers, but {config_name} defines {len(sp.dmrs_port_sets)} "
                         "DMRS ports")
    sp.geo_config_eval, sp.system = site, system
    sp.re_init(num_tx_eval=num_tx)
    return sp


def accumulate(h):
    """``h`` [N, A, S, F] -> mean (freq [F, F], time [S, S], space [A, A]), complex128."""
    h = h.to(torch.complex128)
    n, a, s, f = h.shape
    x = h.reshape(-1, f)
    freq = x.mT @ x.conj() / (n * a * s)
    x = h.transpose(2, 3).reshape(-1, s)
    time = x.mT @ x.conj() / (n * a * f)
    x = h.permute(0, 2, 3, 1).reshape(-1, a)
    space = x.mT @ x.conj() / (n * s * f)
    return freq, time, space


def estimate(config_name, sites=None, ues_per_site=2000, batch_size=25, seed=1, device=None,
             verbose=True):
    """(dict freq/time/space of complex64 arrays, info). ``sites``: default ``geo_config``."""
    from rxlab._torch.parameters import Parameters
    from rxlab.eval.evaluator import seed_all
    from rxlab.train.geowm import effective_channel
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_all(seed)
    base = Parameters(config_name, system="dummy", training=False)
    sites = list(sites or base.geo_config)
    held_out = set(sites) & set(getattr(base, "geo_config_eval_sites", []))
    if held_out:
        print(f"note: covariances include evaluation sites {sorted(held_out)}")
    tot, power = None, {}
    for site in sites:
        sp = site_parameters(config_name, site)
        ch, tx = sp.channel.to(dev), sp.transmitters[0].to(dev)
        ch.keep_full = True
        t, rg = sp.max_num_tx, tx.resource_grid
        x = torch.zeros(batch_size, t, sp.num_antenna_ports, rg.num_ofdm_symbols, rg.fft_size,
                        dtype=torch.complex64, device=dev)
        n_it = -(-ues_per_site // (batch_size * t))
        acc = None
        with torch.inference_mode():
            for _ in range(n_it):
                h = ch(x, torch.tensor(1., device=dev))[1]
                h = effective_channel(h if ch.full is None else ch.full[1], tx)
                m = accumulate(h[:, 0, :, :, 0].transpose(1, 2).flatten(0, 1))
                acc = m if acc is None else [p + q for p, q in zip(acc, m)]
        acc = [p.cpu() / n_it for p in acc]
        tot = acc if tot is None else [p + q for p, q in zip(tot, acc)]
        power[Path(site).stem] = float(acc[2].diagonal().real.mean())
        if verbose:
            print(f"{Path(site).stem}: {n_it * batch_size * t} channels, mean power "
                  f"{power[Path(site).stem]:.3f}", flush=True)
    cov = {n: (m / len(sites)).numpy().astype(np.complex64)
           for n, m in zip(("freq", "time", "space"), tot)}
    info = dict(config=config_name, source="ray-traced panel channel, after precoding",
                sites=[Path(s).stem for s in sites], channels_per_site=n_it * batch_size * t,
                ue_speed=[float(sp.min_ut_velocity), float(sp.max_ut_velocity)],
                n_prb=sp.n_size_bwp, bs_array=sp.bs_array,
                ray_tracing=getattr(sp, "ray_tracing", None), seed=seed, mean_power=power)
    return cov, info


def main(argv=None):
    import argparse

    from rxlab._torch import paths
    from rxlab._torch.parameters import Parameters
    a = argparse.ArgumentParser(prog="python -m rxlab.cov.rt", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("config")
    a.add_argument("--sites", nargs="*", help="geo configs; default: the training sites")
    a.add_argument("--ues-per-site", type=int, default=2000)
    a.add_argument("--batch-size", type=int, default=25, help="slots")
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--device", default=None)
    a.add_argument("--out-label", default=None, help="default: the config's cov_label")
    args = a.parse_args(argv)
    sp = Parameters(args.config, system="dummy")
    label = args.out_label or getattr(sp, "cov_label", sp.label)
    cov, info = estimate(args.config, args.sites, args.ues_per_site, args.batch_size,
                         args.seed, args.device)
    d = Path(paths.WEIGHTS_DIR)
    for name, m in cov.items():
        fn = d / f"{label}_{name}_cov_mat.npy"
        if fn.is_symlink():             # never write through a link into another checkout
            raise SystemExit(f"{fn} is a symbolic link; choose another --out-label")
        np.save(fn, m)
    info.update(label=label, created=dt.datetime.now().isoformat(timespec="seconds"))
    (d / f"{label}_cov_mat.json").write_text(json.dumps(info, indent=1))
    print(f"saved {d}/{label}_{{freq,time,space}}_cov_mat.npy (+ .json)")


if __name__ == "__main__":
    main()
