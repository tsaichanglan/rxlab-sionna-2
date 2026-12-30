"""LS, LMMSE and perfect CSI for a panel array, on the same slots.

    python -m rxlab.cov.rt geowm_64x4.cfg                   # covariances first
    python -m rxlab.eval.panel_baselines geowm_64x4.cfg --out logs/panel_baselines

For every evaluation site and Eb/N0, all estimators see the same received slots and
feed the same LMMSE detector and decoder:

ls          LS + linear interpolation
lmmse       the repository's LMMSE (space, frequency, time one after the other)
lmmse_joint :mod:`rxlab._torch.joint_lmmse`, same covariances, one exact filter
perfect     the true channel

With a ``fronthaul`` option these work on the beam streams (``ls``, ``lmmse_joint``,
``perfect``; the covariance follows the beams of each slot), and the same slots are also
received with all TRX: ``ls_trx``, ``lmmse_trx``, ``lmmse_joint_trx``, ``perfect_trx``.

One ``<site>_<snr>.npz`` per point holds the block errors of every slot and user, so any
two receivers can be compared in pairs later. A point that exists with the same settings
is not simulated again. The random numbers of a point depend only on the seed, the site
and the Eb/N0. ``summary.csv`` has BLER and NMSE = sum |h_hat - h|^2 / sum |h|^2.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np
import torch

__all__ = ["ESTIMATORS", "Baselines", "run", "snr_at_bler", "summarise"]

ESTIMATORS = ("ls", "lmmse", "lmmse_joint", "perfect")      # on all TRX


class Baselines:
    """All estimators, one detector and one decoder for one site."""

    def __init__(self, config_name, site, mcs_idx=1, device=None, num_tx=None):
        from rxlab._nrx.sim_source import SimSource
        from sionna.phy.nr import PUSCHLSChannelEstimator
        from rxlab._torch.baseline_rx import BaselineReceiver
        from rxlab._torch.joint_lmmse import JointLMMSEEstimator
        from rxlab._torch.lmmse import LMMSEInterpolator
        from rxlab.build import set_tf32
        from rxlab.cov.rt import site_parameters
        set_tf32(False)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        sp = self.sp = site_parameters(config_name, site, num_tx=num_tx)
        sp.load_cov_mats()
        self.source = SimSource(sp, mcs_arr_eval_idx=mcs_idx).to(self.device)
        self.tx = sp.transmitters[mcs_idx]
        ls = BaselineReceiver(sp, mcs_arr_eval_idx=mcs_idx).to(self.device).eval()
        rg, pc = self.tx.resource_grid, sp.pusch_configs[mcs_idx][0]
        n = rg.fft_size
        covs = (sp.time_cov_mat, sp.freq_cov_mat[:n, :n], sp.space_cov_mat)
        lmmse = PUSCHLSChannelEstimator(          # as baseline_lmmse_lmmse
            rg, dmrs_length=pc.dmrs.length, dmrs_additional_position=pc.dmrs.additional_position,
            num_cdm_groups_without_data=pc.dmrs.num_cdm_groups_without_data,
            interpolator=LMMSEInterpolator(rg.pilot_pattern, *covs, order="s-f-t"))
        self._joint = JointLMMSEEstimator(rg.pilot_pattern, *covs).to(self.device)
        self._trx = dict(ls=ls.est, lmmse=lmmse.to(self.device), lmmse_joint=self._joint)
        self._rx = ls._receiver
        ch = self.channel = sp.channel
        self.reduced = getattr(ch, "reduction", None) is not None
        ch.keep_full = self.reduced
        self.names = ESTIMATORS if not self.reduced else (
            "ls", "lmmse_joint", "perfect", *(f"{e}_trx" for e in ESTIMATORS))

    def _estimates(self, s):
        """Yields (name, y, h_hat, err_var, h)."""
        from rxlab.train.geowm import effective_channel
        zero = torch.zeros(1, device=s.y.device)
        y, h = s.y, effective_channel(s.h, self.tx)
        suffix = ""
        if self.reduced:
            yield "ls", y, *self._trx["ls"](y, s.no), h
            r = self.channel.reduction.covariance(self._joint.cov_space, self.channel.beams)
            yield "lmmse_joint", y, *self._joint(y, s.no, r), h
            yield "perfect", y, h, zero, h
            y, h = self.channel.full
            h, suffix = effective_channel(h, self.tx), "_trx"
        for n, est in self._trx.items():
            yield n + suffix, y, *est(y, s.no), h
        yield "perfect" + suffix, y, h, zero, h

    @torch.inference_mode()
    def batch(self, batch_size, ebno_db):
        """{name: (block errors [B, T] bool, squared error [B, T], channel power [B, T])}"""
        dims = (1, 2, 4, 5, 6)
        s = self.source.sample(batch_size, float(ebno_db))
        out = {}
        for name, y, h_hat, ev, h in self._estimates(s):
            llr = self._rx._layer_demapper(self._rx._mimo_detector(y, h_hat, ev, s.no))
            b_hat, _ = self._rx._tb_decoder(llr)
            out[name] = ((b_hat != s.bits).any(-1), (h_hat - h).abs().square().sum(dims),
                         h.abs().square().sum(dims))
        return out


def _cov_digest(sp):
    h = hashlib.sha256()
    for m in (sp.freq_cov_mat, sp.time_cov_mat, sp.space_cov_mat):
        h.update(m.cpu().numpy().tobytes())
    return h.hexdigest()[:12]


def run(config_name, out, sites=None, ebno_dbs=(-16, -12, -8, -4, 0), slots=6000,
        batch_size=30, mcs_idx=1, seed=42, device=None, num_tx=None):
    from rxlab._torch.parameters import Parameters
    from rxlab.eval.evaluator import git_sha, seed_all
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base = Parameters(config_name, system="dummy", training=False)
    sites = list(sites or base.geo_config_eval_sites)
    leak = set(sites) & set(base.geo_config)
    if leak:
        raise ValueError(f"the covariances come from these sites: {sorted(leak)}")
    n_it = -(-slots // batch_size)
    files = []
    for site in sites:
        name, model = Path(site).stem, None
        model = Baselines(config_name, site, mcs_idx, device, num_tx)
        names = model.names
        meta = dict(config=config_name, site=name, slots=n_it * batch_size,
                    batch_size=batch_size, mcs=base.mcs_index[mcs_idx], seed=seed,
                    cov=_cov_digest(model.sp), device=model.device.type,
                    layers=model.sp.max_num_tx, streams=model.sp.num_rx_antennas,
                    fronthaul=getattr(model.sp, "fronthaul", None), estimators=list(names))
        for snr in ebno_dbs:
            fn = out / f"{name}_{float(snr):+.1f}.npz"
            files.append(fn)
            m = dict(meta, ebno_db=float(snr))
            if fn.exists():
                with np.load(fn) as z:
                    old = json.loads(str(z["meta"]))
                if {k: old.get(k) for k in m} != m:
                    raise ValueError(f"{fn} has other settings; use another --out")
                continue
            seed_all(zlib.crc32(f"{seed}/{name}/{float(snr)}".encode()) % 2**31)
            t0, res = time.perf_counter(), {n: ([], [], []) for n in names}
            for _ in range(n_it):
                for n, v in model.batch(batch_size, snr).items():
                    for acc, x in zip(res[n], v):
                        acc.append(x.cpu())
            dt = time.perf_counter() - t0
            arr = {f"{k}_{n}": torch.cat(x).numpy() for n, v in res.items()
                   for k, x in zip(("err", "se", "power"), v)}
            tmp = fn.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, meta=json.dumps(dict(m, git=git_sha(), seconds=dt)), **arr)
            tmp.rename(fn)
            print(f"{name} {float(snr):+5.1f} dB  " + "  ".join(
                f"{n} {arr[f'err_{n}'].mean():.4f}" for n in names)
                + f"  ({dt:.0f} s)", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return summarise(files, out / "summary.csv")


def snr_at_bler(snr, bler, target=0.1):
    """First Eb/N0 at which log10(BLER), linear between points, reaches ``target``;
    None if the sweep does not cross it."""
    v = np.log10(np.maximum(np.asarray(bler, float), 1e-6))
    t = math.log10(target)
    for i in range(1, len(v)):
        if v[i - 1] > t >= v[i]:
            return float(snr[i - 1] + (snr[i] - snr[i - 1]) * (v[i - 1] - t) / (v[i - 1] - v[i]))
    return None


def summarise(files, csv_file=None):
    """Rows per site, Eb/N0 and estimator. ``bler_ci95``: half width from the spread
    between slots (the users of a slot are not independent)."""
    rows = []
    for fn in files:
        with np.load(fn) as z:
            m = json.loads(str(z["meta"]))
            for n in m["estimators"]:
                e = z[f"err_{n}"].mean(1)
                q = z[f"se_{n}"].sum() / z[f"power_{n}"].sum()
                rows.append(dict(site=m["site"], ebno_db=m["ebno_db"], estimator=n,
                                 blocks=z[f"err_{n}"].size, bler=float(e.mean()),
                                 bler_ci95=float(1.96 * e.std(ddof=1) / len(e) ** 0.5),
                                 nmse_db=float(10 * math.log10(q)) if q > 0 else -math.inf))
    if csv_file:
        with open(csv_file, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def report(rows, target=0.1):
    for site in dict.fromkeys(r["site"] for r in rows):
        print(f"\n{site}: Eb/N0 at BLER {target:g}")
        at = {}
        for n in dict.fromkeys(r["estimator"] for r in rows):
            c = sorted((r["ebno_db"], r["bler"]) for r in rows
                       if r["site"] == site and r["estimator"] == n)
            at[n] = snr_at_bler(*zip(*c), target=target)
            print(f"  {n:12s} " + ("not reached in the sweep" if at[n] is None
                                   else f"{at[n]:6.2f} dB"))
        for s in ("", "_trx"):
            best = [at[n + s] for n in ("lmmse", "lmmse_joint") if at.get(n + s) is not None]
            if best and at.get("perfect" + s) is not None:
                print(f"  best LMMSE{s} is {min(best) - at['perfect' + s]:.2f} dB from "
                      f"perfect{s}")


def main(argv=None):
    a = argparse.ArgumentParser(prog="python -m rxlab.eval.panel_baselines", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("config")
    a.add_argument("--out", required=True)
    a.add_argument("--sites", nargs="*", help="geo configs; default: geo_config_eval_sites")
    a.add_argument("--ebno", type=float, nargs="+", default=[-16, -12, -8, -4, 0])
    a.add_argument("--slots", type=int, default=6000, help="per point; 4 blocks each")
    a.add_argument("--batch-size", type=int, default=30)
    a.add_argument("--mcs-idx", type=int, default=1, help="index into mcs_index (1: MCS 14)")
    a.add_argument("--layers", type=int, default=None, help="users per slot; default: all "
                   "DMRS ports of the config")
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--device", default=None)
    args = a.parse_args(argv)
    report(run(args.config, args.out, args.sites, args.ebno, args.slots, args.batch_size,
               args.mcs_idx, args.seed, args.device, args.layers))


if __name__ == "__main__":
    main()
