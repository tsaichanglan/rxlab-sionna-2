"""BLER of OAMP-Net2 and the LMMSE detector on the same slots and channel estimates.

    python -m rxlab.cov.rt oampnet_32x4_n78.cfg
    rxlab train oampnet_32x4_n78.cfg oampnet --mcs-idx 1
    python -m rxlab.eval.detector_comparison oampnet_32x4_n78.cfg --mcs-idx 1 --out <dir>

Slots, decoder, files and statistics are those of :mod:`rxlab.eval.panel_baselines`.
With MultiStage estimates (``ms_``) and with the true channel (``perfect_``):

lmmse     LMMSE detector
oampnet   OAMP-Net2 of the paper, one error variance for all streams; trained on MultiStage
          estimates (also used with the true channel)
oampnetps the same with an error variance and scalars per stream (``--weights-ps``)
oamp      oampnet untrained, i.e. classical OAMP (MultiStage only)
oampep    :mod:`rxlab._torch.oamp_ep_detector` (``--weights-ep``)
lmmsecal  oampep with one layer: LMMSE with learned LLR scaling (``--weights-cal``)
kbest     K-best with 64 paths, a non-linear reference
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from rxlab.eval import panel_baselines as pb

__all__ = ["DetectorComparison", "NAMES", "paired", "main"]

NAMES = ("ms_lmmse", "ms_oamp", "ms_oampnet", "ms_oampnetps", "ms_lmmsecal", "ms_oampep",
         "ms_kbest",
         "perfect_lmmse", "perfect_oampnet", "perfect_oampnetps",
         "perfect_lmmsecal", "perfect_oampep", "perfect_kbest")


class DetectorComparison:
    """Same interface as :class:`rxlab.eval.panel_baselines.Baselines`."""

    weights = {}                # {"oampnet" | "oampnetps" | "oampep" | "lmmsecal": file}
    detectors = None            # restrict to these

    def __init__(self, config_name, site, mcs_idx=1, device=None, num_tx=None):
        from sionna.phy.ofdm import KBestDetector, LinearDetector

        from rxlab._nrx.sim_source import SimSource
        from rxlab._torch.baseline_rx import BaselineReceiver
        from rxlab._torch.oamp_ep_detector import OFDMOAMPEPDetector
        from rxlab._torch.oampnet_detector import OFDMOAMPNet2Detector
        from rxlab.build import set_tf32
        from rxlab.cov.rt import site_parameters
        set_tf32(False)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        sp = self.sp = site_parameters(config_name, site, "baseline_multistage_oampnet", num_tx)
        self.source = SimSource(sp, mcs_arr_eval_idx=mcs_idx).to(self.device)
        self.tx = sp.transmitters[mcs_idx]
        rx = BaselineReceiver(sp, mcs_arr_eval_idx=mcs_idx).to(self.device).eval()
        self.est, self._rx = rx.est, rx._receiver
        rg, q = self.tx.resource_grid, self.tx._num_bits_per_symbol
        qam = dict(constellation_type="qam", num_bits_per_symbol=q)

        def oamp(per_stream=False):
            return OFDMOAMPNet2Detector(
                "bit", rg, sp.sm, num_iter=getattr(sp, "oampnet_num_iter", 4),
                demapping_method=sp.demapping_type, per_stream=per_stream,
                diag_load=getattr(sp, "oampnet_diag_load", 1e-6), **qam)

        def learned(name):
            if name.startswith("oampnet"):
                return oamp(name == "oampnetps")
            w = torch.load(self.weights[name], map_location="cpu", weights_only=True)
            return OFDMOAMPEPDetector(rg, sp.sm, q, num_iter=len(w["beta"]) + 1,
                                      demapping_method=sp.demapping_type)
        self._det = dict(
            lmmse=LinearDetector("lmmse", "bit", sp.demapping_type, rg, sp.sm, **qam),
            oamp=oamp(), **{k: learned(k) for k in self.weights},
            kbest=KBestDetector("bit", sp.max_num_tx, 64, rg, sp.sm, **qam))
        self._det = {k: d.to(self.device) for k, d in self._det.items()
                     if not self.detectors or k in self.detectors}
        with torch.no_grad():                       # creates the parameters
            s = self.source.sample(1, 0.)
            for k, fn in self.weights.items():
                self._det[k](s.y, *self.est(s.y, s.no), s.no)
                self._det[k].detector.load_state_dict(
                    torch.load(fn, map_location=self.device, weights_only=True))
        self.names = [n for n in NAMES if n.split("_")[1] in self._det]

    @torch.inference_mode()
    def batch(self, batch_size, ebno_db):
        from rxlab.train.geowm import effective_channel
        dims = (1, 2, 4, 5, 6)
        s = self.source.sample(batch_size, float(ebno_db))
        h = effective_channel(s.h, self.tx)
        csi = dict(ms=self.est(s.y, s.no), perfect=(h, torch.zeros(1, device=h.device)))
        out = {}
        for name in self.names:
            c, d = name.split("_")
            h_hat, ev = csi[c]
            llr = self._rx._layer_demapper(self._det[d](s.y, h_hat, ev, s.no))
            b_hat, _ = self._rx._tb_decoder(llr)
            out[name] = ((b_hat != s.bits).any(-1), (h_hat - h).abs().square().sum(dims),
                         h.abs().square().sum(dims))
        return out


def paired(out, sites, ebno_dbs, a, b):
    """[(Eb/N0, BLER a, BLER b, a - b, 95% half width)], sites pooled. The slot is the
    unit: its users share noise and interference."""
    rows = []
    for e in ebno_dbs:
        z = [np.load(Path(out) / f"{Path(s).stem}_{float(e):+.1f}.npz") for s in sites]
        x, y = (np.stack([d[f"err_{n}"].mean(1) for d in z]) for n in (a, b))
        d = x - y                                   # [site, slot]
        ci = 1.96 * np.sqrt((d.var(1, ddof=1) / d.shape[1]).sum()) / len(d)
        rows.append((e, x.mean(), y.mean(), d.mean(), ci))
    return rows


def main(argv=None):
    from rxlab._torch.parameters import Parameters
    from rxlab.train.detector import weights_path
    a = argparse.ArgumentParser(prog="python -m rxlab.eval.detector_comparison",
                                description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("config")
    a.add_argument("--out", required=True, help="one directory per MCS and weights file")
    a.add_argument("--weights", default=None, help="default: where rxlab train saves them")
    a.add_argument("--weights-ps", default=None, help="weights trained with --per-stream")
    a.add_argument("--weights-ep", default=None, help="weights of rxlab train ... oampep")
    a.add_argument("--weights-cal", default=None, help="the same, trained with --layers 1")
    a.add_argument("--detectors", nargs="*", help="default: all with weights; lmmse is needed")
    a.add_argument("--sites", nargs="*", help="geo configs; default: geo_config_eval_sites")
    a.add_argument("--ebno", type=float, nargs="+", default=[-12, -8, -4, 0, 4, 8])
    a.add_argument("--slots", type=int, default=1500, help="per site and Eb/N0; 4 blocks each")
    a.add_argument("--batch-size", type=int, default=30)
    a.add_argument("--mcs-idx", type=int, default=1, help="index into mcs_index")
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--device", default=None)
    args = a.parse_args(argv)
    sp = Parameters(args.config, system="dummy")
    fns = dict(oampnet=args.weights or weights_path(sp.label, args.mcs_idx),
               oampnetps=args.weights_ps, oampep=args.weights_ep, lmmsecal=args.weights_cal)
    fns = {k: Path(v) for k, v in fns.items()
           if v and (not args.detectors or k in args.detectors)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # stored points are reused: they must come from the same weights
    sha = hashlib.sha256(b"".join(f.read_bytes() for f in fns.values())).hexdigest()
    mark = out / "weights.sha256"
    if mark.exists() and mark.read_text() != sha:
        raise SystemExit(f"{out} was made with other weights; use another --out")
    mark.write_text(sha)
    DetectorComparison.weights, DetectorComparison.detectors = fns, args.detectors
    pb.Baselines = DetectorComparison               # the model that pb.run builds per site
    sites = args.sites or sp.geo_config_eval_sites
    rows = pb.run(args.config, out, sites, args.ebno, args.slots, args.batch_size,
                  args.mcs_idx, args.seed, args.device)
    names = [n for n in NAMES if n.split("_")[1] in
             (args.detectors or ("lmmse", "oamp", "kbest", *fns))]
    print(f"\nMCS {sp.mcs_index[args.mcs_idx]}, {len(sites)} sites pooled\nEb/N0  "
          + "  ".join(f"{n:>17s}" for n in names))
    pool = {n: [np.mean([r["bler"] for r in rows if r["estimator"] == n and r["ebno_db"] == e])
                for e in args.ebno] for n in names}
    for i, e in enumerate(args.ebno):
        print(f"{e:+5.1f}  " + "  ".join(f"{pool[n][i]:17.4f}" for n in names))
    at = {n: pb.snr_at_bler(args.ebno, pool[n]) for n in names}
    print("@10%   " + "  ".join(f"{'-' if at[n] is None else format(at[n], '.2f'):>17s}"
                                for n in names))
    for c in ("ms", "perfect"):
        for k in fns:
            print(f"\n{c}: BLER of lmmse minus {k}, paired, 95% interval")
            for e, _, _, d, ci in paired(out, sites, args.ebno, f"{c}_lmmse", f"{c}_{k}"):
                print(f"{e:+5.1f}  {d:+.4f} +- {ci:.4f}")


if __name__ == "__main__":
    main()
