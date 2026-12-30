"""BLER and NMSE of MultiStage, ARA, CHEA and geowm next to LS, LMMSE and perfect CSI.

    python -m rxlab.eval.estimator_comparison geowm_64x4.cfg --out <dir> --weights-dir <dir>

The slots, detector and decoder are those of :mod:`rxlab.eval.panel_baselines`: all
estimators see the same received signal. ``--weights-dir`` holds the covariances
(``{cov_label}_*_cov_mat.npy``) and the trained networks (``{label}_{ara,chea,geowm}_weights.pt``).

``ms_<order>_<in>-<out>`` is MultiStage with that smoothing order (f: frequency; sft: space,
frequency, time) and frequency windows of <in> PRB, of which <out> are used.

The LMMSE detector also needs the error variance of the channel estimate. ``<name>`` uses
the estimator's own; ARA and CHEA only hand on that of LS. ``<name>_cal`` uses one constant,
the mean squared error of that estimator on the training sites at the same Eb/N0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from rxlab.eval import panel_baselines as pb

__all__ = ["MS", "Comparison", "calibrate", "main"]

MS = {f"ms_{o.replace('-', '')}_{i}-{n}": (o, (i, n))
      for o in ("f", "s-f-t") for i, n in ((4, 2), (2, 2))}


class Comparison(pb.Baselines):
    weights_dir = None
    calibration = None              # {name: {str(Eb/N0): mean squared error}}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.reduced:
            raise ValueError("the networks and MultiStage are not adapted to beam streams")
        from rxlab._torch.baseline_rx import _geowm_estimator
        from rxlab._torch.multistage_estimator import MultiStageChannelEstimator, centre_freq_cov
        from rxlab.train.chest import _weights, build
        sp, rg = self.sp, self.tx.resource_grid
        pc = sp.pusch_configs[0][0]
        dmrs = dict(dmrs_length=pc.dmrs.length,
                    dmrs_additional_position=pc.dmrs.additional_position,
                    num_cdm_groups_without_data=pc.dmrs.num_cdm_groups_without_data)
        n = rg.fft_size
        covs = [torch.as_tensor(c).to(self.device) for c in
                (sp.time_cov_mat, centre_freq_cov(sp.freq_cov_mat[:n, :n]), sp.space_cov_mat)]
        self._ms = {k: MultiStageChannelEstimator(
            resource_grid=rg, **dmrs, freq_window=w, window_cov=covs, order=o,
            device=str(rg.pilot_pattern.pilots.device)).to(self.device) for k, (o, w) in MS.items()}

        def load(net, name):
            net.load_state_dict(torch.load(_weights(sp.label, name, self.weights_dir),
                                           map_location=self.device, weights_only=True))
            net.eval()
        self._nets = {}
        for m in ("ara", "chea"):
            self._nets[m], net = build(SimpleNamespace(sp=sp, tx=self.tx, device=self.device), m)
            load(net, m)
        self._geowm = _geowm_estimator(sp, rg, dmrs).to(self.device)
        load(self._geowm._net, "geowm")
        self._base = ["ls", "lmmse_joint", *MS, "ara", "chea", "geowm"]
        self.names = [*self._base, "perfect"] + (
            [f"{k}_cal" for k in self._base] if self.calibration else [])
        self._ebno = None

    def batch(self, batch_size, ebno_db):
        self._ebno = str(float(ebno_db))
        return super().batch(batch_size, ebno_db)

    def _estimates(self, s):
        from rxlab.train.chest import _denoise
        from rxlab.train.geowm import _autocast, effective_channel
        y, h = s.y, effective_channel(s.h, self.tx)
        est = {"ls": self._trx["ls"](y, s.no), "lmmse_joint": self._joint(y, s.no)}
        est.update({k: m(y, s.no) for k, m in self._ms.items()})
        with _autocast(self.device):
            for k, m in self._nets.items():
                est[k] = _denoise(m, est["ls"][0]), est["ls"][1]
            est["geowm"] = self._geowm(y, s.no)
        for k, (h_hat, ev) in est.items():
            yield k, y, h_hat, ev.real.float(), h
            if self.calibration:
                yield f"{k}_cal", y, h_hat, h.new_full(
                    (1,) * h.dim(), self.calibration[k][self._ebno]).real, h
        yield "perfect", y, h, torch.zeros(1, device=y.device), h

    @torch.inference_mode()
    def errors(self, batch_size, ebno_db):
        """{name: mean squared error per channel entry}, without detection."""
        s = self.source.sample(batch_size, float(ebno_db))
        return {k: (e - h).abs().square().mean().item()
                for k, _, e, _, h in self._estimates(s) if k != "perfect"}


def calibrate(config_name, sites, ebno_dbs, slots=60, batch_size=30, mcs_idx=1, seed=7,
              device=None):
    """Mean squared error of every estimator per Eb/N0, averaged over ``sites``."""
    from rxlab.eval.evaluator import seed_all
    seed_all(seed)
    tot, n = {}, len(sites) * -(-slots // batch_size)
    for site in sites:
        model = Comparison(config_name, site, mcs_idx, device)
        for snr in ebno_dbs:
            for _ in range(n // len(sites)):
                for k, v in model.errors(batch_size, snr).items():
                    d = tot.setdefault(k, {})
                    d[str(float(snr))] = d.get(str(float(snr)), 0.) + v / n
        print(f"calibrated on {Path(site).stem}", flush=True)
        del model
        torch.cuda.empty_cache()
    return tot


def main(argv=None):
    from rxlab._torch import paths
    from rxlab._torch.parameters import Parameters
    a = argparse.ArgumentParser(prog="python -m rxlab.eval.estimator_comparison",
                                description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("config")
    a.add_argument("--out", required=True)
    a.add_argument("--weights-dir", required=True)
    a.add_argument("--sites", nargs="*", help="geo configs; default: geo_config_eval_sites")
    a.add_argument("--ebno", type=float, nargs="+", default=[-12, -8, -4, 0, 4])
    a.add_argument("--slots", type=int, default=1500, help="per site and Eb/N0; 4 blocks each")
    a.add_argument("--cal-slots", type=int, default=60, help="per training site and Eb/N0")
    a.add_argument("--cal-sites", nargs="*", help="default: geo_config (training sites)")
    a.add_argument("--batch-size", type=int, default=30)
    a.add_argument("--mcs-idx", type=int, default=1, help="index into mcs_index (1: MCS 14)")
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--device", default=None)
    args = a.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Comparison.weights_dir = paths.WEIGHTS_DIR = str(Path(args.weights_dir).resolve())
    Comparison.calibration = None
    fn = out / "calibration.json"
    want = dict(ebno=args.ebno, slots=args.cal_slots, mcs_idx=args.mcs_idx,
                sites=args.cal_sites or list(Parameters(args.config, system="dummy").geo_config))
    if fn.exists():
        saved = json.loads(fn.read_text())
        if saved["settings"] != want:
            raise SystemExit(f"{fn} has other settings; use another --out")
    else:
        saved = dict(settings=want, mse=calibrate(args.config, want["sites"], args.ebno,
                                                  args.cal_slots, args.batch_size, args.mcs_idx,
                                                  device=args.device))
        fn.write_text(json.dumps(saved, indent=1))
    Comparison.calibration = saved["mse"]
    pb.Baselines = Comparison                   # the model that pb.run builds per site
    rows = pb.run(args.config, out, args.sites, args.ebno, args.slots, args.batch_size,
                  args.mcs_idx, args.seed, args.device)
    pb.report(rows)


if __name__ == "__main__":
    main()
