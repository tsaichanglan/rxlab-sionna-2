"""Train a detector on MultiStage channel estimates (``rxlab train <config> oampnet|oampep``).

The receiver is ``baseline_multistage_oampnet`` (OAMP-Net2) or ``baseline_multistage_oampep``
(:mod:`rxlab._torch.oamp_ep_detector`). MultiStage has no trainable parameters, so
only the detector's scalars are trained, one set per MCS. The loss is the binary
cross-entropy between the coded bits and the LLRs. Settings: the config's
``oampnet_training``; ``ebno_db`` has one [min, max] per MCS. Training uses the sites of
``geo_config``, validation those of ``geo_config_eval_sites``.

Validation compares, on the same slots, the trained network, the untrained one (classical
OAMP or EP) and the LMMSE detector. The loss of a detector also depends on the scale of its LLRs;
``rxlab.eval.detector_comparison`` measures BLER.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

__all__ = ["DEFAULTS", "MODELS", "DetectorTask", "train", "weights_path", "main"]

MODELS = ("oampnet", "oampep")
DEFAULTS = dict(num_iter=3000, batch_size=8, learning_rate=5e-3, clip_norm=1.0,
                ebno_db=None, log_every=100, val_every=500, val_batches=8)


def weights_path(label, mcs_idx, out_dir=None, model="oampnet"):
    """The file ``rxlab eval`` looks for (rxlab.config.presets)."""
    from rxlab._torch import paths
    return Path(out_dir or paths.WEIGHTS_DIR) / f"{label}_ms_{model}_mcs{mcs_idx}_weights.pt"


class DetectorTask:
    """Simulated slots, MultiStage estimates and coded bits for one set of sites."""

    def __init__(self, config_name, mcs_idx, device, sites=None, per_stream=None,
                 model="oampnet", layers=None):
        from sionna.phy.ofdm import LinearDetector

        from rxlab._nrx.sim_source import SimSource
        from rxlab._torch.baseline_rx import BaselineReceiver
        from rxlab._torch.parameters import Parameters
        sp = Parameters(config_name, system="dummy", training=True)
        if sites is not None:
            sp.geo_config = sites
        if per_stream is not None:
            sp.oampnet_per_stream = per_stream
        if layers is not None:
            setattr(sp, f"{model}_num_iter", layers)
        sp.system = f"baseline_multistage_{model}"
        sp.re_init()
        self.sp, self.device = sp, device
        # fixed DMRS (training=False): MultiStage keeps the pilots it was built with
        self.source = SimSource(sp, mcs_arr_eval_idx=mcs_idx).to(device)
        self.tx = sp.transmitters[mcs_idx]
        self.rx = BaselineReceiver(sp, mcs_arr_eval_idx=mcs_idx).to(device).eval()
        self.detector = self.rx._receiver._mimo_detector
        self.net = self.detector.detector
        self.lmmse = LinearDetector(
            "lmmse", "bit", sp.demapping_type, self.tx.resource_grid, sp.sm,
            constellation_type="qam",
            num_bits_per_symbol=self.tx._num_bits_per_symbol).to(device)
        with torch.no_grad():                      # creates the parameters
            self.llr(self.detector, self.batch(1, 0.))

    @torch.no_grad()
    def batch(self, batch_size, ebno_db):
        """(y, h_hat, err_var, no, coded bits [B, T, n])"""
        s = self.source.sample(batch_size, ebno_db)
        return (s.y, *self.rx.est(s.y, s.no), s.no, self.tx._tb_encoder(s.bits))

    def llr(self, detector, batch):
        """LLRs of the coded bits, [B, T, n]."""
        y, h_hat, ev, no, _ = batch
        return self.rx._receiver._layer_demapper(detector(y, h_hat, ev, no))

    def loss(self, detector, batch):
        llr = self.llr(detector, batch)
        assert llr.shape == batch[-1].shape, (llr.shape, batch[-1].shape)
        # / ln 2: bits per coded bit, 1 = no information
        return F.binary_cross_entropy_with_logits(llr, batch[-1].to(llr)) / math.log(2)


@torch.no_grad()
def validate(task, classical, ebnos, batches, batch_size, seed=1234):
    import sionna.phy

    from rxlab.eval.evaluator import seed_all
    state = torch.get_rng_state()
    seed_all(seed)
    rows = []
    for e in ebnos:
        r = dict(ebno_db=float(e), net=0., classical=0., lmmse=0.)
        for _ in range(batches):
            b = task.batch(batch_size, float(e))
            for k, d in (("net", task.detector), ("classical", classical),
                         ("lmmse", task.lmmse)):
                r[k] += task.loss(d, b).item() / batches
        rows.append(r)
    torch.set_rng_state(state)
    sionna.phy.config.seed = int(torch.randint(2**31 - 1, ()))
    return rows


def train(config_name, mcs_idx=1, seed=0, device=None, out_dir=None, logdir=None,
          per_stream=None, model="oampnet", layers=None, **overrides):
    import copy

    from rxlab._torch import paths
    from rxlab.eval.evaluator import seed_all
    from rxlab.train import weights as W
    seed_all(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    task = DetectorTask(config_name, mcs_idx, dev, None, per_stream, model, layers)
    sp = task.sp
    cfg = dict(DEFAULTS)
    for src in (getattr(sp, "oampnet_training", {}),
                {k: v for k, v in overrides.items() if v is not None}):
        unknown = set(src) - set(DEFAULTS)
        if unknown:
            raise KeyError(f"unknown oampnet_training option(s): {sorted(unknown)}")
        cfg.update(src)
    val_sites = sp.geo_config_eval_sites
    if set(val_sites) & set(sp.geo_config):
        raise ValueError("geo_config_eval_sites overlaps the training sites")
    val_task = DetectorTask(config_name, mcs_idx, dev, val_sites, per_stream, model, layers)
    classical = copy.deepcopy(val_task.detector)
    net = task.net
    val_task.detector._detector = net              # validates the weights being trained

    lo, hi = cfg["ebno_db"][mcs_idx]
    n_iter = int(cfg["num_iter"])
    opt = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_iter, 0.02 * cfg["learning_rate"])
    fn = weights_path(sp.label, mcs_idx, out_dir, model)
    logdir = Path(logdir or Path(paths.ROOT).parent / "logs" / "train" /
                  f"{sp.label}_{model}_mcs{mcs_idx}")
    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / "config.json").write_text(json.dumps(
        dict(cfg, seed=seed, config=config_name, mcs=sp.mcs_index[mcs_idx],
             model=model, layers=net.num_iter,
             per_stream=getattr(net, "per_stream", None)), indent=1))
    print(f"{model}: {sum(p.numel() for p in net.parameters())} parameters, MCS "
          f"{sp.mcs_index[mcs_idx]}, Eb/N0 {lo}..{hi} dB, {n_iter} iterations on {dev}",
          flush=True)
    acc, skipped, t0 = 0., 0, time.time()
    with open(logdir / "train.csv", "w", newline="") as f1, \
            open(logdir / "val.csv", "w", newline="") as f2:
        log = csv.writer(f1)
        log.writerow(["iter", "loss", "skipped", "s_per_iter"])
        val = csv.DictWriter(f2, ["iter", "ebno_db", "net", "classical", "lmmse"])
        val.writeheader()
        for it in range(1, n_iter + 1):
            ebno = lo + (hi - lo) * torch.rand(cfg["batch_size"], device=dev)
            loss = task.loss(task.detector, task.batch(cfg["batch_size"], ebno))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip_norm"])
            if torch.isfinite(gn):
                opt.step()
            else:
                skipped += 1
            sched.step()
            acc += loss.detach()
            if it % cfg["log_every"] == 0:
                dt = (time.time() - t0) / cfg["log_every"]
                m = float(acc) / cfg["log_every"]
                log.writerow([it, f"{m:.6g}", skipped, f"{dt:.4f}"])
                f1.flush()
                print(f"iter {it}: loss {m:.4f}  {dt:.3f} s/iter  skipped {skipped}", flush=True)
                acc, t0 = 0., time.time()
            if it % cfg["val_every"] == 0 or it == n_iter:
                if not W.all_finite(net):
                    raise FloatingPointError(f"non-finite weights at iteration {it}")
                W.save_weights(net, fn)
                for r in validate(val_task, classical, torch.linspace(lo, hi, 5),
                                  cfg["val_batches"], cfg["batch_size"]):
                    val.writerow(dict(iter=it, **r))
                    print("  val " + "  ".join(f"{k} {v:.4f}" for k, v in r.items()), flush=True)
                f2.flush()
                t0 = time.time()
    for n, p in net.named_parameters():
        print(n, [round(v, 4) for v in p.detach().flatten().tolist()])
    print(f"weights: {fn}")
    return fn


def main(argv=None):
    a = argparse.ArgumentParser(prog="rxlab train <config> <oampnet|oampep>", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("config")
    a.add_argument("system", choices=MODELS)
    a.add_argument("--mcs-idx", type=int, default=1, help="index into mcs_index")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--device", default=None)
    a.add_argument("--out-dir", default=None)
    a.add_argument("--logdir", default=None)
    a.add_argument("--per-stream", action=argparse.BooleanOptionalAction, default=None,
                   help="error variance and scalars per stream; default: the config's "
                        "oampnet_per_stream. rxlab eval needs the config's")
    a.add_argument("--layers", type=int, default=None, help="default: the config's "
                   "oampnet_num_iter / oampep_num_iter")
    a.add_argument("--iters", dest="num_iter", type=int, default=None)
    a.add_argument("--batch-size", type=int, default=None)
    a.add_argument("--val-every", type=int, default=None)
    a.add_argument("--log-every", type=int, default=None)
    args = vars(a.parse_args(argv))
    args["model"] = args.pop("system")
    train(args.pop("config"), **args)


if __name__ == "__main__":
    main()
