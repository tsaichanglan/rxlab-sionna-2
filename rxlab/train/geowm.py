"""Train the geometry-aware estimator (``rxlab train <config> geowm``).

The network of :class:`rxlab._torch.geo_wm_estimator.GeoWMChannelEstimator` is
trained on channel estimation alone (no detector, no decoder). Settings are the
config's ``geowm_training`` dict. Each iteration draws one training site
(``geo_config``), so the cloud always belongs to the simulated channel; with
probability ``geo_dropout`` the cloud is left out, so the network also works
without one.

Loss (EMWM, arXiv:2608.17769, Eq. (28)) on the effective channel after
precoding, normalised per user (see :func:`estimation_loss`): amplitude + phase
+ NMSE. The phase error is
weighted by the channel power (no wrapping, no weight on faded REs). A
Gaussian likelihood term trains the error-variance output only.

Validation runs on ``geo_config_eval_sites`` (sites not used in training) and
reports the NMSE of LS + linear and of the network with the right cloud, without
a cloud, and with **another site's cloud**. If the last one is as good as the
first, the geometry is not being used.

SNR here is Es/N0 per resource element, whatever the config's ``ebno`` says.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

__all__ = ["effective_channel", "estimation_loss", "GeoWMTask", "train", "main"]

DEFAULTS = dict(num_iter=100_000, batch_size=8, learning_rate=2e-4, warmup=1000,
                weight_decay=0.01, clip_norm=1.0, snr_db=[-5.0, 25.0], geo_dropout=0.1,
                err_var_weight=0.01, log_every=100, val_every=5000, val_batches=10,
                val_snr_db=[-5.0, 0.0, 5.0, 10.0, 15.0, 20.0],
                pretrained=None, shuffle_pretrained=False)


def effective_channel(h, transmitter):
    """[B,R,A,T,ntx,S,F] -> [B,R,A,T,L,S,F]: the channel after precoding, which
    is what a DMRS estimator estimates."""
    pre = getattr(transmitter, "_precoder", None)
    if pre is None:
        return h
    return torch.einsum("bratnsf,tnl->bratlsf", h, pre._w.to(h))


def estimation_loss(h_hat, err_var, h, ref_err_var, err_var_weight=0.0):
    """All inputs [B,R,A,T,L,S,F]; ``ref_err_var`` is the classical estimate's error
    variance. Returns (loss, dict of terms).

    Errors are divided by (channel power + ref_err_var) per user, not by the
    power alone: precoding can cancel a link almost completely, and its NMSE
    would then outweigh the rest of the batch by orders of magnitude."""
    dims = (2, 5, 6)
    p = (h.abs().square() + ref_err_var).mean(dims).clamp_min(1e-12)      # per user
    err = h_hat - h
    e2 = err.real.square() + err.imag.square()
    m_hat = (h_hat.real.square() + h_hat.imag.square() + 1e-12).sqrt()
    m = h.abs()
    amp = ((m_hat - m).square().mean(dims) / p).mean()
    # 2 |h|^2 (1 - cos dphi), written without the angle
    cos = (h_hat.real * h.real + h_hat.imag * h.imag) / (m_hat * m).clamp_min(1e-9)
    pha = ((2 * m.square() * (1 - cos)).mean(dims) / p).mean()
    nmse = (e2.mean(dims) / p).mean()
    loss = amp + pha + nmse
    terms = dict(amp=amp, phase=pha, nmse=nmse)
    if err_var_weight:
        v = err_var.clamp_min(1e-12)
        nll = (e2.detach() / v + v.log()).mean()
        loss = loss + err_var_weight * nll
        terms["nll"] = nll
    return loss, {k: v.detach() for k, v in terms.items()}


class GeoWMTask:
    """Simulated batches + the estimator, for one ``Parameters`` object.

    The estimator is always the task's own: ``SimSource(training=True)`` redraws
    this object's DMRS, which the LS step must divide by. Pass ``net`` to share
    the network with another task."""

    def __init__(self, sys_parameters, device, net=None):
        from rxlab._nrx.sim_source import SimSource
        from rxlab._torch.baseline_rx import _geowm_estimator
        sp = self.sp = sys_parameters
        sp.ebno = False
        self.device = device
        pc = sp.pusch_configs[0][0]
        self.source = SimSource(sp, training=True).to(device)
        self.tx = sp.transmitters[0]
        self.est = _geowm_estimator(sp, self.tx.resource_grid, dict(
            dmrs_length=pc.dmrs.length,
            dmrs_additional_position=pc.dmrs.additional_position,
            num_cdm_groups_without_data=pc.dmrs.num_cdm_groups_without_data)).to(device)
        if net is not None:
            self.est._net = net
        from rxlab.data.rt import load_grid
        n = (getattr(sp, "geowm_net", None) or {}).get("grid_size")
        # (cloud, height grid) per site; without a grid, the cloud of the geo config
        self.geometry = [load_grid(p, n) for p in sp.geo_config_paths()] if n else \
            [(c, None) for c in self.clouds]

    @property
    def site(self):
        """Index of the last batch's site, or None (channel without geometry)."""
        return getattr(self.sp.channel, "current_site", None)

    @property
    def clouds(self):
        return getattr(self.sp.channel, "clouds", [])

    def batch(self, batch_size, snr_db):
        """(classical estimate tuple, target channel); no gradients."""
        with torch.no_grad():
            b = self.source.sample(batch_size, snr_db, mcs_arr_eval_idx=0)
            return self.est.classical(b.y, b.no), effective_channel(b.h, self.tx)

    def use_cloud(self, i):
        if i is None:
            self.est.set_environment(None)
        else:
            points, grid = self.geometry[i]
            self.est.set_environment(points, key=i, grid=grid)


def _autocast(device):
    return torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")


@torch.no_grad()
def validate(task, snrs, batches, batch_size, seed=1234):
    """NMSE [dB] per SNR for the classical estimate and the network with the
    right / no / another site's cloud, on the same batches."""
    import sionna.phy
    from rxlab.eval.evaluator import seed_all
    state = torch.get_rng_state()
    seed_all(seed)
    rows = []
    n = len(task.clouds)
    for snr in snrs:
        err, ref = {}, 0.0
        for _ in range(batches):
            cl, h = task.batch(batch_size, float(snr))
            ref += h.abs().square().sum().item()
            err["base"] = err.get("base", 0.) + (cl[0] - h).abs().square().sum().item()
            i = task.site
            variants = {"no_cloud": None}
            if i is not None:
                variants["net"] = i
                if n > 1:
                    variants["wrong_cloud"] = (i + 1) % n
            for name, c in variants.items():
                task.use_cloud(c)
                with _autocast(task.device):
                    h_hat, _ = task.est.refine(*cl)
                err[name] = err.get(name, 0.) + (h_hat - h).abs().square().sum().item()
        rows.append(dict(snr_db=float(snr),
                         **{k: 10 * math.log10(v / ref) for k, v in err.items()}))
    torch.set_rng_state(state)
    sionna.phy.config.seed = int(torch.randint(2**31 - 1, ()))
    return rows


def weights_path(label, out_dir=None):
    from rxlab._torch import paths
    return Path(out_dir or paths.WEIGHTS_DIR) / f"{label}_geowm_weights.pt"


def train(config_name, seed=0, device=None, out_dir=None, logdir=None, resume=False,
          verbose=True, **overrides):
    from rxlab._torch import paths
    from rxlab._torch.parameters import Parameters
    from rxlab.eval.evaluator import seed_all
    from rxlab.train import weights as W

    seed_all(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    system = "baseline_geowm_lmmse"
    sp = Parameters(config_name, system=system, training=True)
    cfg = dict(DEFAULTS)
    for src in (getattr(sp, "geowm_training", {}),
                {k: v for k, v in overrides.items() if v is not None}):
        unknown = set(src) - set(DEFAULTS)
        if unknown:
            raise KeyError(f"unknown geowm_training option(s): {sorted(unknown)}")
        cfg.update(src)
    task = GeoWMTask(sp, dev)
    val_sites = getattr(sp, "geo_config_eval_sites", None)
    val_task = task
    if val_sites:
        if set(val_sites) & set(getattr(sp, "geo_config", [])):
            raise ValueError("geo_config_eval_sites overlaps the training sites")
        vp = Parameters(config_name, system="dummy", training=True)
        vp.geo_config, vp.system = val_sites, system
        vp.re_init()
        val_task = GeoWMTask(vp, dev, net=task.est._net)

    net = task.est._net
    if cfg["pretrained"] and not resume:
        from rxlab._torch.geo_wm_estimator import load_mirror_backbone
        load_mirror_backbone(net.backbone, Path(cfg["pretrained"]).expanduser(),
                             shuffle=cfg["shuffle_pretrained"], seed=seed)
        print(f"geowm: backbone from {cfg['pretrained']}"
              + (", entries shuffled" if cfg["shuffle_pretrained"] else ""), flush=True)
    params = [p for p in net.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() > 1]
    rest = [p for p in params if p.dim() <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                             {"params": rest, "weight_decay": 0.0}],
                            lr=cfg["learning_rate"], betas=(0.9, 0.95))
    n_iter, warm = int(cfg["num_iter"]), max(int(cfg["warmup"]), 1)

    def lr_at(i):
        if i < warm:
            return (i + 1) / warm
        t = (i - warm) / max(n_iter - warm, 1)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    fn = weights_path(sp.label, out_dir)
    logdir = Path(logdir or Path(paths.ROOT).parent / "logs" / "train" / f"{sp.label}_geowm")
    logdir.mkdir(parents=True, exist_ok=True)
    state_fn, start = logdir / "state.pt", 0
    if resume:
        st = torch.load(state_fn, map_location=dev, weights_only=True)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        start = int(st["iter"])
    (logdir / "config.json").write_text(json.dumps(dict(cfg, seed=seed, config=config_name),
                                                   indent=1))
    print(f"geowm: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters "
          f"({sum(p.numel() for p in params) / 1e6:.1f}M trained), "
          f"{len(task.clouds)} training sites, {len(val_task.clouds)} validation sites, "
          f"iterations {start}..{n_iter} on {dev}", flush=True)
    log = open(logdir / "train.csv", "a" if resume else "w", newline="")
    val = open(logdir / "val.csv", "a" if resume else "w", newline="")
    wlog, wval = csv.writer(log), None

    def save(i):
        if not W.all_finite(net):
            raise FloatingPointError(f"non-finite weights at iteration {i}; the last good "
                                     f"ones are in {fn}")
        W.save_weights(net, fn)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), iter=i), state_fn)

    lo, hi = cfg["snr_db"]
    acc, t0, skipped = {}, time.time(), 0
    for i in range(start, n_iter):
        for g in opt.param_groups:
            g["lr"] = cfg["learning_rate"] * lr_at(i)
        snr = lo + (hi - lo) * torch.rand(cfg["batch_size"], device=dev)
        cl, h = task.batch(cfg["batch_size"], snr)
        drop = torch.rand(()).item() < cfg["geo_dropout"]
        task.use_cloud(None if drop else task.site)
        with _autocast(dev):
            h_hat, ev = task.est.refine(*cl)
        loss, terms = estimation_loss(h_hat, ev, h, cl[1], cfg["err_var_weight"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip_norm"])
        if torch.isfinite(gn):
            opt.step()
        else:
            skipped += 1
        with torch.no_grad():
            base = estimation_loss(cl[0], cl[1], h, cl[1])[1]["nmse"]
        for k, v in dict(terms, loss=loss.detach(), base_nmse=base).items():
            acc[k] = acc.get(k, 0.) + v
        it = i + 1
        if it % cfg["log_every"] == 0:
            m = {k: float(v) / cfg["log_every"] for k, v in acc.items()}
            dt = (time.time() - t0) / cfg["log_every"]
            if log.tell() == 0:
                wlog.writerow(["iter", *m, "skipped", "s_per_iter"])
            wlog.writerow([it, *(f"{v:.6g}" for v in m.values()), skipped, f"{dt:.4f}"])
            log.flush()
            if verbose:
                print(f"iter {it}: loss {m['loss']:.4f}  nmse {m['nmse']:.4f} "
                      f"(classical {m['base_nmse']:.4f})  {dt:.3f} s/iter"
                      + (f"  skipped {skipped}" if skipped else ""), flush=True)
            acc, t0 = {}, time.time()
        if it % cfg["val_every"] == 0 or it == n_iter:
            save(it)
            rows = validate(val_task, cfg["val_snr_db"], cfg["val_batches"],
                            cfg["batch_size"])
            for r in rows:
                if wval is None:
                    wval = csv.DictWriter(val, ["iter", *r])
                    if val.tell() == 0:
                        wval.writeheader()
                wval.writerow(dict(iter=it, **{k: f"{v:.3f}" for k, v in r.items()}))
                if verbose:
                    print("  val " + "  ".join(f"{k} {v:.2f}" for k, v in r.items()), flush=True)
            val.flush()
            t0 = time.time()
    log.close()
    val.close()
    print(f"weights: {fn}")
    return fn


def main(argv=None):
    a = argparse.ArgumentParser(prog="rxlab train <config> geowm", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("config")
    a.add_argument("system", choices=["geowm"])
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--device", default=None, help="default: cuda if available")
    a.add_argument("--out-dir", default=None, help="where <label>_geowm_weights.pt goes")
    a.add_argument("--logdir", default=None)
    a.add_argument("--resume", action="store_true", help="continue from <logdir>/state.pt")
    a.add_argument("--iters", dest="num_iter", type=int, default=None)
    a.add_argument("--batch-size", type=int, default=None)
    a.add_argument("--val-every", type=int, default=None)
    a.add_argument("--log-every", type=int, default=None)
    a.add_argument("--shuffle-pretrained", action="store_true", default=None,
                   help="control: shuffle the entries of the pretrained backbone weights")
    args = vars(a.parse_args(argv))
    args.pop("system")
    train(args.pop("config"), **args)


if __name__ == "__main__":
    main()
