"""ARA and CHEA on the geowm channel: training and NMSE comparison.

``rxlab train <config> ara|chea|cheaxl`` trains a learned estimator with the
sites, SNR range, loss, optimiser and schedule of the geometry-aware one
(:mod:`rxlab.train.geowm`), so that the networks differ and nothing else. The
settings are the config's ``geowm_training`` dict.

``rxlab nmse <config> --models ara,chea,geowm`` evaluates trained networks on
``geo_config_eval_sites``. All of them refine the same LS + linear estimates of
the same slots. NMSE = sum |h_hat - h|^2 / sum |h|^2 over all users and slots.
geowm is run with the right cloud, without one, and with another site's.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from rxlab.train.geowm import (DEFAULTS, GeoWMTask, _autocast,
                               estimation_loss, weights_path)

__all__ = ["MODELS", "build", "train", "compare", "main", "nmse_main"]

MODELS = ("ara", "chea", "cheaxl")


def _weights(label, model, out_dir=None):
    return weights_path(label, out_dir).with_name(f"{label}_{model}_weights.pt")


def build(task, model):
    """(estimator, its network) for the task's resource grid; parameters created.
    Only ``estimator._denoise`` is used: the LS step is the task's own."""
    sp, pc = task.sp, task.sp.pusch_configs[0][0]
    kw = dict(resource_grid=task.tx.resource_grid, dmrs_length=pc.dmrs.length,
              dmrs_additional_position=pc.dmrs.additional_position,
              num_cdm_groups_without_data=pc.dmrs.num_cdm_groups_without_data)
    if model == "ara":
        from rxlab._torch.ara_estimator import ARAChannelEstimator
        est = ARAChannelEstimator(
            **kw, base_channels=getattr(sp, "ara_base_channels", 16),
            dropout_rate=getattr(sp, "ara_dropout_rate", 0.0),
            use_attention=getattr(sp, "ara_use_attention", True),
            prb_partition=getattr(sp, "ara_prb_partition", None))
    elif model in ("chea", "cheaxl"):
        from rxlab._torch.chea_estimator import CHEAChannelEstimator
        est = CHEAChannelEstimator(
            **kw, variant=model, chea_kwargs=getattr(sp, "chea_kwargs", None),
            prb_partition=getattr(sp, "chea_prb_partition", None),
            prb_window=getattr(sp, "chea_prb_window", None))
    else:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    est = est.to(task.device)
    net = est._ara if model == "ara" else est._chea
    with torch.no_grad():                                   # the layers are lazy
        n_ant = int(sp.num_rx_antennas) if model == "ara" else 1
        est._denoise(torch.zeros(1, 1, n_ant, 1, 1, 14, est._num_sub, dtype=torch.complex64,
                                 device=task.device))
    return est, net


def _params(config_name, sites=None):
    from rxlab._torch.parameters import Parameters
    system = "baseline_geowm_lmmse"
    if sites is None:
        return Parameters(config_name, system=system, training=True)
    sp = Parameters(config_name, system="dummy", training=True)
    if set(sites) & set(getattr(sp, "geo_config", [])):
        raise ValueError("the evaluation sites overlap the training sites")
    sp.geo_config, sp.system = list(sites), system
    sp.re_init()
    return sp


def _seed(seed):
    from rxlab.eval.evaluator import seed_all
    seed_all(seed)


def train(config_name, model, seed=0, device=None, out_dir=None, logdir=None, resume=False,
          **overrides):
    from rxlab._torch import paths
    from rxlab.train import weights as W

    _seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    sp = _params(config_name)
    cfg = dict(DEFAULTS, **getattr(sp, "geowm_training", {}))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    task = GeoWMTask(sp, dev)
    task.est._net = None                                    # only its LS step is needed
    est, net = build(task, model)
    opt = torch.optim.AdamW(
        [{"params": [p for p in net.parameters() if p.dim() > 1],
          "weight_decay": cfg["weight_decay"]},
         {"params": [p for p in net.parameters() if p.dim() <= 1], "weight_decay": 0.0}],
        lr=cfg["learning_rate"], betas=(0.9, 0.95))
    n_iter, warm = int(cfg["num_iter"]), max(int(cfg["warmup"]), 1)

    def lr_at(i):                                           # as in geowm.train
        if i < warm:
            return (i + 1) / warm
        t = (i - warm) / max(n_iter - warm, 1)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    fn = _weights(sp.label, model, out_dir)
    logdir = Path(logdir or Path(paths.ROOT).parent / "logs" / "train" / f"{sp.label}_{model}")
    logdir.mkdir(parents=True, exist_ok=True)
    start = 0
    if resume:
        st = torch.load(logdir / "state.pt", map_location=dev, weights_only=True)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        start = int(st["iter"])
    (logdir / "config.json").write_text(json.dumps(
        dict(cfg, model=model, seed=seed, config=config_name), indent=1))
    print(f"{model}: {sum(p.numel() for p in net.parameters())} parameters, "
          f"{len(task.clouds)} training sites, iterations {start}..{n_iter} on {dev}", flush=True)
    lo, hi = cfg["snr_db"]
    acc, t0, skipped = {}, time.time(), 0
    with open(logdir / "train.csv", "a" if resume else "w", newline="") as log:
        w = csv.writer(log)
        for i in range(start, n_iter):
            for g in opt.param_groups:
                g["lr"] = cfg["learning_rate"] * lr_at(i)
            snr = lo + (hi - lo) * torch.rand(cfg["batch_size"], device=dev)
            (h_ls, ev, *_), h = task.batch(cfg["batch_size"], snr)
            with _autocast(dev):
                h_hat = _denoise(est, h_ls)
            loss, terms = estimation_loss(h_hat, ev, h, ev)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip_norm"])
            if torch.isfinite(gn):
                opt.step()
            else:
                skipped += 1
            with torch.no_grad():
                base = estimation_loss(h_ls, ev, h, ev)[1]["nmse"]
            for k, v in dict(terms, loss=loss.detach(), base_nmse=base).items():
                acc[k] = acc.get(k, 0.) + v
            it = i + 1
            if it % cfg["log_every"] == 0:
                m = {k: float(v) / cfg["log_every"] for k, v in acc.items()}
                dt = (time.time() - t0) / cfg["log_every"]
                if log.tell() == 0:
                    w.writerow(["iter", *m, "skipped", "s_per_iter"])
                w.writerow([it, *(f"{v:.6g}" for v in m.values()), skipped, f"{dt:.4f}"])
                log.flush()
                print(f"iter {it}: loss {m['loss']:.4f}  nmse {m['nmse']:.4f} "
                      f"(LS {m['base_nmse']:.4f})  {dt:.3f} s/iter  skipped {skipped}",
                      flush=True)
                acc, t0 = {}, time.time()
            if it % cfg["val_every"] == 0 or it == n_iter:
                if not W.all_finite(net):
                    raise FloatingPointError(f"non-finite weights at iteration {it}")
                W.save_weights(net, fn)
                torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), iter=it),
                           logdir / "state.pt")
    print(f"weights: {fn}")
    return fn


def _denoise(est, h):
    """``est._denoise`` under autocast (complex tensors need float32 parts)."""
    net_name = "_ara" if hasattr(est, "_ara") else "_chea"
    net = getattr(est, net_name)
    hook = net.register_forward_hook(lambda m, a, out: out.float())
    try:
        return est._denoise(h)
    finally:
        hook.remove()


@torch.no_grad()
def compare(config_name, models, snrs, batches=50, batch_size=8, seed=4321, device=None,
            weights_dir=None, out=None):
    """Rows (site, snr_db, estimator, nmse_db, ci95_db, batches) on the evaluation
    sites; site "all" pools them. The number of batches per site is random. ``out``:
    CSV file; the squared errors per batch go to the .npz of the same name.
    ``ci95_db``: half width of the 95% interval from the spread over the batches."""
    import numpy as np

    _seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    base = _params(config_name)
    label, sites = base.label, base.geo_config_eval_sites
    task = GeoWMTask(_params(config_name, sites), dev)

    def load(net, model):
        fn = _weights(label, model, weights_dir)
        net.load_state_dict(torch.load(fn, map_location=dev, weights_only=True))
        net.eval()
    nets = {}
    for m in models:
        if m == "geowm":
            load(task.est._net, m)
        else:
            nets[m], net = build(task, m)
            load(net, m)
    n = len(task.clouds)
    rows, raw = [], {"sites": np.array([Path(p).stem for p in sites])}
    for snr in snrs:
        err, ref, at = {}, [], []
        for _ in range(batches):
            cl, h = task.batch(batch_size, float(snr))
            ref.append(h.abs().square().sum().item())
            at.append(task.site)

            def add(name, h_hat):
                err.setdefault(name, []).append((h_hat - h).abs().square().sum().item())
            add("ls_lin", cl[0])
            with _autocast(dev):
                for m, est in nets.items():
                    add(m, _denoise(est, cl[0]))
                if "geowm" in models:
                    i = task.site
                    for name, c in (("geowm", i), ("geowm_no_cloud", None),
                                    ("geowm_wrong_cloud", (i + 1) % n)):
                        task.use_cloud(c)
                        add(name, task.est.refine(*cl)[0])
        ref, at = np.array(ref), np.array(at)
        raw.update({f"{snr:g}/{k}": np.array(v)
                    for k, v in dict(err, power=ref, site=at).items()})
        for site in ("all", *range(n)):
            sel = np.full(len(at), True) if site == "all" else at == site
            if not sel.any():
                continue
            r = ref[sel]
            for name, e in err.items():
                e = np.array(e)[sel]
                q = e.sum() / r.sum()
                se = (np.sqrt(((e - q * r) ** 2).sum() / (len(r) - 1) * len(r)) / r.sum()
                      if len(r) > 1 else float("nan"))
                rows.append(dict(site=site if site == "all" else Path(sites[site]).stem,
                                 snr_db=float(snr), estimator=name,
                                 nmse_db=round(10 * math.log10(q), 3),
                                 ci95_db=round(10 / math.log(10) * 1.96 * se / q, 3),
                                 batches=len(r)))
        print(f"{snr:6.1f} dB  " + "  ".join(
            f"{x['estimator']} {x['nmse_db']:.2f}" for x in rows
            if x["snr_db"] == snr and x["site"] == "all"),
            flush=True)
    if out:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out.with_suffix(".npz"), **raw)            # paired per-batch errors
        with open(out, "w", newline="") as f:
            wr = csv.DictWriter(f, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    return rows


def main(argv=None):
    a = argparse.ArgumentParser(prog="rxlab train <config> ara|chea|cheaxl",
                                description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("config")
    a.add_argument("model", choices=MODELS)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--device", default=None)
    a.add_argument("--out-dir", default=None, help="where <label>_<model>_weights.pt goes")
    a.add_argument("--logdir", default=None)
    a.add_argument("--resume", action="store_true")
    a.add_argument("--iters", dest="num_iter", type=int, default=None)
    a.add_argument("--batch-size", type=int, default=None)
    a.add_argument("--val-every", type=int, default=None, help="iterations between saves")
    a.add_argument("--log-every", type=int, default=None)
    args = vars(a.parse_args(argv))
    train(args.pop("config"), args.pop("model"), **args)


def nmse_main(argv=None):
    a = argparse.ArgumentParser(prog="rxlab nmse", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("config")
    a.add_argument("--models", default="ara,chea,geowm")
    a.add_argument("--snr", default="-20,-15,-10,-5,0,5,10", help="Es/N0 per antenna [dB]")
    a.add_argument("--batches", type=int, default=50, help="per SNR")
    a.add_argument("--batch-size", type=int, default=8)
    a.add_argument("--seed", type=int, default=4321)
    a.add_argument("--device", default=None)
    a.add_argument("--weights-dir", default=None)
    a.add_argument("--out", default=None, help="CSV file")
    args = vars(a.parse_args(argv))
    models = args.pop("models").split(",")
    if set(models) - {*MODELS, "geowm"}:
        a.error(f"--models: choose from {', '.join((*MODELS, 'geowm'))}")
    snrs = [float(v) for v in args.pop("snr").split(",")]
    compare(args.pop("config"), models, snrs, **args)


if __name__ == "__main__":
    main()
