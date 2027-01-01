"""rxlab command line.

    rxlab import  experiments/eval_4x2_tdla
    rxlab eval    experiments/eval_4x2_tdla [--receivers mdx,nrx] [--gpus 0,1] [key=value ...]
    rxlab eval    experiments/eval_4x2_tdla --cpu 4        # 4 CPU workers, no GPU
    rxlab plot    experiments/eval_4x2_tdla
    rxlab compare experiments/eval_4x2_tdla [--z 3]
    rxlab show    experiments/eval_4x2_tdla
    rxlab compact experiments/eval_4x2_tdla
    rxlab cov     baselines_4x2.cfg [--n-prb 132 --num-samples 20000]
    rxlab weights convert <config.cfg> <system> [--mcs-idx 1]
    rxlab train   <config.cfg> <nrx|mdx|mdx_ablation|hybrid> [--device cuda] [--iters N]
    rxlab train   <config.cfg> geowm [--device cuda]       # geometry-aware estimator
    rxlab train   <config.cfg> <ara|chea|cheaxl>            # learned channel estimators
    rxlab train   <config.cfg> <oampnet|oampep> --mcs-idx N # learned detectors on MultiStage estimates
    rxlab nmse    <config.cfg> --models ara,chea,geowm     # channel NMSE on unseen sites
    rxlab geo     munich --num-sites 10                    # geo configs + ray-traced paths

``eval`` schedules one worker process per task (receiver × num_tx × MCS
index): one task per GPU at a time, or ``--cpu N`` workers sharing the cores
(each gets ``cores // N`` threads); worker logs go to ``<exp>/results/logs/``.
Dotted overrides (``sweep.stop.max_mc_iter=200``) are passed to the workers.

Only the ``eval`` worker, ``cov``, ``weights`` and ``train`` import torch / Sionna.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from rxlab.eval.experiment import channel_name, load_experiment
from rxlab.results.store import ResultStore


def _store(exp):
    return ResultStore(exp.results_dir)


def cmd_import(a):
    from rxlab.results.importers import legacy_rows
    exp = load_experiment(a.experiment, a.overrides)
    store = _store(exp)
    n_old = store.remove(source="legacy-import") if store.root.exists() else 0
    total = 0
    for i, imp in enumerate(exp.imports):
        path = exp.import_path(imp)
        rows = legacy_rows(path, imp.get("names"), keep=set(imp["keep"]) if imp.get("keep") else None,
                           experiment=exp.name, mcs=imp.get("mcs_index", exp.mcs_index),
                           n_prb=exp.eval.get("n_size_bwp_eval"),
                           channel=channel_name(exp.eval))
        for f in ("num_tx", "mcs_arr_eval_idx"):
            if imp.get(f) is not None:
                allowed = imp[f] if isinstance(imp[f], list) else [imp[f]]
                rows = [r for r in rows if r[f] in allowed]
        if not rows:
            print(f"warning: no rows from {path}")
            continue
        store.append(rows, run_id=f"import-{i:02d}-{path.name}")
        keys = sorted({(r["receiver_key"], r["num_tx"], r["mcs_arr_eval_idx"]) for r in rows})
        print(f"{path.name}: {len(rows)} rows, curves {keys}")
        total += len(rows)
    print(f"imported {total} rows (replaced {n_old} earlier import shards)")


def cmd_eval(a):
    from rxlab.eval.evaluator import Task, tasks_of
    exp = load_experiment(a.experiment, a.overrides)
    only = a.receivers.split(",") if a.receivers else None
    tasks = [Task.parse(t) for t in a.tasks.split(",")] if a.tasks else tasks_of(exp, only)
    if a.list:
        for t in tasks:
            print(t)
        return
    if a.worker:
        from rxlab.eval.evaluator import run_task
        for t in tasks:
            run_task(exp, t, resume=not a.no_resume)
        return
    if a.cpu:
        slots = [f"cpu{i}" for i in range(a.cpu)]
        threads = max(1, (os.cpu_count() or 1) // a.cpu)
    else:
        slots = [g for g in (a.gpus or os.environ.get("CUDA_VISIBLE_DEVICES", "0")).split(",")
                 if g]
    logs = exp.results_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    pending, running, failed = list(tasks), {}, []
    print(f"{len(tasks)} tasks on {'CPU workers' if a.cpu else 'GPUs'} {slots}; logs in {logs}")
    gpus = slots
    while pending or running:
        for g in gpus:
            if g not in running and pending:
                t = pending.pop(0)
                log = logs / f"{str(t).replace(':', '_')}.log"
                cmd = [sys.executable, "-m", "rxlab.cli", "eval", str(exp.path), "--worker",
                       "--tasks", str(t)] + (["--no-resume"] if a.no_resume else []) + list(a.overrides)
                if a.cpu:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(threads),
                               MKL_NUM_THREADS=str(threads))
                else:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=g)
                running[g] = (t, subprocess.Popen(cmd, stdout=open(log, "w"),
                                                  stderr=subprocess.STDOUT, env=env), time.time())
                print(f"[gpu {g}] start {t}", flush=True)
        time.sleep(5)
        for g, (t, proc, t0) in list(running.items()):
            if proc.poll() is not None:
                ok = proc.returncode == 0
                print(f"[gpu {g}] {'done' if ok else 'FAILED'} {t} ({(time.time() - t0) / 60:.1f} min)",
                      flush=True)
                if not ok:
                    failed.append(t)
                del running[g]
    if failed:
        sys.exit(f"failed tasks: {', '.join(map(str, failed))}")


def cmd_plot(a):
    from rxlab.plot.figures import plot_figure
    exp = load_experiment(a.experiment, a.overrides)
    df = _store(exp).load()
    if df.empty:
        sys.exit("store is empty: run `rxlab import` / `rxlab eval` first")
    for spec in exp.figures:
        print(plot_figure(df, spec, exp.figs_dir))


def cmd_compare(a):
    import pandas as pd
    from rxlab.results.compare import compare_sources
    exp = load_experiment(a.experiment, a.overrides)
    m = compare_sources(_store(exp).load(), a.a, a.b)
    if m.empty:
        sys.exit("no matched points")
    with pd.option_context("display.max_rows", None, "display.width", 160):
        print(m.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    bad = m[m["z"].abs() > a.z]
    print(f"\n{len(m)} matched points, {len(bad)} with |z| > {a.z}; max |z| = {m['z'].abs().max():.2f}")
    per = m.groupby("receiver_key")["z"].agg(lambda z: z.abs().max())
    print("max |z| per receiver:", ", ".join(f"{k} {v:.2f}" for k, v in per.items()))
    if len(bad) and a.strict:
        sys.exit(1)


def cmd_compact(a):
    exp = load_experiment(a.experiment, a.overrides)
    store = _store(exp)
    n = len(list(store.root.glob("*.parquet")))
    path = store.compact()
    print(f"merged {n} shards into {path.name}" if path else "nothing to compact")


def cmd_show(a):
    import pandas as pd
    exp = load_experiment(a.experiment, a.overrides)
    df = _store(exp).load()
    if df.empty:
        sys.exit("store is empty")
    g = df.groupby(["source", "receiver_key", "num_tx", "mcs_arr_eval_idx"]).agg(
        points=("snr_db", "size"), snr_min=("snr_db", "min"), snr_max=("snr_db", "max"),
        blocks=("n_blocks", "sum"), bler_min=("bler", "min"))
    with pd.option_context("display.max_rows", None, "display.width", 160):
        print(g.to_string())


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    # tools with their own argument parsers (no experiment folder)
    if argv[:1] == ["cov"]:
        from rxlab.cov.compute import main as cov_main
        return cov_main(argv[1:])
    if argv[:2] == ["weights", "convert"]:
        from rxlab.weights.convert import main as convert_main
        return convert_main(argv[2:])
    if argv[:1] == ["geo"]:
        from rxlab.data.rt import main as geo_main
        return geo_main(argv[1:])
    if argv[:2] and argv[0] == "train" and "geowm" in argv[1:3]:
        from rxlab.train.geowm import main as geowm_main
        return geowm_main(argv[1:])
    if argv[:1] == ["nmse"] or (argv[:1] == ["train"]
                                and {"ara", "chea", "cheaxl"} & set(argv[1:3])):
        from rxlab.train import chest
        return (chest.main if argv[0] == "train" else chest.nmse_main)(argv[1:])
    if argv[:1] == ["train"] and {"oampnet", "oampep"} & set(argv[1:3]):
        from rxlab.train.detector import main as detector_main
        return detector_main(argv[1:])
    if argv[:1] == ["train"]:
        from rxlab.train.run import main as train_main
        return train_main(argv[1:])
    p = argparse.ArgumentParser(prog="rxlab")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.add_argument("experiment", help="experiment folder or experiment.yaml")
        s.set_defaults(fn=fn)
        return s

    add("import", cmd_import, "import the legacy result pickles listed under imports:")
    s = add("eval", cmd_eval, "run the receivers × sweep grid")
    s.add_argument("--receivers", help="comma-separated receiver keys (default: all)")
    s.add_argument("--tasks", help="comma-separated key:num_tx:mcs_idx")
    s.add_argument("--gpus", help="comma-separated GPU ids (default: CUDA_VISIBLE_DEVICES or 0)")
    s.add_argument("--cpu", type=int, default=0, metavar="N",
                   help="run on the CPU with N parallel workers instead of GPUs")
    s.add_argument("--no-resume", action="store_true", help="re-run stored points")
    s.add_argument("--list", action="store_true", help="list the tasks and exit")
    s.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    add("plot", cmd_plot, "draw the figures: listed in experiment.yaml")
    s = add("compare", cmd_compare, "z-test between two sources (default rxlab vs legacy-import)")
    s.add_argument("--a", default="rxlab")
    s.add_argument("--b", default="legacy-import")
    s.add_argument("--z", type=float, default=3.0)
    s.add_argument("--strict", action="store_true", help="exit 1 if any |z| exceeds --z")
    add("show", cmd_show, "summarise the store")
    add("compact", cmd_compact, "merge the store's shards into one file (not during eval)")
    p.epilog = ("Dotted overrides (key=value) may follow the experiment, in any position. "
                "Also: 'rxlab cov <config>' (covariance matrices) and "
                "'rxlab weights convert <config> <system>' (TF weights -> .pt) and "
                "'rxlab train <config> <system>'; see their --help.")
    a, rest = p.parse_known_args(argv)
    bad = [r for r in rest if "=" not in r or r.startswith("-")]
    if bad:
        p.error(f"unrecognized arguments: {' '.join(bad)}")
    a.overrides = rest
    a.fn(a)


if __name__ == "__main__":
    main()
