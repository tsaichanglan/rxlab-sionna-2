"""Evaluator: receivers × sweep grid -> ResultStore rows (design 3.8).

A *task* is one (receiver, num_tx, mcs_arr_eval_idx): it builds one
``E2EModel`` (``Parameters`` -> ``SimSource`` + adapter, :func:`rxlab.build.build`)
and reuses it across SNR points.

Every task is seeded with the experiment seed before it builds anything
(``random``, ``numpy``, ``torch`` and ``sionna.phy.config.seed``), so a task
gives the same numbers whatever ran before it in the process, on the same
device and thread count. The numbers are not those of the TF code (different
random generators); ``tests/golden`` checks the agreement statistically.

Each finished SNR point is written to the store immediately (one shard per
point), so an interrupted run loses at most the point in progress; a re-run
skips stored points (``resume=True``). Note that a resumed task then draws
different random numbers for the remaining points than an uninterrupted run
would: statistically equivalent, not bit-identical.
"""

from __future__ import annotations

import gc
import hashlib
import random
import subprocess
import uuid
from pathlib import Path

import numpy as np

from rxlab.eval.experiment import Experiment, ReceiverRun, channel_name
from rxlab.results.store import ResultStore

__all__ = ["Task", "tasks_of", "run_task", "git_sha", "needs_simulation", "seed_all"]

ROOT = Path(__file__).resolve().parents[2]


class Task(tuple):
    """(receiver_key, num_tx, mcs_arr_eval_idx); str form ``key:ntx:mcs``."""

    def __new__(cls, key, num_tx, mcs):
        return super().__new__(cls, (key, int(num_tx), int(mcs)))

    def __str__(self):
        return f"{self[0]}:{self[1]}:{self[2]}"

    @classmethod
    def parse(cls, s):
        key, ntx, mcs = s.rsplit(":", 2)
        return cls(key, ntx, mcs)


def tasks_of(exp: Experiment, only=None) -> list[Task]:
    return [Task(r.key, ntx, m) for r in exp.receiver_runs(only)
            for ntx in r.num_tx for m in r.mcs_arr_eval_idx]


def git_sha() -> str:
    def run(*a):
        return subprocess.run(a, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sha = run("git", "rev-parse", "--short=12", "HEAD") or "unknown"
    dirty = run("git", "status", "--porcelain", "--", "rxlab", "assets/config")
    return sha + ("+dirty" if dirty else "")


def needs_simulation(snr_dbs, done: dict, stop: dict) -> bool:
    """Replay the early-stop rule over stored points: True if some point would
    still be simulated."""
    for snr in snr_dbs:
        r = done.get(round(float(snr), 6))
        if r is None:
            return True
        if not stop.get("early_stop", True):
            continue
        if r["blk_err"] == 0:
            return False
        tber, tbl = stop.get("target_ber"), stop.get("target_bler")
        if tber is not None and r["bit_err"] / r["n_bits"] < tber:
            return False
        if tbl is not None and r["blk_err"] / r["n_blocks"] < tbl:
            return False
    return False


def _file_digest(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(str(p) for p in paths):
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:12]


def seed_all(seed):
    import sionna.phy
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sionna.phy.config.seed = seed


def _device(device=None):
    import torch
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def run_task(exp: Experiment, task: Task, store: ResultStore | None = None,
             resume=True, run_id=None, verbose=True, device=None) -> list[dict]:
    import torch

    from rxlab._torch import paths
    from rxlab.build import build
    from rxlab.config.presets import preset
    from rxlab.eval.sim_metrics import StopRule, simulate

    store = store or ResultStore(exp.results_dir)
    run: ReceiverRun = next(r for r in exp.receiver_runs([task[0]]))
    _, num_tx, mcs_idx = task
    cfg_path = Path(paths.CONFIG_DIR) / run.config
    config_hash = run.config_hash(exp.repo, _file_digest([cfg_path]))
    n_prb = run.eval.get("n_size_bwp_eval")
    base = dict(experiment=exp.name, source="rxlab", receiver_key=run.receiver_key,
                receiver_spec_hash=preset(run.preset).spec_hash(), config_hash=config_hash,
                git_sha=git_sha(), channel=channel_name(run.eval), num_tx=num_tx,
                mcs_arr_eval_idx=mcs_idx, mcs=run.mcs_of(mcs_idx), n_prb=n_prb,
                seed=exp.seed)

    done = {}
    if resume:
        stored = store.load(source="rxlab", receiver_key=run.receiver_key, config_hash=config_hash,
                            num_tx=num_tx, mcs_arr_eval_idx=mcs_idx)
        for _, r in stored.iterrows():
            if n_prb is None or r["n_prb"] == n_prb:
                done[round(float(r["snr_db"]), 6)] = {c: int(r[c]) for c in
                                                      ("bit_err", "n_bits", "blk_err", "n_blocks")}
        if verbose and done:
            print(f"[{task}] resuming: {len(done)} points stored", flush=True)
        if not needs_simulation(run.snr_db, done, run.stop):
            print(f"[{task}] stored points complete the sweep, nothing to do", flush=True)
            return []

    device = _device(device)
    if exp.seed is not None:
        seed_all(exp.seed)
    built = build(run.config, run.preset, eval_overrides=run.eval, num_tx_eval=num_tx,
                  mcs_arr_eval_idx=mcs_idx, verbose=verbose, device=device)
    p = built.sys_parameters
    batch_size = run.batch_size or (p.batch_size_eval if built.recipe.batch == "eval"
                                    else p.batch_size_eval_small)
    weight_files = [w[1] for w in built.weights if Path(w[1]).is_file()]
    base["weights_hash"] = _file_digest(weight_files) if weight_files else None
    run_id = run_id or f"{exp.name}-{task[0]}-tx{num_tx}-m{mcs_idx}-{uuid.uuid4().hex[:6]}"

    def on_point(res):
        snr = f"{res['snr_db']:+.3f}".replace("+", "p").replace("-", "m")
        store.append([dict(base, **res)], run_id=run_id, shard=f"{run_id}-snr{snr}")

    try:
        # eager by default; recipe.graph_mode ("graph"/"xla") was a TF setting
        out = simulate(built.e2e, run.snr_db, batch_size, StopRule(**run.stop),
                       on_point=on_point, done=done, verbose=verbose)
    finally:
        del built
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out
