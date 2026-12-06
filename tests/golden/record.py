"""Record golden-case results on the Sionna 2.2 / PyTorch code.

The TF goldens (``goldens.csv``, ``rxlab_phase*.csv``) are frozen reference
data: they were recorded with the TF code, which this repo no longer has. This
script runs the same cases (``cases.py``) through ``rxlab.build`` and the
torch MC loop and writes ``rxlab_torch.csv`` in the same row shape; check it
with ``compare.py`` (a z-test, since the random streams differ).

Each case runs in its own process. ``--mc-iter`` overrides the number of
batches per SNR point (the goldens used 100 x 30 slots; on CPU a 273-PRB
batch takes ~15 s, so smaller budgets are the norm here).

Usage (from the repo root):
    python tests/golden/record.py --list
    python tests/golden/record.py baseline_lslin_lmmse --mc-iter 10
    python tests/golden/compare.py tests/golden/rxlab_torch.csv --only-matched
"""

import argparse
import csv
import datetime as dt
import importlib.metadata as md
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from cases import CASES, CASES_BY_ID, SEED  # noqa: E402

OUT = HERE / "rxlab_torch.csv"
COLUMNS = ["case_id", "repo", "receiver_key", "sys_name", "config", "label", "channel",
           "num_tx", "mcs_arr_eval_idx", "mcs_index", "n_prb", "snr_db", "bit_err",
           "n_bits", "blk_err", "n_blocks", "bler", "seed", "git_sha", "sionna", "torch",
           "device", "recorded_at", "args"]
TORCH_CASES = [c["case_id"] for c in CASES if c["repo"] == "mdx_alan"]


def run_case(case, seed, mc_iter, device):
    """In-process: build, simulate, return rows."""
    import random

    import numpy as np
    import sionna.phy
    import torch

    from rxlab.build import build
    from rxlab.eval.sim_metrics import StopRule, simulate
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sionna.phy.config.seed = seed
    if device:
        sionna.phy.config.device = device
    built = build(case["config"], case["method"], eval_overrides=case["eval_overrides"],
                  num_tx_eval=case["num_tx"], mcs_arr_eval_idx=case["mcs_arr_eval_idx"])
    p = built.sys_parameters
    bs = p.batch_size_eval if built.recipe.batch == "eval" else p.batch_size_eval_small
    # same number of slots per point whichever batch size the recipe uses
    n_iter = mc_iter if mc_iter else case["max_mc_iter"]
    if mc_iter and built.recipe.batch != "eval":
        n_iter = mc_iter * p.batch_size_eval // bs
    pts = simulate(built.e2e, case["snr_dbs"], bs,
                   StopRule(n_iter, num_target_block_errors=case["num_target_block_errors"],
                            target_bler=case["target_bler"], early_stop=False))
    mcs = p.mcs_index[case["mcs_arr_eval_idx"]]
    return [dict(sys_name=built.e2e.result_name, label=p.label, mcs_index=mcs,
                 n_iter=n_iter, batch_size=bs, **pt) for pt in pts]


def git_sha():
    r = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT,
                       capture_output=True, text=True)
    return r.stdout.strip() or "uncommitted"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", nargs="*")
    p.add_argument("--list", action="store_true")
    p.add_argument("--mc-iter", type=int, default=None,
                   help="batches of batch_size_eval slots per SNR point")
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--child", help=argparse.SUPPRESS)
    a = p.parse_args()

    if a.child:                                   # worker process
        case = CASES_BY_ID[a.cases[0]]
        Path(a.child).write_text(json.dumps(run_case(case, SEED, a.mc_iter, a.device)))
        return
    if a.list:
        for c in CASES:
            mark = "" if c["case_id"] in TORCH_CASES else "   (not ported: deep-echo)"
            print(f"{c['case_id']:36s} {c['config']:42s} {c['snr_dbs']}{mark}")
        return
    ids = a.cases or TORCH_CASES
    out = Path(a.out)
    rows = []
    if out.exists():
        with open(out, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["case_id"] not in ids]
    for cid in ids:
        case = CASES_BY_ID[cid]
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            cmd = [sys.executable, __file__, cid, "--child", tmp.name]
            if a.mc_iter:
                cmd += ["--mc-iter", str(a.mc_iter)]
            if a.device:
                cmd += ["--device", a.device]
            print(f"== {cid}", flush=True)
            subprocess.run(cmd, check=True, cwd=ROOT)
            res = json.loads(Path(tmp.name).read_text())
        now = dt.datetime.now().isoformat(timespec="seconds")
        for r in res:
            rows.append(dict(
                case_id=cid, repo="rxlab-torch", receiver_key=case["method"],
                sys_name=r["sys_name"], config=case["config"], label=r["label"],
                channel=case["channel"], num_tx=case["num_tx"],
                mcs_arr_eval_idx=case["mcs_arr_eval_idx"], mcs_index=r["mcs_index"],
                n_prb=case["n_prb"], snr_db=r["snr_db"], bit_err=r["bit_err"],
                n_bits=r["n_bits"], blk_err=r["blk_err"], n_blocks=r["n_blocks"],
                bler=r["blk_err"] / max(r["n_blocks"], 1), seed=SEED, git_sha=git_sha(),
                sionna=md.version("sionna"), torch=md.version("torch"),
                device=a.device or "default", recorded_at=now,
                args=f"n_iter={r['n_iter']} batch_size={r['batch_size']}"))
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(res)} rows for {cid} -> {out}", flush=True)


if __name__ == "__main__":
    main()
