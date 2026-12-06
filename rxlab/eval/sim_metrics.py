"""Monte Carlo loop over SNR points (generalises Sionna's ``sim_ber``).

Same semantics as the legacy simulators (mdx_alan ``sim_ber``, deep-echo
``sim_metrics`` in ber mode), so seeded runs draw the same random numbers:

* ``mc_fun(batch_size=int, ebno_db=float tensor)`` returns ``(b, b_hat)``.
  It runs under ``torch.inference_mode``; ``compile_mode`` (None, "default",
  "reduce-overhead", "max-autotune") wraps it in ``torch.compile`` as Sionna
  2's ``sim_ber`` does. The TF recipe values ``"graph"`` / ``"xla"`` map to
  eager execution (None), so recipes need no change.
* Per SNR point: stop at ``num_target_block_errors`` (or bit errors) or after
  ``max_mc_iter`` batches.
* After a point (early stop): end the sweep if it had no block error, or if its
  BLER (BER) is below ``target_bler`` (``target_ber``).

Differences: results are handed to ``on_point`` as soon as a point finishes
(the Evaluator writes them to the ResultStore, so an interrupted sweep keeps its
points), and ``done`` supplies counts of points that are already stored: they
are not simulated again but still drive the early-stop rule.
"""

from __future__ import annotations

import time

import numpy as np
import torch

__all__ = ["simulate", "StopRule"]

STATUS = {1: "max_iter", 2: "no_errors", 3: "target_bit_errors",
          4: "target_block_errors", 5: "target_ber", 6: "target_bler", 8: "resumed"}


class StopRule(dict):
    """max_mc_iter, num_target_block_errors, num_target_bit_errors, target_bler,
    target_ber, early_stop."""

    def __init__(self, max_mc_iter, num_target_block_errors=None,
                 num_target_bit_errors=None, target_bler=None, target_ber=None,
                 early_stop=True):
        super().__init__(max_mc_iter=int(max_mc_iter),
                         num_target_block_errors=num_target_block_errors,
                         num_target_bit_errors=num_target_bit_errors,
                         target_bler=target_bler, target_ber=target_ber,
                         early_stop=bool(early_stop))


def _wrap(mc_fun, compile_mode):
    if compile_mode in (None, "graph", "xla", "eager"):
        return mc_fun
    if compile_mode in ("default", "reduce-overhead", "max-autotune"):
        return torch.compile(mc_fun, mode=compile_mode)
    raise ValueError(f"unknown compile_mode {compile_mode!r}")


def simulate(mc_fun, ebno_dbs, batch_size, stop: StopRule, compile_mode=None,
             on_point=None, done=None, verbose=True, graph_mode=None):
    """Returns a list of per-point dicts (snr_db, bit_err, n_bits, blk_err,
    n_blocks, runtime_ms, status) for the points that were reached.

    done: {round(snr_db, 6): counts dict} of points already in the store.
    """
    # graph_mode: the TF keyword, kept so callers written for it still work
    mc_fun = _wrap(mc_fun, compile_mode if compile_mode is not None else graph_mode)
    ebno = torch.as_tensor([float(s) for s in ebno_dbs], dtype=torch.float32)
    bs = int(batch_size)
    done = done or {}
    tbl, tber = stop["target_bler"], stop["target_ber"]
    nblk, nbit = stop["num_target_block_errors"], stop["num_target_bit_errors"]
    out = []
    if verbose:
        print(f"{'SNR [dB]':>9} {'BER':>11} {'BLER':>11} {'bit err':>12} {'bits':>13} "
              f"{'blk err':>9} {'blocks':>9} {'time [s]':>9}  status", flush=True)
    for i in range(len(ebno_dbs)):
        snr = float(ebno_dbs[i])
        if round(snr, 6) in done:
            res = dict(done[round(snr, 6)], snr_db=snr, status=STATUS[8])
        else:
            be = ble = nb = nbl = 0
            t0 = time.perf_counter()
            status = 1
            for _ in range(stop["max_mc_iter"]):
                with torch.inference_mode():
                    b, b_hat = mc_fun(bs, ebno[i])
                b, b_hat = b.cpu().numpy(), b_hat.cpu().numpy()
                err = b != b_hat
                be += int(err.sum())
                ble += int(err.any(axis=-1).sum())
                nb += int(b.size)
                nbl += int(np.prod(b.shape[:-1]))
                if nbit is not None and be >= nbit:
                    status = 3
                    break
                if nblk is not None and ble >= nblk:
                    status = 4
                    break
            res = dict(snr_db=snr, bit_err=be, n_bits=nb, blk_err=ble, n_blocks=nbl,
                       runtime_ms=1e3 * (time.perf_counter() - t0), status=STATUS[status])
            if on_point is not None:
                on_point(res)
        out.append(res)
        if verbose:
            r = res
            print(f"{snr:9.3f} {r['bit_err'] / max(r['n_bits'], 1):11.4e} "
                  f"{r['blk_err'] / max(r['n_blocks'], 1):11.4e} {r['bit_err']:12d} "
                  f"{r['n_bits']:13d} {r['blk_err']:9d} {r['n_blocks']:9d} "
                  f"{r.get('runtime_ms', 0) / 1e3:9.1f}  {r['status']}", flush=True)
        if stop["early_stop"]:
            if res["blk_err"] == 0:
                break
            if tber is not None and res["bit_err"] / res["n_bits"] < tber:
                break
            if tbl is not None and res["blk_err"] / res["n_blocks"] < tbl:
                break
    return out
