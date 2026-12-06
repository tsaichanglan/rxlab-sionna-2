"""Convert a receiver's TF weight files to PyTorch state_dicts.

    rxlab weights convert mdx_res_blocks2_var_mcs_it1_ext.cfg mdx
    rxlab weights convert nrx_large_var_mcs_64qam_masking.cfg nrx --mcs-idx 1

Builds the receiver as :func:`rxlab.build.build` does (warm-up, then the
recipe's weight loads from the TF files; the load is strict) and writes, for
every TF file loaded, ``<stem>.pt`` next to it: the ``state_dict`` of the
module the file was loaded into. :func:`rxlab.receivers.adapters.load_receiver_weights`
prefers the ``.pt`` file from then on (also strict).

The ``.pt`` holds the target module's whole state (parameters and persistent
buffers), so it loads only into the same architecture and configuration.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

__all__ = ["convert", "main"]


def convert(config_name, system, mcs_arr_eval_idx=0, num_tx_eval=None, force=False,
            verbose=True):
    from rxlab.build import build
    from rxlab.receivers.adapters import _resolve
    b = build(config_name, system, num_tx_eval=num_tx_eval, mcs_arr_eval_idx=mcs_arr_eval_idx,
              verbose=verbose)
    adapter = b.e2e.receiver
    out = []
    targets = {(wl.target or "receiver"): wl.target for wl in b.recipe.weights}
    for target, path, kind, n in b.weights:
        if kind != "tf":
            if verbose:
                print(f"skip {Path(path).name}: already a state_dict")
            continue
        p = Path(path)
        stem = p.name[:-3] if p.name.endswith(".h5") else p.name
        dst = p.with_name(stem + ".pt")
        if dst.exists() and not force:
            raise FileExistsError(f"{dst} exists (use --force)")
        t = targets[target]
        module = adapter.inner if t == "" else _resolve(t, adapter)
        state = {k: v.detach().cpu() for k, v in module.state_dict().items()}
        torch.save(state, dst)
        out.append(dst)
        if verbose:
            print(f"{p.name} -> {dst.name}: {len(state)} tensors")
    return out


def main(argv=None):
    a = argparse.ArgumentParser(prog="rxlab weights convert", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("config")
    a.add_argument("system", help="preset / system string, e.g. mdx, nrx, baseline_cnn_kbest")
    a.add_argument("--mcs-idx", type=int, default=0, help="mcs_arr_eval_idx ({mcs} in file names)")
    a.add_argument("--num-tx", type=int, default=None)
    a.add_argument("--force", action="store_true", help="overwrite existing .pt files")
    args = a.parse_args(argv)
    convert(args.config, args.system, args.mcs_idx, args.num_tx, args.force)


if __name__ == "__main__":
    main()
