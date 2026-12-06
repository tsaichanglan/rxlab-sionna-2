"""Import legacy result pickles into ResultStore rows (design 3.8).

Two formats exist:

* **mdx_alan / SST / deep-echo `evaluate.py`**: a positional list
  ``[ebno_db, BERs, BLERs, BIT_ERRORs, BLOCK_ERRORs, NB_BITs, NB_BLOCKs, SNRs]``
  (8 fields; older files have the first 7 or only the first 3). Each dict is
  keyed by ``(sys_name, num_tx, mcs_arr_eval_idx)``; ``sys_name`` is the
  display name the legacy E2E model gave the receiver.
* **deep-echo `evaluate_metrics.py`**: ``{metric: {key: array}}`` with metrics
  ``snr, ber, bler, mse, nmse`` (rates only, no counts).

The pickles reference TensorFlow only through ``convert_to_tensor`` (sionna's
sim_ber returned tensors); the unpickler maps every TF reference to
``np.asarray``, so importing never loads TensorFlow.

The display name is mapped to a ``receiver_key`` through ``names`` (from the
experiment YAML); unmapped names become ``legacy:<slug>``.

Framework-neutral: must not import TensorFlow.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np

__all__ = ["load_legacy_pickle", "legacy_rows", "LEGACY_NAMES", "LegacyFormatError"]


class LegacyFormatError(ValueError):
    pass


# Default display name -> receiver_key (= preset name). Display names with
# suffixes (" (tag)", " [LLR x1.4]", "(win 8/4)") need an explicit mapping.
LEGACY_NAMES = {
    "Baseline - LS/lin+LMMSE": "baseline_lslin_lmmse",
    "Baseline - LS/nn+LMMSE": "baseline_lsnn_lmmse",
    "Baseline - LS/lin+K-Best": "baseline_lslin_kbest",
    "Baseline - LMMSE+LMMSE": "baseline_lmmse_lmmse",
    "Baseline - LMMSE+K-Best": "baseline_lmmse_kbest",
    "Baseline - Perf. CSI & K-Best": "baseline_perf_csi_kbest",
    "Baseline - Perf. CSI & LMMSE": "baseline_perf_csi_lmmse",
    "Baseline - MultiStage+LMMSE": "baseline_multistage_lmmse",
    "Baseline - MultiStage+K-Best": "baseline_multistage_kbest",
    "Baseline - ARA+LMMSE": "baseline_ara_lmmse",
    "Baseline - CNN+LMMSE": "baseline_cnn_lmmse",
    "Model Driven Receiver": "mdx",
    "Neural Receiver": "nrx",
}

_FIELDS = ["ber", "bler", "bit_err", "blk_err", "n_bits", "n_blocks", "snr"]


class _NoTFUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "tensorflow" or module.startswith("tensorflow."):
            return np.asarray
        return super().find_class(module, name)


def load_legacy_pickle(path) -> dict:
    """Return ``{(sys_name, num_tx, mcs_idx): {field: np.ndarray}}`` with fields
    from ``snr, ber, bler, bit_err, blk_err, n_bits, n_blocks, mse, nmse``."""
    with open(path, "rb") as f:
        data = _NoTFUnpickler(f).load()
    out: dict = {}
    if isinstance(data, (list, tuple)):
        if len(data) not in (3, 7, 8) or not isinstance(data[1], dict):
            raise LegacyFormatError(f"{path}: list of {len(data)} fields, expected 3, 7 or 8")
        snr_common = np.asarray(data[0], dtype=float).ravel()
        for i, field in enumerate(_FIELDS[: len(data) - 1], start=1):
            for key, val in data[i].items():
                out.setdefault(_key(key), {})[field] = np.asarray(val).ravel()
        for key, d in out.items():
            if "snr" not in d:
                d["snr"] = snr_common[: len(d["bler"])]
    elif isinstance(data, dict) and "bler" in data and isinstance(data["bler"], dict):
        for metric, per_key in data.items():
            if not isinstance(per_key, dict):
                continue
            for key, val in per_key.items():
                out.setdefault(_key(key), {})[metric] = np.asarray(val).ravel()
        if any("snr" not in d for d in out.values()):
            raise LegacyFormatError(f"{path}: metric dict without 'snr'")
    else:
        raise LegacyFormatError(f"{path}: unknown result format {type(data).__name__}")
    for key, d in out.items():
        n = len(d["snr"])
        for f, v in d.items():
            if len(v) != n:
                raise LegacyFormatError(f"{path}: {key} field {f} has {len(v)} points, snr has {n}")
    return out


def _key(key):
    if not (isinstance(key, tuple) and len(key) == 3):
        raise LegacyFormatError(f"result key {key!r} is not (sys_name, num_tx, mcs_idx)")
    name, num_tx, mcs = key
    return str(name), int(num_tx), int(mcs)


def slug(name: str) -> str:
    return "legacy:" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def legacy_rows(path, names: dict | None = None, *, keep: set | None = None,
                drop_trailing_zero: bool = True, **meta) -> list[dict]:
    """ResultStore rows for one pickle.

    names: display name -> receiver_key (merged over LEGACY_NAMES).
    keep:  only these display names (default: all).
    meta:  constant columns, e.g. experiment, channel, n_prb, mcs (list indexed
           by mcs_arr_eval_idx is allowed for ``mcs``).
    drop_trailing_zero: drop points after the last one with an error, as the
           legacy plot code does (sim_ber's early stop leaves zero-count tails).
    """
    names = {**LEGACY_NAMES, **(names or {})}
    mcs_list = meta.pop("mcs", None)
    rows = []
    for (name, num_tx, mcs_idx), d in load_legacy_pickle(path).items():
        if keep is not None and name not in keep:
            continue
        snr = d["snr"]
        n = len(snr)
        if drop_trailing_zero:
            err = d.get("blk_err", d.get("bler"))
            nz = np.flatnonzero(np.asarray(err) > 0)
            n = int(nz[-1]) + 1 if len(nz) else 0
        for i in range(n):
            row = dict(source="legacy-import", receiver_key=names.get(name, slug(name)),
                       num_tx=num_tx, mcs_arr_eval_idx=mcs_idx,
                       snr_db=float(snr[i]), note=f"{Path(path).name}: {name}", **meta)
            if isinstance(mcs_list, (list, tuple)):
                row["mcs"] = int(mcs_list[mcs_idx])
            elif mcs_list is not None:
                row["mcs"] = int(mcs_list)
            for src, dst in (("bit_err", "bit_err"), ("n_bits", "n_bits"),
                             ("blk_err", "blk_err"), ("n_blocks", "n_blocks"),
                             ("mse", "mse"), ("nmse", "nmse")):
                if src in d:
                    v = d[src][i].item()
                    row[dst] = int(v) if dst in ("bit_err", "n_bits", "blk_err", "n_blocks") else v
            if "n_blocks" not in d:     # rates only
                row["ber_reported"] = float(d["ber"][i]) if "ber" in d else None
                row["bler_reported"] = float(d["bler"][i])
            rows.append(row)
    return rows
