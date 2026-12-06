"""ResultStore: tidy result rows, one per grid point (design 3.8).

Rows hold counts (``bit_err``, ``n_bits``, ``blk_err``, ``n_blocks``); BER and
BLER are computed when reading, so runs that were stopped and resumed combine
exactly. Rows imported from results that only kept rates (deep-echo metric
dicts) carry ``ber_reported`` / ``bler_reported`` instead, and no counts.

Storage: one Parquet shard per run under ``<root>/``, so parallel workers
never write the same file. ``load()`` concatenates the shards.

Rows are keyed by ``receiver_key`` and hashes, never by display label.

Framework-neutral: must not import TensorFlow.
"""

from __future__ import annotations

import datetime as dt
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["ResultStore", "COLUMNS", "KEY_COLUMNS", "key_of"]

# column -> pandas dtype
COLUMNS = {
    "run_id": "string", "experiment": "string", "source": "string",
    "receiver_key": "string", "receiver_spec_hash": "string",
    "weights_hash": "string", "config_hash": "string", "git_sha": "string",
    "channel": "string", "num_tx": "Int64", "mcs_arr_eval_idx": "Int64",
    "mcs": "Int64", "n_prb": "Int64", "snr_db": "float64",
    "bit_err": "Int64", "n_bits": "Int64", "blk_err": "Int64", "n_blocks": "Int64",
    "ber_reported": "float64", "bler_reported": "float64",
    "mse": "float64", "nmse": "float64", "runtime_ms": "float64",
    "status": "string", "seed": "Int64", "created_at": "string", "note": "string",
}

# one grid point of one receiver configuration; used for resume and dedup
KEY_COLUMNS = ["source", "receiver_key", "config_hash", "num_tx", "mcs",
               "mcs_arr_eval_idx", "n_prb", "snr_db"]


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    unknown = set(df.columns) - set(COLUMNS)
    if unknown:
        raise KeyError(f"unknown result columns: {sorted(unknown)}")
    for col, dtype in COLUMNS.items():
        if col not in df.columns:
            df[col] = pd.Series([None] * len(df), dtype=dtype, index=df.index)
        else:
            df[col] = df[col].astype(dtype)
    return df[list(COLUMNS)]


class ResultStore:
    def __init__(self, root):
        self.root = Path(root)

    # -- writing -----------------------------------------------------------
    def append(self, rows, run_id: str | None = None, shard: str | None = None) -> Path:
        """Write ``rows`` (list of dicts or DataFrame) as one new shard, named
        ``shard`` (default: the run id)."""
        df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows.copy()
        if df.empty:
            raise ValueError("no rows to write")
        run_id = run_id or df.get("run_id", pd.Series([None])).iloc[0] or _new_run_id()
        df["run_id"] = run_id
        if "created_at" not in df.columns:
            df["created_at"] = dt.datetime.now().isoformat(timespec="seconds")
        df = _normalise(df)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{shard or run_id}.parquet"
        if path.exists():
            raise FileExistsError(path)
        df.to_parquet(path, index=False)
        return path

    def remove(self, **where) -> int:
        """Delete shards whose rows all match ``where`` (e.g. source="legacy-import");
        returns the number of shards removed. Shards with mixed rows are an error."""
        n = 0
        for path in sorted(self.root.glob("*.parquet")):
            df = pd.read_parquet(path)
            m = np.ones(len(df), bool)
            for k, v in where.items():
                m &= (df[k] == v).to_numpy()
            if m.all():
                path.unlink()
                n += 1
            elif m.any():
                raise ValueError(f"{path.name}: only some rows match {where}")
        return n

    def compact(self, name: str | None = None) -> Path | None:
        """Merge all shards into one file (rows unchanged, no dedupe). Do not
        run while an ``eval`` is writing to the store."""
        shards = sorted(self.root.glob("*.parquet"))
        if len(shards) < 2:
            return None
        df = pd.concat([_normalise(pd.read_parquet(p)) for p in shards], ignore_index=True)
        path = self.root / f"{name or 'compacted-' + _new_run_id()}.parquet"
        df.to_parquet(path, index=False)
        for p in shards:
            if p != path:
                p.unlink()
        return path

    # -- reading -----------------------------------------------------------
    def load(self, dedupe: bool = True, **where) -> pd.DataFrame:
        """All rows, with ``ber`` / ``bler`` computed (from counts where present).

        ``dedupe``: when the same grid point was run more than once (resume after
        a change of stop rules, re-runs), counts are summed over runs with the
        same key, so the estimate uses every sample."""
        shards = sorted(self.root.glob("*.parquet")) if self.root.exists() else []
        if not shards:
            df = _normalise(pd.DataFrame())
        else:
            df = pd.concat([_normalise(pd.read_parquet(p)) for p in shards],
                           ignore_index=True)
        for k, v in where.items():
            df = df[df[k].isin(v) if isinstance(v, (list, tuple, set)) else df[k] == v]
        if dedupe and not df.empty:
            df = _combine(df)
        df = df.copy()
        df["ber"] = _rate(df["bit_err"], df["n_bits"], df["ber_reported"])
        df["bler"] = _rate(df["blk_err"], df["n_blocks"], df["bler_reported"])
        return df.reset_index(drop=True)

    def done_keys(self, **where) -> set:
        """Keys (KEY_COLUMNS tuples) already in the store."""
        df = self.load(dedupe=False, **where)
        return {tuple(_key_value(r[c]) for c in KEY_COLUMNS) for _, r in df.iterrows()}


def key_of(row: dict) -> tuple:
    return tuple(_key_value(row.get(c)) for c in KEY_COLUMNS)


def _key_value(v):
    if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (float, np.floating)):
        return round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _new_run_id():
    return dt.datetime.now().strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]


def _rate(err, n, reported):
    def f(x):
        return x.astype(object).to_numpy(dtype="float64", na_value=np.nan)
    e, nn, rep = f(err), f(n), f(reported)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = e / nn
    return pd.Series(np.where(nn > 0, r, rep), index=err.index)


def _combine(df: pd.DataFrame) -> pd.DataFrame:
    """Sum counts over rows with the same key; keep the latest metadata."""
    df = df.sort_values("created_at")
    counts = ["bit_err", "n_bits", "blk_err", "n_blocks"]
    keyed = df[KEY_COLUMNS].astype(object).where(df[KEY_COLUMNS].notna(), None)
    groups = keyed.apply(tuple, axis=1)
    out = []
    for _, g in df.groupby(groups, sort=False):
        row = g.iloc[-1].copy()
        if len(g) > 1:
            for c in counts:
                row[c] = g[c].sum(min_count=1)
            row["run_id"] = ",".join(g["run_id"].astype(str))
            if g["runtime_ms"].notna().any():
                row["runtime_ms"] = g["runtime_ms"].sum()
        out.append(row)
    return _normalise(pd.DataFrame(out))
