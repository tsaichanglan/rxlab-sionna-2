"""Compare two sources in a ResultStore point by point (phase 2 exit check).

For every (receiver_key, num_tx, mcs, snr_db) present in both
sources with counts, a two-proportion z-test on the block-error rate. As in
``tests/golden/compare.py``, blocks are treated as independent; the UEs of one
slot share a channel draw, so |z| is somewhat overstated: read |z| > 3 as
"look at this".

Framework-neutral: must not import TensorFlow.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["compare_sources", "z_score"]

_GRID = ["receiver_key", "num_tx", "mcs", "snr_db"]


def z_score(k1, n1, k2, n2):
    p = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (k1 / n1 - k2 / n2) / se
    return np.where(se > 0, z, 0.0)


def compare_sources(df: pd.DataFrame, a="rxlab", b="legacy-import", min_errors=1):
    """Table of matched points with BLER of both sources and z = (a - b)/se.
    Points where both sources have fewer than ``min_errors`` block errors are
    dropped (no information)."""
    cols = _GRID + ["blk_err", "n_blocks", "bler"]
    da = df[df["source"] == a][cols]
    db = df[df["source"] == b][cols]
    m = da.merge(db, on=_GRID, suffixes=(f"_{a}", f"_{b}"))
    m = m[m[f"n_blocks_{a}"].notna() & m[f"n_blocks_{b}"].notna()]
    m = m[(m[f"blk_err_{a}"] >= min_errors) | (m[f"blk_err_{b}"] >= min_errors)]
    k1, n1 = m[f"blk_err_{a}"].astype(float), m[f"n_blocks_{a}"].astype(float)
    k2, n2 = m[f"blk_err_{b}"].astype(float), m[f"n_blocks_{b}"].astype(float)
    m = m.assign(z=z_score(k1.to_numpy(), n1.to_numpy(), k2.to_numpy(), n2.to_numpy()))
    return m.sort_values(_GRID).reset_index(drop=True)
