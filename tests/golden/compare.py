"""Compare result rows against the goldens (design Part 4).

Both inputs are CSV files with the ResultStore columns used by ``goldens.csv``
(at least: a key column, ``snr_db``, ``blk_err``, ``n_blocks``). Rows are matched
on (key, snr_db). For each pair, a two-proportion z-test on the block-error
counts says whether the two BLERs differ by more than Monte Carlo error.

Usage:
    python tests/golden/compare.py CANDIDATE.csv [--ref tests/golden/goldens.csv]
        [--key case_id] [--z 3]

Exit code 1 when any matched point has |z| > --z, or when a reference point
has no match.

Framework-neutral (no torch import).
"""

import argparse
import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def z_score(k1, n1, k2, n2):
    """Two-proportion z statistic; 0 when both counts are zero."""
    if n1 == 0 or n2 == 0:
        return float("nan")
    p = (k1 + k2) / (n1 + n2)
    if p in (0.0, 1.0):
        return 0.0
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return (k1 / n1 - k2 / n2) / se


def load(path, key):
    with open(path, newline="") as f:
        return {(r[key], round(float(r["snr_db"]), 3)): r for r in csv.DictReader(f)}


def compare(ref, cand, z_max, only_matched=False):
    bad, lines = 0, []
    if only_matched:
        cases = {k[0] for k in cand}
        ref = {k: r for k, r in ref.items() if k[0] in cases}
    for k, r in ref.items():
        c = cand.get(k)
        if c is None:
            lines.append(f"{k[0]:36s} {k[1]:6.2f}  MISSING")
            bad += 1
            continue
        k1, n1 = int(r["blk_err"]), int(r["n_blocks"])
        k2, n2 = int(c["blk_err"]), int(c["n_blocks"])
        z = z_score(k2, n2, k1, n1)
        flag = abs(z) > z_max
        bad += flag
        lines.append(f"{k[0]:36s} {k[1]:6.2f}  ref {k1 / n1:.4f} ({n1:5d})  "
                     f"new {k2 / n2:.4f} ({n2:5d})  z={z:+5.2f}{'  <--' if flag else ''}")
    return bad, lines


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("candidate")
    p.add_argument("--ref", default=str(HERE / "goldens.csv"))
    p.add_argument("--key", default="case_id")
    p.add_argument("--z", type=float, default=3.0)
    p.add_argument("--only-matched", action="store_true",
                   help="compare only the cases present in the candidate")
    a = p.parse_args()
    bad, lines = compare(load(a.ref, a.key), load(a.candidate, a.key), a.z,
                         a.only_matched)
    print("\n".join(lines))
    print(f"\n{bad} point(s) outside |z| <= {a.z}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
