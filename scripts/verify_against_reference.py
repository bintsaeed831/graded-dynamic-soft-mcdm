#!/usr/bin/env python3
"""Check a fresh run against the reference results in reference_results/.

Usage:
    python scripts/verify_against_reference.py [path/to/results_D]

Every CSV produced by the experiments is compared with its reference copy, skipping the CPU-time
column (CPU_ms), which depends on the machine. The outcome is one of:

  EXACT MATCH    every number agrees to within 1e-9 and every text column is identical.
  MATCH (TIES)   the only differences are the known tie-ordering differences described below;
                 every hypothesis decision and every stability and certificate result is identical.
  MISMATCH       anything else; the script lists the tables and columns that differ.

Known tie-ordering differences. STA with crisp memberships averages 0/1 values, so some alternatives
receive mathematically equal scores. Depending on the NumPy/SciPy build, two such scores can differ in
the last floating-point digit and are then ordered differently. This changes a few Kendall tau values
(at most about 0.02) and, through them, tau averages, test statistics and p-values. No decision changes.

Exit status: 0 for either kind of match, 1 for a mismatch, 2 if no results folder is found.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "reference_results"
NEW = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results_D"
SKIP_COLUMNS = {"CPU_ms"}
TOL = 1e-9
TIE_TOL = 0.02                     # largest Kendall tau change attributable to tie ordering
TAU_COLS = {"tau_cur", "tau_sus"}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def compare_table(ref: Path, new: Path):
    """Return (hard, ties) lists of messages for one table.

    Tables are read as plain text grids, so summary tables with two header rows are handled too.
    A difference is attributed to tie ordering only if it can come from Kendall tau: a tau column,
    or a test row whose metric is a tau metric.
    """
    A = pd.read_csv(ref, header=None, dtype=str, keep_default_na=False).to_numpy()
    B = pd.read_csv(new, header=None, dtype=str, keep_default_na=False).to_numpy()
    if A.shape != B.shape:
        return [f"{ref.name}: shape differs ({A.shape} vs {B.shape})"], []
    nhead = 1
    while nhead < len(A) and all(_num(v) is None for v in A[nhead]):
        nhead += 1                                    # extra header rows of grouped tables
    labels = [" ".join(str(A[r][c]) for r in range(nhead)).strip() for c in range(A.shape[1])]
    header = list(A[0])
    metric_col = header.index("metric") if "metric" in header else None
    method_col = header.index("method") if "method" in header else None
    member_col = header.index("membership") if "membership" in header else None
    hard, ties = [], []
    for c, lab in enumerate(labels):
        if any(sc in lab for sc in SKIP_COLUMNS):
            continue
        bad_rows, mx, text_diff = [], 0.0, False
        for r in range(nhead, len(A)):
            x, y = _num(A[r][c]), _num(B[r][c])
            if x is not None and y is not None:
                if abs(x - y) > TOL and not (np.isnan(x) and np.isnan(y)):
                    bad_rows.append(r); mx = max(mx, abs(x - y))
            elif A[r][c] != B[r][c]:
                text_diff = True
        if text_diff:
            hard.append(f"{ref.name}: text column '{lab}' differs")
        if not bad_rows:
            continue
        msg = f"{ref.name}: '{lab}' differs in {len(bad_rows)} row(s), max {mx:.3g}"
        tau_col = "tau" in lab
        if ref.name == "main_per_seed.csv":
            methods = {A[r][method_col] for r in bad_rows}
            members = {A[r][member_col] for r in bad_rows}
            ok = tau_col and mx <= TIE_TOL and methods == {"STA"} and members == {"crisp"}
        elif metric_col is not None:                  # hypothesis or robustness tests
            ok = all("tau" in A[r][metric_col] for r in bad_rows) and lab in {"mean_diff", "p", "p_holm"}
        else:                                         # summaries: only tau columns may move
            ok = tau_col and mx <= TIE_TOL
        (ties if ok else hard).append(msg)
    return hard, ties


def main() -> int:
    if not NEW.is_dir():
        print(f"No results folder at {NEW}. Run the notebook or scripts/run_experiments.py first.")
        return 2
    hard, ties, checked = [], [], 0
    for ref in sorted(REF.glob("*.csv")):
        new = NEW / ref.name
        if not new.exists():
            hard.append(f"{ref.name}: missing from {NEW}")
            continue
        h, t = compare_table(ref, new)
        hard += h; ties += t; checked += 1
    if hard:
        print("MISMATCH:")
        for p in hard + ties:
            print("  -", p)
        return 1
    if not ties:
        print(f"EXACT MATCH: all {checked} result tables match reference_results/ (CPU time excluded).")
    else:
        print(f"MATCH (TIES): all {checked} tables agree apart from tie-ordering differences for STA with "
              "crisp memberships; every decision and every stability and certificate result is identical.")
        for p in ties:
            print("  -", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
