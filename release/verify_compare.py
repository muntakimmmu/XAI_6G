"""Compare a re-computed per-seed result file with the shipped one.

    python scripts/verify_compare.py <shipped.csv> <recomputed.csv> [defender to ignore ...]

Rows are matched on (seed, scenario, defender); rows of defenders that the shipped file does not hold
are ignored. Values must agree to a relative tolerance of 1e-9. Most agree bit for bit; a few may differ
in the last digit (about 1e-16 relative) because summation order in NumPy can differ between builds.
"""
import sys

import numpy as np
import pandas as pd

ref, new = (pd.read_csv(p) for p in sys.argv[1:3])
new = new[~new.defender.isin(sys.argv[3:])]
key = [k for k in ("seed", "scenario", "defender") if k in new.columns]
m = new.merge(ref, on=key, suffixes=("", "_ref"))
cols = [c for c in new.columns if c not in key and pd.api.types.is_numeric_dtype(new[c])]
a = m[cols].to_numpy(float)
b = m[[c + "_ref" for c in cols]].to_numpy(float)
exact = float(np.mean((a == b) | (np.isnan(a) & np.isnan(b))))
rel = float(np.nanmax(np.abs(a - b) / np.maximum(np.abs(b), 1e-12))) if a.size else np.inf
ok = len(m) > 0 and np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True)
print(f"    {len(m)} rows x {len(cols)} values: {100 * exact:.1f}% bit-identical, max relative difference {rel:.1e}")
sys.exit(0 if ok else 1)
