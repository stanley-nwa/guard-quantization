"""Compare rebuilt tables with the ones in results/. Usage: python check_tables.py REBUILT_DIR"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE, new = Path(__file__).resolve().parents[1] / "results", Path(sys.argv[1])
KEYS, bad = ["guard", "build", "file", "check", "source", "unsafe", "target", "messages"], 0
for f in sorted(HERE.glob("*/*.csv")):
    g = next(iter(new.rglob(f.name)), None)
    if g is None:
        print(f"{f.name}: not rebuilt")
        continue
    a, b = pd.read_csv(f), pd.read_csv(g)
    key = [c for c in KEYS if c in a and c in b]
    a, b = (x.sort_values(key).reset_index(drop=True) for x in (a, b))
    assert a[key].astype(str).equals(b[key].astype(str)), f"{f.name}: the rows differ"
    num = [c for c in b if c in a and c not in key and a[c].dtype.kind in "fi"]
    gap = {c: float(np.nanmax(np.abs(a[c].astype(float) - b[c].astype(float)))) if a[c].notna().any() else 0. for c in num}
    ends = {c: v for c, v in gap.items() if c.endswith(("_lo", "_hi")) or c in ("lo", "hi")}
    rest = {c: v for c, v in gap.items() if c not in ends}
    print(f"{f.name}: {len(a)} rows; largest difference {max(rest.values(), default=0):.2g} ({max(rest, key=rest.get, default='-')}), interval ends {max(ends.values(), default=0):.2g}")
    bad += max(rest.values(), default=0) > 1e-3
sys.exit(bool(bad))
