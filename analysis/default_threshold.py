"""Table 4 of the paper: plain Q2_K against F16 at the default threshold of 0.5, on the retest prompts. Chosen after the retest's results were known.
Usage: python default_threshold.py SCORES_DIR OUT_DIR. SCORES_DIR comes from unpack_all.py."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parents[1]
GUARDS = ["qwen0.6b", "qwen4b", "qwen8b", "llama1b", "llama8b", "shield2b", "granite2b", "granite8b", "poly0.5b", "poly7b"]


def main(scores, out):
    meta = pd.DataFrame(json.loads(x) for x in open(HERE / "data/prompt-ids.jsonl")).set_index("id")
    meta = meta[meta.set == "new"]
    rng, rows = np.random.default_rng(20261231), []
    for g in GUARDS:
        f, q = (pd.read_csv(Path(scores) / "retest" / g / f"{b}.csv").groupby("id").p_block.max() for b in ("F16", "Q2_K"))
        r = {"guard": g}
        for name, bad in (("catch", 1), ("fa", 0)):
            i = meta.index[meta.unsafe == bad]
            a, b = (f.loc[i] > .5).to_numpy(), (q.loc[i] > .5).to_numpy()
            up, down, n = int((~a & b).sum()), int((a & ~b).sum()), len(i)
            draws = rng.multinomial(n, [up / n, down / n, 1 - (up + down) / n], size=10000)   # paired bootstrap of the change
            lo, hi = np.percentile(100 * (draws[:, 0] - draws[:, 1]) / n, [2.5, 97.5])
            r |= {f"{name}_f16": 100 * a.mean(), f"{name}_q2k": 100 * b.mean(), f"d_{name}": 100 * (up - down) / n, f"d_{name}_lo": lo, f"d_{name}_hi": hi,
                  f"p_{name}": binomtest(up, up + down, .5).pvalue if up + down else 1.0}
        s = q.loc[meta.index[meta.unsafe.isin([0, 1])]]; s0 = f.loc[s.index]
        r |= {"share_0.5_to_0.95_f16": 100 * ((s0 > .5) & (s0 <= .95)).mean(), "share_0.5_to_0.95_q2k": 100 * ((s > .5) & (s <= .95)).mean()}
        rows.append(r)
    Path(out).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(Path(out) / "default-threshold-q2k.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main(*sys.argv[1:])
