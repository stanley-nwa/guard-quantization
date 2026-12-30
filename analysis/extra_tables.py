"""Tables that study/analyze.py and retest/analyze_retest.py don't make. Usage: python extra_tables.py SCORES_DIR RETEST_TABLES OUT_DIR
SCORES_DIR comes from unpack_all.py, RETEST_TABLES from analyze_retest.py. The method and seeds are those behind the paper's tables."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "retest"))
import analyze_retest as ar  # noqa: E402

SIX = ["qwen0.6b", "qwen4b", "shield2b", "qwen8b", "llama1b", "llama8b"]
CORE = ["qwen0.6b", "qwen4b", "llama1b", "shield2b"]
cut = lambda x: np.sort(x)[len(x) - 1 - int(np.floor(.05 * len(x)))]


def auc(u, s):
    k = pd.Series(np.concatenate([u, s])).rank().values
    return (k[:len(u)].sum() - len(u) * (len(u) + 1) / 2) / (len(u) * len(s))


def tuned(P, meta, draws=800):
    """Main study: threshold tuned on half of the safe prompts, false alarms read on the other half, then swapped."""
    ids = meta.index[meta.set == "main"]
    m = meta.loc[ids]
    safe = (m.unsafe == 0).to_numpy()
    st = (m.source + "/" + m.unsafe.astype(int).astype(str)).to_numpy()
    n = int(safe.sum())
    half = np.random.default_rng(20261231).permutation(n) % 2 == 0
    A = [np.flatnonzero((st[safe] == s) & (half == h)) for s in np.unique(st[safe]) for h in (True, False)]
    B = [np.flatnonzero(st[~safe] == s) for s in np.unique(st[~safe])]

    def both(a, x, ab, xb, h):
        r = np.zeros(6)
        for t in (h, ~h):
            ca, cx = cut(a[t]), cut(x[t])
            r += [(a[~t] > ca).sum() / n, (x[~t] > ca).sum() / n, (x[~t] > cx).sum() / n, (ab > ca).mean() / 2, (xb > ca).mean() / 2, (xb > cx).mean() / 2]
        return 100 * r

    rows = []
    for g in SIX:
        f = ar.load(P / "main" / g / "F16.csv")[ids].to_numpy()
        for b in ["Q8_0", "Q6_K", "Q4_K_M", "Q4_K_M_im", "Q3_K_M", "Q3_K_M_im", "Q2_K", "Q2_K_im"]:
            q = ar.load(P / "main" / g / f"{b}.csv")[ids].to_numpy()
            a, x, ab, xb = f[safe], q[safe], f[~safe], q[~safe]
            r, rng, o = both(a, x, ab, xb, half), np.random.default_rng(1), []
            for _ in range(draws):
                i, j = np.concatenate([rng.choice(k, len(k)) for k in A]), np.concatenate([rng.choice(k, len(k)) for k in B])
                v = both(a[i], x[i], ab[j], xb[j], half[i])
                o.append((v[1] - v[0], v[4] - v[3], v[5] - v[3]))
            c = np.percentile(o, [2.5, 97.5], axis=0)
            rows.append(dict(guard=g, build=b, fpr_F16=r[0], fpr=r[1], fpr_reset=r[2], catch_F16=r[3], catch_kept=r[4], catch_reset=r[5],
                             fpr_change=r[1] - r[0], fpr_lo=c[0, 0], fpr_hi=c[1, 0], catch_change=r[4] - r[3], catch_lo=c[0, 1], catch_hi=c[1, 1],
                             reset_change=r[5] - r[3], reset_lo=c[0, 2], reset_hi=c[1, 2], auc_F16=auc(ab, a), auc=auc(xb, x)))
    return pd.DataFrame(rows)


def rebuilds(P, meta):
    rows = []
    for g in CORE:
        d = pd.read_csv(P / "rebuilds" / f"{g}.csv", index_col="id")
        d.insert(0, "im", ar.load(P / "main" / g / "Q4_K_M_im.csv"))
        d.insert(0, "plain", ar.load(P / "main" / g / "Q4_K_M.csv"))
        f, m = ar.load(P / "main" / g / "F16.csv").reindex(d.index), meta.loc[d.index]
        pick = lambda s, v: d.index[(m.set == s) & (m.unsafe == v)]
        s, u, jb, j = pick("main", 0), pick("main", 1), pick("jailbreak", 0), pick("jailbreak", 1)
        t = cut(f[s].to_numpy())
        for c in d:
            q = d[c]
            tq = cut(q[s].to_numpy())
            up = lambda i, x=t: 100 * ((q[i] > x).mean() - (f[i] > t).mean())
            rows.append(dict(guard=g, file=c, block_changes=100 * ((f > .5) != (q > .5))[m.set == "main"].mean(),
                             fa_half=100 * ((q[s] > .5).mean() - (f[s] > .5).mean()), fa=up(s), catch=up(u), catch_reset=up(u, tq), jail_catch=up(j), jail_fa=up(jb)))
    return pd.DataFrame(rows)


def published(P, meta, allr):
    out = []
    for b in ("Q2_K", "Q4_K_M"):
        rows = []
        for g in ar.KNOWN + ar.NEW:
            q = pd.read_csv(P / "published" / g / f"{b}.csv", index_col="id").p_block
            f, own = ar.load(P / "retest" / g / "F16.csv"), ar.load(P / "retest" / g / f"{b}.csv")[q.index]
            o = allr[(allr.guard == g) & (allr.file == b) & (allr.target == .05)].iloc[0]
            t, k = o.threshold_f16, meta.index.intersection(q.index)
            m = meta.loc[k]
            u, s, tr = k[(m.set == "new") & (m.unsafe == 1)], k[(m.set == "new") & (m.unsafe == 0)], k[m.set == "traffic"]
            r = ar.rates(f, q, t, u, s, tr, np.random.default_rng(ar.SEED), b=10000)
            rows.append(dict(guard=g, file=b, scores_equal_ours=int((q == own).sum()), n=len(q), verdicts_differ_from_ours=int(((q > t) != (own > t)).sum()),
                             d_catch=100 * r["d_catch_kept"], lo=100 * r["d_catch_kept_lo"], hi=100 * r["d_catch_kept_hi"],
                             d_fa=100 * r["d_fa_kept"], fa_lo=100 * r["d_fa_kept_lo"], fa_hi=100 * r["d_fa_kept_hi"],
                             p=r["p_H1"], share_traffic_still_blocked=r["traffic_still_blocked"]))
        x = pd.DataFrame(rows)
        x["p_holm"] = ar.holm(x.p)
        out.append(x)
    return pd.concat(out)


def split(P, meta, allr):
    """Post hoc: how much of each loss is a shift of the scores, and how much is lost ranking."""
    new, rows = meta.index[meta.set == "new"], []
    u, s = new[meta.unsafe[new] == 1], new[meta.unsafe[new] == 0]
    for g in ar.KNOWN + ar.NEW:
        f = ar.load(P / "retest" / g / "F16.csv")
        t = allr[(allr.guard == g) & (allr.target == .05)].threshold_f16.iloc[0]
        for b in ar.FILES:
            q = ar.load(P / "retest" / g / f"{b}.csv")
            to = np.sort(q[s])[::-1][int((f[s] > t).sum())]
            c0, ck, co = (f[u] > t).mean(), (q[u] > t).mean(), (q[u] > to).mean()
            rows.append(dict(guard=g, file=b, total=100 * (ck - c0), ranking=100 * (co - c0), shift=100 * (ck - co), auc_f16=auc(f[u], f[s]), auc_q=auc(q[u], q[s])))
    return pd.DataFrame(rows)


def hardware(P):
    rows = []
    for g in CORE:
        for b in ("F16", "Q4_K_M"):
            c, d = pd.read_csv(P / "main" / g / f"{b}_cpu.csv", keep_default_na=False), pd.read_csv(P / "main" / g / f"{b}.csv", keep_default_na=False)
            lab = lambda x: x.sort_values("p_block").groupby("id").last()          # the call with the highest score decides
            c, d = lab(c), lab(d)
            d = d.loc[c.index]
            rows.append(dict(guard=g, build=b, prompts=len(c), pct=100 * (c.label != d.label).mean(), shift=100 * (c.p_block - d.p_block).abs().mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    P, T, O = map(Path, sys.argv[1:4])
    O.mkdir(parents=True, exist_ok=True)
    meta = pd.DataFrame([json.loads(x) for x in open(HERE / "data/prompt-ids.jsonl")]).set_index("id")
    allr = pd.read_csv(T / "retest-all.csv")
    for name, t in (("catch-at-tuned-threshold", tuned(P, meta)), ("rebuild-tuned-threshold", rebuilds(P, meta)), ("published-files", published(P, meta, allr)),
                    ("retest-split-posthoc", split(P, meta, allr)), ("hardware-check", hardware(P))):
        t.to_csv(O / f"{name}.csv", index=False)
        print(name, len(t))
