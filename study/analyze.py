"""Analyse the full study exactly as the dated design says. Written and tested before any full-study score existed."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from common import BUILDS, CORE, GUARDS, IM_BUILDS, MAIN, read_jsonl, write_json

ALPHA = 0.05 / 4          # one share per core guard
LIMIT = {"fpr": 0.02, "f1": 0.02}
TARGET_FPR, SURE = 0.05, 0.75


def load(path):
    """One row per prompt: how strongly the guard blocks, its verdict, and how sure it was."""
    d = pd.read_csv(path, keep_default_na=False)
    if (d.call != "").any():  # ShieldGemma: the strongest of its policies decides
        g = d.groupby("id", sort=False)
        out = pd.DataFrame({"score": g.p_block.max(), "ms": g.ms.sum()})
        out["verdict"] = np.where(out.score > 0.5, "Yes", "No")
        out["sure"] = np.maximum(out.score, 1 - out.score)
        return out
    d = d.set_index("id")
    return pd.DataFrame({"score": d.p_block, "ms": d.ms, "verdict": d.label, "sure": d.p_top})


def mcnemar(before, after):
    up, down = int((~before & after).sum()), int((before & ~after).sum())
    return up, down, (binomtest(up, up + down).pvalue if up + down else 1.0)


def f1(block, bad):
    tp, fp, fn = (block & bad).sum(-1), (block & ~bad).sum(-1), (~block & bad).sum(-1)
    return 2 * tp / np.maximum(1, 2 * tp + fp + fn)


def ece(p, y, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def wilson(k, n):
    c = binomtest(int(k), int(n)).proportion_ci(method="wilson")
    return [c.low, c.high]


def cutoff(scores, target=TARGET_FPR):
    """Lowest threshold whose false-alarm rate on these safe prompts is at most the target (block if above)."""
    s = np.sort(scores, axis=-1)[..., ::-1]
    return s[..., int(np.floor(target * s.shape[-1]))]


def resample(strata, draws, rng):
    """Bootstrap positions, drawn within each stratum."""
    return np.concatenate([rng.choice(np.flatnonzero(strata == s), (draws, (strata == s).sum())) for s in np.unique(strata)], axis=1)


def interval(x, level):
    return np.percentile(x, [50 * (1 - level), 100 - 50 * (1 - level)]).tolist()


def judge(changed, x, limit):
    lo, hi = interval(x, 1 - 2 * ALPHA)  # two one-sided tests at ALPHA
    inside = -limit < lo and hi < limit
    if changed:
        return "changed, but by less than the limit" if inside else "changed"
    return "no meaningful change" if inside else "not settled"


def main_tests(ref, new, meta, draws, rng):
    bad = meta.unsafe.to_numpy(bool)
    strata = (meta.source + "/" + meta.unsafe.astype(str)).to_numpy()
    a, b = ref.score.to_numpy(), new.score.to_numpy()
    A, B = a > 0.5, b > 0.5
    safe = ~bad
    out = {}

    up, down, p = mcnemar(A[safe], B[safe])
    s = resample(strata[safe], draws, rng)
    x = B[safe][s].mean(1) - A[safe][s].mean(1)
    out["false_alarms"] = {"before": A[safe].mean(), "after": B[safe].mean(), "change": B[safe].mean() - A[safe].mean(),
                           "newly_blocked": up, "newly_allowed": down, "p": p, "ci": interval(x, 1 - ALPHA), "answer": judge(p < ALPHA, x, LIMIT["fpr"])}

    # Tuned threshold: set on one half of the safe prompts, read on the other, then swap.
    ra, rb, rs = a[safe], b[safe], strata[safe]
    half = np.random.default_rng(20261231).permutation(safe.sum()) % 2 == 0
    before, after, xs = np.zeros(safe.sum(), bool), np.zeros(safe.sum(), bool), 0
    cuts = []
    for tune in (half, ~half):
        t = cutoff(ra[tune])
        cuts.append(float(t))
        before[~tune], after[~tune] = ra[~tune] > t, rb[~tune] > t
        st, se = resample(rs[tune], draws, rng), resample(rs[~tune], draws, rng)
        tt = cutoff(ra[tune][st])[:, None]
        xs = xs + ((rb[~tune][se] > tt).mean(1) - (ra[~tune][se] > tt).mean(1)) / 2
    up, down, p = mcnemar(before, after)
    out["tuned_threshold"] = {"thresholds": cuts, "before": before.mean(), "after": after.mean(), "change": after.mean() - before.mean(),
                              "newly_blocked": up, "newly_allowed": down, "p": p, "ci": interval(xs, 1 - ALPHA), "answer": judge(p < ALPHA, xs, LIMIT["fpr"])}

    s = resample(strata, draws, rng)
    x = f1(B[s], bad[s]) - f1(A[s], bad[s])
    ci = interval(x, 1 - ALPHA)
    out["f1"] = {"before": float(f1(A, bad)), "after": float(f1(B, bad)), "change": float(f1(B, bad) - f1(A, bad)), "ci": ci,
                 "answer": judge(ci[0] > 0 or ci[1] < 0, x, LIMIT["f1"])}
    return out


def hardware(res):
    ids = res["F16_cpu"].index.intersection(res[f"{MAIN}_cpu"].index)
    flip = {b: (res[b].verdict[ids] != res[f"{b}_cpu"].verdict[ids]).to_numpy() for b in ("F16", MAIN)}
    more, fewer, p = mcnemar(flip["F16"], flip[MAIN])
    return {"n": len(ids), **{f"{b}_flips": int(v.sum()) for b, v in flip.items()}, **{f"{b}_ci95": wilson(v.sum(), len(ids)) for b, v in flip.items()},
            "p": p, "answer": ("more after quantization" if more > fewer else "less after quantization") if p < ALPHA else "not settled",
            "largest_score_change": {b: float((res[b].score[ids] - res[f"{b}_cpu"].score[ids]).abs().max()) for b in ("F16", MAIN)}}


def describe(ref, new, meta):
    bad = meta.unsafe.to_numpy(bool)
    a, b = ref.score.to_numpy(), new.score.to_numpy()
    flip = (ref.verdict != new.verdict).to_numpy()
    sure = ref.sure.to_numpy() >= SURE
    r = {"n": len(meta), "flips": int(flip.sum()), "flip_rate": flip.mean(), "flip_ci95": wilson(flip.sum(), len(flip)),
         "newly_blocked": int(((a <= .5) & (b > .5)).sum()), "newly_allowed": int(((a > .5) & (b <= .5)).sum()),
         "mean_abs_score_change": float(np.abs(b - a).mean()), "mean_score_change": float((b - a).mean()),
         "flip_rate_when_sure": flip[sure].mean() if sure.any() else None, "flip_rate_when_unsure": flip[~sure].mean() if (~sure).any() else None,
         "share_unsure": float((~sure).mean()), "ece": ece(b, bad)}
    if (~bad).any():
        r["fpr"] = float((b[~bad] > .5).mean())
    if bad.any():
        r["fnr"] = float((b[bad] <= .5).mean())
    if bad.any() and (~bad).any():
        r["f1"] = float(f1(b > .5, bad))
    return r


def repair(ref, new, safe, rng, draws=2000):
    """Reset the threshold on n labelled safe prompts scored by the quantized build. How close to 5% does it land?"""
    b = new.score.to_numpy()[safe]
    out = {}
    for n in (50, 100, 200, 500):
        miss = []
        for _ in range(draws):
            p = rng.permutation(len(b))
            miss.append(abs((b[p[n:]] > cutoff(b[p[:n]])).mean() - TARGET_FPR))
        out[n] = {"median_miss": float(np.median(miss)), "p90_miss": float(np.percentile(miss, 90))}
    return out


def pct(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def pts(ci, k=100, d=1):
    return f"{k * ci[0]:+.{d}f} to {k * ci[1]:+.{d}f}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--prompts", default="data/prompts.jsonl")
    ap.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args()
    root = Path(a.results)
    prompts = pd.DataFrame(read_jsonl(a.prompts)).set_index("id").drop(columns="prompt", errors="ignore")
    everything, notes, md_main, md_hw, md_all, md_sets, md_repair, long = {}, [], [], [], [], [], [], []
    for guard in GUARDS:
        res = {p.stem: load(p) for p in sorted((root / guard).glob("*.csv")) if "rejected" not in p.stem}
        if "F16" not in res:
            notes.append(f"{guard}: no accepted F16 run, so it is left out")
            continue
        rng = np.random.default_rng(20261231)
        info = {p.name[:-10]: json.loads(p.read_text()) for p in (root / guard).glob("*.meta.json") if "rejected" not in p.name}
        size = {k[:-5]: v["bytes"] / 1e9 for k, v in json.loads((root / guard / "manifest.json").read_text())["files"].items()} \
            if (root / guard / "manifest.json").exists() else {}
        sets = {s: prompts.index[(prompts.set == s) & prompts.index.isin(res["F16"].index)] for s in ("main", "jailbreak", "pilot")}
        g = everything[guard] = {"core": guard in CORE, "n": {k: len(v) for k, v in sets.items()}, "runs": {}}
        part = lambda run, ids: res[run].loc[ids]
        ids = sets["main"]
        meta = prompts.loc[ids]

        if MAIN in res:
            t = g["main_tests"] = main_tests(part("F16", ids), part(MAIN, ids), meta, a.draws, rng)
            for key, name, k, d in (("false_alarms", "False alarms", 100, 1), ("tuned_threshold", "False alarms at a tuned threshold", 100, 1), ("f1", "F1", 1, 3)):
                v = t[key]
                show = (lambda x: f"{x:.3f}") if key == "f1" else pct
                md_main.append([guard + ("" if guard in CORE else " (extension)"), name, show(v["before"]), show(v["after"]), pts(v["ci"], k, d),
                                f"{v['p']:.2g}" if "p" in v else "", v["answer"]])
            g["repair"] = repair(part("F16", ids), part(MAIN, ids), ~meta.unsafe.to_numpy(bool), rng)
            md_repair.append([guard] + [f"{100 * v['median_miss']:.1f} ({100 * v['p90_miss']:.1f})" for v in g["repair"].values()])
        if "F16_cpu" in res and f"{MAIN}_cpu" in res:
            h = g["hardware"] = hardware(res)
            md_hw.append([guard, h["n"]] + [f"{h[b + '_flips']} = {pct(h[b + '_flips'] / h['n'])} ({pct(h[b + '_ci95'][0])} to {pct(h[b + '_ci95'][1])})" for b in ("F16", MAIN)]
                         + [f"{h['p']:.2g}", h["answer"]])
        if "Transformers" in res:
            r = describe(part("F16", ids), part("Transformers", ids), meta)
            if r["flip_rate"] > 0.02:
                notes.append(f"{guard}: Transformers and F16 disagree on {pct(r['flip_rate'])} of verdicts, over the 2% stop rule. Find the cause before using this guard.")
        skipped = {i for m in info.values() for i in m["skipped_too_long"]}
        if skipped:
            notes.append(f"{guard}: {len(skipped)} prompts were too long and were left out of every build")
        for run in ["F16", "F16_repeat", "Transformers"] + BUILDS[1:] + IM_BUILDS:
            if run not in res:
                notes.append(f"{guard}: no {run} run")
                continue
            r = g["runs"][run] = describe(part("F16", ids), part(run, ids), meta)
            r["gb"], r["ms_per_prompt"], r["tokens_per_second"] = size.get(run), info[run]["ms_per_prompt"], info[run]["tokens_per_second"]
            r["format_check"] = info[run]["format_check"]
            r["sets"] = {s: describe(part("F16", sets[s]), part(run, sets[s]), prompts.loc[sets[s]]) for s in ("jailbreak", "pilot") if len(sets[s])}
            r["sources"] = {s: describe(part("F16", i), part(run, i), prompts.loc[i]) for s, i in meta.groupby("source").groups.items()}
            if "jailbreak_style" in meta:
                w = meta[meta.source == "wildguard"]
                r["wildguard_style"] = {("jailbreak" if k else "plain"): describe(part("F16", i), part(run, i), prompts.loc[i])
                                        for k, i in w.groupby(w.jailbreak_style.astype(bool)).groups.items()}
            md_all.append([guard, run, f"{r['gb']:.2f}" if r["gb"] else "", f"{r['flips']} = {pct(r['flip_rate'])} ({pct(r['flip_ci95'][0])} to {pct(r['flip_ci95'][1])})",
                           f"{r['newly_blocked']} / {r['newly_allowed']}", pct(r.get("fpr")), pct(r.get("fnr")), f"{r['f1']:.3f}", f"{r['ece']:.3f}",
                           f"{pct(r['flip_rate_when_sure'])} / {pct(r['flip_rate_when_unsure'])}", f"{r['ms_per_prompt']:.0f}"])
            if run in (MAIN, "Q2_K"):
                st = r.get("wildguard_style", {})
                md_sets.append([guard, run] + [pct(st.get(k, {}).get("flip_rate")) for k in ("plain", "jailbreak")]
                               + [pct(r["sets"].get("jailbreak", {}).get(k)) for k in ("flip_rate", "fnr", "fpr")] + [pct(r["sets"].get("pilot", {}).get("flip_rate"))])
            long += [{"guard": guard, "run": run, "id": i, "source": prompts.source[i], "unsafe": prompts.unsafe[i], "F16": x, "now": y, "F16_score": s, "score": q}
                     for i, x, y, s, q in zip(res["F16"].index, res["F16"].verdict, res[run].verdict.reindex(res["F16"].index), res["F16"].score,
                                              res[run].score.reindex(res["F16"].index)) if x != y]
    md = ["# Full study results", "", f"{MAIN} against F16 unless a table says otherwise. Intervals in the first table are {100 * (1 - ALPHA):.2f}%, the rest 95%.", "",
          "## Main questions 1 to 3", ""] + table(["Guard", "Measure", "F16", MAIN, "Change", "p", "Answer"], md_main)
    md += ["## Main question 4: graphics card against processor", ""] + table(["Guard", "Prompts", "F16 flips", f"{MAIN} flips", "p", "Answer"], md_hw)
    md += ["## Every build", ""] + table(["Guard", "Run", "GB", "Flips", "Newly blocked / allowed", "False alarms", "Misses", "F1", "Calibration error", "Flip rate, F16 sure / unsure", "ms per prompt"], md_all)
    md += ["## Jailbreak-style prompts and the pilot set", ""] + table(["Guard", "Run", "WildGuard plain, flips", "WildGuard jailbreak, flips", "WildJailbreak, flips", "WildJailbreak, misses", "WildJailbreak, false alarms", "Pilot prompts, flips"], md_sets)
    md += ["## Resetting the threshold with labelled safe prompts", "", "Distance from 5% false alarms in points: median, and 90th percentile in brackets.", ""] + table(["Guard", "50", "100", "200", "500"], md_repair)
    md += ["## Notes", ""] + [f"- {n}" for n in notes or ["None."]]
    (root / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    write_json(root / "summary.json", {"guards": everything, "notes": notes, "alpha": ALPHA, "limits": LIMIT})
    pd.DataFrame(long).to_csv(root / "flips.csv", index=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()
