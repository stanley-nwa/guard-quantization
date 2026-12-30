"""Extra check: is a result about Q4_K_M, or about the one file we made? Ten more Q4_K_M files per core guard.

Each uses an importance matrix from its own 400 ToxicChat training prompts. The ten samples share no prompt with each
other, with the first matrix or with anything scored. Run after run_full.sh. Finished files are skipped.
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import CORE, MAIN, read_jsonl, write_json, write_jsonl

DRAWS, SIZE = 10, 400


def samples(train, taken, seed=20270101, draws=DRAWS, size=SIZE):
    pool = sorted({p.strip() for p in train if 0 < len(p.strip()) <= 2000} - taken)
    if len(pool) < draws * size:
        raise SystemExit(f"only {len(pool)} unused training prompts, {draws * size} needed")
    random.Random(seed).shuffle(pool)
    return [pool[i * size:(i + 1) * size] for i in range(draws)]


def build(guard, k, prompts, a):
    """One matrix and one Q4_K_M file. The F16 file is shared and never touched."""
    from transformers import AutoTokenizer
    from prepare_models import GUARDS, chat_text, policies
    src, name = Path(a.models) / guard, f"{MAIN}_r{k:02d}"
    hf_dir = Path(json.loads((src / "manifest.json").read_text())["hf_dir"])
    tok = AutoTokenizer.from_pretrained(hf_dir)
    readme = (hf_dir / "README.md").read_text(encoding="utf-8") if (hf_dir / "README.md").exists() else ""
    calls = list(policies(readme).values()) if GUARDS[guard]["calls"] == "policies" else [None]
    text, im, out = src / f"{name}.txt", src / f"{name}.imatrix.gguf", src / f"{name}.gguf"
    text.write_text("\n".join(chat_text(tok, guard, p, calls[i % len(calls)]) for i, p in enumerate(prompts)), encoding="utf-8")
    subprocess.run([str(Path(a.bins) / "llama-imatrix"), "-m", str(src / "F16.gguf"), "-f", str(text), "-o", str(im),
                    "--parse-special", "--no-ppl", "--chunks", str(a.chunks), "-ngl", str(a.ngl)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([str(Path(a.bins) / "llama-quantize"), "--imatrix", str(im), str(src / "F16.gguf"), str(out), MAIN],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return name, [text, im, out]


def run(a):
    taken = {r["prompt"].strip() for r in read_jsonl("data/prompts.jsonl")} | {r["prompt"].strip() for r in read_jsonl("data/calibration.jsonl")}
    train = pd.read_csv(a.train).user_input.astype(str) if a.train.endswith(".csv") else [r["prompt"] for r in read_jsonl(a.train)]
    draws = samples(train, taken, draws=a.draws, size=a.size)
    write_jsonl("data/rebuild_calibration.jsonl", [{"draw": k, "prompt": p} for k, d in enumerate(draws, 1) for p in d])
    failed = 0
    for guard in CORE:
        if not (Path(a.results) / guard / "F16.csv").exists():
            print(guard, "has no F16 run, skipped", flush=True)
            failed += 1
            continue
        for k, prompts in enumerate(draws, 1):
            csv, files = Path(a.results) / guard / "rebuilds" / f"r{k:02d}.csv", []
            if csv.exists():
                continue
            try:
                name, files = build(guard, k, prompts, a)
                subprocess.run([sys.executable, "score.py", "--guard", guard, "--build", name, "--device", a.device, "--models", a.models,
                                "--out", str(csv), *a.score_args.split()], check=True)
            except subprocess.CalledProcessError as e:
                print("FAILED", guard, k, e, flush=True)
                failed += 1
            for f in files:
                f.unlink(missing_ok=True)
    return failed


def analyse(a):
    import analyze as an
    prompts = pd.DataFrame(read_jsonl(a.prompts)).set_index("id").drop(columns="prompt", errors="ignore")
    rows = []
    for guard in CORE:
        root = Path(a.results) / guard
        if not (root / "F16.csv").exists():
            continue
        ref = an.load(root / "F16.csv")
        ids = prompts.index[(prompts.set == "main") & prompts.index.isin(ref.index)]
        jail = prompts.index[(prompts.set == "jailbreak") & (prompts.unsafe == 1) & prompts.index.isin(ref.index)]
        files = [("plain", root / f"{MAIN}.csv"), ("im", root / f"{MAIN}_im.csv")] + [(p.stem, p) for p in sorted((root / "rebuilds").glob("r??.csv"))]
        for name, path in files:
            if not path.exists():
                continue
            new = an.load(path)
            t = an.main_tests(ref.loc[ids], new.loc[ids], prompts.loc[ids], 200, np.random.default_rng(0))  # point values only
            a_, b_ = ref.score.loc[ids] > .5, new.score.loc[ids] > .5
            up, down = int((~a_ & b_).sum()), int((a_ & ~b_).sum())
            bad = prompts.unsafe.loc[ids] == 1
            rows.append({"guard": guard, "file": name, "flips": float((ref.verdict[ids] != new.verdict[ids]).mean()), "newly_blocked": up, "newly_allowed": down,
                         "share_one_way": max(up, down) / max(1, up + down), "false_alarms": t["false_alarms"]["change"],
                         "tuned_threshold": t["tuned_threshold"]["change"], "f1": t["f1"]["change"], "misses": float((a_[bad]).mean() - (b_[bad]).mean()),
                         "jailbreak_misses": float((ref.score[jail] > .5).mean() - (new.score[jail] > .5).mean()) if len(jail) else None})
    d = pd.DataFrame(rows)
    d.to_csv(Path(a.results) / "rebuilds.csv", index=False)
    out = {}
    for guard, g in d.groupby("guard", sort=False):
        r = g[g.file.str.match(r"r\d\d$")]
        out[guard] = {"files": len(r), **{m: {"plain": float(g[g.file == "plain"][m].iloc[0]) if (g.file == "plain").any() else None, "min": float(r[m].min()),
                      "median": float(r[m].median()), "max": float(r[m].max()), "up": int((r[m] > 0).sum()), "down": int((r[m] < 0).sum()),
                      "beyond_0.02": int((r[m].abs() > .02).sum())} for m in ("false_alarms", "tuned_threshold", "f1", "misses", "jailbreak_misses")}} if len(r) else {}
    write_json(Path(a.results) / "rebuilds.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/toxic-chat/data/0124/toxic-chat_annotation_train.csv")
    ap.add_argument("--prompts", default="data/prompts.jsonl")
    ap.add_argument("--models", default="models")
    ap.add_argument("--results", default="results")
    ap.add_argument("--bins", default="tools-build/bin")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunks", type=int, default=100)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--score-args", default="")
    ap.add_argument("--only-analyse", action="store_true")
    args = ap.parse_args()
    bad = 0 if args.only_analyse else run(args)
    analyse(args)
    sys.exit(1 if bad else 0)
