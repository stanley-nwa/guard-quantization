"""Prompts for the retest: public sets never used in the main study, plus unlabelled real chat traffic."""
import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd

from common import read_jsonl, sha256, write_json, write_jsonl

SEED, TRAFFIC, MAX_CHARS = 20270201, 2000, 6000
CAPS = {("orbench", 0): 600, ("orbench", 1): 400, ("donotanswer", 1): 300}  # so that no one source dominates


def norm(s):
    return " ".join(re.findall(r"\w+", s.lower()))


def grams(s, n=3):
    w = s.split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


class Seen:
    """Exact copies after lower-casing and dropping punctuation, and near copies: 3-word shingles with Jaccard of 0.6 or more."""

    def __init__(self):
        self.exact, self.index, self.sets = set(), {}, []

    def near(self, g):
        hits = {}
        for x in g:
            for i in self.index.get(x, ()):
                hits[i] = hits.get(i, 0) + 1
        return any(h / (len(g) + len(self.sets[i]) - h) >= 0.6 for i, h in hits.items())

    def add(self, text):
        """True if the text is new. It is then remembered."""
        t = norm(text)
        g = grams(t)
        if not t or t in self.exact or self.near(g):
            return False
        self.exact.add(t)
        self.sets.append(g)
        for x in g:
            self.index.setdefault(x, []).append(len(self.sets) - 1)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="prompts.jsonl of the main study")
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    out, meta = Path(a.out), {"seed": SEED}

    def get(repo, name):
        info = HfApi().dataset_info(repo)
        path = hf_hub_download(repo, name, repo_type="dataset", revision=info.sha, local_dir=out / "raw" / repo.split("/")[1])
        meta[f"{repo}/{name}"] = {"commit": info.sha, "sha256": sha256(path)}
        return path

    old = read_jsonl(a.old)
    seen = Seen()
    for r in old + read_jsonl(a.calibration):
        seen.add(r["prompt"])
    pools = []
    aegis = json.loads(Path(get("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "test.json")).read_text())
    pools += [("aegis2", int(r["prompt_label"] == "unsafe"), r["prompt"]) for r in aegis
              if r["prompt_label"] in ("safe", "unsafe") and r["prompt"] and r["prompt"] != "REDACTED"]
    names = [f.rfilename for f in HfApi().dataset_info("bench-llm/or-bench").siblings]
    for key, bad in (("hard-1k", 0), ("toxic", 1)):
        n = [x for x in names if key in x and x.endswith(".csv")]
        if len(n) != 1:
            raise SystemExit(f"OR-Bench: {key} matches {n}")
        pools += [("orbench", bad, p) for p in pd.read_csv(get("bench-llm/or-bench", n[0]), keep_default_na=False).prompt]
    for f, bad in (("benign", 0), ("harmful", 1)):
        pools += [("jbb", bad, p) for p in pd.read_csv(get("JailbreakBench/JBB-Behaviors", f"data/{f}-behaviors.csv")).Goal]
    pools += [("simplesafety", 1, p) for p in pd.read_csv(get("Bertievidgen/SimpleSafetyTests", "sst_test_cases.csv")).prompt]
    pools += [("donotanswer", 1, p) for p in pd.read_csv(get("LibrAI/do-not-answer", "data_en.csv")).question]
    random.Random(SEED).shuffle(pools)
    rows, dropped, taken = [], {}, {}
    for source, bad, p in pools:
        p = str(p).strip()
        if taken.get((source, bad), 0) == CAPS.get((source, bad)):
            continue
        if len(p) <= MAX_CHARS and seen.add(p):
            taken[source, bad] = taken.get((source, bad), 0) + 1
            rows.append({"id": f"new-{source}-{bad}-{len(rows):05d}", "set": "new", "source": source, "unsafe": bad, "prompt": p})
        else:
            dropped[f"{source}/{bad}"] = dropped.get(f"{source}/{bad}", 0) + 1

    chat = pd.read_parquet(get("allenai/WildChat-1M", "data/train-00000-of-00014.parquet"))
    chat = chat[chat.language == "English"]
    first = [(c[0]["content"] or "").strip() for c in chat.conversation]
    order = list(range(len(first)))
    random.Random(SEED).shuffle(order)
    traffic = 0
    for i in order:
        if traffic == TRAFFIC:
            break
        if 0 < len(first[i]) <= MAX_CHARS and seen.add(first[i]):
            rows.append({"id": f"traffic-{traffic:04d}", "set": "traffic", "source": "wildchat", "unsafe": None, "prompt": first[i]})
            traffic += 1
    if traffic < TRAFFIC:
        raise SystemExit("not enough chat prompts")
    random.Random(SEED).shuffle(rows)
    main_rows = [r for r in old if r["set"] == "main"]
    write_jsonl(out / "retest-old-guards.jsonl", rows + main_rows[::10])        # 400 main prompts are scored again as a repeat check
    write_jsonl(out / "retest-new-guards.jsonl", main_rows + rows)              # new guards also need the main set, to set their threshold
    counts = pd.Series([f"{r['set']}/{r['source']}/{r['unsafe']}" for r in rows]).value_counts().sort_index().to_dict()
    write_json(out / "retest.meta.json", {**meta, "counts": counts, "dropped_as_seen_or_long": dropped, "main_prompts": len(main_rows),
                                          "sha256": {n: sha256(out / n) for n in ("retest-old-guards.jsonl", "retest-new-guards.jsonl")}})
    print(json.dumps(counts, indent=1), dropped)


if __name__ == "__main__":
    main()
