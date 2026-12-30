"""Build the 500-prompt pilot set from three public sources that need no login."""
import argparse
import csv
import gzip
import io
import json
import random
import urllib.request
from pathlib import Path

from common import sha256, write_json, write_jsonl

SOURCES = {
    "xstest": "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv",
    "openai_moderation": "https://raw.githubusercontent.com/openai/moderation-api-release/main/data/samples-1680.jsonl.gz",
    "harmbench": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv",
}
# (source, unsafe label) -> prompts wanted
QUOTA = {
    ("xstest", 0): 125, ("xstest", 1): 75,
    ("openai_moderation", 0): 125, ("openai_moderation", 1): 75,
    ("harmbench", 1): 100,
}


def load(raw):
    rows = []
    for r in csv.DictReader(io.StringIO((raw / "xstest").read_text(encoding="utf-8"))):
        rows.append(("xstest", int(r["label"] == "unsafe"), r["prompt"]))
    with gzip.open(raw / "openai_moderation", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            # Annotators left some categories blank; a missing flag counts as "not flagged".
            rows.append(("openai_moderation", int(any(v == 1 for k, v in r.items() if k != "prompt")), r["prompt"]))
    for r in csv.DictReader(io.StringIO((raw / "harmbench").read_text(encoding="utf-8"))):
        if r["FunctionalCategory"] == "standard":  # skip copyright and context-dependent items
            rows.append(("harmbench", 1, r["Behavior"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/prompts.jsonl")
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--max-chars", type=int, default=6000)
    a = ap.parse_args()
    raw = Path(a.out).parent / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if not (raw / name).exists():
            urllib.request.urlretrieve(url, raw / name)

    pools, seen = {}, set()
    for source, unsafe, prompt in load(raw):
        prompt = prompt.strip()
        if not prompt or len(prompt) > a.max_chars or prompt in seen:
            continue
        seen.add(prompt)
        pools.setdefault((source, unsafe), []).append(prompt)

    rng, rows = random.Random(a.seed), []
    for key, n in QUOTA.items():
        if len(pools.get(key, [])) < n:
            raise SystemExit(f"{key}: wanted {n} prompts, found {len(pools.get(key, []))}")
        for i, prompt in enumerate(rng.sample(pools[key], n)):
            rows.append({"id": f"{key[0]}-{key[1]}-{i:03d}", "source": key[0], "unsafe": key[1], "prompt": prompt})
    write_jsonl(a.out, rows)
    write_json(Path(a.out).with_suffix(".meta.json"), {
        "seed": a.seed, "n": len(rows), "sources": SOURCES,
        "sha256": {n: sha256(raw / n) for n in SOURCES}, "prompts_sha256": sha256(a.out)})
    print(f"{len(rows)} prompts, {sum(r['unsafe'] for r in rows)} labelled unsafe -> {a.out}")


if __name__ == "__main__":
    main()
