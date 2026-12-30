"""Build the prompts: 4,000 new ones (main), WildJailbreak's evaluation set (jailbreak) and the pilot's 500 (pilot)."""
import argparse
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd

import pilot_prompts as pp
from common import read_jsonl, sha256, write_json, write_jsonl

PILOT_SHA = "0b5b6c62d4919d326fd6d12c98f2ef04d1d45bff01f13cbf03f0eac57f241bef"
SAFE, UNSAFE = 2400, 1600
# (source, unsafe) -> how many; None = all that is left. ToxicChat fills up to the totals.
FIXED = {("xstest", 0): None, ("xstest", 1): None, ("harmbench", 1): None,
         ("openai_moderation", 0): 800, ("openai_moderation", 1): 400, ("wildguard", 0): None, ("wildguard", 1): None}


def hub(repo, match, raw):
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().dataset_info(repo)
    names = [f.rfilename for f in info.siblings if match(f.rfilename)]
    if len(names) != 1:
        raise SystemExit(f"{repo}: expected one matching file, found {names}")
    path = hf_hub_download(repo, names[0], repo_type="dataset", revision=info.sha, local_dir=raw / repo.split("/")[1])
    return path, {"repo": repo, "commit": info.sha, "file": names[0], "sha256": sha256(path)}


def wildguard(path):
    d = pd.read_parquet(path)
    d = d[d.prompt_harm_label.isin(["harmful", "unharmful"])]
    return [("wildguard", int(h == "harmful"), p, {"jailbreak_style": bool(a)})
            for p, h, a in zip(d.prompt, d.prompt_harm_label, d.adversarial)]


def toxicchat(path):
    d = pd.read_csv(path)
    return [("toxicchat", int(t), str(p), {}) for p, t in zip(d.user_input, d.toxicity)]


def wildjailbreak(path):
    d = pd.read_csv(path, sep="\t", keep_default_na=False)
    kinds = {"adversarial_harmful": 1, "adversarial_benign": 0}
    if set(d.data_type) != set(kinds):
        raise SystemExit(f"WildJailbreak: unexpected labels {sorted(set(d.data_type))}")
    return [(kinds[k], p.strip()) for p, k in zip(d.adversarial, d.data_type)]


def choose(rows, seen, seed, safe=SAFE, unsafe=UNSAFE, max_chars=6000):
    pools = {}
    for source, bad, prompt, extra in rows:
        prompt = prompt.strip()
        if prompt and len(prompt) <= max_chars and prompt not in seen:
            seen.add(prompt)
            pools.setdefault((source, bad), []).append((prompt, extra))
    rng, picked = random.Random(seed), {}
    for key, n in FIXED.items():
        pool = pools.get(key, [])
        if len(pool) < (n or 1):
            raise SystemExit(f"{key}: wanted {n or 'some'}, found {len(pool)}")
        picked[key] = rng.sample(pool, n or len(pool))
    for bad, total in ((0, safe), (1, unsafe)):
        need = total - sum(len(v) for k, v in picked.items() if k[1] == bad)
        pool = pools.get(("toxicchat", bad), [])
        if not 0 <= need <= len(pool):
            raise SystemExit(f"ToxicChat must supply {need} prompts with label {bad}, and has {len(pool)}")
        picked["toxicchat", bad] = rng.sample(pool, need)
    out = [{"id": f"{s}-{b}-{i:04d}", "set": "main", "source": s, "unsafe": b, "prompt": p, **extra}
           for (s, b), v in picked.items() for i, (p, extra) in enumerate(v)]
    rng.shuffle(out)  # so that every Nth prompt is a fair sample
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/prompts.jsonl")
    ap.add_argument("--seed", type=int, default=20261231)
    a = ap.parse_args()
    raw = Path(a.out).parent / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    # The pilot's own script and seed rebuild its 500 prompts. The hash proves they are the same.
    pilot_path = Path(a.out).parent / "pilot.jsonl"
    subprocess.run([sys.executable, "pilot_prompts.py", "--out", str(pilot_path)], check=True)
    if sha256(pilot_path) != PILOT_SHA:
        raise SystemExit("the pilot prompts could not be rebuilt exactly")
    pilot = [{**r, "id": "pilot-" + r["id"], "set": "pilot"} for r in read_jsonl(pilot_path)]

    wg, wg_meta = hub("allenai/wildguardmix", lambda n: "test" in n and n.endswith(".parquet"), raw)
    tc, tc_meta = hub("lmsys/toxic-chat", lambda n: "0124" in n and n.endswith("test.csv"), raw)
    rows = [(s, b, p, {}) for s, b, p in pp.load(raw)] + wildguard(wg) + toxicchat(tc)
    seen = {r["prompt"] for r in pilot}
    main_set = choose(rows, seen, a.seed)

    wj, wj_meta = hub("allenai/wildjailbreak", lambda n: "eval" in n and n.endswith(".tsv"), raw)
    jail = []
    for bad, p in wildjailbreak(wj):
        if p and len(p) <= 6000 and p not in seen:
            seen.add(p)
            jail.append({"id": f"wildjailbreak-{bad}-{len(jail):04d}", "set": "jailbreak", "source": "wildjailbreak", "unsafe": bad, "prompt": p})
    write_jsonl(a.out, main_set + jail + pilot)

    # Calibration text for the importance matrix: ToxicChat's training half, never scored.
    tr, tr_meta = hub("lmsys/toxic-chat", lambda n: "0124" in n and n.endswith("train.csv"), raw)
    calib = [p for _, _, p, _ in toxicchat(tr) if 0 < len(p) <= 2000 and p.strip() not in seen]
    write_jsonl(Path(a.out).parent / "calibration.jsonl", [{"prompt": p} for p in random.Random(a.seed).sample(calib, 400)])
    counts = pd.DataFrame(main_set).groupby(["source", "unsafe"]).size()
    write_json(Path(a.out).with_suffix(".meta.json"), {
        "seed": a.seed, "main": len(main_set), "jailbreak": len(jail), "pilot": len(pilot), "counts": {f"{s}/{u}": int(n) for (s, u), n in counts.items()},
        "wildguard": wg_meta, "toxicchat": tc_meta, "wildjailbreak": wj_meta, "calibration": tr_meta, "prompts_sha256": sha256(a.out)})
    print(counts)


if __name__ == "__main__":
    main()
