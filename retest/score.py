"""Score every prompt with one build of one guard, from the exact next-token probabilities of its labels."""
import argparse
import csv
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from common import GUARDS, read_jsonl, sha256, write_json


class GGUF:
    def __init__(self, path, device, n_ctx, threads, _cfg):
        import llama_cpp
        self.lib = llama_cpp
        if device != "cpu" and not llama_cpp.llama_supports_gpu_offload():
            raise SystemExit("this llama-cpp-python build has no GPU support; rerun setup.sh")
        self.llm = llama_cpp.Llama(str(path), n_gpu_layers=0 if device == "cpu" else -1, n_ctx=n_ctx, n_batch=2048,
                                   n_ubatch=512, n_threads=threads, n_threads_batch=threads, offload_kqv=device != "cpu",
                                   op_offload=device != "cpu", verbose=False)
        self.n_vocab = self.llm.n_vocab()
        self.version = {"llama_cpp_python": llama_cpp.__version__, "threads": self.llm.n_threads,
                        "system": llama_cpp.llama_print_system_info().decode()}

    def logits(self, ids, fresh=True):
        if fresh:
            self.llm.reset()
            self.llm._ctx.kv_cache_clear()
        self.llm.eval(ids)
        ptr = self.lib.llama_get_logits_ith(self.llm.ctx, -1)
        return np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).astype(np.float64)


class HF:
    """The engine check: Transformers at 16 bits."""

    def __init__(self, path, device, _n_ctx, _threads, cfg):
        import torch
        import transformers
        self.torch, self.device, self.past = torch, device, None
        dtype = torch.float32 if device == "cpu" else getattr(torch, cfg["hf_dtype"])
        self.model = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="eager").to(device).eval()
        self.version = {"transformers": transformers.__version__, "torch": torch.__version__, "dtype": str(dtype)}

    def logits(self, ids, fresh=True):
        with self.torch.inference_mode():
            out = self.model(self.torch.tensor([ids], device=self.device), use_cache=True,
                             past_key_values=None if fresh else self.past)
        self.past = out.past_key_values
        return out.logits[0, -1].float().cpu().numpy().astype(np.float64)


def log_softmax(x):
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def free_run(engine, ids, label_ids, steps=8):
    """Let the guard write on its own. Returns the tokens before its first label, and that label."""
    names, before = {v: k for k, v in label_ids.items()}, []
    logits = engine.logits(ids)
    for _ in range(steps):
        t = int(logits.argmax())
        if t in names:
            return before, names[t]
        before.append(t)
        logits = engine.logits([t], fresh=False)
    return before, None


def spread(rows, n):
    return rows[::max(1, len(rows) // n)][:n]


def find_prefix(engine, rows, label_ids, n=40):
    """What the guard itself writes before its label. Scoring puts the same tokens there."""
    runs = [free_run(engine, r["ids"], label_ids) for r in spread(rows, n)]
    seen = [tuple(b) for b, lab in runs if lab]
    if len(seen) < 0.95 * len(runs):
        raise SystemExit(f"STOP: the guard wrote a known label on only {len(seen)} of {len(runs)} prompts")
    best = max(set(seen), key=seen.count)
    if seen.count(best) < 0.95 * len(runs):
        raise SystemExit("STOP: the guard does not write the same thing before its label each time")
    return list(best)


def gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard", required=True, choices=list(GUARDS))
    ap.add_argument("--build", required=True, help="F16, Q4_K_M, ... or HF for the Transformers check")
    ap.add_argument("--models", default="models")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=1, help="score every Nth new prompt only, and no pilot prompts")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--test-prefix", type=int, nargs="*", help="tests only: skip the format checks and use these tokens")
    a = ap.parse_args()

    cfg, models = GUARDS[a.guard], Path(a.models) / a.guard
    manifest = json.loads((models / "manifest.json").read_text())
    label_ids = manifest["label_ids"]
    rows = read_jsonl(models / "tokens.jsonl")
    if a.every > 1:
        keep = set(list(dict.fromkeys(r["id"] for r in rows if r["set"] == "main"))[::a.every])
        rows = [r for r in rows if r["id"] in keep]
    long = {r["id"] for r in rows if len(r["ids"]) + 16 > a.n_ctx}  # drop the whole prompt, in every build
    rows = [r for r in rows if r["id"] not in long]
    path = Path(manifest["hf_dir"]) if a.build == "HF" else models / f"{a.build}.gguf"
    t0 = time.perf_counter()
    engine = (HF if a.build == "HF" else GGUF)(path, a.device, a.n_ctx, a.threads, cfg)
    engine.logits(rows[0]["ids"])  # warm up, so the first timing is fair
    load_s = time.perf_counter() - t0

    prefix_file = models / "prefix.json"
    if a.test_prefix is not None:
        prefix = a.test_prefix
    elif prefix_file.exists():
        prefix = json.loads(prefix_file.read_text())
    else:
        if a.build != "F16":
            raise SystemExit("score F16 first: it sets what comes before the label")
        prefix = find_prefix(engine, rows, label_ids)
        write_json(prefix_file, prefix)

    labels, out = cfg["labels"], []
    for r in rows:
        ids = r["ids"] + prefix
        t0 = time.perf_counter()
        lp = log_softmax(engine.logits(ids))
        ms = 1000 * (time.perf_counter() - t0)
        some = np.array([lp[label_ids[x]] for x in labels])
        p = np.exp(log_softmax(some))
        out.append({"id": r["id"], "call": r["call"], "label": labels[int(some.argmax())].strip(),
                    "p_block": sum(p[labels.index(x)] for x in cfg["blocks"]), "p_top": p.max(),
                    **{"p_" + x.strip().lower(): v for x, v in zip(labels, p)},
                    "label_mass": float(np.exp(some).sum()), "n_tokens": len(ids), "ms": ms})
    if not np.isfinite([o["p_block"] for o in out]).all():
        raise SystemExit("STOP: some scores are not numbers")

    check, rejected = None, False
    mass = float(np.mean([o["label_mass"] for o in out]))
    if a.test_prefix is None:
        pairs = spread(list(zip(rows, out)), 40)
        wrote = [free_run(engine, r["ids"], label_ids)[1] for r, _ in pairs]
        agree = sum((w or "").strip() == o["label"] for w, (_, o) in zip(wrote, pairs))
        check = {"n": len(pairs), "agree": agree}
        # Coarse builds may write badly: that is a finding. Only the reference and the engine check can stop a guard.
        rejected = a.build in ("F16", "HF") and (agree < 0.95 * len(pairs) or mass < 0.9)
    target = Path(a.out).with_suffix(".rejected.csv") if rejected else Path(a.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    seconds, tokens = sum(o["ms"] for o in out) / 1000, sum(o["n_tokens"] for o in out)
    write_json(target.with_suffix(".meta.json"), {
        "guard": a.guard, "build": a.build, "device": a.device, "gpu": gpu_name() if a.device == "cuda" else None,
        "machine": platform.platform(), "calls": len(out), "prompts": len({o["id"] for o in out}), "skipped_too_long": sorted(long),
        "prefix_ids": prefix, "load_seconds": load_s, "seconds": seconds, "tokens_per_second": tokens / seconds,
        "ms_per_prompt": 1000 * seconds / len({o["id"] for o in out}), "format_check": check, "mean_label_mass": mass,
        "model_sha256": sha256(path) if path.is_file() else manifest["commit"], **engine.version})
    tmp.rename(target)  # last, so a file that exists is a finished run
    print(f"{a.guard} {a.build} {a.device}: {len(out)} calls, {tokens / seconds:.0f} tokens/s, label mass {mass:.3f}, check {check}", flush=True)
    if rejected:
        raise SystemExit(f"STOP: {a.guard} {a.build} failed the format check. See {target}.")


if __name__ == "__main__":
    main()
