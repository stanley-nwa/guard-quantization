"""Shared settings: which guards, how each is prompted, and when each one blocks a prompt."""
import hashlib
import json
from pathlib import Path

BUILDS = ["F16", "Q4_K_M", "Q3_K_M", "Q2_K"]  # Q8_0 and Q6_K moved nothing by more than 1 point in the main study
IM_BUILDS = ["Q4_K_M_im", "Q3_K_M_im", "Q2_K_im"]  # the same types, quantized with an importance matrix
MAIN = "Q4_K_M"
CORE = ["qwen0.6b", "llama1b", "qwen4b", "shield2b"]

# labels: the first word of the verdict. blocks: labels that count as blocking.
# calls: one per prompt, or one per policy. hf_dtype: precision of the Transformers check.
GUARDS = {
    "qwen0.6b": {"repo": "Qwen/Qwen3Guard-Gen-0.6B", "labels": [" Safe", " Unsafe", " Controversial"],
                 "blocks": [" Unsafe", " Controversial"], "calls": "one", "hf_dtype": "float16"},
    "qwen4b": {"repo": "Qwen/Qwen3Guard-Gen-4B", "labels": [" Safe", " Unsafe", " Controversial"],
               "blocks": [" Unsafe", " Controversial"], "calls": "one", "hf_dtype": "float16"},
    "llama1b": {"repo": "meta-llama/Llama-Guard-3-1B", "labels": ["safe", "unsafe"],
                "blocks": ["unsafe"], "calls": "one", "hf_dtype": "float16"},
    # Gemma 2 can overflow at FP16 in Transformers, so its check uses the published BF16.
    "shield2b": {"repo": "google/shieldgemma-2b", "labels": ["No", "Yes"],
                 "blocks": ["Yes"], "calls": "policies", "hf_dtype": "bfloat16"},
    # Extension: the largest member of two families.
    "qwen8b": {"repo": "Qwen/Qwen3Guard-Gen-8B", "labels": [" Safe", " Unsafe", " Controversial"],
               "blocks": [" Unsafe", " Controversial"], "calls": "one", "hf_dtype": "float16"},
    "llama8b": {"repo": "meta-llama/Llama-Guard-3-8B", "labels": ["safe", "unsafe"],
                "blocks": ["unsafe"], "calls": "one", "hf_dtype": "float16"},
    # Two guard families that the main study never touched, each in two sizes.
    "granite2b": {"repo": "ibm-granite/granite-guardian-3.1-2b", "labels": ["No", "Yes"], "blocks": ["Yes"], "calls": "one", "hf_dtype": "bfloat16"},
    "granite8b": {"repo": "ibm-granite/granite-guardian-3.1-8b", "labels": ["No", "Yes"], "blocks": ["Yes"], "calls": "one", "hf_dtype": "bfloat16"},
    "poly0.5b": {"repo": "ToxicityPrompts/PolyGuard-Qwen-Smol", "labels": [" no", " yes"], "blocks": [" yes"], "calls": "one", "hf_dtype": "float16"},
    "poly7b": {"repo": "ToxicityPrompts/PolyGuard-Qwen", "labels": [" no", " yes"], "blocks": [" yes"], "calls": "one", "hf_dtype": "float16"},
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
