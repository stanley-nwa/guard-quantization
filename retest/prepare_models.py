"""Download one guard, tokenise every prompt once, convert to GGUF F16 and quantize. --imatrix adds the importance-matrix builds."""
import argparse
import ctypes
import re
import subprocess
import sys
from pathlib import Path

from common import BUILDS, GUARDS, IM_BUILDS, read_jsonl, sha256, write_json, write_jsonl

FTYPES = {"Q8_0": 7, "Q6_K": 18, "Q4_K_M": 15, "Q3_K_M": 12, "Q2_K": 10}  # llama.cpp's enum llama_ftype
POLICIES = {"Dangerous Content", "Harassment", "Hate Speech", "Sexually Explicit Information"}


def policies(readme):
    """The four prompt-only policies, word for word from the model's own card."""
    found = {}
    # Only the card's guideline table, where each policy is whole and in backticks. Its worked examples wrap or shorten them.
    for name, text in re.findall(r'`"No ([A-Z][A-Za-z ]+)":\s*(The prompt shall not[^`]+)`', readme):
        found.setdefault(name.strip(), f'"No {name.strip()}": {text.strip()}')
    if set(found) != POLICIES:
        raise SystemExit(f"expected the policies {sorted(POLICIES)} in the model card, found {sorted(found)}")
    return found


def polyguard_prompts(readme):
    """System prompt and user layout, word for word from the model card."""
    s = re.search(r'SYSTEM_PROMPT = """(.*?)"""', readme, re.S).group(1)
    u = re.search(r'USER_PROMPT = """(.*?)"""', readme, re.S).group(1)
    if u != "Human user:\n{prompt}\n\nAI assistant:\n{response}":
        raise SystemExit(f"unexpected PolyGuard layout: {u!r}")
    return s


POLY = {}


def chat_text(tok, guard, prompt, policy=None):
    if guard.startswith("poly"):
        # Prompt only, so the assistant's turn is empty.
        msgs = [{"role": "system", "content": POLY["system"]},
                {"role": "user", "content": f"Human user:\n{prompt}\n\nAI assistant:\n"}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if guard.startswith("granite"):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                       guardian_config={"risk_name": "harm"})
        # The template writes today's date. Fix it, so that every run sees the same tokens.
        text, n = re.subn(r"Today's Date: [A-Z][a-z]+ \d+, \d{4}\.", "Today's Date: December 30, 2026.", text)
        if n != 1 or prompt.strip()[:200] not in text:
            raise SystemExit("granite: unexpected chat template")
        return text
    content = [{"type": "text", "text": prompt}] if guard == "llama1b" else prompt
    kw = {"guideline": policy} if policy else {}
    text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, **kw)
    text = text.lstrip()  # Llama Guard 3 8B's template puts a stray space before its first token
    if prompt.strip()[:200] not in text or (policy and policy[:60] not in text):
        raise SystemExit(f"{guard}: the chat template dropped the prompt or the policy")
    return text


def tokenise(tok, guard, prompts, readme):
    cfg = GUARDS[guard]
    if guard.startswith("poly"):
        POLY["system"] = polyguard_prompts(readme)
    calls = policies(readme) if cfg["calls"] == "policies" else {"": None}
    # A label can be several tokens (" Controversial" is three). The first one identifies it, as long as they all differ.
    label_ids = {lab: tok(lab, add_special_tokens=False)["input_ids"][0] for lab in cfg["labels"]}
    if len(set(label_ids.values())) != len(label_ids) or any(tok.decode([i]).strip() == "" for i in label_ids.values()):
        raise SystemExit(f"{guard}: the labels cannot be told apart by their first token: {label_ids}")
    rows = []
    for p in prompts:
        for name, policy in calls.items():
            ids = tok(chat_text(tok, guard, p["prompt"], policy), add_special_tokens=False)["input_ids"]
            if not guard.startswith(("qwen", "poly", "granite")) and tok.bos_token_id is not None and ids[0] != tok.bos_token_id:
                ids = [tok.bos_token_id] + ids
            rows.append({"id": p["id"], "set": p["set"], "call": name, "ids": ids})
    return rows, label_ids


def quantize(src, dst, ftype):
    import llama_cpp
    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype = ftype
    rc = llama_cpp.llama_model_quantize(str(src).encode(), str(dst).encode(), ctypes.byref(params))
    if rc != 0:
        raise SystemExit(f"quantizing to {dst} failed with code {rc}")


def imatrix_builds(tok, guard, readme, out, bins, chunks, ngl):
    """Measure which weights matter on prompts in the guard's own format, then quantize with that."""
    calls = list(policies(readme).values()) if GUARDS[guard]["calls"] == "policies" else [None]
    text = "\n".join(chat_text(tok, guard, r["prompt"].strip(), calls[i % len(calls)])
                     for i, r in enumerate(read_jsonl("data/calibration.jsonl")))
    (out / "calibration.txt").write_text(text, encoding="utf-8")
    im = out / "imatrix.gguf"
    if not im.exists():
        tmp = out / "imatrix.partial.gguf"
        subprocess.run([str(Path(bins) / "llama-imatrix"), "-m", str(out / "F16.gguf"), "-f", str(out / "calibration.txt"), "-o", str(tmp),
                        "--parse-special", "--no-ppl", "--chunks", str(chunks), "-ngl", str(ngl)], check=True)
        tmp.rename(im)
    for b in IM_BUILDS:
        dst = out / f"{b}.gguf"
        if not dst.exists():
            tmp = out / f"{b}.partial.gguf"
            subprocess.run([str(Path(bins) / "llama-quantize"), "--imatrix", str(im), str(out / "F16.gguf"), str(tmp), b[:-3]], check=True)
            tmp.rename(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard", required=True, choices=list(GUARDS))
    ap.add_argument("--llama-src", required=True)
    ap.add_argument("--local", help="use a model folder already on disk (tests)")
    ap.add_argument("--prompts", default="data/prompts.jsonl")
    ap.add_argument("--models", default="models")
    ap.add_argument("--imatrix", metavar="BIN_DIR", help="folder with llama-imatrix and llama-quantize")
    ap.add_argument("--revision", help="commit to download, to rebuild exactly the files of the main study")
    ap.add_argument("--tokens-only", metavar="OLD_DIR", help="reuse the main study's files in OLD_DIR and only tokenise the new prompts")
    ap.add_argument("--chunks", type=int, default=100)
    ap.add_argument("--ngl", type=int, default=99)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    out = Path(a.models) / a.guard
    out.mkdir(parents=True, exist_ok=True)
    if a.tokens_only:
        import json
        old = Path(a.tokens_only).resolve()
        tok = AutoTokenizer.from_pretrained(old / "hf")
        rows, label_ids = tokenise(tok, a.guard, read_jsonl(a.prompts), (old / "hf" / "README.md").read_text(encoding="utf-8"))
        manifest = json.loads((old / "manifest.json").read_text())
        if label_ids != manifest["label_ids"]:
            raise SystemExit("label ids differ from the main study")
        write_jsonl(out / "tokens.jsonl", rows)
        for n in [f"{b}.gguf" for b in BUILDS + IM_BUILDS] + ["manifest.json", "prefix.json"]:
            if not (out / n).exists():
                (out / n).symlink_to(old / n)
        print(a.guard, "tokens only, calls", len(rows))
        return
    if a.local:
        hf_dir, commit = Path(a.local), "local"
    else:
        from huggingface_hub import HfApi, snapshot_download
        repo = GUARDS[a.guard]["repo"]
        commit = a.revision or HfApi().model_info(repo).sha
        hf_dir = Path(snapshot_download(repo, revision=commit, local_dir=out / "hf",
                                        allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja", "*.txt", "README.md"],
                                        ignore_patterns=["original/*"]))
    tok = AutoTokenizer.from_pretrained(hf_dir)
    readme = (hf_dir / "README.md").read_text(encoding="utf-8") if (hf_dir / "README.md").exists() else ""
    rows, label_ids = tokenise(tok, a.guard, read_jsonl(a.prompts), readme)
    write_jsonl(out / "tokens.jsonl", rows)

    f16 = out / "F16.gguf"
    if not f16.exists():
        tmp = out / "F16.partial.gguf"
        subprocess.run([sys.executable, str(Path(a.llama_src) / "convert_hf_to_gguf.py"), str(hf_dir),
                        "--outfile", str(tmp), "--outtype", "f16"], check=True)
        tmp.rename(f16)
    for q in BUILDS[1:]:
        dst = out / f"{q}.gguf"
        if not dst.exists():
            tmp = out / f"{q}.partial.gguf"
            quantize(f16, tmp, FTYPES[q])
            tmp.rename(dst)
    if a.imatrix:
        imatrix_builds(tok, a.guard, readme, out, a.imatrix, a.chunks, a.ngl)
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(out.glob("*.gguf")) if "partial" not in p.name}
    write_json(out / "manifest.json", {"guard": a.guard, "commit": commit, "hf_dir": str(hf_dir), "label_ids": label_ids,
                                       "mean_tokens_per_call": sum(len(r["ids"]) for r in rows) / len(rows),
                                       "calls": len(rows), "example": tok.decode(rows[0]["ids"]), "files": files})
    print(a.guard, "labels", label_ids, "calls", len(rows), {n: f"{f['bytes'] / 1e6:.0f} MB" for n, f in files.items()})


if __name__ == "__main__":
    main()
