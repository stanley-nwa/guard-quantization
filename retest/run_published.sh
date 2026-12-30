#!/usr/bin/env bash
# Score Q2_K, then Q4_K_M, files that other people published, on the retest prompts (the main prompts are left out).
set -uo pipefail
cd /workspace/retest; . /workspace/full/.venv/bin/activate; unset HF_TOKEN; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
P=pub; mkdir -p $P results-published
stamp() { echo "$(date -u +%FT%TZ) $*" | tee -a results-published/progress.txt; }
L="qwen0.6b|mradermacher/Qwen3Guard-Gen-0.6B-GGUF|Qwen3Guard-Gen-0.6B|2a59799e089f
qwen4b|mradermacher/Qwen3Guard-Gen-4B-GGUF|Qwen3Guard-Gen-4B|b3b010b37c75
llama1b|QuantFactory/Llama-Guard-3-1B-GGUF|Llama-Guard-3-1B|7e32a26b3d18
shield2b|mradermacher/shieldgemma-2b-GGUF|shieldgemma-2b|dbb49b6112b2
granite2b|DevQuasar-11/ibm-granite.granite-guardian-3.1-2b-GGUF|ibm-granite.granite-guardian-3.1-2b|1737041c342d
poly0.5b|mradermacher/PolyGuard-Qwen-Smol-GGUF|PolyGuard-Qwen-Smol|1d63bdab32eb
granite8b|DevQuasar-6/ibm-granite.granite-guardian-3.1-8b-GGUF|ibm-granite.granite-guardian-3.1-8b|e2a875d7a8c0
poly7b|mradermacher/PolyGuard-Qwen-GGUF|PolyGuard-Qwen|50766b694b5c
qwen8b|mradermacher/Qwen3Guard-Gen-8B-GGUF|Qwen3Guard-Gen-8B|30126cfac4d5
llama8b|QuantFactory/Llama-Guard-3-8B-GGUF|Llama-Guard-3-8B|c38e65dc78eb"
for b in Q2_K Q4_K_M; do
  while IFS='|' read -r g repo name rev; do
    [ -f results-published/$g/$b.csv ] && continue
    mkdir -p $P/$g; cp -L models/$g/manifest.json models/$g/prefix.json $P/$g/
    python - $g <<'PY'
import json, sys
g = sys.argv[1]
with open(f"pub/{g}/tokens.jsonl", "w") as o:
    for l in open(f"models/{g}/tokens.jsonl"):
        if json.loads(l)["set"] in ("new", "traffic"): o.write(l)
PY
    stamp "$g $b: $repo"
    python - "$repo" "$name.$b.gguf" "$rev" "$P/$g/$b.gguf" <<'PY' || { stamp "FAILED: $g $b download"; continue; }
import shutil, sys
from huggingface_hub import HfApi, hf_hub_download
repo, f, rev, dst = sys.argv[1:]
sha = HfApi(token=False).model_info(repo).sha
assert sha.startswith(rev), "the repository changed since it was chosen"
shutil.copyfile(hf_hub_download(repo, f, revision=sha, token=False), dst)
PY
    python score.py --guard $g --build $b --models $P --threads 10 --out results-published/$g/$b.csv < /dev/null || stamp "FAILED: $g $b score"
    rm -f $P/$g/$b.gguf
  done <<< "$L"
done
stamp finished; touch published.done
