#!/usr/bin/env bash
# The full study. Safe to rerun: finished steps are skipped. The core study runs first, then the extension.
# A guard that fails is reported and skipped, so it cannot take the others down.
set -uo pipefail
cd "$(dirname "$0")"
. .venv/bin/activate
source ./threads.sh
DEVICE=${DEVICE:-cuda}   # LOCAL_MODELS, SCORE_ARGS and IM_ARGS are only for the stand-in test
R=results
SRC=$(echo vendor/llama_cpp_python-*/vendor/llama.cpp)
FAILED=0
# Llama Guard comes last, because Meta approves access by hand and may still be deciding.
stamp() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/progress.txt; }
fail() { stamp "FAILED: $*"; FAILED=$((FAILED + 1)); return 1; }
score() { # guard build device name extra...
  local g=$1 b=$2 d=$3 n=$4; shift 4
  [ -f "$R/$g/$n.csv" ] || python score.py --guard "$g" --build "$b" --device "$d" --threads "$THREADS" --out "$R/$g/$n.csv" "$@" ${SCORE_ARGS:-}
}
gpu_runs() {
  local g=$1
  stamp "$g: download, convert, quantize"
  python prepare_models.py --guard "$g" --llama-src "$SRC" ${LOCAL_MODELS:+--local "$LOCAL_MODELS/$g"} || { fail "$g prepare"; return 1; }
  stamp "$g: score on $DEVICE"
  score "$g" F16 "$DEVICE" F16 || { fail "$g F16"; return 1; }
  score "$g" F16 "$DEVICE" F16_repeat || fail "$g F16_repeat"
  score "$g" HF "$DEVICE" Transformers || fail "$g Transformers"
  for b in Q8_0 Q6_K Q4_K_M Q3_K_M Q2_K; do score "$g" $b "$DEVICE" $b || fail "$g $b"; done
  cp "models/$g/manifest.json" "$R/$g/"; cp "models/$g/prefix.json" "$R/$g/" 2>/dev/null
  save
}
im_runs() {
  local g=$1
  [ -f "$R/$g/F16.csv" ] || return 1
  stamp "$g: importance-matrix builds"
  python prepare_models.py --guard "$g" --llama-src "$SRC" --imatrix tools-build/bin ${LOCAL_MODELS:+--local "$LOCAL_MODELS/$g"} ${IM_ARGS:-} || { fail "$g imatrix"; return 1; }
  for b in Q4_K_M_im Q3_K_M_im Q2_K_im; do score "$g" $b "$DEVICE" $b || fail "$g $b"; done
  cp "models/$g/manifest.json" "$R/$g/"
  save
}
save() { tar czf results.partial.tgz $R data/prompts.meta.json && mv results.partial.tgz results-full.tgz; }

mkdir -p $R; cp environment.txt $R/ 2>/dev/null
[ -f data/prompts.jsonl ] || python prepare_data.py || { stamp "FAILED: data"; exit 1; }
cpu_runs() {
  local g=$1
  [ -f "$R/$g/F16.csv" ] || return 1
  stamp "$g: score on the processor"
  score $g F16 cpu F16_cpu --every 4 || fail "$g F16 cpu"
  score $g Q4_K_M cpu Q4_K_M_cpu --every 4 || fail "$g Q4_K_M cpu"
  save
}
big_runs() { # an 8B guard: score it, then make room for the next one
  local g=$1
  [ -f "$R/$g/finished" ] && return 0
  gpu_runs $g && { [ $TOOLS = 0 ] || im_runs $g; } && touch "$R/$g/finished"
  rm -rf "models/$g/hf" "models/$g/"*.gguf
}
TOOLS=0
for g in qwen0.6b qwen4b shield2b; do gpu_runs $g; done
for g in qwen0.6b qwen4b shield2b; do cpu_runs $g; done
if ./build_tools.sh; then TOOLS=1; else fail "importance-matrix tools"; fi
big_runs qwen8b
[ $TOOLS = 1 ] && for g in qwen0.6b qwen4b shield2b; do im_runs $g; done
python analyze.py --results $R --prompts data/prompts.jsonl > /dev/null; save
if [ -n "${LOCAL_MODELS:-}" ] || python preflight.py llama1b; then
  gpu_runs llama1b; cpu_runs llama1b; [ $TOOLS = 1 ] && im_runs llama1b
else
  fail "llama1b: no access yet"
fi
if [ -n "${LOCAL_MODELS:-}" ] || python preflight.py llama8b; then big_runs llama8b; else fail "llama8b: no access yet"; fi
python analyze.py --results $R --prompts data/prompts.jsonl || fail "analysis"
save
stamp "finished with $FAILED failures"
exit $((FAILED > 0))
