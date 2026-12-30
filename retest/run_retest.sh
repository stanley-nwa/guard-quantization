#!/usr/bin/env bash
# Retest on new prompts and new guards. Safe to rerun: finished files are skipped. A guard that fails is reported and skipped.
set -uo pipefail
cd "$(dirname "$0")"
F=/workspace/full
. $F/.venv/bin/activate
T=${THREADS:-10}; R=results; SRC=$(echo $F/vendor/llama_cpp_python-*/vendor/llama.cpp); BIN=$F/tools-build/bin
mkdir -p $R models data; ln -sfn $F/data/calibration.jsonl data/calibration.jsonl
stamp() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/progress.txt; }
score() { # guard build name extra...
  local g=$1 b=$2 n=$3; shift 3
  [ -f "$R/$g/$n.csv" ] || python score.py --guard "$g" --build "$b" --threads "$T" --out "$R/$g/$n.csv" "$@" || stamp "FAILED: $g $n"
}
all() { local g=$1; for b in F16 Q2_K Q4_K_M Q3_K_M Q2_K_im Q4_K_M_im Q3_K_M_im; do score $g $b $b; done; cp -L models/$g/manifest.json models/$g/prefix.json $R/$g/; touch $R/$g/finished; }
if [ "${1:-}" != nowait ]; then while [ ! -f $F/rebuilds.done ]; do sleep 20; done; fi
for g in qwen0.6b qwen4b llama1b shield2b; do
  [ -f $R/$g/finished ] && continue
  stamp "$g: new prompts"; python prepare_models.py --guard $g --llama-src $SRC --tokens-only $F/models/$g --prompts data/retest-old-guards.jsonl && all $g || stamp "FAILED: $g"
done
fresh() { # guard prompts revision
  local g=$1
  [ -f $R/$g/finished ] && return
  stamp "$g: download, convert, quantize"
  python prepare_models.py --guard $g --llama-src "$SRC" --imatrix $BIN --prompts $2 ${3:+--revision $3} || { stamp "FAILED: $g prepare"; return; }
  stamp "$g: score"
  score $g F16 F16
  [ -n "${3:-}" ] || score $g HF Transformers --every 8
  all $g
  rm -rf models/$g/hf models/$g/*.gguf
}
for g in granite2b poly0.5b granite8b poly7b; do fresh $g data/retest-new-guards.jsonl; done
fresh qwen8b data/retest-old-guards.jsonl 4505cb1a6f1864f21f8b27f7daf1b9a1aab6edbb
fresh llama8b data/retest-old-guards.jsonl 7327bd9f6efbbe6101dc6cc4736302b3cbb6e425
stamp finished
touch retest.done
