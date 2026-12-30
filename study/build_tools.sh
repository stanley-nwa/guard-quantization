#!/usr/bin/env bash
# Build llama-imatrix and llama-quantize from the same source as the Python package.
set -euo pipefail
cd "$(dirname "$0")"
source ./threads.sh
SRC=$(echo vendor/llama_cpp_python-*/vendor/llama.cpp)
CUDA=ON; [ "${DEVICE:-cuda}" = cuda ] || CUDA=OFF
[ -x tools-build/bin/llama-imatrix ] && [ -x tools-build/bin/llama-quantize ] && exit 0
export PATH=$PATH:/usr/local/cuda/bin
cmake -S "$SRC" -B tools-build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=$CUDA -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF > tools-build.log 2>&1
cmake --build tools-build -j "$THREADS" --target llama-imatrix llama-quantize >> tools-build.log 2>&1
ls tools-build/bin
