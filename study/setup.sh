#!/usr/bin/env bash
# Set up the full study. DEVICE=cuda (default, rented Linux GPU), cpu, or metal (Mac).
set -euo pipefail
cd "$(dirname "$0")"
DEVICE=${DEVICE:-cuda}
LCPP=0.3.38   # pins the llama.cpp version as well: the package ships its source
source ./threads.sh

# Keep the image's own PyTorch when it has one: it already matches the machine's CUDA driver.
[ -d .venv ] || python3 -m venv --system-site-packages .venv
. .venv/bin/activate
pip install -q --upgrade pip
python -c "import torch" 2>/dev/null || pip install -q torch
pip install -q -r requirements.txt

mkdir -p vendor
if [ ! -d "vendor/llama_cpp_python-$LCPP" ]; then
  python - "$LCPP" <<'PY'
import hashlib, json, sys, tarfile, urllib.request
v = sys.argv[1]
info = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/llama-cpp-python/{v}/json"))
f = next(u for u in info["urls"] if u["packagetype"] == "sdist")
path, _ = urllib.request.urlretrieve(f["url"], "vendor/src.tar.gz")
assert hashlib.sha256(open(path, "rb").read()).hexdigest() == f["digests"]["sha256"], "download is corrupt"
tarfile.open(path).extractall("vendor", filter="data")
PY
fi

case $DEVICE in
  cuda) command -v nvcc >/dev/null || export PATH=/usr/local/cuda/bin:$PATH
        command -v nvcc >/dev/null || { echo "nvcc not found: pick an image with the CUDA toolkit"; exit 1; }
        export CMAKE_ARGS="-DGGML_CUDA=on" ;;
  metal) export CMAKE_ARGS="-DGGML_METAL=on" ;;
  cpu) export CMAKE_ARGS="" ;;
  *) echo "DEVICE must be cuda, cpu or metal"; exit 1 ;;
esac
echo "Building llama.cpp for $DEVICE with $THREADS threads. This can take several minutes."
CMAKE_BUILD_PARALLEL_LEVEL=$THREADS pip install -q --force-reinstall --no-deps --no-cache-dir "./vendor/llama_cpp_python-$LCPP"
pip install -q diskcache jinja2 typing-extensions
python -c "import llama_cpp; print('llama-cpp-python', llama_cpp.__version__, '| GPU offload:', llama_cpp.llama_supports_gpu_offload())"
if [ "$DEVICE" = cuda ]; then
  python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; print('GPU:', torch.cuda.get_device_name())"
fi
if [ -d tests ]; then python -m pytest -q tests; fi
pip freeze > environment.txt
echo "Setup done. Next: ./run_full.sh"
