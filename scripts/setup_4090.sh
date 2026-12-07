#!/usr/bin/env bash
# One-time setup of this repo on the RTX 4090 server (Linux, CUDA 12.x driver). Safe to re-run: every step is skipped
# when its result already exists.
#
#   ENV_NAME=ditto bash scripts/setup_4090.sh
#
# Steps: conda env from environment.yaml (+ requirements-cuda.txt) -> weights from Hugging Face -> check that the
# shipped TensorRT engines (ditto_trt_Ampere_Plus, TensorRT 8.6.1, Ampere and newer) load; if they don't, build
# engines for this GPU from the ONNX models into checkpoints/ditto_trt_custom (then export DITTO_TRT_DIR=ditto_trt_custom).
set -eu
cd "$(dirname "$0")/.."
ENV_NAME=${ENV_NAME:-ditto}

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda env create -n "$ENV_NAME" -f environment.yaml
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
pip install -q -r requirements-cuda.txt
command -v ffmpeg >/dev/null || echo "WARNING: ffmpeg not on PATH (needed for videos): conda install -c conda-forge ffmpeg"

pip install -q "huggingface_hub[cli]"
mkdir -p checkpoints
for part in ditto_cfg ditto_pytorch ditto_onnx ditto_trt_Ampere_Plus; do
  if [ ! -d "checkpoints/$part" ]; then
    hf download digital-avatar/ditto-talkinghead --local-dir checkpoints --include "$part/**" --include "$part/*"
  fi
done

set +e
python - <<'PY'
import ctypes, glob, os, sys
import tensorrt as trt
plugin = "checkpoints/ditto_onnx/libgrid_sample_3d_plugin.so"  # warp's 3-D grid_sample (bench/ditto_core loads it too)
if os.path.isfile(plugin):
    ctypes.CDLL(plugin, mode=ctypes.RTLD_GLOBAL)
ok, bad = 0, []
logger = trt.Logger(trt.Logger.ERROR)
for f in sorted(glob.glob("checkpoints/ditto_trt_Ampere_Plus/*.engine")):
    with open(f, "rb") as fh, trt.Runtime(logger) as rt:
        (ok := ok + 1) if rt.deserialize_cuda_engine(fh.read()) else bad.append(f)
print(f"TensorRT {trt.__version__}: {ok} shipped engines load, {len(bad)} fail {bad}")
sys.exit(1 if bad or not ok else 0)
PY
status=$?
set -e
if [ $status -ne 0 ]; then
  echo "Shipped engines don't load here; building engines for this GPU (takes a while)..."
  python scripts/cvt_onnx_to_trt.py --onnx_dir checkpoints/ditto_onnx --trt_dir checkpoints/ditto_trt_custom
  echo "Built. Use them with: export DITTO_TRT_DIR=ditto_trt_custom"
fi
echo "Setup done. Next: bash bench/check_4090.sh"
