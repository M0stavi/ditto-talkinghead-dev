#!/usr/bin/env bash
# One-time setup of this repo on the RTX 4090 server (Linux, CUDA 12.x driver). Safe to re-run: every step is skipped
# when its result already exists.
#
#   ENV_NAME=ditto bash scripts/setup_4090.sh                  # conda env (needs conda)
#   ENV_TOOL=venv ENV_NAME=ditto bash scripts/setup_4090.sh    # plain Python 3.10 venv in ~/venvs/ditto (no conda, no sudo)
#
# Steps: Python env -> weights from Hugging Face -> check that the shipped TensorRT engines (ditto_trt_Ampere_Plus,
# TensorRT 8.6.1, Ampere and newer) load; if they don't, build engines for this GPU from the ONNX models into
# checkpoints/ditto_trt_custom (then export DITTO_TRT_DIR=ditto_trt_custom).
#   conda: environment.yaml + requirements-cuda.txt
#   venv:  requirements-venv.txt (same packages from pip) + requirements-cuda.txt; VENV_DIR overrides the location.
#          Also installs cuDNN 8.9 for TensorRT 8.6 into $VENV_DIR/cudnn8 (torch keeps its cuDNN 9) and adds it to
#          LD_LIBRARY_PATH in bin/activate. Activate later with: source ~/venvs/ditto/bin/activate
set -eu
cd "$(dirname "$0")/.."
ENV_NAME=${ENV_NAME:-ditto}
ENV_TOOL=${ENV_TOOL:-conda}

case "$ENV_TOOL" in
  conda)
    if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
      conda env create -n "$ENV_NAME" -f environment.yaml
    fi
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$ENV_NAME"
    ;;
  venv)
    VENV_DIR=${VENV_DIR:-$HOME/venvs/$ENV_NAME}
    PY=${PYTHON:-python3.10}
    command -v "$PY" >/dev/null || PY=python3
    "$PY" -c 'import sys; assert sys.version_info[:2] == (3, 10), f"need Python 3.10, got {sys.version.split()[0]}"'
    [ -x "$VENV_DIR/bin/python" ] || "$PY" -m venv "$VENV_DIR"
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
    pip install -q --upgrade pip wheel setuptools
    pip install -q -r requirements-venv.txt
    # TensorRT's `tensorrt` wrapper: its install step calls `python -m pip`, which build isolation hides, so build it
    # in the venv itself. Its nested installs of tensorrt_libs/bindings are no-ops (already installed above).
    pip install -q --no-build-isolation tensorrt==8.6.1
    # TensorRT 8.6's libnvinfer_plugin.so.8 is linked against cuDNN 8 (libcudnn.so.8), but torch 2.5.1 and
    # onnxruntime-gpu 1.20 need cuDNN 9 under the same pip name. So cuDNN 8.9 goes into its own folder (different
    # .so names, no clash) and onto LD_LIBRARY_PATH, together with torch's cuBLAS 12 (also needed by the plugin lib).
    CUDNN8_DIR="$VENV_DIR/cudnn8"
    if [ ! -e "$CUDNN8_DIR/nvidia/cudnn/lib/libcudnn.so.8" ]; then
      pip install -q --no-deps --target "$CUDNN8_DIR" nvidia-cudnn-cu12==8.9.7.29
    fi
    SITE=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    TRT_LD="$CUDNN8_DIR/nvidia/cudnn/lib:$SITE/nvidia/cublas/lib"
    if ! grep -q "ditto: cuDNN 8 for TensorRT" "$VENV_DIR/bin/activate"; then
      {
        echo ""
        echo "# ditto: cuDNN 8 for TensorRT 8.6 (added by scripts/setup_4090.sh)"
        echo "export LD_LIBRARY_PATH=\"$TRT_LD\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}\""
      } >> "$VENV_DIR/bin/activate"
    fi
    export LD_LIBRARY_PATH="$TRT_LD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    ;;
  *) echo "ENV_TOOL must be conda or venv (got: $ENV_TOOL)" >&2; exit 2 ;;
esac
pip install -q -r requirements-cuda.txt
command -v ffmpeg >/dev/null || echo "WARNING: ffmpeg not on PATH (needed for videos): conda install -c conda-forge ffmpeg, or apt install ffmpeg"
python -c "import torch, tensorrt; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| TensorRT', tensorrt.__version__)"

pip install -q "huggingface_hub[cli]"
mkdir -p checkpoints
for part in ditto_cfg ditto_pytorch ditto_onnx ditto_trt_Ampere_Plus; do
  if [ ! -d "checkpoints/$part" ]; then
    hf download digital-avatar/ditto-talkinghead --local-dir checkpoints --include "$part/**" --include "$part/*"
  fi
done

set +e
python - <<'PY'
# Exit 0: all shipped engines load. 3: some failed only because the GPU ran out of memory (the engines are fine,
# nothing to build). 1: some failed for another reason (TensorRT/GPU mismatch) -> build engines for this GPU.
import ctypes, glob, os, sys
import tensorrt as trt
from cuda import cudart
plugin = "checkpoints/ditto_onnx/libgrid_sample_3d_plugin.so"  # warp's 3-D grid_sample (bench/ditto_core loads it too)
if os.path.isfile(plugin):
    ctypes.CDLL(plugin, mode=ctypes.RTLD_GLOBAL)


class Logger(trt.ILogger):  # keeps the error messages, to tell "out of memory" from "incompatible"
    def __init__(self):
        trt.ILogger.__init__(self)
        self.msgs = []

    def log(self, severity, msg):
        if severity in (trt.ILogger.Severity.INTERNAL_ERROR, trt.ILogger.Severity.ERROR):
            self.msgs.append(msg)
            print(f"[TRT] {msg}", file=sys.stderr)


err, free, total = cudart.cudaMemGetInfo()
if err == cudart.cudaError_t.cudaSuccess:
    print(f"GPU memory free: {free / 2**30:.1f} of {total / 2**30:.1f} GiB "
          f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')})")
logger = Logger()
ok, oom, bad = 0, [], []
for f in sorted(glob.glob("checkpoints/ditto_trt_Ampere_Plus/*.engine")):
    logger.msgs.clear()
    with open(f, "rb") as fh, trt.Runtime(logger) as rt:
        engine = rt.deserialize_cuda_engine(fh.read())
        if engine is not None:
            ok += 1
            del engine
        elif any("out of memory" in m.lower() or "outofmemory" in m.lower() for m in logger.msgs):
            oom.append(os.path.basename(f))
        else:
            bad.append(os.path.basename(f))
print(f"TensorRT {trt.__version__}: {ok} shipped engines load, {len(oom)} out of GPU memory {oom}, "
      f"{len(bad)} incompatible {bad}")
sys.exit(1 if bad or not (ok or oom) else 3 if oom else 0)
PY
status=$?
set -e
if [ $status -eq 3 ]; then
  echo "The shipped engines are fine, but the GPU ran out of memory while loading them, so nothing is built."
  echo "Free GPU memory (see nvidia-smi; on a multi-GPU server select the 4090 with CUDA_VISIBLE_DEVICES), then re-run"
  echo "this script, or go straight to: bash bench/check_4090.sh"
  exit 3
elif [ $status -ne 0 ]; then
  echo "Shipped engines don't load here; building engines for this GPU (takes a while)..."
  python scripts/cvt_onnx_to_trt.py --onnx_dir checkpoints/ditto_onnx --trt_dir checkpoints/ditto_trt_custom
  echo "Built. Use them with: export DITTO_TRT_DIR=ditto_trt_custom"
fi
echo "Setup done. Next: bash bench/check_4090.sh"
