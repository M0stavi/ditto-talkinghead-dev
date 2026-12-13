# Ditto on the Mac (PyTorch + MPS)

Ditto ships the same model as TensorRT engines, ONNX and PyTorch weights; the loader picks the backend by file
extension (`core/utils/load_model.py`). On the Mac we use the **PyTorch** weights on the Apple GPU (MPS). Same weights
and quality as TensorRT, much slower: good for testing the code, the UI and quality, not for real-time numbers.

## 1. Environment

```bash
conda create -n ditto python=3.10 -y && conda activate ditto
pip install -r requirements-mac.txt
```

Pin `mediapipe==0.10.21` with `numpy==1.26.4` and OpenCV 4.10: a plain `pip install mediapipe` pulls numpy 2 and
OpenCV 5, which break torch 2.3. `ffmpeg` must be on PATH (`brew install ffmpeg`).

## 2. Weights (PyTorch + configs only)

```bash
hf download digital-avatar/ditto-talkinghead --local-dir checkpoints \
   --include "ditto_cfg/*" --include "ditto_pytorch/**"
```

(`checkpoints/` is gitignored; on our Mac it is a pair of symlinks to `../ditto-talkinghead/checkpoints`.)

## 3. Mac patches in this branch (`dev`)

| File | Change |
|---|---|
| `core/atomic_components/cfg.py` | The cfg pickles hard-code `"device": "cuda"`. `parse_cfg` now picks `DITTO_DEVICE`, else cuda → mps → cpu, and rewrites the cfg. |
| `core/models/lmdm.py` | The LMDM module makes its noise on its own `device` (default `cuda`); it now gets the real device. |
| `core/models/{appearance_extractor,motion_extractor,warp_network,decoder}.py` | fp16 autocast only on CUDA; MPS/CPU run fp32 (torch 2.3 can't autocast on MPS). |
| `core/atomic_components/motion_stitch.py` | New eye mode `delta_eye_open_n="seq"`: `delta_eye_arr` is a per-frame eye sequence (used by the liveliness option). |
| `core/aux_models/mediapipe_landmark478.py` | `np.atan2` → `np.arctan2` (same function; `atan2` exists only in numpy ≥ 2, and mediapipe needs numpy 1.26). Only the TensorRT cfg uses this code path (blaze_face + face_mesh engines); the PyTorch cfg uses the mediapipe task file. |
| `bench/devutil.py` | Sets `PYTORCH_ENABLE_MPS_FALLBACK=1`: the warp's 3-D `grid_sample` has no MPS kernel and runs on the CPU. |

On CUDA none of these change behaviour.

## 4. Check

```bash
python bench/tests/test_parity.py --seconds 3       # DittoRunner vs Ditto's own pipelines -> PARITY OK
python inference.py --data_root checkpoints/ditto_pytorch \
  --cfg_pkl checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl \
  --audio_path bench/audio/male_4a84e0cc.wav --source_path bench/avatars/avatar3.jpeg --output_path /tmp/t.mp4
```

Then see [../BENCHMARK.md](../BENCHMARK.md) for the benchmark and the web UI.
