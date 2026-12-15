# Next steps: lowering Ditto's RTF on the 4090 server

Status on 2026-12-13 (full results in `BENCHMARK.md`, `bench/results/g4090_*.json`):

- TensorRT **threaded RTF 0.62–0.63** in every config (the engine the live UI uses).
- Stepwise "Stream RTF" 0.81–0.91.
- Real-time first audio + video 1.86 s.
- 2.7 GB of GPU memory.
- PyTorch on the same GPU: RTF 2.5.

The target is 0.2–0.3. The GPU is shared with Triton and other services (about 16 GB used, about half the GPU busy).

Note: the Benchmark tab's first column, "Stream RTF", is the **stepwise** engine. The live UI uses the **threaded** engine; see the "Threaded RTF" column.

## Where the time goes

One 0.4 s chunk = 10 frames, TensorRT, 10 steps:

| Stage | Time per chunk | Runs on |
|---|---:|---|
| decode | 108 ms | GPU, one frame at a time |
| warp | 87 ms | GPU, one frame at a time |
| putback | 76 ms | CPU (OpenCV warpAffine + Cython blend into the full photo) |
| lmdm (10 steps) | 43 ms | GPU |
| stitch + hubert | 25 ms | GPU |
| **total** | **~350 ms** | |

- Decode, warp and putback are about 80 % of the time.
- Steps, chunk size, output size and liveliness don't touch them, so changing those settings barely moved RTF:
  - 5 steps: 0.631
  - 0.8 s chunks: 0.623
  - 512 px: 0.623
  - c3 liveliness: 0.628
- **The decoder, warp and stitch TensorRT engines are built with a fixed batch of 1.** I checked the binding shapes in `checkpoints/ditto_trt_Ampere_Plus`:
  - decoder `(1, 256, 64, 64) → (1, 3, 512, 512)`
  - warp `(1, 32, 16, 64, 64)`
  - stitch `(1, 21, 3)`

  So every chunk makes 10 small engine calls per stage, and the GPU idles between them.

## Suggestions, best first

| # | Change | Expected gain (estimate) | Effort |
|---|---|---|---|
| 1 | **Rebuild decoder and warp engines for a batch of 10** and run all frames of a chunk in one call | biggest win: decode + warp ~195 → ~80–110 ms per chunk | medium |
| 2 | **Putback on the GPU** (torch `grid_sample` + blend), or skip it and send only the 512×512 face crop | putback 76 → ~5 ms (0 if skipped) | small |
| 3 | **Run on an unshared GPU** (pause Triton and the other services, or use a dedicated GPU) | unknown, maybe 10–30 % | needs admins (we have no Docker rights) |
| 4 | **5 steps instead of 10** | lmdm 43 → 22 ms; small effect in threaded mode | a setting (already supported) |
| 5 | **TensorRT 10.x and/or INT8 / FP8 engines** for decoder and warp | maybe 1.3–2× on those stages | large; quality risk, new environment |

If 1 and 2 work as expected:

- a chunk drops from ~350 ms to roughly **150–180 ms**
- stepwise RTF ≈ 0.4–0.45
- threaded RTF ≈ 0.3, at or near the target

These are estimates; each step must be measured.

### 1. Batched decoder and warp engines
- Re-export or rebuild `decoder` and `warp_network` from `checkpoints/ditto_onnx` with a dynamic or fixed batch of 10:
  - `scripts/cvt_onnx_to_trt.py`
  - an optimization profile with min 1, opt 10, max 20
- If the ONNX files have a fixed batch of 1, re-export them from the PyTorch models with a dynamic batch axis first.
- Code:
  - **Stepwise (`DittoRunner.stream_chunk`):** stack the chunk's frames and make one warp call and one decode call.
  - **Threaded pipeline:** do the same per chunk in the warp/decode worker.
  - The appearance feature `f_s` is the same for every frame. Repeat it along the batch axis, or broadcast it if the engine allows.
- Stitch could be batched too; it's small (14 ms) and optional.

### 2. Putback on the GPU
- Today `PutBack` (`core/atomic_components/putback.py`) does, on the CPU, for every frame at full photo size:
  - a `cv2.warpAffine` of the mask
  - a `cv2.warpAffine` of the rendered face
  - a Cython blend
- On the GPU:
  - keep the photo and mask on the GPU
  - warp the 512×512 render with `F.grid_sample` (built from `M_c2o`)
  - blend, and copy back only the final uint8 frame
  - batch it over the chunk's frames
- Alternative for the bot: show only the face crop, with no putback at all. This only works if the product can use a cropped view.

### 3. Unshared GPU
- Re-run `bench/run_all.sh` with the Triton containers paused (`CONTAINERS="<names>"`, needs Docker rights), or on another 4090. This shows how much of RTF 0.63 comes from sharing.

### 4. Fewer steps
- 5 steps is supported (`--steps 5`, UI setting). Check lip-sync quality (SyncNet) before making it the default.

### 5. TensorRT 10 / lower precision
- Only after 1 and 2. It needs a new environment (TensorRT 10 + cuDNN 9), engine rebuilds, the grid_sample plugin rebuilt, and quality checks.

## How to check each step
1. Parity test: `python bench/tests/test_parity.py --seconds 3 --backend trt` must print `PARITY OK`. Or, for intended numeric changes such as GPU putback, a small mean pixel difference.
2. One benchmark setup, about 8 min, with the UI stopped:
   `python bench/bench.py --tag g4090_trt_s10_o70_<change> --backend trt`
3. Compare with `g4090_trt_s10_o70` in the Benchmark tab:
   - threaded RTF
   - stage times
   - TTFA
   - stalls
4. Watch a saved video (`bench/outputs/<tag>/`) for quality.
