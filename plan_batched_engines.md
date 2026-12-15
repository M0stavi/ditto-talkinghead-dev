# Plan: batched decoder and warp TensorRT engines (and removing per-frame overhead)

Goal: cut **decode + warp** from about 195 ms per 0.4 s chunk (10 frames) to about 80–110 ms. Together with GPU putback
(`next_step_ditto_server.md`, item 2), that should bring threaded RTF from 0.63 to about 0.3. All gains here are
estimates until Phase 0 measures them.

## What I found in the code and on the server (2026-12-14)

1. **Engines are fixed at batch 1.** Checked on the server:
   - `checkpoints/ditto_trt_Ampere_Plus/decoder_fp16.engine`: `feature (1,256,64,64) → output (1,3,512,512)`
   - `warp_network_fp16.engine`: `feature_3d (1,32,16,64,64)`, `kp_source/kp_driving (1,21,3)` → `out (1,256,64,64)`
   - `stitch_network_fp16.engine`: `(1,21,3)`
   - one optimization profile each
2. **The ONNX files are fixed at batch 1 too** (`checkpoints/ditto_onnx/decoder.onnx`, `warp_network_ori.onnx`,
   `stitch_network.onnx`). So we can't just rebuild the engines with a batch profile: the ONNX needs a dynamic batch axis
   first.
3. **`warp_network.onnx` uses a custom op `GridSample3D`** (the TensorRT plugin `libgrid_sample_3d_plugin.so`).
   - `warp_network_ori.onnx` is the same network with the standard op.
   - There's no export script in the repo, so Ditto made the plugin version by editing the ONNX graph after export.
4. **The TensorRT wrapper adds a lot of work on every call** (`core/utils/tensorrt_utils.py`, `TRTWrapper`).
   - `setup()` runs before every `infer()`. It **frees and re-allocates every GPU buffer each time** (`cudaFree` +
     `cudaMalloc`, and both stall the GPU).
   - `infer()` copies all inputs to the GPU and all outputs back to the CPU with **synchronous, pageable** `cudaMemcpy`.
   - Per frame that means:
     - `feature_3d`, 8.4 MB, copied to the GPU every frame although it's the **same for every frame** of a photo avatar
     - the warp output, 4.2 MB, copied to the CPU and straight back to the GPU for the decoder
     - the decoder output, 3.1 MB, copied to the CPU
   - That's about 20 MB of copies plus 6 malloc/free pairs per frame, before any batching.
5. **Where frames are rendered:**
   - stepwise: `bench/ditto_core.py` `DittoRunner._render`, a per-frame loop of stitch → warp → decode → putback
   - threaded: Ditto's `stream_pipeline_online.py`, one thread per stage, frames passed one by one through queues
   - LMDM emits a whole chunk (10 frames) at once, so the frames to batch are already available together.

So the plan has two parts: first remove the per-call overhead (no engine rebuild), then batch.

## Phase 0: measure (≈ half a day, no change to the pipeline)

New script `bench/tools/trt_microbench.py`, run on the server with the UI stopped:
- For the shipped decoder and warp engines, time each call split into:
  - `setup()` (malloc/free)
  - copy to the GPU
  - `execute_async_v3`
  - copy back
- Time the same calls with buffers allocated once and inputs kept on the GPU.
- This gives the real share of overhead vs. compute. It decides how much Phase 1 alone gains, and whether batching is
  still worth the rebuild.

## Phase 1: remove per-call overhead (batch 1, no rebuild) (≈ 1 day)

A new fast path in `bench/` (`bench/trt_fast.py`). Edits to `core/` stay minimal, per the CLAUDE.md rule.
- **`TRTRunner`:** loads the same `.engine` files, with:
  - GPU buffers allocated once per shape (torch CUDA tensors, addresses passed via `set_tensor_address`)
  - one CUDA stream
  - pinned CPU buffers for the one copy we still need
- **`WarpDecode`:** a fused warp → decode step.
  - `f_s` (8.4 MB) goes to the GPU **once per avatar** (in `prepare` / `ThreadedTurn.__init__`).
  - The warp output stays on the GPU and is fed straight to the decoder.
  - Only the 512×512 render (or, with GPU putback later, the final frame) comes back to the CPU.
- **Wiring:**
  - Stepwise: `DittoRunner._render` uses `WarpDecode` when the backend is `trt`.
  - Threaded: a `ThreadedTurn` subclass overrides `_warp_f3d_worker` to run warp + decode and feed the putback queue.
    The decode thread then just passes the end marker through.
- **Fallback:** the PyTorch backend and the Mac are unchanged.

## Phase 2: batched engines (≈ 1–2 days)

1. **Tools in the venv:** `pip install onnx onnx-graphsurgeon`. Add them to `requirements-venv.txt` and
   `requirements-cuda.txt`.
2. **Quick try first:** make the batch axis dynamic in the existing ONNX inputs and outputs, then check with
   onnxruntime at batch 4. Do it for `decoder.onnx` and `warp_network_ori.onnx`.
   - If reshapes inside the graph have a hard-coded 1, this fails.
   - In that case, go to step 3.
3. **Re-export from PyTorch** (`bench/tools/export_batched_onnx.py`):
   - Load `checkpoints/ditto_pytorch/models/{decoder,warp_network}.pth` with Ditto's own modules
     (`core/models/modules/spade_generator.py`, `warping_network.py`).
   - Run `torch.onnx.export` with `dynamic_axes={0: "batch"}` on every input and output.
   - Check the result against the shipped batch-1 ONNX on the same input. The difference should be about 0.
4. **Plugin version of the warp:** diff `warp_network_ori.onnx` against `warp_network.onnx` (node op type, domain,
   attributes, any input reshapes), then apply the same change to the batched export with onnx-graphsurgeon, giving
   `warp_network.onnx` with `GridSample3D`.
5. **Build** with `scripts/cvt_onnx_to_trt.py`, extended with:
   - a batch optimization profile: min 1, opt 10, max 20 (20 covers 0.8 s chunks)
   - a workspace limit (about 4 GB, since the GPU is shared; the earlier OOM came from the build itself)
   - optionally no `Ampere_Plus` compatibility flag, so the build is native for the 4090 (sm_89, slightly faster)
   - Output goes to `checkpoints/ditto_trt_batched/`: only `decoder_fp16` + `warp_network_fp16` (and `stitch` if
     batched); the other engines are symlinked from `ditto_trt_Ampere_Plus`. Select it with
     `DITTO_TRT_DIR=ditto_trt_batched`.
6. **Plugin check:** run the batched warp engine at batch 10 and compare it per frame with the batch-1 engine. If
   `libgrid_sample_3d_plugin.so` doesn't handle batch > 1 correctly, see the risks below.

## Phase 3: batched calls in the pipeline (≈ 1 day)

- **Stepwise (`DittoRunner._render`):**
  1. stitch per frame (cheap) or batched
  2. stack the chunk's `x_s` / `x_d`
  3. **one** warp call and **one** decode call for all 10 frames (`f_s` broadcast from the per-avatar GPU copy)
  4. putback per frame for now (it moves to the GPU in the separate putback task)
- **Threaded:** in the warp worker, block for the first frame, then take whatever else is already queued without
  waiting, up to the maximum batch.
  - Because LMDM hands over 10 frames at once, calls are batches of 10 with **no added wait**.
  - Trickling frames still go through at batch 1.
- **Batch detection:** read the engine's profile at load time. Batch-1 engines use the Phase 1 path, so the shipped
  engines keep working.
- **Memory:** a batch of 10 needs about 84 MB for `f_s` plus the warp activations. Measure the peak in Phase 4; it must
  fit next to the other services (about 8 GB free).

## Phase 4: check (≈ half a day)

1. **Numbers:**
   - New `bench/tests/test_batched_engines.py`: batched vs. batch-1 output per frame for warp and decode (fp16
     tolerance; mean absolute pixel difference about 1 or less).
   - `python bench/tests/test_parity.py --seconds 3 --backend trt` must still print `PARITY OK`. If the fused path
     shifts fp16 rounding, adjust the tolerance and write down why.
2. **Speed:**
   - Run `python bench/bench.py --tag g4090_trt_s10_o70_fast --backend trt` after Phase 1, and `..._b10` after
     Phase 3, with the UI stopped.
   - Compare against `g4090_trt_s10_o70`:
     - decode + warp ms per chunk
     - threaded RTF
     - stepwise RTF
     - TTFA
     - stalls
     - GPU memory
3. **Quality:**
   - Watch `bench/outputs/<tag>/` next to the old videos.
   - Optionally score SyncNet; it should be unchanged.
4. **UI:** real-time stream with the Auto buffer; check the stall count and the buffer needed.
5. **Write-up:** results into `BENCHMARK.md`, status into `CLAUDE.md`, all staged.

## Risks and fallbacks

| Risk | What we'd do |
|---|---|
| ONNX has hard-coded batch 1 | re-export from PyTorch (Phase 2 step 3) |
| `GridSample3D` plugin wrong or slow at batch > 1 | loop the plugin's 3-D sample per frame inside a batched engine; or keep warp at batch 1 and batch only the decoder (still a gain); or TensorRT 10, whose ONNX `GridSample` handles 5-D natively (new environment) |
| Engine build runs out of memory on the shared GPU | workspace limit, or build when the GPU is quieter |
| fp16 differences after fusing or batching | compare against fp32 PyTorch; keep `GridSample` at fp32 as the current build script does |
| Batching adds latency in threaded mode | greedy batching never waits for missing frames |
| Phase 0 shows overhead is most of the time | stop after Phase 1 if that already reaches the target, and skip the rebuild |

## Order and estimated effort

| Phase | What | Effort | Needs the GPU (UI stopped) |
|---|---|---|---|
| 0 | measure overhead vs. compute | ½ day | yes, a few minutes |
| 1 | buffers once, `f_s` on GPU, warp → decode on GPU | 1 day | parity + 1 bench run (~10 min) |
| 2 | dynamic-batch ONNX + engine build | 1–2 days | engine build (~15–30 min) |
| 3 | batched calls in stepwise and threaded paths | 1 day | — |
| 4 | tests, bench, quality, docs | ½ day | parity + 1 bench run |

Everything is staged only (no commits). Long GPU runs are given as commands for you to start, as usual.
