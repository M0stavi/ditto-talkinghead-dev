# Warp + decode improvement: TensorRT fast path (RTX 4090)

Step 2 of `plan_batched_engines.md`. Code: `bench/trt_fast.py`, wired in `bench/ditto_core.py` (on by default for
`--backend trt`, `DITTO_TRT_FAST=0` turns it off). Same engines (`checkpoints/ditto_trt_Ampere_Plus`), no rebuild,
nothing changed in `core/`.

## What changed
- Each engine (warp, decoder) gets its own execution context with GPU memory allocated once, instead of
  `TRTWrapper.setup()` freeing and re-allocating every buffer on every frame.
- The avatar's face features (`f_s`, 8.4 MB) go to the GPU once per avatar instead of every frame; only the two
  keypoint arrays go up per frame.
- Warp's output goes straight into the decoder on the GPU (no GPU → CPU → GPU round trip).
- The decoder's transpose / clip / ×255 runs on the GPU; only the final image comes back to the CPU (pinned memory).

## Results
Benchmark `g4090_trt_s10_o70` (before) vs `g4090_trt_s10_o70_fast` (fast path): 10 steps, overlap 70 (0.4 s chunks),
7 clips, 44 s of audio, shared GPU. Result files: `bench/results/g4090_trt_s10_o70{,_fast}.json`.

| | before | fast path | change |
|---|---|---|---|
| Threaded RTF (UI engine) | 0.634 | 0.427 | −33% |
| Stepwise RTF | 0.905 | 0.629 | −31% |
| Non-stream RTF | 1.024 | 0.617 | −40% |
| Warp per 0.4 s chunk | 91 ms | 47 ms | −49% |
| Decode per 0.4 s chunk | 108 ms | 76 ms | −30% |
| Putback per chunk (CPU) | 76 ms | 52 ms | −32% |
| Chunk time p50 / p95 (stepwise) | 347 / 933 ms | 244 / 607 ms | |
| RT threaded TTFA (first audio+video) | 1.86 s | 1.77 s | |
| RT threaded chunk latency p50 / p95 | 1.49 / 1.64 s | 1.35 / 1.43 s | |
| RT threaded stalls (no buffer) | 17 (0.52 s) | 19 (0.53 s) | same |
| RT stepwise stalls | 71 (9.6 s) | 24 (3.3 s) | |
| GPU memory (peak reserved) | 2.72 GB | 3.12 GB | +0.4 GB |

## Checks
- **Measured first:** `bench/tools/trt_microbench.py` (results in `bench/results/microbench/g4090.json`) showed 30% overhead in warp + decode: 16.4 → 11.5 ms per frame.
- **Identical output:** `bench/tests/test_trt_fast.py` printed TRT FAST OK; all 90/90 frames were identical to the old path. Warp went 9.25 → 4.74 ms and decode 11.38 → 7.58 ms per frame.
- **No new differences:** `bench/tests/test_parity.py --backend trt` gives PARITY OK with the fast path on and off. Both show the same small difference from upstream: stream 0.0776, non-stream 0.0406. That difference was already there before the fast path.

## Notes
- **Putback:** it runs on the CPU and wasn't changed, but it also got faster. A likely reason is that the CPU no longer waits on synchronous copies and per-frame memory setup.
- **TTFA:** it barely moved, because most of it is the first two audio chunks Ditto waits for, not compute.
- **Memory:** the +0.4 GB is the two extra TensorRT contexts plus warp outputs queued on the GPU in the threaded pipeline.
- **Next:** decode is now the largest stage, so the next step is batched engines (plan steps 4–6). The target RTF is 0.2–0.3.
