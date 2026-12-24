# Ditto benchmark + live web UI

Same setup as the LeapTalk benchmark (`leapTalkGit/bench`): a benchmark runner that writes one JSON per config,
a report script for the tables below, and a web page to try streaming / non-streaming generation live.
Developed and tested on the Mac (PyTorch + MPS); the same code runs on the RTX 4090 (CUDA, PyTorch or TensorRT).

## Layout

| File | What it does |
|---|---|
| `bench/ditto_core.py` | `DittoRunner`: drives Ditto's own components (HuBERT → LMDM → stitch → warp → decode → paste-back) stage by stage, with timing. Same interface as LeapTalk's `LeapTalkRunner`. |
| `bench/liveliness.py` | Optional "c3" liveliness: speech-linked blinks, head multipliers (yaw ×2, pitch ×1.2, roll ×6), lip multiplier, lip relax. |
| `bench/devutil.py` | Device pick (`DITTO_DEVICE`, else cuda → mps → cpu), sync, memory / GPU monitor. |
| `bench/bench.py` | The benchmark (modes below). Results: `bench/results/<tag>.json`, videos: `bench/outputs/<tag>/`. |
| `bench/make_report.py` | Markdown tables from all results. |
| `bench/run_all.sh` | Runs a config matrix, one config at a time. |
| `bench/ui_server.py`, `bench/ui/index.html` | Web UI (FastAPI, no build step). |
| `bench/tests/test_parity.py` | Checks `DittoRunner` against Ditto's own threaded pipelines (same frames). |
| `bench/audio/`, `bench/avatars/` | 7 Bangla TTS clips, avatars 1–3. |

## How a chunk works (stream path)

```
audio arrives ──► HuBERT (6480-sample window every 200 ms, 2 frames look-ahead)
              ──► LMDM, 80-frame window, emits 80 - overlap new frames   (overlap 70 → 10 frames = 0.4 s per chunk)
              ──► per frame: stitch → warp (3-D grid_sample) → decode → paste back into the photo
```

The first LMDM window only sets Ditto's reference motion (d0), so frames start after about 2 chunks of audio.
TTFA in the tables includes this wait.

## Modes (`bench/bench.py`)

| Mode | What it measures |
|---|---|
| `stream` | Online path (released online settings: 10 DDIM steps, overlap 70), chunks back to back as fast as possible → RTF, FPS, per-chunk compute, stage breakdown |
| `stream_threaded` | Ditto's own 6-thread `StreamSDK` (stages overlap, `ditto_core.ThreadedTurn`) → RTF, first frame |
| `nonstream` | Offline path (released offline settings: 50 steps, overlap 10, whole-clip smoothing) |
| `realtime` | Stream path with audio arriving at 1× speed (live TTS); fMP4 encode on a CPU thread → TTFA, chunk latency, stalls |
| `realtime_serial` | Same, compute then encode in one thread |
| `realtime_threaded` | Ditto's threaded pipeline fed at 1×, frames grouped into chunks and encoded → the path a deployment would use |

Two streaming engines, both with the liveliness options:
- **threaded** (default in the UI): Ditto's own pipeline, every stage in its own thread. Fastest, and the right one
  for real-time numbers on the 4090. No per-stage timing.
- **stepwise**: `DittoRunner.stream_chunk`, stage by stage in one thread. Slower, but shows where the time goes.

RTF = compute time ÷ audio duration; the voice-bot target is **0.2–0.3**.

## Run

```bash
# Mac (env: docs/MAC_SETUP.md)
python bench/tests/test_parity.py --seconds 3          # -> PARITY OK
python bench/bench.py --tag mac_s10_o70                 # one config, all 7 clips
bench/run_all.sh                                        # the Mac matrix (5 configs)
python bench/make_report.py                             # tables for this file
python bench/ui_server.py                               # http://localhost:8075
```

Options: `--steps` (online DDIM steps), `--overlap` (chunk = 80 − overlap frames), `--ns_steps`, `--size` (max output
side, 1920 = photo size), `--liveliness c3`, `--lip`, `--relax`, `--repeats`, `--max_clips`, `--skip_realtime`.

## Web UI

- **Benchmark tab:** KPI tiles, config table, stage-breakdown bars, per-clip table, stream vs non-stream sample videos.
- **Generate tab:** Stream / Non-stream / Echo (mic) modes; stream engine threaded / stepwise; avatar 1–3 or an uploaded photo (optional face crop);
  bench clip, uploaded audio or mic recording; online steps 5/10/20, offline steps 10/25/50, output size,
  liveliness (c3/c4/c5) toggle, head smoothing (`smo_k_d` 1/3/5/7/9), lip × and lip relax; "feed audio at real-time speed" to simulate live TTS.
- Live playback through MediaSource (fMP4 per chunk); TTFA, first frame on screen, latency p50, RTF, chunk log.
- **Talk page (`/talk`, test voice bot):** push-to-talk (hold the button or Space) → REVE STT → reply → REVE TTS (one
  sentence at a time) → avatar, streamed like the Generate tab; talking while the bot answers stops it (barge-in).
  Reply: any OpenAI-style chat API (`VOICEBOT_LLM=openai`, e.g. Gemini), streamed and cut into sentences so TTS and
  the avatar start on the first one; last 10 messages as history; on an LLM error the bot apologises in Bangla.
  `VOICEBOT_LLM=echo` (default) says back what it heard. Avatar off = TTS audio
  only (useful on the Mac, where Ditto runs ~12× slower than real time). Per-turn timing table (upload, STT, first TTS,
  release → first sound). STT only takes a link to the audio: on the public server set `VOICEBOT_AUDIO_BASE` (the UI
  serves recordings under `/runtime/stt/`, open even with the access code); elsewhere recordings go through
  `VOICEBOT_RELAY` (default: the public 4090 UI). Measured from the Mac: STT 1.2–1.5 s for a 4 s question, TTS
  0.5–0.7 s per sentence, release → first reply audio ready ≈ 2.2 s (no LLM yet).
- Settings: `bench/.env` (copy `bench/.env.example`): `DITTO_UI_SCHEME`, `DITTO_UI_PORT`, `DITTO_UI_DOMAIN`,
  `DITTO_UI_SSL_CERT`, `DITTO_UI_SSL_KEY`, `DITTO_TRT_DIR`, `DITTO_UI_ACCESS_CODE`. Mic needs https, or http on localhost.
- Public link: set `DITTO_UI_ACCESS_CODE` (or `--access_code`); visitors enter it once (30-day cookie, 10 wrong tries
  per 10 min per IP). Start with `--host 0.0.0.0` and https, e.g. `https://<domain>:8075`.

## Results: Mac M5 Pro (PyTorch + MPS)

Reference only (the Mac can't be real time): one config, the released online setting, 7 clips, 1 repeat.
The rest of the Mac matrix was skipped on purpose; quality was judged in the UI.

| Tag | Config | Device | Stream RTF | Stream FPS | Threaded RTF | Non-stream RTF | Peak mem | Load | Warmup |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| mac_s10_o70 | pytorch/mps · 10 steps · chunk 10f (0.40s) · photo | Apple M5 Pro (MPS) | 14.049 | 1.8 | 13.071 | 13.548 | 2.6 GB | 3 s | 109 s |

Real-time feed (audio at 1x). Threaded = Ditto's own pipeline; stepwise = DittoRunner stage by stage.

| Tag | Engine | TTFA frames | TTFA A/V | Chunk latency p50 / p95 | Stalls (total wait) | fMP4 encode |
|---|---|---:|---:|---:|---:|---:|
| mac_s10_o70 | stepwise, pipelined encode | 6.30 s | 6.54 s | 41290 ms / 92794 ms | 92 (547.2 s) | 196 ms |
| mac_s10_o70 | stepwise, serial encode | 6.43 s | 6.62 s | 41692 ms / 96387 ms | 92 (558.9 s) | 181 ms |

Stream compute per chunk with frames (median) and share of total stream time:

| Tag | hubert | lmdm | stitch | warp | decode | putback | Chunk total |
|---|---:|---:|---:|---:|---:|---:|---:|
| mac_s10_o70 | 110 ms (2%) | 477 ms (9%) | 24 ms (0%) | 3551 ms (64%) | 1385 ms (25%) | 30 ms (1%) | 5559 ms |

- **RTF ≈ 13–14** in every mode; first frames after ≈ 6.3 s at a real-time feed.
- **Warp is 64 % of the time**: its 3-D `grid_sample` has no MPS kernel and runs on the CPU. On the 4090 it runs
  in TensorRT (plugin), so the balance there will be very different.
- Fewer LMDM steps barely help on the Mac (5 steps: RTF 13.4 vs 13.8 on the first clip), since LMDM is only ~9 %.

## Results: RTX 4090 (TensorRT, shared server)

Run on 2026-12-13 with `bench/run_all.sh` (7 Bangla clips, 44 s of audio, 2 repeats). The GPU was **shared**: Triton
and other services held ~16 GB and kept running (nothing paused), so these are realistic, not best-case, numbers.

| Tag | Config | Device | Stream RTF | Stream FPS | Threaded RTF | Non-stream RTF | Peak mem | Load | Warmup |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| g4090_pt_s10_o70 | pytorch/cuda · 10 steps · chunk 10f (0.40s) · photo | NVIDIA GeForce RTX 4090 | 2.952 | 8.5 | 2.527 | 2.705 | 4.7 GB | 21 s | 26 s |
| g4090_trt_s10_o60 | trt/cuda · 10 steps · chunk 20f (0.80s) · photo | NVIDIA GeForce RTX 4090 | 0.812 | 30.8 | 0.623 | 0.858 | 2.7 GB | 4 s | 9 s |
| g4090_trt_s10_o70 | trt/cuda · 10 steps · chunk 10f (0.40s) · photo | NVIDIA GeForce RTX 4090 | 0.905 | 27.6 | 0.634 | 1.024 | 2.7 GB | 4 s | 8 s |
| g4090_trt_s10_o70_512 | trt/cuda · 10 steps · chunk 10f (0.40s) · max 512 | NVIDIA GeForce RTX 4090 | 0.860 | 29.1 | 0.623 | 0.855 | 2.7 GB | 4 s | 8 s |
| g4090_trt_s10_o70_c3 | trt/cuda · 10 steps · chunk 10f (0.40s) · photo + c3 | NVIDIA GeForce RTX 4090 | 0.862 | 29.0 | 0.628 | 0.847 | 2.7 GB | 4 s | 8 s |
| g4090_trt_s5_o70 | trt/cuda · 5 steps · chunk 10f (0.40s) · photo | NVIDIA GeForce RTX 4090 | 0.833 | 30.0 | 0.631 | 0.865 | 2.8 GB | 4 s | 8 s |

Real-time feed (audio at 1x). Threaded = Ditto's own pipeline; stepwise = DittoRunner stage by stage.

| Tag | Engine | TTFA frames | TTFA A/V | Chunk latency p50 / p95 | Stalls (total wait) | fMP4 encode |
|---|---|---:|---:|---:|---:|---:|
| g4090_pt_s10_o70 | threaded | 2.72 s | 3.09 s | 7550 ms / 13289 ms | 105 (62.6 s) | 395 ms |
| g4090_pt_s10_o70 | stepwise, pipelined encode | 2.86 s | 3.26 s | 9014 ms / 16551 ms | 92 (95.5 s) | 392 ms |
| g4090_pt_s10_o70 | stepwise, serial encode | 2.60 s | 3.00 s | 10726 ms / 22582 ms | 92 (128.6 s) | 389 ms |
| g4090_trt_s10_o60 | threaded | 2.91 s | 3.29 s | 2488 ms / 2703 ms | 16 (1.0 s) | 396 ms |
| g4090_trt_s10_o60 | stepwise, pipelined encode | 3.07 s | 3.46 s | 2690 ms / 2881 ms | 20 (7.8 s) | 390 ms |
| g4090_trt_s10_o60 | stepwise, serial encode | 3.13 s | 3.50 s | 3322 ms / 4413 ms | 37 (16.9 s) | 390 ms |
| g4090_trt_s10_o70 | threaded | 1.49 s | 1.86 s | 1488 ms / 1640 ms | 17 (0.5 s) | 366 ms |
| g4090_trt_s10_o70 | stepwise, pipelined encode | 1.57 s | 1.93 s | 1855 ms / 3939 ms | 71 (9.6 s) | 345 ms |
| g4090_trt_s10_o70 | stepwise, serial encode | 1.60 s | 1.90 s | 3532 ms / 6893 ms | 92 (34.0 s) | 338 ms |
| g4090_trt_s10_o70_512 | threaded | 1.48 s | 1.83 s | 1451 ms / 1559 ms | 25 (0.9 s) | 349 ms |
| g4090_trt_s10_o70_512 | stepwise, pipelined encode | 1.58 s | 1.92 s | 1729 ms / 2271 ms | 67 (7.3 s) | 337 ms |
| g4090_trt_s10_o70_512 | stepwise, serial encode | 1.57 s | 1.93 s | 3102 ms / 6215 ms | 92 (30.6 s) | 330 ms |
| g4090_trt_s10_o70_c3 | threaded | 1.49 s | 1.86 s | 1481 ms / 1596 ms | 18 (0.7 s) | 371 ms |
| g4090_trt_s10_o70_c3 | stepwise, pipelined encode | 1.57 s | 1.91 s | 1764 ms / 2295 ms | 79 (8.2 s) | 347 ms |
| g4090_trt_s10_o70_c3 | stepwise, serial encode | 1.57 s | 1.92 s | 3508 ms / 6645 ms | 92 (33.8 s) | 343 ms |
| g4090_trt_s5_o70 | threaded | 1.48 s | 1.83 s | 1475 ms / 1573 ms | 22 (0.7 s) | 376 ms |
| g4090_trt_s5_o70 | stepwise, pipelined encode | 1.55 s | 1.89 s | 1715 ms / 2060 ms | 60 (6.2 s) | 347 ms |
| g4090_trt_s5_o70 | stepwise, serial encode | 1.58 s | 1.93 s | 3550 ms / 6351 ms | 92 (32.2 s) | 346 ms |

Stream compute per chunk with frames (median) and share of total stream time:

| Tag | hubert | lmdm | stitch | warp | decode | putback | Chunk total |
|---|---:|---:|---:|---:|---:|---:|---:|
| g4090_pt_s10_o70 | 23 ms (2%) | 553 ms (51%) | 14 ms (1%) | 179 ms (15%) | 268 ms (23%) | 78 ms (7%) | 1096 ms |
| g4090_trt_s10_o60 | 22 ms (3%) | 44 ms (7%) | 28 ms (4%) | 177 ms (27%) | 221 ms (33%) | 155 ms (23%) | 643 ms |
| g4090_trt_s10_o70 | 11 ms (3%) | 43 ms (13%) | 14 ms (4%) | 91 ms (25%) | 108 ms (31%) | 76 ms (21%) | 347 ms |
| g4090_trt_s10_o70_512 | 11 ms (3%) | 43 ms (13%) | 14 ms (4%) | 87 ms (25%) | 108 ms (31%) | 73 ms (22%) | 342 ms |
| g4090_trt_s10_o70_c3 | 11 ms (3%) | 42 ms (13%) | 13 ms (4%) | 86 ms (25%) | 107 ms (31%) | 76 ms (22%) | 343 ms |
| g4090_trt_s5_o70 | 11 ms (4%) | 22 ms (7%) | 14 ms (4%) | 87 ms (27%) | 108 ms (33%) | 78 ms (24%) | 321 ms |

- **Real time with margin, but not at the 0.2–0.3 target.** Threaded RTF (Ditto's own pipeline, the UI default) is
  **0.62–0.63 in every TensorRT config**; PyTorch on the same GPU is 2.5 (not real time: LMDM alone is 553 ms a chunk).
- **The image path is the bottleneck, not the motion model.** Per 0.4 s chunk: decode 108 ms + warp 87 ms run one after
  another on the GPU, putback 76 ms on the CPU. 5 steps halves LMDM (43 → 22 ms) but leaves threaded RTF at 0.63.
  Reaching 0.2–0.3 needs model work (lighter decoder / warp, int8 or fp8 engines, putback on the GPU) or an unshared GPU.
- **Latency:** first audio + video **1.86 s** after the audio starts (frames at 1.49 s); about 0.8 s of that is
  audio buffering (the first LMDM window only sets the reference motion), ~0.35 s the fMP4 encode.
- **Keep 0.4 s chunks:** 0.8 s chunks don't raise throughput but almost double TTFA (3.29 s).
- **512 px output** barely changes anything for the bench avatar (its photo is small already); it matters for large uploads.
- **c3 liveliness is free** (same RTF and latency).
- **Stalls:** threaded chunk latency varies by ~0.15 s (p50 1.49 s, p95 1.64 s), giving 16–25 tiny gaps (0.5–0.9 s in
  total) with no playback buffer. The UI's 0.4 s / Auto buffer hides them. Stepwise has 0.8–0.9 s spikes on the shared
  GPU (p95), hence 60–80 stalls: use the threaded engine for live use.
- GPU memory: 2.7 GB (TensorRT), 4.7 GB (PyTorch).

## RTX 4090: how to run

```bash
# 1. once: Python env, weights, TensorRT engine check / build
ENV_NAME=ditto bash scripts/setup_4090.sh                  # conda (environment.yaml + requirements-cuda.txt)
ENV_TOOL=venv ENV_NAME=ditto bash scripts/setup_4090.sh    # or, without conda: venv in ~/venvs/ditto (requirements-venv.txt)
#    every session: conda activate ditto  |  source ~/venvs/ditto/bin/activate
#    server with several GPUs: export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<index of the 4090>
#    if it had to build engines: export DITTO_TRT_DIR=ditto_trt_custom

# 2. checks (~3 min): GPU + packages, parity for PyTorch and TensorRT, one-clip TensorRT smoke run
bash bench/check_4090.sh

# 3. full matrix (TensorRT: 10 / 5 steps, 0.4 / 0.8 s chunks, max 512, c3 liveliness; PyTorch reference)
mkdir -p logs && nohup bash bench/run_all.sh > logs/run_all.out 2>&1 &   # ~60 min; CONTAINERS="<names>" pauses them (needs docker rights)
python bench/make_report.py > /tmp/report.md     # paste into this file

# 4. UI (https; settings in bench/.env)
python bench/ui_server.py --backend trt
```

Notes:
- `bench/run_all.sh` picks the 4090 matrix automatically when `nvidia-smi` exists; `REPEATS` (default 2), `EXTRA`,
  `CONFIGS` override it. Logs: `logs/bench_<tag>.log`.
- TensorRT runs fp16 (fp32 for HuBERT, LMDM, motion extractor) as shipped; PyTorch on CUDA uses fp16 autocast.
- GPU memory in the results is whole-GPU NVML use minus the use before loading (TensorRT memory is not torch's).
- The warp engine needs the 3-D grid_sample plugin; `ditto_core` loads `checkpoints/ditto_onnx/libgrid_sample_3d_plugin.so`
  (or `DITTO_TRT_PLUGIN`) automatically.
