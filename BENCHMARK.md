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
  liveliness (c3) toggle, lip × and lip relax; "feed audio at real-time speed" to simulate live TTS.
- Live playback through MediaSource (fMP4 per chunk); TTFA, first frame on screen, latency p50, RTF, chunk log.
- Settings: `bench/.env` (copy `bench/.env.example`): `DITTO_UI_SCHEME`, `DITTO_UI_PORT`, `DITTO_UI_DOMAIN`,
  `DITTO_UI_SSL_CERT`, `DITTO_UI_SSL_KEY`. Mic needs https, or http on localhost.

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

## RTX 4090 (to run)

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
CONTAINERS="<triton containers to pause>" bash bench/run_all.sh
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
