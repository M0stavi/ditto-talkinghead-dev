# CLAUDE.md

Ditto (audio-driven talking head) with a benchmark and a live web UI, LeapTalk-style (`../leapTalkGit/bench` is the
model for `bench/`). Goal: decide whether Ditto can drive a Bangla voice bot in real time (target RTF 0.2–0.3).
Developed on a Mac (M5 Pro, PyTorch + MPS, quality testing); speed numbers come from the RTX 4090 (CUDA + TensorRT).
Details: `BENCHMARK.md` (bench, UI, results), `docs/MAC_SETUP.md` (Mac env and the core patches).

## Rules
- Branch `dev`. **Do not commit**: stage changes (`git add`) only. The user commits and pushes.
- **One GPU job at a time.** Never start a benchmark, parity test or UI server while another one is running.
  - Mac: wrap GPU jobs in `python3 /Users/reve/Desktop/officeProjects/videoBot/MoDA/emotion_output/_work/locked_run.py <cmd>`
    (`bench/run_all.sh` does this itself).
  - 4090: the GPU is shared with Triton containers. Check `nvidia-smi` first; `bench/run_all.sh` pauses the containers
    named in `CONTAINERS` and unpauses them on exit. Paused containers still hold their GPU memory.
- Mac: don't set `PYTORCH_MPS_HIGH_WATERMARK_RATIO` (no forcing the MPS memory limit).
- The user prefers to run long jobs by hand: give the command, run it only when asked. Stop UI servers you started.
- Don't animate photos of real public figures; use `bench/avatars/` or photos the user provides.
- Keep the edits in `core/` minimal and behaviour-neutral on CUDA (see the patch table in `docs/MAC_SETUP.md`).
  After touching `core/` or `bench/ditto_core.py`, run the parity test.

## Environment
- Mac: `/opt/homebrew/Caskroom/miniforge/base/envs/ditto/bin/python` (env `ditto`, `requirements-mac.txt`).
  `checkpoints/` = symlinks to `../ditto-talkinghead/checkpoints/{ditto_cfg,ditto_pytorch}` (gitignored).
- 4090: `ENV_NAME=ditto bash scripts/setup_4090.sh` (conda env from `environment.yaml` + `requirements-cuda.txt`,
  weights, TensorRT engine check/build), then `conda activate ditto`. If it built engines:
  `export DITTO_TRT_DIR=ditto_trt_custom`.
  Without conda (our server has none, and no sudo): `ENV_TOOL=venv ENV_NAME=ditto bash scripts/setup_4090.sh`
  → venv `~/venvs/ditto` from `requirements-venv.txt` (same packages via pip; torch cu121 wheels bring CUDA/cuDNN),
  then `source ~/venvs/ditto/bin/activate`. TensorRT 8.6 needs cuDNN 8 while torch/onnxruntime need cuDNN 9: setup puts
  cuDNN 8.9 in `~/venvs/ditto/cudnn8` and adds it to `LD_LIBRARY_PATH` in `bin/activate` (always activate the venv first).
- Our server has an RTX 4090 (GPU 0) and a Tesla T4 (GPU 1), shared with Triton and other services:
  `export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`. Start the UI with `--host 127.0.0.1` and use an SSH tunnel.
- Pins that matter: `mediapipe==0.10.21` needs `numpy==1.26.4` and OpenCV 4.10; TensorRT 8.6.1.
  Keep `requirements-venv.txt` in step with `environment.yaml` when either changes.
- `ffmpeg` must be on PATH (fMP4 chunks for the UI, saved videos).

## Commands
```bash
python bench/tests/test_parity.py --seconds 3 [--backend trt]   # must print PARITY OK
bash bench/check_4090.sh                                          # 4090: GPU/packages, parity pt+trt, 1-clip smoke
python bench/bench.py --tag <tag> --backend pytorch|trt [--steps 10 --overlap 70 --size 1920 --liveliness c3 --max_clips 1]
CONTAINERS="<triton containers>" bash bench/run_all.sh           # config matrix (4090 matrix picked via nvidia-smi)
python bench/make_report.py [tag]                                 # tables to paste into BENCHMARK.md
python bench/ui_server.py [--backend trt] [--port 8075]          # web UI; https settings in bench/.env
```

## Code map
- `bench/ditto_core.py`
  - `DittoRunner`: Ditto's components driven stage by stage with timing (hubert → lmdm → stitch → warp → decode → putback).
    `stream_chunk` = online path, `generate_full` = offline path. Same interface as LeapTalk's `LeapTalkRunner`.
  - `ThreadedTurn`: Ditto's own threaded `StreamSDK` with frames tapped to a queue (fastest; default UI engine).
  - `BACKENDS`: `pytorch` → `ditto_pytorch` + `v0.4_hubert_cfg_pytorch.pkl`; `trt` → `ditto_trt_Ampere_Plus`
    (or `DITTO_TRT_DIR`) + `v0.4_hubert_cfg_trt_online.pkl`.
- `bench/liveliness.py`: optional liveliness (speech-linked blinks, head motion, lip ×, lip relax). Off by default.
  Presets: `c3` (original: many blinks, yaw ×2 / roll ×6), `c4` (~19 blinks/min, depth per photo, head auto-gain in
  degrees with soft limits; looked rigid) and `c5` (UI default: c4 blinks plus a few more half-blinks, head keeps its turns, gain frozen after
  ~4 s, higher targets). `head_amount` (UI slider, `--head_amount`) scales head motion. Measured with
  `bench/tools/motion_quality.py`.
  Head smoothing `smo_k_d` (Ditto's moving average over head pose only, default 3, 1 = off; `--smo_k_d`, UI selector)
  combines with any preset; no measurable speed or latency cost. `smo_k_s` does nothing for photo avatars.
- `bench/devutil.py`: device pick (`DITTO_DEVICE`, else cuda → mps → cpu), sync, memory/NVML monitor (GPU index 0).
- `bench/bench.py`: modes nonstream, stream, stream_threaded, realtime, realtime_serial, realtime_threaded →
  `bench/results/<tag>.json` (committed), videos in `bench/outputs/<tag>/` (gitignored).
- `bench/ui_server.py` + `bench/ui/index.html`: FastAPI UI, Benchmark tab + Generate tab (stream / non-stream / mic echo).
- `bench/voicebot.py` + `bench/ui/talk.html` (`/talk`, `/api/talk` in ui_server): test voice bot, push-to-talk →
  REVE STT (:8071, takes a link only) → reply (`VOICEBOT_LLM`: echo, or an OpenAI-style chat API such as
  Gemini, streamed sentence by sentence) → REVE TTS (:8072, 24 kHz wav link) → ThreadedTurn fed
  as sentences arrive (`talk_source`: silence when TTS is late; at most 3 s queued ahead of rendered frames, because
  Ditto's threads cannot drop queued work on barge-in). API docs: https://sttsapi.revesoft.com:8073/
  Sentences: split at । ? ! new line, "."+space except abbreviations/initials (`split_done`); pieces < 15 chars merged
  into the next; TTS for 2 at once (`VOICEBOT_TTS_PARALLEL`), queued in order; silence trimmed (`trim_silence`).
  `SentenceLog` tracks each sentence (TTS, stream position, frames, sent) → `sentence` events (timeline + log on the
  page) and `runtime/ui/talk_logs/<session>.jsonl`. Typed test input: TalkReq `say` (no STT/LLM) / `ask` (no STT).
  Reply length (top-bar toggle, TalkReq `reply_len`): "short" adds `SHORT_RULE` (one sentence, ≤ 15 words) to the prompt,
  caps tokens (`VOICEBOT_LLM_SHORT_MAX_TOKENS`) and stops the LLM after the first sentence; "normal" = the prompt as is.
  Idle: per-avatar loops in `bench/idle/<avatar stem>.mp4` (gitignored; made by `bench/tools/idle_assets.py` from
  20 s silence renders, c5 head ×1.3, smo_k_d 7, head_smooth 0.7, seam crossfaded). The page plays the loop under the
  reply video while the bot is silent (only at Max 512 without face crop, the settings they were rendered with);
  fades: reply → idle 0.4 s (loop restarts at its first frame), idle → reply 0.3 s.
  Bridged avatars (avatar3 so far; `bench/tools/bridge_assets.py`, then `--install`): the loop starts/ends at R (the photo
  with neutral motion, `render_kp(x_s, x_s)`), `<avatar>_bridges.mp4/.json` hold a 9-frame bridge into R after every 5th
  loop frame. The page plays idle → bridge → reply with plain cuts; the server (TalkReq `bridge`) starts the reply at R
  via `ThreadedTurn(kp_hook=...)` (first 8 frames eased out of R) after `VOICEBOT_BRIDGE_LEAD_S` (0.2 s) of silence.
  Reply end: TalkReq `tail_s` (Settings slider, default 0.4 s) of silence after the last sentence, eased back into R by
  `BridgeHook`, so the last frame is idle frame 0 and the page cuts to idle (0 = the old 0.4 s fade).

## Ditto facts worth knowing
- Online settings: 10 DDIM steps, overlap 70 → a chunk is 80 − 70 = 10 frames = 0.4 s at 25 fps.
  Offline: 50 steps, overlap 10, whole-clip smoothing.
- The first LMDM window only sets the reference motion (d0), so frames start after about 2 chunks of audio (TTFA includes it).
- HuBERT: 6480-sample window every 3200 samples, chunksize (3, 5, 2); `inference.run` prepends 3×640 zero samples.
- TensorRT: steps, overlap and output size are all runtime choices (the DDIM loop is Python; size only affects paste-back).
  The warp's 3-D grid_sample plugin is serialized into the engine; `ditto_core` also preloads
  `checkpoints/ditto_onnx/libgrid_sample_3d_plugin.so` (or `DITTO_TRT_PLUGIN`).
- The TensorRT LMDM noise comes from `np.random`, the PyTorch one from torch; `seed_everything` seeds both.
- Mac: the warp's 3-D `grid_sample` has no MPS kernel and falls back to the CPU (~64 % of the time, RTF ≈ 13–14).
  Mac numbers are reference only.

## Status (2026-12-13)
- Mac: parity OK, baseline `bench/results/mac_s10_o70.json`, UI tested (quality judged there).
- 4090 (shared server, venv): checks and parity OK; full matrix done (`bench/results/g4090_*.json`, BENCHMARK.md).
  TensorRT threaded RTF 0.62–0.63 in every config (image path is the bottleneck), TTFA A/V 1.86 s; PyTorch RTF 2.5.
  UI runs with `--backend trt`; next: public https UI (sttsapi.revesoft.com:8075).
