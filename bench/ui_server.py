"""Ditto benchmark viewer + live demo (adapted from leapTalkGit/bench/ui_server.py).

python bench/ui_server.py                                  # Mac: http://localhost:8075 (mic works on localhost)
python bench/ui_server.py --backend trt --scheme https     # 4090; scheme/port/domain/cert also from bench/.env

bench/.env (gitignored, see bench/.env.example):
  DITTO_UI_SCHEME=https|http   DITTO_UI_PORT=8075   DITTO_UI_DOMAIN=<your domain>
  DITTO_UI_SSL_CERT=<full-chain cert>   DITTO_UI_SSL_KEY=<private key>
  DITTO_UI_ACCESS_CODE=<code>   optional: visitors must enter it once (cookie, 30 days); empty = open
  VOICEBOT_*                   Talk page (mic -> STT -> reply -> TTS -> avatar), see bench/voicebot.py
"""
from __future__ import annotations

import argparse
import asyncio
import bisect
import concurrent.futures
import hashlib
import hmac
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import parse_qs

sys.path.insert(0, str(Path(__file__).resolve().parent))

import devutil  # noqa: E402  (before torch)
import ditto_core  # noqa: E402
import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
from ditto_core import BENCH, DittoRunner  # noqa: E402
from fastapi import FastAPI, File, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from voicebot import STT_MAX_S, VoiceBot  # noqa: E402

RUNTIME = BENCH / "runtime" / "ui"
UPLOADS = RUNTIME / "uploads"
CROPS = RUNTIME / "crops"
UI_IMAGE = ditto_core.DEFAULT_IMAGE
for d in (RUNTIME, UPLOADS, CROPS):
    d.mkdir(parents=True, exist_ok=True)
(BENCH / "outputs").mkdir(exist_ok=True)

app = FastAPI()

GPU = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")
# fMP4 encoding: ~0.3 s of mostly ffmpeg/x264 start-up per 0.4 s chunk, so one worker barely keeps up and the player
# stalls. Several workers encode chunks in parallel; ChunkSender still sends them in order.
ENC = concurrent.futures.ThreadPoolExecutor(max_workers=3, thread_name_prefix="enc")
TAKE = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="take")  # threaded engine output
gpu_lock = asyncio.Lock()
runner: DittoRunner | None = None
bot: VoiceBot | None = None
server_cfg: dict = {}
SIZES = (1920, 512)  # max output side: 1920 = keep the photo size
STEPS = (5, 10, 20)  # online LMDM DDIM steps (released online cfg: 10)
NS_STEPS = (10, 25, 50)  # offline DDIM steps (released offline cfg: 50)
SMO_K_D = (1, 3, 5, 7, 9)  # head-pose smoothing window in frames (released cfg: 3)


# ---- optional access code (DITTO_UI_ACCESS_CODE / --access_code) ----
ACCESS = {"token": "", "secure": False}  # token = sha256 of the code; set in main()
ACCESS_COOKIE = "ditto_access"
_fails: dict[str, list[float]] = {}  # client ip -> recent wrong-code times
LOGIN_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ditto</title><style>body{background:#111318;color:#e6e6e6;font:16px system-ui;display:flex;height:100vh;margin:0;
align-items:center;justify-content:center}form{background:#1a1d24;padding:28px;border-radius:12px;border:1px solid #2a2e37;width:280px}
input{width:100%;box-sizing:border-box;padding:10px;margin:12px 0;border-radius:8px;border:1px solid #333;background:#0f1115;color:#eee}
button{width:100%;padding:10px;border:0;border-radius:8px;background:#5b9cf5;color:#fff;font-weight:600}.e{color:#f77;font-size:14px}</style>
</head><body><form method="post" action="/login"><b>Ditto demo</b><input type="password" name="code" placeholder="Access code" autofocus>
<button>Enter</button>{msg}</form></body></html>"""


def _token(code: str) -> str:
    return hashlib.sha256(f"ditto-ui:{code}".encode()).hexdigest()


class AccessGate:
    """Plain ASGI middleware (not @app.middleware): leaves streaming responses and disconnect detection untouched."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        tok = ACCESS["token"]
        # /runtime/stt/: recordings the STT server downloads (random names, nothing else is listed there)
        if scope["type"] != "http" or not tok or scope["path"] == "/login" or (
                scope["method"] == "GET" and scope["path"].startswith("/runtime/stt/")):
            return await self.app(scope, receive, send)
        req = Request(scope)
        if hmac.compare_digest(req.cookies.get(ACCESS_COOKIE, ""), tok):
            return await self.app(scope, receive, send)
        if scope["method"] == "GET" and scope["path"] in ("/", "/talk"):
            resp = RedirectResponse("/login", status_code=303)
        else:
            resp = JSONResponse({"detail": "access code required"}, status_code=401)
        await resp(scope, receive, send)


app.add_middleware(AccessGate)


@app.get("/login")
def login_page():
    return HTMLResponse(LOGIN_HTML.replace("{msg}", ""))


@app.post("/login")
async def login(request: Request):
    ip = request.client.host if request.client else "?"
    now = time.time()
    recent = [t for t in _fails.get(ip, []) if now - t < 600]
    if len(recent) >= 10:  # 10 wrong codes in 10 min -> wait
        return HTMLResponse(LOGIN_HTML.replace("{msg}", '<div class="e">Too many attempts. Try again in a few minutes.</div>'), 429)
    code = parse_qs((await request.body()).decode("utf-8", "replace")).get("code", [""])[0]
    if ACCESS["token"] and hmac.compare_digest(_token(code), ACCESS["token"]):
        _fails.pop(ip, None)
        r = RedirectResponse("/", status_code=303)
        r.set_cookie(ACCESS_COOKIE, ACCESS["token"], max_age=30 * 86400, httponly=True, samesite="lax",
                     secure=ACCESS["secure"])
        return r
    _fails[ip] = recent + [now]
    log(f"access: wrong code from {ip}")
    await asyncio.sleep(1)
    return HTMLResponse(LOGIN_HTML.replace("{msg}", '<div class="e">Wrong code.</div>'), 401)


def load_env(path: Path) -> None:
    """Minimal KEY=VALUE loader; real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def pick(v, choices, default, name):
    v = int(v or default)
    if v not in choices:
        raise HTTPException(400, f"{name} must be one of {choices}")
    return v


def audio_list():
    f = BENCH / "audios.txt"
    return [str((BENCH / l.strip()).resolve()) for l in f.read_text().splitlines() if l.strip()]


def resolve_audio(audio: str) -> Path:
    if audio.startswith("bench:"):
        return Path(audio_list()[int(audio.split(":", 1)[1])])
    p = UPLOADS / Path(audio).name
    if not p.exists():
        raise HTTPException(404, "audio not found")
    return p


def avatar_list():
    """Avatar file names in natural order (avatar2 before avatar10)."""
    names = [p.name for p in (BENCH / "avatars").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    return sorted(names, key=lambda n: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", n)])


IDLE = BENCH / "idle"  # per-avatar idle loops for the Talk page (bench/tools/idle_assets.py; gitignored)
IDLE_RENDER = {"size": 512, "face_crop": None}  # the settings the clips were rendered with; the page uses them only then


BRIDGE_EASE = 8  # reply frames eased out of R (the photo with neutral motion) when the page bridges idle -> reply


def idle_clips():
    """Avatar file name -> idle loop URL (?v=mtime so a re-made clip is not served from the browser cache)."""
    out = {}
    for a in avatar_list():
        p = IDLE / f"{Path(a).stem}.mp4"
        if p.exists():
            out[a] = f"/idle/{p.name}?v={int(p.stat().st_mtime)}"
    return out


def idle_bridges():
    """Avatar file name -> bridge set (bridge_assets.py --install): idle loop starts/ends at R, and after every
    `every`-th loop frame j a `len`-frame bridge into R starts at frame starts[j] of the bridges video."""
    out = {}
    for a in avatar_list():
        st = Path(a).stem
        j, v = IDLE / f"{st}_bridges.json", IDLE / f"{st}_bridges.mp4"
        if j.exists() and v.exists():
            out[a] = {**json.loads(j.read_text()), "url": f"/idle/{v.name}?v={int(v.stat().st_mtime)}"}
    return out


class BridgeHook:
    """kp_hook for bridged replies: the reply starts exactly at R (x_d = x_s) and eases into its own motion over
    `ease` frames; after set_tail(), the tail frames (silence after the speech) ease back into R, so the last frame
    is R = idle loop frame 0 and the page cuts to idle without a fade."""

    def __init__(self, ease: int):
        self.ease, self.tail_from, self.tail_n = ease, None, 0

    @staticmethod
    def _w(t):
        t = min(1.0, max(0.0, t))
        return t * t * (3 - 2 * t)

    def set_tail(self, speech_samples: int, tail_samples: int, hop: int) -> None:
        """Call before feeding the tail: frames from ceil(speech/hop) to the end are the tail."""
        self.tail_from = -(-speech_samples // hop)
        self.tail_n = -(-(speech_samples + tail_samples) // hop) - self.tail_from

    def __call__(self, i, x_s, x_d):
        if i < self.ease:
            w = self._w(i / self.ease)
            return (1 - w) * x_s + w * x_d
        if self.tail_from is not None and self.tail_n and i >= self.tail_from:
            w = self._w((i - self.tail_from + 1) / self.tail_n)  # last tail frame: exactly R
            return (1 - w) * x_d + w * x_s
        return x_d


def resolve_image(image: str | None) -> Path:
    if not image or image == "default":
        return UI_IMAGE
    if image.startswith("avatar:"):
        p = BENCH / "avatars" / Path(image.split(":", 1)[1]).name
    else:
        p = UPLOADS / Path(image).name
    if not p.exists():
        raise HTTPException(404, "image not found")
    return p


FACE_RATIO = (1.2, 4.0)
_crops: dict = {}


def resolve_face_ratio(ratio) -> float | None:
    if ratio in (None, "", 0, False):
        return None
    ratio = round(float(ratio), 2)
    if not FACE_RATIO[0] <= ratio <= FACE_RATIO[1]:
        raise HTTPException(400, f"face_crop ratio must be in {FACE_RATIO}")
    return ratio


def face_cropped(image_path: Path, ratio: float | None):
    """Image to use, plus crop info for the page. No face -> the full image is used."""
    if ratio is None:
        return image_path, None
    key = (str(image_path), ratio)
    if key not in _crops:
        out = CROPS / f"{image_path.stem}_{ratio:.2f}.png"
        info = ditto_core.crop_to_face(image_path, ratio, out)
        info["ratio"] = ratio
        if info["found"]:
            info["url"] = f"/runtime/crops/{out.name}"
        _crops[key] = (out if info["found"] else image_path, info)
    return _crops[key]


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


async def on_gpu(fn, *a, **kw):
    return await asyncio.get_running_loop().run_in_executor(GPU, lambda: fn(*a, **kw))


class GenOpts(BaseModel):
    audio: str
    image: str | None = None
    size: int = 1920
    steps: int = 10
    ns_steps: int = 50
    face_crop: float | None = None  # face ratio; None = use the image as is
    liveliness: bool = False  # our blinks + head motion (preset below)
    preset: str = "c5"  # c5 (c4 blinks, livelier head that keeps turns) | c4 (calmer blinks per photo, head auto-gain) | c3 (original)
    head_amount: float = 1.0  # head motion scale, 0.5-2
    smo_k_d: int = 3  # head-pose smoothing (frames), works with or without liveliness
    eye_scale: float = 0.5
    lip: float = 1.0
    relax: float = 0.0


def configure(req: GenOpts) -> dict:
    """Apply per-request options to the shared runner (always under gpu_lock)."""
    r = runner
    r.steps = pick(req.steps, STEPS, 10, "steps")
    r.ns_steps = pick(req.ns_steps, NS_STEPS, 50, "ns_steps")
    r.smo_k_d = pick(req.smo_k_d, SMO_K_D, 3, "smo_k_d")
    size = pick(req.size, SIZES, 1920, "size")
    lip, relax = min(2.0, max(0.5, float(req.lip))), min(1.0, max(0.0, float(req.relax)))
    if req.liveliness:
        r.liveliness = {"eyes": True, "head": True, "scale": min(2.0, max(0.1, float(req.eye_scale))), "lip": lip, "relax": relax,
                        "preset": req.preset if req.preset in ("c3", "c4", "c5") else "c5",
                        "head_amount": min(2.0, max(0.5, float(req.head_amount)))}
    elif lip != 1.0 or relax:
        r.liveliness = {"eyes": False, "head": False, "lip": lip, "relax": relax}
    else:
        r.liveliness = None
    return {"size": size, "steps": r.steps, "ns_steps": r.ns_steps, "smo_k_d": r.smo_k_d, "liveliness": r.liveliness}


# ---------------------------------------------------------------- API
@app.get("/")
def index():
    return FileResponse(BENCH / "ui" / "index.html")


@app.get("/talk")
def talk_page():
    return FileResponse(BENCH / "ui" / "talk.html")


@app.get("/api/info")
def info():
    import soundfile as sf
    items = [{"id": f"bench:{i}", "name": Path(p).name, "duration_s": sf.info(p).duration}
             for i, p in enumerate(audio_list())]
    return {"audios": items, "avatars": avatar_list(), "default_avatar": UI_IMAGE.name, "server": server_cfg,
            "idle": idle_clips(), "idle_bridges": idle_bridges(), "idle_render": IDLE_RENDER,
            "voicebot": bot.config() if bot else None}


@app.get("/api/results")
def results():
    # NaN/Infinity (older result files) are not valid JSON for the browser: read them as null
    return JSONResponse([json.loads(f.read_text(), parse_constant=lambda _: None)
                         for f in sorted((BENCH / "results").glob("*.json"))])


@app.get("/media/bench_audio/{i}")
def bench_audio(i: int):
    return FileResponse(audio_list()[i])


@app.get("/media/default_image")
def default_image():
    return FileResponse(UI_IMAGE)


@app.get("/media/avatar/{name}")
def avatar(name: str):
    p = BENCH / "avatars" / Path(name).name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    ext = Path(file.filename or "x").suffix.lower()[:6] or ".bin"
    name = f"{uuid.uuid4().hex}{ext}"
    (UPLOADS / name).write_bytes(await file.read())
    return {"id": name}


@app.post("/api/client_log")
async def client_log(request: Request):
    who = request.client.host if request.client else "?"
    log(f"browser {who}: {(await request.body())[:1000].decode(errors='replace')}")
    return {}


class FaceCropReq(BaseModel):
    image: str | None = None
    ratio: float = 2.0


@app.post("/api/face_crop")
async def face_crop_preview(req: FaceCropReq):
    image_path, ratio = resolve_image(req.image), resolve_face_ratio(req.ratio)
    _, info = await asyncio.get_running_loop().run_in_executor(None, face_cropped, image_path, ratio)
    return info


@app.post("/api/nonstream")
async def nonstream(req: GenOpts):
    audio_path, image_path, ratio = resolve_audio(req.audio), resolve_image(req.image), resolve_face_ratio(req.face_crop)

    def job(opts):
        r = runner
        t0 = time.perf_counter()
        image, face = face_cropped(image_path, ratio)
        audio = r.load_audio(audio_path)
        n_f = math.ceil(len(audio) / r.sr * r.fps)
        turn, prep = r.prepare(image, opts["size"], online=False, n_frames=n_f, live_seed=audio_path.name)
        frames, d = r.generate_full(turn, audio)
        t_enc = time.perf_counter()
        name = f"ns_{uuid.uuid4().hex[:10]}.mp4"
        r.save_mp4(frames, audio, RUNTIME / name)
        enc = time.perf_counter() - t_enc
        dur = len(audio) / r.sr
        return {"url": f"/runtime/{name}", "audio_s": dur, "frames": int(frames.shape[0]), "prepare_s": prep,
                "generate_s": d["total"], "stages": {k: d[k] for k in ditto_core.STAGES}, "encode_s": enc,
                "total_s": time.perf_counter() - t0, "rtf": d["total"] / dur, "fps": frames.shape[0] / d["total"],
                "width": int(frames.shape[2]), "height": int(frames.shape[1]), "face": face, **opts}

    async with gpu_lock:
        opts = configure(req)
        return await on_gpu(job, opts)


_background: set = set()


class Frames:
    """Messages for one streaming response: 1 byte kind (0 = JSON, 1 = video fMP4 chunk, 2 = audio fMP4 bytes),
    4 byte big-endian length, payload. One chunked HTTP(S) response instead of a WebSocket
    (see leapTalkGit/bench/ui_server.py)."""

    def __init__(self):
        self.q: asyncio.Queue = asyncio.Queue()

    def json(self, obj: dict) -> None:
        b = json.dumps(obj).encode()
        self.q.put_nowait(b"\x00" + len(b).to_bytes(4, "big") + b)

    def video(self, b: bytes) -> None:
        self.q.put_nowait(b"\x01" + len(b).to_bytes(4, "big") + b)

    def audio(self, b: bytes) -> None:
        self.q.put_nowait(b"\x02" + len(b).to_bytes(4, "big") + b)


class AudioTrack:
    """One AAC encoder for the whole stream, sent as its own audio-only fragmented MP4 track.

    Encoding each 0.4 s chunk's audio separately (as the video chunks are) clicks at every chunk boundary: AAC works
    in 1024-sample frames that do not line up with the chunks, and every new encode starts from silence. Here the audio
    of each chunk is written to one long-running ffmpeg, so the sound is continuous; the browser plays it from a second
    MediaSource buffer, aligned with the video by timestamps (both start at 0 and advance by frames / fps)."""

    def __init__(self, out: Frames, sr: int):
        loop = asyncio.get_running_loop()
        self.proc = subprocess.Popen(
            # no input probing (it would hold back the start); 20 ms fragments (~1 AAC frame), flushed at once (without
            # -frag_duration the muxer keeps everything until the end)
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-probesize", "32", "-analyzeduration", "0",
             "-fflags", "nobuffer", "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
             "-c:a", "aac", "-b:a", "96k", "-ar", "48000", "-f", "mp4", "-flush_packets", "1", "-frag_duration", "20000",
             "-movflags", "+empty_moov+default_base_moof+frag_keyframe", "pipe:1"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.reader = threading.Thread(target=self._read, args=(loop, out), daemon=True)
        self.reader.start()

    def _read(self, loop, out: Frames) -> None:
        while b := self.proc.stdout.read1(1 << 16):
            loop.call_soon_threadsafe(out.audio, b)

    def write(self, audio16k: np.ndarray) -> None:
        if self.proc.stdin.closed:
            return
        self.proc.stdin.write((np.clip(audio16k, -1, 1) * 32767).astype("<i2").tobytes())
        self.proc.stdin.flush()

    async def close(self) -> None:
        """End of stream: flush the encoder and wait until its last bytes are queued."""
        if not self.proc.stdin.closed:
            self.proc.stdin.close()
        await asyncio.get_running_loop().run_in_executor(None, self.reader.join)
        self.proc.wait()

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()


class ChunkSender:
    """GPU makes the next chunks while CPU threads encode earlier ones (in parallel); sends JSON meta + fMP4 bytes in order.
    Ditto's output lags its input, so some audio slices return no frames (nothing is sent for those)."""

    def __init__(self, out: Frames, r: DittoRunner, t_req: float):
        self.out, self.r, self.t_req = out, r, t_req
        self.t0 = time.perf_counter()  # audio stream start
        self.out_dir = RUNTIME / f"st_{uuid.uuid4().hex[:10]}"
        self.out_dir.mkdir()
        self.compute_s, self.n, self.frames = 0.0, 0, 0
        self.fed: list[tuple[int, float]] = []  # (samples received so far, time) after each slice
        self.encoding: set = set()
        self.q: asyncio.Queue = asyncio.Queue()
        self.audio = AudioTrack(out, r.sr)
        self.on_sent = None  # optional callback(start_frame, n_frames) after a chunk went to the browser (Talk log)
        self.task = asyncio.create_task(self._send())

    def _avail(self, end_sample: int) -> float:
        """When the audio of the given sample had been received."""
        i = bisect.bisect_left([s for s, _ in self.fed], end_sample)
        return self.fed[min(i, len(self.fed) - 1)][1]

    async def add(self, turn, sl: np.ndarray, last: bool) -> None:
        if self.task.done():
            self.task.result()
        r = self.r
        self.mark_fed(len(sl))
        frames, audio, stg = await on_gpu(r.stream_chunk, turn, sl, last)
        self.compute_s += stg["total"]
        if len(frames):
            await self.push(frames, audio, turn.emitted - len(frames), stg)

    def mark_fed(self, n_samples: int) -> None:
        self.fed.append(((self.fed[-1][0] if self.fed else 0) + n_samples, time.perf_counter() - self.t0))

    async def push(self, frames, audio, start: int, stg: dict | None) -> None:
        """Encode one chunk of frames on the CPU thread and queue it for sending."""
        if self.task.done():
            self.task.result()
        r = self.r
        end = start + len(frames)
        self.frames += len(frames)
        path = self.out_dir / f"c{self.n:04d}.mp4"
        n_s = len(frames) * ditto_core.HOP  # exactly the chunk's video length, so audio and video stay aligned
        audio = np.asarray(audio, np.float32)[:n_s]
        self.audio.write(np.pad(audio, (0, n_s - len(audio))))
        fut = asyncio.get_running_loop().run_in_executor(ENC, r.encode_fmp4_chunk, frames, None, path, True)
        self.encoding.add(fut)
        fut.add_done_callback(self.encoding.discard)
        await self.q.put(({"type": "chunk", "index": self.n, "frames": int(len(frames)), "fps": r.fps,
                           "start_frame": int(start), "compute_s": stg["total"] if stg else None, "stages": stg,
                           "available_at_s": self._avail(min(end * ditto_core.HOP, self.fed[-1][0])),
                           "frames_ready_at_s": time.perf_counter() - self.t0}, fut, path))
        self.n += 1

    async def _send(self) -> None:
        while (item := await self.q.get()) is not None:
            meta, fut, path = item
            enc = await asyncio.shield(fut)
            ready = time.perf_counter() - self.t0
            meta.update(encode_s=enc, ready_at_s=ready, latency_s=ready - meta["available_at_s"],
                        since_request_s=time.perf_counter() - self.t_req)
            self.out.json(meta)
            self.out.video(path.read_bytes())
            path.unlink(missing_ok=True)
            if self.on_sent:
                self.on_sent(meta["start_frame"], meta["frames"])

    async def finish(self) -> None:
        await self.q.put(None)
        await self.task
        await self.audio.close()

    def cancel(self) -> None:
        self.audio.kill()
        if self.task.done():
            if not self.task.cancelled():
                self.task.exception()
        else:
            self.task.cancel()
        t = asyncio.get_running_loop().create_task(self._cleanup(list(self.encoding)))
        _background.add(t)
        t.add_done_callback(_background.discard)

    async def _cleanup(self, encoding: list) -> None:
        await asyncio.gather(*encoding, return_exceptions=True)
        shutil.rmtree(self.out_dir, ignore_errors=True)


class StreamReq(GenOpts):
    realtime: bool = True
    engine: str = "threaded"  # "threaded" = Ditto's own 6-thread pipeline (fastest); "stepwise" = per-stage timing


async def run_stream(req: StreamReq, out: Frames, who: str) -> None:
    sender = None
    try:
        audio_path, image_path, ratio = resolve_audio(req.audio), resolve_image(req.image), resolve_face_ratio(req.face_crop)
        r = runner
        async with gpu_lock:
            opts = configure(req)
            t_req = time.perf_counter()
            image, face = await asyncio.get_running_loop().run_in_executor(None, face_cropped, image_path, ratio)
            audio = r.load_audio(audio_path)
            if req.engine not in ("threaded", "stepwise"):
                raise HTTPException(400, "engine must be threaded or stepwise")
            threaded = req.engine == "threaded"
            if threaded:
                turn = await on_gpu(ditto_core.ThreadedTurn, r, image, opts["size"], live_seed=audio_path.name)
                prep = turn.prepare_s
            else:
                turn, prep = await on_gpu(r.prepare, image, opts["size"], live_seed=audio_path.name)
            slices = r.split_slices(audio)
            out.json({"type": "start", "chunks": len(slices), "prepare_s": prep, "chunk_seconds": r.slice_seconds,
                      "fps": r.fps, "audio_s": len(audio) / r.sr, "realtime": req.realtime, "face": face,
                      "engine": req.engine, **opts})
            sender = ChunkSender(out, r, t_req)
            dur = len(audio) / r.sr
            if threaded:
                await stream_threaded(turn, paced(slices, sender, req.realtime), sender)
                wall = time.perf_counter() - sender.t0
                # threaded stages overlap, so only wall time exists; with a real-time feed it includes waiting for audio
                end = {"type": "end", "compute_total_s": wall, "rtf": wall / dur, "fps": sender.frames / wall, "wall_s": wall,
                       "compute_rtf": None if req.realtime else wall / dur}
            else:
                arrived = 0
                for k, sl in enumerate(slices):
                    arrived += len(sl)
                    if req.realtime:  # a slice is "available" once its audio has arrived at 1x speed
                        wait = sender.t0 + arrived / r.sr - time.perf_counter()
                        if wait > 0:
                            await asyncio.sleep(wait)
                    await sender.add(turn, sl, k == len(slices) - 1)
                end = {"type": "end", "compute_total_s": sender.compute_s, "rtf": sender.compute_s / dur,
                       "fps": sender.frames / sender.compute_s, "wall_s": time.perf_counter() - sender.t0,
                       "compute_rtf": sender.compute_s / dur}  # stepwise: summed stage times, no waiting
            end.update(realtime=req.realtime, engine=req.engine, audio_s=dur, wall_rtf=end["wall_s"] / dur,
                       tail_s=end["wall_s"] - dur)  # tail = last frame this long after the last audio arrived
            await sender.finish()
            out.json(end)
            log(f"stream done for {who} ({req.engine}): {sender.n} chunks, {dur:.1f} s audio, RTF {end['rtf']:.2f}")
    except asyncio.CancelledError:
        log(f"stream closed by {who} after {sender.n if sender else 0} chunks")
        raise
    except Exception as e:
        log(f"stream error for {who}: {type(e).__name__}: {e}")
        out.json({"type": "error", "message": f"{type(e).__name__}: {getattr(e, 'detail', None) or e}"})
    finally:
        if sender:
            sender.cancel()


async def paced(slices, sender: ChunkSender, realtime: bool):
    """(slice, last) for a whole clip; with realtime, each slice only once its audio would have arrived at 1x speed."""
    arrived = 0
    for k, sl in enumerate(slices):
        arrived += len(sl)
        if realtime:
            wait = sender.t0 + arrived / sender.r.sr - time.perf_counter()
            if wait > 0:
                await asyncio.sleep(wait)
        yield sl, k == len(slices) - 1


async def stream_threaded(turn, source, sender: ChunkSender) -> None:
    """Feed audio (source: async iterator of (slice, last)) into Ditto's threaded pipeline while taking frames out in
    chunks of slice_frames. With a real-time feed, rtf/compute are wall-clock (the pipeline waits for audio): >= 1."""
    loop = asyncio.get_running_loop()
    r = sender.r

    async def feed():
        async for sl, last in source:
            sender.mark_fed(len(sl))  # before feeding, so any frame finds its audio's arrival time
            await loop.run_in_executor(GPU, turn.feed, sl, last)

    feeder = asyncio.create_task(feed())
    fr, au, start = [], [], 0  # frames collected for the next chunk

    async def flush():
        nonlocal fr, au, start
        if fr:
            await sender.push(np.concatenate(fr), np.concatenate(au), start, None)
            start += sum(len(x) for x in fr)
            fr, au = [], []

    try:
        while True:  # wait in short steps so a failed feeder is noticed; send whole chunks of slice_frames
            need = r.slice_frames - sum(len(x) for x in fr)
            frames, audio, _ = await loop.run_in_executor(TAKE, turn.take, need, 0.5)
            if frames is not None:
                fr.append(frames)
                au.append(audio)
                if len(frames) == need:
                    await flush()
                continue
            if turn.done or (feeder.done() and turn.ended and turn.emitted >= turn.n_frames):
                break
            if feeder.done() and feeder.exception():
                raise feeder.exception()
        await flush()
        await feeder
        await loop.run_in_executor(TAKE, turn.finish)
    except BaseException:
        feeder.cancel()
        await asyncio.shield(loop.run_in_executor(TAKE, turn.abort))
        raise


@app.post("/api/stream")
async def stream(req: StreamReq, request: Request):
    who = request.client.host if request.client else "?"
    log(f"stream request from {who}: {req.model_dump()}")
    out = Frames()
    task = asyncio.create_task(run_stream(req, out, who))
    task.add_done_callback(lambda _: out.q.put_nowait(None))

    async def body():
        try:
            while (item := await out.q.get()) is not None:
                yield item
        finally:
            task.cancel()

    return StreamingResponse(body(), media_type="application/octet-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------- Talk: mic -> STT -> reply -> TTS -> avatar
class TalkReq(GenOpts):
    avatar: bool = True  # False: TTS audio only (the page plays the TTS links), no GPU
    head_amount: float = 1.3  # Talk default (chosen on the page); GenOpts' 1.0 stays for Generate
    history: list[dict] = []  # earlier turns [{"role": "user"|"bot", "text": ...}] (for the LLM, once there is one)
    session: str = ""
    turn: int = 0
    audio: str = ""  # the recording; not needed with say / ask
    reply_len: str = "normal"  # "short": one short sentence from the LLM (top-bar toggle); "normal": as the prompt says
    bridge: bool = False  # the page bridges idle -> R -> reply: start the reply at R (eased) after a lead silence
    tail_s: float = 0.4  # bridged replies: silence after the speech, eased back into R (page cuts to idle); 0 = fade
    say: str = ""  # typed test input: speak this text as the reply (no STT, no LLM)
    ask: str = ""  # typed test input: send this text to the LLM as if it was heard (no STT)


class SentenceLog:
    """One record per reply sentence, from LLM text to the last video frame sent. Every change goes to the page as a
    {"type": "sentence"} event carrying the full record; at the end the records go to runtime/talk_logs/<session>.jsonl
    (and one console line per sentence). All t_* are seconds since the request arrived."""
    ORDER = ("queued", "tts", "ready", "feeding", "rendering", "done")

    def __init__(self, out, since, req, who: str):
        self.out, self.since, self.req, self.who = out, since, req, who
        self.recs: list[dict] = []
        self.spans: list[tuple[int, int, int]] = []  # (index, first frame, end frame) once its audio has a stream place
        self.written = False

    def add(self, text: str, merged: int) -> int:
        self.recs.append({"index": len(self.recs), "status": "queued", "text": text, "merged": merged,
                          "t_text": self.since()})
        self.emit(len(self.recs) - 1)
        return len(self.recs) - 1

    def set(self, i: int, status: str | None = None, **kw) -> None:
        rec = self.recs[i]
        rec.update(kw)
        if status and rec["status"] not in ("cancelled", "error"):
            if status not in self.ORDER or self.ORDER.index(status) > self.ORDER.index(rec["status"]):
                rec["status"] = status
        self.emit(i)

    def emit(self, i: int) -> None:
        self.out.json({"type": "sentence", **self.recs[i], "since_request_s": self.since()})

    def placed(self, i: int, start: int, end: int, gap: int, sr: int, hop: int) -> None:
        """Its audio occupies samples [start, end) of the avatar's stream, after `gap` samples of fill silence."""
        f0, f1 = start // hop, -(-end // hop)
        self.spans.append((i, f0, f1))
        self.set(i, "feeding", feed_start_s=start / sr, feed_end_s=end / sr, gap_before_s=gap / sr,
                 frame_start=f0, frame_end=f1, t_fed_first=self.since())

    def fed_through(self, sample: int, hop: int) -> None:
        for i, f0, f1 in self.spans:
            if f1 * hop <= sample and self.recs[i].get("t_fed_last") is None:
                self.set(i, t_fed_last=self.since())

    def sent(self, start: int, n: int) -> None:
        end = start + n
        for i, f0, f1 in self.spans:
            rec = self.recs[i]
            if rec.get("t_first_sent") is None and start < f1 and end > f0:
                self.set(i, "rendering", t_first_sent=self.since())
            if rec.get("t_last_sent") is None and end >= f1:
                self.set(i, "done", t_last_sent=self.since())
                self.console(rec)

    def console(self, rec: dict) -> None:
        f = lambda k, d=2: "—" if rec.get(k) is None else f"{rec[k]:.{d}f}"  # noqa: E731
        log(f"[turn {self.req.turn}] S{rec['index'] + 1} {rec['status']:<9} tts {f('tts_s')}s audio {f('audio_s')}s | "
            f"stream {f('feed_start_s')}–{f('feed_end_s')}s frames {rec.get('frame_start', '—')}–{rec.get('frame_end', '—')} | "
            f"gap {f('gap_before_s')}s | sent {f('t_first_sent')}–{f('t_last_sent')}s | {rec['text'][:40]!r}")

    def finish(self, status: str, **turn) -> str | None:
        """Close open records (cancelled on barge-in / error) and append the turn to the JSONL log."""
        if self.written:
            return None
        self.written = True
        for rec in self.recs:
            if rec["status"] != "done":
                rec["status"] = status if status in ("cancelled", "error") else rec["status"]
                if status in ("cancelled", "error"):
                    self.console(rec)
        d = RUNTIME / "talk_logs"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{re.sub(r'[^A-Za-z0-9_-]', '', self.req.session)[:40] or 'nosession'}.jsonl"
        with path.open("a") as fh:
            fh.write(json.dumps({"kind": "turn", "turn": self.req.turn, "who": self.who, "status": status,
                                 "time": time.strftime("%Y-%m-%d %H:%M:%S"), "sentences": len(self.recs), **turn},
                                ensure_ascii=False) + "\n")
            for rec in self.recs:
                fh.write(json.dumps({"kind": "sentence", "turn": self.req.turn, **rec}, ensure_ascii=False) + "\n")
        return str(path)


async def talk_source(q: asyncio.Queue, sender: ChunkSender, turn, lead: float = 0.8, queued_max: float = 3.0,
                      slog: "SentenceLog | None" = None, lead_silence: float = 0.0, tail_s: float = 0.0,
                      hook: "BridgeHook | None" = None):
    """(slice, last) from TTS sentences as they arrive: q holds (index, audio) in reply order, None = no more.
    - When the next sentence is late and the audio fed so far is less than `lead` s ahead of the clock, feed silence,
      so the avatar pauses instead of the video stalling.
    - Feed at most `queued_max` s of audio beyond the frames Ditto has made: its threads cannot drop queued work, so on
      a barge-in everything already fed is still rendered before the next turn can start.
    - slog: where each sentence lands in the stream (samples) and the silence fed before it.
    - lead_silence: seconds of silence before the first sentence (the mouth opens with the first word, not before).
    - tail_s + hook: seconds of silence after the last sentence; hook.set_tail() makes those frames ease into R."""
    r = sender.r
    n, fed, done = r.slice_samples, 0, False
    buf = np.zeros(int(lead_silence * r.sr), np.float32)
    gap = 0  # fill silence since the last sentence
    while True:
        while fed / r.sr - turn.produced / r.fps > queued_max:
            await asyncio.sleep(0.02)
        while not done and len(buf) < n:
            ahead = sender.t0 + fed / r.sr - time.perf_counter()
            if fed and q.empty() and ahead < lead:
                gap += n - len(buf)
                buf = np.concatenate([buf, np.zeros(n - len(buf), np.float32)])
                break
            try:
                item = await asyncio.wait_for(q.get(), timeout=max(0.05, ahead - lead) if fed else None)
            except asyncio.TimeoutError:
                continue
            if item is None:
                done = True
                if tail_s > 0 and hook:
                    tail = int(tail_s * r.sr)
                    hook.set_tail(fed + len(buf), tail, ditto_core.HOP)
                    buf = np.concatenate([buf, np.zeros(tail, np.float32)])
            else:
                i, x = item
                x = np.asarray(x, np.float32)
                if slog:
                    slog.placed(i, fed + len(buf), fed + len(buf) + len(x), gap, r.sr, ditto_core.HOP)
                gap = 0
                buf = np.concatenate([buf, x])
        if done and len(buf) <= n:
            if slog:
                slog.fed_through(fed + len(buf), ditto_core.HOP)
            yield buf, True
            return
        sl, buf = buf[:n], buf[n:]
        fed += len(sl)
        if slog:
            slog.fed_through(fed, ditto_core.HOP)
        yield sl, False


async def run_talk(req: TalkReq, out: Frames, who: str) -> None:
    import soundfile as sf
    sender = producer = slog = None
    status, summary = "error", {}
    try:
        if bot is None:
            raise HTTPException(503, "Talk is off on this server (see its start-up log; e.g. pip install httpx)")
        typed = bool(req.say or req.ask)
        image_path, ratio = resolve_image(req.image), resolve_face_ratio(req.face_crop)
        wav, rec_s = None, None
        if not typed:
            wav = resolve_audio(req.audio)
            rec_s = sf.info(str(wav)).duration
            if rec_s > STT_MAX_S:
                raise HTTPException(400, f"recording is {rec_s:.1f} s; the STT takes at most {STT_MAX_S:.0f} s")
        t_req = time.perf_counter()
        since = lambda: time.perf_counter() - t_req  # noqa: E731
        if typed:
            heard = {"text": req.ask or "", "typed": "say" if req.say else "ask", "link_s": None, "stt_s": None}
        else:
            heard = await bot.stt(wav, req.session, req.turn)
        out.json({"type": "heard", "recording_s": rec_s, "since_request_s": since(), **heard})
        slog = SentenceLog(out, since, req, who)
        q: asyncio.Queue = asyncio.Queue()  # (index, audio) in reply order, None = end
        info: dict = {}
        sem = asyncio.Semaphore(bot.tts_parallel)

        async def tts_job(i: int, text: str):
            async with sem:
                slog.set(i, "tts", t_tts_start=since())
                try:
                    t = await bot.tts(text)
                except Exception as e:  # noqa: BLE001  one failed sentence is skipped, the rest still plays
                    slog.set(i, "error", error=f"{type(e).__name__}: {e}", t_tts_done=since())
                    log(f"talk TTS error for {who}, sentence {i + 1}: {type(e).__name__}: {e}")
                    return None
            slog.set(i, "ready", t_tts_done=since(), url=t["url"], tts_s=t["tts_s"], get_s=t["get_s"],
                     audio_s=t["audio_s"], raw_s=t["raw_s"], trim_lead_s=t["trim_lead_s"], trim_tail_s=t["trim_tail_s"])
            out.json({"type": "tts", "index": i, "text": text, "url": t["url"], "tts_s": t["tts_s"], "get_s": t["get_s"],
                      "audio_s": t["audio_s"], "since_request_s": since()})
            return t

        async def produce():
            """LLM sentences as they come; TTS for up to bot.tts_parallel of them at once; audio queued in order."""
            jobs: asyncio.Queue = asyncio.Queue()

            async def read_llm():
                try:
                    async for text in bot.reply_sentences(heard["text"], req.history, info, say=req.say,
                                                          short=req.reply_len == "short"):
                        i = slog.add(text, info.get("merged", 0))
                        out.json({"type": "reply_part", "index": i, "text": text, "llm_first_s": info.get("first_s"),
                                  "since_request_s": since()})
                        jobs.put_nowait((i, asyncio.create_task(tts_job(i, text))))
                finally:
                    jobs.put_nowait(None)

            reader = asyncio.create_task(read_llm())
            pending = []
            try:
                while (job := await jobs.get()) is not None:
                    i, task = job
                    pending.append(task)
                    t = await task
                    if t is not None:
                        await q.put((i, t["audio"]))
                await reader
            finally:
                reader.cancel()
                for task in pending:
                    task.cancel()
                q.put_nowait(None)
                texts = [r["text"] for r in slog.recs]
                out.json({"type": "reply", "text": " ".join(texts), "sentences": len(texts), "llm_first_s": info.get("first_s"),
                          "llm_model": info.get("model"), "llm_error": info.get("error"), "since_request_s": since()})
                if info.get("error"):
                    log(f"talk LLM error for {who}: {info['error']}")

        summary = {"heard": heard["text"], "typed": heard.get("typed"), "stt_s": heard.get("stt_s"),
                   "llm_first_s": None, "avatar": req.avatar, "tts_parallel": bot.tts_parallel}
        producer = asyncio.create_task(produce())
        if not req.avatar:
            await producer
            for rec in slog.recs:
                if rec["status"] == "ready":
                    slog.set(rec["index"], "done", audio_only=True)
            status = "done"
            summary.update(llm_first_s=info.get("first_s"), llm_model=info.get("model"))
            out.json({"type": "end", "avatar": False, "since_request_s": since()})
            log(f"talk for {who}: heard {heard['text']!r}, {len(slog.recs)} sentences, audio only")
            return
        r = runner
        async with gpu_lock:
            opts = configure(req)
            image, face = await asyncio.get_running_loop().run_in_executor(None, face_cropped, image_path, ratio)
            bridge = bool(req.bridge and face is None and opts["size"] == IDLE_RENDER["size"]
                          and Path(image).name in idle_bridges())
            hook = BridgeHook(BRIDGE_EASE) if bridge else None
            turn = await on_gpu(ditto_core.ThreadedTurn, r, image, opts["size"], live_seed=req.session or req.audio or "typed",
                                kp_hook=hook)
            lead_silence = bot.bridge_lead if bridge else 0.0
            tail_s = min(1.0, max(0.0, float(req.tail_s))) if bridge else 0.0
            out.json({"type": "start", "prepare_s": turn.prepare_s, "chunk_seconds": r.slice_seconds, "fps": r.fps,
                      "face": face, "bridge": bridge, "lead_silence_s": lead_silence, "tail_s": tail_s,
                      "since_request_s": since(), **opts})
            sender = ChunkSender(out, r, t_req)
            sender.on_sent = slog.sent
            await stream_threaded(turn, talk_source(q, sender, turn, slog=slog, lead_silence=lead_silence,
                                                    tail_s=tail_s, hook=hook), sender)
            wall = time.perf_counter() - sender.t0
            await sender.finish()
            if producer.done() and producer.exception():
                raise producer.exception()
            dur = turn.n_in / r.sr
            status = "done"
            summary.update(llm_first_s=info.get("first_s"), llm_model=info.get("model"), audio_s=dur, wall_s=wall,
                           frames=sender.frames, start_s=sender.t0 - t_req)
            out.json({"type": "end", "avatar": True, "audio_s": dur, "wall_s": wall, "frames": sender.frames,
                      "wall_rtf": wall / dur if dur else None, "since_request_s": since()})
            log(f"talk for {who}: heard {heard['text']!r}, {len(slog.recs)} sentences, {dur:.1f} s reply, wall {wall:.1f} s")
    except asyncio.CancelledError:  # the page stopped the reply (barge-in) or went away
        status = "cancelled"
        log(f"talk stopped by {who} after {sender.n if sender else 0} chunks")
        raise
    except Exception as e:
        log(f"talk error for {who}: {type(e).__name__}: {e}")
        out.json({"type": "error", "message": f"{type(e).__name__}: {getattr(e, 'detail', None) or e}"})
    finally:
        if producer and not producer.done():
            producer.cancel()
        if sender:
            sender.cancel()
        if slog:
            path = slog.finish(status, **summary)
            if path and status != "cancelled":
                out.json({"type": "turn_log", "path": path})


@app.post("/api/talk")
async def talk(req: TalkReq, request: Request):
    who = request.client.host if request.client else "?"
    log(f"talk request from {who}: turn {req.turn}, avatar {req.avatar}")
    out = Frames()
    task = asyncio.create_task(run_talk(req, out, who))
    task.add_done_callback(lambda _: out.q.put_nowait(None))

    async def body():
        try:
            while (item := await out.q.get()) is not None:
                yield item
        finally:
            task.cancel()

    return StreamingResponse(body(), media_type="application/octet-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


app.mount("/outputs", StaticFiles(directory=BENCH / "outputs"), name="outputs")
app.mount("/runtime", StaticFiles(directory=RUNTIME), name="runtime")
IDLE.mkdir(exist_ok=True)
app.mount("/idle", StaticFiles(directory=IDLE), name="idle")


def main():
    global runner, server_cfg, bot
    load_env(BENCH / ".env")
    env = os.environ.get
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(env("DITTO_UI_PORT", "8075")))
    ap.add_argument("--scheme", choices=["http", "https"], default=env("DITTO_UI_SCHEME") or None,
                    help="default: https if DITTO_UI_SSL_CERT/KEY are set, else http")
    ap.add_argument("--backend", default="pytorch", choices=list(ditto_core.BACKENDS))
    ap.add_argument("--device", default=None)
    ap.add_argument("--overlap", type=int, default=70, help="chunk = 80 - overlap frames (fixed per server)")
    ap.add_argument("--no_warmup", action="store_true")
    ap.add_argument("--access_code", default=env("DITTO_UI_ACCESS_CODE", ""),
                    help="visitors must enter this once (default: DITTO_UI_ACCESS_CODE; empty = no code)")
    args = ap.parse_args()
    cert, key = env("DITTO_UI_SSL_CERT", ""), env("DITTO_UI_SSL_KEY", "")
    scheme = args.scheme or ("https" if cert and key else "http")
    if scheme == "https" and not (cert and key and Path(cert).is_file() and Path(key).is_file()):
        sys.exit("https needs readable DITTO_UI_SSL_CERT and DITTO_UI_SSL_KEY (bench/.env); or use --scheme http")

    ACCESS["token"] = _token(args.access_code) if args.access_code else ""
    ACCESS["secure"] = scheme == "https"
    if not args.access_code and args.host not in ("127.0.0.1", "localhost"):
        print("WARNING: no access code and the UI listens on all interfaces: anyone who can reach it can use the GPU",
              flush=True)

    runner = DittoRunner(backend=args.backend, device=args.device, overlap=args.overlap)
    try:
        bot = VoiceBot(RUNTIME, sr=runner.sr)
    except Exception as e:  # e.g. httpx not installed: everything but the Talk page still works
        print(f"WARNING: Talk page off: {type(e).__name__}: {e}", flush=True)
    t = time.perf_counter()
    if not args.no_warmup:  # first MPS/cuDNN calls are slow; warm every path once
        warm = runner.load_audio(ditto_core.ROOT / "example/audio.wav")[: runner.sr * 2]
        turn, _ = runner.prepare(UI_IMAGE)
        sl = runner.split_slices(warm)
        for k, s in enumerate(sl):
            f, a, _ = runner.stream_chunk(turn, s, last=k == len(sl) - 1)
            if len(f):
                runner.encode_fmp4_chunk(f, a, RUNTIME / "warm.mp4")
        runner.ns_steps = 10
        runner.generate_full(runner.prepare(UI_IMAGE, online=False)[0], warm[: runner.sr])
        runner.ns_steps = 50
        print(f"warmup done at {time.perf_counter() - t:.0f}s", flush=True)
    server_cfg = {"backend": args.backend, "device": runner.device, "gpu": devutil.device_name(runner.device),
                  "steps_choices": list(STEPS), "ns_steps_choices": list(NS_STEPS), "sizes": list(SIZES),
                  "chunk_frames": runner.slice_frames, "chunk_seconds": runner.slice_seconds, "fps": runner.fps,
                  "load_s": runner.load_seconds, "warmup_s": time.perf_counter() - t}
    print(f"ready: {server_cfg}", flush=True)
    host = env("DITTO_UI_DOMAIN") or ("localhost" if scheme == "http" else "<host>")
    print(f"URL: {scheme}://{host}:{args.port}/" + ("  (access code on)" if args.access_code else ""), flush=True)
    ssl = {"ssl_certfile": cert, "ssl_keyfile": key} if scheme == "https" else {}
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", timeout_keep_alive=330, **ssl)


if __name__ == "__main__":
    main()
