"""Voice-bot services for the Talk page: STT and TTS (REVE Voicebot API) and the reply step (LLM; for now a stand-in).

API docs: https://sttsapi.revesoft.com:8073/  (STT on :8071, TTS on :8072; no key for provider=reve)
- STT only takes a link to the audio (its server downloads it), so each recording needs a public URL:
  VOICEBOT_AUDIO_BASE=https://<this UI's public host:port>  the UI serves the file itself under /runtime/stt/
                                                           (use this on the server, where the UI is public)
  otherwise VOICEBOT_RELAY=https://<a public Ditto UI>      upload to that UI's /api/upload and use its link
                                                           (default: the 4090 UI; for testing on the Mac)
- TTS returns a link to a 24 kHz wav (kept ~24 h); Ditto needs 16 kHz, so it is resampled here.
- Limits: audio up to 25 s per STT call, text up to 2000 characters per TTS call (we send one sentence at a time).

Settings (bench/.env or the environment): VOICEBOT_STT_URL, VOICEBOT_TTS_URL, VOICEBOT_AUDIO_BASE, VOICEBOT_RELAY,
VOICEBOT_LLM (only "echo" so far: repeats what was heard; a real LLM comes once its provider and key are known).
"""
from __future__ import annotations

import io
import os
import re
import shutil
import time
import uuid
from pathlib import Path

import numpy as np

STT_MAX_S = 25.0
TTS_MAX_CHARS = 2000


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


class VoiceBot:
    def __init__(self, runtime_dir: Path, sr: int = 16000):
        import httpx  # imported here so the UI still starts without it (the Talk page then says what is missing)
        self.stt_url = env("VOICEBOT_STT_URL", "https://sttsapi.revesoft.com:8071/transcribe")
        self.tts_url = env("VOICEBOT_TTS_URL", "https://sttsapi.revesoft.com:8072/tts/audio-url")
        self.audio_base = env("VOICEBOT_AUDIO_BASE").rstrip("/")
        self.relay = "" if self.audio_base else env("VOICEBOT_RELAY", "https://sttsapi.revesoft.com:8075").rstrip("/")
        self.llm = env("VOICEBOT_LLM", "echo")
        if self.llm != "echo":
            raise ValueError(f"VOICEBOT_LLM={self.llm!r}: only 'echo' is supported so far")
        self.stt_dir = runtime_dir / "stt"  # served at /runtime/stt/ (public without the access code: see AccessGate)
        self.stt_dir.mkdir(parents=True, exist_ok=True)
        self.sr = sr
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))

    def config(self) -> dict:
        return {"stt": self.stt_url, "tts": self.tts_url, "llm": self.llm,
                "audio_link": f"{self.audio_base}/runtime/stt/" if self.audio_base else f"relay {self.relay}"}

    # ---------------------------------------------------------------- STT
    async def audio_link(self, wav: Path) -> str:
        """A public URL for the recording, so the STT server can download it."""
        if self.audio_base:
            name = f"{uuid.uuid4().hex}.wav"
            shutil.copyfile(wav, self.stt_dir / name)
            return f"{self.audio_base}/runtime/stt/{name}"
        r = await self.http.post(f"{self.relay}/api/upload", files={"file": ("talk.wav", wav.read_bytes(), "audio/wav")})
        r.raise_for_status()
        return f"{self.relay}/runtime/uploads/{r.json()['id']}"

    async def stt(self, wav: Path, session: str = "", turn: int = 0) -> dict:
        """{"text", "link_s" (making the link), "stt_s"}."""
        t0 = time.perf_counter()
        link = await self.audio_link(wav)
        t1 = time.perf_counter()
        r = await self.http.post(self.stt_url, json={"fileurl": link, "provider": "reve", "model": "bangla",
                                                     "session_id": session or None, "question_id": turn or None})
        if r.status_code != 200:
            raise RuntimeError(f"STT {r.status_code}: {r.text[:300]}")
        return {"text": (r.json().get("text") or "").strip(), "link_s": t1 - t0, "stt_s": time.perf_counter() - t1}

    # ---------------------------------------------------------------- reply (LLM stand-in)
    def reply(self, text: str, history: list[dict]) -> str:
        """The bot's answer. echo: says back what it heard, in two sentences (so sentence-by-sentence TTS is exercised)."""
        if not text:
            return "দুঃখিত, আমি শুনতে পাইনি। আবার বলুন।"
        return f"আপনি বলেছেন: {text}। আর কিছু জানতে চাইলে বলুন।"

    # ---------------------------------------------------------------- TTS
    async def tts(self, text: str) -> dict:
        """{"audio" (float32 at self.sr), "url" (the service's wav link), "tts_s", "get_s", "audio_s"}."""
        import soundfile as sf
        from scipy.signal import resample_poly
        t0 = time.perf_counter()
        r = await self.http.post(self.tts_url, data={"text": text[:TTS_MAX_CHARS], "provider": "reve", "audio_format": "wav"})
        if r.status_code != 200:
            raise RuntimeError(f"TTS {r.status_code}: {r.text[:300]}")
        url = r.json()["audio_url"]
        t1 = time.perf_counter()
        w = await self.http.get(url)
        w.raise_for_status()
        t2 = time.perf_counter()
        x, sr = sf.read(io.BytesIO(w.content), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if sr != self.sr:
            g = np.gcd(sr, self.sr)
            x = resample_poly(x, self.sr // g, sr // g).astype(np.float32)
        return {"audio": x, "url": url, "tts_s": t1 - t0, "get_s": t2 - t1, "audio_s": len(x) / self.sr}

    async def close(self) -> None:
        await self.http.aclose()


def sentences(text: str) -> list[str]:
    """Split on Bangla/Latin sentence ends (। ? ! .), keeping the mark; very long pieces are cut at commas."""
    parts = [p.strip() for p in re.split(r"(?<=[।?!.])\s+|(?<=।)", text) if p and p.strip()]
    out = []
    for p in parts:
        while len(p) > 300 and "," in p[:300]:
            k = p[:300].rfind(",") + 1
            out.append(p[:k].strip())
            p = p[k:].strip()
        if p:
            out.append(p)
    return out
