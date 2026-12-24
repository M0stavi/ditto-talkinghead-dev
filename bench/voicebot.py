"""Voice-bot services for the Talk page: STT and TTS (REVE Voicebot API) and the reply step (an LLM, or an echo stand-in).

API docs: https://sttsapi.revesoft.com:8073/  (STT on :8071, TTS on :8072; no key for provider=reve)
- STT only takes a link to the audio (its server downloads it), so each recording needs a public URL:
  VOICEBOT_AUDIO_BASE=https://<this UI's public host:port>  the UI serves the file itself under /runtime/stt/
                                                           (use this on the server, where the UI is public)
  otherwise VOICEBOT_RELAY=https://<a public Ditto UI>      upload to that UI's /api/upload and use its link
                                                           (default: the 4090 UI; for testing on the Mac)
- TTS returns a link to a 24 kHz wav (kept ~24 h); Ditto needs 16 kHz, so it is resampled here.
- Limits: audio up to 25 s per STT call, text up to 2000 characters per TTS call (we send one sentence at a time).

Settings (bench/.env or the environment): VOICEBOT_STT_URL, VOICEBOT_TTS_URL, VOICEBOT_AUDIO_BASE, VOICEBOT_RELAY, and
the reply step:
  VOICEBOT_LLM=echo            says back what was heard (no LLM; the default)
  VOICEBOT_LLM=openai          any OpenAI-style chat API, streamed (Gemini, Groq, OpenRouter, ...):
    VOICEBOT_LLM_URL=https://generativelanguage.googleapis.com/v1beta/openai/chat/completions   (Gemini)
    VOICEBOT_LLM_KEY=<API key>   VOICEBOT_LLM_MODEL=<model[,backup model,...]>, e.g. gemini-flash-lite-latest
      (a backup is tried when a model fails or times out before saying anything: free tiers are often overloaded)
    optional: VOICEBOT_LLM_REASONING=none (Gemini "thinking" off: faster first word, where the model allows it),
              VOICEBOT_LLM_TIMEOUT (s without any data before giving up on a model, default 8),
              VOICEBOT_LLM_MAX_TOKENS (default 400), VOICEBOT_LLM_PROMPT (system prompt; default: short Bangla answers)
The reply is streamed and cut into sentences, so TTS (and the avatar) start on the first sentence.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path

import numpy as np

STT_MAX_S = 25.0
TTS_MAX_CHARS = 2000
HISTORY_TURNS = 10  # earlier messages sent to the LLM
DEFAULT_PROMPT = ("তুমি একজন বন্ধুসুলভ বাংলা ভয়েস সহকারী। সবসময় বাংলায় উত্তর দেবে, ছোট করে, এক থেকে তিনটি বাক্যে। "
                  "তোমার উত্তর জোরে পড়ে শোনানো হবে, তাই মার্কডাউন, তালিকা, ইমোজি, লিংক বা বিশেষ চিহ্ন ব্যবহার করবে না। "
                  "প্রশ্ন বুঝতে না পারলে বিনয়ের সাথে আবার বলতে বলবে।")
SORRY_BUSY = "দুঃখিত, এই মুহূর্তে উত্তর দিতে পারছি না। একটু পরে আবার চেষ্টা করুন।"
SORRY_DEAF = "দুঃখিত, আমি শুনতে পাইনি। আবার বলুন।"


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
        if self.llm not in ("echo", "openai"):
            raise ValueError(f"VOICEBOT_LLM={self.llm!r}: use echo or openai")
        self.llm_url, self.llm_key, self.llm_model = env("VOICEBOT_LLM_URL"), env("VOICEBOT_LLM_KEY"), env("VOICEBOT_LLM_MODEL")
        if self.llm == "openai" and not (self.llm_url and self.llm_key and self.llm_model):
            raise ValueError("VOICEBOT_LLM=openai needs VOICEBOT_LLM_URL, VOICEBOT_LLM_KEY and VOICEBOT_LLM_MODEL")
        self.llm_models = [m.strip() for m in self.llm_model.split(",") if m.strip()]
        self.llm_timeout = float(env("VOICEBOT_LLM_TIMEOUT", "8"))
        self.llm_reasoning = env("VOICEBOT_LLM_REASONING")
        self.llm_max_tokens = int(env("VOICEBOT_LLM_MAX_TOKENS", "400"))
        self.prompt = env("VOICEBOT_LLM_PROMPT") or DEFAULT_PROMPT
        self.stt_dir = runtime_dir / "stt"  # served at /runtime/stt/ (public without the access code: see AccessGate)
        self.stt_dir.mkdir(parents=True, exist_ok=True)
        self.sr = sr
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))

    def config(self) -> dict:
        return {"stt": self.stt_url, "tts": self.tts_url, "llm": self.llm_model if self.llm == "openai" else "echo",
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

    # ---------------------------------------------------------------- reply
    async def reply_sentences(self, text: str, history: list[dict], info: dict):
        """The bot's answer, one sentence at a time, as soon as each is complete.
        info gets "first_s" (seconds to the first sentence) and "error" (the LLM failed; an apology is said instead)."""
        t0 = time.perf_counter()
        if not text:
            chunks = _once(SORRY_DEAF)
        elif self.llm == "echo":  # two sentences, so sentence-by-sentence TTS is exercised
            chunks = _once(f"আপনি বলেছেন: {text}। আর কিছু জানতে চাইলে বলুন।")
        else:
            chunks = self._llm_any(text, history, info)
        buf, n = "", 0
        try:
            async for piece in chunks:
                buf += piece
                done, buf = split_done(buf)
                for s in done:
                    if s := speakable(s):
                        info.setdefault("first_s", time.perf_counter() - t0)
                        n += 1
                        yield s
        except Exception as e:  # rate limit, bad key, network: apologise rather than go silent
            info["error"] = f"{type(e).__name__}: {e}"
            if n == 0:
                buf = SORRY_BUSY
        if s := speakable(buf):
            info.setdefault("first_s", time.perf_counter() - t0)
            yield s

    async def _llm_any(self, text: str, history: list[dict], info: dict):
        """The first model that answers; the next one is tried only if a model fails before giving any text."""
        errs = []
        for m in self.llm_models:
            got = False
            try:
                async for piece in self._llm_stream(text, history, m):
                    if not got:
                        got, info["model"] = True, m
                    yield piece
                return
            except Exception as e:
                if got:
                    raise
                errs.append(f"{m}: {type(e).__name__}: {str(e)[:200]}")
        raise RuntimeError(" | ".join(errs))

    async def _llm_stream(self, text: str, history: list[dict], model: str):
        """Text pieces from an OpenAI-style streaming chat completion (server-sent events)."""
        msgs = [{"role": "system", "content": self.prompt}]
        for h in history[-HISTORY_TURNS:]:
            if h.get("text"):
                msgs.append({"role": "assistant" if h.get("role") == "bot" else "user", "content": str(h["text"])[:2000]})
        msgs.append({"role": "user", "content": text})
        body = {"model": model, "messages": msgs, "stream": True, "max_tokens": self.llm_max_tokens}
        if self.llm_reasoning:
            body["reasoning_effort"] = self.llm_reasoning
        async with self.http.stream("POST", self.llm_url, json=body, timeout=self.llm_timeout,
                                    headers={"Authorization": f"Bearer {self.llm_key}"}) as r:
            if r.status_code != 200:
                raise RuntimeError(f"LLM {r.status_code}: {(await r.aread())[:300].decode(errors='replace')}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ch = json.loads(data).get("choices") or [{}]
                except ValueError:
                    continue
                piece = (ch[0].get("delta") or {}).get("content")
                if piece:
                    yield piece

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


async def _once(text: str):
    yield text


_END = re.compile(r"[।?!]|\.(?=\s)|\n")


def split_done(buf: str) -> tuple[list[str], str]:
    """Complete sentences at the start of a growing text, and the unfinished rest. A long piece without an end mark
    is cut at a comma, so TTS is not held back."""
    out = []
    while True:
        m = _END.search(buf)
        if m:
            out.append(buf[:m.end()].strip())
            buf = buf[m.end():]
            continue
        if len(buf) > 200 and "," in buf[60:]:
            k = buf.rfind(",") + 1
            out.append(buf[:k].strip())
            buf = buf[k:]
            continue
        return [s for s in out if s], buf


def speakable(s: str) -> str:
    """Text for TTS: no markdown or emoji (the prompt asks for none, but models still slip some in)."""
    s = re.sub(r"[*_#`~>|\[\]{}<]|\(http\S*\)|https?://\S+", " ", s)
    s = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", "", s)
    s = re.sub(r"^\s*(?:[-•]|\d+[.)])\s+", "", s)
    return re.sub(r"\s+", " ", s).strip()[:TTS_MAX_CHARS]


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
