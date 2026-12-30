"""Reply -> idle without a fade: ease the reply's tail into R, then cut to the idle loop (which starts at R).

For each tail length T: the reply (Talk settings, 0.2 s lead silence, first 8 frames eased out of R as on the page)
gets T s of silence after the speech, and kp_hook eases those round(T*25) frames from the reply's motion into R, so
the last reply frame is R. The preview shows the end of the reply, the tail and the idle loop's first seconds
(bench/outputs/bridge/<avatar>/idle_loop.mp4 from bridge_assets.py), with the audio.
T = 0 is the reference: no tail, a hard cut to idle (what a fade hides today).

  python bench/tools/tail_check.py --avatar avatar3 --tails 0,0.1,0.2,0.3,0.4,0.5
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import devutil  # noqa: E402,F401  (before torch)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from bridge_assets import TALK_LIVE, TEXT, smooth, write_mp4  # noqa: E402
from ditto_core import BENCH, HOP, SR, DittoRunner, ThreadedTurn  # noqa: E402
from feed_test import load_audio  # noqa: E402
from transition_check import read_video  # noqa: E402


def run(r, image, size, audio, ease_in, tail_from, tail_n):
    """Frames of a reply whose first ease_in frames leave R and whose frames tail_from.. (tail_n of them) reach R."""
    def hook(i, x_s, x_d):
        if i < ease_in:
            w = smooth(i / ease_in)
            return (1 - w) * x_s + w * x_d
        if tail_n and i >= tail_from:
            w = smooth((i - tail_from + 1) / tail_n)  # last tail frame: w = 1 -> exactly R
            return (1 - w) * x_d + w * x_s
        return x_d

    t = ThreadedTurn(r, image, size, kp_hook=hook)
    for i in range(0, len(audio), 6400):
        t.feed(audio[i:i + 6400], last=i + 6400 >= len(audio))
    frames = []
    while True:
        f, _, _ = t.take(10, timeout=300)
        if f is None:
            break
        frames += list(f)
    t.finish()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--avatar", default="avatar3")
    ap.add_argument("--backend", default="trt")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--tails", default="0,0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--lead", type=float, default=0.2)
    ap.add_argument("--ease_in", type=int, default=8)
    ap.add_argument("--show_end_s", type=float, default=2.5, help="seconds of reply shown before the tail")
    ap.add_argument("--idle_s", type=float, default=3.0, help="seconds of idle loop shown after the cut")
    ap.add_argument("--text", default=TEXT)
    ap.add_argument("--out", type=Path, default=BENCH / "outputs" / "tail_check")
    a = ap.parse_args()
    out = a.out / a.avatar
    out.mkdir(parents=True, exist_ok=True)
    image = BENCH / "avatars" / f"{a.avatar}.jpeg"
    idle = [f[:, :, ::-1] for f in read_video(BENCH / "outputs" / "bridge" / a.avatar / "idle_loop.mp4")]  # BGR -> RGB
    r = DittoRunner(backend=a.backend, max_size=a.size, liveliness=dict(TALK_LIVE), smo_k_d=3)
    speech = load_audio("tts:" + a.text, r, out)
    run(r, image, a.size, speech[: r.sr], 0, 0, 0)  # warm-up
    res = {}
    for T in [float(v) for v in a.tails.split(",")]:
        audio = np.concatenate([np.zeros(int(a.lead * SR), np.float32), speech, np.zeros(int(T * SR), np.float32)])
        n_speech = math.ceil((len(audio) - int(T * SR)) / HOP)
        n_total = math.ceil(len(audio) / HOP)
        tail_n = n_total - n_speech if T > 0 else 0
        frames = run(r, image, a.size, audio, a.ease_in, n_speech, tail_n)
        s0 = max(0, len(frames) - tail_n - int(a.show_end_s * 25))
        clip = frames[s0:] + idle[: int(a.idle_s * 25)]
        wav = out / f"audio_tail{T:g}.wav"
        seg = audio[s0 * HOP:]
        sf.write(wav, np.concatenate([seg, np.zeros(int(a.idle_s * SR), np.float32)]), SR)
        write_mp4(out / f"tail_{T:g}s.mp4", clip, wav, 0.0)
        cut = len(frames) - s0  # index of the first idle frame in clip
        steps = [float(np.abs(clip[i + 1].astype(np.float32) - clip[i]).mean()) for i in range(len(clip) - 1)]
        talk_step = float(np.median(steps[: max(1, cut - tail_n - 1)]))
        res[f"{T:g}"] = {"tail_frames": tail_n, "last_reply_vs_idle0": round(float(np.abs(frames[-1].astype(np.float32)
                                                                                              - idle[0]).mean()), 2),
                         "cut_step": round(steps[cut - 1], 2), "max_tail_step": round(max(steps[cut - tail_n - 1: cut]), 2)
                         if tail_n else None, "talk_step_median": round(talk_step, 2)}
        print(f"tail {T:g}s ({tail_n} frames): last reply frame vs idle frame 0 {res[f'{T:g}']['last_reply_vs_idle0']}, "
              f"step at the cut {res[f'{T:g}']['cut_step']}, biggest tail step {res[f'{T:g}']['max_tail_step']}, "
              f"talking step {talk_step:.2f}", flush=True)
    (out / "tail_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
