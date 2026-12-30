"""Idle loop + bridges through R (the photo with neutral motion) for one avatar, and silent -> speaking previews.

R = render_kp(x_s, x_s). Everything meets at R:
  idle loop   : 20 s of silence through ThreadedTurn (idle settings), each frame's final keypoints recorded; the loop
                is re-rendered from those keypoints with the first and last --edge frames eased from / into R, so it
                starts and ends exactly at R (seamless wrap R -> R).
  bridges     : for every --every-th loop frame j, --blen - 1 frames easing from the (still moving) idle motion at
                j+1.. into R; the reply's first frame (eased out of R, see hub_check --ease) is the bridge's last step.
  previews    : idle from frame 0 -> bridge at frame j -> reply (TTS sentence, Talk settings, first --ease frames
                eased out of R), with the reply audio, for each lead silence and each j.
Outputs in --out/<avatar>/: idle_loop.mp4, idle_kp.npz, bridges.mp4, bridges.json, R.png, preview_*.mp4, check.json

  python bench/tools/bridge_assets.py --avatar avatar3 --backend trt
  python bench/tools/bridge_assets.py --avatar avatar3 --install     # no GPU: put them in bench/idle for the Talk page
--install copies idle_loop.mp4 -> bench/idle/<avatar>.mp4 and bridges.json -> <avatar>_bridges.json, and re-encodes
bridges.mp4 -> <avatar>_bridges.mp4 with a keyframe at every bridge start (fast, exact seeks in the browser).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import devutil  # noqa: E402,F401  (before torch)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from ditto_core import BENCH, SR, DittoRunner, ThreadedTurn  # noqa: E402
from feed_test import load_audio  # noqa: E402

TEXT = "আমি ভালো আছি, ধন্যবাদ। আপনার দিন কেমন যাচ্ছে?"
IDLE_LIVE = {"eyes": True, "head": True, "scale": 0.5, "lip": 1.0, "relax": 0.0, "preset": "c5", "head_amount": 1.3,
             "head_smooth": 0.7}
TALK_LIVE = {"eyes": True, "head": True, "scale": 0.5, "lip": 1.0, "relax": 0.0, "preset": "c5", "head_amount": 1.3}


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def run_turn(r, image, size, audio, ease=0):
    """ThreadedTurn over audio; returns (frames RGB, x_s, final keypoints per frame). ease: first N frames out of R."""
    rec = []

    def hook(i, x_s, x_d):
        rec.append(np.array(x_d, copy=True))
        if i == 0:
            rec_xs.append(np.array(x_s, copy=True))
        if i < ease:
            w = smooth(i / ease)
            return (1 - w) * x_s + w * x_d
        return x_d

    rec_xs = []
    t = ThreadedTurn(r, image, size, kp_hook=hook)
    n = 6400
    for i in range(0, len(audio), n):
        t.feed(audio[i:i + n], last=i + n >= len(audio))
    frames = []
    while True:
        f, _, _ = t.take(10, timeout=300)
        if f is None:
            break
        frames += list(f)
    t.finish()
    return frames, rec_xs[0], np.stack(rec[: len(frames)])


def write_mp4(path: Path, frames, audio_wav: Path | None = None, audio_delay_s: float = 0.0):
    h, w = frames[0].shape[:2]  # Max 512 photos here have even sides
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "25",
           "-i", "pipe:0"]
    if audio_wav:
        cmd += ["-itsoffset", f"{audio_delay_s:.3f}", "-i", str(audio_wav), "-c:a", "aac", "-b:a", "128k"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError(f"ffmpeg failed for {path}")


def install(src: Path, avatar: str, dst: Path = BENCH / "idle"):
    dst.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src / "bridges.json").read_text())
    g = str(meta["len"])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src / "bridges.mp4"), "-an", "-c:v", "libx264",
                    "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-g", g, "-keyint_min", g,
                    "-sc_threshold", "0", "-bf", "0", "-movflags", "+faststart", str(dst / f"{avatar}_bridges.mp4")],
                   check=True)
    shutil.copyfile(src / "idle_loop.mp4", dst / f"{avatar}.mp4")
    (dst / f"{avatar}_bridges.json").write_text(json.dumps(meta))
    print(f"installed {avatar}: {dst / (avatar + '.mp4')}, {avatar}_bridges.mp4/.json ({len(meta['starts'])} bridges)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--avatar", default="avatar3")
    ap.add_argument("--backend", default="trt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seconds", type=float, default=20.0, help="idle loop length")
    ap.add_argument("--edge", type=int, default=25, help="loop frames eased out of / into R at each end")
    ap.add_argument("--every", type=int, default=5, help="a bridge starts after every N-th loop frame")
    ap.add_argument("--blen", type=int, default=10, help="bridge length in frames, incl. the reply's first frame (= R)")
    ap.add_argument("--ease", type=int, default=8, help="reply frames eased out of R")
    ap.add_argument("--leads", default="0,0.2")
    ap.add_argument("--preview_at", default="100,250", help="loop frames j where the previews bridge into the reply")
    ap.add_argument("--text", default=TEXT)
    ap.add_argument("--out", type=Path, default=BENCH / "outputs" / "bridge")
    ap.add_argument("--install", action="store_true", help="only copy existing outputs into bench/idle (no GPU)")
    a = ap.parse_args()
    out = a.out / a.avatar
    if a.install:
        return install(out, a.avatar)
    out.mkdir(parents=True, exist_ok=True)
    image = BENCH / "avatars" / f"{a.avatar}.jpeg"

    # ---- idle: 20 s silence, idle settings; keep only the keypoints
    r = DittoRunner(backend=a.backend, device=a.device, max_size=a.size, liveliness=dict(IDLE_LIVE), smo_k_d=7)
    run_turn(r, image, a.size, np.zeros(SR, np.float32))  # warm-up
    _, x_s, kp = run_turn(r, image, a.size, np.zeros(int(a.seconds * SR), np.float32))
    n = len(kp)
    w = np.ones(n)
    w[: a.edge] = smooth(np.arange(a.edge) / a.edge)  # frame 0 = R
    w[n - a.edge:] = smooth((n - 1 - np.arange(n - a.edge, n)) / a.edge)  # last frame = R
    loop_kp = np.stack([(1 - wi) * x_s + wi * k for wi, k in zip(w, kp)])
    R = r.render_kp(x_s, x_s)
    import cv2
    cv2.imwrite(str(out / "R.png"), cv2.cvtColor(R, cv2.COLOR_RGB2BGR))
    loop = [r.render_kp(x_s, k) for k in loop_kp]
    write_mp4(out / "idle_loop.mp4", loop)

    # ---- bridges: after loop frame j, frames j+1..j+blen-1 eased into R (the reply's frame 0 is R itself)
    starts, bframes = {}, []
    for j in range(0, n, a.every):
        starts[j] = len(bframes)
        for i in range(1, a.blen):
            wi = smooth(i / a.blen)
            bframes.append(r.render_kp(x_s, (1 - wi) * loop_kp[(j + i) % n] + wi * x_s))
    write_mp4(out / "bridges.mp4", bframes)
    (out / "bridges.json").write_text(json.dumps({"every": a.every, "len": a.blen - 1, "loop_frames": n, "fps": 25,
                                                  "starts": starts}))
    np.savez_compressed(out / "idle_kp.npz", x_s=x_s, loop_kp=loop_kp)

    # ---- previews: reply with Talk settings, eased out of R
    r.liveliness, r.smo_k_d = dict(TALK_LIVE), 3
    speech = load_audio("tts:" + a.text, r, out)
    check = {"frames_loop": n, "bridges": len(starts), "R_vs_loop0": float(np.abs(loop[0].astype(np.float32) - R).mean()),
             "R_vs_loop_last": float(np.abs(loop[-1].astype(np.float32) - R).mean())}
    for lead in [float(v) for v in a.leads.split(",")]:
        audio = np.concatenate([np.zeros(int(lead * SR), np.float32), speech])
        wav = out / f"reply_audio_lead{lead:g}.wav"
        sf.write(wav, audio, SR)
        reply, x_s2, _ = run_turn(r, image, a.size, audio, ease=a.ease)
        check["x_s_same"] = float(np.abs(x_s2 - x_s).max())
        check[f"reply0_vs_R_lead{lead:g}"] = float(np.abs(reply[0].astype(np.float32) - R).mean())
        for j in [int(v) for v in a.preview_at.split(",")]:
            s = starts[j - j % a.every]
            j = j - j % a.every
            frames = loop[: j + 1] + bframes[s: s + a.blen - 1] + reply
            write_mp4(out / f"preview_bridge_at{j}_lead{lead:g}.mp4", frames, wav, (j + a.blen) / 25)
            print(f"preview: idle 0..{j}, bridge {a.blen - 1} frames, reply {len(reply)} frames (lead {lead:g}s)", flush=True)
    (out / "check.json").write_text(json.dumps(check, indent=1))
    print(json.dumps(check), flush=True)


if __name__ == "__main__":
    main()
