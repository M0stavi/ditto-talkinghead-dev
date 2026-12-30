"""Does a reply's first frame meet R (the photo rendered with neutral motion)? Test for the idle <-> reply bridge.

Renders R = render_kp(x_s, x_s) and one TTS sentence through ThreadedTurn (Talk settings), once per lead silence,
recording each frame's final keypoints with kp_hook. Compares reply frames 0..N with R: face landmarks (MediaPipe,
as x a normal idle frame step from bench/idle/<avatar>.mp4), pixels, keypoint distance from neutral, mouth opening.

  python bench/tools/hub_check.py --avatar avatar3 --leads 0,0.2 --backend trt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import devutil  # noqa: E402,F401  (before torch)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ditto_core import BENCH, DittoRunner, ThreadedTurn  # noqa: E402
from feed_test import load_audio  # noqa: E402
from transition_check import Faces, dist, read_video  # noqa: E402

TEXT = "আমি ভালো আছি, ধন্যবাদ। আপনার দিন কেমন যাচ্ছে?"


def run_turn(r, image, size, audio, lead_s, ease=0):
    rec = []

    def hook(i, x_s, x_d):
        rec.append((np.array(x_s, copy=True), np.array(x_d, copy=True)))
        if i < ease:  # start at R (x_d = x_s) and ease into the reply's own motion (smoothstep)
            w = (i / ease) ** 2 * (3 - 2 * i / ease)
            return (1 - w) * x_s + w * x_d
        return x_d

    t = ThreadedTurn(r, image, size, kp_hook=hook)
    x = np.concatenate([np.zeros(int(lead_s * r.sr), np.float32), audio])
    n = 6400  # 0.4 s pieces
    for i in range(0, len(x), n):
        t.feed(x[i:i + n], last=i + n >= len(x))
    frames = []
    while True:
        f, _, _ = t.take(10, timeout=120)
        if f is None:
            break
        frames += list(f)
    t.finish()
    return frames, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--avatar", default="avatar3")
    ap.add_argument("--backend", default="trt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--leads", default="0,0.2", help="lead silence before the first word, seconds (comma list)")
    ap.add_argument("--text", default=TEXT)
    ap.add_argument("--ease", type=int, default=0, help="ease the first N reply frames out of R (0 = off)")
    ap.add_argument("--n", type=int, default=12, help="reply frames to compare")
    ap.add_argument("--out", type=Path, default=BENCH / "outputs" / "hub_check")
    a = ap.parse_args()
    out = a.out / a.avatar
    out.mkdir(parents=True, exist_ok=True)
    image = BENCH / "avatars" / f"{a.avatar}.jpeg"
    live = {"eyes": True, "head": True, "scale": 0.5, "lip": 1.0, "relax": 0.0, "preset": "c5", "head_amount": 1.3}
    r = DittoRunner(backend=a.backend, device=a.device, max_size=a.size, liveliness=live, smo_k_d=3)  # Talk defaults
    audio = load_audio("tts:" + a.text, r, out)
    run_turn(r, image, a.size, audio[: r.sr], 0)  # warm-up (first TRT/cuDNN calls are slow)

    faces = Faces()
    idle_p = BENCH / "idle" / f"{a.avatar}.mp4"
    step = None
    if idle_p.exists():
        il = [faces(f)[0] for f in read_video(idle_p)[:200]]
        step = float(np.median([dist(il[i], il[i + 1]) for i in range(len(il) - 1)
                                if il[i] is not None and il[i + 1] is not None]))
    rows, strip = {}, []
    photo = cv2.imread(str(image))
    for lead in [float(v) for v in a.leads.split(",")]:
        frames, rec = run_turn(r, image, a.size, audio, lead, a.ease)
        x_s = rec[0][0]
        R = cv2.cvtColor(r.render_kp(x_s, x_s), cv2.COLOR_RGB2BGR)
        bgr = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in frames]
        if not strip:
            cv2.imwrite(str(out / "R.png"), R)
            ph = cv2.resize(photo, (R.shape[1], R.shape[0]))
            pR, fR = faces(R)
            pP, _ = faces(ph)
            rows["R_vs_photo"] = {"img": round(float(np.abs(R.astype(np.float32) - ph).mean()), 2),
                                  "lm_px": round(dist(pR, pP), 2) if pR is not None and pP is not None else None}
            strip += [ph, R]
        pR, fR = faces(R)
        per = []
        for i, f in enumerate(bgr[: a.n]):
            p, ft = faces(f)
            lm = dist(p, pR) if p is not None else None
            per.append({"frame": i, "lm_px": round(lm, 2) if lm is not None else None,
                        "lm_x": round(lm / step, 1) if lm is not None and step else None,
                        "img": round(float(np.abs(f.astype(np.float32) - R).mean()), 2),
                        "kp_from_neutral": round(float(np.abs(rec[i][1] - rec[i][0]).mean()), 4),
                        "mouth": round(float(ft["mouth"]), 3) if ft else None,
                        "mouth_R": round(float(fR["mouth"]), 3) if fR else None,
                        "yaw_d": round(float(ft["yaw"] - fR["yaw"]), 2) if ft and fR else None,
                        "pitch_d": round(float(ft["pitch"] - fR["pitch"]), 2) if ft and fR else None})
        rows[f"lead_{lead:g}s_ease{a.ease}"] = per
        strip.append(bgr[0])
        vw = cv2.VideoWriter(str(out / f"reply_lead{lead:g}_ease{a.ease}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25,
                             (R.shape[1], R.shape[0]))
        for f in [R] * 10 + bgr:  # R held 0.4 s, then the reply: what a bridge ending at R would look like
            vw.write(f)
        vw.release()
        print(f"lead {lead:g}s ease {a.ease}: frames 0-{a.n - 1} vs R (x normal step {step and round(step, 3)} px): "
              + " ".join(str(p["lm_x"]) for p in per), flush=True)
        print("   mouth " + " ".join(str(p["mouth"]) for p in per) + f"  (R {per[0]['mouth_R']})", flush=True)
    rows["normal_step_px"] = step
    cv2.imwrite(str(out / f"photo_R_frame0_per_lead_ease{a.ease}.jpg"), np.hstack(strip))
    (out / f"hub_check_ease{a.ease}.json").write_text(json.dumps(rows, indent=1))
    print("R vs photo:", rows["R_vs_photo"], "| saved", out)


if __name__ == "__main__":
    main()
