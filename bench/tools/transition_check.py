"""Measure the jumps between a Talk reply and the avatar's idle loop (bench/idle/<avatar>.mp4).

Runs typed "say" turns against a running UI (/api/talk), decodes the reply video, and compares it with the idle loop
using MediaPipe face landmarks (geometry, not codec noise) and plain pixel differences.

Jump sizes are given as a ratio to a normal frame step (median step between consecutive idle frames), so 1 = as
smooth as normal playback.
  reply -> idle : last reply frame vs idle frame 0 (what the page does now), and vs the best-matching idle frame
  idle -> reply : first reply frame vs the idle loop (the page can be at any idle frame: median / p90 / frame 0)
Also: head pose (yaw/pitch/roll, deg) and mouth opening differences at each switch, and the mouth opening over the
reply's last frames (does the mouth close before the reply ends?).

  python bench/tools/transition_check.py --url http://127.0.0.1:8077 --avatars avatar3,avatar1 --out bench/outputs/transition
  python bench/tools/transition_check.py --url https://127.0.0.1:8075 --code <access code> ...   # server UI
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import ssl
import struct
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from motion_quality import L_EYE, R_EYE, ear, pose  # noqa: E402

BENCH = Path(__file__).resolve().parents[1]
TEXTS = ["আমি ভালো আছি, ধন্যবাদ। আপনার দিন কেমন যাচ্ছে?",
         "আজকের আবহাওয়া বেশ সুন্দর, বাইরে হালকা রোদ আছে।"]
LIP_IN = (13, 14)  # inner upper / lower lip
FACE_H = (10, 152)  # forehead top / chin


class Faces:
    def __init__(self):
        self.fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True,
                                                  min_detection_confidence=0.5)

    def __call__(self, img):
        """-> landmarks (478, 2) px, features dict; None if no face."""
        h, w = img.shape[:2]
        res = self.fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            return None, None
        p = np.array([(l.x * w, l.y * h) for l in res.multi_face_landmarks[0].landmark])
        fh = np.linalg.norm(p[FACE_H[0]] - p[FACE_H[1]]) + 1e-9
        yaw, pitch, roll = pose(p, w, h)
        return p, {"yaw": yaw, "pitch": pitch, "roll": roll, "mouth": np.linalg.norm(p[LIP_IN[0]] - p[LIP_IN[1]]) / fh,
                   "eye": (ear(p, L_EYE) + ear(p, R_EYE)) / 2}


def read_video(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    return out


def opener(url, code):
    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE  # local server cert is for the public name
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
                                     urllib.request.HTTPSHandler(context=ctx))
    if code:
        op.open(f"{url}/login", urllib.parse.urlencode({"code": code}).encode(), timeout=30)
    return op


def say_turn(op, url, avatar, text, turn, tmp: Path):
    body = dict(audio="", avatar=True, image=f"avatar:{avatar}.jpeg", size=512, steps=10, smo_k_d=3, face_crop=None,
                liveliness=True, preset="c5", head_amount=1.3, eye_scale=0.5, lip=1, relax=0, history=[],
                session="transition_check", turn=turn, say=text)
    req = urllib.request.Request(f"{url}/api/talk", json.dumps(body).encode(), {"Content-Type": "application/json"})
    frames, end = [], None
    with op.open(req, timeout=1800) as r:
        while True:
            h = r.read(5)
            if len(h) < 5:
                break
            kind, n = h[0], struct.unpack(">I", h[1:])[0]
            p = r.read(n)
            if kind == 1:  # one fMP4 chunk, decodable on its own
                f = tmp / "chunk.mp4"
                f.write_bytes(p)
                frames += read_video(f)
            elif kind == 0:
                m = json.loads(p)
                if m["type"] == "end":
                    end = m
                elif m["type"] == "error":
                    raise RuntimeError(m["message"])
    return frames, end


def dist(pa, pb):
    return float(np.linalg.norm(pa - pb, axis=1).mean())  # mean landmark displacement, px


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8077")
    ap.add_argument("--code", default="", help="UI access code, if the UI has one")
    ap.add_argument("--avatars", default="avatar3,avatar1,avatar8")
    ap.add_argument("--texts", default="", help="'|'-separated texts (default: two short Bangla sentences)")
    ap.add_argument("--out", type=Path, default=BENCH / "outputs" / "transition")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    texts = a.texts.split("|") if a.texts else TEXTS
    op, faces, rows, turn = opener(a.url.rstrip("/"), a.code), Faces(), [], 0

    for av in a.avatars.split(","):
        idle = read_video(BENCH / "idle" / f"{av}.mp4")
        il = [faces(f) for f in idle]
        ok = [i for i, (p, _) in enumerate(il) if p is not None]
        step_lm = np.median([dist(il[i][0], il[i + 1][0]) for i in ok[:-1] if i + 1 in ok])
        step_px = np.median([np.abs(idle[i + 1].astype(np.float32) - idle[i]).mean() for i in range(len(idle) - 1)])
        for text in texts:
            turn += 1
            frames, end = say_turn(op, a.url.rstrip("/"), av, text, turn, a.out)
            if not frames:
                print(f"{av} turn {turn}: no frames")
                continue
            h, w = frames[0].shape[:2]
            vw = cv2.VideoWriter(str(a.out / f"{av}_t{turn}_reply.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
            for f in frames:
                vw.write(f)
            vw.release()
            first, last = faces(frames[0]), faces(frames[-1])
            tail = [faces(f)[1] for f in frames[-12:]]
            rl = [faces(f)[0] for f in frames[::max(1, len(frames) // 40)]]
            step_reply = np.median([dist(rl[i], rl[i + 1]) for i in range(len(rl) - 1)
                                    if rl[i] is not None and rl[i + 1] is not None]) if len(rl) > 2 else np.nan
            # reply -> idle
            d_end = np.array([dist(last[0], il[i][0]) if il[i][0] is not None else np.inf for i in range(len(il))])
            k = int(np.argmin(d_end))
            # idle -> reply
            d_start = np.array([dist(first[0], il[i][0]) for i in ok])
            fd = lambda x, y: {q: round(float(x[q] - y[q]), 3 if q in ("mouth", "eye") else 2)
                               for q in ("yaw", "pitch", "roll", "mouth")}
            row = {"avatar": av, "turn": turn, "text": text, "frames": len(frames), "audio_s": end and end.get("audio_s"),
                   "normal_step_px": round(float(step_lm), 3), "normal_step_img": round(float(step_px), 3),
                   "reply_internal_step_x": round(float(step_reply / step_lm), 1) if step_reply == step_reply else None,
                   "end_to_idle0_x": round(float(d_end[0] / step_lm), 1),
                   "end_to_idle0_img_x": round(float(np.abs(frames[-1].astype(np.float32) - idle[0]).mean() / step_px), 1),
                   "end_to_idle0_delta": fd(last[1], il[0][1]),
                   "end_best_idle_frame": k, "end_to_best_x": round(float(d_end[k] / step_lm), 1),
                   "end_to_best_delta": fd(last[1], il[k][1]),
                   "idle0_to_start_x": round(float(dist(first[0], il[0][0]) / step_lm), 1),
                   "idle_to_start_median_x": round(float(np.median(d_start) / step_lm), 1),
                   "idle_to_start_p90_x": round(float(np.percentile(d_start, 90) / step_lm), 1),
                   "start_vs_idle0_delta": fd(first[1], il[0][1]),
                   "mouth_tail": [round(float(t["mouth"]), 3) if t else None for t in tail],
                   "mouth_idle_median": round(float(np.median([il[i][1]["mouth"] for i in ok])), 3)}
            rows.append(row)
            cv2.imwrite(str(a.out / f"{av}_t{turn}_switch.jpg"),
                        np.hstack([idle[0], frames[0], frames[-1], idle[0], idle[k]]))
            print(f"{av} t{turn}: reply->idle0 {row['end_to_idle0_x']}x (best frame {k}: {row['end_to_best_x']}x)  "
                  f"idle->reply median {row['idle_to_start_median_x']}x p90 {row['idle_to_start_p90_x']}x  "
                  f"mouth last {row['mouth_tail'][-1]} vs idle {row['mouth_idle_median']}", flush=True)
    (a.out / "transition.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print(f"saved {a.out / 'transition.json'}")


if __name__ == "__main__":
    main()
