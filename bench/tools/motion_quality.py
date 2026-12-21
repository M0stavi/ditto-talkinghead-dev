"""Measure blinks and head motion in generated talking-head videos (MediaPipe Face Mesh).

Per video:
  * eye openness  : eye aspect ratio (EAR, mean of both eyes) per frame, divided by the clip's "open" level
                    (90th percentile), so 1.0 = normally open, 0 = shut.
  * blinks        : dips of the relative EAR below 0.75; "full" when the minimum goes below 0.35. Rate per minute,
                    mean depth, and the share of frames with eyes below 0.75 (time spent closed/closing).
  * head pose     : yaw / pitch / roll in degrees from solvePnP on 6 landmarks with a generic 3-D face model.
                    Reports the spread (std), range (p95 - p5) and mean speed (deg per frame) for each axis.

Usage:
  python bench/tools/motion_quality.py DIR [DIR ...] [--csv out.csv]
Each DIR holds mp4s (e.g. bench/outputs/q_av5_c3); the row label is the folder name.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

L_EYE = [33, 160, 158, 133, 153, 144]  # p1..p6 for EAR
R_EYE = [362, 385, 387, 263, 373, 380]
PNP_IDX = [1, 152, 33, 263, 61, 291]  # nose tip, chin, eye outer corners, mouth corners
PNP_3D = np.array([[0.0, 0.0, 0.0], [0.0, -63.6, -12.5], [-43.3, 32.7, -26.0], [43.3, 32.7, -26.0],
                   [-28.9, -28.9, -24.1], [28.9, -28.9, -24.1]], np.float64)


def ear(p, idx):
    a, b, c, d, e, f = (p[i] for i in idx)
    return (np.linalg.norm(b - f) + np.linalg.norm(c - e)) / (2 * np.linalg.norm(a - d) + 1e-9)


def pose(p, w, h):
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], np.float64)
    ok, rvec, _ = cv2.solvePnP(PNP_3D, p[PNP_IDX].astype(np.float64), cam, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return np.nan, np.nan, np.nan
    R, _ = cv2.Rodrigues(rvec)
    sy = np.hypot(R[0, 0], R[1, 0])
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arctan2(-R[2, 0], sy))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    pitch = (pitch + 180) % 360 - 180
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180
    return yaw, pitch, roll


def track(path: Path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    ears, poses = [], []
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True,
                                         min_detection_confidence=0.5, min_tracking_confidence=0.5) as fm:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            h, w = img.shape[:2]
            res = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not res.multi_face_landmarks:
                ears.append(np.nan)
                poses.append((np.nan,) * 3)
                continue
            p = np.array([(l.x * w, l.y * h) for l in res.multi_face_landmarks[0].landmark])
            ears.append((ear(p, L_EYE) + ear(p, R_EYE)) / 2)
            poses.append(pose(p, w, h))
    cap.release()
    return fps, np.array(ears), np.array(poses)


def blinks(rel, thr=0.75, full=0.35):
    out, i, n = [], 0, len(rel)
    while i < n:
        if rel[i] < thr:
            j = i
            while j < n and rel[j] < thr:
                j += 1
            out.append(float(np.nanmin(rel[i:j])))
            i = j
        else:
            i += 1
    return out


def analyse(path: Path):
    fps, e, P = track(path)
    ok = ~np.isnan(e)
    e = np.where(ok, e, np.nanmedian(e))
    rel = e / (np.percentile(e, 90) + 1e-9)
    mins = blinks(rel)
    minutes = len(e) / fps / 60
    full = [m for m in mins if m < 0.35]
    P = P[~np.isnan(P).any(1)]
    P = P - np.median(P, 0)
    d = {"frames": len(e), "sec": len(e) / fps, "face_found": ok.mean(),
         "blinks_pm": len(mins) / minutes, "full_pm": len(full) / minutes,
         "full_share": len(full) / max(1, len(mins)), "depth": 1 - np.mean(mins) if mins else 0.0,
         "closed_time": float((rel < 0.75).mean())}
    for k, name in enumerate(("yaw", "pitch", "roll")):
        v = P[:, k]
        d[f"{name}_std"] = float(v.std())
        d[f"{name}_rng"] = float(np.percentile(v, 95) - np.percentile(v, 5))
        d[f"{name}_spd"] = float(np.abs(np.diff(v)).mean())
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    rows = []
    for dd in args.dirs:
        vids = sorted(Path(dd).glob("*.mp4"))
        if not vids:
            continue
        per = [analyse(v) for v in vids]
        sec = sum(x["sec"] for x in per)
        row = {"run": Path(dd).name, "clips": len(per), "sec": sec}
        for k in per[0]:
            if k not in ("frames", "sec"):  # duration-weighted mean over clips
                row[k] = sum(x[k] * x["sec"] for x in per) / sec
        rows.append(row)
        print(f"{row['run']:<14} blinks/min {row['blinks_pm']:5.1f}  full/min {row['full_pm']:5.1f}  "
              f"full% {100 * row['full_share']:4.0f}  depth {row['depth']:.2f}  closed {100 * row['closed_time']:4.1f}%  |  "
              f"rng yaw {row['yaw_rng']:4.1f} pitch {row['pitch_rng']:4.1f} roll {row['roll_rng']:4.1f}  "
              f"spd y {row['yaw_spd']:.2f} p {row['pitch_spd']:.2f} r {row['roll_spd']:.2f}  face {row['face_found']:.2f}",
              flush=True)
    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
