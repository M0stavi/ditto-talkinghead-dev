"""Optional liveliness for Ditto (our "c3" setting, from ditto-talkinghead/liveliness_test/gen_one.py):

  * eye schedule : speech-linked half-blinks at emphasis onsets, full blinks in pauses (>= 1 per 5.2 s), slight eye
                   widening in gaps. Written per frame into MotionStitch's delta_eye_arr ("seq" eye mode).
  * head         : per-axis multipliers on Ditto's head motion (yaw x2, pitch x1.2, roll x6) via use_d_keys.
  * lip          : lip-motion multiplier (Ditto's "exp" key only drives the 6 lip keypoints).
  * relax        : 0-1, moves the resting lips from the photo's mouth toward Ditto's neutral mouth (its first
                   predicted frame d0), for photos with a closed-lip smile. Added as ctrl "delta_exp".

Streaming: the schedule is recomputed from the audio received so far on every chunk, and only frames not rendered
yet are (re)written, so it never needs future audio. Non-stream: computed once from the whole clip.
"""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

DATA = Path(__file__).resolve().parent / "liveliness_data"
DIR = np.load(DATA / "_blink_dir.npy")  # eyelid-closing direction (63-d, eye keypoints only)
PROF = np.load(DATA / "_blink_profile.npy")  # full-blink shape, 10 frames, row 0 = 0
HEAD_C3 = {"exp": 1.0, "pitch": 1.2, "yaw": 2.0, "roll": 6.0, "t": 1.0}
LIP_IDX = [k * 3 + j for k in (6, 12, 14, 17, 19, 20) for j in range(3)]
N_MAX = 25 * 600  # eye schedule capacity: 10 minutes of frames per utterance


def _bump(L):
    return 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(L) + 0.5) / L)


def eye_schedule(n, y, seed):
    """Same rules as gen_one.py eye_schedule, on a 16 kHz array. Strength units: 6 = full close."""
    rng = np.random.default_rng(seed)
    a = np.zeros(n, np.float32)
    if n == 0 or len(y) == 0:
        return a, [], []
    rms = librosa.feature.rms(y=y, frame_length=1280, hop_length=640)[0][:n]
    rms = np.pad(rms, (0, max(0, n - len(rms))))
    r = rms / (rms.max() + 1e-8)
    onset = np.maximum(np.diff(r, prepend=r[0]), 0)
    quiet = r < 0.12
    half_at, full_at, last = [], [], -99
    for i in np.argsort(-onset):  # half-blinks at emphasis onsets, >= 0.9 s apart
        if onset[i] < 0.08:
            break
        if all(abs(i - j) >= 22 for j in half_at):
            half_at.append(int(i))
    k = 0
    while k < n:  # full blinks in pauses (>= 4 quiet frames)
        if quiet[k:k + 4].all() and k - last >= 75 and k > 15:
            full_at.append(k)
            last = k
            k += 4
        k += 1
    for g in range(0, n, 130):  # at least one full blink per 5.2 s, not in the last 0.4 s
        if not any(g <= f < g + 130 for f in full_at) and g + 65 < n - 10:
            full_at.append(g + 65)
    half_at = [h for h in half_at if all(abs(h - f) > 10 for f in full_at)]
    for h in half_at:
        amp = float(np.clip(rng.lognormal(np.log(1.4), 0.45), 0.7, 3.2))
        L = int(rng.integers(7, 14))
        s0 = max(0, h - L // 2)
        seg = amp * _bump(L)[: n - s0]
        a[s0:s0 + len(seg)] = np.maximum(a[s0:s0 + len(seg)], seg)
    for f in full_at:
        seg = 6.0 * PROF[1:][: n - f]
        a[f:f + len(seg)] = np.maximum(a[f:f + len(seg)], seg)
    i = int(rng.integers(20, 60))
    while i < n:  # slow, slight eye widening in gaps
        L = int(rng.integers(20, 41))
        seg = -0.5 * _bump(L)[: n - i]
        m = a[i:i + len(seg)] == 0
        a[i:i + len(seg)][m] = seg[m]
        i += L + int(rng.integers(40, 90))
    return a, sorted(half_at), sorted(full_at)


class Liveliness:
    def __init__(self, seed: int = 0, eyes: bool = True, head: bool = True, scale: float = 0.5, lip: float = 1.0,
                 relax: float = 0.0):
        """scale: per-avatar eye strength (0.5 suits avatars 1-3). lip: lip multiplier. relax: 0-1."""
        self.seed, self.eyes, self.head = int(seed), bool(eyes), bool(head)
        self.scale, self.lip, self.relax = float(scale), float(lip), float(relax)
        self.ms = None
        self.eye_arr = None
        self.lip_dist = None

    def setup_kwargs(self) -> dict:
        kw = {}
        if self.head or self.lip != 1.0:
            head = dict(HEAD_C3) if self.head else {k: 1.0 for k in HEAD_C3}
            head["exp"] = self.lip
            kw["use_d_keys"] = head
        if self.eyes:
            self.eye_arr = np.zeros((N_MAX, 63), np.float32)
            kw.update(delta_eye_arr=self.eye_arr, delta_eye_open_n="seq")
        return kw

    def attach(self, motion_stitch, source_info) -> None:
        self.ms = motion_stitch
        self.x_s_exp = source_info["x_s_info_lst"][0]["exp"]
        if self.eyes:
            motion_stitch.delta_eye_idx_list = list(range(N_MAX))  # frame i uses row i (no wrap-around)

    def on_audio(self, audio: np.ndarray, emitted: int, final: bool = False) -> None:
        """(Re)write the eye schedule for frames >= emitted from the audio received so far."""
        if not self.eyes:
            return
        n = min(int(np.ceil(len(audio) / 640)), N_MAX)
        if n <= emitted:
            return
        sched, _, _ = eye_schedule(n, audio, self.seed)
        self.eye_arr[emitted:n] = (sched[emitted:n, None] * self.scale) * DIR[None]

    def _set_relax(self, motion_stitch, d0_exp) -> None:
        diff = np.zeros_like(self.x_s_exp)
        diff[:, LIP_IDX] = (d0_exp - self.x_s_exp)[:, LIP_IDX]
        self.lip_dist = float(np.linalg.norm(diff))
        if self.relax:
            motion_stitch.overall_ctrl_info = dict(motion_stitch.overall_ctrl_info or {})
            motion_stitch.overall_ctrl_info["delta_exp"] = self.relax * diff

    def on_d0(self, motion_stitch) -> None:  # stream: d0 = first LMDM window's first frame
        self._set_relax(motion_stitch, motion_stitch.d0["exp"])

    def on_d0_offline(self, motion_stitch, first_x_d_info) -> None:  # non-stream: MotionStitch takes frame 0 as d0
        self._set_relax(motion_stitch, first_x_d_info["exp"])
