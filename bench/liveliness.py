"""Optional liveliness for Ditto (our "c3" setting, from ditto-talkinghead/liveliness_test/gen_one.py):

  * eye schedule : speech-linked half-blinks at emphasis onsets, full blinks in pauses (>= 1 per 5.2 s), slight eye
                   widening in gaps. Written per frame into MotionStitch's delta_eye_arr ("seq" eye mode).
  * head         : per-axis multipliers on Ditto's head motion (yaw x2, pitch x1.2, roll x6) via use_d_keys.
  * lip          : lip-motion multiplier (Ditto's "exp" key only drives the 6 lip keypoints).
  * relax        : 0-1, moves the resting lips from the photo's mouth toward Ditto's neutral mouth (its first
                   predicted frame d0), for photos with a closed-lip smile. Added as ctrl "delta_exp".

Presets:
  * c3 : the original settings above.
  * c4 : fixes measured on 10 avatars (bench/tools/motion_quality.py, PMS 21143):
         - blinks: half-blinks shallower (lognormal mean 1.0, max 2.0 of 6) and >= 3 s apart, >= 1.2 s from a full
           blink; full blinks >= 5.6 s apart, at least one per 8 s (c3: 0.9 s / 3 s / 5.2 s, which gave 22-47 blinks/min
           and half-blinks that rendered as full closures on some faces).
         - blink depth scaled a little per photo by Ditto's own eye-open measure (eye_open_lst, 0.8x-1.2x).
         - head: no fixed multipliers. Yaw/pitch/roll are handled in degrees: deviation from a slow running centre
           (starts at d0, ~4 s), automatic gain toward a target spread (yaw 2.2, pitch 1.5, roll 0.8 deg std), and a
           soft limit (tanh; yaw 8, pitch 6, roll 3 deg). The result is written back as 66-bin logits.
  * c5 : c4 blinks with a few more half-blinks (>= 2.2 s apart instead of 3 s, onset threshold 0.10 instead of
         0.12: ~16 instead of ~11 per minute on the bench clips; same shallow depth; full blinks unchanged);
         head looked rigid in c4, because the ~4 s running centre pulled every held turn back to the photo
         pose and the ~3 s running gain flattened emphasis. c5 keeps turns (centre starts at d0 and follows only
         very slowly, ~15 s), measures the gain over the first ~4 s of the turn and then freezes it (per photo, but
         emphasis keeps its ups and downs), and aims higher: yaw 3.0, pitch 2.0, roll 1.2 deg std, soft limits
         12 / 8 / 4 deg.
  head_amount (all presets, default 1): scales the head motion. c4/c5: targets, gain limits and soft limits;
         c3: the pose multipliers (yaw 2 x amount, ...).

Streaming: the schedule is recomputed from the audio received so far on every chunk, and only frames not rendered
yet are (re)written, so it never needs future audio. Non-stream: computed once from the whole clip.
"""
from __future__ import annotations

import copy
from pathlib import Path

import librosa
import numpy as np

DATA = Path(__file__).resolve().parent / "liveliness_data"
DIR = np.load(DATA / "_blink_dir.npy")  # eyelid-closing direction (63-d, eye keypoints only)
PROF = np.load(DATA / "_blink_profile.npy")  # full-blink shape, 10 frames, row 0 = 0
HEAD_C3 = {"exp": 1.0, "pitch": 1.2, "yaw": 2.0, "roll": 6.0, "t": 1.0}
LIP_IDX = [k * 3 + j for k in (6, 12, 14, 17, 19, 20) for j in range(3)]
N_MAX = 25 * 600  # eye schedule capacity: 10 minutes of frames per utterance

# eye-schedule rules per preset (frames at 25 fps)
EYE_C3 = dict(onset_thr=0.08, half_gap=22, half_mu=1.4, half_sd=0.45, half_min=0.7, half_max=3.2,
              full_gap=75, full_period=130, half_full_sep=10)
EYE_C4 = dict(onset_thr=0.12, half_gap=75, half_mu=1.0, half_sd=0.35, half_min=0.5, half_max=2.0,
              full_gap=140, full_period=200, half_full_sep=30)
EYE_C5 = dict(EYE_C4, half_gap=55, onset_thr=0.10)  # c4 + a few more half-blinks
# c4 head: target std (deg) of the deviation from the running centre, gain limits, soft limit (deg)
HEAD_C4 = {"yaw": (2.2, 0.5, 1.6, 8.0), "pitch": (1.5, 0.6, 1.4, 6.0), "roll": (0.8, 0.5, 2.0, 3.0)}
# c5 head: same layout; centre follows at 1/C5_CENTRE per frame, gain measured over the first C5_GAIN_FRAMES
HEAD_C5 = {"yaw": (3.0, 0.6, 2.0, 12.0), "pitch": (2.0, 0.6, 1.8, 8.0), "roll": (1.2, 0.6, 2.5, 4.0)}
C5_CENTRE, C5_GAIN_FRAMES = 375.0, 100
HEAD_SMOOTH_BETA = 0.05  # one-euro filter on the c4/c5 head output: cut-off rises 0.05 Hz per deg/s of head speed
EYE_OPEN_REF = 1.0  # Ditto eye_open of a "typical" photo (avatars 1-15: 0.81-1.43, median ~0.95)
_BINS = np.arange(66, dtype=np.float32)


def _deg(logits) -> float:
    """Ditto's 66-bin pose logits -> degrees (same as motion_stitch.bin66_to_degree)."""
    z = np.asarray(logits, np.float64).reshape(-1)
    e = np.exp(z - z.max())
    return float((e * _BINS).sum() / e.sum() * 3 - 97.5)


def _logits(deg: float) -> np.ndarray:
    """Degrees -> 66-bin logits whose softmax expectation is deg (narrow Gaussian; exact away from +-90)."""
    c = (float(np.clip(deg, -90.0, 90.0)) + 97.5) / 3
    return (-0.5 * (_BINS - c) ** 2).reshape(1, 66).astype(np.float32)


def _bump(L):
    return 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(L) + 0.5) / L)


def eye_schedule(n, y, seed, p=None):
    """gen_one.py eye_schedule rules (p = EYE_C3 / EYE_C4 / EYE_C5), on a 16 kHz array. Strength units: 6 = full close."""
    p = p or EYE_C3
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
    for i in np.argsort(-onset):  # half-blinks at emphasis onsets, >= half_gap apart
        if onset[i] < p["onset_thr"]:
            break
        if all(abs(i - j) >= p["half_gap"] for j in half_at):
            half_at.append(int(i))
    k = 0
    while k < n:  # full blinks in pauses (>= 4 quiet frames)
        if quiet[k:k + 4].all() and k - last >= p["full_gap"] and k > 15:
            full_at.append(k)
            last = k
            k += 4
        k += 1
    P = p["full_period"]
    for g in range(0, n, P):  # at least one full blink per full_period, not in the last 0.4 s
        if not any(g <= f < g + P for f in full_at) and g + P // 2 < n - 10:
            full_at.append(g + P // 2)
    half_at = [h for h in half_at if all(abs(h - f) > p["half_full_sep"] for f in full_at)]
    for h in half_at:
        amp = float(np.clip(rng.lognormal(np.log(p["half_mu"]), p["half_sd"]), p["half_min"], p["half_max"]))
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


class OneEuro:
    """One-euro filter (Casiez et al. 2012) for one head angle, frame by frame: low-pass whose cut-off rises with speed, so
    small jitter is smoothed strongly while real turns follow with little lag. min_cutoff in Hz (lower = smoother)."""

    def __init__(self, min_cutoff: float, beta: float = HEAD_SMOOTH_BETA, fps: float = 25.0, d_cutoff: float = 1.0):
        self.mc, self.beta, self.te, self.dc = min_cutoff, beta, 1.0 / fps, d_cutoff
        self.x = self.dx = None

    def _a(self, cutoff: float) -> float:
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / self.te)

    def __call__(self, x: float) -> float:
        if self.x is None:
            self.x, self.dx = x, 0.0
            return x
        dx = (x - self.x) / self.te
        self.dx += self._a(self.dc) * (dx - self.dx)
        self.x += self._a(self.mc + self.beta * abs(self.dx)) * (x - self.x)
        return self.x


class Liveliness:
    def __init__(self, seed: int = 0, eyes: bool = True, head: bool = True, scale: float = 0.5, lip: float = 1.0,
                 relax: float = 0.0, preset: str = "c3", head_amount: float = 1.0, head_smooth: float = 0.0):
        """scale: eye strength (0.5 suits avatars 1-3). lip: lip multiplier. relax: 0-1. preset: c3 | c4 | c5.
        head_amount: head motion scale (1 = preset as tuned).
        head_smooth: c4/c5 only, one-euro filter on the final head angles, cut-off in Hz (0 = off; ~1.5 light, ~0.7 strong).
        Ditto's smo_k_d smooths the raw pose before the c4/c5 gain; this smooths after it, where the gain has enlarged
        the frame-to-frame jitter. Causal: adds a little lag to head motion only (lips and eyes untouched)."""
        if preset not in ("c3", "c4", "c5"):
            raise ValueError(f"unknown liveliness preset {preset!r}")
        self.seed, self.eyes, self.head = int(seed), bool(eyes), bool(head)
        self.scale, self.lip, self.relax = float(scale), float(lip), float(relax)
        self.preset = preset
        self.head_amount = float(np.clip(head_amount, 0.1, 3.0))
        self.head_smooth = max(0.0, float(head_smooth or 0.0))
        self.eye_rules = {"c3": EYE_C3, "c4": EYE_C4, "c5": EYE_C5}[preset]
        self.head_gain = self.head and preset in ("c4", "c5")
        self.eye_norm = 1.0
        self.ms = None
        self.eye_arr = None
        self.lip_dist = None
        self.hstate = {}  # c4/c5 head: axis -> [centre, variance, frames seen]
        self.hfilt = {}  # c4/c5 head: axis -> OneEuro (head_smooth)

    def setup_kwargs(self) -> dict:
        kw = {}
        if self.head or self.lip != 1.0:
            if self.head and not self.head_gain:
                head = dict(HEAD_C3)
                for k in ("pitch", "yaw", "roll"):
                    head[k] *= self.head_amount
            else:
                head = {k: 1.0 for k in HEAD_C3}
            head["exp"] = self.lip
            kw["use_d_keys"] = head
        if self.eyes:
            self.eye_arr = np.zeros((N_MAX, 63), np.float32)
            kw.update(delta_eye_arr=self.eye_arr, delta_eye_open_n="seq")
        return kw

    def attach(self, motion_stitch, source_info) -> None:
        self.ms = motion_stitch
        self.x_s_exp = source_info["x_s_info_lst"][0]["exp"]
        self.hstate, self.hfilt = {}, {}
        if self.preset != "c3" and source_info.get("eye_open_lst"):
            eo = float(np.mean(source_info["eye_open_lst"][0]))
            self.eye_norm = float(np.clip(eo / EYE_OPEN_REF, 0.8, 1.2))
        if self.eyes:
            motion_stitch.delta_eye_idx_list = list(range(N_MAX))  # frame i uses row i (no wrap-around)

    def on_audio(self, audio: np.ndarray, emitted: int, final: bool = False) -> None:
        """(Re)write the eye schedule for frames >= emitted from the audio received so far."""
        if not self.eyes:
            return
        n = min(int(np.ceil(len(audio) / 640)), N_MAX)
        if n <= emitted:
            return
        sched, _, _ = eye_schedule(n, audio, self.seed, self.eye_rules)
        self.eye_arr[emitted:n] = (sched[emitted:n, None] * (self.scale * self.eye_norm)) * DIR[None]

    def pre_stitch(self, ms, x_s_info, x_d_info):
        """c4/c5 head: runs on every frame just before MotionStitch. Returns x_d_info with pitch/yaw/roll replaced so that
        MotionStitch's relative mixing (x_s + (x_d - d0), multipliers 1) yields the gained, limited pose."""
        if not self.head_gain:
            return x_d_info
        if ms.d0 is None:  # what MotionStitch would do on this call anyway
            ms.d0 = copy.deepcopy(x_d_info)
        d0 = ms.d0
        out = dict(x_d_info)
        c5, amt = self.preset == "c5", self.head_amount
        for k, (tgt, lo, hi, lim) in (HEAD_C5 if c5 else HEAD_C4).items():
            d = _deg(x_d_info[k])
            st = self.hstate.get(k)
            if st is None:
                st = self.hstate[k] = [_deg(d0[k]), tgt * tgt, 0]
            st[2] += 1
            if c5:
                st[0] += (d - st[0]) / C5_CENTRE  # very slow centre (~15 s): held turns stay
                dev = d - st[0]
                if st[2] <= C5_GAIN_FRAMES:  # gain from the first ~4 s of the turn, then frozen
                    st[1] += (dev * dev - st[1]) / (10.0 + st[2])
            else:
                st[0] += (d - st[0]) / min(100.0, 10.0 + st[2])  # slow running centre (~4 s), quick at the start
                dev = d - st[0]
                st[1] += (dev * dev - st[1]) / min(75.0, 10.0 + st[2])  # running variance (~3 s)
            g = amt * float(np.clip(tgt / np.sqrt(st[1] + 1e-6), lo, hi))
            lim = lim * amt
            want = _deg(x_s_info[k]) + lim * np.tanh(g * dev / lim)
            if self.head_smooth > 0:
                f = self.hfilt.get(k)
                if f is None:
                    f = self.hfilt[k] = OneEuro(self.head_smooth)
                want = f(want)
            out[k] = d0[k] + (_logits(want) - x_s_info[k])
        return out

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
