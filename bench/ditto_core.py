"""Synchronous, instrumented wrapper around Ditto (same public interface as leapTalkGit/bench/lt_core.LeapTalkRunner).

Ditto's own StreamSDK runs 6 stages in 6 threads and writes frames straight into an mp4, so per-stage times and
"frames for this audio chunk" can't be read from it. DittoRunner drives the *same* SDK components
(Wav2Feat -> ConditionHandler + Audio2Motion/LMDM -> MotionStitch -> WarpF3D -> DecodeF3D -> PutBack) in the
caller's thread and reproduces the logic of:
  * stream path     = stream_pipeline_online.StreamSDK  (_audio2motion_worker) fed like inference.run(online):
                      3*640 zero samples prepended, HuBERT windows of 6480 samples every 3200 (chunksize (3,5,2))
  * non-stream path = stream_pipeline_offline.StreamSDK (_audio2motion_offline): whole-audio HuBERT, LMDM windows
                      over the whole clip, whole-sequence smoothing
Only timing is added. bench/tests/test_parity.py checks the stream path against the threaded StreamSDK.

A chunk ("slice") is one LMDM step: valid_clip_len = 80 - overlap new frames (overlap 70 -> 10 frames = 0.4 s).
The model looks 2 frames (+80 samples) ahead and starts emitting after its first window, so the frames returned
by stream_chunk() lag the audio fed in; each call returns the frames that became ready plus *their* audio.
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
import subprocess
import sys
import tempfile
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import devutil  # noqa: F401  (sets PYTORCH_ENABLE_MPS_FALLBACK before torch loads)

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import imageio  # noqa: E402
import librosa  # noqa: E402
import numpy as np  # noqa: E402

CKPT = ROOT / "checkpoints"
CFG_DIR = CKPT / "ditto_cfg"
DEFAULT_IMAGE = BENCH / "avatars" / "avatar3.jpeg"
SR, FPS, HOP = 16000, 25, 640  # 640 samples = 1 frame
CHUNKSIZE = (3, 5, 2)
SPLIT_LEN = int(sum(CHUNKSIZE) * 0.04 * SR) + 80  # 6480 samples per HuBERT window
HUB_STEP = CHUNKSIZE[1] * HOP  # 3200 samples = 5 frames
STAGES = ["hubert", "lmdm", "stitch", "warp", "decode", "putback"]

BACKENDS = {
    # backend: (cfg pkl, data_root)
    "pytorch": ("v0.4_hubert_cfg_pytorch.pkl", "ditto_pytorch"),
    "trt": ("v0.4_hubert_cfg_trt_online.pkl", os.environ.get("DITTO_TRT_DIR", "ditto_trt_Ampere_Plus")),
}


def crop_to_face(src, ratio, out_path, size=512):
    """Square face crop (same as leapTalkGit/bench/lt_core.crop_to_face). Ditto crops the face itself; this only
    changes how much of the photo (shoulders/background) ends up in the output video."""
    import cv2
    from PIL import Image

    img = Image.open(src).convert("RGB")
    w, h = img.size
    scale = min(1.0, 800 / max(w, h))
    small = np.asarray(img.resize((max(1, round(w * scale)), max(1, round(h * scale)))))
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    m = max(24, min(gray.shape) // 10)
    faces = det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(m, m))
    if len(faces) == 0:
        return {"found": False, "box": None}
    fx, fy, fw, fh = (v / scale for v in max(faces, key=lambda f: f[2] * f[3]))
    side = min(fw * float(ratio), w, h)
    cx, cy = fx + fw / 2, fy + fh / 2
    x1 = min(max(0.0, cx - side / 2), w - side)
    y1 = min(max(0.0, cy - side * 0.55), h - side)
    box = [int(round(x1)), int(round(y1)), int(round(x1 + side)), int(round(y1 + side))]
    img.crop(box).resize((size, size), Image.LANCZOS).save(out_path)
    return {"found": True, "box": box}


def seed_everything(seed: int) -> None:
    import random

    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class Turn:
    """State of one utterance (one avatar + one audio stream)."""
    image: str
    kwargs: dict
    live: object = None  # liveliness.Liveliness or None
    # stream input
    audio: list = field(default_factory=list)  # raw slices as received (16 kHz float32)
    n_in: int = 0  # samples received
    hub_buf: np.ndarray = None  # padded audio not yet consumed by HuBERT; hub_buf[0] = absolute sample hub_off
    hub_off: int = 0
    hub_pos: int = 0  # absolute start of the next HuBERT window
    ended: bool = False
    # audio2motion (mirrors StreamSDK._audio2motion_worker locals)
    item_buffer: np.ndarray = None
    audio_feat: np.ndarray = None
    cond_idx_start: int = 0
    local_idx: int = 0
    global_idx: int = 0
    gen_frame_idx: int = 0
    res_kp_seq: np.ndarray = None
    res_kp_seq_valid_start: int | None = None
    # output
    emitted: int = 0


class DittoRunner:
    def __init__(self, backend: str = "pytorch", device: str | None = None, steps: int = 10, overlap: int = 70,
                 emo: int = 4, seed: int = 42, max_size: int = 1920, ns_steps: int = 50, ns_overlap: int = 10,
                 liveliness: dict | None = None, smo_k_d: int = 3):
        """steps/overlap: online LMDM (released online cfg: 10 / 70). ns_steps/ns_overlap: offline path
        (released offline cfg: 50 / 10). liveliness: None (plain Ditto) or kwargs for liveliness.Liveliness.
        smo_k_d: Ditto's moving average over the predicted head pose (scale, pitch, yaw, roll, translation; not lips or
        eyes), in frames; released cfg 3, 1 = off. Centred on frames the LMDM window already holds: no added latency."""
        self.device = devutil.pick_device(device)
        self.backend = backend
        cfg_name, data_dir = BACKENDS[backend]
        if backend == "trt":  # read now, not at import: ui_server loads bench/.env after importing this module
            data_dir = os.environ.get("DITTO_TRT_DIR", data_dir)
        self.cfg_pkl, self.data_root = str(CFG_DIR / cfg_name), str(CKPT / data_dir)
        if not Path(self.data_root).exists():
            raise FileNotFoundError(f"{self.data_root} missing (see docs/MAC_SETUP.md / BENCHMARK.md)")
        self.steps, self.overlap, self.ns_steps, self.ns_overlap = int(steps), int(overlap), int(ns_steps), int(ns_overlap)
        if not 0 < 80 - self.overlap <= 80 or self.overlap < 1:
            raise ValueError("overlap must be in 1..79")
        self.emo, self.seed, self.max_size = emo, int(seed), int(max_size)
        self.smo_k_d = int(smo_k_d)
        if not 1 <= self.smo_k_d <= 25:
            raise ValueError("smo_k_d must be in 1..25")
        self.liveliness = liveliness
        self.sr, self.fps = SR, FPS

        if backend == "trt":
            _load_trt_plugins()
        t0 = time.perf_counter()
        from stream_pipeline_online import StreamSDK
        self.sdk = StreamSDK(self.cfg_pkl, self.data_root)  # loads all models; threads only start in threaded mode
        self.load_seconds = time.perf_counter() - t0
        self.sdk.avatar_registrar = _CachedRegistrar(self.sdk.avatar_registrar)  # also used by StreamSDK.setup()
        self._core_render = (self.sdk.warp_f3d, self.sdk.decode_f3d)  # Ditto's own wrappers
        self._fast_render = None
        self.trt_fast = False
        if backend == "trt" and os.environ.get("DITTO_TRT_FAST", "1") != "0":
            self.set_trt_fast(True)
        if backend == "trt":
            mb = self.decode_max_batch
            print(f"TensorRT fast path: {'on' if self.trt_fast else 'off'}"
                  + (f" (decoder batch up to {mb})" if self.trt_fast and mb > 1 else ""), flush=True)

    @property
    def decode_max_batch(self) -> int:
        return getattr(self.sdk.decode_f3d, "max_batch", 1) if self.trt_fast else 1

    def set_trt_fast(self, on: bool) -> None:
        """Swap warp/decode between bench/trt_fast.py (buffers allocated once, warp -> decode stays on the GPU)
        and Ditto's own TRTWrapper calls. Covers stepwise, threaded and offline paths (they all use sdk.*)."""
        if on:
            if self.backend != "trt":
                raise ValueError("the fast path is TensorRT only")
            if self._fast_render is None:
                import trt_fast
                self._fast_render = trt_fast.make(self.sdk)
            self.sdk.warp_f3d, self.sdk.decode_f3d = self._fast_render
        else:
            self.sdk.warp_f3d, self.sdk.decode_f3d = self._core_render
        self.trt_fast = bool(on)
        # threaded pipeline: with a batched decoder engine, the decode thread takes every frame already queued
        # (instance attribute, so it is in place before StreamSDK.setup() starts the threads)
        if self.decode_max_batch > 1:
            import types
            self.sdk._decode_f3d_worker = types.MethodType(_batched_decode_worker, self.sdk)
        else:
            self.sdk.__dict__.pop("_decode_f3d_worker", None)

    # ------------------------------------------------------------------ geometry
    @property
    def slice_frames(self) -> int:
        return 80 - self.overlap  # = Audio2Motion.valid_clip_len (seq_frames 80)

    @property
    def slice_samples(self) -> int:
        return self.slice_frames * HOP

    @property
    def slice_seconds(self) -> float:
        return self.slice_frames / self.fps

    def config(self) -> dict:
        return {"backend": self.backend, "device": self.device, "steps": self.steps, "overlap": self.overlap,
                "chunk_frames": self.slice_frames, "chunk_seconds": self.slice_seconds, "ns_steps": self.ns_steps,
                "ns_overlap": self.ns_overlap, "emo": self.emo, "seed": self.seed, "max_size": self.max_size, "smo_k_d": self.smo_k_d,
                "liveliness": self.liveliness, "fps": self.fps, "trt_fast": self.trt_fast}

    # ------------------------------------------------------------------ helpers
    def _sync(self):
        devutil.sync(self.device)

    def load_audio(self, path) -> np.ndarray:
        audio, _ = librosa.load(str(path), sr=self.sr, mono=True)
        return audio.astype(np.float32)

    def split_slices(self, audio: np.ndarray) -> list[np.ndarray]:
        """Consecutive slices of slice_samples; the last one is shorter (not zero-padded)."""
        n = self.slice_samples
        return [audio[i:i + n] for i in range(0, len(audio), n)] or [audio[:0]]

    def _source_info(self, image, max_size):
        k = self._merged_kwargs({})
        crop = {kk: k[kk] for kk in ("crop_scale", "crop_vx_ratio", "crop_vy_ratio", "crop_flag_do_rot")}
        return self.sdk.avatar_registrar(str(image), max_dim=max_size, n_frames=-1, **crop)

    def _merged_kwargs(self, extra: dict) -> dict:
        k = dict(self.sdk.default_kwargs)
        k.update({"emo": self.emo})
        k.update(extra)
        return k

    def _setup_components(self, source_info, kw: dict, online: bool):
        """StreamSDK.setup() without the avatar registration (cached), writer and threads."""
        sdk = self.sdk
        sdk.source_info = source_info
        sdk.source_info_frames = len(source_info["x_s_info_lst"])
        sdk.condition_handler.setup(source_info, kw["emo"], eye_f0_mode=kw["eye_f0_mode"], ch_info=kw["ch_info"])
        sdk.audio2motion.setup(
            sdk.condition_handler.x_s_info_0,
            overlap_v2=kw["overlap_v2"], fix_kp_cond=kw["fix_kp_cond"], fix_kp_cond_dim=kw["fix_kp_cond_dim"],
            sampling_timesteps=kw["sampling_timesteps"], online_mode=online,
            v_min_max_for_clip=kw["v_min_max_for_clip"], smo_k_d=kw["smo_k_d"],
        )
        sdk.motion_stitch.setup(
            N_d=kw["N_d"], use_d_keys=kw["use_d_keys"], relative_d=kw["relative_d"], drive_eye=kw["drive_eye"],
            delta_eye_arr=kw["delta_eye_arr"], delta_eye_open_n=kw["delta_eye_open_n"],
            fade_out_keys=kw["fade_out_keys"], fade_type=kw["fade_type"], flag_stitching=kw["flag_stitching"],
            is_image_flag=source_info["is_image_flag"], x_s_info=source_info["x_s_info_lst"][0], d0=None,
            ch_info=kw["ch_info"], overall_ctrl_info=copy.deepcopy(kw["overall_ctrl_info"]),
        )
        sdk.ctrl_info = kw.get("ctrl_info", {}) or {}

    # ------------------------------------------------------------------ turn setup
    def prepare(self, image_path=None, size: int | None = None, fps: int | None = None, online: bool = True,
                n_frames: int | None = None, live_seed: str | None = None):
        """Register the avatar (cached per image) and reset all per-utterance state.

        size: max side of the output (Ditto's max_size); None = runner default (1920 = keep the photo size).
        n_frames: total frames if known (non-stream); enables Ditto's own end-of-clip eye handling.
        Returns (turn, seconds)."""
        if fps not in (None, FPS):
            raise ValueError("Ditto is fixed at 25 fps")
        image = str(image_path or DEFAULT_IMAGE)
        self._sync()
        t0 = time.perf_counter()
        source_info = self._source_info(image, int(size or self.max_size))
        seed_everything(self.seed)

        extra = {"online_mode": online, "N_d": -1, "smo_k_d": self.smo_k_d}
        extra["overlap_v2"], extra["sampling_timesteps"] = (self.overlap, self.steps) if online else (self.ns_overlap, self.ns_steps)
        live = None
        if self.liveliness:
            from liveliness import Liveliness
            live = Liveliness(seed=zlib.crc32((live_seed or image).encode()), **self.liveliness)
            extra.update(live.setup_kwargs())
        kw = self._merged_kwargs(extra)
        self.sdk.motion_stitch = getattr(self.sdk.motion_stitch, "_ms", self.sdk.motion_stitch)  # undo a previous proxy
        self._setup_components(source_info, kw, online)
        if live:
            live.attach(self.sdk.motion_stitch, source_info)
            self.sdk.motion_stitch = _StitchProxy(self.sdk.motion_stitch, live)
        if n_frames:
            self.sdk.setup_Nd(n_frames)

        turn = Turn(image=image, kwargs=kw, live=live)
        if online:
            sdk = self.sdk
            # buffer of seq_frames - valid_clip_len silent features, exactly like StreamSDK.setup(online)
            turn.audio_feat = sdk.wav2feat.wav2feat(np.zeros((self.overlap * HOP,), dtype=np.float32), sr=SR)
            turn.cond_idx_start = -len(turn.audio_feat)
            turn.item_buffer = np.zeros((0, sdk.wav2feat.feat_dim), dtype=np.float32)
            turn.hub_buf = np.zeros(CHUNKSIZE[0] * HOP, dtype=np.float32)  # inference.run prepends 3*640 zeros
        self._sync()
        return turn, time.perf_counter() - t0

    # ------------------------------------------------------------------ stream path
    def _hubert_windows(self, turn: Turn, last: bool):
        """HuBERT windows that are complete now (all of them, zero-padded, once the audio has ended)."""
        sdk, feats = self.sdk, []
        total = turn.hub_off + len(turn.hub_buf)  # absolute end of the padded stream
        while True:
            s = turn.hub_pos
            if s + SPLIT_LEN <= total:
                win = turn.hub_buf[s - turn.hub_off: s - turn.hub_off + SPLIT_LEN]
            elif last and s < total:  # inference.run: final windows padded with zeros
                win = np.pad(turn.hub_buf[s - turn.hub_off:], (0, SPLIT_LEN - (total - s)))
            else:
                break
            feats.append(sdk.wav2feat(win, chunksize=CHUNKSIZE))
            turn.hub_pos += HUB_STEP
        drop = turn.hub_pos - turn.hub_off  # keep only samples a future window still needs
        if drop > 0:
            turn.hub_buf, turn.hub_off = turn.hub_buf[drop:], turn.hub_off + drop
        return np.concatenate(feats, 0) if feats else None

    def _audio2motion(self, turn: Turn, feat, is_end: bool, stages: dict):
        """One pass of StreamSDK._audio2motion_worker's loop body; returns [(frame_idx, x_d_info, ctrl)]."""
        from core.atomic_components.condition_handler import _mirror_index
        sdk = self.sdk
        a2m = sdk.audio2motion
        seq_frames, valid_clip_len = a2m.seq_frames, a2m.valid_clip_len
        out = []
        if feat is not None:
            turn.item_buffer = np.concatenate([turn.item_buffer, feat], 0)
        if not is_end and turn.item_buffer.shape[0] < valid_clip_len:
            return out
        turn.audio_feat = np.concatenate([turn.audio_feat, turn.item_buffer], 0)
        turn.item_buffer = turn.item_buffer[:0]

        while True:
            aud_feat = turn.audio_feat[turn.local_idx: turn.local_idx + seq_frames]
            real_valid_len = valid_clip_len
            if len(aud_feat) == 0:
                break
            elif len(aud_feat) < seq_frames:
                if not is_end:
                    break
                real_valid_len = len(aud_feat)
                pad = np.stack([aud_feat[-1]] * (seq_frames - len(aud_feat)), 0)
                aud_feat = np.concatenate([aud_feat, pad], 0)

            t = time.perf_counter()
            aud_cond = sdk.condition_handler(aud_feat, turn.global_idx + turn.cond_idx_start)[None]
            turn.res_kp_seq = a2m(aud_cond, turn.res_kp_seq)
            stages["lmdm"] += time.perf_counter() - t
            if turn.res_kp_seq_valid_start is None:  # online mode, first window: only sets d0
                turn.res_kp_seq_valid_start = turn.res_kp_seq.shape[1] - a2m.fuse_length
                sdk.motion_stitch.d0 = a2m.cvt_fmt(turn.res_kp_seq[0:1])[0]
                if turn.live:
                    turn.live.on_d0(sdk.motion_stitch)
                turn.local_idx += real_valid_len
                turn.global_idx += real_valid_len
                continue
            valid = turn.res_kp_seq[:, turn.res_kp_seq_valid_start: turn.res_kp_seq_valid_start + real_valid_len]
            for x_d_info in a2m.cvt_fmt(valid):
                frame_idx = _mirror_index(turn.gen_frame_idx, sdk.source_info_frames)
                out.append((frame_idx, x_d_info, sdk._get_ctrl_info(turn.gen_frame_idx)))
                turn.gen_frame_idx += 1
            turn.res_kp_seq_valid_start += real_valid_len
            turn.local_idx += real_valid_len
            turn.global_idx += real_valid_len

            L = turn.res_kp_seq.shape[1]
            if L > seq_frames * 2:
                cut = L - seq_frames * 2
                turn.res_kp_seq = turn.res_kp_seq[:, cut:]
                turn.res_kp_seq_valid_start -= cut
            if turn.local_idx >= len(turn.audio_feat):
                break

        L = len(turn.audio_feat)
        if L > seq_frames * 2:
            cut = L - seq_frames * 2
            turn.audio_feat = turn.audio_feat[cut:]
            turn.local_idx -= cut
        return out

    def _render(self, items, stages: dict) -> np.ndarray:
        """motion_stitch -> warp -> decode -> putback for each frame (Ditto's worker bodies, in order)."""
        if self.decode_max_batch > 1:
            return self._render_batched(items, stages)
        sdk, si = self.sdk, self.sdk.source_info
        frames = []
        for frame_idx, x_d_info, ctrl in items:
            t0 = time.perf_counter()
            x_s, x_d = sdk.motion_stitch(si["x_s_info_lst"][frame_idx], x_d_info, **ctrl)
            t1 = time.perf_counter()
            f_3d = sdk.warp_f3d(si["f_s_lst"][frame_idx], x_s, x_d)
            t2 = time.perf_counter()
            img = sdk.decode_f3d(f_3d)
            t3 = time.perf_counter()
            res = sdk.putback(si["img_rgb_lst"][frame_idx], img, si["M_c2o_lst"][frame_idx])
            frames.append(res.copy())
            t4 = time.perf_counter()
            stages["stitch"] += t1 - t0
            stages["warp"] += t2 - t1
            stages["decode"] += t3 - t2
            stages["putback"] += t4 - t3
        if not frames:
            h, w = si["img_rgb_lst"][0].shape[:2]
            return np.zeros((0, h, w, 3), np.uint8)
        return np.stack(frames)

    def render_kp(self, x_s, x_d, frame_idx: int = 0) -> np.ndarray:
        """warp -> decode -> putback for given final keypoints (as MotionStitch returns them) on the current
        source (the last prepared / ThreadedTurn image). render_kp(x_s, x_s) = the photo with neutral motion."""
        sdk, si = self.sdk, self.sdk.source_info
        f_3d = sdk.warp_f3d(si["f_s_lst"][frame_idx], x_s, x_d)
        img = sdk.decode_f3d.decode_batch([f_3d])[0] if self.decode_max_batch > 1 else sdk.decode_f3d(f_3d)
        return sdk.putback(si["img_rgb_lst"][frame_idx], img, si["M_c2o_lst"][frame_idx]).copy()

    def _render_batched(self, items, stages: dict) -> np.ndarray:
        """Same as _render, but the decoder runs once for the whole chunk (batched TensorRT engine)."""
        sdk, si = self.sdk, self.sdk.source_info
        feats = []
        for frame_idx, x_d_info, ctrl in items:
            t0 = time.perf_counter()
            x_s, x_d = sdk.motion_stitch(si["x_s_info_lst"][frame_idx], x_d_info, **ctrl)
            t1 = time.perf_counter()
            feats.append(sdk.warp_f3d(si["f_s_lst"][frame_idx], x_s, x_d))
            t2 = time.perf_counter()
            stages["stitch"] += t1 - t0
            stages["warp"] += t2 - t1
        t0 = time.perf_counter()
        imgs = sdk.decode_f3d.decode_batch(feats) if feats else []
        stages["decode"] += time.perf_counter() - t0
        frames = []
        for (frame_idx, _, _), img in zip(items, imgs):
            t0 = time.perf_counter()
            res = sdk.putback(si["img_rgb_lst"][frame_idx], img, si["M_c2o_lst"][frame_idx])
            frames.append(res.copy())
            stages["putback"] += time.perf_counter() - t0
        if not frames:
            h, w = si["img_rgb_lst"][0].shape[:2]
            return np.zeros((0, h, w, 3), np.uint8)
        return np.stack(frames)

    def stream_chunk(self, turn: Turn, slice16k: np.ndarray, last: bool = False, trim: bool = True):
        """Feed one audio slice; returns (frames THWC uint8, audio of those frames, stages in seconds).

        The first call usually returns 0 frames (the first LMDM window only sets d0); last=True flushes the rest.
        trim: drop the frames Ditto makes for the zero padding after the audio (inference.run keeps them)."""
        if turn.ended:
            raise RuntimeError("turn already ended")
        stages = {k: 0.0 for k in STAGES}
        self._sync()
        t0 = time.perf_counter()
        slice16k = np.asarray(slice16k, dtype=np.float32)
        turn.audio.append(slice16k)
        turn.n_in += len(slice16k)
        turn.hub_buf = np.concatenate([turn.hub_buf, slice16k])
        if turn.live:
            turn.live.on_audio(np.concatenate(turn.audio), turn.emitted)
        th = time.perf_counter()
        feat = self._hubert_windows(turn, last)
        stages["hubert"] = time.perf_counter() - th
        items = self._audio2motion(turn, feat, False, stages) if feat is not None else []
        if last:
            items += self._audio2motion(turn, None, True, stages)
            turn.ended = True
        if trim:
            items = items[: max(0, math.ceil(turn.n_in / HOP) - turn.emitted)]
        frames = self._render(items, stages)
        self._sync()
        stages["total"] = time.perf_counter() - t0
        audio = self._frames_audio(turn, len(frames))
        return frames, audio, stages

    def _frames_audio(self, turn: Turn, n: int) -> np.ndarray:
        """Audio that belongs to the next n output frames (frame k = samples [k*640, (k+1)*640) of the input)."""
        allaud = np.concatenate(turn.audio) if turn.audio else np.zeros(0, np.float32)
        s, e = turn.emitted * HOP, (turn.emitted + n) * HOP
        turn.emitted += n
        seg = allaud[s:e]
        return np.pad(seg, (0, (e - s) - len(seg))) if len(seg) < e - s else seg

    # ------------------------------------------------------------------ non-stream path
    def generate_full(self, turn: Turn, audio: np.ndarray):
        """stream_pipeline_offline: whole-audio HuBERT, LMDM over the whole clip, smoothing, then render.
        `turn` must come from prepare(online=False). Returns (frames, {total, hubert, lmdm, render, ...})."""
        from core.atomic_components.condition_handler import _mirror_index
        sdk = self.sdk
        a2m = sdk.audio2motion
        stages = {k: 0.0 for k in STAGES}
        self._sync()
        t0 = time.perf_counter()
        num_f = math.ceil(len(audio) / SR * FPS)
        if turn.live:
            turn.live.on_audio(audio, 0, final=True)
        aud_feat = sdk.wav2feat.wav2feat(audio, sr=SR)
        stages["hubert"] = time.perf_counter() - t0
        t = time.perf_counter()
        aud_cond_all = sdk.condition_handler(aud_feat, 0)
        seq_frames, valid_clip_len = a2m.seq_frames, a2m.valid_clip_len
        num_frames, idx, res_kp_seq = len(aud_cond_all), 0, None
        while idx < num_frames:
            aud_cond = aud_cond_all[idx:idx + seq_frames][None]
            if aud_cond.shape[1] < seq_frames:
                pad = np.stack([aud_cond[:, -1]] * (seq_frames - aud_cond.shape[1]), 1)
                aud_cond = np.concatenate([aud_cond, pad], 1)
            res_kp_seq = a2m(aud_cond, res_kp_seq)
            idx += valid_clip_len
        res_kp_seq = res_kp_seq[:, :num_frames]
        res_kp_seq = a2m._smo(res_kp_seq, 0, res_kp_seq.shape[1])
        x_d_info_list = a2m.cvt_fmt(res_kp_seq)
        stages["lmdm"] = time.perf_counter() - t
        if turn.live:
            turn.live.on_d0_offline(sdk.motion_stitch, x_d_info_list[0])
        items = [(_mirror_index(i, sdk.source_info_frames), x, sdk._get_ctrl_info(i)) for i, x in enumerate(x_d_info_list)]
        frames = self._render(items, stages)
        self._sync()
        stages["total"] = time.perf_counter() - t0
        stages["frames"] = int(num_f)
        return frames, stages

    # ------------------------------------------------------------------ encoding
    def encode_fmp4_chunk(self, frames: np.ndarray, audio16k: np.ndarray | None, out_path, fast: bool = True) -> float:
        """One chunk as fragmented MP4 (h264 + aac) for MediaSource playback; returns seconds.
        audio16k=None: video only (the web UI sends the audio as one continuous track, see ui_server.AudioTrack).
        fast=True: x264 ultrafast/zerolatency (what the UI uses); fast=False: x264 default preset."""
        t0 = time.perf_counter()
        out_path = Path(out_path)
        tmp_v = out_path.with_name(out_path.stem + "_v.mp4")
        tmp_a = out_path.with_name(out_path.stem + ".wav")
        params = ["-bf", "0", "-preset", "ultrafast", "-tune", "zerolatency"] if fast else ["-bf", "0"]
        frames = _even(frames)
        with imageio.get_writer(str(tmp_v), format="mp4", mode="I", fps=self.fps, codec="h264", macro_block_size=1,
                                ffmpeg_params=params + ["-pix_fmt", "yuv420p"], ffmpeg_log_level="error") as w:
            for fr in frames:
                w.append_data(fr)
        flags = ["-movflags", "+empty_moov+default_base_moof+frag_keyframe+omit_tfhd_offset"]
        if audio16k is None:
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(tmp_v), "-c:v", "copy", *flags,
                            str(out_path), "-y"], check=True)
            tmp_v.unlink(missing_ok=True)
            return time.perf_counter() - t0
        import soundfile as sf
        sf.write(str(tmp_a), np.clip(audio16k, -1, 1), self.sr, subtype="PCM_16")
        dur = frames.shape[0] / self.fps
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(tmp_v), "-i", str(tmp_a), "-c:v", "copy",
             "-c:a", "aac", "-b:a", "96k", "-af", "apad", "-t", f"{dur:.6f}", *flags, str(out_path), "-y"],
            check=True,
        )
        tmp_v.unlink(missing_ok=True)
        tmp_a.unlink(missing_ok=True)
        return time.perf_counter() - t0

    def save_mp4(self, frames: np.ndarray, audio16k: np.ndarray, out_path) -> None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            vid, wav = Path(td) / "v.mp4", Path(td) / "a.wav"
            with imageio.get_writer(str(vid), fps=self.fps, codec="libx264", quality=8, macro_block_size=1,
                                    ffmpeg_params=["-pix_fmt", "yuv420p"], ffmpeg_log_level="error") as w:
                for fr in _even(frames):
                    w.append_data(fr)
            import soundfile as sf
            sf.write(str(wav), audio16k, self.sr)
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(vid), "-i", str(wav),
                 "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(out_path)],
                check=True,
            )


def _batched_decode_worker(sdk) -> None:
    """Drop-in for StreamSDK._decode_f3d_worker: takes the first queued frame (waiting like Ditto does), then every
    frame already waiting, up to the decoder's max batch, and decodes them in one call. Order is kept; the end marker
    (None) is passed on after the frames before it."""
    import queue
    dec = sdk.decode_f3d
    mb = getattr(dec, "max_batch", 1)
    while not sdk.stop_event.is_set():
        try:
            item = sdk.decode_f3d_queue.get(timeout=1)
        except queue.Empty:
            continue
        items = [item]
        while item is not None and len(items) < mb:
            try:
                item = sdk.decode_f3d_queue.get_nowait()
            except queue.Empty:
                break
            items.append(item)
        end = items[-1] is None
        frames = [it for it in items if it is not None]
        if frames:
            imgs = dec.decode_batch([f_3d for _, f_3d in frames]) if mb > 1 else [dec(f) for _, f in frames]
            for (frame_idx, _), img in zip(frames, imgs):
                sdk.putback_queue.put([frame_idx, img])
        if end:
            sdk.putback_queue.put(None)
            break


def _load_trt_plugins() -> None:
    """The warp network's 3-D grid_sample is a TensorRT plugin (shipped next to the ONNX models). Engines built
    with scripts/cvt_onnx_to_trt.py need it registered before they are deserialized; loading it is harmless otherwise."""
    import ctypes

    import tensorrt  # noqa: F401  first: with pip's TensorRT, libnvinfer.so.8 (which the plugin links) is only found
    #                  once `import tensorrt` has loaded it from the tensorrt_libs package
    for p in (os.environ.get("DITTO_TRT_PLUGIN"), CKPT / "ditto_onnx" / "libgrid_sample_3d_plugin.so"):
        if p and Path(p).is_file():
            ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
            return


class _CachedRegistrar:
    """Avatar registration (face detection, landmarks, appearance features) once per photo + options."""

    def __init__(self, reg, max_items: int = 16):
        self.reg, self.max_items, self.cache = reg, max_items, {}

    def __call__(self, source_path, **kw):
        key = (hashlib.md5(Path(source_path).read_bytes()).hexdigest(), tuple(sorted(kw.items())))
        if key not in self.cache:
            if len(self.cache) >= self.max_items:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = self.reg(source_path, **kw)
        return self.cache[key]

    def __getattr__(self, name):
        return getattr(self.reg, name)


class _StitchProxy:
    """Stands in for StreamSDK.motion_stitch when liveliness is on: sets the 'relax' offset the moment d0 exists (in
    threaded mode Ditto's audio2motion thread sets it) and lets liveliness adjust each frame's motion (c4 head gain)
    before MotionStitch runs. Everything else is forwarded unchanged.
    kp_hook(i, x_s, x_d) -> x_d (optional): sees the final keypoints of frame i after MotionStitch (what warp gets)
    and may record or replace them; with render_kp() this renders any keypoints (idle bridges, reference frame)."""

    def __init__(self, ms, live, kp_hook=None):
        object.__setattr__(self, "_ms", ms)
        object.__setattr__(self, "_live", live)
        object.__setattr__(self, "_relaxed", False)
        object.__setattr__(self, "_hook", kp_hook)
        object.__setattr__(self, "_n", 0)

    def __call__(self, x_s_info, x_d_info, **kw):
        if self._live is not None:
            x_d_info = self._live.pre_stitch(self._ms, x_s_info, x_d_info)
            if not self._relaxed and self._ms.d0 is not None:
                self._live.on_d0(self._ms)
                object.__setattr__(self, "_relaxed", True)
        out = self._ms(x_s_info, x_d_info, **kw)
        if self._hook is None:
            return out
        x_s, x_d = out
        x_d = self._hook(self._n, x_s, x_d)
        object.__setattr__(self, "_n", self._n + 1)
        return x_s, x_d

    def __getattr__(self, name):
        return getattr(self._ms, name)

    def __setattr__(self, name, value):
        setattr(self._ms, name, value)


class ThreadedTurn:
    """One utterance through Ditto's own 6-thread online StreamSDK (stages run concurrently, as Ditto ships it).

    feed(slice, last) pushes HuBERT windows exactly like inference.run(online) via SDK.run_chunk; frames are collected
    by a writer stand-in and read with take(). This is the fastest streaming path, but has no per-stage timing."""

    def __init__(self, runner: "DittoRunner", image, size=None, live_seed=None, kp_hook=None):
        import queue
        import threading
        self.r, sdk = runner, runner.sdk
        self.sdk = sdk
        self.q: queue.Queue = queue.Queue()
        self._aud = np.zeros(SR * 30, dtype=np.float32)  # all audio fed so far = _aud[:n_in] (grows by doubling)
        self.n_in = 0
        self.emitted = 0  # frames handed out by take()
        self.produced = 0  # frames written by Ditto
        self.ended = False
        self.closed = threading.Event()
        self.done = False  # end-of-stream marker seen
        self.error = None
        live = None
        extra = {}
        if runner.liveliness:
            from liveliness import Liveliness
            live = Liveliness(seed=zlib.crc32((live_seed or str(image)).encode()), **runner.liveliness)
            extra.update(live.setup_kwargs())
        self.live = live
        seed_everything(runner.seed)
        t0 = time.perf_counter()
        sdk.motion_stitch = getattr(sdk.motion_stitch, "_ms", sdk.motion_stitch)  # undo a previous proxy
        sdk.setup(str(image), str(BENCH / "runtime" / "_threaded.mp4"), emo=runner.emo, online_mode=True,
                  overlap_v2=runner.overlap, sampling_timesteps=runner.steps, max_size=int(size or runner.max_size),
                  smo_k_d=runner.smo_k_d, **extra)
        sdk.writer.close()
        Path(sdk.tmp_output_path).unlink(missing_ok=True)
        sdk.writer_pbar.disable = True
        turn = self

        class _Tap:
            def __call__(self, img, fmt="rgb"):
                turn.produced += 1
                turn.q.put((img.copy(), time.perf_counter()))

            def close(self):
                pass

        sdk.writer = _Tap()
        if live:
            live.attach(sdk.motion_stitch, sdk.source_info)
        if live or kp_hook:
            sdk.motion_stitch = _StitchProxy(sdk.motion_stitch, live, kp_hook)
        self.prepare_s = time.perf_counter() - t0
        self.hub_buf = np.zeros(CHUNKSIZE[0] * HOP, dtype=np.float32)
        self.hub_off = self.hub_pos = 0

    def feed(self, slice16k: np.ndarray, last: bool = False) -> None:
        """Push audio; HuBERT runs here (in the caller's thread, as in StreamSDK.run_chunk), the rest in Ditto's threads."""
        slice16k = np.asarray(slice16k, dtype=np.float32)
        if self.n_in + len(slice16k) > len(self._aud):
            self._aud = np.concatenate([self._aud, np.zeros(max(len(self._aud), len(slice16k)), np.float32)])
        self._aud[self.n_in:self.n_in + len(slice16k)] = slice16k
        self.n_in += len(slice16k)
        self.hub_buf = np.concatenate([self.hub_buf, slice16k])
        total = self.hub_off + len(self.hub_buf)
        # Blink schedule: only when a HuBERT window will run (no frame can come out before that). Small pieces
        # (e.g. 20 ms packets) then cost the same as 0.4 s ones instead of recomputing on every call.
        if self.live and (total >= self.hub_pos + SPLIT_LEN or (last and self.hub_pos < total)):
            self.live.on_audio(self._aud[:self.n_in], self.produced)
        while True:
            s = self.hub_pos
            if s + SPLIT_LEN <= total:
                win = self.hub_buf[s - self.hub_off: s - self.hub_off + SPLIT_LEN]
            elif last and s < total:
                win = np.pad(self.hub_buf[s - self.hub_off:], (0, SPLIT_LEN - (total - s)))
            else:
                break
            self.sdk.run_chunk(win, CHUNKSIZE)
            self.hub_pos += HUB_STEP
        drop = self.hub_pos - self.hub_off
        if drop > 0:
            self.hub_buf, self.hub_off = self.hub_buf[drop:], self.hub_off + drop
        if last:
            self.ended = True
            import threading

            def _close():
                try:
                    self.sdk.close()
                except Exception as e:  # noqa: BLE001
                    self.error = e
                finally:
                    self.closed.set()
                    self.q.put(None)

            threading.Thread(target=_close, daemon=True).start()

    @property
    def n_frames(self) -> int:
        """Frames that belong to the audio (Ditto also renders a few for the zero padding; those are dropped)."""
        return math.ceil(self.n_in / HOP)

    def take(self, n: int, timeout: float | None = None):
        """Block until n frames (or the end) are available; returns (frames, audio, frame_times). Empty = finished."""
        import queue
        frames, times = [], []
        deadline = None if timeout is None else time.perf_counter() + timeout
        while len(frames) < n:
            if self.done or (self.ended and self.emitted + len(frames) >= self.n_frames):
                break
            try:
                left = None if deadline is None else max(0.0, deadline - time.perf_counter())
                item = self.q.get(timeout=left)
            except queue.Empty:
                break
            if item is None:
                self.done = True
                if self.error:
                    raise self.error
                break
            frames.append(item[0])
            times.append(item[1])
        if self.ended:  # drop frames rendered for the trailing zero padding
            keep = max(0, self.n_frames - self.emitted)
            frames, times = frames[:keep], times[:keep]
        s, e = self.emitted * HOP, (self.emitted + len(frames)) * HOP
        seg = self._aud[s:min(e, self.n_in)].copy()
        if len(seg) < e - s:
            seg = np.pad(seg, (0, e - s - len(seg)))
        self.emitted += len(frames)
        return (np.stack(frames) if frames else None), seg, times

    def abort(self) -> None:
        """Stop early (client went away): end the audio so Ditto's threads finish, then wait for them."""
        if not self.ended:
            self.feed(np.zeros(0, np.float32), last=True)
        self.finish()

    def finish(self) -> None:
        """Wait for Ditto's threads to stop (after the last feed) and restore the SDK."""
        import queue
        self.closed.wait()
        while True:  # drain, so a later turn starts clean
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.sdk.motion_stitch = getattr(self.sdk.motion_stitch, "_ms", self.sdk.motion_stitch)
        if self.error:
            raise self.error


def _even(frames: np.ndarray) -> np.ndarray:
    """yuv420p needs even width/height: drop the last row/column if needed."""
    h, w = frames.shape[1:3]
    return frames[:, : h - h % 2, : w - w % 2]
