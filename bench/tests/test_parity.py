"""Parity: DittoRunner (synchronous, instrumented) vs Ditto's own threaded pipelines, same seed and inputs.

    python bench/tests/test_parity.py [--audio bench/audio/male_4a84e0cc.wav] [--seconds 3] [--mode stream|nonstream|both]
                                      [--backend pytorch|trt]

stream    : stream_pipeline_online.StreamSDK fed like inference.run (online kwargs) vs DittoRunner.stream_chunk
nonstream : stream_pipeline_offline.StreamSDK (inference.run offline)          vs DittoRunner.generate_full
Frames are captured from the SDK's writer (no video encoding), so they should match exactly.
"""
import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import ditto_core  # noqa: E402
import numpy as np  # noqa: E402
from ditto_core import BENCH, CHUNKSIZE, HOP, DittoRunner, seed_everything  # noqa: E402


class Collect:
    def __init__(self):
        self.frames = []

    def __call__(self, img, fmt="rgb"):
        self.frames.append(img.copy())

    def close(self):
        pass


def upstream(sdk, image, audio, setup_kwargs, online):
    seed_everything(42)
    sdk.setup(image, "/tmp/_parity_unused.mp4", **setup_kwargs)
    sdk.writer.close()
    col = Collect()
    sdk.writer = col
    sdk.setup_Nd(N_d=math.ceil(len(audio) / 16000 * 25))
    if online:
        a = np.concatenate([np.zeros((CHUNKSIZE[0] * HOP,), dtype=np.float32), audio], 0)
        split_len = int(sum(CHUNKSIZE) * 0.04 * 16000) + 80
        for i in range(0, len(a), CHUNKSIZE[1] * HOP):
            c = a[i:i + split_len]
            if len(c) < split_len:
                c = np.pad(c, (0, split_len - len(c)))
            sdk.run_chunk(c, CHUNKSIZE)
    else:
        sdk.audio2motion_queue.put(sdk.wav2feat.wav2feat(audio))
    sdk.close()
    return np.stack(col.frames)


def compare(name, a, b):
    n = min(len(a), len(b))
    d = np.abs(a[:n].astype(np.int16) - b[:n].astype(np.int16))
    print(f"[{name}] frames upstream {len(a)} vs runner {len(b)} | mean |diff| {d.mean():.4f} | max {d.max()} | "
          f"identical frames {sum(int((x == 0).all()) for x in d)}/{n}", flush=True)
    return len(a) == len(b) and d.mean() < 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default=str(BENCH / "audio/male_4a84e0cc.wav"))
    ap.add_argument("--image", default=str(ditto_core.DEFAULT_IMAGE))
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--mode", default="both", choices=["stream", "nonstream", "both"])
    ap.add_argument("--backend", default="pytorch", choices=list(ditto_core.BACKENDS))
    args = ap.parse_args()

    r = DittoRunner(backend=args.backend)  # online 10 steps / overlap 70, offline 50 / 10, emo 4, seed 42
    audio = r.load_audio(args.audio)[: int(args.seconds * 16000)]
    n_f = math.ceil(len(audio) / 16000 * 25)
    ok = True
    if args.mode in ("stream", "both"):
        up = upstream(r.sdk, args.image, audio, {"emo": 4, "online_mode": True, "overlap_v2": 70, "sampling_timesteps": 10}, True)
        turn, _ = r.prepare(args.image, n_frames=n_f)
        out = []
        sl = r.split_slices(audio)
        for k, s in enumerate(sl):
            f, _, _ = r.stream_chunk(turn, s, last=k == len(sl) - 1, trim=False)
            out.append(f)
        ok &= compare("stream", up, np.concatenate(out))
    if args.mode in ("nonstream", "both"):
        from stream_pipeline_offline import StreamSDK as Offline
        off = Offline.__new__(Offline)  # share the loaded models
        off.__dict__.update({k: getattr(r.sdk, k) for k in ("default_kwargs", "avatar_registrar", "condition_handler",
                                                            "audio2motion", "motion_stitch", "warp_f3d", "decode_f3d",
                                                            "putback", "wav2feat")})
        # explicit offline settings: the TensorRT cfg (v0.4_hubert_cfg_trt_online.pkl) defaults to the online ones
        # (10 steps / overlap 70), which generate_full does not use; the PyTorch cfg's defaults are already 50 / 10
        up = upstream(off, args.image, audio, {"emo": 4, "online_mode": False, "overlap_v2": r.ns_overlap,
                                               "sampling_timesteps": r.ns_steps}, False)
        turn, _ = r.prepare(args.image, online=False, n_frames=n_f)
        f, _ = r.generate_full(turn, audio)
        ok &= compare("nonstream", up, f)
    print("PARITY OK" if ok else "PARITY FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
