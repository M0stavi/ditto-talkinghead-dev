"""TensorRT fast path (bench/trt_fast.py) vs Ditto's own TRTWrapper calls: same seed, avatar and audio.

    python bench/tests/test_trt_fast.py [--audio bench/audio/male_4a84e0cc.wav] [--seconds 3]

Renders the clip with the stepwise runner twice (fast path on, then off) and compares the frames; they should be
identical. Also prints warp/decode ms per frame for both. Prints TRT FAST OK on success.
"""
import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import ditto_core  # noqa: E402
import numpy as np  # noqa: E402
from ditto_core import BENCH, DittoRunner  # noqa: E402


def render(r, image, audio, n_f):
    turn, _ = r.prepare(image, n_frames=n_f)
    out, st = [], {"warp": 0.0, "decode": 0.0}
    sl = r.split_slices(audio)
    for k, s in enumerate(sl):
        f, _, stages = r.stream_chunk(turn, s, last=k == len(sl) - 1, trim=False)
        out.append(f)
        for key in st:
            st[key] += stages[key]
    frames = np.concatenate(out)
    return frames, {k: 1000 * v / max(1, len(frames)) for k, v in st.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default=str(BENCH / "audio/male_4a84e0cc.wav"))
    ap.add_argument("--image", default=str(ditto_core.DEFAULT_IMAGE))
    ap.add_argument("--seconds", type=float, default=3.0)
    args = ap.parse_args()

    r = DittoRunner(backend="trt")
    r.set_trt_fast(True)
    audio = r.load_audio(args.audio)[: int(args.seconds * 16000)]
    n_f = math.ceil(len(audio) / 16000 * 25)

    render(r, args.image, audio, n_f)  # warm-up (engines, allocator, avatar cache)
    fast, t_fast = render(r, args.image, audio, n_f)
    r.set_trt_fast(False)
    core, t_core = render(r, args.image, audio, n_f)
    r.set_trt_fast(True)

    n = min(len(fast), len(core))
    d = np.abs(fast[:n].astype(np.int16) - core[:n].astype(np.int16))
    print(f"frames fast {len(fast)} vs core {len(core)} | mean |diff| {d.mean():.4f} | max {d.max()} | "
          f"identical frames {sum(int((x == 0).all()) for x in d)}/{n}")
    print(f"ms per frame  warp: core {t_core['warp']:.2f} -> fast {t_fast['warp']:.2f} | "
          f"decode: core {t_core['decode']:.2f} -> fast {t_fast['decode']:.2f}")
    ok = len(fast) == len(core) and d.mean() < 0.5
    print("TRT FAST OK" if ok else "TRT FAST FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
