"""TensorRT fast path (bench/trt_fast.py) vs Ditto's own TRTWrapper calls: same seed, avatar and audio.

    python bench/tests/test_trt_fast.py [--audio bench/audio/male_4a84e0cc.wav] [--seconds 3]
    DITTO_TRT_DIR=ditto_trt_batched python bench/tests/test_trt_fast.py --ref_dir ditto_trt_Ampere_Plus

Renders the clip with the stepwise runner twice (fast path on, then off) and compares the frames; with the same
engines they should be identical (a batched decoder may differ by float rounding). Also prints warp/decode ms per frame.
--ref_dir: afterwards also render with Ditto's own path on another engine folder (e.g. the shipped batch-1 engines)
and compare: a rebuilt fp16 engine picks other kernels, so small differences are expected; limit mean |diff| < 1.0.
Prints TRT FAST OK on success.
"""
import argparse
import gc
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


def compare(name, a, b, limit) -> bool:
    n = min(len(a), len(b))
    d = np.abs(a[:n].astype(np.int16) - b[:n].astype(np.int16))
    print(f"[{name}] frames {len(a)} vs {len(b)} | mean |diff| {d.mean():.4f} (limit {limit}) | "
          f"p99.9 {np.percentile(d, 99.9):.0f} | max {d.max()} | identical frames {sum(int((x == 0).all()) for x in d)}/{n}")
    return len(a) == len(b) and d.mean() < limit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default=str(BENCH / "audio/male_4a84e0cc.wav"))
    ap.add_argument("--image", default=str(ditto_core.DEFAULT_IMAGE))
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--ref_dir", default=None, help="also compare with Ditto's own path on this engine folder")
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

    ok = compare("fast vs core (same engines)", fast, core, 0.5)
    print(f"ms per frame  warp: core {t_core['warp']:.2f} -> fast {t_fast['warp']:.2f} | "
          f"decode: core {t_core['decode']:.2f} -> fast {t_fast['decode']:.2f}"
          f" | decoder batch {r.decode_max_batch}")

    if args.ref_dir:
        import torch
        del r
        gc.collect()
        torch.cuda.empty_cache()
        cfg_name, _ = ditto_core.BACKENDS["trt"]
        ditto_core.BACKENDS["trt"] = (cfg_name, args.ref_dir)
        ref_runner = DittoRunner(backend="trt")
        ref_runner.set_trt_fast(False)
        ref, t_ref = render(ref_runner, args.image, audio, n_f)
        ok &= compare(f"fast vs {args.ref_dir} (Ditto's own path)", fast, ref, 1.0)
        print(f"ms per frame  {args.ref_dir}: warp {t_ref['warp']:.2f}, decode {t_ref['decode']:.2f}")
    print("TRT FAST OK" if ok else "TRT FAST FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
