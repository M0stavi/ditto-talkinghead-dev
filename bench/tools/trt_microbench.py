"""TensorRT micro-benchmark: how much of warp/decode time is the model and how much is call overhead.

Plan step 1 (plan_batched_engines.md). Each engine (and the per-frame warp -> decode chain) is timed three ways:
  A  today:   core.utils.tensorrt_utils.TRTWrapper.setup() + infer() + output .copy(), exactly as
              core/models/{warp_network,decoder,stitch_network}.py call it (cudaFree/cudaMalloc of every buffer,
              synchronous pageable copies of every input and output).
  B  GPU only: buffers allocated once (torch CUDA tensors), addresses set once, only execute_async_v3 + sync.
  C  needed:  B + copying inputs in from pinned host memory and the output back to pinned host memory.
              For the chain, C is what the planned fast path does: feature_3d stays on the GPU (once per avatar),
              only the two keypoint arrays go up, warp's output feeds the decoder on the GPU, only the image comes back.
waste = A - C is what step 2 (bench/trt_fast.py) can remove without rebuilding engines.

Usage (4090 server, venv active, CUDA_VISIBLE_DEVICES=0):
  python bench/tools/trt_microbench.py [--iters 50 --warmup 10] [--trt_dir ditto_trt_Ampere_Plus] [--json bench/results/microbench/g4090.json]
The GPU is shared, so medians are reported (and p90 to show the noise). Runs ~1 min, needs ~1.5 GB GPU memory.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "checkpoints"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tensorrt as trt  # noqa: E402  (first: pip TensorRT loads libnvinfer.so.8, which the plugin links against)
import torch  # noqa: E402

for _p in (os.environ.get("DITTO_TRT_PLUGIN"), CKPT / "ditto_onnx" / "libgrid_sample_3d_plugin.so"):
    if _p and Path(_p).is_file():
        ctypes.CDLL(str(_p), mode=ctypes.RTLD_GLOBAL)

from core.utils.tensorrt_utils import TRTWrapper  # noqa: E402

TORCH_DTYPE = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32,
               trt.int8: torch.int8, trt.bool: torch.bool}
ENGINES = {"warp": "warp_network_fp16.engine", "decoder": "decoder_fp16.engine", "stitch": "stitch_network_fp16.engine"}


# ---------------------------------------------------------------------------------------------- helpers
def io_names(engine):
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    ins = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
    outs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
    return ins, outs


def fixed_shape(engine, name):
    shape = tuple(engine.get_tensor_shape(name))
    if -1 in shape:  # dynamic engine: use the profile's opt shape
        shape = tuple(engine.get_tensor_profile_shape(name, 0)[1])
    return shape


def make_inputs(engine, rng):
    """Random inputs with the engine's shapes/dtypes. Keypoints are small (like real ones) so grid_sample stays in range."""
    ins, _ = io_names(engine)
    data = {}
    for n in ins:
        shape = fixed_shape(engine, n)
        scale = 0.1 if n.startswith("kp") else 1.0
        data[n] = (rng.standard_normal(shape) * scale).astype(trt.nptype(engine.get_tensor_dtype(n)))
    return data


class Resident:
    """Mode B/C runner: one execution context, device buffers allocated once, addresses bound once."""

    def __init__(self, engine, stream: torch.cuda.Stream):
        self.engine, self.stream = engine, stream
        self.ctx = engine.create_execution_context()
        self.ins, self.outs = io_names(engine)
        self.dev, self.host = {}, {}
        for n in self.ins + self.outs:
            shape, dt = fixed_shape(engine, n), TORCH_DTYPE[engine.get_tensor_dtype(n)]
            if n in self.ins and -1 in tuple(engine.get_tensor_shape(n)):
                self.ctx.set_input_shape(n, shape)
            self.dev[n] = torch.empty(shape, dtype=dt, device="cuda")
            self.host[n] = torch.empty(shape, dtype=dt, pin_memory=True)
            self.ctx.set_tensor_address(n, self.dev[n].data_ptr())

    def bind(self, name, tensor):
        """Point an input at another device tensor (used to feed warp's output straight into the decoder)."""
        self.dev[name] = tensor
        self.ctx.set_tensor_address(name, tensor.data_ptr())

    def load(self, data: dict):
        for n, a in data.items():
            self.host[n].copy_(torch.from_numpy(a))
            self.dev[n].copy_(self.host[n])
        torch.cuda.synchronize()

    def upload(self, names):
        for n in names:
            self.dev[n].copy_(self.host[n], non_blocking=True)

    def execute(self):
        if not self.ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("execute_async_v3 failed")

    def download(self, names):
        for n in names:
            self.host[n].copy_(self.dev[n], non_blocking=True)


def timed(fn, warmup: int, iters: int, sync) -> dict:
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return {"median": statistics.median(ts), "p90": ts[int(0.9 * (len(ts) - 1))], "min": ts[0]}


# ---------------------------------------------------------------------------------------------- benchmarks
def bench_engine(name, path, args, rng, stream) -> dict:
    wrapper = TRTWrapper(str(path))
    data = make_inputs(wrapper.engine, rng)
    out_name = io_names(wrapper.engine)[1][0]

    def run_a():
        wrapper.setup(data)
        wrapper.infer()
        return wrapper.buffer[out_name][0].copy()

    res = Resident(wrapper.engine, stream)
    res.load(data)

    def run_b():
        with torch.cuda.stream(stream):
            res.execute()

    def run_c():
        with torch.cuda.stream(stream):
            res.upload(res.ins)
            res.execute()
            res.download(res.outs)

    sync = stream.synchronize
    a = timed(run_a, args.warmup, args.iters, torch.cuda.synchronize)
    b = timed(run_b, args.warmup, args.iters, sync)
    c = timed(run_c, args.warmup, args.iters, sync)

    ref = run_a()
    run_c(); sync()
    diff = float(np.abs(ref.astype(np.float32) - res.host[out_name].float().numpy()).max())
    return {"name": name, "A": a, "B": b, "C": c, "max_abs_diff_A_vs_C": diff}


def bench_chain(dirpath, args, rng, stream) -> dict:
    """Per-frame warp -> decode, the way stitch/warp/decode run for every video frame."""
    warp_w = TRTWrapper(str(dirpath / ENGINES["warp"]))
    dec_w = TRTWrapper(str(dirpath / ENGINES["decoder"]))
    data = make_inputs(warp_w.engine, rng)

    def run_a():  # today: core/models/warp_network.py then core/models/decoder.py
        warp_w.setup(data)
        warp_w.infer()
        feat = warp_w.buffer["out"][0].copy()
        dec_w.setup({"feature": feat})
        dec_w.infer()
        return dec_w.buffer["output"][0].copy()

    warp, dec = Resident(warp_w.engine, stream), Resident(dec_w.engine, stream)
    warp.load(data)
    same = (warp.dev["out"].shape == dec.dev["feature"].shape and warp.dev["out"].dtype == dec.dev["feature"].dtype)
    if same:
        dec.bind("feature", warp.dev["out"])  # zero-copy hand-over on the GPU

    def gpu_chain():
        warp.execute()
        if not same:
            dec.dev["feature"].copy_(warp.dev["out"].to(dec.dev["feature"].dtype).view_as(dec.dev["feature"]),
                                     non_blocking=True)
        dec.execute()

    def run_b():
        with torch.cuda.stream(stream):
            gpu_chain()

    def run_c():  # feature_3d stays resident; only keypoints up, only the image down
        with torch.cuda.stream(stream):
            warp.upload(["kp_source", "kp_driving"])
            gpu_chain()
            dec.download(["output"])

    sync = stream.synchronize
    a = timed(run_a, args.warmup, args.iters, torch.cuda.synchronize)
    b = timed(run_b, args.warmup, args.iters, sync)
    c = timed(run_c, args.warmup, args.iters, sync)

    ref = run_a()
    run_c(); sync()
    diff = float(np.abs(ref.astype(np.float32) - dec.host["output"].float().numpy()).max())
    return {"name": "warp+decode (per frame)", "A": a, "B": b, "C": c, "max_abs_diff_A_vs_C": diff,
            "zero_copy_handover": same}


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trt_dir", default=os.environ.get("DITTO_TRT_DIR", "ditto_trt_Ampere_Plus"),
                    help="folder under checkpoints/ (default: $DITTO_TRT_DIR or ditto_trt_Ampere_Plus)")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--chunk_frames", type=int, default=10, help="frames per chunk, for the per-chunk estimate")
    ap.add_argument("--json", default=None, help="also save the numbers to this JSON file (keep it out of bench/results/*.json: make_report and the UI read those as benchmark runs)")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available (this benchmark is for the 4090 server)")
    dirpath = CKPT / args.trt_dir
    for f in ENGINES.values():
        if not (dirpath / f).is_file():
            sys.exit(f"missing engine: {dirpath / f}")

    print(f"GPU: {torch.cuda.get_device_name(0)} | TensorRT {trt.__version__} | engines: {dirpath}")
    print(f"warmup {args.warmup}, timed {args.iters} calls per mode; times in ms per call (median, p90 in brackets)\n")
    rng = np.random.default_rng(0)
    stream = torch.cuda.Stream()

    rows = [bench_engine(k, dirpath / ENGINES[k], args, rng, stream) for k in ("warp", "decoder", "stitch")]
    rows.append(bench_chain(dirpath, args, rng, stream))

    hdr = f"{'engine':<24} {'A today':>16} {'B GPU only':>16} {'C needed copies':>16} {'waste A-C':>10} {'waste %':>8} {'max|A-C|':>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        a, b, c = r["A"]["median"], r["B"]["median"], r["C"]["median"]
        r["waste_ms"], r["waste_pct"] = a - c, 100 * (a - c) / a
        cell = lambda m: f"{m['median']:7.2f} ({m['p90']:6.2f})"  # noqa: E731
        print(f"{r['name']:<24} {cell(r['A']):>16} {cell(r['B']):>16} {cell(r['C']):>16} "
              f"{r['waste_ms']:10.2f} {r['waste_pct']:7.1f}% {r['max_abs_diff_A_vs_C']:9.2g}")

    chain = rows[-1]
    n = args.chunk_frames
    print(f"\nper chunk of {n} frames (warp+decode): today {chain['A']['median'] * n:.0f} ms -> "
          f"fast path {chain['C']['median'] * n:.0f} ms (saves {chain['waste_ms'] * n:.0f} ms; "
          f"chunk audio = {n / 25 * 1000:.0f} ms)")
    print(f"zero-copy warp->decoder hand-over: {'yes' if chain['zero_copy_handover'] else 'no (one GPU copy)'}")
    verdict = "worth it -> do step 2" if chain["waste_pct"] >= 20 else "small -> skip to step 4 (batching)"
    print(f"decision (threshold 20% of A on warp+decode): waste {chain['waste_pct']:.0f}% -> {verdict}")
    if max(r["max_abs_diff_A_vs_C"] for r in rows) > 1e-2:
        print("WARNING: A and C outputs differ more than expected; check before using the fast path")

    if args.json:
        out = {"gpu": torch.cuda.get_device_name(0), "tensorrt": trt.__version__, "trt_dir": args.trt_dir,
               "iters": args.iters, "warmup": args.warmup, "rows": rows}
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=2))
        print(f"saved {args.json}")


if __name__ == "__main__":
    main()
