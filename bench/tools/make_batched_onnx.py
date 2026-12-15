"""Make a batch-size-variable copy of a Ditto ONNX model and check it (plan step 4).

The shipped ONNX models (checkpoints/ditto_onnx/) have batch size fixed at 1. This tool sets the first dimension of
every graph input and output to a named variable `batch`, drops the stored intermediate shapes (they all say batch 1),
runs onnx.checker, saves the result, and then checks with onnxruntime that one batched run equals N single runs.

    python bench/tools/make_batched_onnx.py                       # decoder: ditto_onnx/decoder.onnx -> ditto_onnx_batched/
    python bench/tools/make_batched_onnx.py --model warp_network_ori --check_batch 4

Resize nodes with fixed output sizes (decoder.onnx has four: the SPADE condition map resized to [1, 256, H, W]) are
rewritten to the equivalent scale factors, so they work for any batch. Anything else that hard-codes batch 1 is not
fixed here.
The warp network is not: its Reshape constants say 1 and 22 (= batch x 22); the tool lists such Reshape nodes and
stops unless --force (plan step 5 handles warp separately).
Next, build the engine with polygraphy (command printed at the end).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "checkpoints" / "ditto_onnx"
DST_DIR = ROOT / "checkpoints" / "ditto_onnx_batched"


def fixed_batch_reshapes(graph) -> list[str]:
    """Reshape nodes whose target shape is a constant: they may hard-code batch 1 (or a multiple of it)."""
    consts = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    for n in graph.node:
        if n.op_type == "Constant" and n.attribute and n.attribute[0].name == "value":
            consts[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    found = []
    for n in graph.node:
        if n.op_type in ("Reshape", "Expand", "Tile") and len(n.input) > 1 and n.input[1] in consts:
            v = consts[n.input[1]]
            if v.ndim == 1 and v.size and int(v[0]) > 0:
                found.append(f"{n.op_type} {n.name}: {v.tolist()}")
    return found


def resize_sizes_to_scales(model) -> int:
    """Resize nodes with a constant `sizes` input (e.g. [1, 256, 64, 64]) fix the batch at 1. Replace `sizes` with the
    equivalent `scales` (sizes / input shape), which work for any batch. Returns the number of nodes changed."""
    g = model.graph
    shapes = {}
    for vi in list(onnx.shape_inference.infer_shapes(model).graph.value_info) + list(g.input):
        shapes[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    consts = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    for n in g.node:
        if n.op_type == "Constant" and n.attribute and n.attribute[0].name == "value":
            consts[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    changed = 0
    for n in g.node:
        if n.op_type != "Resize" or len(n.input) < 4 or n.input[3] not in consts:
            continue
        sizes, in_shape = consts[n.input[3]].astype(np.float64), shapes.get(n.input[0])
        if not in_shape or 0 in in_shape or len(in_shape) != len(sizes):
            sys.exit(f"Resize {n.name}: input shape unknown, cannot convert sizes {sizes.tolist()} to scales")
        scales = (sizes / np.asarray(in_shape, np.float64)).astype(np.float32)
        name = f"{n.name}/scales_batched"
        g.initializer.append(numpy_helper.from_array(scales, name))
        n.input[2] = name
        del n.input[3]
        print(f"  Resize {n.name}: sizes {sizes.astype(int).tolist()} -> scales {scales.tolist()}")
        changed += 1
    return changed


def make_batched(src: Path, dst: Path, force: bool) -> None:
    model = onnx.load(str(src))
    n_resize = resize_sizes_to_scales(model)
    if n_resize:
        print(f"converted {n_resize} Resize node(s) from fixed sizes to scales")
    g = model.graph
    risky = fixed_batch_reshapes(g)
    if risky:
        print("shape constants with a fixed first dimension (batch may be hard-coded):")
        for r in risky:
            print("  ", r)
        if not force:
            sys.exit("stopping: a plain batch-dimension edit is not enough for this model (use --force to try anyway)")
    for t in list(g.input) + list(g.output):
        dim0 = t.type.tensor_type.shape.dim[0]
        dim0.ClearField("dim_value")
        dim0.dim_param = "batch"
    del g.value_info[:]  # stored intermediate shapes all say batch 1
    onnx.checker.check_model(model)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    print(f"saved {dst}  ({dst.stat().st_size / 1e6:.1f} MB)")
    for t in list(model.graph.input) + list(model.graph.output):
        print(f"  {t.name}: {[d.dim_param or d.dim_value for d in t.type.tensor_type.shape.dim]}")


def check(src: Path, dst: Path, batch: int, provider: str, tol: float) -> bool:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    one = ort.InferenceSession(str(src), opts, providers=[provider])
    many = ort.InferenceSession(str(dst), opts, providers=[provider])
    rng = np.random.default_rng(0)
    feeds = {}
    for i in one.get_inputs():
        shape = [batch] + [int(d) for d in i.shape[1:]]
        scale = 0.1 if i.name.startswith("kp") else 1.0
        feeds[i.name] = (rng.standard_normal(shape) * scale).astype(np.float32)

    t0 = time.perf_counter()
    batched = many.run(None, feeds)
    t1 = time.perf_counter()
    single = [one.run(None, {k: v[b:b + 1] for k, v in feeds.items()}) for b in range(batch)]
    t2 = time.perf_counter()
    ok = True
    for k, o in enumerate(one.get_outputs()):
        ref = np.concatenate([s[k] for s in single])
        diff = float(np.abs(batched[k] - ref).max())
        print(f"  {o.name}: batched {batched[k].shape} vs {batch} x batch 1 | max |diff| {diff:.2e} (limit {tol:.0e})")
        ok &= batched[k].shape == ref.shape and diff < tol
    print(f"  onnxruntime {provider}: batch {batch} {1000 * (t1 - t0):.0f} ms, {batch} single runs {1000 * (t2 - t1):.0f} ms")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="decoder", help="model name in checkpoints/ditto_onnx/ (without .onnx)")
    ap.add_argument("--src", default=None, help="input .onnx (default: checkpoints/ditto_onnx/<model>.onnx)")
    ap.add_argument("--dst", default=None, help="output .onnx (default: checkpoints/ditto_onnx_batched/<model>.onnx)")
    ap.add_argument("--check_batch", type=int, default=4, help="batch size for the onnxruntime check (0 = skip)")
    ap.add_argument("--provider", default="CPUExecutionProvider",
                    help="onnxruntime provider for the check (CPU is exact and needs no GPU memory)")
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="max allowed |batched - single| in the check (outputs are 0..1; float rounding gives ~1e-4)")
    ap.add_argument("--force", action="store_true", help="edit even if shape constants may hard-code batch 1")
    args = ap.parse_args()

    src = Path(args.src) if args.src else SRC_DIR / f"{args.model}.onnx"
    dst = Path(args.dst) if args.dst else DST_DIR / f"{args.model}.onnx"
    if not src.is_file():
        sys.exit(f"missing {src}")
    make_batched(src, dst, args.force)

    if args.check_batch > 0:
        print(f"checking: one batch-{args.check_batch} run vs {args.check_batch} batch-1 runs of the original")
        if not check(src, dst, args.check_batch, args.provider, args.tol):
            sys.exit("BATCHED ONNX FAILED")
        print("BATCHED ONNX OK")

    if args.model == "decoder":
        rel = dst.relative_to(ROOT) if dst.is_relative_to(ROOT) else dst
        # max batch 10 = one 0.4 s chunk. Max 20 needed 3.4 GB of context memory and ran out of memory while building
        # on the shared 4090; larger chunks are split into calls of <= 10 frames.
        print("\nnext, build the engine (batch 1..10; takes ~7 min on the 4090):")
        print("  mkdir -p checkpoints/ditto_trt_batched")
        print(f"  polygraphy convert {rel} -o checkpoints/ditto_trt_batched/decoder_fp16.engine \\\n"
              "    --fp16 --builder-optimization-level=5 --pool-limit workspace:2G \\\n"
              "    --trt-min-shapes feature:[1,256,64,64] --trt-opt-shapes feature:[10,256,64,64] "
              "--trt-max-shapes feature:[10,256,64,64]")


if __name__ == "__main__":
    main()
