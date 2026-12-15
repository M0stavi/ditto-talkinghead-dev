"""TensorRT fast path for warp + decode (plan step 2, see plan_batched_engines.md).

Same engines, same results, less overhead per frame. core.utils.tensorrt_utils.TRTWrapper (used by
core/models/{warp_network,decoder}.py) frees and re-allocates every device buffer on each call and copies every
input and output synchronously through pageable host memory. bench/tools/trt_microbench.py measured that at
~30 % of warp + decode time on the 4090 (16.4 ms -> 11.5 ms per frame).

Here each engine gets its own execution context with device buffers allocated once:
  FastWarp(f_s, x_s, x_d)  -> torch CUDA tensor (1, 256, 64, 64)
      f_s (8.4 MB) is uploaded only when it changes (once per avatar for a photo; per frame for a video avatar),
      only the two keypoint arrays go up per frame, the output stays on the GPU.
  FastDecode(feature)      -> float32 HWC numpy image in 0..255, exactly what core/models/decoder.py returns
      takes warp's GPU tensor directly (also accepts a numpy array), does transpose/clip/*255 on the GPU and copies
      only the final image back through pinned memory.

They replace sdk.warp_f3d / sdk.decode_f3d, so the stepwise runner, Ditto's threaded StreamSDK and the offline path
all use them. Warp and decode keep separate contexts and CUDA streams, so in the threaded pipeline the warp thread and
the decode thread still overlap. Each call synchronizes its own stream before returning (stage timing stays honest
and a GPU tensor handed to the next thread is always complete).

Batched decoder (plan step 4): with an engine built for a variable batch (checkpoints/ditto_trt_batched, see
bench/tools/make_batched_onnx.py), FastDecode.decode_batch() decodes several frames in one call. The stepwise runner
decodes a whole chunk at once; in Ditto's threaded pipeline the decode thread takes every frame already waiting in its
queue (up to the engine's max batch). With the shipped batch-1 engines everything runs one frame at a time as before.

The execution contexts are the ones Ditto's TRTWrapper already created (no extra context memory). That is safe because
the fast path and Ditto's wrappers are never used at the same time, and both bind every tensor address on each call.

Switch: DITTO_TRT_FAST=0 keeps Ditto's own wrappers (DittoRunner.set_trt_fast(False) does the same at runtime).
"""
from __future__ import annotations

import threading

import numpy as np
import tensorrt as trt
import torch

TORCH_DTYPE = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32,
               trt.int8: torch.int8, trt.bool: torch.bool}


class _Bound:
    """An execution context with resident device tensors (allocated once, at the profile's max shape)."""

    def __init__(self, engine, ctx=None):
        self.engine = engine
        self.ctx = ctx if ctx is not None else engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self.ins = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.dynamic = any(-1 in tuple(engine.get_tensor_shape(n)) for n in self.ins)
        self.max_batch = 1
        self.dev: dict[str, torch.Tensor] = {}
        for n in self.ins:
            if -1 in tuple(engine.get_tensor_shape(n)):
                mx = tuple(engine.get_tensor_profile_shape(n, 0)[2])
                self.max_batch = max(self.max_batch, mx[0])
                self.ctx.set_input_shape(n, mx)
        for n in names:  # outputs: shapes follow the (max) input shapes just set
            shape = tuple(self.ctx.get_tensor_shape(n))
            if -1 in shape:
                raise ValueError(f"tensor {n}: unresolved shape {shape}")
            self.dev[n] = torch.empty(shape, dtype=TORCH_DTYPE[engine.get_tensor_dtype(n)], device="cuda")

    def set_input(self, name: str, arr, batch: int = 1) -> None:
        """Copy a host array into a resident input (dtype converted on the GPU side if needed)."""
        dst = self.dev[name][:batch] if self.dynamic else self.dev[name]
        dst.copy_(torch.from_numpy(np.ascontiguousarray(arr)).reshape(dst.shape))

    def run(self, batch: int = 1, bind: dict | None = None) -> None:
        """Bind every tensor (the context may be shared with Ditto's wrapper) and execute on our stream."""
        bind = bind or {}
        for n in self.ins + self.outs:
            t = bind.get(n, self.dev[n])
            if n in self.ins and self.dynamic:
                self.ctx.set_input_shape(n, (batch,) + tuple(t.shape[1:]))
            self.ctx.set_tensor_address(n, t.data_ptr())
        if not self.ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")


class FastWarp:
    def __init__(self, engine, ctx=None):
        self.b = _Bound(engine, ctx)
        if self.b.dynamic:
            raise ValueError("FastWarp expects the fixed batch-1 warp engine")
        self.lock = threading.Lock()
        self._f_s = None  # the host array currently in feature_3d (kept alive, so an `is` check is safe)

    def __call__(self, f_s, x_s, x_d) -> torch.Tensor:
        b = self.b
        with self.lock, torch.cuda.stream(b.stream):
            if f_s is not self._f_s:
                b.set_input("feature_3d", f_s)
                self._f_s = f_s
            b.set_input("kp_source", x_s)
            b.set_input("kp_driving", x_d)
            out = torch.empty_like(b.dev["out"])  # fresh per frame: the threaded pipeline queues several
            b.run(bind={"out": out})
            b.stream.synchronize()
        return out


class FastDecode:
    def __init__(self, engine, ctx=None):
        self.b = _Bound(engine, ctx)
        self.max_batch = self.b.max_batch
        self.lock = threading.Lock()
        n, c, h, w = self.b.dev["output"].shape
        self.host = torch.empty((n, h, w, c), dtype=torch.float32, pin_memory=True)

    def __call__(self, feature) -> np.ndarray:
        return self.decode_batch([feature])[0]

    def decode_batch(self, features: list) -> list[np.ndarray]:
        """Decode frames; returns float32 HWC images in 0..255, one per input, exactly like core/models/decoder.py.
        Inputs are warp's GPU tensors (or numpy arrays); more than max_batch frames are split into several calls."""
        out = []
        for i in range(0, len(features), self.max_batch):
            out.extend(self._decode(features[i:i + self.max_batch]))
        return out

    def _decode(self, feats: list) -> list[np.ndarray]:
        b, n = self.b, len(feats)
        want = b.dev["feature"]
        with self.lock, torch.cuda.stream(b.stream):
            f0 = feats[0]
            if n == 1 and isinstance(f0, torch.Tensor) and f0.is_cuda and f0.dtype == want.dtype \
                    and f0.numel() == want[0].numel():
                src = f0.reshape((1,) + tuple(want.shape[1:])).contiguous()  # single GPU frame: no copy
            else:
                src = want[:n]
                for i, f in enumerate(feats):
                    if isinstance(f, torch.Tensor):
                        f = f if f.is_cuda else f.cuda()
                        src[i].copy_(f.reshape(src.shape[1:]))
                    else:
                        src[i].copy_(torch.from_numpy(np.ascontiguousarray(f)).reshape(src.shape[1:]))
            b.run(batch=n, bind={"feature": src})
            # == np.transpose(pred[0], [1, 2, 0]).clip(0, 1) * 255 in float32 (core/models/decoder.py)
            img = b.dev["output"][:n].float().permute(0, 2, 3, 1).clamp(0, 1).mul(255)
            self.host[:n].copy_(img, non_blocking=True)
            b.stream.synchronize()
            arr = self.host[:n].numpy().copy()  # the pinned buffer is reused by the next call
        return list(arr)


def make(sdk) -> tuple[FastWarp, FastDecode]:
    """Build the fast pair from the engines Ditto already loaded (no second deserialization)."""
    warp_net, decoder = sdk.warp_f3d.warp_net, sdk.decode_f3d.decoder
    if warp_net.model_type != "tensorrt" or decoder.model_type != "tensorrt":
        raise ValueError("trt_fast needs the TensorRT backend")
    return (FastWarp(warp_net.model.engine, warp_net.model.context),
            FastDecode(decoder.model.engine, decoder.model.context))
