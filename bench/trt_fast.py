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
    """One execution context with resident device tensors, bound once."""

    def __init__(self, engine):
        self.engine = engine
        self.ctx = engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self.ins = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.dev: dict[str, torch.Tensor] = {}
        for n in names:
            shape = tuple(engine.get_tensor_shape(n))
            if -1 in shape:
                raise ValueError(f"tensor {n} has a dynamic shape {shape}; trt_fast supports fixed-shape engines only")
            self.dev[n] = torch.empty(shape, dtype=TORCH_DTYPE[engine.get_tensor_dtype(n)], device="cuda")
            self.ctx.set_tensor_address(n, self.dev[n].data_ptr())

    def set_input(self, name: str, arr) -> None:
        """Copy a host array into a resident input (dtype converted on the GPU side if needed)."""
        dst = self.dev[name]
        src = torch.from_numpy(np.ascontiguousarray(arr)).reshape(dst.shape)
        dst.copy_(src)

    def bind(self, name: str, t: torch.Tensor) -> None:
        self.ctx.set_tensor_address(name, t.data_ptr())

    def execute(self) -> None:
        if not self.ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")


class FastWarp:
    def __init__(self, engine):
        self.b = _Bound(engine)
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
            b.bind("out", out)
            b.execute()
            b.stream.synchronize()
        return out


class FastDecode:
    def __init__(self, engine):
        self.b = _Bound(engine)
        self.lock = threading.Lock()
        _, c, h, w = self.b.dev["output"].shape
        self.host = torch.empty((h, w, c), dtype=torch.float32, pin_memory=True)

    def __call__(self, feature) -> np.ndarray:
        b = self.b
        want = b.dev["feature"]
        with self.lock, torch.cuda.stream(b.stream):
            if isinstance(feature, torch.Tensor) and feature.is_cuda:
                if feature.dtype != want.dtype or feature.shape != want.shape or not feature.is_contiguous():
                    feature = feature.to(want.dtype).reshape(want.shape).contiguous()
                b.bind("feature", feature)
            else:  # numpy (or CPU tensor): upload into the resident buffer
                b.set_input("feature", feature.numpy() if isinstance(feature, torch.Tensor) else feature)
                b.bind("feature", want)
            b.execute()
            # == np.transpose(pred[0], [1, 2, 0]).clip(0, 1) * 255 in float32 (core/models/decoder.py)
            img = b.dev["output"][0].float().permute(1, 2, 0).clamp(0, 1).mul(255)
            self.host.copy_(img, non_blocking=True)
            b.stream.synchronize()
            return self.host.numpy().copy()  # the pinned buffer is reused next frame


def make(sdk) -> tuple[FastWarp, FastDecode]:
    """Build the fast pair from the engines Ditto already loaded (no second deserialization)."""
    warp_net, decoder = sdk.warp_f3d.warp_net, sdk.decode_f3d.decoder
    if warp_net.model_type != "tensorrt" or decoder.model_type != "tensorrt":
        raise ValueError("trt_fast needs the TensorRT backend")
    return FastWarp(warp_net.model.engine), FastDecode(decoder.model.engine)
