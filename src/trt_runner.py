"""TensorRT inference runner using PyTorch CUDA tensors as GPU memory.

No pycuda required — input/output buffers are torch.Tensor objects and
execution is submitted onto torch.cuda.current_stream() so CUDATimer's
synchronize() call correctly waits for TRT work to finish.

Supports TensorRT 8.x and 10.x APIs transparently.
"""

import numpy as np
import torch
import tensorrt as trt

_TRT_MAJOR = int(trt.__version__.split('.')[0])


class TRTRunner:
    """Load a serialised TRT engine and run single-batch inference.

    Works with FP32 and FP16 engines — output is always returned as float32
    so the downstream NMS code is identical for both precision modes.
    """

    def __init__(self, engine_path: str, device: str = 'cuda'):
        self.device = device
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f, trt.Runtime(logger) as runtime:
            self.engine  = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        if _TRT_MAJOR >= 10:
            # Engines are built with detailed names for the layer report. Turn them off here,
            # because they can slow the engine down.
            self.context.nvtx_verbosity = trt.ProfilingVerbosity.LAYER_NAMES_ONLY
        self._setup_buffers()

    def _setup_buffers(self):
        if _TRT_MAJOR >= 10:
            self._setup_v10()
        else:
            self._setup_v8()

    def _setup_v10(self):
        """TensorRT 10.x buffer setup."""
        for i in range(self.engine.num_io_tensors):
            name   = self.engine.get_tensor_name(i)
            shape  = tuple(self.engine.get_tensor_shape(name))
            np_dt  = trt.nptype(self.engine.get_tensor_dtype(name))
            t_dt   = torch.float16 if np_dt == np.float16 else torch.float32
            buf    = torch.zeros(shape, dtype=t_dt, device=self.device).contiguous()

            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_shape = shape
                self._in_buf     = buf
                self._in_name    = name
            else:
                self.output_shape = shape
                self._out_buf     = buf
                self._out_name    = name

        self.context.set_tensor_address(self._in_name,  self._in_buf.data_ptr())
        self.context.set_tensor_address(self._out_name, self._out_buf.data_ptr())

    def _setup_v8(self):
        """TensorRT 8.x buffer setup."""
        self._bindings = []
        for i in range(self.engine.num_bindings):
            shape  = tuple(self.engine.get_binding_shape(i))
            np_dt  = trt.nptype(self.engine.get_binding_dtype(i))
            t_dt   = torch.float16 if np_dt == np.float16 else torch.float32
            buf    = torch.zeros(shape, dtype=t_dt, device=self.device).contiguous()
            self._bindings.append(buf.data_ptr())

            if self.engine.binding_is_input(i):
                self.input_shape = shape
                self._in_buf     = buf
            else:
                self.output_shape = shape
                self._out_buf     = buf

    @property
    def input(self) -> torch.Tensor:
        """The engine's input buffer on the GPU. Fill it, then call run()."""
        return self._in_buf

    def run(self) -> torch.Tensor:
        """Run the engine on whatever is in the input buffer, on the current PyTorch CUDA stream.

        The output is returned as float32. It is ready only after the stream is synchronized,
        and the next call overwrites it.
        """
        stream = torch.cuda.current_stream().cuda_stream
        if _TRT_MAJOR >= 10:
            started = self.context.execute_async_v3(stream)
        else:
            started = self.context.execute_async_v2(self._bindings, stream)
        if not started:
            raise RuntimeError('TensorRT inference failed. See the TensorRT log above.')
        return self._out_buf if self._out_buf.dtype == torch.float32 else self._out_buf.float()

    def infer(self, input_np: np.ndarray) -> torch.Tensor:
        """Copy a float32 numpy input to the GPU and run the engine.

        Used by the original runner scripts. It keeps their extra GPU-to-GPU copy, so new runs of
        those scripts stay comparable with the published ones. New code fills `input` directly.
        """
        self._in_buf.copy_(torch.from_numpy(input_np).to(self.device),
                           non_blocking=True)
        return self.run()

    def __del__(self):
        try:
            del self.context
            del self.engine
        except Exception:
            pass
