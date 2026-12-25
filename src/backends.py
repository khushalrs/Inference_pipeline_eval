"""One class per runtime, all with the same calls, so one timing loop fits every runtime.

    backend.load()          read the model and get ready
    backend.upload(array)   copy a prepared (1, 3, H, W) float32 array to backend.input
    backend.run()           return raw predictions as a tensor on the same device
"""

import os
from pathlib import Path

import numpy as np
import torch

from src.results import read_json, sha256

BACKENDS = ('pytorch', 'pytorch_fused', 'compile', 'onnx', 'trt_fp32', 'trt_fp16', 'trt_int8')
TENSORRT = tuple(name for name in BACKENDS if name.startswith('trt_'))


def model_file(name: str, models: str) -> str:
    """The file a backend runs. Engines keep the precision in their name."""
    if name in TENSORRT:
        return os.path.join(models, f'yolo11n_{name.removeprefix("trt_")}.engine')
    return os.path.join(models, 'yolo11n.onnx' if name == 'onnx' else 'yolo11n.pt')


class Backend:
    def __init__(self, path: str, device: str, size: int = 640):
        self.path = path
        self.device = device
        self.shape = (1, 3, size, size)
        self.input = None

    def load(self) -> None:
        raise NotImplementedError

    def upload(self, array: np.ndarray) -> None:
        # The same copy for every runtime, so upload times should agree.
        self.input.copy_(torch.from_numpy(array))

    def run(self) -> torch.Tensor:
        raise NotImplementedError


class PyTorchBackend(Backend):
    def __init__(self, path, device, size=640, fuse=False, compile=False):
        super().__init__(path, device, size)
        self.fuse, self.compile = fuse, compile

    def load(self):
        from ultralytics import YOLO

        model = YOLO(self.path).model.to(self.device).eval()
        if self.fuse:
            model = model.fuse(verbose=False)
        self.model = torch.compile(model, mode='default') if self.compile else model
        self.input = torch.zeros(self.shape, device=self.device)

    def run(self):
        with torch.no_grad():
            output = self.model(self.input)
        return output[0] if isinstance(output, (list, tuple)) else output


class ONNXBackend(Backend):
    """ONNX Runtime reading and writing GPU memory directly."""

    def load(self):
        import onnxruntime as ort

        provider = 'CPUExecutionProvider'
        if self.device == 'cuda':
            provider = 'CUDAExecutionProvider'
            ort.preload_dlls()  # uses the CUDA libraries that PyTorch installed
        self.session = ort.InferenceSession(self.path, providers=[provider])
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f'ONNX Runtime is using {self.session.get_providers()}, not {provider}.')
        source, target = self.session.get_inputs()[0], self.session.get_outputs()[0]
        self.input = torch.zeros(self.shape, device=self.device)
        self.output = torch.zeros(target.shape, device=self.device)
        self.binding = self.session.io_binding()
        self.binding.bind_input(source.name, self.device, 0, np.float32, list(self.shape), self.input.data_ptr())
        self.binding.bind_output(target.name, self.device, 0, np.float32, target.shape, self.output.data_ptr())

    def upload(self, array):
        super().upload(array)
        if self.device == 'cuda':
            torch.cuda.current_stream().synchronize()  # ONNX Runtime uses its own stream

    def run(self):
        self.session.run_with_iobinding(self.binding)
        return self.output


def check_engine(path: str, tensorrt: str, gpu: str) -> None:
    """Refuse an engine that was changed, or built for another GPU or TensorRT version."""
    details = read_json(f'{path}.json')
    for name, found in (('tensorrt', tensorrt), ('gpu', gpu), ('sha256', sha256(path))):
        if details.get(name) != found:
            raise RuntimeError(f'{Path(path).name} has {name} {details.get(name)}, but {found} was expected. '
                               'Rebuild it with build_tensorrt_engine.py.')


class TensorRTBackend(Backend):
    def load(self):
        import tensorrt as trt

        from src.trt_runner import TRTRunner

        check_engine(self.path, trt.__version__, torch.cuda.get_device_name(0))
        self.runner = TRTRunner(self.path, self.device)
        self.input = self.runner.input

    def run(self):
        return self.runner.run()


def create_backend(name: str, models: str, device: str = 'cuda', rehearsal: bool = False, size: int = 640) -> Backend:
    """Create a backend by name.

    TensorRT needs an NVIDIA GPU. In a rehearsal its backends run the matching ONNX model on the
    CPU instead, which checks the surrounding code. Those timings mean nothing.
    """
    if name not in BACKENDS:
        raise ValueError(f'Unknown backend {name}. Choose from {", ".join(BACKENDS)}.')
    path = model_file(name, models)
    if name in TENSORRT:
        if rehearsal and device == 'cpu':
            onnx_name = 'yolo11n.onnx' if name == 'trt_fp32' else f'yolo11n_{name.removeprefix("trt_")}.onnx'
            return ONNXBackend(os.path.join(models, onnx_name), device, size)
        return TensorRTBackend(path, device, size)
    if name == 'onnx':
        return ONNXBackend(path, device, size)
    return PyTorchBackend(path, device, size, fuse=name == 'pytorch_fused', compile=name == 'compile')
