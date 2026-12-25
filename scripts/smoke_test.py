"""Check in under a minute that every runtime really works on this GPU, before any long job.

Usage:
    python3 scripts/smoke_test.py
"""

import argparse
import os
import sys
import tempfile
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def tiny_model(path: str) -> None:
    """One convolution layer: 1x3x16x16 in, 1x4x14x14 out."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    weights = numpy_helper.from_array(np.ones((4, 3, 3, 3), np.float32), 'weights')
    graph = helper.make_graph(
        [helper.make_node('Conv', ['images', 'weights'], ['output'], name='conv')], 'tiny',
        [helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 4, 14, 14])], [weights],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=10), path)


def check_result(output) -> None:
    # Every input is 1, so each output adds up 3 x 3 x 3 ones.
    assert np.allclose(output.cpu().numpy(), 27), f'wrong result: {output.flatten()[:3]}'


def check_pytorch(folder, device):
    import torch

    layer = torch.nn.Conv2d(3, 4, 3, bias=False).to(device)
    torch.nn.init.ones_(layer.weight)
    with torch.no_grad():
        check_result(layer(torch.ones(1, 3, 16, 16, device=device)))
    return f'PyTorch {torch.__version__}'


def check_compile(folder, device):
    import torch

    compiled = torch.compile(lambda x: (x * 2 + 1).relu())
    assert compiled(torch.ones(4, device=device)).sum().item() == 12
    return 'torch.compile'


def check_onnx(folder, device):
    import onnxruntime

    from src.backends import ONNXBackend

    backend = ONNXBackend(f'{folder}/tiny.onnx', device, size=16)
    backend.load()
    backend.upload(np.ones(backend.shape, np.float32))
    check_result(backend.run())
    return f'ONNX Runtime {onnxruntime.__version__} on {backend.session.get_providers()[0]}'


def check_tensorrt(folder, device):
    import tensorrt as trt
    import torch

    from scripts.build_tensorrt_engine import build_engine
    from src.backends import TensorRTBackend

    engine = f'{folder}/tiny.engine'
    build_engine(f'{folder}/tiny.onnx', engine, 'fp32', 1)
    backend = TensorRTBackend(engine, device, size=16)
    backend.load()
    backend.upload(np.ones(backend.shape, np.float32))
    output = backend.run()
    torch.cuda.synchronize()
    check_result(output)
    return f'TensorRT {trt.__version__}'


def check_other_packages(folder, device):
    import cv2
    import pycocotools.coco  # noqa: F401
    import pynvml
    import ultralytics

    if device == 'cuda':
        pynvml.nvmlInit()
        pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(pynvml.nvmlDeviceGetHandleByIndex(0))
    assert cv2.__version__.startswith('4.'), f'OpenCV 4 is needed, found {cv2.__version__}'
    return f'Ultralytics {ultralytics.__version__}, OpenCV {cv2.__version__}, GPU log'


def main():
    p = argparse.ArgumentParser(description='Check that every runtime works')
    p.add_argument('--rehearsal', action='store_true', help='Skip the GPU-only checks on a machine without one')
    args = p.parse_args()
    import torch

    device = 'cpu' if args.rehearsal else 'cuda'
    if device == 'cuda' and not torch.cuda.is_available():
        sys.exit(f'PyTorch {torch.__version__} cannot use the GPU.')
    checks = [check_pytorch, check_compile, check_onnx, check_other_packages]
    if device == 'cuda':
        checks.append(check_tensorrt)
    failed = 0
    with tempfile.TemporaryDirectory() as folder:
        tiny_model(f'{folder}/tiny.onnx')
        for check in checks:
            try:
                print(f'  ok  {check(folder, device)}', flush=True)
            except Exception:
                failed += 1
                print(f'FAIL  {check.__name__}\n{traceback.format_exc()}', flush=True)
    if failed:
        sys.exit(f'{failed} of {len(checks)} checks failed. Do not start the long steps.')


if __name__ == '__main__':
    main()
