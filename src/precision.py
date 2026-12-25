"""Convert an ONNX model to FP16 or INT8, and check what precision a model really uses.

TensorRT 11 builds the precision written in the ONNX model. It has no FP16 or INT8 build
option, so the model must be converted first.
"""

import glob
import os

PRECISIONS = ('fp32', 'fp16', 'int8')


def onnx_precision(path: str) -> str:
    """Return the precision of a model's convolution layers: fp32, fp16 or int8."""
    import onnx
    from onnx import TensorProto

    graph = onnx.load(path).graph
    producers = {name: node for node in graph.node for name in node.output}
    weights = {item.name: item.data_type for item in graph.initializer}
    convs = [node for node in graph.node if node.op_type == 'Conv']
    if not convs:
        raise ValueError(f'No convolution layers found in {path}')

    def kind(conv) -> str:
        producer = producers.get(conv.input[1])
        if producer is not None and producer.op_type == 'DequantizeLinear':
            return 'int8'
        if weights.get(conv.input[1]) == TensorProto.FLOAT16:
            return 'fp16'
        if producer is not None and producer.op_type == 'Cast':
            target = next(a.i for a in producer.attribute if a.name == 'to')
            return 'fp16' if target == TensorProto.FLOAT16 else 'fp32'
        return 'fp32'

    kinds = [kind(conv) for conv in convs]
    return max(set(kinds), key=kinds.count)


def require_precision(path: str, expected: str) -> None:
    actual = onnx_precision(path)
    if actual != expected:
        raise RuntimeError(f'{path} is {actual}, not {expected}. Refusing to build a mislabelled engine.')


def convert_to_fp16(source: str, target: str, keep_fp32: list = None) -> str:
    """Convert to FP16. `keep_fp32` lists name patterns of layers to leave in FP32."""
    import modelopt.onnx.autocast as autocast
    import onnx

    # Inputs and outputs stay FP32, so the calling code is the same for every engine.
    model = autocast.convert_to_mixed_precision(
        onnx_path=source, low_precision_type='fp16', keep_io_types=True, nodes_to_exclude=keep_fp32,
    )
    onnx.save(model, target)
    require_precision(target, 'fp16')
    return target


def convert_to_int8(
    source: str, target: str, calibration_dir: str, input_name: str = 'images', images: int = None,
    method: str = 'entropy', keep_fp32: list = None, conv_only: bool = False, per_node: bool = False,
) -> str:
    """Convert to INT8, using sample images to choose the number ranges.

    images:    use only the first images, to save memory
    method:    how ranges are chosen: entropy or max
    keep_fp32: name patterns of layers to leave in FP32
    conv_only: convert only the convolution layers
    per_node:  calibrate one layer at a time; slower, but needs less memory
    """
    import cv2
    import numpy as np
    from modelopt.onnx.quantization import quantize

    from src.preprocessing import letterbox, to_numpy_input

    paths = sorted(p for ext in ('jpg', 'png') for p in glob.glob(os.path.join(calibration_dir, f'*.{ext}')))
    if not paths:
        raise FileNotFoundError(f'No calibration images in {calibration_dir}. Run get_datasets.py first.')
    paths = paths[:images]
    frames = np.concatenate([to_numpy_input(letterbox(cv2.imread(p))[0]) for p in paths])
    print(f'Calibrating INT8 on {len(paths)} images ...')
    quantize(
        onnx_path=source,
        quantize_mode='int8',
        calibration_data={input_name: frames},
        calibration_method=method,
        calibration_eps=['cpu'],  # works whichever CUDA version the machine has
        op_types_to_quantize=['Conv'] if conv_only else None,
        nodes_to_exclude=keep_fp32,
        calibrate_per_node=per_node,
        high_precision_dtype='fp32',
        output_path=target,
    )
    require_precision(target, 'int8')
    return target
