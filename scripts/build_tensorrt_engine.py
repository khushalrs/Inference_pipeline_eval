"""Build TensorRT FP32, FP16 and INT8 engines from the exported ONNX model.

TensorRT 11 takes its precision from the ONNX model. FP16 and INT8 models are therefore
converted with NVIDIA ModelOpt first, and the build stops if a model does not have the
precision that was asked for.

Engines only run on the GPU type and TensorRT version that built them.

Usage:
    python3 scripts/build_tensorrt_engine.py --onnx models/yolo11n.onnx --fp32 --fp16
    python3 scripts/build_tensorrt_engine.py --onnx models/yolo11n.onnx --int8 \
        --calibration-dir data/calibration_frames
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.precision import PRECISIONS, convert_to_fp16, convert_to_int8, require_precision


def parse_args():
    p = argparse.ArgumentParser(description='Build TensorRT engines')
    p.add_argument('--onnx', default='models/yolo11n.onnx', help='FP32 ONNX model from export_onnx.py')
    p.add_argument('--output-dir', default='models/', help='Where to save engines and converted models')
    p.add_argument('--fp32', action='store_true')
    p.add_argument('--fp16', action='store_true')
    p.add_argument('--int8', action='store_true')
    p.add_argument('--calibration-dir', default='data/calibration_frames',
                   help='Frames for INT8, from extract_calibration_frames.py')
    p.add_argument('--workspace-gb', type=int, default=2, help='Most GPU memory the build may use')
    return p.parse_args()


def prepare_onnx(args, precision: str) -> str:
    """Return an ONNX model that really has this precision, converting it if needed."""
    if precision == 'fp32':
        require_precision(args.onnx, 'fp32')
        return args.onnx
    base = os.path.splitext(os.path.basename(args.onnx))[0]
    target = os.path.join(args.output_dir, f'{base}_{precision}.onnx')
    if precision == 'fp16':
        return convert_to_fp16(args.onnx, target)
    return convert_to_int8(args.onnx, target, args.calibration_dir)


def build_engine(onnx_path: str, engine_path: str, precision: str, workspace_gb: int) -> None:
    import tensorrt as trt

    major = int(trt.__version__.split('.')[0])
    if major < 10:
        raise RuntimeError(f'TensorRT 10 or newer is needed, found {trt.__version__}')

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # TensorRT 11 always keeps the model's own precision. Version 10 needs to be told to.
    flags = 0 if major >= 11 else 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags) if flags else builder.create_network()
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            errors = '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f'TensorRT could not read {onnx_path}:\n{errors}')

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)

    print(f'Building {precision.upper()} engine with TensorRT {trt.__version__} (may take minutes) ...')
    start = time.perf_counter()
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError(f'{precision.upper()} build failed. See the TensorRT log above.')
    with open(engine_path, 'wb') as f:
        f.write(engine)

    import torch
    details = {
        'precision': precision,
        'onnx': os.path.basename(onnx_path),
        'engine_mb': round(os.path.getsize(engine_path) / 1e6, 2),
        'tensorrt': trt.__version__,
        'gpu': torch.cuda.get_device_name(0),
        'build_seconds': round(time.perf_counter() - start, 1),
    }
    with open(f'{engine_path}.json', 'w') as f:
        json.dump(details, f, indent=2)
    print(f'Saved {engine_path}: {details}')


def main():
    args = parse_args()
    wanted = [precision for precision in PRECISIONS if getattr(args, precision)]
    if not wanted:
        sys.exit('Choose at least one of --fp32, --fp16, --int8.')
    if not os.path.exists(args.onnx):
        sys.exit(f'ONNX model not found: {args.onnx}. Run scripts/export_onnx.py first.')

    os.makedirs(args.output_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.onnx))[0]
    for precision in wanted:
        model = prepare_onnx(args, precision)
        build_engine(model, os.path.join(args.output_dir, f'{base}_{precision}.engine'), precision, args.workspace_gb)


if __name__ == '__main__':
    main()
