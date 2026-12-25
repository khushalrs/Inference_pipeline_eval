"""Convert the FP32 ONNX model to FP16 and INT8 with NVIDIA ModelOpt.

Run this in the conversion environment (requirements/convert.txt), not the timing one.

Usage:
    /content/envs/convert/bin/python scripts/convert_onnx.py --onnx assets/yolo11n.onnx \
        --fp16 --int8 --calibration-dir datasets/calibration
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.precision import convert_to_fp16, convert_to_int8, require_precision
from src.results import read_json, sha256, write_json
from src.session import package_versions

HEAD = ['/model.23/.*']  # YOLO11n's detection head


def parse_args():
    p = argparse.ArgumentParser(description='Convert the ONNX model to FP16 and INT8')
    p.add_argument('--onnx', required=True, help='FP32 model from export_onnx.py')
    p.add_argument('--fp16', action='store_true')
    p.add_argument('--int8', action='store_true')
    p.add_argument('--fp16-keep-head', action='store_true', help='Leave the detection head in FP32 in the FP16 model')
    p.add_argument('--calibration-dir', help='Images for INT8, from get_datasets.py')
    p.add_argument('--calibration-images', type=int, default=200)
    p.add_argument('--calibration-method', choices=['entropy', 'max'], default='entropy')
    p.add_argument('--exclude-head', action='store_true', help='Leave the detection head out of INT8')
    p.add_argument('--conv-only', action='store_true', help='Convert only convolution layers to INT8')
    p.add_argument('--per-node', action='store_true', help='Calibrate one layer at a time to save memory')
    p.add_argument('--force', action='store_true', help='Convert again even if nothing changed')
    return p.parse_args()


def convert(precision: str, source: str, settings: dict, run, force: bool) -> None:
    target = f'{os.path.splitext(source)[0]}_{precision}.onnx'
    details_path = f'{target}.json'
    wanted = {'precision': precision, 'source_sha256': sha256(source), 'settings': settings}
    if not force and os.path.exists(target) and os.path.exists(details_path):
        saved = read_json(details_path)
        if all(saved.get(key) == value for key, value in wanted.items()) and saved['sha256'] == sha256(target):
            print(f'{target} is already up to date.')
            return
    start = time.perf_counter()
    run(target)
    write_json(details_path, {
        **wanted, 'sha256': sha256(target), 'size_mb': round(os.path.getsize(target) / 1e6, 2),
        'seconds': round(time.perf_counter() - start, 1), 'packages': package_versions(),
    })
    print(f'Saved {target}')


def main():
    args = parse_args()
    if not (args.fp16 or args.int8):
        sys.exit('Choose --fp16, --int8 or both.')
    if args.int8 and not args.calibration_dir:
        sys.exit('--int8 needs --calibration-dir.')
    require_precision(args.onnx, 'fp32')
    if args.fp16:
        keep = HEAD if args.fp16_keep_head else None
        convert('fp16', args.onnx, {'keep_fp32': keep},
                lambda target: convert_to_fp16(args.onnx, target, keep), args.force)
    if args.int8:
        settings = {
            'images': args.calibration_images, 'method': args.calibration_method,
            'keep_fp32': HEAD if args.exclude_head else None, 'conv_only': args.conv_only, 'per_node': args.per_node,
        }
        convert('int8', args.onnx, settings,
                lambda target: convert_to_int8(args.onnx, target, args.calibration_dir, **settings), args.force)


if __name__ == '__main__':
    main()
