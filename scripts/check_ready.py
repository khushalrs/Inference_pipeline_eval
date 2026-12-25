"""Check everything part 1 made. If it all passes, freeze it for parts 2 to 5.

Usage:
    python3 scripts/check_ready.py --assets assets --checks assets
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.frames import frames_are_valid
from src.precision import PRECISIONS, onnx_precision
from src.results import read_json, sha256, write_json

READY = 'ready.json'


def parse_args():
    p = argparse.ArgumentParser(description='Check the prepared files')
    p.add_argument('--assets', required=True)
    p.add_argument('--checks', required=True, help='Folder with match_*.json and map_*.json')
    p.add_argument('--frames', type=int, default=2516, help='Frames the clip must have')
    p.add_argument('--accept-int8-loss', action='store_true',
                   help='Continue with INT8 as it is, after trying the fixes in docs/colab_plan.md section 8')
    return p.parse_args()


def main_precision(counts: dict) -> str:
    return max(counts, key=counts.get) if counts else 'unknown'


def evaluate(engines: dict, onnx: dict, matches: dict, scores: dict, accept_int8_loss: bool = False) -> list:
    """Return (passed, message) for each condition. Plain data in, so it can be unit tested."""
    results = []
    for precision in PRECISIONS:
        name, engine = f'yolo11n_{precision}', engines[precision]
        results.append((onnx[precision] == precision, f'{name}.onnx is {onnx[precision]}'))
        layers = engine['layers']['convolution'] or engine['layers']['all']
        results.append((main_precision(layers) == precision, f'{name}.engine convolution layers: {layers}'))
        for report, label in ((matches.get(precision), 'match'), (scores.get(precision), 'accuracy')):
            if report is not None and report['model_sha256'] != engine['sha256']:
                results.append((False, f'The {label} check for {precision} used an older engine. Run it again'))
    ratio = engines['fp16']['engine_mb'] / engines['fp32']['engine_mb']
    results.append((ratio < 0.75, f'FP16 engine is {ratio:.0%} of the FP32 size (must be under 75%)'))
    share = matches['fp32']['found_share'] or 0
    results.append((share >= 0.99, f'TensorRT FP32 finds {share:.2%} of PyTorch detections (must be 99% or more)'))
    for precision, limit in (('fp32', 0.5), ('fp16', 1.0), ('int8', 2.0)):
        loss = scores['pytorch']['map'] - scores[precision]['map']
        passed = loss <= limit or (precision == 'int8' and accept_int8_loss)
        results.append((passed, f'{precision.upper()} loses {loss:.2f} mAP points on the tuning images (limit {limit})'))
    return results


def main():
    args = parse_args()
    assets, checks = Path(args.assets), Path(args.checks)
    (assets / READY).unlink(missing_ok=True)
    try:
        engines = {p: read_json(assets / f'yolo11n_{p}.engine.json') for p in PRECISIONS}
        matches = {p: read_json(checks / f'match_trt_{p}.json') for p in PRECISIONS}
        scores = {p: read_json(checks / f'map_trt_{p}.json') for p in PRECISIONS}
        scores['pytorch'] = read_json(checks / 'map_pytorch.json')
        frames = read_json(assets / 'frames_640.json')
    except FileNotFoundError as error:
        sys.exit(f'{error.filename} is missing. An earlier step has not finished.')
    onnx = {p: onnx_precision(str(assets / ('yolo11n.onnx' if p == 'fp32' else f'yolo11n_{p}.onnx'))) for p in PRECISIONS}

    results = [(frames['count'] == args.frames, f'{frames["count"]} frames saved (must be {args.frames})'),
               (frames_are_valid(assets / 'frames_640.npy'), 'The frame file matches its checksum')]
    for precision in PRECISIONS:
        engine = assets / f'yolo11n_{precision}.engine'
        results.append((sha256(engine) == engines[precision]['sha256'], f'{engine.name} matches its checksum'))
    results += evaluate(engines, onnx, matches, scores, args.accept_int8_loss)
    for passed, message in results:
        print(f'{"PASS" if passed else "FAIL"}  {message}')
    if not all(passed for passed, _ in results):
        sys.exit('\nNot ready. Do not start part 2. See section 8 of docs/colab_plan.md.')
    files = ['frames_640.npy', 'yolo11n.pt', 'yolo11n.onnx', *(f'yolo11n_{p}.engine' for p in PRECISIONS)]
    write_json(assets / READY, {
        'files': {name: sha256(assets / name) for name in files}, 'int8_loss_accepted': args.accept_int8_loss,
    })
    print('\nReady for part 2. The engines are now frozen: changing one means repeating parts 2 to 5.')


if __name__ == '__main__':
    main()
