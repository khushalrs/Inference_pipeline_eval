"""Run the four published Batch 02 scripts once each, unchanged, on today's setup.

This links the new numbers to the published ones. If they differ, newer packages or a different
machine are the reason, not the new timing code.

Usage:
    python3 scripts/run_originals.py --video data/clip.mp4 --assets assets --runs runs
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.gpu_monitor import GPUMonitor
from src.metrics import compute_stats
from src.results import copy_run, is_finished, run_folder, write_json
from src.session import environment, gpu_info, require_t4, session_id

PUBLISHED_FPS = {'pytorch': 63, 'compile': 85, 'onnx': 81, 'trt_fp32': 120}
WARMUP = 20  # as published: 20 warm-up runs, then the first 20 frames left out
# Loads the CUDA libraries that PyTorch installed, then runs the script as it is.
PRELOAD = ('import runpy, sys, torch, onnxruntime; onnxruntime.preload_dlls(); '
           'sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")')


def parse_args():
    p = argparse.ArgumentParser(description='Repeat the published Batch 02 runs')
    p.add_argument('--video', required=True)
    p.add_argument('--assets', required=True)
    p.add_argument('--runs', required=True)
    p.add_argument('--copy-to', help='Folder on Drive that gets a copy after every run')
    p.add_argument('--rehearsal', action='store_true', help='Check the code without a T4. Skips TensorRT')
    return p.parse_args()


def commands(assets: str) -> dict:
    scripts = Path(__file__).parent
    return {
        'pytorch': [str(scripts / 'run_pytorch_video.py'), '--model', f'{assets}/yolo11n.pt'],
        'compile': [str(scripts / 'run_compile_video.py'), '--model', f'{assets}/yolo11n.pt'],
        'onnx': ['-c', PRELOAD, str(scripts / 'run_onnx_video.py'), '--onnx-model', f'{assets}/yolo11n.onnx'],
        'trt_fp32': [str(scripts / 'run_tensorrt_video.py'), '--engine', f'{assets}/yolo11n_fp32.engine'],
    }


def main():
    args = parse_args()
    require_t4(gpu_info(), args.rehearsal)
    name = Path('rehearsal_original' if args.rehearsal else 'original') / session_id()
    todo = commands(args.assets)
    if args.rehearsal:
        del todo['trt_fp32']
    for setup, command in todo.items():
        local = Path(args.runs) / name / setup
        if not is_finished(local):
            print(f'{setup} (decodes the clip first, about 3 minutes) ...', flush=True)
            with run_folder(local) as folder:
                with GPUMonitor(folder / 'gpu.csv') as monitor, open(folder / 'log.txt', 'w') as log:
                    code = subprocess.run(
                        [sys.executable, *command, '--video', args.video, '--warmup', str(WARMUP),
                         '--results', str(folder / 'timings.csv')],
                        stdout=log, stderr=subprocess.STDOUT,
                    ).returncode
                text = (folder / 'log.txt').read_text()
                if code:
                    sys.exit(f'{setup} failed:\n{text[-3000:]}')
                if setup == 'onnx' and not args.rehearsal and 'provider : CUDAExecutionProvider' not in text:
                    sys.exit(f'ONNX Runtime did not use the GPU:\n{text[:3000]}')
                stats = compute_stats(pd.read_csv(folder / 'timings.csv')['total_ms'].iloc[WARMUP:].tolist())
                write_json(folder / 'environment.json', environment())
                write_json(folder / 'summary.json', {
                    'backend': setup, 'rehearsal': args.rehearsal, 'published_fps': PUBLISHED_FPS[setup],
                    'fps': round(1000 / stats['mean_ms'], 1), 'total': stats, 'gpu_log': monitor.summary(),
                })
                print(f'  {1000 / stats["mean_ms"]:.0f} frames per second; published {PUBLISHED_FPS[setup]}')
        if args.copy_to:
            copy_run(local, Path(args.copy_to) / name / setup)


if __name__ == '__main__':
    main()
