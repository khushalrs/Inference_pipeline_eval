"""Measure the GPU memory each runtime needs, in a new process per runtime.

This is the whole process, as nvidia-smi would show it: model, buffers, and the memory that CUDA and the
runtime take for themselves. Models that ship as a smaller file do not always use less of it.

Usage:
    python3 scripts/measure_memory.py --assets assets --output runs/memory
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.backends import BACKENDS, create_backend
from src.results import copy_file, sha256, write_json
from src.session import environment, gpu_info, require_t4, session_id


def parse_args():
    p = argparse.ArgumentParser(description='Measure GPU memory per runtime')
    p.add_argument('--assets', required=True)
    p.add_argument('--output', required=True, help='Folder for memory.json; a session folder is added')
    p.add_argument('--copy-to', help='Folder on Drive that gets a copy')
    p.add_argument('--frames', type=int, default=50, help='Frames to run before measuring')
    p.add_argument('--backend', choices=BACKENDS, help='Measure one runtime and print it (used internally)')
    p.add_argument('--rehearsal', action='store_true', help='Allow a machine without a T4')
    return p.parse_args()


def used_mb() -> float:
    import pynvml as nvml

    nvml.nvmlInit()
    return nvml.nvmlDeviceGetMemoryInfo(nvml.nvmlDeviceGetHandleByIndex(0)).used / 1e6


def measure(args) -> dict:
    has_gpu = bool(gpu_info())
    before = used_mb() if has_gpu else 0  # before this process touches the GPU
    import torch

    from src.frames import load_frames_file
    from src.postprocessing import run_nms
    from src.preprocessing import to_numpy_input

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    backend = create_backend(args.backend, args.assets, device, args.rehearsal)
    backend.load()
    for image in load_frames_file(os.path.join(args.assets, 'frames_640.npy'), args.frames).images:
        backend.upload(to_numpy_input(image))
        run_nms(backend.run())[0].cpu()
    torch_mb = torch.cuda.max_memory_reserved() / 1e6 if device == 'cuda' else 0.0
    return {'process_mb': round((used_mb() if has_gpu else 0) - before), 'pytorch_part_mb': round(torch_mb)}


def main():
    args = parse_args()
    if args.backend:
        print(json.dumps(measure(args)))
        return
    require_t4(gpu_info(), args.rehearsal)
    results = {}
    for name in BACKENDS:
        command = [sys.executable, __file__, '--backend', name, '--assets', args.assets, '--output', args.output,
                   '--frames', str(args.frames)] + (['--rehearsal'] if args.rehearsal else [])
        run = subprocess.run(command, stdout=subprocess.PIPE, text=True)
        if run.returncode:
            sys.exit(f'Measuring {name} failed; see the error above.')
        results[name] = json.loads(run.stdout.strip().splitlines()[-1])
        print(f'{name}: {results[name]["process_mb"]} MB', flush=True)
    name = Path(session_id()) / 'memory.json'
    engines = {path.name: sha256(path) for path in sorted(Path(args.assets).glob('*.engine'))}
    write_json(Path(args.output) / name, {
        'rehearsal': args.rehearsal, 'engines': engines, 'memory': results, 'environment': environment(),
    })
    if args.copy_to:
        copy_file(Path(args.output) / name, Path(args.copy_to) / name)


if __name__ == '__main__':
    main()
