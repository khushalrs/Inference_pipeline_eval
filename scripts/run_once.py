"""Time one runtime over the prepared frames, in its own process.

Every runtime does the same work in the same four stages:
    prepare      BGR image to a normalized float array on the CPU
    upload       copy that array to the GPU
    model        raw predictions, still on the GPU
    postprocess  filter the boxes, scale them and copy them to the CPU

Usually started by run_suite.py. To run it by hand:
    python3 scripts/run_once.py --backend trt_fp16 --frames assets/frames_640.npy \
        --models assets --output results/one_run
"""

import argparse
import os
import sys
import time

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.backends import BACKENDS, create_backend
from src.frames import load_frames_file
from src.gpu_monitor import GPUMonitor
from src.metrics import compute_stats
from src.postprocessing import run_nms, scale_boxes
from src.preprocessing import to_numpy_input
from src.results import run_folder, write_json
from src.session import environment, gpu_info, require_t4

STAGES = ('prepare', 'upload', 'model', 'postprocess')


def parse_args():
    p = argparse.ArgumentParser(description='Time one runtime')
    p.add_argument('--backend', required=True, choices=BACKENDS)
    p.add_argument('--frames', required=True, help='The .npy file from prepare_frames.py')
    p.add_argument('--models', required=True, help='Folder with the model files and engines')
    p.add_argument('--output', required=True, help='Folder to create for this run')
    p.add_argument('--warmup', type=int, default=300, help='Real frames to run before timing starts')
    p.add_argument('--passes', type=int, default=1, help='Times to play the clip')
    p.add_argument('--limit', type=int, help='Use only the first frames')
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--iou', type=float, default=0.45)
    p.add_argument('--rehearsal', action='store_true', help='Check the code without a T4. Timings mean nothing')
    return p.parse_args()


class Pipeline:
    def __init__(self, backend, frames, conf: float, iou: float):
        self.backend, self.frames = backend, frames
        self.conf, self.iou = conf, iou
        self.sync = torch.cuda.synchronize if backend.device == 'cuda' else (lambda: None)

    def process(self, index: int) -> dict:
        """Run one frame. The GPU is synchronized after each stage so no work leaks into the next."""
        marks = [time.perf_counter()]

        def mark():
            self.sync()
            marks.append(time.perf_counter())

        array = to_numpy_input(self.frames.images[index])
        mark()
        self.backend.upload(array)
        mark()
        raw = self.backend.run()
        mark()
        boxes = run_nms(raw, self.conf, self.iou)[0]
        if len(boxes):
            boxes[:, :4] = scale_boxes(boxes[:, :4], self.frames.source_shape, array.shape[-2:], self.frames.pad)
        boxes = boxes.cpu()
        mark()

        row = {f'{stage}_ms': (end - start) * 1000 for stage, start, end in zip(STAGES, marks, marks[1:])}
        row['total_ms'] = (marks[-1] - marks[0]) * 1000
        row['detections'] = len(boxes)
        return row


def summarize(timings: pd.DataFrame) -> dict:
    summary = {'frames': len(timings), 'detections': int(timings['detections'].sum())}
    for stage in (*STAGES, 'total'):
        stats = compute_stats(timings[f'{stage}_ms'].tolist())
        summary[stage] = {key: round(stats[key], 4) for key in ('mean_ms', 'p50_ms', 'p90_ms', 'p99_ms', 'max_ms')}
    summary['slowest_frame'] = int(timings.loc[timings['total_ms'].idxmax(), 'frame'])
    return summary


def main():
    args = parse_args()
    require_t4(gpu_info(), args.rehearsal)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu' and not args.rehearsal:
        sys.exit('PyTorch cannot use the GPU. Run scripts/smoke_test.py to find out why.')

    frames = load_frames_file(args.frames, args.limit)
    backend = create_backend(args.backend, args.models, device, args.rehearsal)
    start = time.perf_counter()
    backend.load()
    load_seconds = time.perf_counter() - start
    pipeline = Pipeline(backend, frames, args.conf, args.iou)

    start = time.perf_counter()
    for index in range(args.warmup):
        pipeline.process(index % len(frames))
    warmup_seconds = time.perf_counter() - start

    with run_folder(args.output) as folder:
        rows = []
        with GPUMonitor(folder / 'gpu.csv') as monitor:
            start = time.perf_counter()
            for number in range(args.passes):
                for index in range(len(frames)):
                    rows.append({'pass': number + 1, 'frame': index, **pipeline.process(index)})
            elapsed = time.perf_counter() - start

        timings = pd.DataFrame(rows)
        timings.round(4).to_csv(folder / 'timings.csv', index=False)
        write_json(folder / 'environment.json', environment())
        write_json(folder / 'summary.json', {
            'backend': args.backend,
            'rehearsal': args.rehearsal,
            'settings': {'warmup': args.warmup, 'passes': args.passes, 'conf': args.conf, 'iou': args.iou},
            'frames_checksum': frames.checksum,
            'load_seconds': round(load_seconds, 2),
            'warmup_seconds': round(warmup_seconds, 2),
            'frames_per_second': round(len(rows) / elapsed, 2),
            **summarize(timings),
            'gpu_log': monitor.summary(),
        })
    total = timings['total_ms']
    print(f'{args.backend}: median {total.median():.2f} ms, p99 {total.quantile(0.99):.2f} ms, '
          f'{len(rows) / elapsed:.1f} frames per second, {int(timings["detections"].sum())} detections')


if __name__ == '__main__':
    main()
