"""TensorRT pipeline with overlapped frames.

With --depth 2, the GPU works on one frame while the CPU finishes the previous one and
prepares the next. --depth 1 runs the same code one frame at a time, so the two runs
differ only in overlap.

Compare the runs by frames per second over the whole clip. Overlap raises throughput, but
each frame may take longer from start to result, so both are reported.

Usage:
    python3 scripts/run_cuda_streams_video.py --engine models/yolo11n_fp32.engine --depth 1 \
        --results results/b03_overlap_depth1.csv
    python3 scripts/run_cuda_streams_video.py --engine models/yolo11n_fp32.engine --depth 2 \
        --results results/b03_overlap_depth2.csv
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.metrics import compute_stats
from src.pipeline import run_overlapped
from src.postprocessing import run_nms, scale_boxes
from src.preprocessing import to_numpy_input
from src.trt_runner import TRTRunner
from src.video_io import load_frames


def parse_args():
    p = argparse.ArgumentParser(description='Overlapped TensorRT pipeline')
    p.add_argument('--video', default='data/clip.mp4')
    p.add_argument('--engine', default='models/yolo11n_fp32.engine')
    p.add_argument('--results', default='results/b03_overlap_depth2.csv')
    p.add_argument('--depth', type=int, default=2, help='Frames in flight; 1 means no overlap')
    p.add_argument('--input-size', type=int, default=640)
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--iou', type=float, default=0.45)
    p.add_argument('--warmup', type=int, default=20)
    return p.parse_args()


class Slot:
    """Buffers and execution context for one frame in flight."""

    def __init__(self, runner: TRTRunner):
        self.host = torch.zeros(runner.input_shape, dtype=runner._in_buf.dtype).pin_memory()
        self.input = torch.zeros_like(runner._in_buf)
        self.output = torch.zeros_like(runner._out_buf)
        self.context = runner.engine.create_execution_context()
        self.context.set_tensor_address(runner._in_name, self.input.data_ptr())
        self.context.set_tensor_address(runner._out_name, self.output.data_ptr())
        self.copied = torch.cuda.Event()
        self.done = torch.cuda.Event()


class OverlappedPipeline:
    def __init__(self, engine_path: str, depth: int, conf: float, iou: float):
        self.runner = TRTRunner(engine_path)
        self.slots = [Slot(self.runner) for _ in range(depth)]
        self.copy_stream = torch.cuda.Stream()
        self.infer_stream = torch.cuda.Stream()
        self.conf, self.iou = conf, iou

    def submit(self, index: int, frame) -> None:
        """Prepare a frame, queue its copy and inference, and return without waiting."""
        slot = self.slots[index]
        slot.started = time.perf_counter()
        slot.frame = frame
        slot.host.copy_(torch.from_numpy(to_numpy_input(frame[0])))
        with torch.cuda.stream(self.copy_stream):
            slot.input.copy_(slot.host, non_blocking=True)
            slot.copied.record(self.copy_stream)
        self.infer_stream.wait_event(slot.copied)
        if not slot.context.execute_async_v3(self.infer_stream.cuda_stream):
            raise RuntimeError('TensorRT inference failed')
        slot.done.record(self.infer_stream)

    def collect(self, index: int) -> dict:
        """Wait for a frame, then filter its boxes."""
        slot = self.slots[index]
        slot.done.synchronize()
        _, pad, original_shape = slot.frame
        detections = run_nms(slot.output.float(), self.conf, self.iou)[0]
        if len(detections):
            detections[:, :4] = scale_boxes(detections[:, :4], original_shape, slot.input.shape[-2:], pad)
        detections = detections.cpu()
        return {
            'latency_ms': (time.perf_counter() - slot.started) * 1000,
            'detections': len(detections),
        }

    def run(self, frames) -> list:
        return list(run_overlapped(frames, self.submit, self.collect, len(self.slots)))


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit('A CUDA GPU is required.')
    if not os.path.exists(args.engine):
        sys.exit(f'Engine not found: {args.engine}. Run scripts/build_tensorrt_engine.py first.')

    shape = (args.input_size, args.input_size)
    buffered, _, width, height = load_frames(args.video, input_shape=shape)
    frames = [(image, pad, (height, width)) for image, pad in buffered]
    pipeline = OverlappedPipeline(args.engine, args.depth, args.conf, args.iou)

    blank = (np.full((*shape, 3), 114, dtype=np.uint8), (0, 0), (height, width))
    pipeline.run([blank] * args.warmup)
    torch.cuda.synchronize()

    start = time.perf_counter()
    rows = pipeline.run(frames)
    elapsed = time.perf_counter() - start

    latency = compute_stats([row['latency_ms'] for row in rows])
    summary = {
        'engine': os.path.basename(args.engine),
        'depth': args.depth,
        'frames': len(rows),
        'frames_per_second': round(len(rows) / elapsed, 1),
        'latency_p50_ms': round(latency['p50_ms'], 2),
        'latency_p99_ms': round(latency['p99_ms'], 2),
        'detections': sum(row['detections'] for row in rows),
        'gpu': torch.cuda.get_device_name(0),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.results)), exist_ok=True)
    pd.DataFrame(rows).round(3).to_csv(args.results, index_label='frame')
    with open(os.path.splitext(args.results)[0] + '.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
