"""Turn saved runs into tables and statements. Needs no GPU, so it also runs on a laptop.

Usage:
    python3 scripts/summarize.py --runs runs --assets assets --output results/summary
"""

import argparse
import os
import statistics
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.conclusions import ratio_range, slow_frame_verdict, speed_sentence
from src.results import is_finished, read_json, write_json
from src.schedule import run_name

LABELS = {
    'pytorch': 'PyTorch', 'pytorch_fused': 'PyTorch, layers merged', 'compile': 'torch.compile', 'onnx': 'ONNX Runtime',
    'trt_fp32': 'TensorRT FP32', 'trt_fp16': 'TensorRT FP16', 'trt_int8': 'TensorRT INT8',
}
COMPARISONS = [
    ('pytorch', 'pytorch_fused'), ('pytorch', 'compile'), ('onnx', 'compile'), ('pytorch', 'trt_fp32'),
    ('onnx', 'trt_fp32'), ('trt_fp32', 'trt_fp16'), ('trt_fp32', 'trt_int8'), ('trt_fp16', 'trt_int8'),
]
MIN_BLOCKS = 3
SLOW_FRAME = 198


def parse_args():
    p = argparse.ArgumentParser(description='Summarize saved runs')
    p.add_argument('--runs', required=True)
    p.add_argument('--assets', help='Folder with the engine details, for engine sizes')
    p.add_argument('--output', required=True)
    p.add_argument('--session', help='Use this speed session instead of the most complete one')
    p.add_argument('--rehearsal', action='store_true', help='Read rehearsal runs. Their numbers mean nothing')
    return p.parse_args()


def complete_blocks(session: Path) -> list:
    """Summaries per block, using only blocks in which every setup finished."""
    order = read_json(session / 'plan.json')['order']
    return [
        {setup: read_json(session / run_name(number, setup) / 'summary.json') for setup in block}
        for number, block in enumerate(order)
        if all(is_finished(session / run_name(number, setup)) for setup in block)
    ]


def best_session(folder: Path, wanted: str = None) -> tuple:
    """The session with the most complete blocks; the newest one if several tie."""
    sessions = [p.parent for p in sorted(folder.glob('*/plan.json')) if wanted in (None, p.parent.name)]
    if not sessions:
        sys.exit(f'No runs found in {folder}')
    best = max(sessions, key=lambda s: (len(complete_blocks(s)), s.name))
    return best, complete_blocks(best)


def speed_table(blocks: list, sizes: dict, memory: dict) -> pd.DataFrame:
    rows = []
    for setup in (name for name in LABELS if name in blocks[0]):
        runs = [block[setup] for block in blocks]
        medians = [run['total']['p50_ms'] for run in runs]
        rows.append({
            'runtime': LABELS[setup],
            'median_ms': statistics.median(medians), 'lowest_ms': min(medians), 'highest_ms': max(medians),
            'p99_ms': statistics.median(run['total']['p99_ms'] for run in runs),
            'frames_per_second': round(statistics.median(run['frames_per_second'] for run in runs), 1),
            **{f'{stage}_ms': statistics.median(run[stage]['p50_ms'] for run in runs)
               for stage in ('prepare', 'upload', 'model', 'postprocess')},
            'engine_mb': sizes.get(setup), 'gpu_memory_mb': memory.get(setup),
            'detections': runs[0]['detections'],
        })
    return pd.DataFrame(rows).round(3)


def warnings(blocks: list) -> list:
    """Reasons to doubt the comparison."""
    found = []
    if len(blocks) < MIN_BLOCKS:
        found.append(f'Only {len(blocks)} complete blocks; at least {MIN_BLOCKS} are needed for a conclusion.')
    runs = [run for block in blocks for run in block.values()]
    uploads = {setup: statistics.median(block[setup]['upload']['p50_ms'] for block in blocks) for setup in blocks[0]}
    if max(uploads.values()) > 1.25 * min(uploads.values()):
        found.append(f'Upload times differ by more than 25% between runtimes: {uploads}')
    hot = [run['gpu_log'].get('overheating_share', 0) > 0 for run in runs]
    if any(hot):
        found.append(f'The GPU slowed down from heat in {sum(hot)} of {len(runs)} runs.')
    if not all(run['gpu_log'] for run in runs):
        found.append('Some runs have no GPU log.')
    for setup in blocks[0]:
        if len({block[setup]['detections'] for block in blocks}) > 1:
            found.append(f'{LABELS[setup]} found a different number of objects in different blocks.')
    return found


def slow_frame(folder: Path) -> dict:
    """Was frame 198 slow because of a one-time cost, or because of the frame?"""
    results = {}
    sessions = sorted(p for p in folder.glob('*') if (p / 'plan.json').exists())
    for run in sorted(sessions[-1].glob('b01_*')) if sessions else []:
        if not is_finished(run):
            continue
        timings = pd.read_csv(run / 'timings.csv')
        # The first frames always pay start-up costs, so they are left out here.
        times = timings.loc[timings['frame'] >= 20].pivot(index='frame', columns='pass', values='postprocess_ms')
        entry = {'typical_ms': round(float(times.median().median()), 2),
                 'slowest_first_pass': int(times[1].idxmax()), 'slowest_second_pass': int(times[2].idxmax())}
        if SLOW_FRAME in times.index:
            first, second = times.loc[SLOW_FRAME, 1], times.loc[SLOW_FRAME, 2]
            entry |= {'first_pass_ms': round(first, 2), 'second_pass_ms': round(second, 2),
                      'verdict': slow_frame_verdict(first, second, entry['typical_ms'])}
        results[run.name.removeprefix('b01_')] = entry
    return results


def main():
    args = parse_args()
    runs, output = Path(args.runs), Path(args.output)
    prefix = 'rehearsal_' if args.rehearsal else ''
    session, blocks = best_session(runs / f'{prefix}speed', args.session)
    if not blocks:
        sys.exit(f'No block is complete in {session}')

    sizes = {}
    for precision in ('fp32', 'fp16', 'int8') if args.assets else ():
        details = Path(args.assets) / f'yolo11n_{precision}.engine.json'
        if details.exists():
            sizes[f'trt_{precision}'] = read_json(details)['engine_mb']
    memory = {}
    for path in sorted((runs / 'memory').glob('*/memory.json')):
        saved = read_json(path)
        if saved['rehearsal'] == args.rehearsal:
            memory = {name: value['process_mb'] for name, value in saved['memory'].items()}

    table = speed_table(blocks, sizes, memory)
    comparisons = {}
    for a, b in COMPARISONS:
        if a in blocks[0] and b in blocks[0]:
            result = ratio_range(*([block[name]['total']['p50_ms'] for block in blocks] for name in (a, b)))
            comparisons[f'{b} / {a}'] = {**result, 'sentence': speed_sentence(LABELS[a], LABELS[b], result)}
    originals = {
        path.parent.name: {key: read_json(path)[key] for key in ('fps', 'published_fps')}
        for path in sorted((runs / f'{prefix}original').glob('*/*/summary.json'))
    }
    findings = {
        'rehearsal': args.rehearsal, 'session': session.name, 'complete_blocks': len(blocks),
        'warnings': warnings(blocks), 'comparisons': comparisons,
        'original_scripts': originals, 'frame_198': slow_frame(runs / f'{prefix}first_pass'),
    }
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / 'speed.csv', index=False)
    write_json(output / 'findings.json', findings)

    if args.rehearsal:
        print('REHEARSAL: these numbers mean nothing.\n')
    print(f'Session {session.name}, {len(blocks)} complete blocks\n')
    print(table.to_string(index=False))
    print('\n' + '\n'.join(entry['sentence'] for entry in comparisons.values()))
    for name, entry in originals.items():
        print(f'Original {name} script: {entry["fps"]} frames per second today, {entry["published_fps"]} published')
    for name, entry in findings['frame_198'].items():
        print(f'Frame 198, {name}: {entry.get("verdict", "not in this run")}')
    print('\n' + ('\n'.join(f'WARNING: {text}' for text in findings['warnings']) or 'No warnings.'))
    print(f'\nSaved to {output}')


if __name__ == '__main__':
    main()
