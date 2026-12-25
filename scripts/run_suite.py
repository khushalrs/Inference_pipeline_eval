"""Run a comparison: every setup once per block, in shuffled order, each in a new process.

Finished runs are skipped, so after an interruption on the same machine the same command
continues. A new machine gets a new session folder and starts again, because timings from two
machines must not be mixed.

Usage:
    python3 scripts/run_suite.py --suite speed --assets assets --runs runs --copy-to /content/drive/MyDrive/dashcam-bench/runs
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.backends import BACKENDS, model_file
from src.results import copy_file, copy_run, is_finished, read_json, sha256, write_json
from src.schedule import run_name, shuffled_blocks
from src.session import git_state, gpu_info, package_versions, require_t4, session_id

# Each setup is a name and the run_once.py options it uses.
SUITES = {
    # The main comparison.
    'speed': {'repeats': 5, 'setups': {name: ['--backend', name] for name in BACKENDS}},
    # Frame 198 was slow in Batch 02. Without a warm-up, a one-time cost shows only in the first pass.
    'first_pass': {'repeats': 1, 'setups': {
        name: ['--backend', name, '--warmup', '0', '--passes', '2'] for name in ('pytorch', 'trt_fp32')
    }},
}


def parse_args():
    p = argparse.ArgumentParser(description='Run a comparison in shuffled blocks')
    p.add_argument('--suite', required=True, choices=SUITES)
    p.add_argument('--assets', required=True, help='Folder with frames_640.npy, models and engines')
    p.add_argument('--runs', required=True, help='Folder for results on the local disk')
    p.add_argument('--copy-to', help='Folder on Drive that gets a copy after every run')
    p.add_argument('--repeats', type=int, help='Blocks to run instead of the suite default')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--attempt', type=int, default=1, help='Use a higher number to start again on the same machine')
    p.add_argument('--warmup', type=int, help='Warm-up frames for a rehearsal')
    p.add_argument('--limit', type=int, help='Use only the first frames')
    p.add_argument('--rehearsal', action='store_true', help='Check the code without a T4. Timings mean nothing')
    return p.parse_args()


def describe(args, repeats: int, setups: dict) -> dict:
    """Everything that must stay the same for the runs to be comparable."""
    files = {}
    for options in setups.values():
        path = Path(model_file(options[1], args.assets))
        if path.exists():
            files[path.name] = sha256(path)
        elif not args.rehearsal:
            sys.exit(f'{path} is missing. Run part 1 first.')
    if not args.rehearsal:
        ready = Path(args.assets) / 'ready.json'
        if not ready.exists():
            sys.exit(f'{ready} is missing. Finish part 1 first; its last check creates this file.')
        frozen = read_json(ready)['files']
        changed = [name for name, checksum in files.items() if frozen[name] != checksum]
        if changed:
            sys.exit(f'{", ".join(changed)} changed after part 1 was checked. Run scripts/check_ready.py again.')
    return {
        'suite': args.suite, 'repeats': repeats, 'seed': args.seed, 'limit': args.limit,
        'rehearsal': args.rehearsal, 'setups': setups, 'gpu': gpu_info(), 'git': git_state(),
        'packages': package_versions(), 'models': files,
        'frames': read_json(Path(args.assets) / 'frames_640.json')['sha256'],
        'order': shuffled_blocks(setups, repeats, args.seed),
    }


def check_plan(path: Path, plan: dict) -> None:
    """Write the plan the first time. Later, stop if anything that affects the results changed."""
    if path.exists():
        saved = read_json(path)
        changed = [key for key in plan if saved.get(key) != plan[key]]
        if changed:
            sys.exit(f'{", ".join(changed)} changed since this comparison started, so new runs would not be '
                     'comparable. Undo the change, or start again with --attempt 2 (then 3, and so on).')
    else:
        write_json(path, plan)


def main():
    args = parse_args()
    require_t4(gpu_info(), args.rehearsal)
    suite = SUITES[args.suite]
    repeats = args.repeats or suite['repeats']
    setups = suite['setups']
    session = session_id() + (f'-a{args.attempt}' if args.attempt > 1 else '')
    name = Path(f'rehearsal_{args.suite}' if args.rehearsal else args.suite) / session
    local = Path(args.runs) / name
    remote = Path(args.copy_to) / name if args.copy_to else None

    others = [p.name for p in (remote or local).parent.glob('*') if p.is_dir() and p.name != session]
    if others:
        print(f'Not used here, from other sessions: {", ".join(sorted(others))}')
    check_plan(local / 'plan.json', describe(args, repeats, setups))
    if remote:
        copy_file(local / 'plan.json', remote / 'plan.json')

    order = read_json(local / 'plan.json')['order']
    total = sum(map(len, order))
    extra = ['--rehearsal'] if args.rehearsal else []
    if args.limit:
        extra += ['--limit', str(args.limit)]
    if args.warmup is not None:
        extra += ['--warmup', str(args.warmup)]
    print(f'{args.suite}: {total} runs, session {session}')
    number, started, done_now = 0, time.monotonic(), 0
    for block, setups_in_order in enumerate(order):
        for setup in setups_in_order:
            number += 1
            run = run_name(block, setup)
            if not is_finished(local / run):
                print(f'[{number}/{total}] {run}', flush=True)
                command = [sys.executable, str(Path(__file__).with_name('run_once.py')), *extra, *setups[setup],
                           '--frames', str(Path(args.assets) / 'frames_640.npy'), '--models', args.assets,
                           '--output', str(local / run)]
                if subprocess.run(command).returncode:
                    sys.exit(f'{run} failed; see the error above. Finished runs are saved. '
                             'Run the same command again to continue.')
                done_now += 1
                left = (time.monotonic() - started) / done_now * (total - number)
                print(f'        about {left / 60:.0f} minutes left', flush=True)
            if remote and not is_finished(remote / run):
                copy_run(local / run, remote / run)
    print(f'All {total} runs are finished: {remote or local}')


if __name__ == '__main__':
    main()
