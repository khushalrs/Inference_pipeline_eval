"""Install the two pinned environments on Colab and check that they work.

    speed    every timing and accuracy run
    convert  only converts the model to FP16 and INT8

Run it with Colab's own Python. It uses only the standard library.

Usage:
    python3 scripts/setup_env.py --envs /content/envs --convert
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.results import sha256
from src.session import gpu_info, require_t4

PYTORCH = 'https://download.pytorch.org/whl/'
NVIDIA = 'https://pypi.nvidia.com'


def parse_args():
    p = argparse.ArgumentParser(description='Install the pinned environments')
    p.add_argument('--envs', default='/content/envs')
    p.add_argument('--convert', action='store_true', help='Also install the conversion environment (part 1 only)')
    p.add_argument('--cuda', choices=['12', '13'], help='Override the choice made from the driver version')
    return p.parse_args()


def run(*command) -> None:
    if subprocess.run([str(part) for part in command]).returncode:
        sys.exit(f'Failed: {" ".join(map(str, command))}')


def install(folder: Path, name: str, index: str) -> None:
    lock = ROOT / 'requirements' / f'{name}.lock.txt'
    marker = folder / 'installed.txt'
    wanted = sha256(lock)
    if marker.exists() and marker.read_text() == wanted:
        print(f'{folder.name}: already installed')
        return
    print(f'{folder.name}: installing {lock.name} (a few minutes) ...', flush=True)
    shutil.rmtree(folder, ignore_errors=True)
    run('uv', 'venv', '--quiet', '--python', '3.12', folder)
    # Every version is pinned, so it is safe to look in all three package indexes.
    run('uv', 'pip', 'install', '--quiet', '--python', folder / 'bin' / 'python', '--index-strategy', 'unsafe-best-match',
        '--index', NVIDIA, '--index', PYTORCH + index, '-r', lock)
    marker.write_text(wanted)


def main():
    args = parse_args()
    gpu = gpu_info()
    require_t4(gpu)
    # CUDA 13 needs driver 580 or newer.
    cuda = args.cuda or ('13' if int(gpu['driver'].split('.')[0]) >= 580 else '12')
    print(f'{gpu["name"]}, driver {gpu["driver"]}, {gpu["memory"]}: using CUDA {cuda} packages')
    if not shutil.which('uv'):
        run(sys.executable, '-m', 'pip', 'install', '--quiet', 'uv')

    envs = Path(args.envs)
    install(envs / 'speed', f'speed-cu{cuda}', 'cu130' if cuda == '13' else 'cu126')
    run(envs / 'speed' / 'bin' / 'python', ROOT / 'scripts' / 'smoke_test.py')
    if args.convert:
        install(envs / 'convert', 'convert', 'cpu')
        run(envs / 'convert' / 'bin' / 'python', '-c',
            'import modelopt.onnx.autocast, modelopt.onnx.quantization; print("  ok  ModelOpt")')
    print('The environments are ready.')


if __name__ == '__main__':
    main()
