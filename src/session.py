"""Identify the machine a result came from. Standard library only, so it runs in any environment."""

import json
import os
import platform
import secrets
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

REQUIRED_GPU = 'Tesla T4'
SESSION_FILE = '/content/bench/session.json'  # local disk, so a new machine never inherits it
PACKAGES = (
    'torch', 'torchvision', 'tensorrt-cu13', 'tensorrt-cu12', 'onnxruntime-gpu', 'onnxruntime',
    'onnx', 'nvidia-modelopt', 'ultralytics', 'opencv-python', 'numpy', 'pycocotools',
)
ROOT = Path(__file__).resolve().parents[1]


def _output(*command) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def gpu_info() -> dict:
    """Name, driver, memory and ID of the first GPU, or an empty dict without one."""
    fields = ('name', 'driver_version', 'memory.total', 'uuid')
    lines = _output('nvidia-smi', f'--query-gpu={",".join(fields)}', '--format=csv,noheader').splitlines()
    if not lines:
        return {}
    name, driver, memory, uuid = (value.strip() for value in lines[0].split(','))
    return {'name': name, 'driver': driver, 'memory': memory, 'uuid': uuid}


def require_t4(gpu: dict, rehearsal: bool = False) -> None:
    """Stop unless this is a T4. A rehearsal checks the code on any machine and is labelled as such."""
    if rehearsal:
        return
    if gpu.get('name') != REQUIRED_GPU:
        sys.exit(f'This project only runs on a {REQUIRED_GPU}; found {gpu.get("name") or "no GPU"}. '
                 'In Colab choose Runtime > Change runtime type > T4 GPU.')


def _machine_id() -> str:
    try:
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:
        boot = platform.node()
    return f'{boot}|{gpu_info().get("uuid", "no-gpu")}'


def session_id(path: str = None) -> str:
    """Return this machine's session ID, creating one the first time or when the machine changes."""
    file = Path(path or os.environ.get('BENCH_SESSION_FILE', SESSION_FILE))
    machine = _machine_id()
    if file.exists():
        saved = json.loads(file.read_text())
        if saved['machine'] == machine:
            return saved['id']
    new = {'id': f'{time.strftime("%Y%m%d-%H%M")}-{secrets.token_hex(2)}', 'machine': machine}
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(new))
    return new['id']


def package_versions() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return versions


def git_state() -> dict:
    return {
        'commit': _output('git', '-C', str(ROOT), 'rev-parse', 'HEAD'),
        'modified': bool(_output('git', '-C', str(ROOT), 'status', '--porcelain', '--untracked-files=no')),
    }


def _proc_value(path: str, key: str) -> str:
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith(key):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return ''


def environment() -> dict:
    """Everything needed to explain a result later."""
    return {
        'session': session_id(),
        'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'gpu': gpu_info(),
        'cpu': _proc_value('/proc/cpuinfo', 'model name') or platform.processor(),
        'cpu_cores': os.cpu_count(),
        'memory': _proc_value('/proc/meminfo', 'MemTotal'),
        'python': platform.python_version(),
        'packages': package_versions(),
        'git': git_state(),
    }
