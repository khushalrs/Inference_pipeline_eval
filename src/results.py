"""Save files so that an interrupted job never leaves something that looks finished."""

import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

SUMMARY = 'summary.json'  # written last, so its presence means the run finished


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.partial')
    partial.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(partial, path)


def read_json(path) -> dict:
    return json.loads(Path(path).read_text())


def copy_file(source, target) -> None:
    """Copy under a temporary name, then rename."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.partial')
    shutil.copyfile(source, partial)
    if partial.stat().st_size != Path(source).stat().st_size:
        raise OSError(f'Copy of {source} to {target} is incomplete. Is Drive full?')
    os.replace(partial, target)


def is_finished(folder) -> bool:
    return (Path(folder) / SUMMARY).is_file()


@contextmanager
def run_folder(final):
    """Yield a temporary folder that becomes `final` only if the block succeeds."""
    final = Path(final)
    partial = final.with_name(final.name + '.partial')
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    yield partial
    if not is_finished(partial):
        raise RuntimeError(f'{final.name} did not write {SUMMARY}')
    if final.exists():
        shutil.rmtree(final)
    partial.rename(final)


def copy_run(source, target) -> None:
    """Copy a finished run folder, for example to Drive. The summary goes last."""
    files = sorted(Path(source).iterdir(), key=lambda p: p.name == SUMMARY)
    for file in files:
        copy_file(file, Path(target) / file.name)
