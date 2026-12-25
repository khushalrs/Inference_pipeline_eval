import json

import pytest

from scripts import sync_drive
from src import session
from src.results import copy_run, is_finished, run_folder, write_json
from src.schedule import run_name, shuffled_blocks


def test_blocks_are_complete_shuffled_and_repeatable():
    setups = ['a', 'b', 'c', 'd', 'e', 'f', 'g']
    blocks = shuffled_blocks(setups, 5, seed=1)
    assert len(blocks) == 5 and all(sorted(block) == setups for block in blocks)
    assert len({tuple(block) for block in blocks}) > 1
    assert blocks == shuffled_blocks(setups, 5, seed=1) != shuffled_blocks(setups, 5, seed=2)
    assert run_name(0, 'onnx') == 'b01_onnx'


def test_an_interrupted_run_does_not_count_as_finished(tmp_path):
    run = tmp_path / 'b01_onnx'
    with pytest.raises(KeyboardInterrupt), run_folder(run) as folder:
        (folder / 'timings.csv').write_text('half')
        raise KeyboardInterrupt
    assert not is_finished(run)
    with run_folder(run) as folder:
        assert not list(folder.iterdir()), 'left-over files must not leak into the new run'
        write_json(folder / 'summary.json', {'ok': True})
    assert is_finished(run)
    copy_run(run, tmp_path / 'drive' / 'b01_onnx')
    assert is_finished(tmp_path / 'drive' / 'b01_onnx')


def test_only_a_t4_is_accepted():
    session.require_t4({'name': 'Tesla T4'})
    session.require_t4({}, rehearsal=True)
    for gpu in ({}, {'name': 'NVIDIA A100-SXM4-40GB'}, {'name': 'Tesla T40'}):
        with pytest.raises(SystemExit):
            session.require_t4(gpu)


def test_a_new_machine_gets_a_new_session(tmp_path, monkeypatch):
    path = str(tmp_path / 'session.json')
    monkeypatch.setattr(session, '_machine_id', lambda: 'machine 1')
    first = session.session_id(path)
    assert session.session_id(path) == first
    monkeypatch.setattr(session, '_machine_id', lambda: 'machine 2')
    assert session.session_id(path) != first


def test_drive_copy_is_checked(tmp_path):
    local, drive, new = tmp_path / 'local', tmp_path / 'drive', tmp_path / 'new'
    for folder in (local, drive, new):
        folder.mkdir()
    (local / 'engine').write_bytes(b'12345')
    (local / 'frames.partial').write_bytes(b'half')
    sync_drive.save(local, drive)
    sync_drive.restore(new, drive)
    assert [p.name for p in new.iterdir()] == ['engine']
    (drive / 'engine').write_bytes(b'54321')
    (new / 'engine').unlink()
    with pytest.raises(SystemExit):
        sync_drive.restore(new, drive)
    assert not (new / 'engine').exists()
    assert set(json.loads((drive / 'checksums.json').read_text())) == {'engine'}
