"""Catch notebooks and published numbers that no longer match the code and data."""

import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
BATCH_02 = ROOT / 'experiments' / 'batch_02_pipeline_fixes'


@pytest.mark.parametrize('notebook', sorted(p.name for p in (ROOT / 'notebooks').glob('*.ipynb')))
def test_notebook_commands_use_real_options(notebook):
    cells = json.loads((ROOT / 'notebooks' / notebook).read_text())['cells']
    code = '\n'.join(''.join(c['source']) for c in cells if c['cell_type'] == 'code').replace('\\\n', ' ')
    commands = re.findall(r'!\S*python3? (scripts/\w+\.py)([^\n]*)', code)
    assert commands
    for script, arguments in commands:
        accepted = set(re.findall(r"add_argument\('(--[\w-]+)'", (ROOT / script).read_text()))
        unknown = set(re.findall(r'(--[a-z][\w-]*)', arguments)) - accepted
        assert not unknown, f'{script} does not accept {unknown}'


@pytest.mark.parametrize('name, fps', [('pytorch', 63), ('compile', 85), ('onnx_cuda', 81), ('trt_fp32', 120)])
def test_readme_speeds_match_raw_timings(name, fps):
    raw = pd.read_csv(BATCH_02 / f'b02_{name}_raw_timings.csv').iloc[20:]
    assert round(1000 / raw['total_ms'].mean()) == fps
    assert re.search(rf'\|\s*\**{fps}\**\s*\|', (ROOT / 'README.md').read_text())
