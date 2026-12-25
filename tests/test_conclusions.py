import pytest

from scripts.check_ready import evaluate
from src.conclusions import ratio_range, slow_frame_verdict, speed_sentence
from src.engine_report import count_precisions
from src.gpu_monitor import COLUMNS, summarize_log


def test_clear_difference():
    result = ratio_range([10, 10.2, 9.9, 10.1, 10], [5, 5.1, 5, 5, 5.1])
    assert result['low'] > 1.9 and result['high'] < 2.1
    assert speed_sentence('A', 'B', result).startswith('B is 1.9') or 'B is 2.0' in speed_sentence('A', 'B', result)
    assert 'slower' in speed_sentence('B', 'A', ratio_range([5, 5.1, 5], [10, 10.2, 9.9]))


def test_unclear_and_missing_results():
    assert 'No clear difference' in speed_sentence('A', 'B', ratio_range([10, 9, 11, 10, 9], [9, 10, 10, 11, 9]))
    assert 'not enough' in speed_sentence('A', 'B', ratio_range([10], [5]))
    with pytest.raises(ValueError):
        ratio_range([1, 2], [1])


def test_ratio_range_matches_a_hand_calculation():
    # Log ratios are ln 2 and ln 4: mean 1.0397, standard error 0.3466, t = 12.706.
    result = ratio_range([2, 4], [1, 1])
    assert result['ratio'] == pytest.approx(2.8284, abs=1e-3)
    assert result['low'] == pytest.approx(0.0346, abs=1e-3)


@pytest.mark.parametrize('first, second, words', [
    (70, 2, 'one-time'), (70, 60, 'frame itself'), (2, 70, 'second pass only'), (2, 2, 'not reproduced'),
])
def test_slow_frame(first, second, words):
    assert words in slow_frame_verdict(first, second, typical=2)


def test_engine_layer_types():
    layer = lambda kind, name: {'Name': name, 'LayerType': 'x', 'Inputs': [{'Datatype': kind}]}
    report = {'Layers': [layer('Int8', 'conv_1'), layer('Half', 'conv_2'), layer('Float', 'softmax'), 'name only']}
    assert count_precisions(report) == {
        'all': {'int8': 1, 'fp16': 1, 'fp32': 1}, 'convolution': {'int8': 1, 'fp16': 1},
    }


def ready_inputs():
    size = {'fp32': 11, 'fp16': 6, 'int8': 4}
    engines = {p: {'engine_mb': size[p], 'sha256': p, 'layers': {'convolution': {p: 80, 'fp32': 2} if p != 'fp32' else {p: 82}, 'all': {}}}
               for p in size}
    matches = {p: {'found_share': 0.999, 'model_sha256': p} for p in size}
    scores = {p: {'map': 40.0, 'model_sha256': p} for p in size} | {'pytorch': {'map': 40.1}}
    return engines, {p: p for p in size}, matches, scores


def test_ready_only_when_every_check_passes():
    assert all(passed for passed, _ in evaluate(*ready_inputs()))
    engines, onnx, matches, scores = ready_inputs()
    engines['fp16'] |= {'engine_mb': 11, 'layers': {'convolution': {'fp32': 82}, 'all': {}}}  # the Batch 02 mistake
    assert sum(not passed for passed, _ in evaluate(engines, onnx, matches, scores)) == 2
    engines, onnx, matches, scores = ready_inputs()
    scores['int8']['map'] = 35
    assert [m for passed, m in evaluate(engines, onnx, matches, scores) if not passed] == [
        'INT8 loses 5.10 mAP points on the tuning images (limit 2.0)']
    assert all(passed for passed, _ in evaluate(engines, onnx, matches, scores, accept_int8_loss=True))
    matches['int8']['model_sha256'] = 'old'
    assert not all(passed for passed, _ in evaluate(engines, onnx, matches, scores, accept_int8_loss=True))


def test_gpu_log_survives_a_cut_off_line(tmp_path):
    log = tmp_path / 'gpu.csv'
    rows = ['1,60,1500,5000,68,95,900,4', '2,75,900,5000,60,95,900,36', '3,75,9']
    log.write_text(','.join(COLUMNS) + '\n' + '\n'.join(rows))
    summary = summarize_log(log)
    assert summary['samples'] == 2 and summary['temperature_max_c'] == 75
    assert summary['power_limited_share'] == 1 and summary['overheating_share'] == 0.5
