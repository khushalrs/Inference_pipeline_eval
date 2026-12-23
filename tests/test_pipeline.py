import pytest

from src.pipeline import run_overlapped


def trace(depth, count=5):
    log, slots = [], {}

    def submit(slot, item):
        assert slot not in slots, 'slot reused before its result was collected'
        slots[slot] = item
        log.append(f'submit {item}')

    def collect(slot):
        item = slots.pop(slot)
        log.append(f'collect {item}')
        return item

    return list(run_overlapped(range(count), submit, collect, depth)), log


@pytest.mark.parametrize('depth', [1, 2, 3, 8])
def test_every_result_comes_back_in_order(depth):
    results, _ = trace(depth)
    assert results == [0, 1, 2, 3, 4]


def test_depth_one_finishes_each_frame_first():
    _, log = trace(1, 2)
    assert log == ['submit 0', 'collect 0', 'submit 1', 'collect 1']


def test_depth_two_starts_the_next_frame_before_collecting():
    _, log = trace(2, 3)
    assert log == ['submit 0', 'submit 1', 'collect 0', 'submit 2', 'collect 1', 'collect 2']


def test_depth_must_be_positive():
    with pytest.raises(ValueError):
        trace(0)
