"""The rules for turning timings into statements, fixed before any result was seen."""

import math
import statistics

# 97.5th percentile of Student's t for 1 to 9 degrees of freedom, for 95% ranges.
T_VALUES = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262)


def ratio_range(times_a: list, times_b: list) -> dict:
    """How many times faster B is than A, from paired blocks, with a 95% range.

    Each pair ran in the same block, so slow drift of the machine mostly cancels out.
    """
    if len(times_a) != len(times_b):
        raise ValueError('Both setups need one time per block')
    logs = [math.log(a / b) for a, b in zip(times_a, times_b)]
    middle = statistics.fmean(logs)
    if not 2 <= len(logs) <= len(T_VALUES) + 1:
        return {'ratio': math.exp(middle), 'low': None, 'high': None}
    margin = T_VALUES[len(logs) - 2] * statistics.stdev(logs) / math.sqrt(len(logs))
    return {'ratio': math.exp(middle), 'low': math.exp(middle - margin), 'high': math.exp(middle + margin)}


def speed_sentence(name_a: str, name_b: str, result: dict) -> str:
    """Say 'faster' only if the 95% range leaves out 1."""
    if result['low'] is None:
        return f'{name_b} against {name_a}: not enough blocks to tell'
    span = f'95% range {result["low"]:.2f} to {result["high"]:.2f}'
    if result['low'] > 1:
        return f'{name_b} is {result["ratio"]:.2f} times as fast as {name_a} ({span})'
    if result['high'] < 1:
        return f'{name_b} is slower than {name_a}: {result["ratio"]:.2f} times its speed ({span})'
    return f'No clear difference between {name_a} and {name_b} ({span})'


def slow_frame_verdict(first: float, second: float, typical: float) -> str:
    """Explain a frame that was slow, from its time in two passes in one process."""
    slow_first, slow_second = first > 5 * typical, second > 5 * typical
    if slow_first and not slow_second:
        return 'one-time setup cost: slow in the first pass only'
    if slow_first and slow_second:
        return 'caused by the frame itself: slow in both passes'
    if slow_second:
        return 'unexplained: slow in the second pass only'
    return 'not reproduced: normal in both passes'
