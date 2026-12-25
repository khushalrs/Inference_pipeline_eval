"""Order the runs of a comparison. No GPU code here, so it can be unit tested."""

import random


def shuffled_blocks(setups, repeats: int, seed: int) -> list:
    """Return `repeats` blocks. Each has every setup once, in a new order fixed by the seed."""
    setups = list(setups)
    if len(set(setups)) != len(setups):
        raise ValueError('setups must be different from each other')
    order = random.Random(seed)
    return [order.sample(setups, len(setups)) for _ in range(repeats)]


def run_name(block: int, setup: str) -> str:
    return f'b{block + 1:02d}_{setup}'
