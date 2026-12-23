"""Scheduling for the overlapped pipeline. No GPU code here, so it can be unit tested."""

from collections import deque


def run_overlapped(items, submit, collect, depth: int):
    """Keep up to `depth` items in flight and yield results in order.

    submit(slot, item) starts work and must return without waiting for it.
    collect(slot) waits for that slot's work and returns its result.
    A slot is reused only after its result has been collected, so its buffers are never
    overwritten while the GPU still reads them. depth=1 is the ordinary one-at-a-time pipeline.
    """
    if depth < 1:
        raise ValueError('depth must be at least 1')
    in_flight = deque()
    for index, item in enumerate(items):
        if len(in_flight) == depth:
            yield collect(in_flight.popleft())
        slot = index % depth
        submit(slot, item)
        in_flight.append(slot)
    while in_flight:
        yield collect(in_flight.popleft())
