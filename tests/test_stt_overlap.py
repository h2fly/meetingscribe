"""SenseVoice STT: voice prints overlap decode, WAV blocks are read ahead."""
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import meetingscribe as ms  # noqa: E402


def test_prefetched_keeps_order():
    assert list(ms._prefetched(iter(range(50)), depth=3)) == list(range(50))


def test_prefetched_reraises_producer_error():
    def gen():
        yield 1
        raise ValueError("boom")
    out = []
    with pytest.raises(ValueError, match="boom"):
        for x in ms._prefetched(gen()):
            out.append(x)
    assert out == [1]


def test_prefetched_early_close_stops_producer():
    produced = []
    closed = threading.Event()

    def gen():
        try:
            for i in range(10_000):
                produced.append(i)
                yield i
        finally:
            closed.set()

    it = ms._prefetched(gen(), depth=2)
    assert next(it) == 0
    it.close()
    assert closed.wait(2.0)
    assert len(produced) < 20


def test_prefetched_reads_ahead_while_consumer_works():
    def gen():
        for i in range(4):
            time.sleep(0.1)          # producer work
            yield i
    t0 = time.time()
    for _ in ms._prefetched(gen(), depth=2):
        time.sleep(0.1)              # consumer work
    # serial would be ~0.8 s; overlapped ~0.5 s
    assert time.time() - t0 < 0.7
