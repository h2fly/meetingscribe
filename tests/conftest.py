"""Shared fixtures for every test module."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import meetingscribe as ms


@pytest.fixture(autouse=True)
def _reset_mt_load_state(monkeypatch):
    """`_load_mt_backend` remembers its last failure for a minute
    (`_mt_load_failure`) and pauses between retries: a test that makes the
    load fail must not turn the next test's load into a cached error, and no
    test should sleep through the backoff."""
    monkeypatch.setattr(ms, "_mt_load_failure", {"at": 0.0, "error": ""})
    monkeypatch.setattr(ms, "_MT_LOAD_BACKOFF_SECS", (0.0, 0.0))
