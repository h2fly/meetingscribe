"""History lists a recording in progress as 录音中, not 录音已删除.

While recording, the audio is spooled to a hidden `.<stem>.wav.part` and the
linked calendar event's `.meta.json` is already written; the `.wav` appears
only at stop.
"""
import os
import time
from pathlib import Path

import pytest

import meetingscribe as ms

STEM = "20261217_140922.跟 VP 同步预算"


@pytest.fixture(autouse=True)
def _not_recording():
    ms._recording_active.clear()
    yield
    ms._recording_active.clear()


def _part(tmp_path: Path, stem=STEM, age: float = 0.0) -> Path:
    part = tmp_path / f".{stem}.wav.part"
    part.write_bytes(b"\0" * 4096)
    if age:
        t = time.time() - age
        os.utime(part, (t, t))
    return part


def test_part_matches_the_recorder_spool_name(tmp_path):
    wav = tmp_path / f"{STEM}.wav"
    part = ms.MultiStreamRecorder._spool_part_path(wav)
    assert part.name.startswith(".") and part.name.endswith(ms._SPOOL_PART_SUFFIX)
    assert part.name[1:-len(ms._SPOOL_PART_SUFFIX)] == STEM


def test_meta_plus_part_is_recording_not_deleted(tmp_path):
    (tmp_path / f"{STEM}.meta.json").write_text("{}", encoding="utf-8")
    _part(tmp_path)
    [m] = ms._scan_meeting_artifacts(tmp_path)
    assert m["recording"] is True and m["audio_exists"] is False
    assert m["stem"] == STEM
    assert not ms._pipeline_can_run(m)


def test_part_alone_lists_the_meeting(tmp_path):
    _part(tmp_path)
    [m] = ms._scan_meeting_artifacts(tmp_path)
    assert m["recording"] is True and m["stem"] == STEM


def test_stale_part_with_nothing_recording_is_not_live(tmp_path):
    _part(tmp_path, age=ms._ORPHAN_PART_MIN_AGE_SEC + 30)
    [m] = ms._scan_meeting_artifacts(tmp_path)
    assert m["recording"] is False


def test_old_part_is_live_while_this_process_records(tmp_path):
    # Spooling can stall (a write error keeps audio in memory) while the
    # recording itself goes on.
    _part(tmp_path, age=ms._ORPHAN_PART_MIN_AGE_SEC + 30)
    ms._recording_active.set()
    [m] = ms._scan_meeting_artifacts(tmp_path)
    assert m["recording"] is True


def test_saved_recording_is_no_longer_recording(tmp_path):
    (tmp_path / f"{STEM}.wav").write_bytes(b"\0" * 4096)
    (tmp_path / f"{STEM}.meta.json").write_text("{}", encoding="utf-8")
    [m] = ms._scan_meeting_artifacts(tmp_path)
    assert m["recording"] is False and m["audio_exists"] is True
    assert ms._pipeline_can_run(m)


def test_part_does_not_move_mtime(tmp_path):
    # The spool file is rewritten every second; a scan that changes on every
    # look would make History rebuild its list each time.
    meta = tmp_path / f"{STEM}.meta.json"
    meta.write_text("{}", encoding="utf-8")
    t = time.time() - 300
    os.utime(meta, (t, t))
    _part(tmp_path)
    [m] = ms._scan_meeting_artifacts(tmp_path)
    assert m["mtime"] == pytest.approx(t)


def test_unrelated_hidden_files_are_ignored(tmp_path):
    (tmp_path / ".DS_Store").write_bytes(b"x")
    (tmp_path / ".notatimestamp.wav.part").write_bytes(b"x")
    assert ms._scan_meeting_artifacts(tmp_path) == []
