"""Writing the WAV while recording (`MultiStreamRecorder._spool_tick`).

Stop used to encode the whole session: 13.2 s after a 134-minute meeting.
Spooled, stop writes only what the last tick left behind and renames the
`.part` file into place; the bytes must be exactly what the old one-shot
`save` produced.
"""
import os
import time
import wave

import numpy as np
import pytest

import meetingscribe as ms


def _chunks(rng, sizes, ch=1):
    return [rng.uniform(-1.5, 1.5, (n, ch)).astype(np.float32) for n in sizes]


def _read(path):
    with wave.open(str(path)) as wf:
        n = wf.getnframes()
        return n, np.frombuffer(wf.readframes(n), dtype=np.int16).reshape(-1, 2)


def _recorder(tmp_path, spool=True):
    rec = ms.MultiStreamRecorder(["sys", "mic"], 48000, role_labels=["system", "mic"])
    rec.recording = True
    rec._frames = {"sys": [], "mic": []}
    if spool:
        rec.spool_path = tmp_path / "20261216_140310.wav"
    return rec


@pytest.fixture
def small_ticks(monkeypatch):
    monkeypatch.setattr(ms.MultiStreamRecorder, "_SPOOL_MIN_FRAMES", 500)


def _feed_and_tick(rec, sys_chunks, mic_chunks):
    """Interleave arrival with ticks, like callbacks and the monitor do."""
    for i in range(max(len(sys_chunks), len(mic_chunks))):
        if i < len(sys_chunks):
            rec._frames["sys"].append(sys_chunks[i])
        if i < len(mic_chunks):
            rec._frames["mic"].append(mic_chunks[i])
        if i % 2:
            rec._spool_tick()


def test_spooled_file_is_identical_to_one_shot_save(tmp_path, small_ticks):
    rng = np.random.default_rng(3)
    sys_chunks = _chunks(rng, [480, 333, 480, 17, 600, 480, 90, 480], ch=2)
    mic_chunks = _chunks(rng, [480, 480, 200, 480, 480, 480, 300])

    ref = _recorder(tmp_path, spool=False)
    ref._frames = {"sys": list(sys_chunks), "mic": list(mic_chunks)}
    assert ref.save(tmp_path / "ref.wav")

    rec = _recorder(tmp_path)
    _feed_and_tick(rec, sys_chunks, mic_chunks)
    assert rec._spool_frames > 0, "ticks never wrote anything"
    rec.recording = False
    out = tmp_path / "20261216_140310.wav"
    assert rec.save(out)

    assert _read(out)[0] == _read(tmp_path / "ref.wav")[0]
    assert np.array_equal(_read(out)[1], _read(tmp_path / "ref.wav")[1])
    assert not list(tmp_path.glob(".*.part")), "the .part file must be renamed"


def test_ticks_drain_memory_and_stop_writes_only_the_rest(tmp_path, small_ticks):
    rec = _recorder(tmp_path)
    rng = np.random.default_rng(4)
    _feed_and_tick(rec, _chunks(rng, [480] * 20), _chunks(rng, [480] * 20))
    rec._spool_tick()
    kept = sum(len(c) for c in rec._frames["sys"]) + len(rec._spool_rest[0])
    assert kept < 480, "spooled audio must leave RAM"
    assert rec._spool_frames == 480 * 20


def test_part_file_is_playable_before_stop(tmp_path, small_ticks):
    """A crash leaves the .part file: it must already be a valid WAV."""
    rec = _recorder(tmp_path)
    rng = np.random.default_rng(5)
    _feed_and_tick(rec, _chunks(rng, [480] * 10), _chunks(rng, [480] * 10))
    part = tmp_path / ".20261216_140310.wav.part"
    assert part.exists()
    with wave.open(str(part)) as wf:
        assert wf.getnframes() == rec._spool_frames > 0
        assert wf.getnchannels() == 2


def test_nothing_spooled_until_both_roles_have_audio(tmp_path, small_ticks):
    """Pairing starts at each list's start, as save always did — so a role
    that opens late must not let the other be written alone."""
    rec = _recorder(tmp_path)
    rec._frames["sys"] = _chunks(np.random.default_rng(6), [480] * 10)
    rec._spool_tick()
    assert rec._spool_frames == 0
    assert not (tmp_path / ".20261216_140310.wav.part").exists()


def test_single_device_is_not_spooled_but_still_saved(tmp_path, small_ticks):
    rec = ms.MultiStreamRecorder(["sys"], 48000, role_labels=["system"])
    rec.recording = True
    rec.spool_path = tmp_path / "x.wav"
    rec._frames = {"sys": _chunks(np.random.default_rng(7), [480] * 5)}
    rec._spool_tick()
    assert rec._spool_frames == 0
    rec.recording = False
    assert rec.save(tmp_path / "x.wav")
    assert _read(tmp_path / "x.wav")[0] == 2400


def test_role_swap_after_spooling_keeps_one_channel(tmp_path, small_ticks):
    """The monitor carries a role's unwritten frames to its new device; the
    per-role remainder follows the role index, not the device name."""
    rng = np.random.default_rng(8)
    rec = _recorder(tmp_path)
    _feed_and_tick(rec, _chunks(rng, [480] * 4), _chunks(rng, [480] * 3))
    rec.wanted = ["sys", "headset"]                       # mic swapped
    rec._frames["headset"] = rec._frames.pop("mic") + _chunks(rng, [480] * 2)
    rec._frames["sys"] += _chunks(rng, [480] * 2)
    rec._spool_tick()
    rec.recording = False
    out = tmp_path / "20261216_140310.wav"
    assert rec.save(out)
    assert _read(out)[0] == 480 * 5          # 3 mic + 2 headset chunks


def test_failed_write_keeps_audio_for_save(tmp_path, small_ticks, monkeypatch):
    rng = np.random.default_rng(9)
    rec = _recorder(tmp_path)
    real = ms.MultiStreamRecorder._wav_open
    monkeypatch.setattr(ms.MultiStreamRecorder, "_wav_open",
                        lambda self, p: (_ for _ in ()).throw(OSError("disk full"))
                        if p.name.endswith(".part") else real(self, p))
    _feed_and_tick(rec, _chunks(rng, [480] * 6), _chunks(rng, [480] * 6))
    assert rec._spool_failed
    rec.recording = False
    out = tmp_path / "20261216_140310.wav"
    assert rec.save(out)
    assert _read(out)[0] == 480 * 6


def test_spool_disabled_without_a_path(tmp_path, small_ticks):
    rec = _recorder(tmp_path, spool=False)
    _feed_and_tick(rec, _chunks(np.random.default_rng(10), [480] * 6),
                   _chunks(np.random.default_rng(11), [480] * 6))
    assert rec._spool_frames == 0


# ── crash recovery ───────────────────────────────────────────────────────────

def _make_part(path, frames=4800, age=600):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(np.zeros((frames, 2), np.int16).tobytes())
    t = time.time() - age
    os.utime(path, (t, t))


def test_orphan_part_is_recovered(tmp_path):
    month = tmp_path / "202612"
    month.mkdir()
    _make_part(month / ".20261216_140310.Weekly.wav.part")
    got = ms._recover_orphan_recordings(tmp_path)
    assert got == [month / "20261216_140310.Weekly.wav"]
    assert _read(got[0])[0] == 4800


def test_fresh_part_belongs_to_a_live_recording(tmp_path):
    month = tmp_path / "202612"
    month.mkdir()
    _make_part(month / ".20261216_140310.wav.part", age=1)
    assert ms._recover_orphan_recordings(tmp_path) == []
    assert (month / ".20261216_140310.wav.part").exists()


def test_recovery_never_overwrites(tmp_path):
    month = tmp_path / "202612"
    month.mkdir()
    (month / "20261216_140310.wav").write_bytes(b"keep")
    _make_part(month / ".20261216_140310.wav.part")
    got = ms._recover_orphan_recordings(tmp_path)
    assert got == [month / "20261216_140310.recovered.wav"]
    assert (month / "20261216_140310.wav").read_bytes() == b"keep"


def test_unreadable_part_is_left_alone(tmp_path):
    month = tmp_path / "202612"
    month.mkdir()
    bad = month / ".20261216_140310.wav.part"
    bad.write_bytes(b"not a wav")
    t = time.time() - 600
    os.utime(bad, (t, t))
    assert ms._recover_orphan_recordings(tmp_path) == []
    assert bad.exists()
