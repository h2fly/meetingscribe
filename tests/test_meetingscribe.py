"""
Tests for meetingscribe.py.
Run: pytest tests/
"""

import io
import json
import sys
import subprocess
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import urllib.error

sys.path.insert(0, str(Path(__file__).parent.parent))
import meetingscribe as ms


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_wav(
    path: Path,
    duration_secs: float = 1.0,
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    frames = int(duration_secs * sample_rate)
    shape = (frames, channels) if channels > 1 else (frames,)
    data = np.zeros(shape, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes())
    return path


def _url_mock(body: bytes) -> MagicMock:
    """Simulate urllib.request.urlopen used as a context manager."""
    m = MagicMock()
    m.__enter__.return_value = m
    m.read.return_value = body
    return m


def _http_error(code: int, msg: str = "Error") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(None, code, msg, {}, io.BytesIO(msg.encode()))


def _gemini_body(text: str) -> bytes:
    return json.dumps(
        {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    ).encode()


# ── _strip_jsonc_comments ─────────────────────────────────────────────────────

class TestStripJsoncComments:
    def test_plain_json_unchanged(self):
        src = '{"key": 1}'
        assert ms._strip_jsonc_comments(src) == src

    def test_inline_comment_removed(self):
        result = ms._strip_jsonc_comments('{"k": 1} // comment')
        assert "//" not in result
        assert '"k"' in result

    def test_url_inside_string_preserved(self):
        src = '{"url": "https://api.openai.com/v1"}'
        assert "https://api.openai.com/v1" in ms._strip_jsonc_comments(src)

    def test_standalone_comment_line(self):
        src = "// header\n{\"a\": 1}"
        parsed = json.loads(ms._strip_jsonc_comments(src))
        assert parsed == {"a": 1}

    def test_multiple_inline_comments(self):
        src = '{\n  "a": 1, // first\n  "b": 2  // second\n}'
        parsed = json.loads(ms._strip_jsonc_comments(src))
        assert parsed == {"a": 1, "b": 2}


# ── _deep_merge ───────────────────────────────────────────────────────────────

class TestDeepMerge:
    def test_flat_override(self):
        assert ms._deep_merge({"a": 1, "b": 2}, {"b": 99}) == {"a": 1, "b": 99}

    def test_new_key_added(self):
        assert ms._deep_merge({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}

    def test_nested_partial_override_preserves_other_keys(self):
        base = {"stt": {"funasr": {"model": "paraformer-zh", "workers": 2}}}
        over = {"stt": {"funasr": {"model": "paraformer-en"}}}
        r = ms._deep_merge(base, over)
        assert r["stt"]["funasr"]["model"] == "paraformer-en"
        assert r["stt"]["funasr"]["workers"] == 2

    def test_does_not_mutate_base(self):
        base = {"a": {"x": 1}}
        ms._deep_merge(base, {"a": {"x": 99}})
        assert base["a"]["x"] == 1

    def test_non_dict_value_replaces_nested_dict(self):
        r = ms._deep_merge({"a": {"x": 1}}, {"a": "string"})
        assert r["a"] == "string"


# ── load_config ───────────────────────────────────────────────────────────────

class TestLoadConfig:
    def test_returns_defaults_when_no_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ms, "CONFIG_FILE", tmp_path / "missing.jsonc")
        monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path)
        cfg = ms.load_config()
        assert cfg["transcribe_provider"] == "auto"
        assert cfg["mode"] == "meeting"

    def test_merges_on_disk_values(self, tmp_path, monkeypatch):
        (tmp_path / "cfg.jsonc").write_text('{"mode": "interview"}')
        monkeypatch.setattr(ms, "CONFIG_FILE", tmp_path / "cfg.jsonc")
        monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path)
        cfg = ms.load_config()
        assert cfg["mode"] == "interview"
        assert cfg["transcribe_provider"] == "auto"  # default preserved

    def test_deep_merges_nested_stt_config(self, tmp_path, monkeypatch):
        (tmp_path / "cfg.jsonc").write_text(
            '{"stt": {"sensevoice": {"language": "zh"}}}'
        )
        monkeypatch.setattr(ms, "CONFIG_FILE", tmp_path / "cfg.jsonc")
        monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path)
        cfg = ms.load_config()
        assert cfg["stt"]["sensevoice"]["language"] == "zh"
        assert cfg["stt"]["sensevoice"]["mlx_cache_mb"] == 256  # default preserved

    def test_no_file_deepcopy_does_not_mutate_default(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ms, "CONFIG_FILE", tmp_path / "missing.jsonc")
        monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path)
        cfg = ms.load_config()
        cfg["stt"]["sensevoice"]["language"] = "MUTATED"
        assert ms.DEFAULT_CONFIG["stt"]["sensevoice"]["language"] == "auto"

    def test_jsonc_comments_stripped_before_parse(self, tmp_path, monkeypatch):
        (tmp_path / "cfg.jsonc").write_text('// comment\n{"mode": "interview"}')
        monkeypatch.setattr(ms, "CONFIG_FILE", tmp_path / "cfg.jsonc")
        monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path)
        assert ms.load_config()["mode"] == "interview"


# ── MultiStreamRecorder.save ──────────────────────────────────────────────────

class TestMultiStreamRecorderSave:
    def test_both_streams_produces_stereo_wav(self, tmp_path):
        rec = ms.MultiStreamRecorder(["sys", "mic"], 48000, role_labels=["system", "mic"])
        rec._frames = {
            "sys": [np.zeros((4800, 1), np.float32)],
            "mic": [np.zeros((4800, 1), np.float32)],
        }
        path = tmp_path / "out.wav"
        assert rec.save(path) is True
        with wave.open(str(path)) as wf:
            assert wf.getnchannels() == 2
            assert wf.getnframes() == 4800
        assert not (tmp_path / "out.warnings.txt").exists()

    def test_sys_only_still_produces_stereo(self, tmp_path):
        rec = ms.MultiStreamRecorder(["sys", "mic"], 48000, role_labels=["system", "mic"])
        rec._frames = {"sys": [np.zeros((4800, 1), np.float32)], "mic": []}
        path = tmp_path / "out.wav"
        rec.save(path)
        with wave.open(str(path)) as wf:
            assert wf.getnchannels() == 2

    def test_mic_only_still_produces_stereo(self, tmp_path):
        rec = ms.MultiStreamRecorder(["sys", "mic"], 48000, role_labels=["system", "mic"])
        rec._frames = {"sys": [], "mic": [np.zeros((4800, 1), np.float32)]}
        path = tmp_path / "out.wav"
        rec.save(path)
        with wave.open(str(path)) as wf:
            assert wf.getnchannels() == 2

    def test_no_frames_returns_false(self, tmp_path):
        rec = ms.MultiStreamRecorder(["sys", "mic"], 48000, role_labels=["system", "mic"])
        rec._frames = {"sys": [], "mic": []}
        assert rec.save(tmp_path / "out.wav") is False

    def test_audio_clipped_to_int16_range(self, tmp_path):
        rec = ms.MultiStreamRecorder(["sys", "mic"], 48000, role_labels=["system", "mic"])
        rec._frames = {
            "sys": [np.full((100, 1), 2.0, np.float32)],
            "mic": [np.full((100, 1), 2.0, np.float32)],
        }
        path = tmp_path / "out.wav"
        rec.save(path)
        with wave.open(str(path)) as wf:
            samples = np.frombuffer(wf.readframes(100), dtype=np.int16)
        assert samples.max() == 32767

    def test_unequal_stream_lengths_truncated_to_shorter(self, tmp_path):
        rec = ms.MultiStreamRecorder(["sys", "mic"], 48000, role_labels=["system", "mic"])
        rec._frames = {
            "sys": [np.zeros((4800, 1), np.float32)],
            "mic": [np.zeros((3000, 1), np.float32)],
        }
        path = tmp_path / "out.wav"
        rec.save(path)
        with wave.open(str(path)) as wf:
            assert wf.getnframes() == 3000

    @pytest.mark.parametrize("block", [7, 100, 4800, 10_000])
    def test_streamed_blocks_match_whole_array_conversion(self, tmp_path,
                                                          monkeypatch, block):
        """save() streams in blocks so a long recording never materialises
        whole-session float copies (~7.5 GB at 83 min). The bytes must not
        depend on where the block boundaries fall."""
        monkeypatch.setattr(ms.MultiStreamRecorder, "_SAVE_BLOCK_FRAMES", block)
        rng = np.random.default_rng(1)
        sys_chunks = [rng.uniform(-1.5, 1.5, (n, 2)).astype(np.float32)
                      for n in (480, 333, 480, 17)]
        mic_chunks = [rng.uniform(-1.5, 1.5, (n, 1)).astype(np.float32)
                      for n in (480, 480, 200)]
        rec = ms.MultiStreamRecorder(["sys", "mic"], 48000, role_labels=["system", "mic"])
        rec._frames = {"sys": list(sys_chunks), "mic": list(mic_chunks)}
        path = tmp_path / "out.wav"
        assert rec.save(path) is True
        left = np.concatenate(sys_chunks).mean(axis=1)
        right = np.concatenate(mic_chunks)[:, 0]
        n = min(len(left), len(right))
        want = (np.clip(np.column_stack([left[:n], right[:n]]), -1.0, 1.0)
                * 32767).astype(np.int16)
        with wave.open(str(path)) as wf:
            assert wf.getnframes() == n
            got = np.frombuffer(wf.readframes(n), dtype=np.int16).reshape(-1, 2)
        assert np.array_equal(got, want)


# ── MultiStreamRecorder.stop ──────────────────────────────────────────────────

class TestMultiStreamRecorderStop:
    def test_streams_cleared_after_stop(self):
        rec = ms.MultiStreamRecorder(["sys", "mic"], 48000)
        rec._streams = {"sys": MagicMock(), "mic": MagicMock()}
        rec.recording = True
        rec.stop()
        assert rec._streams == {}
        assert rec.recording is False

    def test_stop_calls_stop_and_close_on_each_stream(self):
        rec = ms.MultiStreamRecorder(["sys", "mic"], 48000)
        sys_s, mic_s = MagicMock(), MagicMock()
        rec._streams = {"sys": sys_s, "mic": mic_s}
        rec.stop()
        sys_s.stop.assert_called_once()
        sys_s.close.assert_called_once()
        mic_s.stop.assert_called_once()
        mic_s.close.assert_called_once()

    def test_stop_is_idempotent(self):
        rec = ms.MultiStreamRecorder(["sys"], 48000)
        mock_s = MagicMock()
        rec._streams = {"sys": mock_s}
        rec.stop()
        rec.stop()  # second call: streams are gone, must not raise
        mock_s.stop.assert_called_once()

    def test_stop_exception_does_not_propagate(self):
        rec = ms.MultiStreamRecorder(["sys"], 48000)
        mock_s = MagicMock()
        mock_s.stop.side_effect = RuntimeError("already stopped")
        rec._streams = {"sys": mock_s}
        rec.stop()  # must not raise

    def test_close_called_even_when_stop_raises(self):
        rec = ms.MultiStreamRecorder(["sys"], 48000)
        mock_s = MagicMock()
        mock_s.stop.side_effect = RuntimeError("oops")
        rec._streams = {"sys": mock_s}
        rec.stop()
        mock_s.close.assert_called_once()


# ── MultiStreamRecorder stop race regression guard ────────────────────────────

class TestMultiStreamRecorderStopRace:
    """Regression tests for the bug where `_monitor_iteration`'s `_try_open`
    ran concurrently with `stop()`'s `_streams.clear()`, wiping captured
    frames via `_frames[device] = []` and emitting a false
    `system-audio-not-opened` warning. Fixed by (a) `stop()` joining the
    monitor thread before clearing streams and (b) `_try_open`'s defensive
    re-check of `self.recording` inside the lock."""

    @pytest.fixture(autouse=True)
    def _no_live_coreaudio(self, monkeypatch):
        # These tests drive _monitor_iteration with made-up device names; the
        # stale-stream check must not consult the real machine's devices.
        monkeypatch.setattr(ms, "_coreaudio_device_ids", lambda: {})

    def test_try_open_returns_false_when_not_recording(self):
        """Defensive guard inside _try_open: if `self.recording` flipped to
        False after the stream object was created but before the install,
        the stream must be discarded — NOT installed and NOT used to reset
        `self._frames[device]`."""
        rec = ms.MultiStreamRecorder(["BlackHole 2ch"], 48000)
        # Simulate captured audio already in _frames from a previous stream.
        rec._frames = {"BlackHole 2ch": [np.ones((480, 1), np.float32) for _ in range(5)]}
        rec.recording = False  # simulate "stop() already ran"

        mock_stream = MagicMock()
        with patch.object(ms.sd, "InputStream", return_value=mock_stream), \
             patch.object(ms, "_portaudio_lock"):
            # _portaudio_lock is a real RLock — we don't really need to patch
            # it but keeping the test isolated is fine.
            result = rec._try_open("BlackHole 2ch")

        assert result is False
        # Stream was created but NEVER installed into _streams.
        assert "BlackHole 2ch" not in rec._streams
        # _frames was NOT reset — the 5 pre-existing frames are still there.
        assert len(rec._frames["BlackHole 2ch"]) == 5
        # The orphan stream was stopped and closed.
        mock_stream.stop.assert_called_once()
        mock_stream.close.assert_called_once()

    def test_try_open_installs_when_recording_true(self):
        """The defensive guard MUST NOT break the happy path: when
        recording is True, _try_open installs the stream and resets the
        device's frame list normally."""
        rec = ms.MultiStreamRecorder(["mic"], 48000)
        rec.recording = True
        rec._frames = {"mic": [np.ones((480, 1), np.float32)]}

        mock_stream = MagicMock()
        with patch.object(ms.sd, "InputStream", return_value=mock_stream):
            result = rec._try_open("mic")

        assert result is True
        assert rec._streams["mic"] is mock_stream
        # Happy path resets _frames as before.
        assert rec._frames["mic"] == []

    def test_stop_joins_monitor_thread_before_clearing_streams(self):
        """stop() must join the monitor thread before clearing _streams.
        Verify by giving the recorder a real Thread that records the order
        of when it sees `self.recording` flip to False vs. when
        `self._streams` is empty."""
        rec = ms.MultiStreamRecorder(["mic"], 48000)
        # Pre-populate as if recording is in progress.
        rec.recording = True
        rec._streams = {"mic": MagicMock()}
        rec._frames = {"mic": [np.ones((480, 1), np.float32) for _ in range(3)]}

        observations: list[tuple[str, bool, bool]] = []

        def fake_monitor_target():
            # Loop until recording flips. Record what we observe at each tick.
            import time as _t
            for _ in range(20):  # cap at 1 s
                observations.append((
                    "tick",
                    rec.recording,
                    bool(rec._streams),
                ))
                if not rec.recording:
                    return
                _t.sleep(0.05)

        thread = ms.threading.Thread(target=fake_monitor_target, daemon=True)
        thread.start()
        rec._monitor_thread = thread

        # Let the monitor run a few ticks first.
        import time as _t
        _t.sleep(0.15)
        rec.stop()

        # Monitor thread must be done by the time stop() returns.
        assert not thread.is_alive(), "stop() did not join the monitor thread"
        assert rec._monitor_thread is None
        # No tick observed an empty _streams while recording was still True
        # (the race scenario we're guarding against).
        for tag, was_recording, had_streams in observations:
            if was_recording:
                # If recording is True, streams must not yet be cleared.
                assert had_streams, (
                    "race detected: monitor saw _streams cleared while "
                    "recording was still True"
                )

    def test_captured_frames_survive_concurrent_stop_and_try_open(self):
        """End-to-end regression of the symptom in the user's log:
        BlackHole's captured frames must survive even if a concurrent
        _try_open call races with stop()."""
        rec = ms.MultiStreamRecorder(["BlackHole 2ch", "External Microphone"], 48000)
        # Simulate 9 seconds of captured audio at 48 kHz / 100 ms blocks → 90 blocks.
        rec.recording = True
        rec._streams = {"BlackHole 2ch": MagicMock(), "External Microphone": MagicMock()}
        captured_blocks = 90
        rec._frames = {
            "BlackHole 2ch": [np.full((4800, 1), 0.5, np.float32) for _ in range(captured_blocks)],
            "External Microphone": [np.full((4800, 1), 0.3, np.float32) for _ in range(captured_blocks)],
        }

        # First flip recording to False (as stop() does), THEN attempt a
        # _try_open that would previously have reset _frames.
        rec.recording = False
        mock_new_stream = MagicMock()
        with patch.object(ms.sd, "InputStream", return_value=mock_new_stream):
            result = rec._try_open("BlackHole 2ch")

        assert result is False
        # Captured frames are PRESERVED.
        assert len(rec._frames["BlackHole 2ch"]) == captured_blocks
        # Each captured block still has the original signal (0.5).
        for block in rec._frames["BlackHole 2ch"]:
            assert np.allclose(block, 0.5)

    def test_user_log_scenario_no_false_warning_no_silent_blackhole(self):
        """Replays the user's exact 23:06:16-23:06:26 scenario in-memory and
        verifies save() does NOT emit `system-audio-not-opened` and the
        BlackHole channel has its full audio. Without the fix, this test
        would fail."""
        rec = ms.MultiStreamRecorder(
            ["BlackHole 2ch", "External Microphone"],
            48000,
            role_labels=["system", "mic"],
        )
        # Simulate the recording captured 9 seconds of audio (the user's
        # actual duration). BlackHole has detectable music; mic has voice.
        rec.recording = True
        captured_blocks = 90
        music_signal = np.full((4800, 1), 0.0973, np.float32)  # RMS from user's log
        rec._frames = {
            "BlackHole 2ch": [music_signal.copy() for _ in range(captured_blocks)],
            "External Microphone": [np.full((4800, 1), 0.002, np.float32) for _ in range(captured_blocks)],
        }
        rec._streams = {"BlackHole 2ch": MagicMock(), "External Microphone": MagicMock()}

        # Simulate the race: the monitor's _try_open fires for BlackHole
        # right when stop() is mid-flight. The new guard must reject it.
        rec.recording = False  # simulate stop()'s recording=False
        mock_orphan = MagicMock()
        with patch.object(ms.sd, "InputStream", return_value=mock_orphan):
            rec._try_open("BlackHole 2ch")

        # BlackHole's captured music is intact (this is the entire bug).
        assert len(rec._frames["BlackHole 2ch"]) == captured_blocks
        for block in rec._frames["BlackHole 2ch"]:
            rms = float(np.sqrt(np.mean(block ** 2)))
            assert rms > 0.05, f"BlackHole block RMS dropped to {rms} (frames were wiped)"

        # save() does NOT emit "system-audio-not-opened" because frames exist.
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "out.wav"
            rec.save(out_path)
            assert out_path.exists()
            assert "system-audio-not-opened" not in rec.warnings, (
                f"false warning emitted; rec.warnings={rec.warnings}"
            )


# ── MultiStreamRecorder mid-recording mic/system swap ─────────────────────────

class TestMultiStreamRecorderMicSwap:
    """Tests for the mid-recording role swap: when the resolver picks a
    different mic (e.g. USB headset plugged in), the recorder closes the old
    mic stream, opens the new one, and prepends the old frames into the new
    stream's frame list so audio continuity is preserved."""

    @pytest.fixture(autouse=True)
    def _no_live_coreaudio(self, monkeypatch):
        # These tests drive _monitor_iteration with made-up device names; the
        # stale-stream check must not consult the real machine's devices.
        monkeypatch.setattr(ms, "_coreaudio_device_ids", lambda: {})

    def _devices(self, names):
        return _qd([{"name": n, "in": 1, "out": 0} for n in names])

    def _plan(self, mic, sys_src="BlackHole 2ch"):
        return ms.AudioPlan(
            mic_name=mic,
            sys_source_name=sys_src,
            restore_output_name="MacBook Air Speakers",
        )

    def test_mic_swap_closes_old_opens_new(self):
        # Recording started with built-in mic; USB mic appears in the live
        # device list and resolver promotes it.
        rec = ms.MultiStreamRecorder(
            ["BlackHole 2ch", "MacBook Air Microphone"],
            48000,
            role_labels=["system", "mic"],
        )
        # Simulate streams already open from rec.start()
        builtin_mic_stream = MagicMock()
        sys_stream = MagicMock()
        rec._streams = {
            "BlackHole 2ch": sys_stream,
            "MacBook Air Microphone": builtin_mic_stream,
        }
        rec._frames = {
            "BlackHole 2ch": [np.zeros((480, 1), np.float32)],
            "MacBook Air Microphone": [np.zeros((480, 1), np.float32) for _ in range(3)],
        }
        rec.recording = True

        devices = self._devices(["BlackHole 2ch", "MacBook Air Microphone", "USB Audio CODEC"])
        new_plan = self._plan(mic="USB Audio CODEC")

        opened_devices: list[str] = []

        def fake_try_open(dev):
            opened_devices.append(dev)
            mock_stream = MagicMock()
            rec._streams[dev] = mock_stream
            rec._frames[dev] = []
            return True

        with patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "resolve_audio_devices", return_value=new_plan), \
             patch.object(rec, "_try_open", side_effect=fake_try_open):
            rec._monitor_iteration()

        # The built-in mic stream was closed and removed.
        assert "MacBook Air Microphone" not in rec._streams
        builtin_mic_stream.stop.assert_called_once()
        builtin_mic_stream.close.assert_called_once()
        # The USB mic stream was opened.
        assert "USB Audio CODEC" in opened_devices
        assert "USB Audio CODEC" in rec._streams
        # The system-audio stream is untouched.
        sys_stream.stop.assert_not_called()
        sys_stream.close.assert_not_called()
        # `wanted` reflects the new plan and role labels stay aligned.
        assert rec.wanted == ["BlackHole 2ch", "USB Audio CODEC"]
        assert rec.role_labels == ["system", "mic"]

    def test_mic_swap_carries_old_frames_into_new_device(self):
        """Audio continuity: pre-swap mic frames must be prepended to the new
        mic device's frame list so they're included when save() iterates
        wanted devices."""
        rec = ms.MultiStreamRecorder(
            ["BlackHole 2ch", "MacBook Air Microphone"],
            48000,
            role_labels=["system", "mic"],
        )
        pre_swap_frames = [np.full((480, 1), 0.1, np.float32) for _ in range(5)]
        rec._streams = {
            "BlackHole 2ch": MagicMock(),
            "MacBook Air Microphone": MagicMock(),
        }
        rec._frames = {
            "BlackHole 2ch": [np.zeros((480, 1), np.float32)],
            "MacBook Air Microphone": list(pre_swap_frames),  # copy
        }
        rec.recording = True

        devices = self._devices(["BlackHole 2ch", "MacBook Air Microphone", "USB Audio CODEC"])
        new_plan = self._plan(mic="USB Audio CODEC")

        def fake_try_open(dev):
            rec._streams[dev] = MagicMock()
            rec._frames[dev] = []  # mirrors the real _try_open behaviour
            return True

        with patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "resolve_audio_devices", return_value=new_plan), \
             patch.object(rec, "_try_open", side_effect=fake_try_open):
            rec._monitor_iteration()

        # USB Audio CODEC's frame list begins with the 5 pre-swap frames.
        carried = rec._frames["USB Audio CODEC"]
        assert len(carried) == 5
        for original, carried_frame in zip(pre_swap_frames, carried):
            assert np.array_equal(original, carried_frame)
        # The old device's frame entry is gone (popped during the carry).
        assert "MacBook Air Microphone" not in rec._frames

    def test_system_source_unchanged_across_mic_swap(self):
        """The BlackHole 2ch stream must NOT be reopened by a mic swap."""
        rec = ms.MultiStreamRecorder(
            ["BlackHole 2ch", "MacBook Air Microphone"],
            48000,
            role_labels=["system", "mic"],
        )
        sys_stream_original = MagicMock()
        rec._streams = {
            "BlackHole 2ch": sys_stream_original,
            "MacBook Air Microphone": MagicMock(),
        }
        rec._frames = {"BlackHole 2ch": [], "MacBook Air Microphone": []}
        rec.recording = True

        devices = self._devices(["BlackHole 2ch", "MacBook Air Microphone", "USB Audio CODEC"])
        new_plan = self._plan(mic="USB Audio CODEC")

        def fake_try_open(dev):
            rec._streams[dev] = MagicMock()
            rec._frames[dev] = []
            return True

        with patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "resolve_audio_devices", return_value=new_plan), \
             patch.object(rec, "_try_open", side_effect=fake_try_open):
            rec._monitor_iteration()

        # Same object as before — never replaced.
        assert rec._streams["BlackHole 2ch"] is sys_stream_original
        sys_stream_original.stop.assert_not_called()
        sys_stream_original.close.assert_not_called()

    def test_no_swap_when_plan_unchanged(self):
        """Resolver returns the same plan → no streams open/close, no
        `wanted` mutation, no carry."""
        rec = ms.MultiStreamRecorder(
            ["BlackHole 2ch", "MacBook Air Microphone"],
            48000,
            role_labels=["system", "mic"],
        )
        sys_stream = MagicMock()
        mic_stream = MagicMock()
        rec._streams = {"BlackHole 2ch": sys_stream, "MacBook Air Microphone": mic_stream}
        rec._frames = {"BlackHole 2ch": [], "MacBook Air Microphone": []}
        rec.recording = True

        devices = self._devices(["BlackHole 2ch", "MacBook Air Microphone"])
        same_plan = self._plan(mic="MacBook Air Microphone")

        with patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "resolve_audio_devices", return_value=same_plan), \
             patch.object(rec, "_try_open") as try_open:
            rec._monitor_iteration()

        try_open.assert_not_called()
        sys_stream.stop.assert_not_called()
        mic_stream.stop.assert_not_called()
        assert rec.wanted == ["BlackHole 2ch", "MacBook Air Microphone"]


# ── resolve_audio_devices + restore policy ────────────────────────────────────

def _qd(items):
    """Helper: build a sd.query_devices()-style list from short dicts."""
    out = []
    for it in items:
        out.append({
            "name": it["name"],
            "max_input_channels": it.get("in", 0),
            "max_output_channels": it.get("out", 0),
        })
    return out


class TestResolveAudioDevices:
    def test_prefers_external_mic_over_builtin(self):
        devices = _qd([
            {"name": "MacBook Air Microphone", "in": 1, "out": 0},
            {"name": "USB Audio CODEC", "in": 1, "out": 2},
            {"name": "MacBook Air Speakers", "in": 0, "out": 2},
        ])
        transport = {
            "MacBook Air Microphone": "bltn",
            "USB Audio CODEC": "usb ",
            "MacBook Air Speakers": "bltn",
        }
        with patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "_coreaudio_device_info", return_value=transport), \
             patch.object(ms, "_get_system_output_device", return_value="MacBook Air Speakers"), \
             patch.object(ms, "_get_current_output_device", return_value="MacBook Air Speakers"):
            plan = ms.resolve_audio_devices()
        assert plan.mic_name == "USB Audio CODEC"

    def test_skips_capture_card_for_mic(self):
        # Meeting room: an HDMI/camera capture box enumerates as a USB input
        # ("Capture Inactive", pure silence). It must not win the external-first
        # pick; the real USB conference mic does.
        devices = _qd([
            {"name": "Capture Inactive", "in": 1, "out": 0},
            {"name": "core-VC", "in": 1, "out": 1},
            {"name": "MacBook Air Microphone", "in": 1, "out": 0},
            {"name": "MacBook Air Speakers", "in": 0, "out": 2},
        ])
        transport = {
            "Capture Inactive": "usb ",
            "core-VC": "usb ",
            "MacBook Air Microphone": "bltn",
            "MacBook Air Speakers": "bltn",
        }
        with patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "_coreaudio_device_info", return_value=transport), \
             patch.object(ms, "_get_system_output_device", return_value="MacBook Air Speakers"), \
             patch.object(ms, "_get_current_output_device", return_value="MacBook Air Speakers"):
            plan = ms.resolve_audio_devices()
        assert plan.mic_name == "core-VC"

    def test_capture_devices_fall_back_to_builtin_mic(self):
        devices = _qd([
            {"name": "Cam Link 4K", "in": 2, "out": 0},
            {"name": "USB3.0 Capture", "in": 2, "out": 0},
            {"name": "EPSON PJ", "in": 2, "out": 2},
            {"name": "MacBook Air Microphone", "in": 1, "out": 0},
            {"name": "MacBook Air Speakers", "in": 0, "out": 2},
        ])
        transport = {
            "Cam Link 4K": "usb ",
            "USB3.0 Capture": "usb ",
            "EPSON PJ": "hdmi",
            "MacBook Air Microphone": "bltn",
            "MacBook Air Speakers": "bltn",
        }
        with patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "_coreaudio_device_info", return_value=transport), \
             patch.object(ms, "_get_system_output_device", return_value="MacBook Air Speakers"), \
             patch.object(ms, "_get_current_output_device", return_value="MacBook Air Speakers"):
            plan = ms.resolve_audio_devices()
        assert plan.mic_name == "MacBook Air Microphone"
        assert "no-mic" not in plan.warnings

    def test_is_capture_device(self):
        t = {"core-VC": "usb ", "EPSON PJ": "hdmi", "Yeti Stereo Microphone": "usb "}
        assert ms._is_capture_device("Capture Inactive", t)
        assert ms._is_capture_device("Elgato HD60 X", t)
        assert ms._is_capture_device("EPSON PJ", t)
        assert not ms._is_capture_device("core-VC", t)
        assert not ms._is_capture_device("Yeti Stereo Microphone", t)
        assert not ms._is_capture_device("MacBook Air Microphone", {"MacBook Air Microphone": "bltn"})

    def test_restore_target_excludes_aggregate(self):
        # User's current default is the Multi-Output Device (aggregate). Restore
        # must walk to the first physical device by transport priority.
        devices = _qd([
            {"name": "BlackHole 2ch", "in": 2, "out": 2},
            {"name": "MacBook Air Microphone", "in": 1, "out": 0},
            {"name": "MacBook Air Speakers", "in": 0, "out": 2},
            {"name": "External Headphones", "in": 0, "out": 2},
            {"name": "多输出设备", "in": 0, "out": 2},
        ])
        transport = {
            "BlackHole 2ch": "virt",
            "MacBook Air Microphone": "bltn",
            "MacBook Air Speakers": "bltn",
            "External Headphones": "usb ",
            "多输出设备": "aggt",
        }
        with patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "_coreaudio_device_info", return_value=transport), \
             patch.object(ms, "_get_system_output_device", return_value="多输出设备"), \
             patch.object(ms, "_get_current_output_device", return_value="多输出设备"):
            plan = ms.resolve_audio_devices()
        # Restore target must be the external headphones (priority 0), not the
        # aggregate (rejected) and not the built-in speakers (priority 1).
        assert plan.restore_output_name == "External Headphones"
        assert plan.is_external_output is True
        assert plan.multi_output_name == "多输出设备"
        assert plan.sys_source_name == "BlackHole 2ch"

    def test_only_builtin_devices(self):
        devices = _qd([
            {"name": "BlackHole 2ch", "in": 2, "out": 2},
            {"name": "MacBook Air Microphone", "in": 1, "out": 0},
            {"name": "MacBook Air Speakers", "in": 0, "out": 2},
        ])
        transport = {
            "BlackHole 2ch": "virt",
            "MacBook Air Microphone": "bltn",
            "MacBook Air Speakers": "bltn",
        }
        with patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "_coreaudio_device_info", return_value=transport), \
             patch.object(ms, "_get_system_output_device", return_value="MacBook Air Speakers"), \
             patch.object(ms, "_get_current_output_device", return_value="MacBook Air Speakers"):
            plan = ms.resolve_audio_devices()
        assert plan.mic_name == "MacBook Air Microphone"
        assert plan.restore_output_name == "MacBook Air Speakers"
        assert plan.is_external_output is False
        assert "no-multi-output-device" in plan.warnings


class TestRestoreOutputIfNeeded:
    def setup_method(self):
        # The default reason "post-recording" is gated on _recording_did_switch.
        # These tests exercise the underlying dOut/sOut restore mechanics, so
        # we simulate "a recording-start switch happened" by setting the flag.
        # The new TestRestoreOutputGate class covers the gate itself separately.
        ms._recording_did_switch.set()

    def teardown_method(self):
        ms._recording_did_switch.clear()

    def test_skips_both_when_both_already_physical(self):
        # dOut and sOut both pointing at the same physical device → complete no-op.
        plan = ms.AudioPlan(restore_output_name="MacBook Air Speakers")
        with patch.object(ms, "_coreaudio_device_info", return_value={"MacBook Air Speakers": "bltn"}), \
             patch.object(ms, "_get_current_output_device", return_value="MacBook Air Speakers"), \
             patch.object(ms, "_get_system_output_device", return_value="MacBook Air Speakers"), \
             patch.object(ms, "switch_output") as sw_d, \
             patch.object(ms, "switch_system_output") as sw_s:
            result = ms._restore_output_if_needed(plan)
        sw_d.assert_not_called()
        sw_s.assert_not_called()
        assert result == "MacBook Air Speakers"

    def test_writes_only_sout_when_dout_already_physical(self):
        # Common bug case: dOut is back on the speakers but sOut is still the
        # Multi-Output Device, so hardware volume keys don't work. Fix sOut only.
        plan = ms.AudioPlan(restore_output_name="MacBook Air Speakers")
        devices = _qd([
            {"name": "MacBook Air Speakers", "in": 0, "out": 2},
            {"name": "多输出设备", "in": 0, "out": 2},
        ])
        transport = {"MacBook Air Speakers": "bltn", "多输出设备": "aggt"}
        with patch.object(ms, "_coreaudio_device_info", return_value=transport), \
             patch.object(ms, "_get_current_output_device", return_value="MacBook Air Speakers"), \
             patch.object(ms, "_get_system_output_device", return_value="多输出设备"), \
             patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "switch_output") as sw_d, \
             patch.object(ms, "switch_system_output") as sw_s:
            result = ms._restore_output_if_needed(plan)
        sw_d.assert_not_called()
        sw_s.assert_called_once_with("MacBook Air Speakers")
        assert result == "MacBook Air Speakers"

    def test_writes_both_when_both_non_physical(self):
        # Both selectors point at the Multi-Output Device → write the same physical
        # target to both, so media and volume keys land on the same device.
        plan = ms.AudioPlan(restore_output_name="External Headphones")
        devices = _qd([
            {"name": "MacBook Air Speakers", "in": 0, "out": 2},
            {"name": "External Headphones", "in": 0, "out": 2},
            {"name": "多输出设备", "in": 0, "out": 2},
        ])
        transport = {
            "MacBook Air Speakers": "bltn",
            "External Headphones": "usb ",
            "多输出设备": "aggt",
        }
        with patch.object(ms, "_coreaudio_device_info", return_value=transport), \
             patch.object(ms, "_get_current_output_device", return_value="多输出设备"), \
             patch.object(ms, "_get_system_output_device", return_value="多输出设备"), \
             patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "switch_output") as sw_d, \
             patch.object(ms, "switch_system_output") as sw_s:
            result = ms._restore_output_if_needed(plan)
        sw_d.assert_called_once_with("External Headphones")
        sw_s.assert_called_once_with("External Headphones")
        assert result == "External Headphones"

    def test_falls_back_when_target_missing(self):
        # Resolver picked External Headphones but they've been unplugged before
        # the actual switch — must walk priority list and land on the built-in.
        # Verifies the fallback target is written to BOTH dOut and sOut.
        plan = ms.AudioPlan(restore_output_name="External Headphones")
        devices = _qd([
            {"name": "MacBook Air Speakers", "in": 0, "out": 2},
            {"name": "多输出设备", "in": 0, "out": 2},
        ])
        transport = {"MacBook Air Speakers": "bltn", "多输出设备": "aggt"}
        with patch.object(ms, "_coreaudio_device_info", return_value=transport), \
             patch.object(ms, "_get_current_output_device", return_value="多输出设备"), \
             patch.object(ms, "_get_system_output_device", return_value="多输出设备"), \
             patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "switch_output") as sw_d, \
             patch.object(ms, "switch_system_output") as sw_s:
            result = ms._restore_output_if_needed(plan)
        sw_d.assert_called_once_with("MacBook Air Speakers")
        sw_s.assert_called_once_with("MacBook Air Speakers")
        assert result == "MacBook Air Speakers"


# ── Post-recording restore gate ───────────────────────────────────────────────

class TestRestoreOutputGate:
    """The post-recording gate on `_restore_output_if_needed`: when the start
    path didn't switch dOut to the Multi-Output Device, the stop path must be
    a no-op so music apps are not paused unnecessarily."""

    def setup_method(self):
        ms._recording_did_switch.clear()

    def teardown_method(self):
        ms._recording_did_switch.clear()

    def _plan(self):
        return ms.AudioPlan(restore_output_name="MacBook Air Speakers")

    def test_post_recording_with_flag_clear_returns_none_no_writes(self):
        with patch.object(ms, "_coreaudio_device_info") as ca, \
             patch.object(ms, "_get_current_output_device") as gdo, \
             patch.object(ms, "_get_system_output_device") as gso, \
             patch.object(ms, "switch_output") as sw_d, \
             patch.object(ms, "switch_system_output") as sw_s:
            result = ms._restore_output_if_needed(self._plan(), reason="post-recording")
        assert result is None
        # When gated out, no CoreAudio queries even run.
        ca.assert_not_called()
        gdo.assert_not_called()
        gso.assert_not_called()
        sw_d.assert_not_called()
        sw_s.assert_not_called()

    def test_post_recording_with_flag_set_runs_existing_evaluation(self):
        ms._recording_did_switch.set()
        # dOut and sOut both on the Multi-Output Device → both halves get written.
        plan = ms.AudioPlan(restore_output_name="MacBook Air Speakers")
        devices = _qd([
            {"name": "MacBook Air Speakers", "in": 0, "out": 2},
            {"name": "多输出设备", "in": 0, "out": 2},
        ])
        transport = {"MacBook Air Speakers": "bltn", "多输出设备": "aggt"}
        with patch.object(ms, "_coreaudio_device_info", return_value=transport), \
             patch.object(ms, "_get_current_output_device", return_value="多输出设备"), \
             patch.object(ms, "_get_system_output_device", return_value="多输出设备"), \
             patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "switch_output") as sw_d, \
             patch.object(ms, "switch_system_output") as sw_s:
            result = ms._restore_output_if_needed(plan, reason="post-recording")
        sw_d.assert_called_once_with("MacBook Air Speakers")
        sw_s.assert_called_once_with("MacBook Air Speakers")
        assert result == "MacBook Air Speakers"

    def test_idle_event_bypasses_gate(self):
        # Flag is clear (no recording happened) but an idle-event restore must
        # still run when dOut needs alignment.
        plan = ms.AudioPlan(restore_output_name="External Headphones")
        devices = _qd([
            {"name": "External Headphones", "in": 0, "out": 2},
            {"name": "多输出设备", "in": 0, "out": 2},
        ])
        transport = {"External Headphones": "usb ", "多输出设备": "aggt"}
        with patch.object(ms, "_coreaudio_device_info", return_value=transport), \
             patch.object(ms, "_get_current_output_device", return_value="多输出设备"), \
             patch.object(ms, "_get_system_output_device", return_value="多输出设备"), \
             patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "switch_output") as sw_d, \
             patch.object(ms, "switch_system_output") as sw_s:
            result = ms._restore_output_if_needed(plan, reason="idle-event")
        assert result == "External Headphones"
        sw_d.assert_called_once_with("External Headphones")
        sw_s.assert_called_once_with("External Headphones")

    def test_unknown_reason_logs_warn_and_gates_as_post_recording(self):
        log_buf = io.StringIO()
        with patch.object(ms, "_log_file_handle", log_buf):
            result = ms._restore_output_if_needed(self._plan(), reason="bogus")
        assert result is None
        log = log_buf.getvalue()
        assert "[WARN]" in log and "unknown reason='bogus'" in log

    def test_recorder_start_does_not_touch_did_switch_flag(self):
        """The flag is now cleared at the entry of the recording-start
        lifecycle (cmd_record / cmd_ui), NOT in MultiStreamRecorder.start().
        Calling rec.start() must leave the flag's existing value alone, so a
        start-path switch_output(...) that set the flag before constructing
        the recorder survives into the stop-time gate check."""
        ms._recording_did_switch.set()  # simulate start-path having performed a switch
        rec = ms.MultiStreamRecorder(["dummy"], 48000)
        with patch.object(rec, "_try_open", return_value=False), \
             patch.object(ms.sd, "query_devices", return_value=_qd([{"name": "dummy", "in": 1, "out": 0}])), \
             patch.object(ms.threading, "Thread") as thread_cls:
            mock_thread = MagicMock()
            mock_thread.is_alive.return_value = False
            thread_cls.return_value = mock_thread
            rec.start()
        # The flag SURVIVES MultiStreamRecorder.start() — that's the whole fix.
        assert ms._recording_did_switch.is_set()
        rec.stop()


# ── MultiStreamRecorder warnings (log-only; no sidecar files) ─────────────────

class TestMultiStreamRecorderWarnings:
    def test_emits_mic_warning_on_failure(self, tmp_path):
        rec = ms.MultiStreamRecorder(["sys", "mic"], 48000, role_labels=["system", "mic"])
        seen: list[str] = []
        rec.on_warning = seen.append
        # System captured frames; mic captured nothing → mic-not-opened
        rec._frames = {"sys": [np.zeros((4800, 1), np.float32)], "mic": []}
        path = tmp_path / "out.wav"
        assert rec.save(path) is True
        assert "mic-not-opened" in seen
        assert "mic-not-opened" in rec.warnings
        # Warnings must NOT spill out as a sidecar file — they live in the log only.
        assert not (tmp_path / "out.warnings.txt").exists()

    def test_emits_system_warning_on_mic_only_recording(self, tmp_path):
        rec = ms.MultiStreamRecorder(["sys", "mic"], 48000, role_labels=["system", "mic"])
        seen: list[str] = []
        rec.on_warning = seen.append
        rec._frames = {"sys": [], "mic": [np.zeros((4800, 1), np.float32)]}
        path = tmp_path / "out.wav"
        rec.save(path)
        assert "system-audio-not-opened" in seen
        assert not (tmp_path / "out.warnings.txt").exists()

    def test_no_warning_no_sidecar_on_clean_recording(self, tmp_path):
        rec = ms.MultiStreamRecorder(["sys", "mic"], 48000, role_labels=["system", "mic"])
        rec._frames = {
            "sys": [np.zeros((4800, 1), np.float32)],
            "mic": [np.zeros((4800, 1), np.float32)],
        }
        path = tmp_path / "out.wav"
        rec.save(path)
        assert rec.warnings == []
        assert not (tmp_path / "out.warnings.txt").exists()

    def test_warning_deduplicated(self):
        rec = ms.MultiStreamRecorder(["mic"], 48000, role_labels=["mic"])
        seen: list[str] = []
        rec.on_warning = seen.append
        rec._emit_warning("mic-not-opened")
        rec._emit_warning("mic-not-opened")  # duplicate must be a no-op
        assert seen == ["mic-not-opened"]
        assert rec.warnings == ["mic-not-opened"]


# ── _llm_claude_cli ───────────────────────────────────────────────────────────

class TestLlmClaudeCli:
    # `_llm_claude_cli` was switched from `subprocess.run` to
    # `subprocess.Popen` so that `_pipeline_kill_popens()` can SIGKILL the
    # in-flight `claude -p …` child when the user clicks 停止任务. These
    # tests now mock Popen + the proc's `.communicate()` accordingly.

    @staticmethod
    def _popen_mock(stdout="", stderr="", returncode=0):
        proc = MagicMock()
        proc.communicate.return_value = (stdout, stderr)
        proc.returncode = returncode
        return proc

    def setup_method(self):
        # Ensure no leftover cancel state from a previous test triggers
        # `_PipelineCancelled` inside `_llm_claude_cli`.
        ms._PIPELINE_CANCEL.clear()

    def test_success_strips_whitespace(self):
        proc = self._popen_mock(stdout="  result\n  ", returncode=0)
        with patch("meetingscribe.subprocess.Popen", return_value=proc):
            assert ms._llm_claude_cli("p", "lbl", 60) == "result"

    # Failures raise `_LLMCallFailed` rather than exiting the process, which
    # is what lets `_llm_run` walk its fallback chain; `kind` is asserted
    # because the log line and the "切换到 X" message are keyed off it.

    def test_command_not_found_is_classified_missing(self):
        with patch("meetingscribe.subprocess.Popen", side_effect=FileNotFoundError()):
            with pytest.raises(ms._LLMCallFailed) as exc:
                ms._llm_claude_cli("p", "lbl", 60)
        assert exc.value.kind == "missing"

    def test_timeout_is_classified_timeout(self):
        # On timeout the helper kills the proc and calls communicate() a
        # second time to drain pipes — that second call must return
        # normally, so use an iterable side_effect.
        proc = MagicMock()
        proc.communicate.side_effect = [
            subprocess.TimeoutExpired(["claude"], 60),
            ("", ""),
        ]
        with patch("meetingscribe.subprocess.Popen", return_value=proc):
            with pytest.raises(ms._LLMCallFailed) as exc:
                ms._llm_claude_cli("p", "lbl", 60)
        assert exc.value.kind == "timeout"

    def test_nonzero_returncode_is_classified_error(self):
        proc = self._popen_mock(stderr="error", returncode=1)
        with patch("meetingscribe.subprocess.Popen", return_value=proc):
            with pytest.raises(ms._LLMCallFailed) as exc:
                ms._llm_claude_cli("p", "lbl", 60)
        assert exc.value.kind == "error"

    def test_cancel_after_kill_raises_pipeline_cancelled(self):
        # Simulate the cancellation path: `_pipeline_kill_popens()` SIGKILLs
        # the child, communicate returns a negative returncode, and the
        # cancel event is set → `_llm_claude_cli` must surface a
        # `_PipelineCancelled` instead of `SystemExit` so the worker emits
        # the `cancelled` signal (not `failed`).
        proc = self._popen_mock(stderr="", returncode=-9)
        ms._PIPELINE_CANCEL.set()
        try:
            with patch("meetingscribe.subprocess.Popen", return_value=proc):
                with pytest.raises(ms._PipelineCancelled):
                    ms._llm_claude_cli("p", "lbl", 60)
        finally:
            ms._PIPELINE_CANCEL.clear()

    def test_pre_check_short_circuits_when_cancelled(self):
        # If cancel was already requested before the helper runs, we should
        # not spawn a subprocess at all.
        ms._PIPELINE_CANCEL.set()
        try:
            with patch("meetingscribe.subprocess.Popen") as popen:
                with pytest.raises(ms._PipelineCancelled):
                    ms._llm_claude_cli("p", "lbl", 60)
                popen.assert_not_called()
        finally:
            ms._PIPELINE_CANCEL.clear()


# ── _llm_openai ───────────────────────────────────────────────────────────────

class TestLlmOpenai:
    _pcfg = {"api_key": "k", "model": "gpt-4o", "base_url": "https://api.openai.com/v1"}

    def test_success_returns_content(self):
        body = json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode()
        with patch("urllib.request.urlopen", return_value=_url_mock(body)):
            assert ms._llm_openai("p", self._pcfg, "lbl", 60) == "hi"

    # HTTP providers raise `_LLMCallFailed` for the same reason the CLI ones
    # do — a 429 with `llm_fallback` configured used to kill the process
    # instead of switching providers.

    def _kind(self, side_effect=None, body=None):
        kwargs = ({"side_effect": side_effect} if side_effect is not None
                  else {"return_value": _url_mock(body)})
        with patch("urllib.request.urlopen", **kwargs):
            with pytest.raises(ms._LLMCallFailed) as exc:
                ms._llm_openai("p", self._pcfg, "lbl", 60)
        return exc.value.kind

    def test_empty_choices_list_is_error(self):
        assert self._kind(body=json.dumps({"choices": []}).encode()) == "error"

    def test_invalid_json_is_error(self):
        assert self._kind(body=b"not json") == "error"

    def test_http_error_is_error(self):
        assert self._kind(side_effect=_http_error(401)) == "error"

    def test_http_429_is_quota_so_the_fallback_gets_a_turn(self):
        assert self._kind(side_effect=_http_error(429)) == "quota"

    def test_url_timeout_is_timeout(self):
        err = urllib.error.URLError(TimeoutError("timed out"))
        assert self._kind(side_effect=err) == "timeout"

    def test_url_network_error_is_error(self):
        err = urllib.error.URLError("connection refused")
        assert self._kind(side_effect=err) == "error"


# ── _llm_gemini ───────────────────────────────────────────────────────────────

class TestLlmGemini:
    _pcfg = {"api_key": "k", "model": "gemini-1.5-pro"}

    def test_success_returns_text(self):
        with patch("urllib.request.urlopen", return_value=_url_mock(_gemini_body("ok"))):
            assert ms._llm_gemini("p", self._pcfg, "lbl", 60) == "ok"

    def _kind(self, side_effect=None, body=None):
        kwargs = ({"side_effect": side_effect} if side_effect is not None
                  else {"return_value": _url_mock(body)})
        with patch("urllib.request.urlopen", **kwargs):
            with pytest.raises(ms._LLMCallFailed) as exc:
                ms._llm_gemini("p", self._pcfg, "lbl", 60)
        return exc.value.kind

    def test_empty_candidates_is_error(self):
        assert self._kind(body=json.dumps({"candidates": []}).encode()) == "error"

    def test_invalid_json_is_error(self):
        assert self._kind(body=b"!!") == "error"

    def test_http_error_is_error(self):
        assert self._kind(side_effect=_http_error(403)) == "error"

    def test_http_429_is_quota(self):
        assert self._kind(side_effect=_http_error(429)) == "quota"

    def test_url_error_is_error(self):
        err = urllib.error.URLError("network error")
        assert self._kind(side_effect=err) == "error"


# ── _transcribe_openai ────────────────────────────────────────────────────────

class TestTranscribeOpenai:
    _pcfg = {
        "api_key": "k",
        "model": "whisper-1",
        "base_url": "https://api.openai.com/v1",
    }

    def test_success_returns_text(self, tmp_path):
        wav = _make_wav(tmp_path / "a.wav")
        with patch("urllib.request.urlopen", return_value=_url_mock(b"hello world")):
            assert ms._transcribe_openai(wav, self._pcfg) == "hello world"

    def test_http_error_exits(self, tmp_path):
        wav = _make_wav(tmp_path / "a.wav")
        with patch("urllib.request.urlopen", side_effect=_http_error(401)):
            with pytest.raises(SystemExit):
                ms._transcribe_openai(wav, self._pcfg)

    def test_network_error_exits(self, tmp_path):
        wav = _make_wav(tmp_path / "a.wav")
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("refused"),
        ):
            with pytest.raises(SystemExit):
                ms._transcribe_openai(wav, self._pcfg)


# ── _transcribe_gemini ────────────────────────────────────────────────────────

class TestTranscribeGemini:
    _pcfg = {"api_key": "k", "model": "gemini-2.0-flash"}

    def test_success_returns_transcript(self, tmp_path):
        wav = _make_wav(tmp_path / "a.wav")
        with patch(
            "urllib.request.urlopen", return_value=_url_mock(_gemini_body("transcript"))
        ):
            assert ms._transcribe_gemini(wav, self._pcfg) == "transcript"

    def test_empty_candidates_exits(self, tmp_path):
        wav = _make_wav(tmp_path / "a.wav")
        body = json.dumps({"candidates": []}).encode()
        with patch("urllib.request.urlopen", return_value=_url_mock(body)):
            with pytest.raises(SystemExit):
                ms._transcribe_gemini(wav, self._pcfg)

    def test_http_error_exits(self, tmp_path):
        wav = _make_wav(tmp_path / "a.wav")
        with patch("urllib.request.urlopen", side_effect=_http_error(400)):
            with pytest.raises(SystemExit):
                ms._transcribe_gemini(wav, self._pcfg)


# ── polish_transcript ────────────────────────────────────────────────────────

class TestPolishTranscript:
    def test_empty_input_returns_empty_string(self):
        assert ms.polish_transcript("", "claude", ms.DEFAULT_CONFIG) == ""

    def test_single_chunk_returns_llm_output(self):
        with patch("meetingscribe._llm_run", return_value="polished"):
            result = ms.polish_transcript("raw", "claude", ms.DEFAULT_CONFIG)
        assert result == "polished"

    def test_multiple_chunks_joined_with_double_newline(self):
        cfg = {**ms.DEFAULT_CONFIG, "polish_chunk_size": 5}
        transcript = "\n".join(["abc"] * 10)
        with patch("meetingscribe._llm_run", return_value="P"):
            result = ms.polish_transcript(transcript, "claude", cfg)
        parts = result.split("\n\n")
        assert len(parts) > 1
        assert all(p == "P" for p in parts)


# ── save_minutes ──────────────────────────────────────────────────────────────

class TestSaveMinutes:
    def test_writes_meeting_md_by_default(self, tmp_path):
        wav = tmp_path / "20260101_120000.wav"
        out = ms.save_minutes("# Notes", wav)
        # Default mode='meeting' → <stem>.meeting.md (interview mode produces
        # <stem>.interview.md). The mode-tagged suffix lets the same .wav
        # carry both a meeting summary AND an interview report side by side.
        assert out == tmp_path / "20260101_120000.meeting.md"
        assert out.read_text(encoding="utf-8") == "# Notes"

    def test_writes_interview_md_for_interview_mode(self, tmp_path):
        wav = tmp_path / "20260101_120000.wav"
        out = ms.save_minutes("# Report", wav, mode="interview")
        assert out == tmp_path / "20260101_120000.interview.md"
        assert out.read_text(encoding="utf-8") == "# Report"

    def test_overwrites_existing_md_file(self, tmp_path):
        wav = tmp_path / "test.wav"
        ms.save_minutes("first", wav)
        ms.save_minutes("second", wav)
        assert (tmp_path / "test.meeting.md").read_text(encoding="utf-8") == "second"

    def test_unknown_mode_falls_back_to_meeting_suffix(self, tmp_path):
        wav = tmp_path / "x.wav"
        out = ms.save_minutes("body", wav, mode="bogus")
        assert out.name == "x.meeting.md"


# ── get_device_volume ─────────────────────────────────────────────────────────

class TestGetDeviceVolume:
    def test_returns_none_on_non_darwin(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        assert ms.get_device_volume("any device") is None

    def test_returns_none_for_nonexistent_device(self):
        # Passes through CoreAudio on darwin but finds no match; returns None elsewhere too
        assert ms.get_device_volume("__nonexistent_device_xyz__") is None

    def test_return_type_is_float_or_none(self):
        import sys as _sys
        if _sys.platform != "darwin":
            pytest.skip("CoreAudio only on macOS")
        result = ms.get_device_volume(ms._get_current_output_device() or "")
        assert result is None or isinstance(result, float)

    def test_value_in_range_when_device_found(self):
        import sys as _sys
        if _sys.platform != "darwin":
            pytest.skip("CoreAudio only on macOS")
        dev = ms._get_current_output_device()
        if dev is None:
            pytest.skip("no default output device")
        v = ms.get_device_volume(dev)
        if v is not None:
            assert 0.0 <= v <= 1.0


# ── set_device_volume ─────────────────────────────────────────────────────────

class TestSetDeviceVolume:
    def test_noop_on_non_darwin(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        ms.set_device_volume("any device", 0.5)  # must not raise

    def test_noop_for_nonexistent_device(self):
        ms.set_device_volume("__nonexistent_device_xyz__", 0.5)  # must not raise

    def test_volume_clamped_no_exception_on_out_of_range(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        ms.set_device_volume("dev", -1.0)   # clamped to 0.0
        ms.set_device_volume("dev", 2.0)    # clamped to 1.0

    def test_roundtrip_restores_original_volume(self):
        import sys as _sys
        if _sys.platform != "darwin":
            pytest.skip("CoreAudio only on macOS")
        dev = ms._get_current_output_device()
        if dev is None:
            pytest.skip("no default output device")
        original = ms.get_device_volume(dev)
        if original is None:
            pytest.skip("device does not expose volume property")
        ms.set_device_volume(dev, original)  # set to same value — must not raise
        restored = ms.get_device_volume(dev)
        assert restored is not None
        assert abs(restored - original) < 0.02  # within 2% tolerance


# ── _log helper ───────────────────────────────────────────────────────────────

import re as _re


def _capture_log(category, message, console=False):
    """Drive _log() against a StringIO and return what was written to the file
    and (if console=True) to stderr."""
    buf = io.StringIO()
    with patch.object(ms, "_log_file_handle", buf), \
         patch.object(ms, "_LOG_TO_CONSOLE", console), \
         patch.object(sys, "stderr", io.StringIO()) as stderr_buf:
        ms._log(category, message)
    return buf.getvalue(), stderr_buf.getvalue()


class TestLog:
    def test_writes_timestamped_category_line_to_file(self):
        file_text, stderr_text = _capture_log("DEVICE", "test message")
        assert _re.match(r"^\[\d\d:\d\d:\d\d\] \[DEVICE\] test message\n$", file_text)
        assert stderr_text == ""

    def test_no_op_when_handle_is_none(self, capsys):
        with patch.object(ms, "_log_file_handle", None), \
             patch.object(ms, "_LOG_TO_CONSOLE", False):
            ms._log("REC", "should be silent")
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err == ""

    def test_console_mirror_when_LOG_TO_CONSOLE_set(self):
        file_text, stderr_text = _capture_log("AUDIO", "switched", console=True)
        assert "[AUDIO] switched" in file_text
        assert "[AUDIO] switched" in stderr_text

    def test_concurrent_writes_are_serialised(self):
        import threading as _t
        buf = io.StringIO()
        with patch.object(ms, "_log_file_handle", buf), \
             patch.object(ms, "_LOG_TO_CONSOLE", False):
            threads = [
                _t.Thread(target=lambda i=i: [ms._log("REC", f"line-{i}-{j}") for j in range(10)])
                for i in range(20)
            ]
            for t in threads: t.start()
            for t in threads: t.join()
        lines = [ln for ln in buf.getvalue().splitlines() if ln]
        assert len(lines) == 200
        for ln in lines:
            assert _re.match(r"^\[\d\d:\d\d:\d\d\] \[REC\] line-\d+-\d+$", ln)

    def test_log_does_not_raise_when_handle_write_fails(self):
        # Logging itself must never raise — caller paths can't be polluted by
        # broken handles.
        bad = MagicMock()
        bad.write.side_effect = OSError("disk full")
        with patch.object(ms, "_log_file_handle", bad), \
             patch.object(ms, "_LOG_TO_CONSOLE", False):
            ms._log("ERR", "should not raise")


# ── Resolver decision logging ─────────────────────────────────────────────────

class TestResolverLogsDecision:
    def test_resolver_emits_plan_line(self):
        devices = _qd([
            {"name": "BlackHole 2ch", "in": 2, "out": 2},
            {"name": "USB Mic", "in": 1, "out": 0},
            {"name": "MacBook Air Speakers", "in": 0, "out": 2},
            {"name": "多输出设备", "in": 0, "out": 2},
        ])
        transport = {
            "BlackHole 2ch": "virt",
            "USB Mic": "usb ",
            "MacBook Air Speakers": "bltn",
            "多输出设备": "aggt",
        }
        buf = io.StringIO()
        with patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "_coreaudio_device_info", return_value=transport), \
             patch.object(ms, "_get_system_output_device", return_value="MacBook Air Speakers"), \
             patch.object(ms, "_get_current_output_device", return_value="MacBook Air Speakers"), \
             patch.object(ms, "_log_file_handle", buf):
            ms.resolve_audio_devices()
        log = buf.getvalue()
        assert "[DEVICE] plan:" in log
        assert "mic='USB Mic'" in log
        assert "restore='MacBook Air Speakers'" in log
        assert "multi='多输出设备'" in log


# ── Restore policy logging ────────────────────────────────────────────────────

class TestRestoreLogs:
    def setup_method(self):
        # Same rationale as TestRestoreOutputIfNeeded — these tests check the
        # internal log lines emitted by the per-property restore, so the
        # post-recording gate must be open.
        ms._recording_did_switch.set()

    def teardown_method(self):
        ms._recording_did_switch.clear()

    def _run(self, plan, dout, sout, transport, devices):
        buf = io.StringIO()
        with patch.object(ms, "_coreaudio_device_info", return_value=transport), \
             patch.object(ms, "_get_current_output_device", return_value=dout), \
             patch.object(ms, "_get_system_output_device", return_value=sout), \
             patch.object(ms.sd, "query_devices", return_value=devices), \
             patch.object(ms, "switch_output"), \
             patch.object(ms, "switch_system_output"), \
             patch.object(ms, "_log_file_handle", buf):
            ms._restore_output_if_needed(plan)
        return buf.getvalue()

    def test_logs_both_physical_no_op(self):
        plan = ms.AudioPlan(restore_output_name="MacBook Air Speakers")
        log = self._run(
            plan,
            dout="MacBook Air Speakers", sout="MacBook Air Speakers",
            transport={"MacBook Air Speakers": "bltn"},
            devices=_qd([{"name": "MacBook Air Speakers", "in": 0, "out": 2}]),
        )
        assert "[RESTORE]" in log
        assert "no-op" in log
        # No [AUDIO] dOut/sOut → ... line should appear in no-op path.
        assert "dOut →" not in log
        assert "sOut →" not in log

    def test_logs_per_property_writes(self):
        plan = ms.AudioPlan(restore_output_name="External Headphones")
        log = self._run(
            plan,
            dout="多输出设备", sout="多输出设备",
            transport={
                "External Headphones": "usb ",
                "MacBook Air Speakers": "bltn",
                "多输出设备": "aggt",
            },
            devices=_qd([
                {"name": "External Headphones", "in": 0, "out": 2},
                {"name": "MacBook Air Speakers", "in": 0, "out": 2},
                {"name": "多输出设备", "in": 0, "out": 2},
            ]),
        )
        assert "[AUDIO] dOut → 'External Headphones'" in log
        assert "[AUDIO] sOut → 'External Headphones'" in log


# ── Stream lifecycle logging ──────────────────────────────────────────────────

class TestStreamLifecycleLogs:
    def test_close_one_logs_with_reason(self):
        rec = ms.MultiStreamRecorder(["sys"], 48000, role_labels=["system"])
        mock_stream = MagicMock()
        rec._streams = {"sys": mock_stream}
        buf = io.StringIO()
        with patch.object(ms, "_log_file_handle", buf):
            rec._close_one("sys", reason="disappeared")
        assert "[STREAM] closed device='sys' reason=disappeared" in buf.getvalue()

    def test_save_logs_warning_for_missing_role(self, tmp_path):
        rec = ms.MultiStreamRecorder(["sys", "mic"], 48000, role_labels=["system", "mic"])
        rec._frames = {"sys": [np.zeros((4800, 1), np.float32)], "mic": []}
        buf = io.StringIO()
        with patch.object(ms, "_log_file_handle", buf):
            rec.save(tmp_path / "out.wav")
        log = buf.getvalue()
        assert "[WARN] recorder: mic-not-opened" in log
        # No sidecar file is written — warnings are log-only by design.
        assert not (tmp_path / "out.warnings.txt").exists()


# ── AudioDeviceMonitor ────────────────────────────────────────────────────────

class TestAudioDeviceMonitor:
    """Unit tests for the 1 Hz dedicated audio-device monitor thread.

    Tests use `tick_once()` (the public test seam) to drive the monitor body
    deterministically, bypassing the real 1 s sleep loop. The
    `_recording_active` module event is toggled directly to simulate idle vs.
    recording state.
    """

    @staticmethod
    def _plan(restore="Speakers", mic="Mic", sys_src="BlackHole"):
        return ms.AudioPlan(
            mic_name=mic,
            sys_source_name=sys_src,
            restore_output_name=restore,
        )

    def setup_method(self):
        # Ensure each test starts in the idle branch.
        ms._recording_active.clear()
        ms._hotplug_event.clear()

    def test_first_idle_tick_always_restores(self):
        plan = self._plan()
        mon = ms.AudioDeviceMonitor()
        with patch.object(ms, "resolve_audio_devices", return_value=plan) as resolver, \
             patch.object(ms, "_restore_output_if_needed", return_value="Speakers") as restore:
            mon.tick_once()
        # Idle-driven restore bypasses the post-recording did-switch gate
        # by passing reason="idle-event".
        restore.assert_called_once_with(plan, reason="idle-event")
        # Idle ticks MUST refresh the PortAudio cache so newly-attached devices
        # are picked up within 1 s.
        resolver.assert_called_once_with(query_fresh=True)

    def test_second_idle_tick_with_same_triple_skips_restore(self):
        plan = self._plan()
        mon = ms.AudioDeviceMonitor()
        with patch.object(ms, "resolve_audio_devices", return_value=plan), \
             patch.object(ms, "_restore_output_if_needed", return_value="Speakers") as restore:
            mon.tick_once()
            mon.tick_once()
        assert restore.call_count == 1

    def test_idle_tick_with_changed_output_target_re_restores(self):
        plans = [self._plan(restore="Speakers"), self._plan(restore="Headphones")]
        mon = ms.AudioDeviceMonitor()
        with patch.object(ms, "resolve_audio_devices", side_effect=plans), \
             patch.object(ms, "_restore_output_if_needed", return_value=None) as restore:
            mon.tick_once()
            mon.tick_once()
        assert restore.call_count == 2

    def test_idle_tick_with_changed_mic_re_restores(self):
        plans = [self._plan(mic="Built-in Mic"), self._plan(mic="USB Mic")]
        mon = ms.AudioDeviceMonitor()
        with patch.object(ms, "resolve_audio_devices", side_effect=plans), \
             patch.object(ms, "_restore_output_if_needed", return_value=None) as restore:
            mon.tick_once()
            mon.tick_once()
        assert restore.call_count == 2

    def test_idle_tick_with_changed_sys_source_re_restores(self):
        plans = [self._plan(sys_src="BlackHole 2ch"), self._plan(sys_src="多输出设备")]
        mon = ms.AudioDeviceMonitor()
        with patch.object(ms, "resolve_audio_devices", side_effect=plans), \
             patch.object(ms, "_restore_output_if_needed", return_value=None) as restore:
            mon.tick_once()
            mon.tick_once()
        assert restore.call_count == 2

    def test_recording_branch_fires_on_recording_plan_change_callback(self):
        """When the recording-branch detects a plan change, the optional
        on_recording_plan_change callback fires with the new plan. The GUI
        uses this to rebind the volume slider to the user's current physical
        output after a mid-recording hotplug."""
        mon = ms.AudioDeviceMonitor()
        received: list = []
        mon.on_recording_plan_change = lambda plan: received.append(plan)
        ms._recording_active.set()
        try:
            plan_a = self._plan(restore="MacBook Air Speakers")
            plan_b = self._plan(restore="External Headphones")
            with patch.object(ms, "resolve_audio_devices",
                              side_effect=[plan_a, plan_a, plan_b]), \
                 patch.object(ms, "_reconcile_recording_mutes"):
                mon.tick_once()
                mon.tick_once()  # same plan: callback should NOT fire again
                mon.tick_once()  # new plan: callback fires
        finally:
            ms._recording_active.clear()
            mon._prev_mute_triple = None
        assert len(received) == 2, (
            f"expected callback to fire once per distinct plan, got {len(received)}"
        )
        assert received[0].restore_output_name == "MacBook Air Speakers"
        assert received[1].restore_output_name == "External Headphones"

    def test_recording_branch_callback_exception_is_logged_not_raised(self):
        """A misbehaving callback MUST NOT crash the monitor thread."""
        mon = ms.AudioDeviceMonitor()
        mon.on_recording_plan_change = lambda plan: (_ for _ in ()).throw(
            RuntimeError("boom"))
        ms._recording_active.set()
        try:
            with patch.object(ms, "resolve_audio_devices",
                              return_value=self._plan()), \
                 patch.object(ms, "_reconcile_recording_mutes"):
                # Must not raise
                mon.tick_once()
        finally:
            ms._recording_active.clear()
            mon._prev_mute_triple = None

    def test_recording_branch_reconciles_mutes_but_no_dout_writes(self):
        """During recording the monitor MUST NOT switch dOut or call the
        post-recording restore — those would pause music apps. It MAY call
        _reconcile_recording_mutes to keep Multi-Output sub-device mutes in
        sync with hotplug events (e.g. headphones plugged in mid-recording).
        And it does call resolve_audio_devices(query_fresh=False) to detect
        plan changes (query_fresh=False is critical: streams are open so
        terminating PortAudio would break the recording)."""
        mon = ms.AudioDeviceMonitor()
        ms._recording_active.set()
        try:
            fake_plan = self._plan()
            with patch.object(ms, "resolve_audio_devices",
                              return_value=fake_plan) as resolver, \
                 patch.object(ms, "_restore_output_if_needed") as restore, \
                 patch.object(ms, "_reconcile_recording_mutes") as reconcile, \
                 patch.object(ms, "switch_output") as sw_d, \
                 patch.object(ms, "switch_system_output") as sw_s, \
                 patch.object(ms, "_refresh_portaudio") as refresh:
                mon.tick_once()
                # Second tick with identical plan: reconcile must NOT be
                # invoked again (mute_triple memoization).
                mon.tick_once()
            # The recorder's _monitor is the authoritative input-stream
            # reconciler, so we must not switch dOut or trigger a restore.
            restore.assert_not_called()
            sw_d.assert_not_called()
            sw_s.assert_not_called()
            # The resolver IS called, but only with query_fresh=False so we
            # never terminate PortAudio while streams are open.
            for call in resolver.call_args_list:
                assert call.kwargs.get("query_fresh") is False, (
                    f"recording-branch must call resolve_audio_devices with "
                    f"query_fresh=False; got {call}"
                )
            refresh.assert_not_called()
            # Reconcile fires exactly once (the first tick); the second tick's
            # mute_triple matches the cached value so it's a no-op.
            assert reconcile.call_count == 1
        finally:
            ms._recording_active.clear()
            # Reset the monitor's memo so subsequent tests start clean.
            mon._prev_mute_triple = None

    def test_recording_branch_never_invokes_portaudio_refresh(self):
        """Regression guard for the BlackHole-goes-silent bug: spy on
        _refresh_portaudio and assert the monitor never calls it during a
        recording, no matter how many ticks fire."""
        mon = ms.AudioDeviceMonitor()
        ms._recording_active.set()
        try:
            with patch.object(ms, "_refresh_portaudio") as refresh_spy:
                mon.tick_once()
                mon.tick_once()
                mon.tick_once()
            refresh_spy.assert_not_called()
        finally:
            ms._recording_active.clear()

    def test_idle_event_triggers_extra_tick(self):
        """After the initial start() tick, setting _hotplug_event must wake the
        blocked wait and trigger one additional tick."""
        plan = self._plan()
        mon = ms.AudioDeviceMonitor()
        with patch.object(ms, "resolve_audio_devices", return_value=plan) as resolver, \
             patch.object(ms, "_restore_output_if_needed", return_value=None):
            mon.start()
            # Give the initial-tick thread a moment, then poke an event.
            import time as _t
            _t.sleep(0.05)
            initial_calls = resolver.call_count
            ms._hotplug_event.set()
            _t.sleep(0.05)
            mon.stop(timeout=1.5)
        assert resolver.call_count >= initial_calls + 1, (
            f"event did not trigger an extra tick: {initial_calls} → {resolver.call_count}"
        )

    def test_stop_unblocks_event_wait(self):
        """stop() must release the blocking _hotplug_event.wait() and the
        thread must exit within the join timeout, even with no real event."""
        plan = self._plan()
        mon = ms.AudioDeviceMonitor()
        with patch.object(ms, "resolve_audio_devices", return_value=plan), \
             patch.object(ms, "_restore_output_if_needed", return_value=None):
            mon.start()
            import time as _t
            _t.sleep(0.05)  # let the initial tick finish, then block on wait
            mon.stop(timeout=1.5)
        assert not mon.is_alive()

    def test_stop_joins_within_timeout(self):
        plan = self._plan()
        mon = ms.AudioDeviceMonitor()
        with patch.object(ms, "resolve_audio_devices", return_value=plan), \
             patch.object(ms, "_restore_output_if_needed", return_value=None):
            mon.start()
            assert mon.is_alive()
            mon.stop(timeout=1.5)
        assert not mon.is_alive()

    def test_tick_exception_is_caught_and_logged(self):
        mon = ms.AudioDeviceMonitor()
        log_buf = io.StringIO()
        with patch.object(ms, "resolve_audio_devices", side_effect=RuntimeError("boom")), \
             patch.object(ms, "_log_file_handle", log_buf):
            # tick_once() does NOT catch — exceptions propagate to the run()
            # loop where the try/except lives. Drive the real run() via
            # start()/stop() so we exercise the loop body, not the test seam.
            mon.start()
            mon.stop(timeout=1.5)
        log = log_buf.getvalue()
        assert "[ERR] monitor tick: RuntimeError: boom" in log


# ── Silent-except regression guard ────────────────────────────────────────────

class TestNoSilentExcepts:
    def test_zero_unlogged_pass_blocks_in_audio_paths(self):
        """Regression test: ensure no new `except: pass` blocks slip in where
        we expect logging. The 5 deliberately-silent sites are listed by their
        unique surrounding context so the test fails loudly if any are added."""
        src = Path(ms.__file__).read_text(encoding="utf-8")
        # Count `except*:\n*pass` patterns.
        pat = _re.compile(r"^\s+except[^#\n]*:\s*\n\s+pass\s*$", _re.MULTILINE)
        matches = pat.findall(src)
        # Expected silent-pass sites (must stay silent — see design doc D6):
        #   • _log file-write recursion guard
        #   • _log console-mirror recursion guard
        #   • stdlib-logging → file Handler.emit (avoid logging-from-logging recursion)
        #   • _setup_log_file._restore: removeHandler (idempotent cleanup)
        #   • _setup_log_file._restore: fh.close (already-closed handle is fine)
        #   • CoreAudio listener callback (must not raise into HAL thread)
        #   • _atexit_restore_mutes outer (atexit never raises)
        #   • _atexit_restore_mutes inner-log fallback (logging itself might fail)
        #   • module-level _recover_persisted_mutes inner-log fallback (never
        #     raise from module import)
        #   • config _set value-cast fallback loop
        #   • _poll _q.Empty sentinel
        #   • cmd_ui _start_recording dOut-failure mute-rollback (best-effort;
        #     we're already in an error path, don't shadow the original failure)
        # If you add a new silent pass, document it here AND in the design doc.
        assert len(matches) <= 12, (
            f"Found {len(matches)} silent except: pass blocks — expected ≤12. "
            f"Either log the failure or document it as deliberate."
        )


# ── Per-device mute lifecycle for the recording session ─────────────────────


class _MuteFixtureMixin:
    """Setup/teardown for tests that touch the mute lifecycle state.

    Each test starts with a clean _active_mutes dict and a redirected
    _MUTE_STATE_FILE pointing into a tmp dir, so production state is never
    touched and parallel runs don't interfere.
    """

    def setup_method(self):
        self._saved_state_file = ms._MUTE_STATE_FILE
        self._saved_active_mutes = dict(ms._active_mutes)
        ms._active_mutes.clear()

    def teardown_method(self):
        ms._active_mutes.clear()
        ms._active_mutes.update(self._saved_active_mutes)
        ms._MUTE_STATE_FILE = self._saved_state_file


class TestMuteBindings:
    """_ca_get_device_mute / _ca_set_device_mute."""

    def test_get_returns_none_on_non_darwin(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        assert ms._ca_get_device_mute("any device") is None

    def test_set_returns_false_on_non_darwin(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        assert ms._ca_set_device_mute("any device", True) is False

    def test_get_returns_none_for_nonexistent_device(self):
        # On darwin or otherwise: device-not-found yields None / False
        assert ms._ca_get_device_mute("__nonexistent_device_xyz__") is None

    def test_set_returns_false_for_nonexistent_device(self):
        assert ms._ca_set_device_mute("__nonexistent_device_xyz__", True) is False

    def test_roundtrip_preserves_state(self):
        if sys.platform != "darwin":
            pytest.skip("CoreAudio only on macOS")
        dev = ms._get_current_output_device()
        if dev is None:
            pytest.skip("no default output device")
        original = ms._ca_get_device_mute(dev)
        if original is None:
            pytest.skip("device does not expose mute property")
        # Set to same value — should be a successful no-op
        assert ms._ca_set_device_mute(dev, original) is True
        # State preserved
        assert ms._ca_get_device_mute(dev) is original


class TestReconcileRecordingMutes(_MuteFixtureMixin):
    """_reconcile_recording_mutes asymmetric tracking and idempotency."""

    def _plan(self, multi="多输出设备", restore="External Headphones"):
        return ms.AudioPlan(multi_output_name=multi, restore_output_name=restore)

    def test_no_multi_output_is_noop(self):
        plan = self._plan(multi=None)
        with patch.object(ms, "_ca_set_device_mute") as set_m, \
             patch.object(ms, "_ca_get_device_mute") as get_m:
            ms._reconcile_recording_mutes(plan)
        set_m.assert_not_called()
        get_m.assert_not_called()
        assert ms._active_mutes == {}

    def test_no_physical_subs_is_noop(self):
        plan = self._plan()
        with patch.object(ms, "_get_multi_output_physical_subs", return_value=[]), \
             patch.object(ms, "_ca_set_device_mute") as set_m:
            ms._reconcile_recording_mutes(plan)
        set_m.assert_not_called()
        assert ms._active_mutes == {}

    def test_no_restore_target_is_noop(self):
        plan = self._plan(restore=None)
        with patch.object(ms, "_get_multi_output_physical_subs",
                          return_value=["MacBook Air Speakers"]), \
             patch.object(ms, "_ca_set_device_mute") as set_m:
            ms._reconcile_recording_mutes(plan)
        set_m.assert_not_called()
        assert ms._active_mutes == {}

    def test_active_sub_already_unmuted_no_change_no_track(self):
        plan = self._plan(restore="MacBook Air Speakers")
        with patch.object(ms, "_get_multi_output_physical_subs",
                          return_value=["MacBook Air Speakers"]), \
             patch.object(ms, "_ca_get_device_mute", return_value=False), \
             patch.object(ms, "_ca_set_device_mute") as set_m, \
             patch.object(ms, "_persist_mutes"):
            ms._reconcile_recording_mutes(plan)
        set_m.assert_not_called()
        assert ms._active_mutes == {}

    def test_inactive_sub_unmuted_gets_muted_and_tracked(self):
        plan = self._plan(restore="External Headphones")
        with patch.object(ms, "_get_multi_output_physical_subs",
                          return_value=["MacBook Air Speakers", "External Headphones"]), \
             patch.object(ms, "_ca_get_device_mute") as get_m, \
             patch.object(ms, "_ca_set_device_mute", return_value=True) as set_m, \
             patch.object(ms, "_persist_mutes"):
            get_m.side_effect = lambda name: False  # all start unmuted
            ms._reconcile_recording_mutes(plan)
        # Speakers (inactive) gets muted; original False is tracked
        set_m.assert_any_call("MacBook Air Speakers", True)
        assert ms._active_mutes == {"MacBook Air Speakers": False}

    def test_active_sub_premuted_gets_unmuted_but_not_tracked(self):
        """Asymmetric rule: pre-existing mute on the active listening target is
        cleared (so the user hears audio) but NOT tracked for restore — we
        don't want to re-impose a stale silence at stop."""
        plan = self._plan(restore="External Headphones")
        with patch.object(ms, "_get_multi_output_physical_subs",
                          return_value=["External Headphones"]), \
             patch.object(ms, "_ca_get_device_mute") as get_m, \
             patch.object(ms, "_ca_set_device_mute", return_value=True) as set_m, \
             patch.object(ms, "_persist_mutes"):
            get_m.side_effect = lambda name: True  # active sub is pre-muted
            ms._reconcile_recording_mutes(plan)
        # We DID unmute the device …
        set_m.assert_called_once_with("External Headphones", False)
        # … but did NOT track it
        assert ms._active_mutes == {}

    def test_virtual_subs_already_filtered_by_helper(self):
        """_get_multi_output_physical_subs is responsible for excluding BlackHole
        and other virtual sub-devices; reconcile trusts its output."""
        plan = self._plan(restore="External Headphones")
        # Helper would never return BlackHole; verify reconcile doesn't add
        # spurious mute calls on whatever physical subs it gets.
        with patch.object(ms, "_get_multi_output_physical_subs",
                          return_value=["MacBook Air Speakers"]), \
             patch.object(ms, "_ca_get_device_mute", return_value=False), \
             patch.object(ms, "_ca_set_device_mute", return_value=True) as set_m, \
             patch.object(ms, "_persist_mutes"):
            ms._reconcile_recording_mutes(plan)
        set_calls = [c for c in set_m.call_args_list if "BlackHole" in str(c)]
        assert set_calls == []

    def test_hotplug_transition_pops_tracked_entry_on_unmute(self):
        """Round 1: speakers (inactive) muted, tracked. Round 2 (hotplug →
        speakers become active): speakers unmuted; the asymmetric pop removes
        the tracking entry so restore_all has nothing to do for this device."""
        # Single physical sub so we can isolate the pop without a second
        # inactive sub being muted in round 2 and re-populating the dict.
        plan_phones = self._plan(restore="External Headphones")
        plan_speakers = self._plan(restore="MacBook Air Speakers")
        physical = ["MacBook Air Speakers"]
        mute_state = {"MacBook Air Speakers": False}

        with patch.object(ms, "_get_multi_output_physical_subs", return_value=physical), \
             patch.object(ms, "_ca_get_device_mute",
                          side_effect=lambda n: mute_state.get(n)), \
             patch.object(ms, "_ca_set_device_mute",
                          side_effect=lambda n, v: mute_state.__setitem__(n, v) or True), \
             patch.object(ms, "_persist_mutes"):
            # Round 1: speakers inactive → muted + tracked
            ms._reconcile_recording_mutes(plan_phones)
            assert ms._active_mutes == {"MacBook Air Speakers": False}
            assert mute_state["MacBook Air Speakers"] is True
            # Round 2: speakers becomes active → unmuted; entry popped
            ms._reconcile_recording_mutes(plan_speakers)
            assert ms._active_mutes == {}
            assert mute_state["MacBook Air Speakers"] is False

    def test_unsupported_mute_property_is_skipped(self):
        plan = self._plan(restore="External Headphones")
        with patch.object(ms, "_get_multi_output_physical_subs",
                          return_value=["MacBook Air Speakers"]), \
             patch.object(ms, "_ca_get_device_mute", return_value=None), \
             patch.object(ms, "_ca_set_device_mute") as set_m, \
             patch.object(ms, "_persist_mutes"):
            ms._reconcile_recording_mutes(plan)
        set_m.assert_not_called()
        assert ms._active_mutes == {}


class TestRestoreAllRecordingMutes(_MuteFixtureMixin):
    def test_empty_is_noop(self):
        with patch.object(ms, "_ca_set_device_mute") as set_m:
            ms._restore_all_recording_mutes()
        set_m.assert_not_called()

    def test_restores_each_to_recorded_original(self):
        ms._active_mutes["A"] = False
        ms._active_mutes["B"] = True
        with patch.object(ms, "_ca_set_device_mute", return_value=True) as set_m, \
             patch.object(ms, "_persist_mutes"):
            ms._restore_all_recording_mutes()
        set_m.assert_any_call("A", False)
        set_m.assert_any_call("B", True)
        assert ms._active_mutes == {}

    def test_failed_restore_keeps_entry(self):
        """If the CoreAudio set call returns False, leave the entry in
        _active_mutes so a subsequent retry (or atexit) can have another go."""
        ms._active_mutes["A"] = False
        with patch.object(ms, "_ca_set_device_mute", return_value=False), \
             patch.object(ms, "_persist_mutes"):
            ms._restore_all_recording_mutes()
        assert "A" in ms._active_mutes


class TestPersistAndRecoverMutes(_MuteFixtureMixin):
    def test_persist_writes_atomically_and_deletes_when_empty(self, tmp_path):
        f = tmp_path / ".active_mutes.json"
        ms._MUTE_STATE_FILE = f
        ms._active_mutes["A"] = False
        ms._persist_mutes()
        assert f.exists()
        data = json.loads(f.read_text())
        assert data["pid"] == ms.os.getpid()
        assert data["muted"] == {"A": False}
        assert data["schema_version"] == 1

        # Clearing the dict and re-persisting deletes the file
        ms._active_mutes.clear()
        ms._persist_mutes()
        assert not f.exists()

    def test_recover_with_dead_pid_restores_and_deletes(self, tmp_path):
        f = tmp_path / ".active_mutes.json"
        ms._MUTE_STATE_FILE = f
        f.write_text(json.dumps({"schema_version": 1, "pid": 99999,
                                 "muted": {"A": False, "B": True}}))
        with patch.object(ms.os, "kill", side_effect=ProcessLookupError), \
             patch.object(ms, "_ca_set_device_mute", return_value=True) as set_m:
            ms._recover_persisted_mutes()
        set_m.assert_any_call("A", False)
        set_m.assert_any_call("B", True)
        assert not f.exists()

    def test_recover_with_live_pid_refuses_and_keeps_file(self, tmp_path):
        f = tmp_path / ".active_mutes.json"
        ms._MUTE_STATE_FILE = f
        f.write_text(json.dumps({"schema_version": 1, "pid": 1000,
                                 "muted": {"A": False}}))
        with patch.object(ms.os, "kill", return_value=None), \
             patch.object(ms, "_ca_set_device_mute") as set_m:
            ms._recover_persisted_mutes()
        set_m.assert_not_called()
        assert f.exists()

    def test_recover_with_self_pid_restores(self, tmp_path):
        """Self-pid means this process left the file behind earlier in its
        lifetime (e.g. an unhandled exception bypassed atexit). Recover."""
        f = tmp_path / ".active_mutes.json"
        ms._MUTE_STATE_FILE = f
        f.write_text(json.dumps({"schema_version": 1, "pid": ms.os.getpid(),
                                 "muted": {"A": False}}))
        with patch.object(ms, "_ca_set_device_mute", return_value=True) as set_m:
            ms._recover_persisted_mutes()
        set_m.assert_called_once_with("A", False)
        assert not f.exists()

    def test_recover_with_corrupted_file_deletes(self, tmp_path):
        f = tmp_path / ".active_mutes.json"
        ms._MUTE_STATE_FILE = f
        f.write_text("{not valid json")
        with patch.object(ms, "_ca_set_device_mute") as set_m:
            ms._recover_persisted_mutes()
        set_m.assert_not_called()
        assert not f.exists()

    def test_recover_with_no_file_is_noop(self, tmp_path):
        ms._MUTE_STATE_FILE = tmp_path / "nonexistent.json"
        with patch.object(ms, "_ca_set_device_mute") as set_m:
            ms._recover_persisted_mutes()
        set_m.assert_not_called()


class TestMuteAtexit(_MuteFixtureMixin):
    def test_atexit_swallows_exceptions(self):
        """The atexit handler MUST NOT propagate exceptions or block process
        exit, even if the underlying restore raises."""
        with patch.object(ms, "_restore_all_recording_mutes",
                          side_effect=RuntimeError("boom")):
            # Must not raise
            ms._atexit_restore_mutes()


class TestGetMultiOutputPhysicalSubs:
    def test_returns_empty_for_none(self):
        assert ms._get_multi_output_physical_subs(None) == []
        assert ms._get_multi_output_physical_subs("") == []

    def test_returns_empty_on_non_darwin(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        assert ms._get_multi_output_physical_subs("多输出设备") == []

    def test_filters_virtual_and_aggregate_subs(self):
        """The helper SHALL skip 'virt' (BlackHole) / 'aggt' / 'grup' subs and
        return only physical device names."""
        dump = [
            {"id": 53, "name": "多输出设备", "uid": "agg-uid", "class_id": "aagg",
             "class_status": 0, "transport": "grup", "transport_status": 0,
             "sub_uids": ["bh-uid", "spk-uid", "hp-uid"]},
            {"id": 92, "name": "BlackHole 2ch", "uid": "bh-uid", "class_id": "adev",
             "class_status": 0, "transport": "virt", "transport_status": 0, "sub_uids": []},
            {"id": 80, "name": "MacBook Air Speakers", "uid": "spk-uid", "class_id": "adev",
             "class_status": 0, "transport": "bltn", "transport_status": 0, "sub_uids": []},
            {"id": 172, "name": "External Headphones", "uid": "hp-uid", "class_id": "adev",
             "class_status": 0, "transport": "bltn", "transport_status": 0, "sub_uids": []},
        ]
        with patch.object(ms, "_coreaudio_device_raw_dump", return_value=dump):
            result = ms._get_multi_output_physical_subs("多输出设备")
        assert result == ["MacBook Air Speakers", "External Headphones"]

    def test_returns_empty_when_multi_output_not_in_dump(self):
        with patch.object(ms, "_coreaudio_device_raw_dump", return_value=[]):
            assert ms._get_multi_output_physical_subs("多输出设备") == []

    def test_returns_empty_when_multi_output_has_no_subs(self):
        dump = [
            {"id": 53, "name": "多输出设备", "uid": "agg-uid", "class_id": "aagg",
             "class_status": 0, "transport": "grup", "transport_status": 0, "sub_uids": []},
        ]
        with patch.object(ms, "_coreaudio_device_raw_dump", return_value=dump):
            assert ms._get_multi_output_physical_subs("多输出设备") == []


# ── save_config JSONC comment preservation ─────────────────────────────────


class TestSaveConfigPreservesComments:
    """`save_config` is invoked by `config --set k=v`. Before this fix it
    used `json.dump` and silently stripped all comments. The in-place editor
    walks the existing JSONC text, finds the lines whose values diverge from
    `cfg`, and rewrites only those values — preserving every comment,
    blank line and key ordering exactly. When the change is too structural
    to patch line-locally (new key, malformed file, missing file), the
    function falls back to plain `json.dump`."""

    SAMPLE_JSONC = (
        "{\n"
        "  // ── 并发控制 ────────────────────────────\n"
        "  // LLM 超时（秒）\n"
        "  \"llm_timeout\": 600,\n"
        "  // 并发 worker 数\n"
        "  \"polish_max_workers\": 0,\n"
        "\n"
        "  // ── 运行模式 ────────────────────────────\n"
        "  \"mode\": \"meeting\",\n"
        "\n"
        "  // STT 配置\n"
        "  \"stt\": {\n"
        "    \"funasr\": {\n"
        "      \"workers\": 0,        // 0 = auto\n"
        "      \"chunk_secs\": 300,\n"
        "      \"model\": \"paraformer-zh\"\n"
        "    }\n"
        "  }\n"
        "}\n"
    )

    def _patch_paths(self, tmp_path):
        cfg_dir = tmp_path
        cfg_file = cfg_dir / "config.jsonc"
        cfg_file.write_text(self.SAMPLE_JSONC, encoding="utf-8")
        return patch.multiple(ms, CONFIG_DIR=cfg_dir, CONFIG_FILE=cfg_file)

    def _parsed_cfg(self):
        """Parse SAMPLE_JSONC directly — bypass load_config's DEFAULT_CONFIG
        merge so we can drive `save_config` with a dict that contains only
        the keys we wrote into the test file. (The merge would otherwise
        inject every DEFAULT_CONFIG default and make them look like new
        keys to the in-place patcher.)"""
        return json.loads(ms._strip_jsonc_comments(self.SAMPLE_JSONC))

    def test_top_level_value_change_preserves_all_comments(self, tmp_path):
        with self._patch_paths(tmp_path):
            cfg = self._parsed_cfg()
            cfg["polish_max_workers"] = 5
            ms.save_config(cfg)
            text = ms.CONFIG_FILE.read_text(encoding="utf-8")
        # Every comment line from the original survives byte-for-byte.
        original_comment_lines = [l for l in self.SAMPLE_JSONC.splitlines() if "//" in l]
        new_comment_lines = [l for l in text.splitlines() if "//" in l]
        assert new_comment_lines == original_comment_lines
        assert '"polish_max_workers": 5' in text
        # Untouched values stay verbatim
        assert '"llm_timeout": 600' in text

    def test_nested_value_change_preserves_inline_comment(self, tmp_path):
        with self._patch_paths(tmp_path):
            cfg = self._parsed_cfg()
            cfg["stt"]["funasr"]["workers"] = 7
            ms.save_config(cfg)
            text = ms.CONFIG_FILE.read_text(encoding="utf-8")
        # Inline `// 0 = auto` comment on the workers line must survive.
        assert '"workers": 7,        // 0 = auto' in text

    def test_string_value_change_round_trips(self, tmp_path):
        with self._patch_paths(tmp_path):
            cfg = self._parsed_cfg()
            cfg["mode"] = "interview"
            ms.save_config(cfg)
            text = ms.CONFIG_FILE.read_text(encoding="utf-8")
        assert '"mode": "interview"' in text
        assert "// ── 运行模式 ────" in text

    def test_no_change_is_noop_and_keeps_file_byte_identical(self, tmp_path):
        with self._patch_paths(tmp_path):
            cfg = self._parsed_cfg()
            ms.save_config(cfg)
            text = ms.CONFIG_FILE.read_text(encoding="utf-8")
        assert text == self.SAMPLE_JSONC

    def test_new_top_level_key_splices_in_preserving_comments(self, tmp_path):
        """A NEW top-level key gets spliced in before the root closing
        brace — existing comments are preserved. Regression test for
        the schema-bump case (e.g. introducing a ``prompts`` section
        into a user config that predated it)."""
        with self._patch_paths(tmp_path):
            cfg = self._parsed_cfg()
            cfg["brand_new_setting"] = "hello"
            cfg["another_new_key"] = {"nested": True}
            ms.save_config(cfg)
            text = ms.CONFIG_FILE.read_text(encoding="utf-8")
        reloaded = json.loads(ms._strip_jsonc_comments(text))
        # Round-trip preserves data
        assert reloaded["brand_new_setting"] == "hello"
        assert reloaded["another_new_key"] == {"nested": True}
        assert reloaded["polish_max_workers"] == 0
        # Existing comments are preserved (no json.dump fallback)
        assert "//" in text

    def test_new_nested_key_still_falls_back_to_plain_json(self, tmp_path):
        """Nested missing-key inserts can't be done line-locally without
        knowing which scope's closing brace to splice into — those still
        fall back to json.dump (the comment-losing rewrite is preferable
        to a corrupted file)."""
        with self._patch_paths(tmp_path):
            cfg = self._parsed_cfg()
            # Inject a missing NESTED key (top-level "stt" exists but
            # "stt.brand_new_subkey" does not).
            cfg.setdefault("stt", {})["brand_new_subkey"] = "x"
            ms.save_config(cfg)
            text = ms.CONFIG_FILE.read_text(encoding="utf-8")
        reloaded = json.loads(text)
        assert reloaded["stt"]["brand_new_subkey"] == "x"
        # Fallback path discards comments — confirms we did NOT try to
        # splice line-locally for nested inserts.
        assert "//" not in text

    def test_missing_file_falls_back_to_plain_json(self, tmp_path):
        cfg_dir = tmp_path
        cfg_file = cfg_dir / "config.jsonc"
        assert not cfg_file.exists()
        with patch.multiple(ms, CONFIG_DIR=cfg_dir, CONFIG_FILE=cfg_file):
            ms.save_config({"polish_max_workers": 3})
            text = cfg_file.read_text(encoding="utf-8")
        # Plain JSON, no comments
        assert json.loads(text) == {"polish_max_workers": 3}

    def test_corrupt_existing_file_falls_back_to_plain_json(self, tmp_path):
        cfg_dir = tmp_path
        cfg_file = cfg_dir / "config.jsonc"
        cfg_file.write_text("{ not valid json", encoding="utf-8")
        with patch.multiple(ms, CONFIG_DIR=cfg_dir, CONFIG_FILE=cfg_file):
            ms.save_config({"polish_max_workers": 4})
            text = cfg_file.read_text(encoding="utf-8")
        assert json.loads(text) == {"polish_max_workers": 4}


# ── Meeting filename parsing + rename ───────────────────────────────────────


class TestSplitMeetingStem:
    """`_split_meeting_stem` extracts the timestamp prefix (always required)
    and an optional custom-name segment from a recording stem."""

    def test_timestamp_only(self):
        assert ms._split_meeting_stem("20260518_174926") == ("20260518_174926", None)

    def test_with_custom_name(self):
        assert ms._split_meeting_stem("20260518_174926.客户访谈") == (
            "20260518_174926", "客户访谈"
        )

    def test_with_custom_name_containing_dots(self):
        # Once we've matched a timestamp prefix, every dot afterwards is part
        # of the custom name — we capture greedily so a multi-dot custom
        # label like "weekly.standup" survives intact.
        assert ms._split_meeting_stem("20260518_174926.weekly.standup") == (
            "20260518_174926", "weekly.standup"
        )

    def test_unmatched_stem_returns_none(self):
        assert ms._split_meeting_stem("randomname") == (None, None)
        assert ms._split_meeting_stem("not_a_timestamp.foo") == (None, None)
        assert ms._split_meeting_stem("") == (None, None)


class TestScanMeetingArtifacts:
    def test_keeps_history_when_audio_was_deleted(self, tmp_path):
        stem = "20260902_133821.Nova AI 运维体系建设"
        meeting = tmp_path / f"{stem}.meeting.md"
        polish = tmp_path / f"{stem}.polish.txt"
        raw = tmp_path / f"{stem}.raw.txt"
        meeting.write_text("notes", encoding="utf-8")
        polish.write_text("polished", encoding="utf-8")
        raw.write_text("raw", encoding="utf-8")
        (tmp_path / "not-a-meeting.meeting.md").write_text("ignore")

        records = ms._scan_meeting_artifacts(tmp_path)

        assert len(records) == 1
        record = records[0]
        assert record["stem"] == stem
        assert record["audio_exists"] is False
        assert record["wav_path"] == tmp_path / f"{stem}.wav"
        assert record["meeting_md_path"] == meeting
        assert record["polish_path"] == polish
        assert record["raw_path"] == raw
        assert record["has_md"] is True
        assert record["has_polish"] is True
        assert record["has_raw"] is True

    def test_groups_audio_and_all_supported_artifacts(self, tmp_path):
        stem = "20260902_133821"
        _make_wav(tmp_path / f"{stem}.wav")
        for suffix in (".meeting.md", ".interview.md", ".sharing.md",
                       ".meta.json"):
            (tmp_path / f"{stem}{suffix}").write_text("x", encoding="utf-8")

        records = ms._scan_meeting_artifacts(tmp_path)

        assert len(records) == 1
        assert records[0]["audio_exists"] is True
        assert records[0]["meeting_md_path"].name == f"{stem}.meeting.md"
        assert records[0]["interview_md_path"].name == f"{stem}.interview.md"
        assert records[0]["sharing_md_path"].name == f"{stem}.sharing.md"


class TestArtifactOnlyMeetingFiles:
    def test_can_rename_surviving_artifacts_without_audio(self, tmp_path):
        stem = "20260902_133821"
        raw = tmp_path / f"{stem}.raw.txt"
        notes = tmp_path / f"{stem}.meeting.md"
        raw.write_text("raw", encoding="utf-8")
        notes.write_text("notes", encoding="utf-8")

        new_wav = ms._rename_meeting_files(tmp_path / f"{stem}.wav", "运维体系建设")

        assert new_wav == tmp_path / f"{stem}.运维体系建设.wav"
        assert (tmp_path / f"{stem}.运维体系建设.raw.txt").exists()
        assert (tmp_path / f"{stem}.运维体系建设.meeting.md").exists()
        assert not raw.exists()
        assert not notes.exists()

    def test_can_delete_surviving_artifacts_without_audio(self, tmp_path):
        stem = "20260902_133821"
        (tmp_path / f"{stem}.meeting.md").write_text("notes")
        (tmp_path / f"{stem}.polish.txt").write_text("polished")

        deleted, errors = ms._delete_meeting_files(tmp_path / f"{stem}.wav")

        assert deleted == 2
        assert errors == []
        assert list(tmp_path.iterdir()) == []


class TestSanitizeMeetingCustomName:
    def test_strips_filesystem_reserved_chars(self):
        # /, \, :, *, ?, ", <, >, |, plus C0 control chars are mapped to _.
        out = ms._sanitize_meeting_custom_name('a/b\\c:d*e?f"g<h>i|j')
        assert out == "a_b_c_d_e_f_g_h_i_j"

    def test_strips_leading_trailing_dots_and_whitespace(self):
        assert ms._sanitize_meeting_custom_name("  .foo.  ") == "foo"

    def test_empty_input_returns_empty(self):
        assert ms._sanitize_meeting_custom_name("") == ""
        assert ms._sanitize_meeting_custom_name(None) == ""  # type: ignore[arg-type]


class TestRenameMeetingFiles:
    def _seed(self, dir_: Path, stem: str, suffixes: list[str]) -> Path:
        wav = dir_ / f"{stem}.wav"
        wav.write_bytes(b"")
        for s in suffixes:
            (dir_ / f"{stem}{s}").write_text(f"{s} content", encoding="utf-8")
        return wav

    def test_renames_wav_and_all_companions(self, tmp_path):
        wav = self._seed(tmp_path, "20260518_174926",
                         [".raw.txt", ".polish.txt", ".meeting.md"])
        new_wav = ms._rename_meeting_files(wav, "客户访谈")
        assert new_wav == tmp_path / "20260518_174926.客户访谈.wav"
        assert new_wav.exists()
        assert (tmp_path / "20260518_174926.客户访谈.raw.txt").exists()
        assert (tmp_path / "20260518_174926.客户访谈.polish.txt").exists()
        assert (tmp_path / "20260518_174926.客户访谈.meeting.md").exists()
        # Old files are gone
        assert not wav.exists()
        assert not (tmp_path / "20260518_174926.raw.txt").exists()

    def test_can_strip_custom_name_back_to_bare_timestamp(self, tmp_path):
        wav = self._seed(tmp_path, "20260518_174926.客户访谈",
                         [".raw.txt", ".meeting.md"])
        new_wav = ms._rename_meeting_files(wav, "")
        assert new_wav == tmp_path / "20260518_174926.wav"
        assert (tmp_path / "20260518_174926.raw.txt").exists()
        assert (tmp_path / "20260518_174926.meeting.md").exists()
        assert not wav.exists()

    def test_collision_aborts_without_renaming(self, tmp_path):
        wav = self._seed(tmp_path, "20260518_174926", [".raw.txt"])
        # Pre-existing target with the new stem
        (tmp_path / "20260518_174926.客户访谈.wav").write_bytes(b"taken")
        result = ms._rename_meeting_files(wav, "客户访谈")
        assert result is None
        # Original files untouched
        assert wav.exists()
        assert (tmp_path / "20260518_174926.raw.txt").exists()

    def test_no_change_is_noop_and_returns_path(self, tmp_path):
        wav = self._seed(tmp_path, "20260518_174926.客户访谈", [".raw.txt"])
        result = ms._rename_meeting_files(wav, "客户访谈")
        assert result == wav  # no-op short-circuit
        assert wav.exists()
        assert (tmp_path / "20260518_174926.客户访谈.raw.txt").exists()

    def test_bad_stem_refuses_rename(self, tmp_path):
        wav = tmp_path / "not_a_timestamp.wav"
        wav.write_bytes(b"")
        assert ms._rename_meeting_files(wav, "anything") is None
        assert wav.exists()

    def test_missing_file_returns_none(self, tmp_path):
        assert ms._rename_meeting_files(tmp_path / "nope.wav", "x") is None

    def test_sanitises_filesystem_hostile_chars(self, tmp_path):
        wav = self._seed(tmp_path, "20260518_174926", [".raw.txt"])
        new_wav = ms._rename_meeting_files(wav, "a/b:c*d")
        # Reserved chars → _
        assert new_wav == tmp_path / "20260518_174926.a_b_c_d.wav"
        assert new_wav.exists()


# ── _resolve_prompt ──────────────────────────────────────────────────────────


class TestResolvePrompt:
    """Pipeline prompts are externalised in ``cfg["prompts"]`` with a
    fallback to ``DEFAULT_CONFIG["prompts"]``. ``polish`` lives at the top
    level (mode-agnostic); ``notes_zh`` / ``notes_en`` live under each
    mode (``meeting`` / ``interview``). Each value may be a string used
    verbatim, or a list of strings joined with ``\\n``."""

    def test_default_polish_top_level(self):
        # Empty user cfg + mode=None → top-level default polish.
        result = ms._resolve_prompt({}, "polish")
        assert "校对助手" in result
        assert "{transcript}" in result

    def test_default_notes_mode_scoped(self):
        # mode-scoped keys require the mode arg.
        meeting_zh = ms._resolve_prompt({}, "notes_zh", mode="meeting")
        assert "会议纪要助手" in meeting_zh
        interview_zh = ms._resolve_prompt({}, "notes_zh", mode="interview")
        assert "面试评估助手" in interview_zh

    def test_string_override_polish(self):
        cfg = {"prompts": {"polish": "custom polish {transcript}"}}
        assert ms._resolve_prompt(cfg, "polish") == "custom polish {transcript}"

    def test_list_override_joined_with_newline(self):
        cfg = {"prompts": {"polish": ["line A", "", "line C"]}}
        assert ms._resolve_prompt(cfg, "polish") == "line A\n\nline C"

    def test_partial_override_keeps_other_defaults(self):
        # Override only polish — notes for both modes still default.
        cfg = {"prompts": {"polish": "X"}}
        assert ms._resolve_prompt(cfg, "polish") == "X"
        assert "会议纪要助手" in ms._resolve_prompt(cfg, "notes_zh", mode="meeting")
        assert "面试评估助手" in ms._resolve_prompt(cfg, "notes_zh", mode="interview")

    def test_partial_override_in_mode_block(self):
        cfg = {"prompts": {"meeting": {"notes_zh": "Y"}}}
        assert ms._resolve_prompt(cfg, "notes_zh", mode="meeting") == "Y"
        # interview side unaffected.
        assert "面试评估助手" in ms._resolve_prompt(cfg, "notes_zh", mode="interview")

    def test_invalid_type_raises_typeerror(self):
        cfg = {"prompts": {"polish": 42}}
        with pytest.raises(TypeError, match="must be str or list"):
            ms._resolve_prompt(cfg, "polish")

    def test_unknown_key_raises_keyerror(self):
        # Programming bug, not a user one — surface it loudly.
        with pytest.raises(KeyError):
            ms._resolve_prompt({}, "no_such_key")
        with pytest.raises(KeyError):
            ms._resolve_prompt({}, "no_such_key", mode="meeting")

    def test_transcript_token_preserved(self):
        # _resolve_prompt does NOT substitute — callers do via .replace().
        cfg: dict = {}
        assert "{transcript}" in ms._resolve_prompt(cfg, "polish")
        for mode in ("meeting", "interview"):
            for key in ("notes_zh", "notes_en"):
                assert "{transcript}" in ms._resolve_prompt(cfg, key, mode=mode), \
                    f"{mode}.{key} missing {{transcript}} token"

    def test_non_dict_prompts_falls_back_to_default(self):
        # A malformed user cfg with prompts as a non-dict should still
        # return the default, not crash.
        cfg = {"prompts": "oops not a dict"}
        assert "{transcript}" in ms._resolve_prompt(cfg, "polish")
        assert "{transcript}" in ms._resolve_prompt(cfg, "notes_zh", mode="meeting")

    def test_polish_speaker_label_instruction_present(self):
        # The generalised speaker-labelling rule lives in the unified
        # polish prompt now; both interviewer/candidate and meeting users
        # see the same instruction.
        polish = ms._resolve_prompt({}, "polish")
        assert "区分不同发言者" in polish


# ── Sharing-summary mode ────────────────────────────────────────────────────


class TestSharingMode:
    """The `sharing` mode is a first-class peer to `meeting` / `interview`:
    own prompt block, own artifact suffix, own UI button. These tests pin
    the invariants that make that wiring work; the GUI surface is covered
    by the manual smoke test plan."""

    def test_modes_registry_contains_sharing(self):
        assert "sharing" in ms.MODES
        assert ms._NOTES_SUFFIX["sharing"] == ".sharing.md"

    def test_default_sharing_notes_zh_resolves(self):
        zh = ms._resolve_prompt({}, "notes_zh", mode="sharing")
        assert "{transcript}" in zh
        assert "分享正文" in zh
        assert "问答" in zh

    def test_default_sharing_notes_en_resolves(self):
        en = ms._resolve_prompt({}, "notes_en", mode="sharing")
        assert "{transcript}" in en
        assert "Detailed Walkthrough" in en
        assert "Q&A" in en

    def test_user_override_preferred_over_default(self):
        cfg = {"prompts": {"sharing": {"notes_en": "custom {transcript}"}}}
        assert ms._resolve_prompt(cfg, "notes_en", mode="sharing") == "custom {transcript}"
        # The zh side still falls back to the default.
        assert "分享正文" in ms._resolve_prompt(cfg, "notes_zh", mode="sharing")

    def test_list_of_strings_joins_on_newline(self):
        cfg = {"prompts": {"sharing": {"notes_zh": ["A", "", "C", "{transcript}"]}}}
        out = ms._resolve_prompt(cfg, "notes_zh", mode="sharing")
        assert out == "A\n\nC\n{transcript}"

    def test_mode_label_dispatch(self):
        # `generate_notes` reads this dict; pinning the value here keeps the
        # print-prefix consistent with the user-facing CLAUDE.md docs.
        assert ms._MODE_LABELS_ZH["sharing"] == "分享总结"

    def test_save_minutes_writes_sharing_md(self, tmp_path):
        wav = tmp_path / "20260521_140000.wav"
        out = ms.save_minutes("# Sharing recap", wav, mode="sharing")
        assert out == tmp_path / "20260521_140000.sharing.md"
        assert out.read_text(encoding="utf-8") == "# Sharing recap"

    def test_save_minutes_sharing_preserves_custom_name(self, tmp_path):
        # `<timestamp>.<custom_name>.wav` -> the sharing artifact carries the
        # same custom-name segment so the sibling-cascade rename / delete
        # logic keeps the files together.
        wav = tmp_path / "20260521_140000.内部分享.wav"
        out = ms.save_minutes("body", wav, mode="sharing")
        assert out == tmp_path / "20260521_140000.内部分享.sharing.md"

    def test_rename_cascades_sharing_md(self, tmp_path):
        # _rename_meeting_files is glob-based — it picks up every sibling that
        # shares the stem prefix. This test pins the .sharing.md behaviour
        # so a future suffix-enumeration refactor doesn't regress it.
        wav = tmp_path / "20260518_174926.wav"
        wav.write_bytes(b"")
        for suf in (".raw.txt", ".polish.txt", ".sharing.md"):
            (tmp_path / f"20260518_174926{suf}").write_text(
                f"{suf} content", encoding="utf-8"
            )
        new_wav = ms._rename_meeting_files(wav, "技术分享")
        assert new_wav == tmp_path / "20260518_174926.技术分享.wav"
        assert (tmp_path / "20260518_174926.技术分享.sharing.md").exists()
        assert (tmp_path / "20260518_174926.技术分享.sharing.md").read_text(
            encoding="utf-8"
        ) == ".sharing.md content"
        assert not (tmp_path / "20260518_174926.sharing.md").exists()

    def test_rename_aborts_on_sharing_md_collision(self, tmp_path):
        wav = tmp_path / "20260518_174926.wav"
        wav.write_bytes(b"")
        (tmp_path / "20260518_174926.sharing.md").write_text("a", encoding="utf-8")
        # Pre-existing target on the .sharing.md side blocks the cascade
        # the same way a .wav collision would.
        (tmp_path / "20260518_174926.客户分享.sharing.md").write_text(
            "taken", encoding="utf-8"
        )
        result = ms._rename_meeting_files(wav, "客户分享")
        assert result is None
        # Original files untouched.
        assert wav.exists()
        assert (tmp_path / "20260518_174926.sharing.md").read_text(
            encoding="utf-8"
        ) == "a"
        assert (tmp_path / "20260518_174926.客户分享.sharing.md").read_text(
            encoding="utf-8"
        ) == "taken"

    def test_delete_cascades_sharing_md(self, tmp_path):
        wav = tmp_path / "20260518_174926.wav"
        wav.write_bytes(b"")
        (tmp_path / "20260518_174926.raw.txt").write_text("r", encoding="utf-8")
        (tmp_path / "20260518_174926.sharing.md").write_text("s", encoding="utf-8")
        deleted, errors = ms._delete_meeting_files(wav)
        assert errors == []
        # .wav + .raw.txt + .sharing.md
        assert deleted == 3
        assert not wav.exists()
        assert not (tmp_path / "20260518_174926.sharing.md").exists()

    def test_cli_rejects_unknown_mode(self):
        # argparse should reject any --mode value not in MODES with a
        # non-zero exit and a message that lists the valid choices.
        result = subprocess.run(
            [sys.executable, str(Path(__file__).parent.parent / "meetingscribe.py"),
             "record", "--mode", "bogus"],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode != 0
        # argparse writes the error to stderr.
        err = result.stderr.lower()
        assert "bogus" in err or "invalid choice" in err
        # The valid choices should be mentioned somewhere in the message.
        assert "sharing" in err or "meeting" in err


class TestQuietCaptureProgressFilter:
    """tqdm redraws with \\r and str.splitlines() splits on it, so one FunASR
    call used to land as hundreds of bar frames in the daily log (~5 000 of
    8 583 [CAPTION] lines in a single caption session). Frames are dropped;
    everything else must still reach the log."""

    def _capture(self, monkeypatch, emit: str):
        logged: list = []
        monkeypatch.setattr(ms, "_log", lambda cat, msg: logged.append((cat, msg)))
        with ms._QuietCapture("STT"):
            sys.stdout.write(emit)
        return [msg for _, msg in logged]

    def test_tqdm_bar_frames_dropped(self, monkeypatch):
        bar = ("\r  0%|          | 0/1 [00:00<?, ?it/s]"
               "\r100%|##########| 1/1 [00:01<00:00,  1.13s/it]\n")
        assert self._capture(monkeypatch, bar) == []

    def test_ansi_coloured_bar_dropped(self, monkeypatch):
        coloured = ("\x1b[A  0%|\x1b[34m          \x1b[0m| 0/1 "
                    "[00:00<?, ?it/s]\x1b[A\n")
        assert self._capture(monkeypatch, coloured) == []

    def test_real_diagnostics_still_logged(self, monkeypatch):
        out = self._capture(monkeypatch, "rtf_avg: 0.123\nUserWarning: heads up\n")
        assert out == ["rtf_avg: 0.123", "UserWarning: heads up"]

    def test_ansi_stripped_from_kept_lines(self, monkeypatch):
        out = self._capture(monkeypatch, "\x1b[31mERROR: boom\x1b[0m\n")
        assert out == ["ERROR: boom"]

    def test_blank_lines_dropped(self, monkeypatch):
        assert self._capture(monkeypatch, "\n   \n\n") == []

    def test_category_preserved_and_streams_restored(self, monkeypatch):
        logged: list = []
        monkeypatch.setattr(ms, "_log", lambda cat, msg: logged.append((cat, msg)))
        saved_out, saved_err = sys.stdout, sys.stderr
        with ms._QuietCapture("CAPTION"):
            print("hello")
        assert logged == [("CAPTION", "hello")]
        assert sys.stdout is saved_out and sys.stderr is saved_err

    def test_exceptions_not_swallowed(self, monkeypatch):
        monkeypatch.setattr(ms, "_log", lambda cat, msg: None)
        with pytest.raises(ValueError):
            with ms._QuietCapture("STT"):
                raise ValueError("boom")


class TestDevicePlanLogThrottle:
    """The plan is re-derived every monitor tick — once a second while
    recording. Logging each one made it 37% of a day's log (7385 lines, 3
    distinct values). Repeats are throttled; changes are not."""

    @pytest.fixture(autouse=True)
    def _reset(self):
        ms._device_plan_log_state.update(msg=None, at=0.0)
        yield
        ms._device_plan_log_state.update(msg=None, at=0.0)

    def _sink(self, monkeypatch):
        out = []
        monkeypatch.setattr(ms, "_log", lambda cat, msg: out.append((cat, msg)))
        return out

    def test_first_line_always_logged(self, monkeypatch):
        out = self._sink(monkeypatch)
        ms._log_device_plan("plan: mic='A' sys='B'")
        assert out == [("DEVICE", "plan: mic='A' sys='B'")]

    def test_identical_repeat_suppressed(self, monkeypatch):
        out = self._sink(monkeypatch)
        for _ in range(5):
            ms._log_device_plan("plan: mic='A' sys='B'")
        assert len(out) == 1

    def test_change_bypasses_the_throttle(self, monkeypatch):
        """A device swap must never wait for the heartbeat window."""
        out = self._sink(monkeypatch)
        ms._log_device_plan("plan: mic='A' sys='B'")
        ms._log_device_plan("plan: mic='USB headset' sys='B'")
        assert len(out) == 2

    def test_warning_change_also_bypasses(self, monkeypatch):
        out = self._sink(monkeypatch)
        ms._log_device_plan("plan: mic='A' warnings=[]")
        ms._log_device_plan("plan: mic='A' warnings=['no-mic']")
        assert len(out) == 2

    def test_heartbeat_after_the_interval(self, monkeypatch):
        out = self._sink(monkeypatch)
        ms._log_device_plan("plan: mic='A'")
        # Backdate the last emission past the heartbeat window.
        ms._device_plan_log_state["at"] -= ms._DEVICE_PLAN_LOG_INTERVAL_SEC + 0.1
        ms._log_device_plan("plan: mic='A'")
        assert len(out) == 2

    def test_flip_flopping_plans_both_logged(self, monkeypatch):
        out = self._sink(monkeypatch)
        for msg in ("plan: A", "plan: B", "plan: A", "plan: B"):
            ms._log_device_plan(msg)
        assert len(out) == 4      # every transition is a real event

    def test_one_second_ticks_collapse_by_three(self, monkeypatch):
        """The measured real-world pattern: identical plan, one tick a second
        for 9 s. 7385 such lines in one day became 37% of the log."""
        out = self._sink(monkeypatch)
        clock = [1000.0]
        monkeypatch.setattr(ms.time, "time", lambda: clock[0])
        for _ in range(9):
            ms._log_device_plan("plan: steady")
            clock[0] += 1.0
        # t=0 logs, then only t=3 and t=6 clear the 3 s heartbeat.
        assert len(out) == 3

    def test_change_midway_through_steady_ticks(self, monkeypatch):
        out = self._sink(monkeypatch)
        clock = [1000.0]
        monkeypatch.setattr(ms.time, "time", lambda: clock[0])
        for i in range(6):
            ms._log_device_plan("plan: B" if i == 2 else "plan: A")
            clock[0] += 1.0
        # t=0 A, t=2 B (change), t=3 A (change back), t=6 would be next
        # heartbeat but the loop ends at t=5 → 3 lines, none of them delayed.
        assert [m for _, m in out] == ["plan: A", "plan: B", "plan: A"]


class TestMultiStreamRecorderStaleStreams:
    """A device unplugged mid-recording (or replugged as a new CoreAudio
    object) must be detected from CoreAudio and the streams rebuilt — the
    PortAudio cache keeps listing it and the dead stream keeps delivering
    another input's audio (measured: a sample-for-sample copy of BlackHole)."""

    def _rec(self):
        rec = ms.MultiStreamRecorder(["BlackHole 2ch", "External Microphone"], 48000,
                                     role_labels=["system", "mic"])
        rec._streams = {"BlackHole 2ch": MagicMock(), "External Microphone": MagicMock()}
        rec._ca_ids = {"BlackHole 2ch": 81, "External Microphone": 146}
        rec._frames = {"BlackHole 2ch": [np.full((4, 1), 0.1, np.float32)],
                       "External Microphone": [np.full((4, 1), 0.2, np.float32)]}
        rec.recording = True
        return rec

    @pytest.fixture(autouse=True)
    def _darwin(self, monkeypatch):
        monkeypatch.setattr(ms.sys, "platform", "darwin")

    def test_unplugged_device_is_stale(self, monkeypatch):
        monkeypatch.setattr(ms, "_coreaudio_device_ids", lambda: {"BlackHole 2ch": 81})
        assert self._rec()._stale_streams() == ["External Microphone"]

    def test_replugged_device_with_new_id_is_stale(self, monkeypatch):
        monkeypatch.setattr(ms, "_coreaudio_device_ids",
                            lambda: {"BlackHole 2ch": 81, "External Microphone": 190})
        assert self._rec()._stale_streams() == ["External Microphone"]

    def test_unchanged_devices_are_not_stale(self, monkeypatch):
        monkeypatch.setattr(ms, "_coreaudio_device_ids",
                            lambda: {"BlackHole 2ch": 81, "External Microphone": 146})
        assert self._rec()._stale_streams() == []

    def test_failed_query_never_triggers_rebuild(self, monkeypatch):
        monkeypatch.setattr(ms, "_coreaudio_device_ids", lambda: {})
        assert self._rec()._stale_streams() == []

    def _rebuild(self, monkeypatch, new_mic):
        rec = self._rec()
        monkeypatch.setattr(ms, "_refresh_portaudio", lambda: None)
        monkeypatch.setattr(ms, "resolve_audio_devices",
                            lambda query_fresh=False: ms.AudioPlan(
                                sys_source_name="BlackHole 2ch", mic_name=new_mic))
        opened = []

        def fake_open(dev):
            opened.append(dev)
            rec._streams[dev] = MagicMock()
            rec._frames[dev] = [np.full((4, 1), 0.9, np.float32)]   # post-rebuild audio
            return True

        monkeypatch.setattr(rec, "_try_open", fake_open)
        old_streams = dict(rec._streams)
        rec._rebuild_streams(["External Microphone"])
        return rec, opened, old_streams

    def test_unplug_switches_mic_and_keeps_one_continuous_channel(self, monkeypatch):
        rec, opened, old = self._rebuild(monkeypatch, "MacBook Air Microphone")
        assert rec.wanted == ["BlackHole 2ch", "MacBook Air Microphone"]
        assert opened == ["BlackHole 2ch", "MacBook Air Microphone"]
        for s in old.values():                        # every old stream closed
            s.stop.assert_called_once()
        mic = rec._frames["MacBook Air Microphone"]
        assert [float(f[0, 0]) for f in mic] == pytest.approx([0.2, 0.9])  # prior + new
        assert "External Microphone" not in rec._frames

    def test_replug_same_name_keeps_earlier_frames(self, monkeypatch):
        rec, _, _ = self._rebuild(monkeypatch, "External Microphone")
        mic = rec._frames["External Microphone"]
        assert [float(f[0, 0]) for f in mic] == pytest.approx([0.2, 0.9])
        sysf = rec._frames["BlackHole 2ch"]
        assert [float(f[0, 0]) for f in sysf] == pytest.approx([0.1, 0.9])

    def test_monitor_iteration_rebuilds_on_stale(self, monkeypatch):
        rec = self._rec()
        monkeypatch.setattr(ms, "_coreaudio_device_ids", lambda: {"BlackHole 2ch": 81})
        called = []
        monkeypatch.setattr(rec, "_rebuild_streams", lambda stale: called.append(stale))
        rec._monitor_iteration()
        assert called == [["External Microphone"]]
