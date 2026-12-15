"""Notes start from the raw transcript, concurrently with polish (_EarlyNotes)."""
import threading
import types
from pathlib import Path

import pytest

import meetingscribe as ms


RAW = "[002.1s] 第一句。\n[016.9s] [说话人1] 第二句。\n"


def test_raw_for_notes_strips_timestamps_keeps_speakers():
    assert ms._raw_for_notes(RAW) == "第一句。\n[说话人1] 第二句。\n"


ON = {"notes_overlap_polish": True}


def test_default_is_off_and_shipped_config_agrees():
    """Off by default: polish maps [说话人N] to attendee names, so notes
    from the raw transcript lost action items and named owners."""
    assert ms.DEFAULT_CONFIG["notes_overlap_polish"] is False
    assert ms.load_config().get("notes_overlap_polish") is False
    e = ms._EarlyNotes(lambda t: "N", {})
    e.start(RAW)
    assert e.result() is None


def test_disabled_never_starts():
    calls = []
    e = ms._EarlyNotes(lambda t: calls.append(t) or "N", {"notes_overlap_polish": False})
    e.start(RAW)
    assert e.result() is None and calls == []


def test_empty_raw_never_starts():
    e = ms._EarlyNotes(lambda t: "N", ON)
    e.start("   \n")
    assert e.result() is None


def test_starts_once_and_returns_result():
    seen = []
    e = ms._EarlyNotes(lambda t: seen.append(t) or "NOTES", ON)
    e.start(RAW)
    e.start("[1.0s] 别的")          # second start is ignored
    assert e.result() == "NOTES"
    assert seen == ["第一句。\n[说话人1] 第二句。\n"]


def test_result_reraises_notes_failure():
    def boom(_):
        raise RuntimeError("llm down")
    e = ms._EarlyNotes(boom, ON)
    e.start(RAW)
    with pytest.raises(RuntimeError, match="llm down"):
        e.result()


def test_notify_failure_does_not_break_start():
    def bad_notify(_):
        raise ValueError("ui gone")
    e = ms._EarlyNotes(lambda t: "N", ON, notify=bad_notify)
    e.start(RAW)
    assert e.result() == "N"


def test_on_raw_ready_fires_before_polish_tail_is_awaited(monkeypatch):
    """The whole point: notes must be able to start while polish chunks are
    still in flight. Polish here blocks until on_raw_ready has fired — if the
    hook ran only after the polish results were collected, this deadlocks
    (bounded by the wait timeout and caught by the assert)."""
    raw_ready = threading.Event()

    def fake_llm(prompt, provider, cfg, label):
        if label == "预热":
            return "ok"
        assert raw_ready.wait(5), "polish was awaited before on_raw_ready fired"
        return f"P({label})"

    def fake_transcribe(audio, provider, cfg, on_progress=None, on_chunk_done=None):
        on_chunk_done("块一", 0)
        on_chunk_done("块二", 1)
        return RAW

    monkeypatch.setattr(ms, "_llm_run", fake_llm)
    monkeypatch.setattr(ms, "transcribe", fake_transcribe)
    monkeypatch.setattr(ms, "_resolve_transcribe_provider", lambda p, c: "sensevoice")
    got = []

    def hook(raw):
        got.append(raw)
        raw_ready.set()

    raw, polished = ms.transcribe_and_polish(
        Path("x.wav"), "auto", "claude", {"polish_max_workers": 2}, "meeting",
        on_raw_ready=hook)
    assert got == [RAW] and raw == RAW
    assert polished == "P(校对[块1])\n\nP(校对[块2])"


def test_on_raw_ready_cloud_stt_path(monkeypatch):
    monkeypatch.setattr(ms, "_resolve_transcribe_provider", lambda p, c: "openai")
    monkeypatch.setattr(ms, "transcribe", lambda *a, **k: RAW)
    order = []
    monkeypatch.setattr(ms, "polish_transcript",
                        lambda *a, **k: order.append("polish") or "POL")
    ms.transcribe_and_polish(Path("x.wav"), "openai", "claude", {}, "meeting",
                             on_raw_ready=lambda r: order.append("raw"))
    assert order == ["raw", "polish"]


# ── CLI `transcribe` end to end ───────────────────────────────────────────────

@pytest.fixture
def cli(monkeypatch, tmp_path):
    # _cmd_transcribe_body migrates CONFIG_DIR/recordings into month folders
    # at startup — without this it ran against the developer's real folder.
    monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path / "cfg")
    wav = tmp_path / "20261214_100000.wav"
    wav.write_bytes(b"RIFF")
    notes_inputs = []

    def fake_tap(audio, tp, pp, cfg, mode, on_progress=None, roster="",
                 on_raw_ready=None):
        if on_raw_ready:
            on_raw_ready(RAW)
        return RAW, "POLISHED"

    monkeypatch.setattr(ms, "transcribe_and_polish", fake_tap)
    monkeypatch.setattr(ms, "polish_transcript", lambda *a, **k: "POLISHED")
    monkeypatch.setattr(ms, "generate_notes",
                        lambda t, *a, **k: notes_inputs.append(t) or "NOTES")
    monkeypatch.setattr(ms, "_auto_update_hotwords", lambda *a, **k: [])
    monkeypatch.setattr(ms, "_meeting_context", lambda p: ("", ""))

    def run(path, **cfg_over):
        cfg = {"mode": "meeting", **cfg_over}
        args = types.SimpleNamespace(file=str(path), mode="meeting")
        ms._cmd_transcribe_body(args, cfg)
        return notes_inputs

    return wav, run


def test_cli_default_notes_wait_for_polish(cli):
    wav, run = cli
    assert run(wav) == ["POLISHED"]


def test_cli_fresh_run_notes_from_raw(cli):
    wav, run = cli
    assert run(wav, notes_overlap_polish=True) == [ms._raw_for_notes(RAW)]
    assert wav.with_name(wav.stem + ".meeting.md").read_text(encoding="utf-8") == "NOTES"
    assert wav.with_name(wav.stem + ".polish.txt").read_text(encoding="utf-8") == "POLISHED"


def test_cli_overlap_off_uses_polished(cli):
    wav, run = cli
    assert run(wav, notes_overlap_polish=False) == ["POLISHED"]
    wav.with_name(wav.stem + ".meeting.md").unlink()


def test_cli_existing_polish_uses_polished(cli):
    wav, run = cli
    wav.with_name(wav.stem + ".raw.txt").write_text(RAW, encoding="utf-8")
    wav.with_name(wav.stem + ".polish.txt").write_text("OLD POLISH", encoding="utf-8")
    assert run(wav) == ["OLD POLISH"]


def test_cli_raw_txt_input_overlaps_polish(cli):
    """Also covers the old NameError: a .raw.txt input never bound roster."""
    wav, run = cli
    raw_path = wav.with_name(wav.stem + ".raw.txt")
    raw_path.write_text(RAW, encoding="utf-8")
    assert run(raw_path, notes_overlap_polish=True) == [ms._raw_for_notes(RAW)]


def test_cli_polish_txt_input(cli):
    wav, run = cli
    pol = wav.with_name(wav.stem + ".polish.txt")
    pol.write_text("GIVEN POLISH", encoding="utf-8")
    assert run(pol) == ["GIVEN POLISH"]


def test_cli_polish_failure_propagates(cli, monkeypatch):
    wav, run = cli

    def failing(audio, tp, pp, cfg, mode, on_progress=None, roster="",
                on_raw_ready=None):
        on_raw_ready(RAW)
        raise RuntimeError("polish failed")

    monkeypatch.setattr(ms, "transcribe_and_polish", failing)
    with pytest.raises(RuntimeError, match="polish failed"):
        run(wav, notes_overlap_polish=True)
    assert not wav.with_name(wav.stem + ".meeting.md").exists()
