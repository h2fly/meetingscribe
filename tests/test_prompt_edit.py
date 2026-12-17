"""Editing the meeting / interview / sharing prompts from the GUI.

Prompts live in config.jsonc as multi-line arrays under comments that explain
them; saving one must replace exactly that array and keep every comment.
"""
import json
import shutil
from pathlib import Path

import pytest

import meetingscribe as ms

ROOT = Path(__file__).resolve().parent.parent


def _comments(text: str) -> "list[str]":
    return [l.strip() for l in text.splitlines() if l.strip().startswith("//")]


def _parse(text: str) -> dict:
    return json.loads(ms._strip_jsonc_comments(text))


@pytest.fixture
def shipped() -> str:
    return (ROOT / "config.jsonc").read_text(encoding="utf-8")


def test_replaces_one_prompt_and_keeps_every_comment(shipped):
    path = ("prompts", "meeting", "notes_zh")
    new = ["只要三条要点。", "", "{transcript}"]
    out = ms._replace_jsonc_value(shipped, path, new)
    assert out is not None
    assert _comments(out) == _comments(shipped)
    before, after = _parse(shipped), _parse(out)
    assert after["prompts"]["meeting"]["notes_zh"] == new
    after["prompts"]["meeting"]["notes_zh"] = before["prompts"]["meeting"]["notes_zh"]
    assert after == before  # nothing else moved


def test_picks_the_key_in_its_own_scope(shipped):
    # notes_zh exists under meeting, interview and sharing.
    out = ms._replace_jsonc_value(shipped, ("prompts", "sharing", "notes_zh"),
                                  ["分享 {transcript}"])
    after, before = _parse(out), _parse(shipped)
    assert after["prompts"]["sharing"]["notes_zh"] == ["分享 {transcript}"]
    assert after["prompts"]["meeting"] == before["prompts"]["meeting"]
    assert after["prompts"]["interview"] == before["prompts"]["interview"]


def test_last_key_in_object_keeps_no_trailing_comma():
    text = ('{\n  "p": {\n    // the prompt\n    "a": [\n      "x"\n    ],\n'
            '    "b": [\n      "y"\n    ]\n  }\n}\n')
    out = ms._replace_jsonc_value(text, ("p", "b"), ["1", "2"])
    assert _parse(out) == {"p": {"a": ["x"], "b": ["1", "2"]}}
    assert "// the prompt" in out


def test_strings_with_brackets_and_slashes_inside():
    text = '{\n  "a": [\n    "see ] and } and // not a comment",\n    "[x]"\n  ], // keep\n  "b": 1\n}\n'
    out = ms._replace_jsonc_value(text, ("a",), ["new"])
    assert _parse(out) == {"a": ["new"], "b": 1}
    assert "// keep" in out


def test_scalar_with_inline_comment_and_no_comma():
    text = '{\n  "a": 1,\n  "b": 2 // two\n}\n'
    out = ms._replace_jsonc_value(text, ("b",), 3)
    assert _parse(out) == {"a": 1, "b": 3}
    assert "// two" in out


def test_missing_key_returns_none():
    assert ms._replace_jsonc_value('{\n  "a": 1\n}\n', ("prompts", "x"), ["y"]) is None


def test_update_prompt_values_writes_file_and_runtime(tmp_path, monkeypatch, shipped):
    cfg_file = tmp_path / "config.jsonc"
    shutil.copy(ROOT / "config.jsonc", cfg_file)
    monkeypatch.setattr(ms, "CONFIG_FILE", cfg_file)
    monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path)
    cfg = ms.load_config()
    text = "面试只看三点。\n\n{transcript}"
    ms.update_prompt_values(cfg, {("prompts", "interview", "notes_en"): text})
    assert ms._resolve_prompt(cfg, "notes_en", mode="interview") == text
    written = cfg_file.read_text(encoding="utf-8")
    assert _comments(written) == _comments(shipped)
    assert ms._resolve_prompt(ms.load_config(), "notes_en", mode="interview") == text


def test_unparseable_config_is_not_overwritten(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.jsonc"
    cfg_file.write_text("{ broken", encoding="utf-8")
    monkeypatch.setattr(ms, "CONFIG_FILE", cfg_file)
    with pytest.raises(ValueError):
        ms.update_prompt_values({}, {("prompts", "meeting", "notes_zh"): "x {transcript}"})
    assert cfg_file.read_text(encoding="utf-8") == "{ broken"
