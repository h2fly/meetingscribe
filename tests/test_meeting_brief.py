"""The notes prompts' {meeting} block: recording time + linked event info."""
import json

import meetingscribe as ms


def test_brief_with_calendar(tmp_path):
    wav = tmp_path / "20261103_141753.专题会.wav"
    wav.write_bytes(b"")
    wav.with_name("20261103_141753.专题会.meta.json").write_text(json.dumps({
        "calendar": {"title": "组织专题会", "start": "14:00", "end": "17:00",
                     "location": "Room 4N1", "attendees": ["A, B"]}}), encoding="utf-8")
    assert ms._meeting_brief(wav) == ("录音时间：2026-11-03 14:17\n名称：组织专题会\n"
                                      "日程时间：14:00–17:00\n地点：Room 4N1")


def test_brief_without_calendar_still_has_date(tmp_path):
    assert ms._meeting_brief(tmp_path / "20261214_093001.wav") == "录音时间：2026-12-14 09:30"
    assert ms._meeting_brief(tmp_path / "random.wav") == ""
    assert ms._meeting_brief(None) == ""
    assert ms._meeting_brief(tmp_path / "20261399_999999.wav") == ""   # digits, not a date


def _capture(monkeypatch):
    prompts = []
    monkeypatch.setattr(ms, "_llm_run", lambda p, *a, **k: prompts.append(p) or "OUT")
    return prompts


def test_every_notes_prompt_gets_the_block(monkeypatch):
    prompts = _capture(monkeypatch)
    for mode in ms.MODES:
        ms.generate_notes("转写{meeting}", "claude", ms.load_config(), mode,
                          meeting="名称：周会")
    assert len(prompts) == 2 * len(ms.MODES)
    for p in prompts:
        assert "名称：周会" in p
        assert "{meeting}" not in p.replace("转写{meeting}", "")   # placeholder filled
        assert "转写{meeting}" in p          # transcript text is never expanded
        assert "声纹聚类" in p or "voice-print clustering" in p


def test_empty_block_renders_none(monkeypatch):
    prompts = _capture(monkeypatch)
    ms.generate_notes("x", "claude", ms.load_config(), "meeting")
    assert all("{meeting}" not in p for p in prompts)


def test_goal_notes_gets_the_block(monkeypatch):
    prompts = _capture(monkeypatch)
    ms.generate_goal_notes("x", "claude", ms.load_config(),
                           {"id": "1a2b3c4d", "name": "g", "prompt": "总结"},
                           meeting="名称：周会")
    assert "名称：周会" in prompts[0] and "声纹聚类" in prompts[0]
