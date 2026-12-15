"""仅删除录音文件: drop the .wav, keep every text artifact."""
from pathlib import Path

import meetingscribe as ms


def _meeting(tmp_path: Path, stem="20261214_150300.项目周会", **files):
    wav = tmp_path / f"{stem}.wav"
    wav.write_bytes(b"\0" * 4096)
    for suffix, text in files.items():
        (tmp_path / f"{stem}{suffix}").write_text(text, encoding="utf-8")
    return wav


def test_deletes_only_the_wav(tmp_path):
    wav = _meeting(tmp_path, **{".raw.txt": "r", ".polish.txt": "p",
                                ".meeting.md": "m", ".meta.json": "{}"})
    goal = tmp_path / f"{wav.stem}.goal-1a2b3c4d.md"
    goal.write_text("g", encoding="utf-8")
    freed, err = ms._delete_meeting_audio(wav)
    assert (freed, err) == (4096, None)
    assert not wav.exists()
    left = sorted(p.name[len(wav.stem):] for p in tmp_path.iterdir())
    assert left == [".goal-1a2b3c4d.md", ".meeting.md", ".meta.json",
                    ".polish.txt", ".raw.txt"]


def test_meeting_stays_listed_and_runnable_after(tmp_path):
    wav = _meeting(tmp_path, **{".polish.txt": "p"})
    ms._delete_meeting_audio(wav)
    [m] = ms._scan_meeting_artifacts(tmp_path)
    assert m["audio_exists"] is False and m["has_polish"]
    assert ms._pipeline_can_run(m) and ms._meeting_has_text(m)


def test_missing_wav_is_not_an_error(tmp_path):
    assert ms._delete_meeting_audio(tmp_path / "20261214_150300.wav") == (0, None)


def test_refuses_non_wav(tmp_path):
    p = tmp_path / "20261214_150300.polish.txt"
    p.write_text("keep", encoding="utf-8")
    freed, err = ms._delete_meeting_audio(p)
    assert freed == 0 and "not a .wav" in err and p.exists()


def test_unlink_failure_is_reported(tmp_path, monkeypatch):
    wav = _meeting(tmp_path)

    def deny(self, *a, **k):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "unlink", deny)
    freed, err = ms._delete_meeting_audio(wav)
    assert freed == 0 and "PermissionError" in err


def test_pipeline_can_run():
    assert ms._pipeline_can_run({"audio_exists": True})
    assert ms._pipeline_can_run({"audio_exists": False, "has_raw": True})
    assert ms._pipeline_can_run({"audio_exists": False, "has_polish": True})
    # summary only: can be opened, but there is nothing to generate from
    assert not ms._pipeline_can_run({"audio_exists": False, "has_md": True})


def test_meeting_has_text():
    assert not ms._meeting_has_text({"has_raw": False, "has_polish": False, "has_md": False})
    assert ms._meeting_has_text({"has_md": True})


def test_human_bytes():
    assert ms._human_bytes(1_276_000_000) == "1.3 GB"
    assert ms._human_bytes(55_000_000) == "55 MB"
    assert ms._human_bytes(12_300) == "12 KB"
    assert ms._human_bytes(10) == "10 B"
