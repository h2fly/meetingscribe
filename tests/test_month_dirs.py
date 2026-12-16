"""recordings/YYYYMM/ layout: new files, startup migration, scanning."""
from pathlib import Path

import pytest

import meetingscribe as ms


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path)
    r = tmp_path / "recordings"
    r.mkdir()
    return r


def touch(p: Path, text="x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def test_new_recording_path_uses_stem_month(root):
    p = ms._new_recording_path(root, "20261214_150300.项目周会")
    assert p == root / "202612" / "20261214_150300.项目周会.wav"
    assert p.parent.is_dir()


def test_migration_moves_flat_files_by_their_timestamp(root):
    names = ["20261203_103607.Kai _ Noor.wav", "20261203_103607.Kai _ Noor.polish.txt",
             "20261203_103607.Kai _ Noor.meeting.funasr.md", "20261130_090000.meta.json"]
    for n in names:
        touch(root / n)
    touch(root / "notes.txt")                      # not ours: stays
    touch(root / "99999999_999999.wav")            # invalid date: stays
    moved, problems = ms._migrate_recordings_to_month_dirs(root)
    assert (moved, problems) == (4, [])
    assert sorted(p.name for p in (root / "202612").iterdir()) == sorted(names[:3])
    assert (root / "202611" / "20261130_090000.meta.json").exists()
    assert sorted(p.name for p in root.iterdir() if p.is_file()) == ["99999999_999999.wav", "notes.txt"]
    assert ms._migrate_recordings_to_month_dirs(root) == (0, [])   # idempotent


def test_migration_never_overwrites(root):
    touch(root / "20261203_103607.raw.txt", "flat")
    touch(root / "202612" / "20261203_103607.raw.txt", "already there")
    moved, problems = ms._migrate_recordings_to_month_dirs(root)
    assert moved == 0 and len(problems) == 1
    assert (root / "20261203_103607.raw.txt").read_text(encoding="utf-8") == "flat"
    assert (root / "202612" / "20261203_103607.raw.txt").read_text(encoding="utf-8") == "already there"


def test_missing_root_is_fine(tmp_path):
    assert ms._migrate_recordings_to_month_dirs(tmp_path / "nope") == (0, [])
    assert ms._recording_dirs(tmp_path / "nope") == []


def test_scan_covers_month_folders_and_flat_root(root):
    touch(root / "202612" / "20261214_150300.A.wav")
    touch(root / "202611" / "20261101_100000.B.polish.txt")     # audio deleted
    touch(root / "20261001_080000.C.wav")                        # legacy flat
    touch(root / "misc" / "20261201_000000.D.wav")               # not a month folder
    got = {m["stem"]: m for m in ms._scan_meeting_artifacts(root)}
    assert set(got) == {"20261214_150300.A", "20261101_100000.B", "20261001_080000.C"}
    # an audio-deleted meeting's canonical wav points into ITS folder
    assert got["20261101_100000.B"]["wav_path"] == root / "202611" / "20261101_100000.B.wav"
    assert got["20261101_100000.B"]["audio_exists"] is False


def test_rename_and_delete_stay_in_month_folder(root):
    wav = touch(root / "202612" / "20261214_150300.wav")
    touch(root / "202612" / "20261214_150300.polish.txt")
    new = ms._rename_meeting_files(wav, "周会")
    assert new == root / "202612" / "20261214_150300.周会.wav" and new.exists()
    assert (root / "202612" / "20261214_150300.周会.polish.txt").exists()
    deleted, errors = ms._delete_meeting_files(new)
    assert (deleted, errors) == (2, []) and not any((root / "202612").iterdir())


def test_resolve_recording_path_follows_the_move(root):
    old = root / "20261203_103607.wav"
    touch(root / "202612" / "20261203_103607.wav")
    assert ms._resolve_recording_path(old) == root / "202612" / "20261203_103607.wav"
    other = root / "unrelated.wav"
    assert ms._resolve_recording_path(other) == other


def test_import_lands_in_current_month(root, tmp_path):
    src = touch(tmp_path / "客户访谈.wav", "RIFF")
    dst = ms._import_audio_to_recordings(src)
    assert dst.parent.parent == root and ms._MONTH_DIR_RE.match(dst.parent.name)
    assert dst.name.startswith(dst.parent.name) and dst.exists()


def test_history_sorted_by_recording_time_not_mtime(tmp_path):
    """A meeting whose files were rewritten recently must not jump above a
    newer recording: the list is ordered by the stem's timestamp."""
    import os
    old = tmp_path / "202610"; new = tmp_path / "202612"
    old.mkdir(); new.mkdir()
    (new / "20261214_150300.Sync.meeting.md").write_text("x")
    (new / "20261201_173000.Weekly.raw.txt").write_text("x")
    (old / "20261022_145500.Review.meeting.md").write_text("x")
    os.utime(new / "20261214_150300.Sync.meeting.md", (1_000, 1_000))
    os.utime(new / "20261201_173000.Weekly.raw.txt", (2_000, 2_000))
    # touched last: regenerated today
    os.utime(old / "20261022_145500.Review.meeting.md", (9_000, 9_000))
    stems = [m["stem"] for m in ms._scan_meeting_artifacts(tmp_path)]
    assert stems == ["20261214_150300.Sync", "20261201_173000.Weekly",
                     "20261022_145500.Review"]
