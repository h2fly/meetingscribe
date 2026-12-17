"""Polish concurrency and the background hotword update."""
import threading
from pathlib import Path

import meetingscribe as ms


def test_one_setting_decides_concurrency():
    assert ms._polish_workers({"polish_max_workers": 3}) == (3, "config")
    # the retired burst key no longer overrides the setting
    assert ms._polish_workers({"polish_max_workers": 3, "polish_burst_workers": 10}) == (3, "config")
    assert ms._polish_workers({"polish_max_workers": 0})[1] == "auto"


def test_default_is_eight_and_shipped_config_agrees():
    assert ms.DEFAULT_CONFIG["polish_max_workers"] == 8
    assert "polish_burst_workers" not in ms.DEFAULT_CONFIG
    assert ms.load_config()["polish_max_workers"] == 8
    assert ms._polish_workers({}) == (8, "config")


def test_transcribe_and_polish_uses_the_setting_with_and_without_speakers(monkeypatch):
    seen = {}
    import concurrent.futures as cf
    orig = cf.ThreadPoolExecutor

    class Spy(orig):
        def __init__(self, max_workers=None, *a, **k):
            seen.setdefault("workers", []).append(max_workers)
            super().__init__(max_workers, *a, **k)

    monkeypatch.setattr(cf, "ThreadPoolExecutor", Spy)
    monkeypatch.setattr(ms, "_llm_run", lambda *a, **k: "P")
    monkeypatch.setattr(ms, "_resolve_transcribe_provider", lambda p, c: "sensevoice")
    monkeypatch.setattr(ms, "transcribe", lambda *a, on_chunk_done=None, **k:
                        (on_chunk_done("块", 0), "[1.0s] x")[1])
    for spk in ("cam++", ""):
        seen.clear()
        cfg = {"polish_max_workers": 3, "polish_burst_workers": 6,
               "stt": {"funasr": {"spk_model": spk}}}
        ms.transcribe_and_polish(Path("x.wav"), "auto", "claude", cfg, "meeting")
        assert seen["workers"][0] == 4, (spk, seen)        # workers + 1 warm-up slot


def test_repolish_uses_the_setting(monkeypatch):
    seen = {}
    import concurrent.futures as cf
    orig = cf.ThreadPoolExecutor

    class Spy(orig):
        def __init__(self, max_workers=None, *a, **k):
            seen["workers"] = max_workers
            super().__init__(max_workers, *a, **k)

    monkeypatch.setattr(cf, "ThreadPoolExecutor", Spy)
    monkeypatch.setattr(ms, "_llm_run", lambda *a, **k: "P")
    cfg = {"polish_max_workers": 5, "polish_burst_workers": 10, "polish_chunk_size": 10}
    ms.polish_transcript("\n".join(f"[{i}.0s] 第{i}行内容比较长一些" for i in range(20)), "claude", cfg)
    assert seen["workers"] == 5


def test_hotword_update_runs_in_background(monkeypatch):
    gate, done = threading.Event(), []
    def slow(transcript, provider, cfg):
        gate.wait(5)
        return ["GKE"]
    monkeypatch.setattr(ms, "_auto_update_hotwords", slow)
    t = ms._auto_update_hotwords_async("text", "claude", {}, on_done=done.append)
    assert t.is_alive() and not t.daemon and done == []   # caller was not held up
    gate.set(); t.join(5)
    assert done == [["GKE"]]


def test_hotword_file_write_is_atomic(monkeypatch, tmp_path):
    f = tmp_path / "hotword.jsonc"
    monkeypatch.setattr(ms, "HOTWORD_FILE", f)
    ms._save_hotword_file("GKE BigQuery")
    assert "GKE BigQuery" in f.read_text(encoding="utf-8")
    assert not (tmp_path / "hotword.jsonc.tmp").exists()
