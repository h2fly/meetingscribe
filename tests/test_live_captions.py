"""
Tests for the live bilingual caption engine (LiveCaptionEngine + helpers).
Run: pytest tests/
"""

import collections
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import meetingscribe as ms


# ── helpers ───────────────────────────────────────────────────────────────────

class _EventSink:
    def __init__(self):
        self.events = []
        self._lock = threading.Lock()

    def __call__(self, ev):
        with self._lock:
            self.events.append(ev)

    def types(self):
        with self._lock:
            return [e["type"] for e in self.events]

    def wait_for(self, ev_type, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                for e in self.events:
                    if e["type"] == ev_type:
                        return e
            time.sleep(0.05)
        return None


class _FakeASR:
    """Finalizes one segment as soon as ≥0.1 s of audio has arrived."""

    def __init__(self, engine):
        self.engine = engine
        self.total = 0
        self.done = False

    def accept(self, samples):
        self.total += samples.size
        if not self.done and self.total >= 1600:
            self.done = True
            self.engine._emit_partial("部分文本")
            self.engine._finalize_segment("你好世界")

    def flush(self):
        pass


class _FakeMT:
    def translate(self, text):
        return "EN:" + text


# The fixtures speak Chinese, so they run a "zh" session (target "en");
# refine off so no FunASR model is touched.
def _zh_cfg():
    return {"live_captions": {"language": "zh", "refine": False}}


def _make_engine(sink):
    eng = ms.LiveCaptionEngine(_zh_cfg(), sink)
    eng._load_asr_backend = lambda: _FakeASR(eng)
    eng._load_mt_backend = lambda: _FakeMT()
    return eng


# ── _caption_resample ─────────────────────────────────────────────────────────

def test_resample_identity_same_rate():
    x = np.random.rand(1600).astype(np.float32)
    out = ms._caption_resample(x, 16000, 16000)
    assert out is x or np.array_equal(out, x)


def test_resample_48k_to_16k_length():
    x = np.zeros(4800, dtype=np.float32)
    out = ms._caption_resample(x, 48000, 16000)
    assert len(out) == 1600
    assert out.dtype == np.float32


def test_resample_empty():
    out = ms._caption_resample(np.zeros(0, dtype=np.float32), 48000, 16000)
    assert out.size == 0


# ── _caption_is_english ───────────────────────────────────────────────────────

def test_language_sniff_chinese():
    assert not ms._caption_is_english("我们讨论一下架构方案。")


def test_language_sniff_english():
    assert ms._caption_is_english("Let's talk about the routing layer design.")


def test_language_sniff_mixed_mostly_chinese():
    assert not ms._caption_is_english("我们用 GKE 跑 workload，没问题的。")


# ── _pick_model_file ──────────────────────────────────────────────────────────

def test_pick_model_file_prefers_int8(tmp_path):
    (tmp_path / "encoder-epoch-99-avg-1.onnx").write_bytes(b"x")
    (tmp_path / "encoder-epoch-99-avg-1.int8.onnx").write_bytes(b"x")
    assert ms._pick_model_file(tmp_path, "encoder").endswith("int8.onnx")


def test_pick_model_file_fallback_fp32(tmp_path):
    (tmp_path / "decoder-epoch-99-avg-1.onnx").write_bytes(b"x")
    assert ms._pick_model_file(tmp_path, "decoder").endswith(".onnx")


def test_pick_model_file_missing(tmp_path):
    with pytest.raises(RuntimeError):
        ms._pick_model_file(tmp_path, "joiner")


# ── _ensure_sherpa_model ──────────────────────────────────────────────────────

def test_ensure_sherpa_model_skips_when_present(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path)
    name = ms._SHERPA_ZIPFORMER_URL.rsplit("/", 1)[-1].replace(".tar.bz2", "")
    target = tmp_path / "models" / name
    target.mkdir(parents=True)
    (target / "tokens.txt").write_text("a 1\n")
    # No network mock needed: presence of tokens.txt short-circuits download.
    assert ms._ensure_sherpa_model() == target


# ── caption language → streaming model ───────────────────────────────────────

class TestCaptionLanguage:
    def test_default_is_english(self):
        assert ms._caption_language({}) == "en"

    def test_junk_falls_back_to_english(self):
        assert ms._caption_language({"language": "klingon"}) == "en"

    def test_other_languages_are_accepted(self):
        assert ms._caption_language({"language": "FR"}) == "fr"
        assert ms._caption_language({"language": "ja"}) == "ja"
        assert ms._CAPTION_LANGUAGES[:2] == ("en", "zh")

    def test_default_routing(self):
        """English keeps Nemotron EN 560 ms (1.4 % vs 3.5's 2.3 % WER on the
        same clip), Chinese the paraformer, anything else Nemotron 3.5."""
        assert ms._caption_asr_model_url({"language": "en"}) == ms._SHERPA_NEMOTRON_URLS[560]
        assert ms._caption_asr_model_url({"language": "zh"}) == ms._SHERPA_ZH_URLS["paraformer"]
        for lang in ("ja", "fr", "de", "ko"):
            assert ms._caption_asr_model_url(
                {"language": lang}) == ms._SHERPA_NEMOTRON35_URLS[320]
        assert ms.DEFAULT_CONFIG["live_captions"]["asr_models"] == \
            ms._CAPTION_ASR_MODEL_DEFAULTS

    def test_every_model_is_routable(self):
        for name, url in ms._CAPTION_ASR_MODELS.items():
            assert ms._caption_asr_model_url(
                {"language": "en", "asr_models": {"en": name}}) == url
        assert ms._CAPTION_ASR_MODELS["zipformer-2023"] == ms._SHERPA_ZIPFORMER_URL
        assert ms._CAPTION_ASR_MODELS["nemotron-3.5-320ms"] == ms._SHERPA_NEMOTRON35_URLS[320]

    def test_language_key_beats_other(self):
        lc = {"language": "ja",
              "asr_models": {"other": "nemotron-3.5-320ms", "ja": "nemotron-3.5-560ms"}}
        assert ms._caption_asr_model_name(lc) == "nemotron-3.5-560ms"
        lc["language"] = "fr"
        assert ms._caption_asr_model_name(lc) == "nemotron-3.5-320ms"

    def test_other_never_applies_to_en_or_zh(self):
        lc = {"asr_models": {"other": "nemotron-3.5-560ms"}}
        assert ms._caption_asr_model_name(dict(lc, language="en")) == "nemotron-en-560ms"
        assert ms._caption_asr_model_name(dict(lc, language="zh")) == "paraformer"

    def test_unknown_model_falls_back_to_the_language_default(self):
        assert ms._caption_asr_model_name(
            {"language": "zh", "asr_models": {"zh": "whisper"}}) == "paraformer"
        assert ms._caption_asr_model_name(
            {"language": "ja", "asr_models": {"other": "whisper"}}) == "nemotron-3.5-320ms"
        assert ms._caption_asr_model_name(
            {"language": "en", "asr_models": "junk"}) == "nemotron-en-560ms"

    def test_explicit_model_dir_wins_over_language(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ms, "_ensure_sherpa_model",
                            lambda url: pytest.fail("must not download"))
        got = ms._caption_asr_model_dir(
            {"language": "en", "asr_model_dir": str(tmp_path)})
        assert got == tmp_path

    def test_defaults_ship_in_config(self):
        lc = ms.DEFAULT_CONFIG["live_captions"]
        assert lc["language"] in ms._CAPTION_LANGUAGES
        assert all(v in ms._CAPTION_ASR_MODELS for v in lc["asr_models"].values())

    def test_switching_language_loads_the_other_recognizer(self, monkeypatch):
        """The model is in the ASR cache key: a session after a language
        switch must not reuse the previous language's recognizer."""
        built = []

        class _Fake:
            def __init__(self, lc, *a, **k):
                built.append(lc.get("language"))

            def reset_session(self, *a):
                pass

        monkeypatch.setattr(ms, "_SherpaCaptionASR", _Fake)
        monkeypatch.setattr(ms, "_caption_backend_cache", {})
        for lang in ("en", "zh", "en"):
            eng = ms.LiveCaptionEngine(
                {"live_captions": {"language": lang}}, lambda ev: None)
            eng._load_asr_backend()
        assert built == ["en", "zh"]


# ── LiveCaptionEngine ─────────────────────────────────────────────────────────

def test_engine_full_event_flow():
    sink = _EventSink()
    eng = _make_engine(sink)
    eng.start()
    try:
        assert sink.wait_for("status") is not None
        # 0.2 s of 16 kHz audio → crosses the fake backend's 1600-sample gate
        eng.feed("mic", np.full(3200, 0.1, dtype=np.float32), 16000)
        final = sink.wait_for("final")
        assert final and final["text"] == "你好世界"
        trans = sink.wait_for("translation")
        assert trans and trans["text"] == "EN:你好世界"
        assert trans["id"] == final["id"]
    finally:
        eng.stop()
    types = sink.types()
    assert "partial" in types
    assert {"state": "loading"} == {
        "state": next(e["state"] for e in sink.events if e["type"] == "status")}
    assert sink.events[-1] == {"type": "status", "state": "stopped"}


def test_engine_asr_load_failure_emits_error():
    sink = _EventSink()
    eng = ms.LiveCaptionEngine({}, sink)

    def boom():
        raise RuntimeError("no backend installed")

    eng._load_asr_backend = boom
    eng._load_mt_backend = lambda: _FakeMT()
    eng.start()
    err = sink.wait_for("error")
    eng.stop()
    assert err and "no backend installed" in err["message"]
    assert eng._running is False


def test_feed_ignored_when_not_running():
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    eng.feed("mic", np.zeros(1600, dtype=np.float32), 16000)
    assert not eng._buffers


def test_feed_backlog_cap():
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    eng._running = True
    one_sec = np.zeros(16000, dtype=np.float32)
    for _ in range(40):  # 40 s pushed; cap is 30 s
        eng.feed("mic", one_sec, 16000)
    total = sum(len(c) / sr for c, sr in eng._buffers["mic"])
    assert total <= ms._CAPTION_RING_SECONDS + 1.0


def test_drain_mixed_sums_and_resamples():
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    eng._running = True
    eng.feed("system", np.full(4800, 0.25, dtype=np.float32), 48000)  # 0.1 s
    eng.feed("mic", np.full(1600, 0.25, dtype=np.float32), 16000)     # 0.1 s
    mixed = eng._drain_mixed()
    assert len(mixed) == 1600
    assert np.allclose(mixed[100:1500], 0.5, atol=1e-3)
    # buffers were drained
    assert eng._drain_mixed().size == 0


def test_stereo_feed_downmixes_all_channels():
    """Channel 0 alone silently discarded content: replaying a role-separated
    stereo recording through BlackHole put every word on channel 1, so the
    digital copy read as silence and only the microphone's acoustic
    re-recording reached the captions."""
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    eng._running = True
    left_only = np.column_stack([
        np.full(1600, 0.3, dtype=np.float32),
        np.zeros(1600, dtype=np.float32),
    ])
    eng.feed("mic", left_only, 16000)
    assert np.allclose(eng._drain_mixed(), 0.15, atol=1e-6)


def test_stereo_feed_hears_right_channel_only_content():
    """The case that broke playback testing: content exclusively on ch1."""
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    eng._running = True
    right_only = np.column_stack([
        np.zeros(1600, dtype=np.float32),
        np.full(1600, 0.4, dtype=np.float32),
    ])
    eng.feed("system", right_only, 16000)
    mixed = eng._drain_mixed()
    assert np.allclose(mixed, 0.2, atol=1e-6)   # was 0.0 before the fix


def test_mono_feed_unchanged():
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    eng._running = True
    eng.feed("mic", np.full(1600, 0.3, dtype=np.float32), 16000)
    assert np.allclose(eng._drain_mixed(), 0.3, atol=1e-6)


def test_engine_refine_flow():
    sink = _EventSink()
    eng = ms.LiveCaptionEngine({"live_captions": {"language": "zh"}}, sink)

    class _AudioASR(_FakeASR):
        def accept(self, samples):
            self.total += samples.size
            if not self.done and self.total >= 1600:
                self.done = True
                self.engine._finalize_segment(
                    "原始文本", np.zeros(16000, dtype=np.float32))

    class _FakeRefine:
        def generate(self, input, batch_size_s):
            return [{"text": "校验后文本"}]

    eng._load_asr_backend = lambda: _AudioASR(eng)
    eng._load_mt_backend = lambda: _FakeMT()
    eng._load_refine_backend = lambda lang="zh": _FakeRefine()
    assert eng._refine_enabled
    eng.start()
    try:
        eng.feed("mic", np.full(3200, 0.1, dtype=np.float32), 16000)
        refined = sink.wait_for("refined")
        assert refined and refined["text"] == "校验后文本"
        deadline = time.time() + 5
        got = None
        while time.time() < deadline and got is None:
            got = next((e for e in list(sink.events)
                        if e["type"] == "translation"
                        and e["text"] == "EN:校验后文本"), None)
            time.sleep(0.05)
        assert got and got["id"] == refined["id"]
    finally:
        eng.stop()


def test_engine_partial_translation():
    sink = _EventSink()
    eng = _make_engine(sink)  # accurate-mode fakes; refine disabled
    eng.start()
    try:
        eng._emit_partial("这是一个足够长的进行中句子")
        pt = sink.wait_for("partial_translation")
        assert pt and pt["text"] == "EN:这是一个足够长的进行中句子"
    finally:
        eng.stop()


def test_short_partial_not_translated():
    sink = _EventSink()
    eng = _make_engine(sink)
    eng.start()
    try:
        eng._emit_partial("短句")  # below the 6-char gate
        assert sink.wait_for("partial_translation", timeout=1.0) is None
    finally:
        eng.stop()


def test_tidy_zh_collapses_stutter_ngrams():
    assert ms._caption_tidy_zh("所以就像所以就像刚刚温森也提到") == "所以就像刚刚温森也提到"
    assert ms._caption_tidy_zh("但是但是每一个月") == "但是每一个月"
    assert ms._caption_tidy_zh("有的话有的话我们可以") == "有的话我们可以"


def test_tidy_zh_collapses_triple_chars():
    assert ms._caption_tidy_zh("是不是都都都") == "是不是都"


def test_tidy_zh_keeps_legit_reduplication():
    assert ms._caption_tidy_zh("谢谢大家") == "谢谢大家"
    assert ms._caption_tidy_zh("刚刚好") == "刚刚好"


def test_tidy_zh_drops_fillers():
    assert ms._caption_tidy_zh("主要还是嗯涉及到一些。") == "主要还是涉及到一些。"
    assert ms._caption_tidy_zh("是讲的是说我们哎呀哎。") == "是讲的是说我们。"
    assert ms._caption_tidy_zh("呃这个方案呃我觉得可行") == "这个方案我觉得可行"


def test_tidy_zh_keeps_sentence_particles():
    assert ms._caption_tidy_zh("它运行的时候呢") == "它运行的时候呢"
    assert ms._caption_tidy_zh("这样可以吧") == "这样可以吧"


def test_tidy_zh_cleans_orphan_punctuation():
    assert ms._caption_tidy_zh("嗯，标记也标记一下") == "标记也标记一下"


def test_tidy_zh_leaves_english_alone():
    s = "This is is a very very long English sentence."
    assert ms._caption_tidy_zh(s) == s


def test_final_text_is_tidied():
    sink = _EventSink()
    eng = _make_engine(sink)
    eng._finalize_segment("但是但是每一个月")
    ev = sink.wait_for("final", timeout=1.0)
    assert ev and ev["text"] == "但是每一个月"


def test_partial_throttle():
    events = []
    eng = ms.LiveCaptionEngine({"live_captions": {"partial_interval_ms": 60000}}, lambda ev: events.append(ev))
    eng._emit_partial("第一次出字内容")
    eng._emit_partial("第一次出字内容第二次追加")
    partials = [e for e in events if e["type"] == "partial"]
    assert len(partials) == 1  # second update throttled…
    assert eng._partial_pending == "第一次出字内容第二次追加"  # …but MT sees it


def test_throttled_partial_is_flushed_once_gap_passes():
    # The last words before a pause used to stay hidden until the endpoint:
    # nothing re-sent a partial the throttle had held back.
    events = []
    eng = ms.LiveCaptionEngine({"live_captions": {"partial_interval_ms": 200}},
                               lambda ev: events.append(ev))
    eng._emit_partial("第一次出字内容")
    eng._emit_partial("第一次出字内容第二次追加")
    eng._flush_partial()                     # still inside the gap: nothing
    assert [e["text"] for e in events if e["type"] == "partial"] == ["第一次出字内容"]
    eng._last_partial_emit -= 1.0            # gap over
    eng._flush_partial()
    eng._flush_partial()                     # no duplicate on the next tick
    assert [e["text"] for e in events if e["type"] == "partial"] == [
        "第一次出字内容", "第一次出字内容第二次追加"]


def test_flush_partial_silent_after_finalize():
    events = []
    eng = ms.LiveCaptionEngine({"live_captions": {"partial_interval_ms": 0,
                                                  "refine": False}},
                               lambda ev: events.append(ev))
    eng._emit_partial("进行中的一句话")
    eng._finalize_segment("进行中的一句话。")
    n = len(events)
    eng._flush_partial()
    assert len(events) == n


def test_translation_coalescing():
    sink = _EventSink()
    eng = _make_engine(sink)
    # Queue two texts under the same id BEFORE the worker starts: the
    # worker must translate only the latest and skip the stale duplicate.
    eng._queue_translation(1, "文本甲")
    eng._queue_translation(1, "文本乙")
    eng.start()
    try:
        trans = sink.wait_for("translation")
        assert trans and trans["text"] == "EN:文本乙"
        time.sleep(0.6)  # give the worker a chance to (wrongly) emit again
        all_trans = [e for e in sink.events if e["type"] == "translation"]
        assert len(all_trans) == 1
    finally:
        eng.stop()


def test_refine_passes_hotword():
    sink = _EventSink()
    # The refine pass runs the SAME FunASR model as offline transcription, so
    # the same filter applies: "sandbox" is English and dropped, "API网关"
    # contains CJK and survives.
    eng = ms.LiveCaptionEngine({"stt": {"funasr": {"hotword": "sandbox API网关"}},
                                 "live_captions": {"language": "zh"}}, sink)

    class _AudioASR(_FakeASR):
        def accept(self, samples):
            self.total += samples.size
            if not self.done and self.total >= 1600:
                self.done = True
                self.engine._finalize_segment(
                    "原始文本", np.zeros(16000, dtype=np.float32))

    class _KwRefine:
        kwargs = None
        def generate(self, **kw):
            _KwRefine.kwargs = kw
            return [{"text": "校验后文本"}]

    eng._load_asr_backend = lambda: _AudioASR(eng)
    eng._load_mt_backend = lambda: _FakeMT()
    eng._load_refine_backend = lambda lang="zh": _KwRefine()
    eng.start()
    try:
        eng.feed("mic", np.full(3200, 0.1, dtype=np.float32), 16000)
        assert sink.wait_for("refined") is not None
    finally:
        eng.stop()
    # Filtered, not raw: the refine pass shares the FunASR model with offline
    # transcription, where English biasing is measurably inert.
    assert _KwRefine.kwargs["hotword"] == "API网关"


def test_refine_enabled_by_default_for_chinese():
    assert ms.LiveCaptionEngine({"live_captions": {"language": "zh"}}, lambda ev: None)._refine_enabled is True


def test_english_refine_only_with_sensevoice():
    """English refines with SenseVoice (the default engine). The funasr engine
    is paraformer-zh: in an English meeting the per-line sniff missed a short
    line and it rewrote it as 「需要。」, so it stays off for English."""
    assert ms.LiveCaptionEngine({}, lambda ev: None)._refine_enabled is True
    assert ms.LiveCaptionEngine(
        {"live_captions": {"language": "en", "refine_engine": "funasr"}},
        lambda ev: None)._refine_enabled is False
    assert ms.LiveCaptionEngine(
        {"live_captions": {"language": "en", "refine": False}},
        lambda ev: None)._refine_enabled is False


def test_refine_config_off():
    eng = ms.LiveCaptionEngine(
        {"live_captions": {"refine": False}}, lambda ev: None)
    assert eng._refine_enabled is False


# ── MultiStreamRecorder audio tap ─────────────────────────────────────────────

def test_recorder_tap_receives_role_and_frames():
    rec = ms.MultiStreamRecorder(["DevA"], 16000, role_labels=["system"])
    rec.recording = True
    rec._frames["DevA"] = []
    calls = []
    rec.on_audio_chunk = lambda role, data, sr: calls.append((role, data, sr))
    cb = rec._make_cb("DevA")
    block = np.ones((160, 1), dtype=np.float32)
    cb(block, 160, None, None)
    assert len(rec._frames["DevA"]) == 1
    assert calls and calls[0][0] == "system" and calls[0][2] == 16000
    assert np.array_equal(calls[0][1], block)


def test_recorder_tap_exception_never_breaks_capture():
    rec = ms.MultiStreamRecorder(["DevA"], 16000, role_labels=["mic"])
    rec.recording = True
    rec._frames["DevA"] = []

    def bad_hook(role, data, sr):
        raise RuntimeError("boom")

    rec.on_audio_chunk = bad_hook
    cb = rec._make_cb("DevA")
    cb(np.ones((160, 1), dtype=np.float32), 160, None, None)
    assert len(rec._frames["DevA"]) == 1  # capture unaffected


def test_recorder_no_tap_by_default():
    rec = ms.MultiStreamRecorder(["DevA"], 16000)
    assert rec.on_audio_chunk is None


# ── config plumbing ───────────────────────────────────────────────────────────

def test_default_config_has_live_captions_block():
    lc = ms.DEFAULT_CONFIG["live_captions"]
    # One recognition path: the former mode/fast/accurate nesting is gone.
    assert "mode" not in lc and "fast" not in lc and "accurate" not in lc
    assert {"asr_model_dir", "mt_zh_en", "mt_en_zh", "refine"} <= set(lc)


def test_config_jsonc_live_captions_parses():
    raw = (Path(__file__).parent.parent / "config.jsonc").read_text(encoding="utf-8")
    import json
    parsed = json.loads(ms._strip_jsonc_comments(raw))
    lc = parsed.get("live_captions")
    assert lc is not None
    assert "mode" not in lc


# ── display-layer paragraph merging (④) ──────────────────────────────────────

def test_join_caption_texts_cjk_bare_latin_spaced():
    assert ms._join_caption_texts(["你好", "世界"]) == "你好世界"
    assert ms._join_caption_texts(["hello", "world"]) == "hello world"
    assert ms._join_caption_texts(["切到GKE", "然后看"]) == "切到GKE 然后看"
    assert ms._join_caption_texts(["", "  ", "你好"]) == "你好"


def test_group_holds_line_whose_speaker_is_pending():
    """Live: each new line of a monologue opened a paragraph (speaker still
    None) and merged back when the voice print landed ~0.4 s later."""
    rows = [{"src": "First line.", "t": 0.0, "speaker": 1},
            {"src": "second line", "t": 5.0, "speaker": None,
             "speaker_pending": True}]
    assert [len(g) for g in ms._group_caption_rows(rows)] == [2]
    # Voice print lands as a different speaker: now it splits.
    rows[1].update(speaker=2, speaker_pending=False)
    assert [len(g) for g in ms._group_caption_rows(rows)] == [1, 1]
    # No voice print coming (line under min_secs): no evidence of a new
    # speaker, so it stays in the paragraph.
    rows[1].update(speaker=None, speaker_pending=False)
    assert [len(g) for g in ms._group_caption_rows(rows)] == [2]


def test_final_event_says_whether_speaker_follows():
    events = []
    eng = ms.LiveCaptionEngine({"live_captions": {"refine": False}},
                               events.append)
    eng._finalize_segment("Thank you everyone for joining this call",
                          np.zeros(24000, dtype=np.float32))
    eng._finalize_segment("Short one here", np.zeros(800, dtype=np.float32))
    finals = [e for e in events if e["type"] == "final"]
    assert [f["speaker_pending"] for f in finals] == [True, False]
    assert eng._spk_queue.qsize() == 1


def test_group_caption_rows_merges_close_rows():
    rows = [
        {"src": "第一句", "t": 100.0},
        {"src": "第二句", "t": 101.0},   # 1s gap → merge
        {"src": "第三句", "t": 110.0},   # 9s gap → new group
    ]
    groups = ms._group_caption_rows(rows, gap_secs=2.5)
    assert [len(g) for g in groups] == [2, 1]


def _para_texts(rows, **kw):
    return [ms._join_caption_texts([p["src"] for p in ps])
            for _why, ps in ms._caption_paragraphs(rows, **kw)]


def test_paragraphs_respect_max_chars():
    rows = [{"src": "长" * 79 + "。", "t": 100.0 + i * 0.5} for i in range(3)]
    paras = ms._caption_paragraphs(rows, gap_secs=2.5, max_chars=120)
    # the first paragraph reaches 160 chars after two lines → third anew
    assert [len(ps) for _w, ps in paras] == [2, 1]


def test_group_caption_rows_without_punctuation_closes_at_twice_max_chars():
    rows = [{"src": "长" * 80, "t": 100.0 + i * 0.5} for i in range(4)]
    groups = ms._group_caption_rows(rows, gap_secs=2.5, max_chars=120)
    assert [len(g) for g in groups] == [3, 1]


_S = ["The first sentence is here.", "The second one follows it.",
      "A third sentence comes next.", "Then there is a fourth one.",
      "And this makes it the fifth.", "The sixth sentence is long.",
      "Seventh and final sentence."]


def test_paragraph_breaks_inside_a_line_after_max_sentences():
    """Live 2026-12-13 11:19: every line was a 20 s cap cut ending mid-
    sentence, so a break that waited for a line END never came. The break
    now lands right after the sentence that completes the count — inside
    the line — and the rest of that line opens the next paragraph."""
    rows = [{"src": " ".join(_S[:3]), "t": 100.0},
            {"src": " ".join(_S[3:6]) + " intent on preserving the", "t": 101.0},
            {"src": "existing order. " + _S[6], "t": 102.0}]
    paras = _para_texts(rows, gap_secs=30, max_chars=10000, max_sentences=5)
    assert paras == [" ".join(_S[:5]),
                     _S[5] + " intent on preserving the existing order. " + _S[6]]


def test_a_sentence_still_being_spoken_never_counts():
    # Four sentences on screen and the fifth half-said: no break yet.
    rows = [{"src": " ".join(_S[:4]) + " and the fifth is still", "t": 100.0}]
    assert len(_para_texts(rows, max_chars=10000, max_sentences=5)) == 1


def test_paragraph_split_carries_the_per_sentence_translation():
    row = {"src": " ".join(_S[:3]), "t": 100.0, "dst": "一。二。三。",
           "dst_units": [[_S[0], "一。"], [_S[1], "二。"], [_S[2], "三。"]]}
    paras = ms._caption_paragraphs([row], max_chars=10000, max_sentences=2)
    assert [[p["dst"] for p in ps] for _w, ps in paras] == [["一。", "二。"], ["三。"]]
    # Units that no longer match the line (refined since): whole
    # translation on the first piece, nothing lost.
    row["src"] = row["src"].replace("first", "1st")
    paras = ms._caption_paragraphs([row], max_chars=10000, max_sentences=2)
    assert [p["dst"] for _w, ps in paras for p in ps] == ["一。二。三。", None, None]


def test_group_caption_rows_sentence_count_ignores_decimals():
    assert ms._caption_sentence_count("预算是 44.5 万。还有 3.2%。") == 2
    assert ms._caption_ends_sentence("说完了。”")
    assert not ms._caption_ends_sentence("preserving the")


def test_zero_sentences_disables_sentence_limit():
    rows = [{"src": "A. B. C.", "t": 100.0 + i} for i in range(5)]
    assert len(_para_texts(rows, gap_secs=30, max_chars=10000,
                           max_sentences=0)) == 1


def test_group_caption_rows_gap_zero_disables_merging():
    rows = [{"src": "a", "t": 100.0}, {"src": "b", "t": 100.1}]
    assert [len(g) for g in ms._group_caption_rows(rows, gap_secs=0)] == [1, 1]


# ── Speaker-change is the primary paragraph break (Google-Meet shape) ────────

def _row(i, speaker, src="句子", t=None):
    return {"src": src, "t": 100.0 + (i * 3.0 if t is None else t),
            "speaker": speaker, "side": "mic", "role": "mic"}


def test_one_speaker_flows_as_a_single_paragraph():
    """The whole point: a person talking continuously is ONE block, however
    many recognised lines that took. At the old 2.5 s default this produced
    five separate paragraphs — measured on two real sessions, only 35-55% of
    adjacent lines merged, which is the choppiness this fixes."""
    rows = [_row(i, 1) for i in range(5)]        # 3 s apart, same speaker
    assert [len(g) for g in ms._group_caption_rows(rows)] == [5]


def test_speaker_change_starts_a_new_paragraph():
    rows = [_row(0, 1), _row(1, 1), _row(2, 2), _row(3, 2)]
    assert [len(g) for g in ms._group_caption_rows(rows)] == [2, 2]


def test_old_default_would_have_split_the_same_input():
    # Pins the regression this change fixes, so nobody "tidies" the default
    # back to 2.5 s without seeing what it costs.
    rows = [_row(i, 1) for i in range(5)]
    assert len(ms._group_caption_rows(rows, gap_secs=2.5)) == 5
    assert len(ms._group_caption_rows(rows)) == 1


def test_long_silence_still_breaks():
    """30 s is a safety valve, not a disabled rule — a genuine long pause
    from the same speaker is a new thought."""
    rows = [_row(0, 1), _row(1, 1, t=45.0)]
    assert [len(g) for g in ms._group_caption_rows(rows)] == [1, 1]


def test_monologue_is_bounded_by_max_chars():
    """Without a cap a 20-minute monologue becomes one unbounded paragraph,
    and every appended line then re-renders an ever-growing block."""
    rows = [_row(i, 1, src="字" * 299 + "。") for i in range(4)]
    paras = _para_texts(rows, max_chars=800)
    assert len(paras) > 1 and all(len(p) <= 800 + 300 for p in paras)
    # No punctuation at all: still bounded, at twice the cap.
    rows = [_row(i, 1, src="字" * 300) for i in range(8)]
    groups = ms._group_caption_rows(rows, max_chars=800)
    assert len(groups) > 1
    assert all(sum(len(r["src"]) for r in g) <= 1600 + 300 for g in groups)


def test_never_merges_across_roles_even_with_the_loose_gap():
    # Attributing one side's words to the other is the one unacceptable
    # outcome, so the loosened gap must not weaken it.
    rows = [{"src": "a", "t": 100.0, "speaker": None, "side": None, "role": "mic"},
            {"src": "b", "t": 100.5, "speaker": None, "side": None, "role": "system"}]
    assert [len(g) for g in ms._group_caption_rows(rows)] == [1, 1]


def test_defaults_match_the_shipped_config():
    lc = ms.DEFAULT_CONFIG["live_captions"]
    assert lc["merge_gap_ms"] == 30000
    assert lc["merge_max_chars"] == 1600
    assert lc["paragraph_max_sentences"] == 8


# ── MT worker translate path ─────────────────────────────────────────────────

def test_mt_worker_plain_translate_backend_still_works():
    sink = _EventSink()
    eng = _make_engine(sink)
    eng.start()
    try:
        eng.feed("mic", np.random.rand(4800).astype(np.float32) * 0.5, 16000)
        tr = sink.wait_for("translation")
        assert tr and tr["text"] == "EN:你好世界"
        assert "refined" not in sink.types()
    finally:
        eng.stop()


# ── refine backlog + instrumentation ─────────────────────────────────────────

def test_refine_backlog_cap_skips_excess_segments(monkeypatch):
    """A re-decode costs ~1.2 s; when speech outruns it the queue must stop
    growing, otherwise corrections land after the line scrolled away."""
    logged: list = []
    monkeypatch.setattr(ms, "_log", lambda cat, msg: logged.append((cat, msg)))
    eng = ms.LiveCaptionEngine({"live_captions": {"refine_max_backlog": 2, "language": "zh"}}, lambda ev: None)
    assert eng._refine_enabled and eng._refine_max_backlog == 2
    audio = np.zeros(16000, dtype=np.float32)
    for i in range(5):
        eng._finalize_segment(f"第{i}句话", audio)
    # queue holds the cap, the rest are dropped and accounted for
    assert eng._refine_queue.qsize() == 2
    assert eng._refine_dropped == 3
    assert sum("refine skipped" in msg for _, msg in logged) == 3


def test_refine_backlog_default_from_config():
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    assert eng._refine_max_backlog == 3


def test_refine_queue_carries_pre_refine_text():
    eng = ms.LiveCaptionEngine({"live_captions": {"language": "zh"}}, lambda ev: None)
    eng._finalize_segment("原始文本", np.zeros(16000, dtype=np.float32))
    sid, audio, before, lang = eng._refine_queue.get_nowait()
    assert (sid, before, lang) == (1, "原始文本", "zh") and audio.size == 16000


def test_refine_logs_duration_and_whether_text_changed(monkeypatch):
    logged: list = []
    monkeypatch.setattr(ms, "_log", lambda cat, msg: logged.append((cat, msg)))
    sink = _EventSink()
    eng = ms.LiveCaptionEngine({"live_captions": {"language": "zh"}}, sink)

    class _AudioASR(_FakeASR):
        def accept(self, samples):
            self.total += samples.size
            if not self.done and self.total >= 1600:
                self.done = True
                self.engine._finalize_segment(
                    "原始文本", np.zeros(16000, dtype=np.float32))

    class _FakeRefine:
        def generate(self, input, batch_size_s):
            return [{"text": "校验后文本"}]

    eng._load_asr_backend = lambda: _AudioASR(eng)
    eng._load_mt_backend = lambda: _FakeMT()
    eng._load_refine_backend = lambda lang="zh": _FakeRefine()
    eng.start()
    try:
        eng.feed("mic", np.full(3200, 0.1, dtype=np.float32), 16000)
        assert sink.wait_for("refined")
    finally:
        eng.stop()
    line = next((msg for cat, msg in logged
                 if cat == "CAPTION" and msg.startswith("refine seg=")), None)
    assert line and "took=" in line and "changed=True" in line


def test_mt_latency_logged(monkeypatch):
    logged: list = []
    monkeypatch.setattr(ms, "_log", lambda cat, msg: logged.append((cat, msg)))
    sink = _EventSink()
    eng = _make_engine(sink)
    eng.start()
    try:
        eng.feed("mic", np.random.rand(4800).astype(np.float32) * 0.5, 16000)
        assert sink.wait_for("translation")
    finally:
        eng.stop()
    line = next((msg for cat, msg in logged
                 if cat == "CAPTION" and msg.startswith("mt seg=")), None)
    assert line and "took=" in line


def test_partial_gate_uses_partial_cost_not_fix_cost():
    """The grammar-constrained fix call runs ~1.8 s; if the partial gate read
    that shared timer it would switch partial translation off for the rest of
    the session. It must read the partial path's own cost.

    No audio is fed on purpose: `_finalize_segment` clears `_partial_pending`,
    which would race with the assignment below.
    """
    sink = _EventSink()
    eng = _make_engine(sink)
    eng._mt_last_secs = 5.0       # poisoned by a slow finalized-line call
    eng._mt_partial_secs = 0.1    # the partial path itself is cheap
    eng.start()
    try:
        with eng._partial_lock:
            eng._partial_pending = "这是一句进行中的字幕"
        assert sink.wait_for("partial_translation", timeout=5.0)
    finally:
        eng.stop()


def test_partials_paused_during_cooldown():
    sink = _EventSink()
    eng = _make_engine(sink)
    eng._mt_partial_resume_at = time.time() + 60   # just had a slow partial
    eng.start()
    try:
        with eng._partial_lock:
            eng._partial_pending = "这是一句进行中的字幕"
        time.sleep(1.0)
        assert "partial_translation" not in sink.types()
    finally:
        eng.stop()


def test_one_slow_partial_does_not_disable_partials_for_good():
    """Regression: the gate used to read the last partial's cost, which only
    a partial translation could refresh — so one call over 0.8 s switched
    partial translation off for the rest of the session."""
    sink = _EventSink()
    eng = _make_engine(sink)
    eng._mt_partial_secs = 2.0           # the last partial was slow…
    eng._mt_partial_resume_at = 0.0      # …but its cooldown has passed
    eng.start()
    try:
        with eng._partial_lock:
            eng._partial_pending = "这是一句进行中的字幕"
        assert sink.wait_for("partial_translation", timeout=5.0)
    finally:
        eng.stop()


def test_mt_partial_cooldown():
    assert ms._mt_partial_cooldown(0.3) == 0.0
    assert ms._mt_partial_cooldown(0.8) == 0.0
    assert ms._mt_partial_cooldown(1.5) == pytest.approx(3.0)


class TestMtPartialDue:
    """Partial translation throttle: 90 % of HY-MT's work went into previews."""

    def test_first_partial_is_due(self):
        assert ms._mt_partial_due("we decided that", "", 0.0, 2.5, 40)

    def test_small_growth_waits(self):
        last = "we decided that the queries on Jira"
        assert not ms._mt_partial_due(last + " are", last, 10.0, 2.5, 40)

    def test_enough_growth_but_too_soon_waits(self):
        last = "we decided that"
        text = last + " the queries on Jira are going to be owned by support"
        assert not ms._mt_partial_due(text, last, 1.0, 2.5, 40)
        assert ms._mt_partial_due(text, last, 3.0, 2.5, 40)

    def test_completed_sentence_is_due_immediately(self):
        last = "We decided that the queries on Jira are owned by support"
        assert ms._mt_partial_due(last + ". So", last, 0.1, 2.5, 40)

    def test_new_line_counts_in_full(self):
        last = "the previous line that already finalized and went away"
        text = "Okay so for the next item on the agenda we have"
        assert ms._mt_partial_due(text, last, 3.0, 2.5, 40)

    def test_cjk_counts_double(self):
        last = "我们决定"
        # 20 new characters weigh 40; 19 weigh 38.
        assert ms._mt_partial_due(last + "交给支持团队" * 3 + "负责", last, 3.0, 2.5, 40)
        assert not ms._mt_partial_due(last + "交给支持团队" * 3 + "负", last, 3.0, 2.5, 40)


def test_partial_mt_off_translates_only_finals():
    sink = _EventSink()
    eng = _make_engine(sink)
    eng._lc["partial_mt"] = False
    eng.start()
    try:
        with eng._partial_lock:
            eng._partial_pending = "这是一句进行中的字幕"
        time.sleep(1.0)
        assert "partial_translation" not in sink.types()
    finally:
        eng.stop()


# ── MT repetition loops (reported: 「雅 的 内容」×30 then "Ya"×100) ────────────

def test_collapse_mt_repeats_kills_cjk_loop():
    bad = "然后，好是" + "雅 的 内容 " * 12
    out = ms._collapse_mt_repeats(bad)
    assert out.count("雅 的 内容") == 1
    assert len(out) < 30


def test_collapse_mt_repeats_kills_latin_loop():
    assert ms._collapse_mt_repeats("Ya Ya Ya Ya Ya Ya Ya Ya") == "Ya"


def test_collapse_mt_repeats_kills_phrase_loop():
    out = ms._collapse_mt_repeats("the plan the plan the plan is done")
    assert out == "the plan is done"


def test_collapse_mt_repeats_keeps_legit_english_doubling():
    # "very very" is an intensifier, not a decoding loop: two occurrences
    # must survive (this is why char-level rules skip English).
    s = "It's a very very good plan."
    assert ms._collapse_mt_repeats(s) == s


def test_collapse_mt_repeats_keeps_legit_chinese_reduplication():
    assert ms._collapse_mt_repeats("谢谢，好好聊一下") == "谢谢，好好聊一下"


def test_collapse_mt_repeats_leaves_normal_text_alone():
    for s in ["我们把流量切到新集群上", "We switch traffic to the GKE cluster.", ""]:
        assert ms._collapse_mt_repeats(s) == s


def test_mt_backends_pass_repetition_guards(monkeypatch):
    """The real fix is decode-side: greedy decoding must be forbidden from
    repeating an n-gram at all."""
    seen = {}

    class _Tok:
        def __call__(self, *a, **k):
            return {}
        def decode(self, *a, **k):
            return "out"

    class _Mdl:
        def generate(self, **kwargs):
            seen.update(kwargs)
            return [[0]]
        def eval(self):
            return self

    mt = ms._MarianCaptionMT.__new__(ms._MarianCaptionMT)
    mt._ids = {"zh-en": "x", "en-zh": "y"}
    mt._models = {"zh-en": (_Tok(), _Mdl())}
    assert mt.translate("你好世界") == "out"
    assert seen["no_repeat_ngram_size"] == ms._MT_NO_REPEAT_NGRAM
    assert seen["repetition_penalty"] == ms._MT_REPETITION_PENALTY


def test_translation_events_are_collapsed():
    class _LoopMT:
        def translate(self, text):
            return "Ya Ya Ya Ya Ya Ya"

    sink = _EventSink()
    eng = ms.LiveCaptionEngine(_zh_cfg(), sink)
    eng._load_asr_backend = lambda: _FakeASR(eng)
    eng._load_mt_backend = lambda: _LoopMT()
    eng.start()
    try:
        eng.feed("mic", np.random.rand(4800).astype(np.float32) * 0.5, 16000)
        tr = sink.wait_for("translation")
        assert tr and tr["text"] == "Ya"
    finally:
        eng.stop()


# ── ALL-CAPS English from the fast streaming model ───────────────────────────

def test_fix_case_sentence_cases_shouted_english():
    assert ms._caption_fix_case("AND THEN OKAY WERE CON YEAH") == \
        "And then okay were con yeah"


def test_fix_case_restores_hotword_spelling():
    out = ms._caption_fix_case("THE CHATOPS FLOW ON GKE IS FINE",
                               ["ChatOps", "GKE", "gVisor"])
    assert out == "The ChatOps flow on GKE is fine"


def test_fix_case_capitalizes_standalone_i():
    assert ms._caption_fix_case("I THINK I'LL JOIN") == "I think I'll join"


def test_fix_case_starts_each_sentence():
    assert ms._caption_fix_case("WE GO NOW. THEY JOIN LATER") == \
        "We go now. They join later"


def test_fix_case_leaves_mixed_case_alone():
    for s in ["Maybe james, i think bella join as well.",
              "这个 GKE 集群没问题", "GKE", "", "OK"]:
        assert ms._caption_fix_case(s, ["GKE"]) == s


def test_fix_case_leaves_chinese_with_acronym_alone():
    s = "我们把流量切到 GKE 集群上"
    assert ms._caption_fix_case(s, ["GKE"]) == s


# ── live-caption speaker roles ───────────────────────────────────────────────

def _feed_role(eng, source, amplitude, n=8000):
    eng._running = True   # feed() drops chunks when the engine isn't running
    eng.feed(source, np.full(n, amplitude, dtype=np.float32), 16000)
    eng._drain_mixed()    # energy is tallied while draining, as in _asr_worker


def test_segment_attributed_to_louder_source():
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    _feed_role(eng, "mic", 0.3)
    _feed_role(eng, "system", 0.05)
    assert eng._take_segment_role() == "mic"


def test_role_switches_with_energy():
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    _feed_role(eng, "mic", 0.3)
    _feed_role(eng, "system", 0.3)   # both heard → labelling is meaningful
    eng._take_segment_role()
    _feed_role(eng, "system", 0.4)
    assert eng._take_segment_role() == "system"


def test_no_role_when_only_one_source_heard():
    """Labelling every line 「我」 in a solo recording tells the user nothing."""
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    for _ in range(3):
        _feed_role(eng, "mic", 0.3)
    assert eng._take_segment_role() is None


def test_role_disabled_by_config():
    eng = ms.LiveCaptionEngine(
        {"live_captions": {"speaker_labels": False}}, lambda ev: None)
    _feed_role(eng, "mic", 0.3)
    _feed_role(eng, "system", 0.3)
    assert eng._take_segment_role() is None


def test_role_tally_resets_between_segments():
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    _feed_role(eng, "mic", 0.3)
    _feed_role(eng, "system", 0.3)
    eng._take_segment_role()
    assert eng._role_energy == {}
    assert eng._take_segment_role() is None  # no energy since the reset


def test_final_event_carries_role():
    sink = _EventSink()
    eng = ms.LiveCaptionEngine({}, sink)
    _feed_role(eng, "mic", 0.3)
    _feed_role(eng, "system", 0.02)
    eng._finalize_segment("你好世界")
    ev = sink.wait_for("final")
    assert ev and ev["role"] == "mic"


def test_quiet_source_does_not_count_as_heard():
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    _feed_role(eng, "mic", 0.3)
    _feed_role(eng, "system", 0.001)   # below the RMS floor: silent line-in
    assert eng._take_segment_role() is None


# ── grouping must not merge across speakers ──────────────────────────────────

def test_group_rows_split_on_role_change():
    rows = [
        {"src": "甲说", "dst": "", "t": 100.0, "role": "mic"},
        {"src": "乙说", "dst": "", "t": 100.5, "role": "system"},
    ]
    groups = ms._group_caption_rows(rows, gap_secs=2.5)
    assert len(groups) == 2


def test_group_rows_merge_same_role():
    rows = [
        {"src": "甲说", "dst": "", "t": 100.0, "role": "mic"},
        {"src": "还有", "dst": "", "t": 100.5, "role": "mic"},
    ]
    assert len(ms._group_caption_rows(rows, gap_secs=2.5)) == 1


def test_group_rows_without_roles_still_merge():
    rows = [{"src": "甲说", "dst": "", "t": 100.0},
            {"src": "还有", "dst": "", "t": 100.4}]
    assert len(ms._group_caption_rows(rows, gap_secs=2.5)) == 1


# ── scroll-back retention (3 h by time, row cap as memory backstop) ──────────

def _rows(n, start_t=1000.0, step=1.0):
    return [{"id": i, "src": f"line{i}", "dst": "", "t": start_t + i * step}
            for i in range(n)]


def test_prune_drops_rows_outside_time_window():
    rows = _rows(100, start_t=0.0, step=60.0)      # one row per minute
    dropped = ms._prune_caption_rows(rows, now=100 * 60,
                                     max_secs=30 * 60, max_rows=0)
    assert dropped == 70
    assert len(rows) == 30
    assert rows[0]["id"] == 70                     # oldest kept is 30 min back


def test_prune_is_batched_not_per_row():
    """Evicting one row per append would shift every paragraph in the pane and
    defeat _CaptionDocRenderer's tail patching — the pane would re-layout in
    full on every line. Eviction must wait until the slack is exceeded."""
    rows = _rows(100, start_t=0.0, step=1.0)       # one row per second
    # 1 s past the window: inside the 60 s slack, so nothing moves yet.
    assert ms._prune_caption_rows(rows, now=100.0, max_secs=99.0,
                                  max_rows=0) == 0
    assert len(rows) == 100
    # 61 s past: slack exceeded, the whole overflow goes at once.
    assert ms._prune_caption_rows(rows, now=160.0, max_secs=99.0,
                                  max_rows=0) == 61
    assert len(rows) == 39


def test_prune_row_cap_also_batched():
    rows = _rows(1150, start_t=0.0, step=0.1)
    # 150 over the cap but within the 200-row slack → untouched.
    assert ms._prune_caption_rows(rows, now=115.0, max_secs=0,
                                  max_rows=1000) == 0
    assert len(rows) == 1150
    rows.extend(_rows(100, start_t=200.0, step=0.1))
    assert ms._prune_caption_rows(rows, now=300.0, max_secs=0,
                                  max_rows=1000) == 250
    assert len(rows) == 1000


def test_prune_slack_is_configurable():
    rows = _rows(100, start_t=0.0, step=1.0)
    assert ms._prune_caption_rows(rows, now=100.0, max_secs=50.0,
                                  max_rows=0, slack_secs=0) == 50
    assert len(rows) == 50


def test_prune_keeps_everything_inside_window():
    rows = _rows(50, start_t=0.0, step=60.0)
    assert ms._prune_caption_rows(rows, now=50 * 60,
                                  max_secs=180 * 60, max_rows=0) == 0
    assert len(rows) == 50


def test_prune_row_cap_is_a_backstop():
    rows = _rows(500, start_t=0.0, step=0.1)       # 50 s of very fast speech
    dropped = ms._prune_caption_rows(rows, now=50.0, max_secs=180 * 60,
                                     max_rows=100, slack_rows=0)
    assert dropped == 400 and len(rows) == 100
    assert rows[-1]["id"] == 499                   # newest rows are the ones kept


def test_prune_time_window_disabled():
    rows = _rows(10, start_t=0.0, step=3600.0)     # spread over 10 hours
    assert ms._prune_caption_rows(rows, now=10 * 3600,
                                  max_secs=0, max_rows=0) == 0


def test_prune_three_hour_window_at_realistic_cadence():
    # 30 finalized lines/minute for 4 hours; a 3 h window keeps the last 3 h.
    rows = _rows(30 * 60 * 4, start_t=0.0, step=2.0)
    ms._prune_caption_rows(rows, now=4 * 3600, max_secs=3 * 3600,
                           max_rows=12000, slack_secs=0)
    assert len(rows) == 5400                        # 3 h × 30 lines/min
    assert rows[0]["t"] >= 3600


def test_prune_empty_is_safe():
    rows = []
    assert ms._prune_caption_rows(rows, now=0.0, max_secs=60, max_rows=10) == 0


# ── mt_provider can pin the MT model independently of the ASR mode ───────────

def _mt_provider_engine(provider):
    return ms.LiveCaptionEngine(
        {"live_captions": {"mt_provider": provider}}, lambda ev: None)


def test_mt_provider_defaults_to_marian(monkeypatch):
    """With one recognition path there is no mode to follow: opus-mt is the
    default."""
    monkeypatch.setattr(ms, "_caption_backend_cache", {})
    monkeypatch.setattr(ms, "_MarianCaptionMT", lambda lc: "marian-backend")
    for provider in ("default", "", "marian", "opus", "opus-mt", " MARIAN "):
        assert _mt_provider_engine(provider)._load_mt_backend() == "marian-backend"


def test_retired_mt_providers_load_hymt(monkeypatch):
    """qwen / nllb were removed; a config still naming one gets Hy-MT."""
    monkeypatch.setattr(ms, "_caption_backend_cache", {})
    class _FakeHYMT:
        def __init__(self, *a, **k):
            pass

        def set_hotword(self, hotword, phrases=None):
            pass

    monkeypatch.setattr(ms, "_HYMTCaptionMT", _FakeHYMT)
    monkeypatch.setattr(ms, "_MarianCaptionMT", lambda lc: "marian-backend")
    for provider in ("qwen", "nllb", " NLLB "):
        assert isinstance(_mt_provider_engine(provider)._load_mt_backend(),
                          _FakeHYMT)


def test_load_config_maps_retired_mt_provider_to_hymt(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.jsonc"
    cfg_file.write_text('{"live_captions": {"mt_provider": "qwen"}}',
                        encoding="utf-8")
    monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(ms, "CONFIG_FILE", cfg_file)
    monkeypatch.setattr(ms, "_load_hotword_store",
                        lambda: {"terms": [], "phrases": []})
    assert ms.load_config()["live_captions"]["mt_provider"] == "hymt"


# ── the in-flight line gets the same stutter collapse as finalized ones ──────

def test_partial_is_tidied():
    """Measured on a real meeting, the partial line carried 4-19x the
    duplication of the offline transcript of the same audio, because the
    collapse only ran at finalize. 「大大大家大家」 was on screen verbatim."""
    sink = _EventSink()
    eng = ms.LiveCaptionEngine({}, sink)
    eng._partial_min_interval = 0.0
    eng._emit_partial("因为因为我现在现在大大大家大家嗯嗯也有在在在在上")
    ev = sink.wait_for("partial")
    assert ev
    assert "大大大家大家" not in ev["text"]
    assert "因为因为" not in ev["text"]
    assert "在在在在" not in ev["text"]
    assert "嗯" not in ev["text"]          # filler, dropped


def test_partial_translation_input_is_tidied():
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    eng._emit_partial("训练练练习记者已已经")
    with eng._partial_lock:
        pending = eng._partial_pending
    assert "练练练" not in pending


def test_partial_keeps_legitimate_reduplication():
    sink = _EventSink()
    eng = ms.LiveCaptionEngine({}, sink)
    eng._partial_min_interval = 0.0
    eng._emit_partial("谢谢，我们好好聊一下")
    ev = sink.wait_for("partial")
    assert ev and ev["text"] == "谢谢，我们好好聊一下"


def test_partial_english_untouched():
    sink = _EventSink()
    eng = ms.LiveCaptionEngine({}, sink)
    eng._partial_min_interval = 0.0
    eng._emit_partial("This is a very very long English sentence.")
    ev = sink.wait_for("partial")
    assert ev and ev["text"] == "This is a very very long English sentence."


# ── chunk-boundary dedup: streaming decoders commit twice at the join ────────

class _FakeStream:
    def accept_waveform(self, sr, samples):
        pass


class _FakeRecognizer:
    """Replays a scripted sequence of get_result() values."""

    def __init__(self, results):
        self._results = list(results)
        self._i = -1
        self.endpoint_at = set()
        self.resets = 0

    def create_stream(self):
        return _FakeStream()

    def is_ready(self, stream):
        return False

    def decode_stream(self, stream):
        pass

    def step(self):
        self._i += 1

    def get_result(self, stream):
        return self._results[min(self._i, len(self._results) - 1)]

    def is_endpoint(self, stream):
        return self._i in self.endpoint_at

    def reset(self, stream):
        self.resets += 1


def _sherpa_with(results):
    asr = ms._SherpaCaptionASR.__new__(ms._SherpaCaptionASR)
    asr._rec = _FakeRecognizer(results)
    asr._stream = asr._rec.create_stream()
    asr._hotwords = []
    asr._seg_audio = []
    asr._raw_hyp = ""
    asr._clean_hyp = ""
    asr.decode_secs = 0.0
    asr.audio_secs = 0.0
    asr._emit_partial = lambda t: None
    asr._emit_final = lambda t, a=None: None
    return asr


class TestAppendHypothesis:
    def test_strips_duplicate_at_the_join(self):
        # 「今天」 committed, then the next chunk commits it again.
        assert ms._append_hypothesis("因为今天", "今天天看") == "因为今天天看"

    def test_strips_longer_overlap(self):
        assert ms._append_hypothesis("一万七十三", "十三你要") == "一万七十三你要"

    def test_leaves_genuine_continuation(self):
        assert ms._append_hypothesis("我们把流量", "切到新集群") == "我们把流量切到新集群"

    def test_single_char_overlap_left_alone(self):
        # 2-char minimum on purpose: 「看看」 split across the boundary is
        # real Chinese, and losing it reads as an error.
        assert ms._append_hypothesis("你看", "看这个") == "你看看这个"

    def test_empty_delta(self):
        assert ms._append_hypothesis("已有文本", "") == "已有文本"

    def test_empty_clean(self):
        assert ms._append_hypothesis("", "第一段文本") == "第一段文本"


class TestSherpaHypothesisAdvance:
    def test_dedups_across_chunks(self):
        asr = _sherpa_with(["因为今天", "因为今天今天天看"])
        asr._rec.step(); asr._advance_hypothesis()
        asr._rec.step()
        assert asr._advance_hypothesis() == "因为今天天看"

    def test_tracks_raw_separately_from_clean(self):
        """The recognizer keeps its own append-only history; ours diverges."""
        asr = _sherpa_with(["因为今天", "因为今天今天天看"])
        asr._rec.step(); asr._advance_hypothesis()
        asr._rec.step(); asr._advance_hypothesis()
        assert asr._raw_hyp == "因为今天今天天看"      # untouched
        assert asr._clean_hyp == "因为今天天看"         # deduped

    def test_unchanged_result_is_idempotent(self):
        asr = _sherpa_with(["评估是两万", "评估是两万"])
        asr._rec.step(); first = asr._advance_hypothesis()
        asr._rec.step()
        assert asr._advance_hypothesis() == first

    def test_recognizer_rewrite_is_trusted_wholesale(self):
        # A build that rescores earlier text breaks the append-only
        # assumption; splicing two disagreeing histories would corrupt.
        asr = _sherpa_with(["原来的假设", "完全不同的新假设"])
        asr._rec.step(); asr._advance_hypothesis()
        asr._rec.step()
        assert asr._advance_hypothesis() == "完全不同的新假设"

    def test_endpoint_resets_hypothesis_state(self):
        asr = _sherpa_with(["第一段内容", ""])
        asr._soft_cut = True    # transducer path: warm-up after a pause
        finals = []
        asr._emit_final = lambda t, a=None: finals.append(t)
        asr._rec.endpoint_at = {0}
        asr._rec.step()
        asr.accept(np.zeros(1600, dtype=np.float32))
        assert finals == ["第一段内容"]
        # After the reset the last second is fed again (warm-up); what the
        # recognizer then holds is the baseline, and nothing is shown yet.
        assert asr._clean_hyp == ""
        assert asr._raw_hyp == asr._rec.get_result(asr._stream).strip()
        assert asr.preroll_secs == pytest.approx(1600 / 16000)

    def test_flush_resets_state(self):
        asr = _sherpa_with(["未断句的内容"])
        finals = []
        asr._emit_final = lambda t, a=None: finals.append(t)
        asr._rec.step()
        asr.flush()
        assert finals == ["未断句的内容"]
        assert asr._raw_hyp == "" and asr._clean_hyp == ""

    def test_realistic_growth_sequence(self):
        """The exact shape measured off real audio."""
        asr = _sherpa_with([
            "评估是两万还是",
            "评估是两万还是第一般还",
            "评估是两万还是第一般还可以在",
            "评估是两万还是第一般还可以在再再再去",
            "评估是两万还是第一般还可以在再再再去多贵一点因为今天",
            "评估是两万还是第一般还可以在再再再去多贵一点因为今天今天天看",
        ])
        out = ""
        for _ in range(6):
            asr._rec.step()
            out = asr._advance_hypothesis()
        assert "今天今天天" not in out      # the at-join duplicate is gone
        assert out.endswith("因为今天天看")


def test_ring_overflow_is_logged(monkeypatch):
    """Dropping audio used to be completely silent, which made "why did the
    captions miss that" unanswerable — and the replay tool hit it at once by
    feeding faster than the recognizer consumes."""
    logged = []
    monkeypatch.setattr(ms, "_log", lambda cat, msg: logged.append(msg))
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    eng._running = True
    one_sec = np.zeros(16000, dtype=np.float32)
    for _ in range(int(ms._CAPTION_RING_SECONDS) + 5):
        eng.feed("mic", one_sec, 16000)
    assert eng._dropped_secs > 0
    assert any("ring buffer overflow" in m for m in logged)


def test_no_overflow_log_when_keeping_up(monkeypatch):
    logged = []
    monkeypatch.setattr(ms, "_log", lambda cat, msg: logged.append(msg))
    eng = ms.LiveCaptionEngine({}, lambda ev: None)
    eng._running = True
    for _ in range(5):
        eng.feed("mic", np.zeros(16000, dtype=np.float32), 16000)
        eng._drain_mixed()
    assert eng._dropped_secs == 0
    assert not [m for m in logged if "overflow" in m]


# ── Sliding review window: overlap must MODIFY lines, never duplicate them ───

def _review_engine(**review):
    cfg = {"live_captions": {"review": {"enabled": True, "window_lines": 5,
                                        "trigger_lines": 2, **review}}}
    return ms.LiveCaptionEngine(cfg, _EventSink())


def test_review_window_triggers_on_line_count():
    eng = _review_engine()
    for sid in (1, 2, 3):
        eng._review_record(sid, f"句子{sid}")
        if sid < 2:
            assert eng._next_review_window() == [], "不该在攒够之前触发"
    win = eng._next_review_window()
    assert [r["id"] for r in win] == [1, 2, 3]
    # Consumed the pending count, so an immediate second call does nothing.
    assert eng._next_review_window() == []


def test_review_window_is_the_last_n_lines_and_slides():
    eng = _review_engine()
    seen = []
    for sid in range(1, 12):
        eng._review_record(sid, f"句子{sid}")
        win = eng._next_review_window()
        if win:
            seen.append([r["id"] for r in win])
    # window=5, trigger=2 → the window slides by 2 and never exceeds 5.
    assert all(len(w) <= 5 for w in seen)
    # trigger=2, so dispatches land on even counts: after 11 lines the last
    # window ended at line 10 and line 11 is still pending.
    assert seen[-1] == [6, 7, 8, 9, 10]
    assert eng._review_pending == 1
    # Every line is looked at ceil(5/2)=3 times at most — that IS the overlap.
    counts = collections.Counter(sid for w in seen for sid in w)
    assert max(counts.values()) <= 3


def test_review_does_not_consume_rows():
    """The buffer must NOT be popped: a row has to stay available so the
    window can slide over it again with more following context."""
    eng = _review_engine()
    for sid in (1, 2):
        eng._review_record(sid, f"句子{sid}")
    eng._next_review_window()
    assert [r["id"] for r in eng._review_buffer] == [1, 2]


def test_repeated_review_modifies_the_row_never_appends():
    """The user-visible contract: a sentence reviewed three times shows as
    ONE line that changed three times — not as the sentence three times."""
    rows = [{"id": 7, "src": "原始文本", "dst": "", "t": 0.0,
             "role": "mic", "speaker": 1, "side": "mic"}]
    for text in ("第一次修正", "第二次修正", "第三次修正"):
        ev = {"type": "refined", "id": 7, "text": text}
        for row in reversed(rows):            # same logic as _on_caption_event
            if row["id"] == ev["id"]:
                row["src"] = ev["text"]
                row["dst"] = ""
                break
        else:
            rows.append({"id": ev["id"], "src": ev["text"]})
    assert len(rows) == 1, "重复复核绝不能让同一句在面板里出现多次"
    assert rows[0]["src"] == "第三次修正"


def test_review_context_holds_distinct_lines_not_repeats():
    """Regression: overlapping windows settle the same line 2-3 times, and
    appending each time filled the context slots with copies of a handful of
    lines instead of a real history."""
    eng = _review_engine(context_lines=6)
    settled_rounds = [
        [{"id": 1, "text": "a", "dst": "A"}, {"id": 2, "text": "b", "dst": "B"}],
        [{"id": 1, "text": "a2", "dst": "A2"}, {"id": 2, "text": "b", "dst": "B"},
         {"id": 3, "text": "c", "dst": "C"}],
        [{"id": 2, "text": "b3", "dst": "B3"}, {"id": 3, "text": "c", "dst": "C"},
         {"id": 4, "text": "d", "dst": "D"}],
    ]
    for settled in settled_rounds:
        for row in settled:
            eng._review_context.pop(row["id"], None)
            eng._review_context[row["id"]] = row
        while len(eng._review_context) > eng._review_context_lines:
            eng._review_context.pop(next(iter(eng._review_context)))
    ctx = list(eng._review_context.values())
    ids = [r["id"] for r in ctx]
    assert ids == sorted(set(ids)), f"上下文里有重复：{ids}"
    # Latest settled text wins for a line seen more than once.
    by_id = {r["id"]: r["text"] for r in ctx}
    assert by_id[1] == "a2" and by_id[2] == "b3"


def test_review_context_is_trimmed_to_the_limit():
    eng = _review_engine(context_lines=3)
    for sid in range(1, 9):
        eng._review_context.pop(sid, None)
        eng._review_context[sid] = {"id": sid, "text": f"t{sid}", "dst": ""}
        while len(eng._review_context) > eng._review_context_lines:
            eng._review_context.pop(next(iter(eng._review_context)))
    assert [r["id"] for r in eng._review_context.values()] == [6, 7, 8]


def test_idle_flush_reviews_the_tail_below_the_trigger():
    """One line left when speech stops must still get reviewed, or the last
    sentences of every meeting go unchecked."""
    eng = _review_engine(idle_flush_secs=0.01)
    # Clamped to a 1 s floor: an instant flush would make every pause in
    # speech dispatch a call, silently defeating trigger_lines.
    assert eng._review_idle_flush == 1.0
    eng._review_record(1, "最后一句")
    assert eng._review_pending == 1 < eng._review_trigger
    assert eng._next_review_window() == [], "还没到 idle 时间"
    time.sleep(1.1)
    assert [r["id"] for r in eng._next_review_window()] == [1]


def test_review_defaults_match_the_shipped_config():
    rev = ms.DEFAULT_CONFIG["live_captions"]["review"]
    assert rev["window_lines"] == 5 and rev["trigger_lines"] == 2
    assert "interval_minutes" not in rev and "max_tries" not in rev


# ── sentence-level caption translation ─────────────────────────────────────

class TestSplitCaptionSentences:
    def test_splits_on_sentence_punctuation(self):
        text = ("It's not true at all, honestly. And probably we are the only "
                "one doing that. So what do we do next")
        assert ms._split_caption_sentences(text) == [
            "It's not true at all, honestly.",
            "And probably we are the only one doing that.",
            "So what do we do next",
        ]

    def test_short_sentences_ride_with_the_next(self):
        units = ms._split_caption_sentences(
            "Yeah. Okay. So the policy is already in place for refunds.")
        assert units == ["Yeah. Okay. So the policy is already in place for refunds."]

    def test_decimal_and_abbreviation_without_space_stay_whole(self):
        assert ms._split_caption_sentences("Version 3.5 shipped with the new e.g.x path") \
            == ["Version 3.5 shipped with the new e.g.x path"]

    def test_chinese_full_width_enders(self):
        assert ms._split_caption_sentences(
            "我们先把这个流量全部切到新的集群上面去。然后再观察一下成本有没有变化") == [
            "我们先把这个流量全部切到新的集群上面去。", "然后再观察一下成本有没有变化"]

    def test_short_chinese_interjection_still_rides_along(self):
        assert ms._split_caption_sentences("好的。我们继续看下一个议题吧") == [
            "好的。我们继续看下一个议题吧"]

    def test_unit_complete(self):
        assert ms._caption_unit_complete("Done.")
        assert not ms._caption_unit_complete("still talking")


class _RecordingMT:
    def __init__(self, context_lines=0):
        self.calls = []
        self.context_lines = context_lines

    def translate(self, text, context=None):
        self.calls.append((text, context))
        return f"<{text}>"


class TestTranslateUnits:
    S1 = "It's not true at all, honestly."
    S2 = "And probably we are the only one doing that."

    def _engine(self, **lc):
        return ms.LiveCaptionEngine({"live_captions": lc}, lambda ev: None)

    def test_partials_reuse_finished_sentences_and_final_reuses_all(self):
        eng, mt = self._engine(), _RecordingMT()
        eng._translate_units(mt, f"{self.S1} And probably")
        eng._translate_units(mt, f"{self.S1} {self.S2} So")
        out = eng._translate_units(mt, f"{self.S1} {self.S2}", final=True)
        translated = [c[0] for c in mt.calls]
        assert translated.count(self.S1) == 1     # finished → translated once
        assert translated.count(self.S2) == 1
        assert out == ms._join_caption_texts([f"<{self.S1}>", f"<{self.S2}>"])

    def test_unfinished_tail_is_not_cached(self):
        eng, mt = self._engine(), _RecordingMT()
        eng._translate_units(mt, "still talking about the thing")
        eng._translate_units(mt, "still talking about the thing")
        assert len(mt.calls) == 2

    def test_split_off_translates_whole_line(self):
        eng, mt = self._engine(mt_sentence_split=False), _RecordingMT()
        eng._translate_units(mt, f"{self.S1} {self.S2}", final=True)
        assert [c[0] for c in mt.calls] == [f"{self.S1} {self.S2}"]

    def test_context_from_previous_units_and_lines(self):
        eng, mt = self._engine(), _RecordingMT(context_lines=2)
        eng._translate_units(mt, self.S1, final=True)
        eng._translate_units(mt, f"{self.S2} So what do we do next", final=True)
        assert mt.calls[0] == (self.S1, [])
        assert mt.calls[1] == (self.S2, [self.S1])
        assert mt.calls[2] == ("So what do we do next", [self.S1, self.S2])

    def test_backend_without_context_support_gets_plain_call(self):
        class Plain:
            def translate(self, text):
                return text.upper()
        eng = self._engine()
        assert eng._translate_units(Plain(), "hello there my friend", final=True) \
            == "HELLO THERE MY FRIEND"


# ── mid-session language switch (panel 中文 / English control) ─────────────

class _NamedASR:
    def __init__(self, name):
        self.name = name
        self.flushed = 0

    def flush(self):
        self.flushed += 1


class TestCaptionLanguageSwitch:
    def _engine(self, lang="en", **lc):
        return ms.LiveCaptionEngine(
            {"live_captions": {"language": lang, "review": {"enabled": False},
                               "speaker_id": {"enabled": False}, **lc}},
            lambda ev: None)

    def test_request_is_recorded_only_for_a_real_change(self):
        eng = self._engine("en")
        eng.set_language("en")
        assert eng._lang_request is None
        eng.set_language("klingon")
        assert eng._lang_request is None
        eng.set_language("ZH")
        assert eng._lang_request == "zh"

    def test_switch_flushes_old_model_then_loads_new(self, monkeypatch):
        # funasr engine: refine is zh-only, so the switch must toggle it.
        eng = self._engine("en", refine_engine="funasr")
        old = _NamedASR("nemotron")
        loaded = []
        monkeypatch.setattr(eng, "_load_asr_backend",
                            lambda: loaded.append(eng._lc["language"]) or _NamedASR("zipformer"))
        monkeypatch.setattr(eng, "_refine_worker", lambda: None)
        new = eng._switch_asr_language(old, "zh")
        assert old.flushed == 1                     # in-flight line finalized first
        assert loaded == ["zh"] and new.name == "zipformer"
        assert eng.asr_backend is new
        assert eng._refine_enabled                  # zh turns refine on…
        eng._switch_asr_language(new, "en")
        assert not eng._refine_enabled              # …and en turns it off

    def test_failed_load_keeps_the_old_model(self, monkeypatch):
        eng = self._engine("en")
        old = _NamedASR("nemotron")

        def boom():
            raise RuntimeError("model download failed")

        monkeypatch.setattr(eng, "_load_asr_backend", boom)
        assert eng._switch_asr_language(old, "zh") is old
        assert eng._lc["language"] == "en"

    def test_refine_disabled_in_config_stays_off(self, monkeypatch):
        eng = self._engine("en", refine=False)
        monkeypatch.setattr(eng, "_load_asr_backend", lambda: _NamedASR("zipformer"))
        eng._switch_asr_language(_NamedASR("nemotron"), "zh")
        assert not eng._refine_enabled


# ── Translation target (live_captions.translate_to) ───────────────────────────

class TestTranslateTarget:
    def test_unset_defaults_to_the_other_language(self):
        assert ms._caption_translate_to({}) == "zh"
        assert ms._caption_translate_to({"language": "zh"}) == "en"
        assert ms._caption_translate_to({"translate_to": "junk"}) == "zh"
        assert ms._caption_translate_to({"translate_to": "OFF"}) == "off"

    def test_off_or_same_language_translates_nothing(self):
        assert not ms._caption_mt_active({"translate_to": "off"})
        assert not ms._caption_mt_active({"language": "en", "translate_to": "en"})
        assert not ms._caption_mt_active({"language": "zh", "translate_to": "zh"})
        assert ms._caption_mt_active({"language": "en", "translate_to": "zh"})

    def test_lines_already_in_the_target_are_skipped(self):
        lc = {"language": "zh", "translate_to": "en"}
        assert ms._caption_mt_wanted("我们讨论一下架构方案。", lc)
        assert not ms._caption_mt_wanted("Let's move on to the next item.", lc)
        lc = {"language": "en", "translate_to": "zh"}
        assert ms._caption_mt_wanted("Let's move on to the next item.", lc)

    def test_off_session_never_loads_mt_and_marks_lines_skipped(self):
        sink = _EventSink()
        eng = ms.LiveCaptionEngine(
            {"live_captions": {"language": "zh", "refine": False,
                               "translate_to": "off"}}, sink)
        eng._load_asr_backend = lambda: _FakeASR(eng)
        loads = []
        eng._load_mt_backend = lambda: loads.append(1) or _FakeMT()
        eng.start()
        try:
            eng.feed("mic", np.zeros((3200, 1), dtype=np.float32), 16000)
            ev = sink.wait_for("translation", timeout=5.0)
            assert ev and ev.get("skipped") and ev["text"] == ""
            time.sleep(0.6)               # several idle ticks
            assert loads == [] and "partial_translation" not in sink.types()
        finally:
            eng.stop()

    def test_switch_on_mid_session_loads_lazily(self):
        sink = _EventSink()
        eng = ms.LiveCaptionEngine(
            {"live_captions": {"language": "zh", "refine": False,
                               "translate_to": "off"}}, sink)
        eng._load_asr_backend = lambda: _FakeASR(eng)
        eng._load_mt_backend = lambda: _FakeMT()
        eng.start()
        try:
            eng.set_translate_to("en")
            eng._queue_translation(1, "第二句话")
            ev = sink.wait_for("translation", timeout=5.0)
            assert ev and ev["text"] == "EN:第二句话"
        finally:
            eng.stop()

    def test_switch_off_clears_the_partial_translation(self):
        sink = _EventSink()
        eng = ms.LiveCaptionEngine(_zh_cfg(), sink)
        eng.set_translate_to("off")
        assert [e["text"] for e in sink.events
                if e["type"] == "partial_translation"] == [""]
        eng.set_translate_to("bogus")          # ignored
        assert eng._lc["translate_to"] == "off"


# ── Recognizer type follows the model files ──────────────────────────────────

class _FakeSherpaRecognizer:
    calls: list = []

    def __init__(self, kind, kw):
        self.kind, self.kw = kind, kw

    @classmethod
    def from_paraformer(cls, **kw):
        cls.calls.append("paraformer")
        return cls("paraformer", kw)

    @classmethod
    def from_transducer(cls, **kw):
        cls.calls.append("transducer")
        return cls("transducer", kw)

    def create_stream(self):
        return object()


@pytest.fixture
def fake_sherpa(monkeypatch):
    import types
    mod = types.ModuleType("sherpa_onnx")
    mod.OnlineRecognizer = _FakeSherpaRecognizer
    _FakeSherpaRecognizer.calls = []
    monkeypatch.setitem(sys.modules, "sherpa_onnx", mod)
    return _FakeSherpaRecognizer


def _model_dir(tmp_path, *files):
    for f in ("tokens.txt",) + files:
        (tmp_path / f).write_text("x")
    return tmp_path


def test_paraformer_dir_loads_a_paraformer(tmp_path, fake_sherpa):
    d = _model_dir(tmp_path, "encoder.int8.onnx", "decoder.int8.onnx")
    asr = ms._SherpaCaptionASR({"asr_model_dir": str(d)}, lambda t: None,
                               lambda t, a=None: None, hotword="GKE BigQuery")
    assert fake_sherpa.calls == ["paraformer"]
    assert asr._rec.kw["encoder"].endswith("encoder.int8.onnx")
    assert asr._hotwords == ["GKE", "BigQuery"]      # still used for casing


def test_transducer_dir_still_loads_a_transducer(tmp_path, fake_sherpa):
    d = _model_dir(tmp_path, "encoder.onnx", "decoder.onnx", "joiner.onnx")
    ms._SherpaCaptionASR({"asr_model_dir": str(d)}, lambda t: None,
                         lambda t, a=None: None)
    assert fake_sherpa.calls == ["transducer"]


# ── English line punctuation ─────────────────────────────────────────────
class TestPunctuateEn:
    def test_without_model_only_closes_the_line(self):
        assert ms._caption_punctuate_en("we should move to AWS") == \
            "We should move to AWS."

    def test_open_ending_gets_no_period(self):
        assert ms._caption_punctuate_en("so the point is about") == \
            "So the point is about"

    def test_model_marks_are_taken_but_not_its_casing(self):
        model = lambda t: "SO, it's NOT possible. BECAUSE stack is NOT there"
        out = ms._caption_punctuate_en(
            "so it's not possible because stack is not there", model)
        assert out == "So, it's not possible. Because stack is not there."

    def test_model_sees_lowercase_and_acronyms_survive(self):
        seen = {}
        def model(t):
            seen["in"] = t
            return "moving to aws, is simply adding complexity"
        out = ms._caption_punctuate_en("moving to AWS is simply adding complexity", model)
        assert seen["in"] == "moving to aws is simply adding complexity"
        assert out == "Moving to AWS, is simply adding complexity."

    def test_existing_marks_win_and_question_kept(self):
        model = lambda t: "yeah. nicola,, do you want to go fast"
        out = ms._caption_punctuate_en("Yeah, Nicola, do you want to go fast?", model)
        assert out == "Yeah, Nicola, do you want to go fast?"

    def test_word_count_mismatch_ignores_model(self):
        model = lambda t: "totally different output"
        assert ms._caption_punctuate_en("one two three four", model) == \
            "One two three four."

    def test_model_error_falls_back(self):
        def model(t):
            raise RuntimeError("boom")
        assert ms._caption_punctuate_en("hello there", model) == "Hello there."


class TestEngineAppliesPunct:
    def test_english_final_is_punctuated_chinese_untouched(self):
        events = []
        eng = ms.LiveCaptionEngine({"live_captions": {"refine": False,
                                    "translate_to": "off"}}, events.append)
        eng._en_punct = lambda t: t.replace("possible ", "possible. ")
        eng._finalize_segment("it is not possible because stack is not there")
        eng._finalize_segment("我们把流量切过去")
        finals = [e["text"] for e in events if e.get("type") == "final"]
        assert finals[0] == "It is not possible. Because stack is not there."
        assert finals[1] == "我们把流量切过去"

    def test_disabled_by_config(self):
        events = []
        eng = ms.LiveCaptionEngine({"live_captions": {"en_punct": False,
                                    "translate_to": "off"}}, events.append)
        eng._finalize_segment("it is not possible")
        assert [e["text"] for e in events if e.get("type") == "final"] == \
            ["it is not possible"]


class TestMtWrongLanguage:
    def test_chinese_left_in_english_target(self):
        assert ms._mt_wrong_language("那该如何提高成功率呢？", "那么，该如何提高成功率呢？", False)
        assert not ms._mt_wrong_language("那该如何提高成功率呢？", "How can we raise it?", False)

    def test_english_left_in_chinese_target(self):
        assert ms._mt_wrong_language("we should move to aws", "We should move to AWS.", True)
        assert not ms._mt_wrong_language("we should move to aws", "我们应该迁到 AWS。", True)
        assert not ms._mt_wrong_language("OK", "OK", True)   # too short to judge


class TestHymtRetry:
    def _mt(self, replies):
        mt = ms._HYMTCaptionMT.__new__(ms._HYMTCaptionMT)
        mt._prompt_tpl = "{dst_lang}{glossary}{text}"
        mt._context_tpl = "{dst_lang}{glossary}{context}{text}"
        mt._hotwords = []
        mt._glossary_max = 12
        prompts = []
        def complete(prompt):
            prompts.append(prompt)
            return replies.pop(0)
        mt._complete = complete
        return mt, prompts

    def test_chinese_reply_for_english_target_is_retried(self):
        mt, prompts = self._mt(["那么，该如何提高成功率呢？", "So how do we raise the odds?"])
        assert mt.translate("那该如何提高成功率呢？") == "So how do we raise the odds?"
        assert len(prompts) == 2 and prompts[1].startswith("Translate the following segment into English")

    def test_right_language_is_not_retried(self):
        mt, prompts = self._mt(["How do we raise the odds?"])
        assert mt.translate("那该如何提高成功率呢？") == "How do we raise the odds?"
        assert len(prompts) == 1

    def test_failed_retry_keeps_first_reply(self):
        mt, _ = self._mt(["那么，该如何？", "仍然是中文"])
        assert mt.translate("那该如何提高成功率呢？") == "那么，该如何？"


class TestPunctPartial:
    def test_partial_gets_marks_but_no_closing_period(self):
        model = lambda t: "it's not possible. because stack"
        assert ms._caption_punctuate_en("it's not possible because stack", model, close=False) \
            == "It's not possible. Because stack"

    def test_partial_without_model_is_untouched(self):
        assert ms._caption_punctuate_en("it's not possible", None, close=False) == "it's not possible"


class TestSenseVoiceRefine:
    def test_engine_default_and_fallback(self):
        assert ms._caption_refine_engine({}) == "sensevoice"
        assert ms._caption_refine_engine({"refine_engine": "FunASR"}) == "funasr"
        assert ms._caption_refine_engine({"refine_engine": "bogus"}) == "sensevoice"

    def test_foreign_script_reply_is_discarded(self):
        r = ms._SenseVoiceRefine.__new__(ms._SenseVoiceRefine)
        class _St:
            def __init__(s, text): s.result = type("R", (), {"text": text})()
            def accept_waveform(s, sr, a): pass
        class _Rec:
            def __init__(s, text): s.text = text
            def create_stream(s): return _St(s.text)
            def decode_stream(s, st): pass
        r._rec = _Rec("あああ。")
        assert r.transcribe(np.zeros(1600, dtype=np.float32)) == ""
        r._rec = _Rec("我们最终看的是整体的预算。")
        assert r.transcribe(np.zeros(1600, dtype=np.float32)) == "我们最终看的是整体的预算。"

    def test_refine_worker_uses_sensevoice(self):
        events = []
        eng = ms.LiveCaptionEngine({"live_captions": {"language": "zh",
                                    "translate_to": "off"}}, events.append)
        sv = ms._SenseVoiceRefine.__new__(ms._SenseVoiceRefine)
        sv.transcribe = lambda audio: "我们最终看的是整体的预算。"
        eng._load_refine_backend = lambda lang="zh": sv
        eng._refine_queue.put((7, np.zeros(16000, dtype=np.float32), "我们这边看的是整体的预算"))
        eng._refine_queue.put(None)
        eng._refine_worker()
        refined = [e for e in events if e.get("type") == "refined"]
        assert refined == [{"type": "refined", "id": 7, "text": "我们最终看的是整体的预算。"}] or \
            (refined and refined[0]["text"] == "我们最终看的是整体的预算。")


def test_models_missing_lists_sensevoice_for_zh(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path)
    lc = {"language": "zh", "translate_to": "off", "asr_model_dir": "/x",
          "speaker_id": {"enabled": False}}
    assert ms._models_missing_for_captions({}, lc) == [("SenseVoice Small", 230)]
    d = tmp_path / "models" / ms._SENSEVOICE_STEM
    d.mkdir(parents=True)
    for f in ms._SENSEVOICE_FILES:
        (d / f).write_bytes(b"x")
    assert ms._models_missing_for_captions({}, lc) == []


# ── English refine: SenseVoice re-decode merged into the streaming line ─────

class TestEnglishRefineMerge:
    M = staticmethod(ms._merge_en_refine)

    def test_truncated_word_completed_names_kept(self):
        """The live case: Nemotron cut "disasters" to "disas"; SenseVoice
        hears the word but misspells every name in the line."""
        out = self.M(
            "Albert Camus and Simone de Beauvoir met when De Beauvoir "
            "asked about natural disas?",
            "Albert Camu and Simonemon de Bouvois met when de Bovois "
            "asked about natural disasters.")
        assert out == ("Albert Camus and Simone de Beauvoir met when "
                       "De Beauvoir asked about natural disasters?")

    def test_ordinary_words_and_skipped_word_taken(self):
        assert self.M("then suffing has produced two losses.",
                      "then suffering has produced two losses.") == \
            "then suffering has produced two losses."
        assert self.M("The poet explored similar sentiment here.",
                      "The poet explored a similar sentiment here.") == \
            "The poet explored a similar sentiment here."
        assert self.M("making us lessable of overcoming it.",
                      "making us less capable of overcoming it.") == \
            "making us less capable of overcoming it."

    def test_hotword_is_protected(self):
        assert self.M("We deploy to Kubernetes today.",
                      "We deploy to Cooper Nettis today.", {"kubernetes"}) == \
            "We deploy to Kubernetes today."
        assert self.M("we call the Atlas agent now",
                      "we call the snore agent now", set()) == \
            "we call the Atlas agent now"

    def test_acronym_kept_even_at_sentence_start(self):
        """Measured earlier: a whole-line SenseVoice replace turned AWS into "A"."""
        assert self.M("AWS bills us monthly. We use AWS heavily.",
                      "A bills us monthly. We use A heavily.") == \
            "AWS bills us monthly. We use AWS heavily."

    def test_sensevoice_own_errors_not_taken(self):
        """Seen replaying three real English clips: SenseVoice stutters,
        truncates, respaces and mis-hears numbers."""
        cases = [
            ("Disputed. Marriott argues people today read less.",
             "Disputed. Marriottt argues people today day read less."),
            ("works by dickens or the reformation itself.",
             "works by dickckens or the reformformation itself."),
            ("the audiovisual appeal of video.", "the audiovis appeal of video."),
            ("the rise of smartphones. Today. They called",
             "the rise of smart phones to day. They called"),
            ("data from three hundred eighty Australians with",
             "data from 11380 Australians with"),
        ]
        for stream, heard in cases:
            assert self.M(stream, heard) == stream

    def test_name_seen_capitalized_earlier_is_protected(self):
        names = ms._en_names_in("as Oscar Marriott suggests in his book")
        assert "marriott" in names and "as" not in names
        assert self.M("research cited by marriott also suggests",
                      "research cited by marrit also suggests", names) == \
            "research cited by marriott also suggests"

    def test_edge_words_from_preroll_dropped(self):
        """The 0.5 s preroll decodes the previous line's last word."""
        assert self.M("Camus gave a poignant answer.",
                      "disasters. Camus gave a poignant answer.") == \
            "Camus gave a poignant answer."

    def test_sentence_break_disagreement_not_spliced(self):
        """stream "refuse? It argued" vs "refuse it. He argued" must not
        become "It he argued"."""
        assert self.M("Why refuse? It argued that joy matters.",
                      "Why refuse it. He argued that joy matters.") == \
            "Why refuse? It argued that joy matters."

    def test_unrelated_redecode_ignored(self):
        assert self.M("Thank you everyone for joining.",
                      "Some other words altogether here.") == \
            "Thank you everyone for joining."
        assert self.M("Hello there.", "") == "Hello there."

    def test_english_line_queued_with_previous_tail(self):
        eng = ms.LiveCaptionEngine({"live_captions": {"language": "en",
                                    "en_punct": False}}, lambda ev: None)
        eng._finalize_segment("First line of speech here",
                              np.full(16000, 0.1, dtype=np.float32))
        eng._finalize_segment("Second line of speech here",
                              np.full(16000, 0.2, dtype=np.float32))
        first = eng._refine_queue.get_nowait()
        second = eng._refine_queue.get_nowait()
        assert first[3] == "en" and first[1].size == 16000
        pre = int(ms._CAPTION_REFINE_EN_PREROLL_SECS * ms._CAPTION_SAMPLE_RATE)
        assert second[3] == "en" and second[1].size == 16000 + pre
        assert np.allclose(second[1][:pre], 0.1)

    def test_chinese_line_in_english_session_not_refined(self):
        eng = ms.LiveCaptionEngine({"live_captions": {"language": "en"}},
                                   lambda ev: None)
        eng._finalize_segment("我们把流量切到新集群上",
                              np.zeros(24000, dtype=np.float32))
        assert eng._refine_queue.qsize() == 0

    def test_worker_emits_merged_text_only_when_changed(self):
        events = []
        eng = ms.LiveCaptionEngine({"live_captions": {"language": "en",
                                    "translate_to": "off"}}, events.append)
        sv = ms._SenseVoiceRefine.__new__(ms._SenseVoiceRefine)
        heard = iter(["Albert Camu met natural disasters.",
                      "Albert Camu met natural disasters."])
        sv.transcribe = lambda audio: next(heard)
        langs = []
        eng._load_refine_backend = lambda lang="zh": langs.append(lang) or sv
        audio = np.zeros(16000, dtype=np.float32)
        eng._refine_queue.put((3, audio, "Albert Camus met natural disas.", "en"))
        eng._refine_queue.put((4, audio, "Albert Camus met natural disasters.", "en"))
        eng._refine_queue.put(None)
        eng._refine_worker()
        refined = [e for e in events if e.get("type") == "refined"]
        assert refined == [{"type": "refined", "id": 3,
                            "text": "Albert Camus met natural disasters."}]
        assert langs == ["en"]          # loaded once, by language


class TestSoftCutAndCase:
    def test_untitle_keeps_names_acronyms_and_first_word(self):
        proper = set()
        ms._caption_untitle_en("He points to an era when Marriott argues that", proper)
        assert "Marriott" in proper
        out = ms._caption_untitle_en(
            "Often And Less Well Than They Once Did Marriott Argues On AWS", proper)
        assert out == "Often and less well than they once did Marriott argues on AWS"

    def test_normal_line_untouched(self):
        line = "Yeah, Nicola, do you want to go fast"
        assert ms._caption_untitle_en(line, set()) == line

    def test_continuation_line_not_capitalized(self):
        assert ms._caption_punctuate_en("often and less well", None,
                                        cap_first=False) == "often and less well."

    def test_dedup_boundary_is_whole_word_for_latin(self):
        assert ms._dedup_caption_boundary("we need this", "is good") == "is good"
        assert ms._dedup_caption_boundary("运维体系那一块", "那一块。对") == "。对"
        assert ms._dedup_caption_boundary("the AWS EU", "AWS EU server") == " server"



class TestSoftCut:
    def _asr(self, results):
        asr = _sherpa_with(results)
        asr._soft_cut = True
        asr._rule3 = 1.0          # cap the line at 1 s of audio
        finals, partials = [], []
        asr._emit_final = lambda t, a=None: finals.append(t)
        asr._emit_partial = lambda t: partials.append(t)
        return asr, finals, partials

    def test_cap_closes_line_at_word_boundary_without_reset(self):
        asr, finals, partials = self._asr(
            ["intent on preserving the exis", "intent on preserving the existing order the panic"])
        asr._rec.step()
        asr.accept(np.zeros(16000, dtype=np.float32))     # reaches the 1 s cap
        assert finals == ["intent on preserving the"]
        assert asr._rec.resets == 0 and asr.last_cut_forced
        assert partials[-1] == "exis"
        asr._rec.step()
        asr.accept(np.zeros(1600, dtype=np.float32))
        assert partials[-1] == "existing order the panic"   # nothing lost or repeated

    def test_flush_emits_only_the_unsent_tail(self):
        asr, finals, _ = self._asr(["one two three", "one two three four five"])
        asr._rec.step()
        asr.accept(np.zeros(16000, dtype=np.float32))
        asr._rec.step()
        asr.flush()
        assert finals == ["one two", "three four five"]

    def test_cap_closes_after_a_sentence_end_in_the_second_half(self):
        """Live 2026-12-13 11:10: continuous reading, every line a cap cut at
        a word boundary, no line ended a sentence, so the paragraph rule
        never fired. A sentence end in the line's second half is the cut."""
        audio = []
        line = "All of us sang lyrics in unison. In the crowd I was"
        asr, finals, partials = self._asr([line, line + " dancing wildly."])
        asr._emit_final = lambda t, a=None: (finals.append(t), audio.append(a))
        asr._rec.step()
        asr.accept(np.ones(16000, dtype=np.float32))
        assert finals == ["All of us sang lyrics in unison."]
        assert not asr.last_cut_forced and asr.last_cut_sentence
        assert partials[-1] == "In the crowd I was"
        # The line keeps its share of the audio; the rest waits for the next.
        kept = audio[0].size
        assert 0.5 * 16000 < kept < 0.8 * 16000
        assert kept + sum(a.size for a in asr._seg_audio) == 16000
        asr._rec.step()
        asr.flush()
        assert finals[-1] == "In the crowd I was dancing wildly."

    def test_sentence_end_in_the_first_half_falls_back_to_word_cut(self):
        asr, finals, _ = self._asr(
            ["Yes. we kept on singing every single word of the chorus"])
        asr._rec.step()
        asr.accept(np.zeros(16000, dtype=np.float32))
        assert finals == ["Yes. we kept on singing every single word of the"]
        assert asr.last_cut_forced and not asr.last_cut_sentence


def test_caption_sentence_cut_rules():
    cut = ms._caption_sentence_cut
    line = "We met Dr. Smith at the U.S. border and talked. Then we"
    assert line[:cut(line)] == "We met Dr. Smith at the U.S. border and talked."
    # The final mark is never the cut (the last word can still change),
    # and abbreviations / initials are not sentence ends.
    assert cut("We talked for a while about it all.") == -1
    assert cut("I spoke with Mr. Brown about the plan Mr. Lee") == -1
    assert cut("我们今天先讨论预算问题。然后再看") == len("我们今天先讨论预算问题。")


def test_english_line_drops_leading_punctuation():
    events = []
    eng = ms.LiveCaptionEngine({"live_captions": {"en_punct": False,
                                "translate_to": "off"}}, events.append)
    eng._finalize_segment(".. The study strengthens the evidence")
    eng._finalize_segment(". .")
    assert [e["text"] for e in events if e.get("type") == "final"] == \
        ["The study strengthens the evidence"]


def test_mixer_aligns_sources_without_inserting_silence():
    eng = ms.LiveCaptionEngine({"live_captions": {"translate_to": "off"}}, lambda e: None)
    eng._running = True
    sr = 16000
    sig = (np.arange(sr, dtype=np.float32) % 50 + 1) / 1000.0   # never zero
    out, fed = [], {"mic": 0, "system": 0}
    for k in range(1, 5):                      # four 0.25 s drains
        for role, block in (("mic", 160), ("system", 176)):
            while fed[role] + block <= min(int(k * 0.25 * sr) + 37, sr):
                c = sig[fed[role]:fed[role] + block] if role == "mic" else np.zeros(block, np.float32)
                eng.feed(role, c.reshape(-1, 1), sr)
                fed[role] += block
        out.append(eng._drain_mixed())
    x = np.concatenate(out)
    assert len(x) <= fed["mic"]                   # nothing padded in
    assert np.all(x != 0)                         # no silence spliced in
    assert np.allclose(x, sig[:len(x)])           # mic audio intact, in order


# ── Diagnostics: paragraph-break reasons and engine timing logs ──

def test_caption_break_reason_names_the_rule():
    """The pane logs WHY a paragraph opened; the reason must be the same rule
    `_group_caption_rows` applies (it is the single source of it)."""
    a = {"src": "One. Two.", "t": 0.0, "speaker": 1}
    assert ms._caption_break_reason([a], {"src": "x", "t": 1.0, "speaker": 1},
                                    30, 1600, 8) is None
    assert ms._caption_break_reason(
        [a], {"src": "x", "t": 40.0, "speaker": 1}, 30, 1600, 8
    ).startswith("gap=")
    assert ms._caption_break_reason(
        [a], {"src": "x", "t": 1.0, "speaker": 2}, 30, 1600, 8
    ).startswith("speaker ")
    # Sentence count is `_caption_paragraphs`' job, not the line grouping's.
    assert ms._caption_break_reason(
        [a], {"src": "x", "t": 1.0, "speaker": 1}, 30, 1600, 2) is None
    # The chars valve counts only text after the last sentence end.
    long_tail = {"src": "One. " + "x" * 40, "t": 0.0, "speaker": 1}
    assert ms._caption_break_reason(
        [long_tail], {"src": "y", "t": 1.0, "speaker": 1}, 30, 20, 8
    ).startswith("chars=")
    done = {"src": "x" * 40 + ".", "t": 0.0, "speaker": 1}
    assert ms._caption_break_reason(
        [done], {"src": "y", "t": 1.0, "speaker": 1}, 30, 20, 8) is None
    paras = ms._caption_paragraphs(
        [{"src": "The first sentence is here. The second one follows it.",
          "t": 0.0}], 30, 1600, 1)
    assert paras[0][0] is None and paras[1][0].startswith("full(sent=1")
    assert ms._caption_break_reason([a], {"src": "x", "t": 1.0},
                                    0, 1600, 8) == "merge-off"


def test_final_is_logged_with_cut_and_paragraph_inputs(monkeypatch):
    lines = []
    monkeypatch.setattr(ms, "_log", lambda cat, msg: lines.append((cat, msg)))
    eng = ms.LiveCaptionEngine({"live_captions": {"refine": False}},
                               lambda ev: None)
    eng._finalize_segment("Thank you everyone for joining this call",
                          np.zeros(32000, dtype=np.float32))
    finals = [m for c, m in lines if c == "CAPTION" and m.startswith("final ")]
    assert len(finals) == 1
    msg = finals[0]
    assert "seg=1" in msg and "dur=2.0s" in msg and "cut=" in msg
    assert "sent=" in msg and "ends=" in msg and "busy=none" in msg
    assert "「Thank you everyone" in msg


def test_asr_step_stats_logs_slow_steps_with_busy_workers(monkeypatch):
    lines = []
    monkeypatch.setattr(ms, "_log", lambda cat, msg: lines.append((cat, msg)))
    eng = ms.LiveCaptionEngine({"live_captions": {"refine": False}},
                               lambda ev: None)
    eng._mark_busy("refine", True)
    eng._asr_step_stats(0.05)
    eng._asr_step_stats(ms._CAPTION_ASR_SLOW_STEP_SECS + 0.2)
    slow = [m for _, m in lines if m.startswith("asr slow step")]
    assert len(slow) == 1 and "busy=refine=" in slow[0]
    eng._mark_busy("refine", False)
    assert eng._busy_note() == "none"
    # Summary after 30 s, then the window resets.
    eng._asr_stats_at -= 31
    eng._asr_step_stats(0.05)
    stats = [m for _, m in lines if m.startswith("asr stats")]
    assert len(stats) == 1 and "steps=3" in stats[0] and "slow=1" in stats[0]
    assert eng._asr_steps == []


def test_asr_step_stats_tolerates_bare_engine():
    eng = ms.LiveCaptionEngine.__new__(ms.LiveCaptionEngine)
    eng.backlog_secs = lambda: 0.0
    eng._asr_step_stats(1.0)          # must not raise
    assert eng._busy_note() == "none"
    assert eng._queue_wait("mt", 1) == "?"


def test_short_line_without_voice_print_does_not_split_paragraph():
    """Live 2026-12-13 09:12: a 20 s cap cut left "winter." (0.2 s, below
    speaker_id.min_secs) as its own line. It opened a paragraph (spk 1 ->
    None) and the next line opened another (None -> 1)."""
    rows = [{"id": 4, "src": "during the fall and", "t": 0.0, "speaker": 1},
            {"id": 5, "src": "winter.", "t": 0.4, "speaker": None,
             "speaker_pending": False},
            {"id": 6, "src": "Analyses of clinical trials.", "t": 7.0,
             "speaker": 1}]
    assert [len(g) for g in ms._group_caption_rows(rows)] == [3]
    # A real change after the unknown line still splits.
    rows[2]["speaker"] = 2
    assert [len(g) for g in ms._group_caption_rows(rows)] == [2, 1]
    # A channel change always splits, voice print or not.
    rows[2].update(speaker=None, role="mic")
    assert [len(g) for g in ms._group_caption_rows(rows)] == [2, 1]


def test_endpoint_mid_sentence_on_preposition_gets_no_period():
    out = ms._caption_punctuate_en("they can turn into", None, close=True)
    assert not out.endswith(".")


def test_refine_does_not_replace_whole_words_with_different_ones():
    """Live 2026-12-13 09:21: SenseVoice heard "them three" where the stream
    had it right ("the misery"); "the" passed as a truncation of "them" and
    "misery" -> "three" as an ordinary-word substitution."""
    out = ms._merge_en_refine(
        "He argued that refusing joy does nothing to cure the misery in the world.",
        "He argued that refusing joy does nothing to cure them three in the world.")
    assert "cure the misery in the world" in out
    # Real truncations and respellings still get fixed.
    assert ms._merge_en_refine("caused by less expos to natural light.",
                               "caused by less exposure to natural light."
                               ) == "caused by less exposure to natural light."
    assert "maintained" in ms._merge_en_refine(
        "he mained that if suffering exists", "he maintained that if suffering exists")


def test_open_line_drops_model_sentence_end():
    """A 20 s cap cut continues in the next line; the punctuation model can't
    see that and closed "…the world's wonders." | "and squeeze…"."""
    model = lambda t: "we should enjoy the world's wonders."
    out = ms._caption_punctuate_en("we should enjoy the world's wonders", model,
                                   close=False)
    assert not ms._caption_ends_sentence(out)
    # Closed lines keep it; a mark the recognizer itself produced stays too.
    assert ms._caption_punctuate_en("we should enjoy the world's wonders",
                                    model, close=True).endswith(".")
    assert ms._caption_punctuate_en("we should enjoy the world's wonders.",
                                    model, close=False).endswith(".")


class _OptStream:
    def __init__(self, v2=True):
        self.opts = {}
        if v2:
            self.set_option = self.opts.__setitem__


class _OptRec:
    def __init__(self, v2=True):
        self.v2 = v2

    def create_stream(self):
        return _OptStream(self.v2)


def _bare_asr(model_name, lang="", v2=True):
    asr = ms._SherpaCaptionASR.__new__(ms._SherpaCaptionASR)
    asr._rec = _OptRec(v2)
    asr.model_name = model_name
    asr._stream_lang = lang
    return asr


def test_nemotron35_stream_language_is_auto_unless_pinned():
    name = "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-320ms-int8-2026-06-11"
    assert _bare_asr(name)._new_stream().opts == {}
    assert _bare_asr(name, "en")._new_stream().opts == {"language": "en"}
    # Other models never get the option, even when configured.
    other = "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25"
    assert _bare_asr(other, "en")._new_stream().opts == {}


def test_nemotron35_refuses_sherpa_onnx_1x():
    """1.13.4 loads the 3.5 export but decodes it at 14.8 % WER (3.4 % on
    2.0.4): fail loudly instead of captioning badly."""
    name = "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-320ms-int8-2026-06-11"
    with pytest.raises(RuntimeError, match="sherpa-onnx >= 2.0"):
        _bare_asr(name, v2=False)._new_stream()
    _bare_asr("sherpa-onnx-streaming-paraformer-bilingual-zh-en", v2=False)._new_stream()


def test_other_language_session_pipeline_gates():
    """A French / Japanese session: no English-only repairs, no refine or
    review, and translation only through HY-MT, pinned to the target."""
    ja = {"language": "ja", "translate_to": "", "mt_provider": "hymt"}
    assert ms._caption_translate_to(ja) == "zh"
    assert ms._caption_mt_active(ja)
    # Sniffing says "not English" for Japanese and "English" for French —
    # neither may decide whether the line is translated.
    assert ms._caption_mt_wanted("今日は会議です", ja)
    assert ms._caption_mt_wanted("Bonjour à tous", dict(ja, language="fr"))
    assert not ms._caption_mt_active(dict(ja, mt_provider="marian"))
    assert not ms._caption_mt_active(dict(ja, translate_to="off"))
    assert not ms._caption_refine_on(ja)
    assert ms._caption_refine_on({"language": "en", "refine_engine": "sensevoice"})
    assert ms._caption_refine_on({"language": "zh"})


def test_hymt_target_is_forced_for_other_languages():
    calls = []
    mt = ms._HYMTCaptionMT.__new__(ms._HYMTCaptionMT)
    mt._prompt_tpl = mt._context_tpl = "{dst_lang}|{text}"
    mt._hotwords = []
    mt._glossary_max = 12
    mt._complete = lambda prompt: calls.append(prompt) or "译文"
    mt.force_to_zh = True
    mt.translate("Bonjour à tous")
    mt.force_to_zh = False
    mt._complete = lambda prompt: calls.append(prompt) or "Hello"
    mt.translate("今日は会議です")
    assert calls[0].startswith("中文|") and calls[1].startswith("英文|")


def test_engine_pins_mt_direction_by_session_language():
    eng = ms.LiveCaptionEngine.__new__(ms.LiveCaptionEngine)
    eng._lc = {"language": "fr", "translate_to": "zh"}
    eng._mt_split = False
    eng._mt_unit_cache = __import__("collections").OrderedDict()
    eng._mt_prev_units = []
    eng.mt_unit_calls = eng.mt_unit_hits = 0

    class B:
        force_to_zh = None
        seen = []

        def translate(self, text):
            self.seen.append(self.force_to_zh)
            return "x"
    b = B()
    eng._translate_units(b, "Bonjour")
    eng._lc = {"language": "en", "translate_to": "zh"}
    eng._translate_units(b, "Hello")
    assert b.seen == [True, None]

