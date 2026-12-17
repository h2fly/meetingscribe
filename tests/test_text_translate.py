"""Translate view: free-text zh ⇄ en on top of the caption MT backends."""
import sys
import threading
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import meetingscribe as ms  # noqa: E402


def _fake(unit: str, to_zh=None) -> str:
    # Starts with a letter, like a real reply, so the joiner's spacing rules
    # see what they would in production.
    return f"T:{unit}"


class TestTranslateText:
    def test_auto_translates_every_sentence(self):
        out = ms.translate_text("Hello world. This is a test.", "auto", _fake)
        assert out == "T:Hello world. T:This is a test."

    def test_keeps_line_breaks_blank_lines_and_indent(self):
        src = "第一段。\n\n  - 第二行。\n最后一行"
        out = ms.translate_text(src, "auto", _fake)
        assert out.split("\n") == ["T:第一段。", "", "  - T:第二行。", "T:最后一行"]

    def test_target_zh_leaves_chinese_sentences_alone(self):
        out = ms.translate_text("Hello world. 我们明天开会。", "zh", _fake)
        assert out == "T:Hello world.我们明天开会。"

    def test_target_en_leaves_english_sentences_alone(self):
        out = ms.translate_text("Hello world. 我们明天开会。", "en", _fake)
        assert out == "Hello world. T:我们明天开会。"

    def test_nothing_to_translate_returns_input(self):
        calls = []
        out = ms.translate_text("Already English.", "en",
                                lambda u, **_: calls.append(u) or u)
        assert out == "Already English." and calls == []

    def test_empty_reply_keeps_source(self):
        assert ms.translate_text("你好。", "auto", lambda u, **_: "  ") == "你好。"

    def test_progress_counts_only_translated_units(self):
        seen = []
        ms.translate_text("A sentence here. 中文句子。 Another one here.", "zh",
                          _fake, on_progress=lambda d, n: seen.append((d, n)))
        assert seen == [(1, 2), (2, 2)]

    def test_cancel_stops_early(self):
        calls = []
        stop = threading.Event()

        def fn(u, **_):
            calls.append(u)
            stop.set()
            return u

        ms.translate_text("One here. Two here. Three here.", "auto", fn,
                          cancelled=stop.is_set)
        assert len(calls) == 1

    # The screenshot case: an English-heavy header in a mostly Chinese note.
    MIXED = ("【规则1】Felicitas Ludwig (Google) – Re: S3NS evaluation: "
             "follow-up on service coverage and roadmap – 收到时间 12-17 02:12"
             "（北京时间），目前未读。\n"
             "从预览看，她确认收到了你的问题清单，正在和产品团队核对 Spanner、"
             "Cloud Tasks 等服务的 roadmap，还不是正式答复，暂时不需要你回复。")

    def test_auto_picks_one_direction_for_the_whole_text(self):
        dirs = []
        ms.translate_text(self.MIXED, "auto",
                          lambda u, to_zh=None: dirs.append(to_zh) or "x")
        # Both lines go to English — the header line too, though English
        # letters outnumber its Chinese characters.
        assert dirs and set(dirs) == {False}

    def test_into_english_translates_any_unit_with_chinese(self):
        seen = []
        ms.translate_text(self.MIXED, "en",
                          lambda u, **_: seen.append(u) or "x")
        assert any("Felicitas" in u for u in seen)

    def test_auto_english_text_goes_to_chinese(self):
        dirs = []
        ms.translate_text("We sync on Spanner tomorrow. 预算 is pending.", "auto",
                          lambda u, to_zh=None: dirs.append(to_zh) or "x")
        assert set(dirs) == {True}

    def test_into_chinese_leaves_chinese_with_english_terms(self):
        calls = []
        ms.translate_text("从预览看，她正在和产品团队核对 Spanner 的进度。", "zh",
                          lambda u, **_: calls.append(u) or "x")
        assert calls == []

    def test_unknown_target_rejected(self):
        with pytest.raises(ValueError):
            ms.translate_text("x", "fr", _fake)


class TestTextMtUnits:
    def test_long_sentence_split_at_clauses(self):
        sent = "，".join(["这是一个比较长的分句内容"] * 30) + "。"
        units = ms._text_mt_units(sent)
        assert len(units) > 1
        assert "".join(units) == sent
        assert all(ms._caption_unit_weight(u) <= ms._TEXT_MT_MAX_UNIT_WEIGHT
                   for u in units)

    def test_short_sentences_not_merged(self):
        assert ms._text_mt_units("Yes. 好的。") == ["Yes.", "好的。"]


class TestSharedMtBackend:
    def test_engine_and_module_loader_share_the_cache(self, monkeypatch):
        sentinel = object()
        sentinel = types.SimpleNamespace(set_hotword=lambda *a: None)
        monkeypatch.setitem(ms._caption_backend_cache, ("mt", "hymt"), sentinel)
        cfg = {"live_captions": {"mt_provider": "hymt"}}
        lc = ms._deep_merge(ms.DEFAULT_CONFIG["live_captions"], cfg["live_captions"])
        assert ms._load_mt_backend(cfg, lc) is sentinel
        eng = ms.LiveCaptionEngine(cfg, lambda ev: None)
        assert eng._load_mt_backend() is sentinel


class TestListMarkers:
    @pytest.mark.parametrize("line,head", [
        ("• Archive idle channels.", "• "),
        ("•我们会清理。", "•"),
        ("- item one.", "- "),
        ("  2. second.", "  2. "),
        ("3、第三项。", "3、"),
        ("(1) first.", "(1) "),
        ("b) second.", "b) "),
    ])
    def test_marker_kept_out_of_the_model(self, line, head):
        seen = []
        out = ms.translate_text(line, "auto", lambda u, **_: seen.append(u) or f"T:{u}")
        assert out.startswith(head)
        assert all(not u.startswith(head.strip()) for u in seen)

    @pytest.mark.parametrize("line", ["-5% this week.", "3.5 GB used.",
                                      "e.g. this one.", "•"])
    def test_not_a_marker(self, line):
        m = ms._LIST_MARKER_RE.match(line)
        assert m is None or m.end() >= len(line.rstrip())


class TestOcrLinesToText:
    # (text, x, top, width, height), normalised, origin top-left
    def test_wrapped_lines_join_and_bullets_split(self):
        lines = [
            ("Goal", 0.04, 0.11, 0.07, 0.07),
            ("Make Slack easier to navigate by archiving inactive channels and", 0.04, 0.26, 0.86, 0.10),
            ("consolidating overlapping ones before the end of the year, so new", 0.04, 0.36, 0.87, 0.10),
            ("joiners can find the right place quickly.", 0.04, 0.47, 0.52, 0.08),
            ("● The auto-archive bot archives public channels idle for 30 days.", 0.09, 0.61, 0.87, 0.12),
            ("Private channels are out of scope.", 0.12, 0.73, 0.45, 0.09),
            ("•我们会在11月20日前完成第一轮清理。", 0.09, 0.81, 0.56, 0.12),
        ]
        assert ms._ocr_lines_to_text(lines).split("\n") == [
            "Goal",
            "Make Slack easier to navigate by archiving inactive channels and "
            "consolidating overlapping ones before the end of the year, so new "
            "joiners can find the right place quickly.",
            "● The auto-archive bot archives public channels idle for 30 days. "
            "Private channels are out of scope.",
            "•我们会在11月20日前完成第一轮清理。",
        ]

    def test_short_line_is_not_joined_and_big_gap_adds_blank_line(self):
        lines = [
            ("Title", 0.05, 0.05, 0.2, 0.05),
            ("A full width line of text that reaches the right edge here", 0.05, 0.30, 0.9, 0.05),
            ("next paragraph", 0.05, 0.36, 0.3, 0.05),
        ]
        assert ms._ocr_lines_to_text(lines) == (
            "Title\n\nA full width line of text that reaches the right edge here next paragraph")

    def test_cjk_wrap_joins_without_space(self):
        lines = [("这是一段很长的中文文字，在图片右边换行了，所以", 0.05, 0.1, 0.9, 0.05),
                 ("这里是同一句话的后半部分。", 0.05, 0.16, 0.5, 0.05)]
        assert ms._ocr_lines_to_text(lines) == (
            "这是一段很长的中文文字，在图片右边换行了，所以这里是同一句话的后半部分。")

    def test_empty(self):
        assert ms._ocr_lines_to_text([]) == ""


class TestOcrTextSpan:
    """Removing a pasted image also removes the text its OCR inserted —
    only while that text is still there, once, unchanged."""

    def test_takes_the_paragraph_break_in_front(self):
        doc = "typed first\nfrom the image"
        assert ms._ocr_text_span(doc, "from the image") == (11, len(doc))

    def test_takes_a_blank_line_in_front(self):
        doc = "image one\n\nimage two"
        start, end = ms._ocr_text_span(doc, "image two")
        assert doc[:start] + doc[end:] == "image one"

    def test_first_paragraph_takes_the_break_after_it(self):
        doc = "from the image\n\nsecond image"
        start, end = ms._ocr_text_span(doc, "from the image")
        assert doc[:start] + doc[end:] == "second image"

    def test_whole_document(self):
        assert ms._ocr_text_span("only", "only") == (0, 4)

    def test_edited_text_is_left_alone(self):
        assert ms._ocr_text_span("from the IMAGE, edited", "from the image") is None

    def test_ambiguous_text_is_left_alone(self):
        assert ms._ocr_text_span("dup\ndup", "dup") is None

    def test_image_without_text(self):
        assert ms._ocr_text_span("anything", "") is None

    def test_utf16_positions(self):
        # Qt positions count UTF-16 units: an emoji is two.
        assert ms._utf16_len("a😀b") == 4
        assert ms._utf16_len("中文") == 2
