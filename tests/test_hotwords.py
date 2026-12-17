"""
Tests for the hotword automation (Schemes A+B: rule-based + LLM extraction
merged into config.jsonc's stt.funasr.hotword) and the HY-MT caption MT
backend (Scheme C: llama.cpp + hotword glossary).
Run: pytest tests/
"""

import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import meetingscribe as ms


# ── Scheme A: _extract_hotword_candidates ────────────────────────────────────

# Enough Chinese padding that the text registers as CJK-dominant.
_ZH_PAD = "今天我们开会讨论了很多内容，包括架构设计、成本优化和后续的排期安排。" * 4


class TestExtractHotwordCandidates:
    def test_acronym_camelcase_digit_always_kept(self):
        text = _ZH_PAD + " 我们用 GKE 跑 BigQuery，机型换成 N4D。"
        out = ms._extract_hotword_candidates(text)
        assert "GKE" in out and "BigQuery" in out and "N4D" in out

    def test_stopwords_excluded(self):
        text = _ZH_PAD + " the and with from this that " * 3
        out = ms._extract_hotword_candidates(text)
        assert out == []

    def test_lowercase_needs_repetition_in_cjk_text(self):
        text = _ZH_PAD + " 先建一个 sandbox，然后在 sandbox 里验证。另外提了一次 webhook。"
        out = ms._extract_hotword_candidates(text)
        assert "sandbox" in out        # appears twice
        assert "webhook" not in out    # appears once

    def test_plain_words_skipped_in_english_dominant_text(self):
        text = ("We deployed the sandbox environment and the sandbox works. "
                "The BigQuery cluster on GKE is fine. " * 5)
        out = ms._extract_hotword_candidates(text)
        assert "GKE" in out and "BigQuery" in out
        # English prose: plain lowercase words AND Capitalized-only words
        # are skipped (sentence-initial capitals would be pure noise) —
        # only acronym / mixed-case / digit-bearing tokens qualify.
        assert "sandbox" not in out

    def test_capitalized_single_occurrence_kept_in_cjk_text(self):
        text = _ZH_PAD + " 基础设施统一由 Terraform 管理。"
        assert "Terraform" in ms._extract_hotword_candidates(text)

    def test_ordered_by_frequency(self):
        text = _ZH_PAD + " Kong Kong Kong 网关，GKE GKE，还有 ADK。"
        out = ms._extract_hotword_candidates(text)
        assert out.index("Kong") < out.index("GKE") < out.index("ADK")

    def test_cased_variant_preferred_for_display(self):
        text = _ZH_PAD + " 我们聊 kong 的配置，Kong 的插件，kong 网关。"
        out = ms._extract_hotword_candidates(text)
        assert "Kong" in out

    def test_length_bounds_and_empty(self):
        assert ms._extract_hotword_candidates("") == []
        text = _ZH_PAD + " X " + "A" * 40
        out = ms._extract_hotword_candidates(text)
        assert "X" not in out
        assert all(len(t) <= 32 for t in out)


# ── _merge_hotwords ──────────────────────────────────────────────────────────

class TestMergeHotwords:
    def test_appends_new_preserving_existing_order(self):
        assert ms._merge_hotwords("Kong GKE", ["ADK", "MCP"]) == "Kong GKE ADK MCP"

    def test_dedup_case_insensitive_first_casing_wins(self):
        assert ms._merge_hotwords("Kong", ["kong", "KONG", "GKE"]) == "Kong GKE"

    def test_eviction_drops_oldest_over_cap(self):
        merged = ms._merge_hotwords("w1 w2 w3", ["w4", "w5"], max_count=3)
        assert merged == "w3 w4 w5"

    def test_sanitizes_tokens(self):
        merged = ms._merge_hotwords("", ["Kong,", "（GKE）", "42", "a", "the"])
        assert merged == "Kong GKE"

    def test_zero_cap_means_unlimited(self):
        terms = [f"term{i}" for i in range(150)]
        assert len(ms._merge_hotwords("", terms, max_count=0).split()) == 150


# ── Scheme B: _parse_llm_hotwords ────────────────────────────────────────────

class TestParseLlmHotwords:
    def test_single_line_space_separated(self):
        assert ms._parse_llm_hotwords("Kong GKE API网关") == ["Kong", "GKE", "API网关"]

    def test_tolerates_bullets_and_cjk_separators(self):
        out = ms._parse_llm_hotwords("- Kong, GKE、API网关\n* sandbox；N4D")
        assert out == ["Kong", "GKE", "API网关", "sandbox", "N4D"]

    def test_drops_preamble_line_ending_with_colon(self):
        out = ms._parse_llm_hotwords("以下是提取的热词：\nKong GKE")
        assert out == ["Kong", "GKE"]

    def test_empty_and_whitespace(self):
        assert ms._parse_llm_hotwords("") == []
        assert ms._parse_llm_hotwords("\n  \n") == []

    def test_caps_at_50(self):
        out = ms._parse_llm_hotwords(" ".join(f"term{i}" for i in range(80)))
        assert len(out) == 50


# ── persistence into config.jsonc ────────────────────────────────────────────

_CONFIG_TEMPLATE = """{
  // top comment survives
  "stt": {
    "funasr": {
      // hotword comment survives
      "hotword": "%s"
    }
  }
}
"""


@pytest.fixture
def tmp_config(monkeypatch, tmp_path):
    """Redirect BOTH config files into tmp_path.

    HOTWORD_FILE matters as much as CONFIG_FILE: `_persist_hotwords` writes
    the hotword list, so a test that forgot to redirect it clobbered the
    developer's real hotword.jsonc with two-word test fixtures.
    """
    cfg_file = tmp_path / "config.jsonc"
    cfg_file.write_text(_CONFIG_TEMPLATE % "", encoding="utf-8")
    monkeypatch.setattr(ms, "CONFIG_FILE", cfg_file)
    monkeypatch.setattr(ms, "HOTWORD_FILE", tmp_path / "hotword.jsonc")
    monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path)
    return cfg_file


@pytest.fixture(autouse=True)
def _never_touch_the_real_hotword_file(monkeypatch, tmp_path):
    """Belt and braces: no test in this module may write the repo's own
    hotword.jsonc, whether or not it asked for `tmp_config`."""
    monkeypatch.setattr(ms, "HOTWORD_FILE",
                        tmp_path / "autouse-hotword.jsonc", raising=False)


class TestPersistHotwords:
    def test_writes_to_hotword_file_not_config(self, tmp_config):
        """The list lives in its own gitignored file: it accumulates colleague
        and customer names, which must not land in a version-controlled
        config."""
        cfg = {"stt": {"funasr": {"hotword": "Kong"}}}
        added = ms._persist_hotwords(["GKE", "kong"], cfg)
        assert added == ["GKE"]
        assert ms._load_hotword_file() == "Kong GKE"
        on_disk = json.loads(
            ms._strip_jsonc_comments(tmp_config.read_text(encoding="utf-8")))
        assert on_disk["stt"]["funasr"]["hotword"] == ""     # stays empty
        # runtime cfg updated in place too
        assert cfg["stt"]["funasr"]["hotword"] == "Kong GKE"

    def test_hotword_file_keeps_its_header_comment(self, tmp_config):
        ms._persist_hotwords(["GKE"], {"stt": {"funasr": {"hotword": ""}}})
        text = ms.HOTWORD_FILE.read_text(encoding="utf-8")
        assert text.lstrip().startswith("//")
        assert json.loads(ms._strip_jsonc_comments(text))["hotword"] == "GKE"

    def test_inline_legacy_value_is_migrated_out(self, tmp_config):
        """An existing setup keeps working and gets cleaned up on the next
        extraction, instead of leaving a stale copy in a tracked file."""
        tmp_config.write_text(_CONFIG_TEMPLATE % "OldTerm AnotherTerm",
                              encoding="utf-8")
        cfg = {"stt": {"funasr": {"hotword": "OldTerm AnotherTerm"}}}
        ms._persist_hotwords(["GKE"], cfg)
        assert "OldTerm" in ms._load_hotword_file()
        on_disk = json.loads(
            ms._strip_jsonc_comments(tmp_config.read_text(encoding="utf-8")))
        assert on_disk["stt"]["funasr"]["hotword"] == ""
        assert "// hotword comment survives" in tmp_config.read_text(encoding="utf-8")

    def test_no_change_returns_empty_and_leaves_file(self, tmp_config):
        before = tmp_config.read_text(encoding="utf-8")
        cfg = {"stt": {"funasr": {"hotword": "Kong GKE"}}}
        assert ms._persist_hotwords(["kong", "GKE"], cfg) == []
        assert tmp_config.read_text(encoding="utf-8") == before

    def test_hand_edit_made_while_running_is_not_overwritten(self, tmp_config):
        """「编辑热词表」 opens hotword.jsonc while the app keeps running. The
        next automatic update used to write the in-memory list back over the
        file, silently undoing the user's deletion."""
        ms._persist_hotwords(["GKE", "Junkterm"], {"stt": {"funasr": {"hotword": ""}}})
        cfg = {"stt": {"funasr": {"hotword": "GKE Junkterm"}}}   # app's copy
        ms._save_hotword_file("GKE")                              # user deletes one
        ms._persist_hotwords(["BigQuery"], cfg)
        assert ms._load_hotword_file() == "GKE BigQuery"
        assert cfg["stt"]["funasr"]["hotword"] == "GKE BigQuery"

    def test_apply_hotword_file_picks_up_edits(self, tmp_config):
        cfg = {"stt": {"funasr": {"hotword": "Old", "hotword_phrases": ["Cloud SQL"]}}}
        ms._save_hotword_file("New Terms")
        ms._apply_hotword_file(cfg)
        assert cfg["stt"]["funasr"]["hotword"] == "New Terms"
        assert "hotword_phrases" not in cfg["stt"]["funasr"]

    def test_apply_hotword_file_keeps_inline_list_when_file_empty(self, tmp_config):
        cfg = {"stt": {"funasr": {"hotword": "Legacy"}}}
        ms._apply_hotword_file(cfg)          # no file at all
        assert cfg["stt"]["funasr"]["hotword"] == "Legacy"

    def test_cap_enforced_on_persist(self, tmp_config):
        cfg = {"stt": {"funasr": {"hotword": "w1 w2"}}}
        ms._persist_hotwords(["w3", "w4"], cfg, max_count=3)
        assert cfg["stt"]["funasr"]["hotword"] == "w2 w3 w4"


class TestAutoUpdateHotwords:
    def test_rule_plus_llm_merged(self, tmp_config, monkeypatch):
        monkeypatch.setattr(ms, "_llm_run", lambda *a, **k: "API网关 灰度发布")
        cfg = {"stt": {"funasr": {"hotword": ""}}}
        transcript = _ZH_PAD + " 我们在 GKE 上部署，GKE 的配置由 Terraform 管理。"
        added = ms._auto_update_hotwords(transcript, "claude", cfg)
        merged = cfg["stt"]["funasr"]["hotword"].split()
        assert "GKE" in merged and "API网关" in merged and "灰度发布" in merged
        assert set(added) == set(merged)

    def test_disabled_is_noop(self, tmp_config, monkeypatch):
        monkeypatch.setattr(
            ms, "_llm_run",
            lambda *a, **k: pytest.fail("llm must not run when disabled"))
        cfg = {"hotwords": {"auto_update": False},
               "stt": {"funasr": {"hotword": ""}}}
        assert ms._auto_update_hotwords("GKE GKE " + _ZH_PAD, "claude", cfg) == []
        assert cfg["stt"]["funasr"]["hotword"] == ""

    def test_llm_failure_keeps_rule_terms(self, tmp_config, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("cli exploded")
        monkeypatch.setattr(ms, "_llm_run", boom)
        cfg = {"stt": {"funasr": {"hotword": ""}}}
        transcript = _ZH_PAD + " 迁移到 N4D 机型，N4D 的成本更低。"
        added = ms._auto_update_hotwords(transcript, "claude", cfg)
        assert "N4D" in added

    def test_never_raises(self, tmp_config, monkeypatch):
        monkeypatch.setattr(ms, "_persist_hotwords",
                            lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
        assert ms._auto_update_hotwords("GKE GKE " + _ZH_PAD, "claude",
                                        {"stt": {"funasr": {}}}) == []


# ── Scheme C: llama.cpp caption MT (_HYMTCaptionMT) ──────────────────────────

class _FakeLlama:
    def __init__(self, **kwargs):
        self.kwargs = kwargs          # constructor kwargs (n_gpu_layers, …)
        self.prompts = []
        self.call_kwargs = []         # per-completion kwargs (grammar, …)

    def create_chat_completion(self, messages, **kwargs):
        self.prompts.append(messages[0]["content"])
        self.call_kwargs.append(kwargs)
        return {"choices": [{"message": {"content": "  TRANSLATED  "}}]}


@pytest.fixture
def fake_llama(monkeypatch, tmp_path):
    mod = types.ModuleType("llama_cpp")
    mod.Llama = _FakeLlama
    monkeypatch.setitem(sys.modules, "llama_cpp", mod)
    gguf = tmp_path / "fake.gguf"
    gguf.write_bytes(b"GGUF")
    return gguf


@pytest.fixture(autouse=True)
def clear_backend_cache():
    ms._caption_backend_cache.clear()
    yield
    ms._caption_backend_cache.clear()


def _hymt(fake_llama, hotword="", phrases=None):
    lc = {"hymt": {"model_path": str(fake_llama)}}
    return ms._HYMTCaptionMT({}, lc, hotword=hotword, phrases=phrases)


class TestHYMTCaptionMT:
    def test_gpu_offload_enabled_by_default(self, fake_llama):
        assert _hymt(fake_llama)._llm.kwargs["n_gpu_layers"] == -1

    def test_en_to_zh_uses_model_card_template(self, fake_llama):
        mt = _hymt(fake_llama)
        assert mt.translate("let's review the deployment plan") == "TRANSLATED"
        prompt = mt._llm.prompts[0]
        assert prompt.startswith("将以下文本翻译为中文")
        assert prompt.rstrip().endswith("let's review the deployment plan")

    def test_zh_to_en_direction(self, fake_llama):
        mt = _hymt(fake_llama)
        mt.translate("我们今天讨论架构方案")
        assert "翻译为英文" in mt._llm.prompts[0]

    def test_greedy_with_card_repetition_penalty(self, fake_llama):
        mt = _hymt(fake_llama)
        mt.translate("hello there")
        kw = mt._llm.call_kwargs[-1]
        assert kw["temperature"] == 0.0 and kw["repeat_penalty"] == 1.05
        assert "grammar" not in kw

    def test_terminology_block_maps_hits_to_themselves(self, fake_llama):
        mt = _hymt(fake_llama, hotword="BigQuery GKE", phrases=["Cloud SQL"])
        mt.translate("we moved it from cloud sql to BigQuery")
        prompt = mt._llm.prompts[0]
        assert prompt.startswith("参考下面的翻译：")
        assert "BigQuery 翻译成 BigQuery" in prompt
        assert "Cloud SQL 翻译成 Cloud SQL" in prompt
        assert "GKE" not in prompt     # not in the line → not in the block

    def test_plain_words_not_pinned_on_english_lines(self, fake_llama):
        # Mined from Chinese meetings, where an English word IS a term; on an
        # English line pinning it stops the translation.
        mt = _hymt(fake_llama, hotword="support release Yeah GKE K8s")
        mt.translate("Yeah support will release it on GKE and K8s")
        prompt = mt._llm.prompts[0]
        assert "GKE 翻译成 GKE" in prompt and "K8s 翻译成 K8s" in prompt
        for w in ("support", "release", "Yeah"):
            assert f"{w} 翻译成" not in prompt

    def test_plain_words_still_pinned_on_chinese_lines(self, fake_llama):
        mt = _hymt(fake_llama, hotword="release")
        mt.translate("这个版本下周 release 到生产环境")
        assert "release 翻译成 release" in mt._llm.prompts[0]

    def test_word_boundary_matching(self, fake_llama):
        mt = _hymt(fake_llama, hotword="CU AI")
        mt.translate("the customer wants to maintain it")
        assert "参考下面的翻译" not in mt._llm.prompts[0]

    def test_no_terminology_block_without_hits(self, fake_llama):
        mt = _hymt(fake_llama, hotword="BigQuery")
        mt.translate("nothing relevant here")
        assert "参考下面的翻译" not in mt._llm.prompts[0]

    def test_context_uses_contextual_template(self, fake_llama):
        mt = _hymt(fake_llama)
        mt.translate("and then we ship it", context=["We fixed the bug."])
        prompt = mt._llm.prompts[0]
        assert prompt.startswith("We fixed the bug.\n参考上面的信息")
        assert prompt.rstrip().endswith("and then we ship it")

    def test_no_context_uses_plain_template(self, fake_llama):
        mt = _hymt(fake_llama)
        mt.translate("and then we ship it", context=[])
        assert mt._llm.prompts[0].startswith("将以下文本翻译为中文")

    def test_placeholder_in_caption_text_not_expanded(self, fake_llama):
        mt = _hymt(fake_llama)
        mt.translate("literally {text} here", context=["said {context} once"])
        prompt = mt._llm.prompts[0]
        assert "said {context} once" in prompt
        assert prompt.rstrip().endswith("literally {text} here")

    def test_context_lines_default_off(self, fake_llama):
        assert _hymt(fake_llama).context_lines == 0

    def test_missing_model_path_uses_downloaded_model(
            self, fake_llama, tmp_path, monkeypatch):
        """A hand-set model_path that is gone (file moved or deleted) must not
        leave captions untranslated: the auto-managed model is used instead."""
        calls = []
        monkeypatch.setattr(ms, "_ensure_mt_gguf",
                            lambda *a, **k: calls.append(k) or fake_llama)
        lc = {"hymt": {"model_path": str(tmp_path / "nope.gguf")}}
        mt = ms._HYMTCaptionMT({}, lc)
        assert mt._llm.kwargs["model_path"] == str(fake_llama)
        assert calls and calls[0]["refresh"] is False

    def test_load_error_is_typed_and_says_whose_file(
            self, fake_llama, monkeypatch):
        class _Broken:
            def __init__(self, **kw):
                raise ValueError("Failed to load model from file")
        sys.modules["llama_cpp"].Llama = _Broken
        with pytest.raises(ms._MTModelLoadError) as user:
            _hymt(fake_llama)                       # hymt.model_path set
        assert user.value.auto_managed is False
        monkeypatch.setattr(ms, "_ensure_mt_gguf", lambda *a, **k: fake_llama)
        with pytest.raises(ms._MTModelLoadError) as ours:
            ms._HYMTCaptionMT({}, {"hymt": {}})
        assert ours.value.auto_managed is True

    def test_engine_selects_and_caches_hymt(self, fake_llama):
        cfg = {"live_captions": {"mt_provider": "hymt",
                                 "hymt": {"model_path": str(fake_llama)}}}
        eng = ms.LiveCaptionEngine(cfg, lambda ev: None)
        b1 = eng._load_mt_backend()
        assert isinstance(b1, ms._HYMTCaptionMT)
        assert eng._load_mt_backend() is b1

    def test_engine_without_llama_cpp_raises_without_retrying(
            self, monkeypatch, tmp_path):
        """No opus-mt fallback any more (1.0.3): a missing llama-cpp-python is
        reported, and retrying cannot fix it, so there is exactly one try."""
        monkeypatch.setitem(sys.modules, "llama_cpp", None)
        tries = []
        real = ms._HYMTCaptionMT

        def counting(*a, **k):
            tries.append(1)
            return real(*a, **k)
        monkeypatch.setattr(ms, "_HYMTCaptionMT", counting)
        cfg = {"live_captions": {"mt_provider": "hymt",
                                 "hymt": {"model_path": str(tmp_path / "x")}}}
        eng = ms.LiveCaptionEngine(cfg, lambda ev: None)
        with pytest.raises(RuntimeError, match="llama-cpp-python"):
            eng._load_mt_backend()
        assert len(tries) == 1


class TestLoadMtBackendHymt:
    def _engine(self, fake_llama, hotword="Kong"):
        cfg = {
            "live_captions": {"mt_provider": "hymt",
                              "hymt": {"model_path": str(fake_llama)}},
            "stt": {"funasr": {"hotword": hotword}},
        }
        return ms.LiveCaptionEngine(cfg, lambda ev: None)

    def test_selects_hymt_backend(self, fake_llama):
        backend = self._engine(fake_llama)._load_mt_backend()
        assert isinstance(backend, ms._HYMTCaptionMT)
        assert backend._hotwords == ["Kong"]

    def test_cached_backend_gets_hotword_refresh(self, fake_llama):
        first = self._engine(fake_llama, hotword="Kong")._load_mt_backend()
        second = self._engine(fake_llama, hotword="Kong GKE")._load_mt_backend()
        assert second is first
        assert second._hotwords == ["Kong", "GKE"]

    def test_retries_then_succeeds(self, monkeypatch):
        tries = []
        ok = types.SimpleNamespace(set_hotword=lambda *a: None)

        def flaky(*a, **k):
            tries.append(k.get("refresh_model"))
            if len(tries) < 3:
                raise RuntimeError("Metal busy")
            return ok
        monkeypatch.setattr(ms, "_HYMTCaptionMT", flaky)
        eng = ms.LiveCaptionEngine({"live_captions": {}}, lambda ev: None)
        assert eng._load_mt_backend() is ok
        assert tries == [False, False, False]   # not a file problem: no refresh
        assert ms._caption_backend_cache[("mt", "hymt")] is ok

    def test_second_load_failure_of_our_file_downloads_it_again(self, monkeypatch):
        tries = []
        ok = types.SimpleNamespace(set_hotword=lambda *a: None)

        def broken_file(*a, **k):
            tries.append(k.get("refresh_model"))
            if not k.get("refresh_model"):
                raise ms._MTModelLoadError("bad gguf", auto_managed=True)
            return ok
        monkeypatch.setattr(ms, "_HYMTCaptionMT", broken_file)
        assert ms._load_mt_backend({}, {}) is ok
        assert tries == [False, False, True]

    def test_user_model_file_is_never_replaced(self, monkeypatch):
        tries = []

        def broken(*a, **k):
            tries.append(k.get("refresh_model"))
            raise ms._MTModelLoadError("bad gguf", auto_managed=False)
        monkeypatch.setattr(ms, "_HYMTCaptionMT", broken)
        with pytest.raises(RuntimeError, match="已尝试 3 次"):
            ms._load_mt_backend({}, {})
        assert tries == [False, False, False]

    def test_failure_is_remembered_then_retried(self, monkeypatch):
        """After a failed round callers get the error back for a minute
        (each round may be a 1.35 GB download); the Translate view's button
        forces a new round, and after the minute anyone may try again."""
        tries = []

        def boom(*a, **k):
            tries.append(1)
            raise RuntimeError("no network")
        monkeypatch.setattr(ms, "_HYMTCaptionMT", boom)
        with pytest.raises(RuntimeError):
            ms._load_mt_backend({}, {})
        assert len(tries) == 3
        with pytest.raises(RuntimeError, match="no network"):
            ms._load_mt_backend({}, {})
        assert len(tries) == 3                       # cached failure
        with pytest.raises(RuntimeError):
            ms._load_mt_backend({}, {}, force=True)
        assert len(tries) == 6
        ms._mt_load_failure["at"] -= ms._MT_LOAD_RETRY_SECS + 1
        with pytest.raises(RuntimeError):
            ms._load_mt_backend({}, {})
        assert len(tries) == 9

    def test_retired_providers_load_hymt(self, fake_llama):
        """marian / default / opus / opus-mt (removed with torch in 1.0.3)."""
        for name in ("marian", "default", "opus", "opus-mt"):
            ms._caption_backend_cache.clear()
            eng = ms.LiveCaptionEngine(
                {"live_captions": {"mt_provider": name,
                                   "hymt": {"model_path": str(fake_llama)}}},
                lambda ev: None)
            assert isinstance(eng._load_mt_backend(), ms._HYMTCaptionMT)


# ── backfill CLI (`hotwords` subcommand body) ────────────────────────────────

class TestCmdHotwordsBody:
    def test_rule_only_backfill(self, tmp_config, monkeypatch, tmp_path):
        rec = tmp_path / "recordings"
        rec.mkdir()
        (rec / "20260101_090000.polish.txt").write_text(
            _ZH_PAD + " 我们在 GKE 上部署，GKE 由 Terraform 管理。",
            encoding="utf-8")
        cfg = {"stt": {"funasr": {"hotword": ""}}}
        args = types.SimpleNamespace(no_llm=True, show=False)
        ms._cmd_hotwords_body(args, cfg)
        merged = cfg["stt"]["funasr"]["hotword"].split()
        assert "GKE" in merged and "Terraform" in merged
        assert ms._load_hotword_file() == cfg["stt"]["funasr"]["hotword"]

    def test_show_does_not_write(self, tmp_config):
        before = tmp_config.read_text(encoding="utf-8")
        cfg = {"stt": {"funasr": {"hotword": "Kong"}}}
        ms._cmd_hotwords_body(types.SimpleNamespace(no_llm=False, show=True), cfg)
        assert tmp_config.read_text(encoding="utf-8") == before


# ── prompt parity (project rule: config.jsonc mirrors _PROMPT_DEFAULTS) ─────

class TestPromptParity:
    @pytest.mark.parametrize(
        "key", ["polish", "hotwords_extract",
                "caption_mt_hymt", "caption_mt_hymt_context"])
    def test_config_jsonc_matches_defaults(self, key):
        repo_cfg = Path(ms.__file__).parent / "config.jsonc"
        cfg = json.loads(
            ms._strip_jsonc_comments(repo_cfg.read_text(encoding="utf-8")))
        assert ms._resolve_prompt(cfg, key).rstrip() == \
            ms._PROMPT_DEFAULTS[key].rstrip()

    def test_hotwords_extract_has_transcript_token(self):
        assert "{transcript}" in ms._resolve_prompt({}, "hotwords_extract")

    def test_caption_mt_hymt_has_its_placeholders(self):
        tpl = ms._resolve_prompt({}, "caption_mt_hymt")
        for token in ("{dst_lang}", "{glossary}", "{text}"):
            assert token in tpl

    @pytest.mark.parametrize("mode", ["meeting", "interview", "sharing"])
    @pytest.mark.parametrize("key", ["notes_zh", "notes_en"])
    def test_notes_config_jsonc_matches_defaults(self, mode, key):
        repo_cfg = Path(ms.__file__).parent / "config.jsonc"
        cfg = json.loads(
            ms._strip_jsonc_comments(repo_cfg.read_text(encoding="utf-8")))
        assert ms._resolve_prompt(cfg, key, mode=mode).rstrip() == \
            ms._PROMPT_DEFAULTS[mode][key].rstrip()

    def test_polish_has_hotwords_placeholder(self):
        assert "{hotwords}" in ms._resolve_prompt({}, "polish")

    @pytest.mark.parametrize("mode", ["meeting", "interview", "sharing"])
    @pytest.mark.parametrize("key", ["notes_zh", "notes_en"])
    def test_notes_have_hotwords_placeholder(self, mode, key):
        # The notes step is what turns polish's 【？】 markers into the final
        # deliverable; without the glossary it cannot resolve them and copies
        # every marker through (measured: 57 of them in one sharing summary,
        # most on terms that were sitting in this table).
        assert "{hotwords}" in ms._resolve_prompt({}, key, mode=mode)


class TestGenerateNotesSubstitution:
    """`generate_notes` fills both placeholders before calling the LLM."""

    def _capture(self, monkeypatch):
        seen: list = []
        monkeypatch.setattr(ms, "_llm_run",
                            lambda prompt, *a, **kw: seen.append(prompt) or "")
        return seen

    def test_hotwords_and_transcript_substituted(self, monkeypatch):
        seen = self._capture(monkeypatch)
        cfg = {"stt": {"funasr": {"hotword": "SaaS CockroachDB"}}}
        ms.generate_notes("会议内容", "claude", cfg, mode="sharing")
        assert len(seen) == 2                       # zh + en
        for prompt in seen:
            assert "{hotwords}" not in prompt
            assert "{transcript}" not in prompt
            assert "SaaS、CockroachDB" in prompt
            assert "会议内容" in prompt

    def test_empty_hotword_table_renders_placeholder_text(self, monkeypatch):
        seen = self._capture(monkeypatch)
        ms.generate_notes("t", "claude", {}, mode="meeting")
        assert all("{hotwords}" not in p and "（无）" in p for p in seen)

    def test_transcript_saying_hotwords_does_not_pull_in_the_table(
            self, monkeypatch):
        # Substitution order is glossary-then-transcript, so untrusted ASR
        # text cannot expand a placeholder of its own.
        seen = self._capture(monkeypatch)
        cfg = {"stt": {"funasr": {"hotword": "SecretTerm"}}}
        ms.generate_notes("他说了 {hotwords} 这个词", "claude", cfg,
                          mode="meeting")
        assert all(p.count("SecretTerm") == 1 for p in seen)


class TestCloseCaptionLlmBackends:
    def test_waits_for_inflight_call_before_closing(self, monkeypatch):
        import threading
        import time as _time
        order = []

        class _LLM:
            def close(self):
                order.append("close")

        backend = types.SimpleNamespace(_llm=_LLM(), _llm_lock=threading.Lock())
        monkeypatch.setitem(ms._caption_backend_cache, ("mt", "hymt"), backend)

        def worker():
            with backend._llm_lock:
                _time.sleep(0.3)
                order.append("decode done")

        t = threading.Thread(target=worker)
        t.start()
        _time.sleep(0.05)
        ms._close_caption_llm_backends()
        t.join()
        assert order == ["decode done", "close"]
        assert backend._llm_lock.locked()      # stays held after close

    def test_backend_without_llm_is_skipped(self, monkeypatch):
        monkeypatch.setitem(ms._caption_backend_cache, ("asr", "sherpa"), object())
        ms._close_caption_llm_backends()       # must not raise

    def test_second_close_does_not_wait_on_held_lock(self, monkeypatch):
        """The GUI closes before quit(), then atexit may run it again: the
        closed backend must be gone, not waited on for 10 s."""
        import threading
        import time as _time

        class _LLM:
            def close(self):
                pass

        backend = types.SimpleNamespace(_llm=_LLM(), _llm_lock=threading.Lock())
        monkeypatch.setattr(ms, "_caption_backend_cache",
                            {("mt", "hymt"): backend, ("asr", "sherpa"): object()})
        assert ms._close_caption_llm_backends() == 1
        assert ("mt", "hymt") not in ms._caption_backend_cache
        assert ("asr", "sherpa") in ms._caption_backend_cache
        t0 = _time.time()
        assert ms._close_caption_llm_backends() == 0
        assert _time.time() - t0 < 1.0


class TestReleaseCaptionModels:
    """Idle release frees only llama.cpp backends (see the docstring for the
    measurements behind that)."""

    def _llm_backend(self, order):
        import threading

        class _LLM:
            def close(self):
                order.append("close")

        return types.SimpleNamespace(_llm=_LLM(), _llm_lock=threading.Lock())

    def test_frees_llm_keeps_recognizer(self, monkeypatch):
        order = []
        llm, asr = self._llm_backend(order), object()
        monkeypatch.setattr(ms, "_caption_backend_cache",
                            {("mt", "hymt"): llm, ("asr", "x"): asr})
        assert ms._release_caption_models() == ["SimpleNamespace"]
        assert order == ["close"]
        assert ms._caption_backend_cache == {("asr", "x"): asr}

    def test_busy_model_is_kept_for_next_round(self, monkeypatch):
        order = []
        llm = self._llm_backend(order)
        llm._llm_lock.acquire()                 # a decode is in flight
        monkeypatch.setattr(ms, "_caption_backend_cache", {("mt", "hymt"): llm})
        assert ms._release_caption_models() == []
        assert order == [] and ("mt", "hymt") in ms._caption_backend_cache


class TestConfigSaveKeepsHotwordsOut:
    """GUI preference saves pass the RUNTIME cfg, which carries the hotword
    list merged in from gitignored hotword.jsonc — it must never land in the
    tracked config.jsonc."""

    def test_in_place_save_leaves_hotword_alone(self, tmp_path, monkeypatch):
        cfg_file = tmp_path / "config.jsonc"
        cfg_file.write_text(
            '{\n  "live_captions": {\n    "language": "en"\n  },\n'
            '  "stt": {\n    "funasr": {\n      "hotword": ""\n    }\n  }\n}\n',
            encoding="utf-8")
        monkeypatch.setattr(ms, "CONFIG_FILE", cfg_file)
        runtime = {"live_captions": {"language": "zh"},
                   "stt": {"funasr": {"hotword": "李雷 韩梅梅",
                                      "hotword_phrases": ["Cloud SQL"]}}}
        assert ms._save_config_preserving_comments(runtime)
        text = cfg_file.read_text(encoding="utf-8")
        assert '"language": "zh"' in text
        assert "李雷" not in text and "Cloud SQL" not in text
        assert runtime["stt"]["funasr"]["hotword"] == "李雷 韩梅梅"   # caller untouched

    def test_fallback_dump_blanks_hotword(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path)
        monkeypatch.setattr(ms, "CONFIG_FILE", tmp_path / "config.jsonc")
        ms.save_config({"stt": {"funasr": {"hotword": "李雷",
                                           "hotword_phrases": ["Cloud SQL"]}}})
        text = (tmp_path / "config.jsonc").read_text(encoding="utf-8")
        assert "李雷" not in text and "hotword_phrases" not in text
