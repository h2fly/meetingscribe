"""A model's reasoning leaking into its answer, and readable LLM failures."""
import pytest

import meetingscribe as ms

CFG = {"llm_fallback": ["codex"], "llm_timeout": 60,
       "llm": {"claude": {"type": "claude-cli"}, "codex": {"type": "codex-cli"}}}


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(ms, "_LLM_PROVIDER_STATE_FILE", tmp_path / ".llm-provider-state.json")
    monkeypatch.setattr(ms, "_llm_select_provider", lambda name, cfg: (name, False))


def test_closed_block_removed():
    clean, unclosed = ms._strip_leaked_reasoning(
        "说话人1：好。\n\n<thinking>\nThis is a transcript cleanup task.\n</thinking>\n\n说话人2：对。")
    assert clean == "说话人1：好。\n\n说话人2：对。" and not unclosed


def test_think_variant_and_case():
    clean, unclosed = ms._strip_leaked_reasoning("<Think>x</Think>正文")
    assert clean == "正文" and not unclosed


def test_unclosed_detected():
    # the real incident: an opening tag, no end
    _, unclosed = ms._strip_leaked_reasoning("正文\n<thinking>\nNeed to interpret.\n正文二")
    assert unclosed


def test_plain_text_untouched():
    t = "我们讨论了 thinking 的方式，以及 <b>标签</b>。"
    assert ms._strip_leaked_reasoning(t) == (t, False)


def test_run_strips_closed_block(monkeypatch):
    monkeypatch.setattr(ms, "_llm_call_one",
                        lambda *a, **k: "<thinking>plan</thinking>校对后的文本")
    assert ms._llm_run("p", "claude", CFG, "校对[块1]") == "校对后的文本"


def test_run_retries_unclosed_then_succeeds(monkeypatch):
    replies = iter(["<thinking>\nNeed to interpret.\n文本", "干净的文本"])
    calls = []
    monkeypatch.setattr(ms, "_llm_call_one",
                        lambda p, name, *a, **k: calls.append(name) or next(replies))
    assert ms._llm_run("p", "claude", CFG, "校对[块1]") == "干净的文本"
    assert calls == ["claude", "claude"]


def test_run_falls_back_when_retry_leaks_again(monkeypatch):
    def call(p, name, *a, **k):
        return "<thinking>again" if name == "claude" else "codex 的文本"
    monkeypatch.setattr(ms, "_llm_call_one", call)
    assert ms._llm_run("p", "claude", CFG, "校对[块1]") == "codex 的文本"


def test_failure_message_names_the_reason(monkeypatch):
    def refuse(p, name, *a, **k):
        raise ms._LLMCallFailed(
            "error", "claude-cli 非零退出（returncode=1） | stdout: API Error: Opus 5.5's "
                     "safeguards flagged this message.\n\nDetails: `[reasoning_extraction]`")
    monkeypatch.setattr(ms, "_llm_call_one", refuse)
    with pytest.raises(SystemExit):
        ms._llm_run("p", "claude", {**CFG, "llm_fallback": []}, "会议纪要(中文)")
    assert ms._llm_last_failure == (
        "会议纪要(中文)：claude: Claude 安全机制拒绝了这次请求（内容被判定为在索取模型推理过程）")


def test_failure_summary_generic_first_line():
    s = ms._llm_failure_summary(["codex: [timeout] 超时 300s\nmore detail"])
    assert s == "codex: [timeout] 超时 300s"
