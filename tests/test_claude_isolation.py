"""`claude -p` runs as a plain text call (llm.claude.isolated)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import meetingscribe as ms  # noqa: E402


class _Proc:
    returncode = 0

    def __init__(self, cmd, **kw):
        _Proc.last = (cmd, kw)
        _Proc.cwd_existed = bool(kw.get("cwd")) and os.path.isdir(kw["cwd"])

    def communicate(self, timeout=None):
        return "答复", ""


def _run(monkeypatch, pcfg):
    monkeypatch.setattr(ms.subprocess, "Popen", _Proc)
    cfg = ms.load_config()
    out = ms._llm_claude_cli("PROMPT", "标签", 30, model=pcfg.get("model", ""),
                             pcfg=pcfg, cfg=cfg)
    return out, _Proc.last


def test_isolated_by_default(monkeypatch):
    out, (cmd, kw) = _run(monkeypatch, dict(ms.DEFAULT_CONFIG["llm"]["claude"]))
    assert out == "答复"
    assert cmd[:3] == ["claude", "-p", "PROMPT"]
    for flag in ("--strict-mcp-config", "--disable-slash-commands",
                 "--no-session-persistence"):
        assert flag in cmd
    assert cmd[cmd.index("--setting-sources") + 1] == ""
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--system-prompt") + 1] == ms._PROMPT_DEFAULTS["llm_system"]
    assert cmd[cmd.index("--effort") + 1] == "high"
    # ran in an empty temp dir that is removed afterwards
    assert _Proc.cwd_existed and not os.path.exists(kw["cwd"])


def test_isolation_can_be_turned_off(monkeypatch):
    _, (cmd, kw) = _run(monkeypatch, {"type": "claude-cli", "model": "sonnet",
                                      "isolated": False, "effort": ""})
    assert cmd == ["claude", "-p", "PROMPT", "--model", "sonnet"]
    assert "cwd" not in kw


def test_shipped_config_keeps_isolation_on():
    cfg = ms.load_config()
    assert cfg["llm"]["claude"]["isolated"] is True
    assert ms._resolve_prompt(cfg, "llm_system") == ms._PROMPT_DEFAULTS["llm_system"]
