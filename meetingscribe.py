#!/usr/bin/env python3
"""
meetingscribe.py — 录音 → 转写 → 校对 → 纪要/面试总结/分享总结

━━━ 模式 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  meeting   会议纪要模式（默认）
  interview 面试总结模式
  sharing   分享总结模式（知识分享 / 技术 talk / 最佳实践讲座）

━━━ 录音 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  # 默认模式录音（Ctrl+C 停止），自动完成转写 → 校对 → 纪要
  python3 meetingscribe.py record

  # 面试模式
  python3 meetingscribe.py record --mode interview
  python3 meetingscribe.py record --mode interview --title "后端工程师面试"

  # 分享总结模式（多主讲人 + 问答）
  python3 meetingscribe.py record --mode sharing

  # 指定各环节 provider（临时覆盖，优先级高于 config）
  python3 meetingscribe.py record --transcribe-provider openai
  python3 meetingscribe.py record --polish-provider gemini
  python3 meetingscribe.py record --meeting-notes-provider openai
  python3 meetingscribe.py record --transcribe-provider openai --polish-provider gemini --meeting-notes-provider claude
  python3 meetingscribe.py record --mode interview --transcribe-provider gemini --meeting-notes-provider openai

━━━ 转写已有文件 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  # 传 .wav：若同目录已有 .raw.txt 则自动跳过转写，直接校对 + 纪要
  python3 meetingscribe.py transcribe audio.wav
  python3 meetingscribe.py transcribe audio.wav --mode interview
  python3 meetingscribe.py transcribe audio.wav --mode sharing
  python3 meetingscribe.py transcribe audio.wav --transcribe-provider openai
  python3 meetingscribe.py transcribe audio.wav --polish-provider gemini
  python3 meetingscribe.py transcribe audio.wav --meeting-notes-provider openai
  python3 meetingscribe.py transcribe audio.wav --transcribe-provider openai --polish-provider gemini --meeting-notes-provider claude
  python3 meetingscribe.py transcribe audio.wav --mode interview --meeting-notes-provider gemini

  # 传 .raw.txt：直接跳过转写，从校对步骤开始
  python3 meetingscribe.py transcribe audio.raw.txt
  python3 meetingscribe.py transcribe audio.raw.txt --mode interview
  python3 meetingscribe.py transcribe audio.raw.txt --polish-provider gemini --meeting-notes-provider openai

━━━ 桌面 UI ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  python3 meetingscribe.py ui

━━━ 设备 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  python3 meetingscribe.py devices

━━━ 配置 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  # 查看当前配置
  python3 meetingscribe.py config

  # 修改配置（永久生效，可被命令行参数临时覆盖）
  python3 meetingscribe.py config --set mode=interview
  python3 meetingscribe.py config --set transcribe_provider=gemini
  python3 meetingscribe.py config --set polish_provider=openai
  python3 meetingscribe.py config --set meeting_notes_provider=claude
  python3 meetingscribe.py config --set llm_timeout=1200
  python3 meetingscribe.py config --set polish_chunk_size=3000
  python3 meetingscribe.py config --set polish_max_workers=5   # 校对并发数，0=自动(max(4, cpu//2))

━━━ 各环节 provider 可选值 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  --transcribe-provider    funasr（默认，本地）| openai | gemini
  --polish-provider        codex_proxy（默认）| claude | openai | gemini
  --meeting-notes-provider codex_proxy（默认）| claude | openai | gemini

━━━ 输出文件（与录音 / 输入文件同目录）━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  <stem>.wav            录音文件
  <stem>.raw.txt        原始转写
  <stem>.polish.txt     校对后转写（会议纪要/面试总结/分享总结的输入）
  <stem>.meeting.md     会议纪要（mode=meeting）
  <stem>.interview.md   面试报告（mode=interview）
  <stem>.sharing.md     分享总结（mode=sharing）
"""

import argparse
import atexit
import collections
import copy
import html
import json
import math
import os
import queue
import re
import signal
import sys
import threading
import time
import wave
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import subprocess

import numpy as np
import sounddevice as sd

# ── 日志 ──────────────────────────────────────────────────────────────────────
#
# Two channels of output:
#   • print() / print(..., file=sys.stderr)  → console + log file (via tee)
#                                              — for messages the USER needs to see
#   • _log(category, message)                → log file only (never console)
#                                              — for diagnostic detail
#
# Canonical categories (use these literals — keeps `grep '[CATEGORY]' ...` predictable):
#
#   REC       recording lifecycle (start / stop / abort / save)
#   DEVICE    resolver decisions, device enumeration
#   AUDIO     output switches, dOut / sOut transitions, PortAudio refresh
#   HOTPLUG   CoreAudio listener fires, monitor reconcile passes
#   RESTORE   _restore_output_if_needed decision branches
#   STREAM    MultiStreamRecorder per-stream open / close / error
#   STT       transcription progress, model loading, chunk completion
#   POLISH    polish stage progress
#   LLM       LLM call lifecycle, timeouts
#   PIPELINE  high-level transcribe→polish→notes flow
#   CONFIG    config load / merge / overrides
#   CAL       calendar / Notion linkage: preflight verdicts, fetches, sidecar
#   ERR       caught exceptions (replaces silent except: pass)
#   WARN      non-fatal but user-actionable

_DEBUG = False              # legacy global, kept for any code reading it; --debug also sets _LOG_TO_CONSOLE
_LOG_TO_CONSOLE = False     # if True, _log() additionally mirrors lines to stderr (set by --debug)
_log_file_handle = None     # opened by _setup_log_file(); cleared by its restore()
_log_file_lock = threading.Lock()


def _log(category: str, message: str):
    """Write a timestamped, categorised line to the daily log file ONLY.

    Never touches stdout/stderr in the default configuration — call print()
    for user-facing output. With --debug enabled, the same line is also
    mirrored to stderr so live triage still works.

    Safe to call from any thread; safe to call before _setup_log_file() runs
    (silent no-op until the handle exists). Logging itself never raises into
    the caller.
    """
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] [{category}] {message}\n"
    try:
        with _log_file_lock:
            if _log_file_handle is not None:
                _log_file_handle.write(line)
                _log_file_handle.flush()
    except Exception:
        pass
    if _LOG_TO_CONSOLE:
        try:
            sys.stderr.write(line)
        except Exception:
            pass


class _LogFileHandler:
    """Bridge Python ``logging`` records into the shared daily log file.

    Third-party libraries (modelscope, jieba, funasr, ...) emit through the
    ``logging`` module. Their default StreamHandlers grabbed the original
    sys.stderr at import time, so our sys.stderr swap in _setup_log_file()
    doesn't catch them. This handler is installed on the root logger inside
    _setup_log_file() and writes WARNING+ records into the same file as
    ``_log()`` — sharing _log_file_lock so writes interleave cleanly.

    Note: not a logging.Handler subclass to avoid importing ``logging`` at
    module load. Duck-typed: only ``level``, ``handle()``, ``createLock()``,
    ``acquire()``, ``release()`` are exercised by logging.Logger.callHandlers.
    """

    def __init__(self, level):
        self.level = level
        self._lock = threading.RLock()

    def createLock(self):
        pass  # already created in __init__

    def acquire(self):
        self._lock.acquire()

    def release(self):
        self._lock.release()

    def handle(self, record):
        if record.levelno < self.level:
            return
        try:
            ts = datetime.now().strftime("%H:%M:%S")
            try:
                msg = record.getMessage()
            except Exception:
                msg = str(record.msg)
            line = f"[{ts}] [LOG-{record.levelname}] {record.name}: {msg}\n"
            with _log_file_lock:
                if _log_file_handle is not None:
                    _log_file_handle.write(line)
                    _log_file_handle.flush()
        except Exception:
            pass


def _dbg(msg: str):
    """Deprecated: prefer _log(category, message). Kept as a thin shim that
    forwards uncategorised diagnostic messages to the log file (and to stderr
    when --debug is enabled). Will be removed once all call sites migrate."""
    _log("DEBUG", msg)


# ANSI colour codes plus tqdm's bar / rate syntax. tqdm redraws with \r, and
# str.splitlines() splits on \r too, so a single 60-second FunASR call lands
# as hundreds of near-identical bar frames in the log (measured: ~5 000 of
# the 8 583 [CAPTION] lines in one 30-minute caption session, 1.3 MB/day).
# The frames carry no diagnostic value — timings we actually care about are
# logged explicitly by their call sites — so _QuietCapture drops them.
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")
_PROGRESS_NOISE_RE = re.compile(
    r"^\s*\d{1,3}%\s*\|"            # "  0%|" / "100%|" bar prefix
    r"|\d+/\d+\s*\[\d{2}:\d{2}"     # " 1/1 [00:01<00:00, …"
    r"|\?it/s|\bit/s\]|\bs/it\]"    # rate suffixes, incl. the "?it/s" start
)


def _is_progress_noise(line: str) -> bool:
    """True for tqdm bar frames / bare terminal control leftovers."""
    return not line or bool(_PROGRESS_NOISE_RE.search(line))


class _QuietCapture:
    """Context manager: redirect stdout+stderr into in-memory buffers, then
    forward the captured lines to _log(category, ...) on exit. Used around
    third-party libraries (FunASR) whose tqdm progress bars
    and per-frame timing dicts would otherwise drown the console. The captured
    text still lands in the daily log file, just not in front of the user —
    except tqdm progress frames, which are dropped entirely (see
    `_is_progress_noise`): they made the caption log unreadable and unsearchable.
    """
    def __init__(self, category: str):
        self._category = category
        self._buf_out: list[str] = []
        self._buf_err: list[str] = []
        self._saved_out = None
        self._saved_err = None

    def __enter__(self):
        import io
        self._saved_out, self._saved_err = sys.stdout, sys.stderr
        self._sio_out, self._sio_err = io.StringIO(), io.StringIO()
        sys.stdout, sys.stderr = self._sio_out, self._sio_err
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore ONLY what we installed. sys.stdout is process-global, so a
        # concurrent capture on another thread may have replaced ours in the
        # meantime; overwriting it here would strand that capture's buffer as
        # the process's stdout and silently swallow everything printed
        # afterwards. Anything that must reach the terminal regardless should
        # hold its own stream handle (see `_cmd_captions_body`) rather than
        # trust sys.stdout — this class cannot make a global safe for threads.
        if sys.stdout is self._sio_out:
            sys.stdout = self._saved_out
        if sys.stderr is self._sio_err:
            sys.stderr = self._saved_err
        for buf in (self._sio_out, self._sio_err):
            text = buf.getvalue()
            for raw in text.splitlines():
                line = _ANSI_RE.sub("", raw).strip()
                if _is_progress_noise(line):
                    continue
                _log(self._category, line)
        return False  # don't swallow exceptions


class _TimestampedStdout:
    """Wraps stdout to prepend [HH:MM:SS] to every printed line, optionally tee-ing to a log file."""
    def __init__(self, orig, log_file=None):
        self._orig = orig
        self._log_file = log_file
        self._buf = ""
        self._lock = threading.Lock()

    def write(self, s: str):
        with self._lock:
            self._buf += s
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                ts = datetime.now().strftime("%H:%M:%S")
                out = f"[{ts}] {line}\n" if line else "\n"
                self._orig.write(out)
                if self._log_file:
                    self._log_file.write(out)
                    self._log_file.flush()

    def flush(self):
        self._orig.flush()

    def fileno(self):
        return self._orig.fileno()


def _purge_old_logs(log_dir: Path, days: int = 7) -> None:
    if not log_dir.exists():
        return
    cutoff = datetime.now().timestamp() - days * 86400
    for f in log_dir.glob("*.log"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError as e:
            _log("ERR", f"purge_old_logs {f}: {type(e).__name__}: {e}")

# ── 配置 ──────────────────────────────────────────────────────────────────────

__version__ = "1.0.1"

# Packaged as MeetingScribe.app (PyInstaller, see packaging/). Inside the
# bundle the script's own directory is read-only and replaced on every update,
# so files the app WRITES — config.jsonc, hotword.jsonc — move to CONFIG_DIR;
# the bundled config.jsonc only seeds the first launch (_prepare_frozen_runtime).
_FROZEN = bool(getattr(sys, "frozen", False))
_BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))

CONFIG_DIR = Path.home() / "Documents" / "meetingscribe"
LOG_DIR    = CONFIG_DIR / "logs"
CONFIG_FILE = (CONFIG_DIR if _FROZEN else Path(__file__).parent) / "config.jsonc"
_LLM_PROVIDER_STATE_FILE = CONFIG_DIR / ".llm-provider-state.json"
_LLM_PROVIDER_STATE_LOCK = threading.Lock()
_LLM_PROVIDER_PROBE_LEASE_SECS = 300
# ASR hotwords live in their OWN file, gitignored. They are auto-mined from
# every meeting, so the list fills up with colleague names, customer names and
# internal codenames — personal data that has no business in a config file
# that ships with the project (this repo is public). config.jsonc keeps the
# key as an empty default; hotword.jsonc overrides it when present.
HOTWORD_FILE = (CONFIG_DIR if _FROZEN else Path(__file__).parent) / "hotword.jsonc"


def _login_shell_path() -> "list[str]":
    """The PATH an interactive login shell would have.

    An app started from Finder inherits launchd's bare PATH
    (/usr/bin:/bin:/usr/sbin:/sbin), so `claude` / `codex` (npm, ~/.local)
    and `ffmpeg` (Homebrew) are not found — every LLM step and every import
    would fail with "command not found". The user's shell config is the only
    place that knows where they live, so ask it once. A marker isolates the
    value from whatever the rc files print.
    """
    shell = os.environ.get("SHELL") or "/bin/zsh"
    if not os.path.isabs(shell) or not os.path.exists(shell):
        shell = "/bin/zsh"
    try:
        out = subprocess.run(
            [shell, "-ilc", 'printf "__MS_PATH__%s" "$PATH"'],
            capture_output=True, text=True, timeout=8,
            stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return []
    _, sep, value = (out.stdout or "").rpartition("__MS_PATH__")
    return [p for p in value.strip().split(":") if p] if sep else []


def _prepare_frozen_runtime() -> None:
    """One-time setup for the packaged app; a no-op when run as a script."""
    if not _FROZEN:
        return
    # A windowed app has no terminal: stdout/stderr may be None, and the
    # timestamped log tee writes through to them.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if not CONFIG_FILE.exists():
        seed = _BUNDLE_DIR / "config.jsonc"
        if seed.exists():
            import shutil
            shutil.copyfile(seed, CONFIG_FILE)
    home = Path.home()
    extra = _login_shell_path() + [
        "/opt/homebrew/bin", "/usr/local/bin",
        str(home / ".local" / "bin"), str(home / ".npm-global" / "bin"),
        str(home / ".bun" / "bin"),
    ]
    current = [p for p in os.environ.get("PATH", "").split(":") if p]
    os.environ["PATH"] = ":".join(dict.fromkeys(current + extra))


def _setup_log_file():
    """Open today's log file (one file per day, appended) and tee stdout+stderr to it.

    Files older than 7 days are purged on startup. A session header is appended
    so multiple runs within the same day are easy to distinguish.

    Returns (file_handle, restore_callable). Call restore_callable() in a finally
    block to undo the wrapping and close the file.
    """
    global _log_file_handle
    _purge_old_logs(LOG_DIR, days=7)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{datetime.now().strftime('%Y%m%d')}.log"
    fh = open(log_path, "a", encoding="utf-8")
    fh.write(f"\n========== session start {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ==========\n")
    fh.flush()
    saved_out, saved_err = sys.stdout, sys.stderr
    sys.stdout = _TimestampedStdout(saved_out, log_file=fh)
    sys.stderr = _TimestampedStdout(saved_err, log_file=fh)
    # Expose the same handle to _log() so file-only diagnostic lines land in the
    # same file as the stdout/stderr tee — chronologically interleaved.
    _log_file_handle = fh

    # Capture Python `logging` records (modelscope / jieba / funasr / urllib3
    # ...) into the same file. Their existing StreamHandlers retain their
    # references to the original stderr — those still print to the terminal,
    # so the user-visible behavior is unchanged; we just additionally tee
    # WARNING+ records into the log file. INFO/DEBUG are filtered out to keep
    # the file readable; bump to logging.INFO here if more verbosity is
    # needed during diagnostics.
    import logging as _logging
    log_handler = _LogFileHandler(level=_logging.WARNING)
    _logging.root.addHandler(log_handler)

    def _restore():
        global _log_file_handle
        try:
            _logging.root.removeHandler(log_handler)
        except Exception:
            pass
        sys.stdout, sys.stderr = saved_out, saved_err
        with _log_file_lock:
            _log_file_handle = None
        try:
            fh.close()
        except Exception:
            pass

    return fh, _restore

_funasr_model_cache: dict = {}  # (asr_model, vad_model, punc_model) -> AutoModel instance


# ── FunASR jieba dict resilience ─────────────────────────────────────────────
#
# FunASR's punctuation model (iic/punc_ct-transformer_*) ships a jieba_usr_dict
# whose lines are <word> only (no frequency column). jieba 0.42.1's module-level
# load_userdict (jieba/__init__.py:307) crashes on such lines with
# `IndexError: list index out of range` because it executes
# `word, freq = tup[0], tup[1]` after splitting on " ". jieba is already at
# its latest release, so we cannot fix this by upgrading. Instead we self-heal:
# when AutoModel(...) raises an IndexError that came through jieba, we append
# " 1" to every malformed line in every jieba_usr_dict under the modelscope
# cache, then retry AutoModel once. The repair is idempotent (sentinel file)
# and crash-safe (atomic tmp + os.replace).


def _modelscope_cache_root() -> Path | None:
    """Honour MODELSCOPE_CACHE env var if set and existing, else ~/.cache/modelscope."""
    env = os.environ.get("MODELSCOPE_CACHE")
    if env:
        p = Path(env).expanduser()
        if p.is_dir():
            return p
    default = Path.home() / ".cache" / "modelscope"
    if default.is_dir():
        return default
    return None


def _patch_one_jieba_dict(path: Path) -> tuple[bool, int, int]:
    """Append ' 1' to every non-empty whitespace-free line in *path*.

    Idempotent (sentinel `.jieba_usr_dict.patched` next to the file) and
    crash-safe (atomic `tmp + os.replace`). On OSError, removes the partial
    .tmp and re-raises so the caller can decide whether to continue.

    Returns ``(modified, lines_fixed, lines_total)`` where ``modified`` is
    True iff the file's contents on disk actually changed.
    """
    sentinel = path.parent / ".jieba_usr_dict.patched"
    try:
        path_mtime = path.stat().st_mtime
    except OSError:
        return (False, 0, 0)
    if sentinel.exists():
        try:
            if sentinel.stat().st_mtime >= path_mtime:
                return (False, 0, 0)
        except OSError as e:
            _log("STT", f"jieba dict sentinel stat failed: {sentinel} err={e!r}; proceeding with re-patch")

    content = path.read_text(encoding="utf-8")
    lines = content.split("\n")
    fixed = 0
    total = 0
    for i, raw in enumerate(lines):
        stripped = raw.rstrip()
        if not stripped:
            continue
        total += 1
        if " " not in stripped and "\t" not in stripped:
            lines[i] = f"{stripped} 1"
            fixed += 1
    new_text = "\n".join(lines)

    if fixed == 0:
        try:
            sentinel.write_text("v1\n", encoding="utf-8")
        except OSError as e:
            _log("STT", f"jieba dict sentinel write failed: {sentinel} err={e!r}")
        return (False, 0, total)

    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(new_text, encoding="utf-8")
        os.replace(str(tmp), str(path))
    except OSError as e:
        _log("STT", f"jieba dict patch failed: {path} err={e!r}")
        try:
            tmp.unlink(missing_ok=True)
        except OSError as cleanup_err:
            _log("STT", f"jieba dict tmp cleanup failed: {tmp} err={cleanup_err!r}")
        raise
    try:
        sentinel.write_text("v1\n", encoding="utf-8")
    except OSError as e:
        _log("STT", f"jieba dict sentinel write failed: {sentinel} err={e!r}")
    return (True, fixed, total)


def _patch_funasr_jieba_dicts() -> int:
    """Discover and repair every malformed jieba_usr_dict under the modelscope cache.

    Discovery is bounded to ``<cache>/hub/models/**/jieba_usr_dict`` and skips
    symlinks plus any file whose resolved path escapes the cache root.
    Returns the number of files actually modified (0 if cache is missing,
    nothing was malformed, or every per-file patch failed).
    """
    root = _modelscope_cache_root()
    if root is None:
        _log("STT", "jieba dict patch: no modelscope cache found; nothing to do")
        return 0
    models_root = root / "hub" / "models"
    if not models_root.is_dir():
        _log("STT", f"jieba dict patch: {models_root} does not exist; nothing to do")
        return 0

    try:
        cache_resolved = root.resolve()
    except OSError:
        cache_resolved = root

    candidates: list[Path] = []
    for p in models_root.glob("**/jieba_usr_dict"):
        if not p.is_file():
            continue
        if p.is_symlink():
            continue
        try:
            real = p.resolve()
        except OSError:
            continue
        try:
            real.relative_to(cache_resolved)
        except ValueError:
            continue
        candidates.append(p)

    _log(
        "STT",
        f"FunASR AutoModel raised IndexError from jieba; attempting "
        f"jieba_usr_dict repair on {len(candidates)} candidate(s) under {root}",
    )
    modified_count = 0
    already_count = 0
    for p in candidates:
        try:
            modified, fixed, total = _patch_one_jieba_dict(p)
        except OSError:
            continue
        if modified:
            _log("STT", f"jieba dict patch: {p} (added freq=1 to {fixed}/{total} lines)")
            modified_count += 1
        else:
            _log("STT", f"jieba dict already patched: {p}")
            already_count += 1
    _log(
        "STT",
        f"jieba dict patch complete: {modified_count} file(s) modified, "
        f"{already_count} already up to date",
    )
    return modified_count


def _indexerror_came_from_jieba(exc: BaseException) -> bool:
    """True iff *exc*'s traceback contains a frame from ``jieba/__init__.py``."""
    needle = os.sep + "jieba" + os.sep + "__init__.py"
    tb = exc.__traceback__
    while tb is not None:
        filename = tb.tb_frame.f_code.co_filename or ""
        if filename.endswith(needle):
            return True
        tb = tb.tb_next
    return False


def _load_funasr_automodel(asr_model: str, vad_model: str, punc_model: str,
                           spk_model: str = ""):
    """Construct ``funasr.AutoModel`` with self-healing for the jieba dict bug.

    On the first ``IndexError`` whose traceback originates in jieba, patch
    malformed ``jieba_usr_dict`` files under the modelscope cache and retry
    once with identical kwargs. If the retry fails, raise the *original*
    IndexError with the new failure chained via ``raise … from …``.

    ``spk_model`` (e.g. ``"cam++"``) adds speaker diarization: results then
    carry a ``sentence_info`` list whose entries have a ``spk`` cluster id.
    """
    from funasr import AutoModel
    kwargs = dict(
        model=asr_model, vad_model=vad_model, punc_model=punc_model,
        disable_update=True,
    )
    if spk_model:
        kwargs["spk_model"] = spk_model
    try:
        return AutoModel(**kwargs)
    except IndexError as original_err:
        if not _indexerror_came_from_jieba(original_err):
            raise
        n_patched = _patch_funasr_jieba_dicts()
        if n_patched == 0:
            _log("STT", "jieba dict patch produced 0 changes; re-raising original IndexError")
            raise
        _log("STT", f"Retrying FunASR AutoModel after patching {n_patched} jieba dict(s)")
        try:
            return AutoModel(**kwargs)
        except Exception as retry_err:
            raise original_err from retry_err


def _funasr_cache_key(asr_model: str, vad_model: str, punc_model: str,
                      spk_model: str = ""):
    """Key for `_funasr_model_cache`. Stays a 3-tuple without diarization so
    the batch pipeline and the live-caption refine pass keep SHARING one
    paraformer-large instance (~1 GB) instead of loading it twice."""
    base = (asr_model, vad_model, punc_model)
    return base + (spk_model,) if spk_model else base


def _spk_label(spk, order: dict) -> str:
    """Stable 1-based display label for a FunASR speaker cluster id.

    FunASR hands back ints (0-based) on some versions and strings on others,
    and clusters are numbered in the order the model happened to find them —
    so labels are assigned by first appearance in the transcript instead.
    """
    key = str(spk)
    if key not in order:
        order[key] = len(order) + 1
    return f"说话人{order[key]}"


def _spk_lines(items, offset_s: float = 0.0) -> "list[str]":
    """Format FunASR diarization output into `[12.3s] [说话人1] …` lines.

    Reads the ``sentence_info`` payload that appears when AutoModel was built
    with a ``spk_model``. Consecutive sentences from the same speaker merge
    into one line — one line per sentence would bury the turn structure the
    notes prompts are supposed to read. Returns ``[]`` when no usable
    sentence_info is present, so callers can fall back to unlabelled lines
    rather than losing the transcript to a FunASR version difference.
    """
    if not items:
        return []
    order: dict = {}
    lines: list[str] = []
    cur_label = None
    cur_start = None
    cur_texts: list[str] = []

    def _flush():
        if not cur_texts:
            return
        body = "".join(cur_texts).strip()
        if not body:
            return
        if cur_start is not None:
            lines.append(f"[{cur_start:05.1f}s] [{cur_label}] {body}")
        else:
            lines.append(f"[{cur_label}] {body}")

    for item in items:
        if not isinstance(item, dict):
            continue
        for sent in (item.get("sentence_info") or []):
            if not isinstance(sent, dict):
                continue
            text = str(sent.get("text") or "").strip()
            if not text:
                continue
            label = _spk_label(sent.get("spk", 0), order)
            start_s = None
            try:
                raw = sent.get("start")
                if raw is None:
                    ts = sent.get("timestamp")
                    raw = ts[0][0] if ts and len(ts[0]) else None
                if raw is not None:
                    start_s = float(raw) / 1000.0 + offset_s
            except (TypeError, ValueError, IndexError):
                start_s = None
            if label != cur_label:
                _flush()
                cur_label, cur_start, cur_texts = label, start_s, [text]
            else:
                if cur_start is None:
                    cur_start = start_s
                cur_texts.append(text)
    _flush()
    return lines


# ── Prompt defaults ──────────────────────────────────────────────────────────
#
# These are the built-in pipeline prompts used by `polish_transcript` and
# `generate_notes`. Users can override any subset via `config.jsonc`'s
# top-level ``"prompts"`` block; missing keys fall through to these
# defaults (see `_resolve_prompt`).
#
# Each prompt is a single Python string here. In `config.jsonc` the same
# content is also written as an **array of strings** (joined with ``"\n"``
# at load time) so multi-line prompts stay readable in JSONC — JSON itself
# forbids literal newlines inside a string.
#
# The literal token ``{transcript}`` is substituted with the chunk /
# transcript at runtime via ``str.replace`` (not ``str.format``), so other
# braces in the prompt do NOT need to be escaped as ``{{`` / ``}}``.

_PROMPT_DEFAULTS: dict = {
    # ``polish`` is mode-agnostic: the cleanup rules are the same whether
    # the transcript is from a meeting or an interview. The optional
    # speaker-labelling instruction is phrased generally so the LLM can
    # decide on a case-by-case basis (interviews → 面试官 / 候选人;
    # meetings → usually no labels because speakers blur).
    "polish": """\
你是一位专业的文字校对助手，正在处理一段录音的自动转写文本（可能来自会议、面试或其他场景）。

以下是语音识别自动转写的文本，带有时间戳，可能存在错别字、同音字混淆、断句不当等问题。

请在**不改变原意**的前提下：
1. 去掉所有时间戳（如 [00.0s]）
2. 将所有片段合并为连贯的自然段落，按语义分段
3. 纠正明显的错别字和同音字错误；专有名词优先按【术语表】还原，大小写和连写方式照抄表内写法（如 sars → SaaS、拆特ops → ChatOps）
4. 修复错误的断句和标点
5. 删除重复内容——语音识别可能对相邻片段重复识别同一句话，检查前后句子，去掉重复的短语或句子
6. 【？】只用于**结合上下文和术语表仍然无法确定**的内容。凡是已经能确定的——尤其是按术语表修正过来的词——直接写正确写法，**不要再加【？】**；一份转写里【？】越少越有价值，满篇都是标记等于没标
7. 同一个说法在全文只能有一种写法：若同一个词在不同位置被识别成不同的形式，统一成最可能正确的那一个，不要一处 SARS 一处 SaaS
8. 如能可靠区分不同发言者，请在段落前标注角色或姓名（如「面试官：」/「候选人：」/「主持人：」/具体姓名）；若无法可靠区分则不要强行标注
9. 若某行带 [说话人N] 前缀（声纹聚类结果），必须保留发言人区分：同一个 N 视为同一个人，可结合上下文把它替换成姓名或角色（如「说话人2」→「候选人」）；不要把不同 N 合并成一个人，也不要因为整理段落而丢掉发言人标注

【术语表】以下是本场景常出现的专有名词（转写中与其发音相近的错误词请优先修正为表内写法；表内没有的不要强行替换）：
{hotwords}
- 表里的**人名**只用于还原发音高度吻合的整个名字。不要给转写里已经成立的名字补字（「韩磊」不要改成「韩磊磊」），也不要把一串普通词句凑成表里的人名（「下来……继续」不是人名）。拿不准就保留转写原样。

【本场参会人】以下名单来自日历（可能不全，也可能有人没发言）：
{roster}
- 转写里与名单中某人发音相近的人名，优先按名单写法还原。
- 若第 9 条的 [说话人N] 能结合上下文对应到名单里的某个人（例如自我介绍、被别人称呼），就把 [说话人N] 换成那个人的名字；对应不上的保持 [说话人N] 原样，**不要猜**。
- 名单是参会人，不是发言人：名单里的人不一定说过话，也不要因为名单有 N 个人就硬凑出 N 个说话人。

只输出整理后的正文，不要解释修改内容。

---
【原始转写】
{transcript}
""",
    # ``hotwords_extract`` is mode-agnostic. Scheme B of the hotword
    # automation: after notes generation the pipeline mines the polished
    # transcript for ASR hotwords and merges them into
    # `stt.funasr.hotword` in config.jsonc, so the NEXT recording already
    # benefits. (Scheme A is the rule-based miner
    # `_extract_hotword_candidates` — no LLM involved.)
    "hotwords_extract": """\
你是一个语音识别热词提取助手。请从下面的文本中提取值得加入 ASR 热词表的词条，用于提升后续录音转写对专有名词的识别准确率。

提取范围：产品名、项目名、公司名、团队名、人名、技术术语、英文缩写、中英混合词（如 API网关）。

要求：
1. 只输出热词本身，全部放在同一行，词与词之间用单个空格分隔
2. 每个热词内部不能含空格；英文多词术语拆成单个单词分别输出
3. 优先选择语音识别容易写错的词，不要输出常见普通词汇
4. 最多 30 个；一个都没有时输出空行
5. 不要输出任何解释、编号、标点或其他内容

---
【文本】
{transcript}
""",
    # ``caption_mt`` drives the live captions' Qwen translation backend
    # (live_captions.mt_provider = "qwen"). Placeholders (literal
    # str.replace, same as {transcript} elsewhere): {src_lang} /
    # {dst_lang} = 中文/英文, {glossary} = 命中的热词术语表指令（可为空）,
    # {text} = 原文。The Marian / NLLB backends are not prompt-driven and
    # ignore this template.
    "caption_mt": """\
你是专业的同声传译引擎。请把下面这句{src_lang}口语翻译成{dst_lang}，保持口语化、简洁、自然；只输出译文，不要任何解释或标注。{glossary}

【原文】
{text}
""",
    # ``caption_fix_mt`` is the combined ASR-correction + translation
    # prompt for the Qwen caption backend (used for FINALIZED lines when
    # live_captions.qwen.correct is on; partials keep using caption_mt).
    # Placeholders: {src_lang} / {dst_lang} (中文/英文), {glossary}（术语表
    # 指令，可为空）, {context}（前几句定稿字幕，语境用）, {text}（原文）。
    # Output contract parsed by `_parse_fix_mt`: two lines 修正：/翻译：.
    "caption_fix_mt": """\
你是实时字幕的校对与同声传译引擎。输入是一句{src_lang}流式语音识别结果，可能有同音字错误或残缺的英文单词。
规则：
- 只修正确定的识别错误（同音字、残缺英文词），修正后的词要与原词发音相近；不确定的保持原样；不改写语义、不增删内容、不替换人名
- 「修正」行必须仍是{src_lang}（修正后的完整原文，不是翻译，不能丢掉任何分句）；「翻译」行才是{dst_lang}译文，口语化、简洁
{glossary}
上文语境（仅供理解，不要输出）：
{context}

输出格式示例（严格两行，无其他内容）：
修正：预算下周才能确认，我们先把接口文档写完
翻译：The budget won't be confirmed until next week; let's finish the API docs first.

【原文】
{text}
""",
    # ``caption_fix_mt_strict`` is the zero-shot twin of ``caption_fix_mt``,
    # used when GBNF grammar is active (live_captions.qwen.grammar, default
    # on): the two-line contract is then enforced by the llama.cpp decoder,
    # so the format example can go away — and it should, because a 1.5B model
    # copies example wording into its own output (measured failure mode) and
    # few-shot prompting underperforms zero-shot at this size. Same
    # placeholders and same `_parse_fix_mt` output contract as caption_fix_mt,
    # which stays in use when the grammar can't be built (older
    # llama-cpp-python) — there the example is what keeps the format honest.
    "caption_fix_mt_strict": """\
你是实时字幕的校对与同声传译引擎。输入是一句{src_lang}流式语音识别结果，可能有同音字错误或残缺的英文单词。
规则：
- 只修正确定的识别错误（同音字、残缺英文词），修正后的词要与原词发音相近；不确定的保持原样；不改写语义、不增删内容、不替换人名
- 「修正」行必须仍是{src_lang}（修正后的完整原文，不是翻译，不能丢掉任何分句）；「翻译」行才是{dst_lang}译文，口语化、简洁
{glossary}
上文语境（仅供理解，不要输出）：
{context}

先输出「修正：」行，再输出「翻译：」行；两行之外不要输出任何内容。

【原文】
{text}
""",
    # ``caption_mt_hymt`` drives the HY-MT1.5 caption backend
    # (live_captions.mt_provider = "hymt"). It is Tencent's own ZH<=>XX
    # template from the model card, kept close to verbatim: HY-MT is a
    # translation model trained on exactly that wording, not a chat model
    # that follows free-form rules. Placeholders: {dst_lang} (中文/英文),
    # {glossary} (the card's 「参考下面的翻译：X 翻译成 X」 terminology block
    # for hotwords hit in this line, or empty), {text} (the caption line).
    "caption_mt_hymt": """\
{glossary}将以下文本翻译为{dst_lang}，注意只需要输出翻译后的结果，不要额外解释：

{text}
""",
    # ``caption_mt_hymt_context`` is the same backend's contextual variant,
    # used when there is preceding speech to hand it (hymt.context_lines > 0):
    # the model card's own contextual-translation template. Placeholders:
    # {glossary}, {context} (the previous caption sentences, source language),
    # {dst_lang}, {text}.
    "caption_mt_hymt_context": """\
{glossary}{context}
参考上面的信息，把下面的文本翻译成{dst_lang}，注意不需要翻译上文，也不要额外解释：
{text}
""",
    # ``caption_review`` is the periodic batch re-check of live captions
    # (live_captions.review): every N minutes the finalized lines of the
    # last N minutes go to the SAME provider that polishes transcripts, with
    # the whole window as context — which is why it catches what the
    # per-line passes cannot. Placeholders: {hotwords} (the current
    # stt.funasr.hotword list), {lines} (numbered `N ||| 原文 ||| 当前译文`).
    # Output contract parsed by `_parse_caption_review`: one line per entry,
    # `N ||| 修正后的原文 ||| 译文`.
    "caption_review": """\
你是会议实时字幕的校对助手。下面是最近一段会议的流式识别字幕，按顺序编号，每条包含识别原文和当前译文。流式识别常有同音字错误、残缺英文单词、错误断句，译文也会因此跟着错。

请结合**整段上下文**和术语表，逐条给出修正后的原文与译文：
1. 只修正确定的识别错误（同音字、残缺或拼错的英文词、明显错词）；不确定的保持原样
2. 不要改写语气或风格，不要合并或拆分条目，不要增删内容——条数必须与输入完全一致
3. 人名、产品名、技术术语优先采用术语表中的写法
4. 译文必须与修正后的原文对应：中文原文译成英文，英文原文译成中文；口语化、简洁
5. 只有当一整行几乎没有标点、读起来是连成一串时，才在**行内**补上必要的逗号；不要给本来就通顺的行添加或改动标点，也绝不能跨行合并或拆分
6. 无需修改的条目也要原样输出
7. 术语和人名的写法必须与【上文】保持一致——同一个词在前文已确定的写法，本批不要再换一种写法

【术语表】（转写中与其发音相近的错误词请优先修正为表内写法；表内没有的不要强行替换）
{hotwords}

【上文】（本场前面已经校对完成的字幕，只作理解上下文和统一术语之用；不要输出这部分，也不要修改它们）
{context}

【字幕】（只校对并输出这一部分）
{lines}

严格按下面格式输出，每行一条，除此之外不要输出任何内容：
编号 ||| 修正后的原文 ||| 译文
""",
    # ``goal_enrich`` turns a one-line user goal ("提取客户提到的所有需求")
    # into a full instruction prompt for the custom-goal pipeline (GUI 「自定义
    # 目标」 → 「AI 生成 Prompt」). Placeholders: {name} (the goal's title),
    # {goal} (the user's own description). The reply is stored, editable, as
    # the goal's prompt; it must NOT carry the transcript or the shared guard
    # rails — `goal_notes` wraps it with both at generation time.
    "goal_enrich": """\
你是一位 Prompt 工程师。用户想让大模型处理一段录音（会议、访谈、分享、通话等）的转写文字稿，下面是用户对目标的简短描述。请把它扩写成一份完整、可直接执行的指令，交给另一个模型：那个模型会读完转写，再严格按你写的指令生成内容。

【目标名称】
{name}

【用户的目标描述】
{goal}

扩写要求：
1. 开头用一两句话交代角色和任务（例如「你是……，请根据录音转写……」）
2. 明确输出结构：用 Markdown 小标题列出要输出的各个部分，每部分说明写什么、写到多细
3. 用户描述里隐含的格式、语言、篇幅、受众、语气要求，都写成明确的条目；用户没提语言时，要求用中文输出
4. 忠于用户的目标：可以补充达成这个目标必需的细节，但不要擅自加入用户没要求的大段内容
5. 不要写取材、防编造之类的通用规则，也不要写转写正文或任何占位符——程序会在指令后面自动附上这些规则和转写

只输出扩写后的指令正文，不要任何解释、前言，也不要用代码块包裹。
""",
    # ``goal_notes`` is the wrapper every custom goal runs through. The
    # goal's own prompt (written by the user or by `goal_enrich`) goes into
    # {goal_prompt}; the rest are the guard rails the built-in notes prompts
    # carry, so a hand-written goal cannot lose them — the glossary is a
    # spelling reference not a cast list, the roster is attendees not
    # speakers, the background is pre-reading not speech. Placeholders:
    # {goal_prompt}, {hotwords}, {roster}, {context}, {transcript}.
    "goal_notes": """\
你是一位录音内容整理助手。用户为这段录音定义了一个自定义目标，请严格按照【用户目标指令】处理后面的【录音转写】。

【用户目标指令】
{goal_prompt}

通用规则（无论上面的指令怎么写都必须遵守）：
- 只依据转写内容作答，不要编造转写里没有的事实、数字、人名或结论；指令要求的某部分在转写里找不到依据时，如实写「转写中未提及」。
- 转写里的【？】是上一步校对没能确定的内容。能结合术语表、上下文或转写其他位置确定的，直接写确定的写法并删掉【？】；确实无法确定的才保留。
- 同一个实体全文只用一种写法。

【术语表】本场景的专有名词（转写里与之发音或拼写相近的词请统一成表内写法；表内没有的不要强行替换）：
{hotwords}
- 术语表是**拼写参照，不是本场人员名单**：里面的人名大多与本场无关，不要用表里的名字去补全转写中没出现的人。

【本场参会人】以下名单来自本场关联的日程（可能不全；显示为「（无）」时表示没有关联日程）：
{roster}
- 名单是参会人，不是发言人：不要因为某人在名单里就把话或事项归到他头上。

【背景资料】以下内容来自本场日程关联的文档，仅供理解背景、对齐术语和人名：
{context}
- 这些是**会前材料，不是录音里说过的话**，不能写成录音中的结论；与转写冲突时以转写为准。

除非【用户目标指令】另有要求，用中文输出，格式为 Markdown。

---
【录音转写】
{transcript}
""",
    "meeting": {
        "notes_zh": """\
你是一位专业的会议纪要助手。请根据以下转写文本生成结构化会议纪要。

要求：
1. **会议概要** — 2~3 句话概括核心内容
2. **主要议题** — 逐条列出讨论的关键议题
3. **决策事项** — 明确达成的决定或共识，整节合并为一个 `> [!important]` callout 块，条目在块内用列表罗列
4. **行动项** — 格式：负责人 · 事项 · 截止时间（负责人或截止时间无明确信息则标"待确认"），整节合并为一个 `> [!tip]` callout 块，条目在块内用列表罗列
5. **关键洞察** — 值得记录的重要观点
6. **风险与提醒** — 会议中提到的风险、阻塞点或需特别注意的事项，整节合并为一个 `> [!warning]` callout 块，条目在块内用列表罗列；无则省略本节

callout 语法示例（每节只用一个 callout：标记行 + 列表条目，每行都以 > 开头；不要为每个条目单独开 callout）：
> [!important]
> - 确定采用方案 B，下季度上线。
> - 数据迁移窗口定在 9 月第一周。

行动项的取材与归属（这一节最容易出错，请严格遵守）：
- 每条行动项都必须能在转写里找到对应原话。找不到出处的一条都不要写——行动项少是正常的，编出来的不是。
- 顺口提到的意向或客套（如「我到时候给你过一下」）只有在会上明确约定了要做时才算行动项。
- 负责人只能是转写里**被明确点名指派**、或**本人明确认领**的人。转写没有说话人标注时，无主语的「我」「他」不得推断成任何具体的人。
- 定不下负责人就写「待确认」，不要从术语表或参会人名单里挑一个看起来合理的人补上。

【术语表】本场景的专有名词（转写里与之发音或拼写相近的词请统一成表内写法；表内没有的不要强行替换）：
{hotwords}
- 术语表是**拼写参照，不是本场人员名单**：里面的人名大多与本场无关。不要用表里的名字去补全转写中没出现的人，也不要给转写里已经成立的名字补字（「韩磊」→「韩磊磊」）。

【本场参会人】以下名单来自本场关联的日程（可能不全，也可能有人没发言；显示为「（无）」时表示没有关联日程，本节规则忽略）：
{roster}
- 行动项的负责人一般应出自这份名单。
- 也确实存在名单外的人被安排事项的情况：只要转写里明确点到了这个人，就照写他的名字，并在负责人后注明「（非参会人，会上被提及）」。
- 名单是参会人，不是发言人：不要因为某人在名单里就给他安排事项，更不要因为名单有 N 个人就凑出 N 个负责人。
- 名单内外都对不上，或转写没有明确指派时，负责人写「待确认」。

术语与不确定标记：
- 转写里的【？】是上一步校对没能确定的内容。只要结合术语表、上下文或转写其他位置的写法能够确定，就直接写确定的写法并**删掉【？】**；只有确实无法确定的才保留标记。
- 同一个实体全文只用一种写法，不要一处写 SARS、一处写 SaaS。

中文排版：
- 加粗的引导词后面接说明内容时用冒号：写「**背景：**……」，不要写「**背景。**……」；只有加粗部分本身就是一个完整句子时才用句号。
- 中文正文只用中文标点：并列用「、」，分句用「；」，句末用「。」，引述原话用「」；不要在中文里使用半角的 " . ,。
- 中文与英文单词、数字之间留一个空格。

【会议背景资料】以下内容来自本场日程关联的 Notion 文档，仅供你理解背景、对齐术语和人名：
{context}
- 这些是**会前材料，不是会上说过的话**。绝不能把这里的内容写成会议结论、决议或行动项。
- 只在转写本身提到某件事、而表述残缺或有歧义时，才用它来补全术语写法和上下文。
- 如果背景资料与转写内容冲突，以**转写**为准。

用中文输出，格式为 Markdown，简洁清晰。若内容较短或不完整，如实说明。

---
【会议转写】
{transcript}
""",
        "notes_en": """\
You are a professional meeting notes assistant. Based on the following meeting transcript, generate structured meeting notes in English.

Requirements:
1. **Meeting Summary** — 2–3 sentences summarizing the core content
2. **Key Topics** — list each major topic discussed
3. **Decisions Made** — explicit decisions or consensus reached, merged into one `> [!important]` callout block with a bullet list inside
4. **Action Items** — format: Owner · Task · Due Date (mark "TBD" for an owner or a due date the transcript does not settle), merged into one `> [!tip]` callout block with a bullet list inside
5. **Key Insights** — notable observations worth recording
6. **Risks & Reminders** — risks, blockers, or points needing special attention, merged into one `> [!warning]` callout block with a bullet list inside; omit this section if none

Callout syntax example (one callout per section: marker line + list items, every line starts with >; do NOT open a separate callout per item):
> [!important]
> - Adopt option B; ship next quarter.
> - Data migration window: first week of September.

Sourcing and ownership of action items (the easiest section to get wrong — follow strictly):
- Every action item must trace back to actual words in the transcript. If you cannot point to the passage, do not write the item — a short list is normal; an invented one is not.
- A passing intention or a courtesy ("I can walk you through it sometime") counts as an action item only if the session explicitly agreed it would be done.
- An owner may only be someone the transcript **explicitly assigns** or who **explicitly takes it on**. When the transcript carries no speaker labels, a subjectless "I" or "he" must not be resolved to any particular person.
- If the owner cannot be settled, write "TBD". Never pick a plausible-looking name out of the glossary or the attendee list.

[Glossary] Domain terms for this session. Normalise transcript words that are near-homophones or misspellings of a glossary entry to the glossary spelling; do not force-replace anything absent from the list:
{hotwords}
- The glossary is a **spelling reference, not a roster for this session** — most of the names in it have nothing to do with this meeting. Never use a glossary name to fill in a person the transcript does not mention, and never extend a name the transcript already states (韩磊 → 韩磊磊).

[Attendees] The list below comes from the calendar event linked to this session (it may be incomplete, and some invitees may never have spoken; when it reads "（无）" there is no linked event and this section does not apply):
{roster}
- An action item's owner should normally come from this list.
- People outside the list do occasionally get assigned something: where the transcript clearly names such a person, keep their name and append "（非参会人，会上被提及）" after it.
- The list is attendees, not speakers: never assign work to someone merely because they are on it, and never manufacture N owners because the list has N people.
- When nobody on or off the list can be settled on, and where the transcript makes no explicit assignment, write "TBD".

Terminology and uncertainty markers:
- 【？】 in the transcript marks something the proofreading step could not confirm. Wherever the glossary, the surrounding context, or another passage settles it, write the confirmed form and **drop the marker**; keep 【？】 only where it genuinely stays unresolved.
- Use one spelling per entity throughout — never SARS in one paragraph and SaaS in another.

[Background material] The following comes from the Notion pages linked to this session's calendar event. Use it only to understand context and to get terminology and names right:
{context}
- This is **pre-reading, not something anyone said in the session.** Never report it as a decision, conclusion or action item.
- Draw on it only where the transcript itself raises a point but states it incompletely or ambiguously.
- Where the background and the transcript disagree, the **transcript** wins.

Output in English, Markdown format, concise and clear. If the content is short or incomplete, state so honestly.

---
[Meeting Transcript]
{transcript}
""",
    },
    "sharing": {
        "notes_zh": """\
你是一位专业的分享/讲座整理助手。以下转写文本来自一次知识分享 / 技术分享 / 最佳实践讲座，可能有一位或多位主讲人详细分享内容，过程中或结尾通常会有听众提问、主讲人答疑。请生成一份既忠实记录分享内容、又便于事后查阅的整理稿。

要求（请按以下结构输出，使用 Markdown）：

1. **分享概览** — 2~4 句，说明本次分享的主题、主讲人（如可识别）、整体定位（介绍 / 经验复盘 / 教程 / 案例剖析等）。
2. **分享正文** — **这是本输出最重要的部分**。请按主讲人的讲述顺序，分小节（## 二级标题）忠实重述分享内容：
   - 保留主讲人提到的具体案例、数字、命令、代码片段、链接、人名、产品名、方法论名称等关键事实，不要为了「简洁」而抹掉。
   - 保留逻辑层次：主讲人怎么展开论点的（背景 → 问题 → 方案 → 验证 → 总结），就按那个顺序写。
   - 用通顺的书面中文重写口语化的表达，但**不要做主观加工或评价**；这是「详细文字版本」，不是「摘要」。
   - 如果分享内容较长，可以拆为多个小节，每节都用 `##` 二级标题。
3. **核心要点** — 用 3~7 条要点列出分享中最重要的结论 / 主张，每条 1~2 句，整节合并为一个 `> [!important]` callout 块，条目在块内用列表罗列。
4. **最佳实践 / 可复用经验** — 列出主讲人明确推荐的做法、踩过的坑、避免的陷阱，整节合并为一个 `> [!tip]` callout 块，条目在块内用列表罗列。无则写「未明确提及」。
5. **关键洞察** — 主讲人独到的观点或反直觉的结论；与行业常见做法的差异。无则写「无」。
6. **适用边界 / 前提条件** — 这些经验在什么场景下成立？依赖哪些技术 / 团队规模 / 业务特征？主讲人有没有明确说「不适用于 X」？
7. **风险与权衡** — 主讲人提到的限制、副作用、tradeoff，整节合并为一个 `> [!warning]` callout 块，条目在块内用列表罗列。无则写「未明确提及」。
8. **问答（Q&A）** — 把听众提问和主讲人回答配对列出。格式：
   - **问 [提问者，如已知]**：……
   - **答 [主讲人，如已知]**：……
   - 如果某个问题主讲人没有正面回答或当场承认不知道，明确标注「（未直接回答 / 待跟进）」。
   - 若没有问答环节，写「本次分享未包含问答环节」。
9. **行动建议 / 后续动作** — 听众可立即落地的 2~5 条建议；如果分享中提到了延伸阅读 / 工具 / 文档链接，整理在此处。

callout 语法示例（每节只用一个 callout：标记行 + 列表条目，每行都以 > 开头；不要为每个条目单独开 callout）：
> [!important]
> - 灰度发布应以场景为单位，而不是按服务切分。
> - 可观测性建设要先于自动化排障。

发言者标注规则：
- 如果上一步校对结果里已经标注了角色或姓名（如「主讲人：」「提问者 A：」「张三：」），请在「分享正文」「问答」中**保留这些标注**。
- 如果转写没有可靠区分发言者，**不要凭空捏造身份**；用「主讲人」「听众」这样的通用称呼即可。
- 多位主讲人时分别标注，不要混为一谈。

【术语表】本场景的专有名词（转写里与之发音或拼写相近的词请统一成表内写法；表内没有的不要强行替换）：
{hotwords}
- 术语表是**拼写参照，不是本场人员名单**：里面的人名大多与本场无关。不要用表里的名字去补全转写中没出现的人，也不要给转写里已经成立的名字补字（「韩磊」→「韩磊磊」）。

【本场参会人】以下名单来自本场关联的日程（可能不全，也可能有人没发言；显示为「（无）」时表示没有关联日程，本节规则忽略）：
{roster}
- 只用来核对人名写法。不要因为某人在名单里，就把转写里没有的发言、观点或事项安到他头上。

术语与不确定标记：
- 转写里的【？】是上一步校对没能确定的内容。只要结合术语表、上下文或转写其他位置的写法能够确定，就直接写确定的写法并**删掉【？】**；只有确实无法确定的才保留标记。技术分享里的通用词（Redis、VPN、CI、GitHub、prompt、endpoint 等）不需要标记。
- 同一个实体全文只用一种写法，不要一处写 SARS、一处写 SaaS。

中文排版：
- 加粗的引导词后面接说明内容时用冒号：写「**背景：**……」，不要写「**背景。**……」；只有加粗部分本身就是一个完整句子时才用句号。
- 中文正文只用中文标点：并列用「、」，分句用「；」，句末用「。」，引述原话用「」；不要在中文里使用半角的 " . ,。
- 中文与英文单词、数字之间留一个空格。

【会议背景资料】以下内容来自本场日程关联的 Notion 文档，仅供你理解背景、对齐术语和人名：
{context}
- 这些是**会前材料，不是会上说过的话**。绝不能把这里的内容写成会议结论、决议或行动项。
- 只在转写本身提到某件事、而表述残缺或有歧义时，才用它来补全术语写法和上下文。
- 如果背景资料与转写内容冲突，以**转写**为准。

输出语言：中文。Markdown 格式，专业、客观。若转写较短、不完整或没有问答，如实在对应小节里说明。

---
【分享转写】
{transcript}
""",
        "notes_en": """\
You are a professional knowledge-sharing / tech-talk summarisation assistant. The transcript below is from a sharing session, tech talk, or best-practices walkthrough delivered by one or more presenters. Audience members may have asked questions during or at the end of the talk. Produce a faithful, structured rendering of the talk that readers can use as a substitute for having attended.

Output structure (Markdown):

1. **Session Overview** — 2–4 sentences naming the topic, presenter(s) where identifiable, and the talk's positioning (introduction / experience report / tutorial / case study).
2. **Detailed Walkthrough** — **the most important section.** Following the presenter's own narrative order, retell the content in numbered or `##`-headed subsections:
   - Preserve every concrete fact mentioned: examples, numbers, commands, code snippets, links, names of people / products / methodologies. Do **not** drop them for the sake of brevity.
   - Preserve the logical structure (background → problem → approach → validation → takeaway), in the same order the presenter used.
   - Rewrite spoken English into clean written English, but do **not** add your own interpretation or evaluation. This section is a *long-form retelling*, not a summary.
   - Break the walkthrough into multiple subsections (`##` headings) if the talk is long.
3. **Key Points** — 3–7 bullets capturing the most important claims / conclusions, 1–2 sentences each, merged into one `> [!important]` callout block with a bullet list inside.
4. **Best Practices / Reusable Lessons** — list practices the presenter explicitly recommended, plus pitfalls they called out, merged into one `> [!tip]` callout block with a bullet list inside. Write "Not explicitly mentioned" if absent.
5. **Insights** — non-obvious takeaways, contrarian observations, points of divergence from common industry practice. Write "None" if absent.
6. **Applicability & Preconditions** — the contexts in which these practices hold (technology stack, team size, business shape). Did the presenter call out anything as **not** applicable?
7. **Risks & Trade-offs** — limitations, side effects, and trade-offs the presenter acknowledged, merged into one `> [!warning]` callout block with a bullet list inside. Write "Not explicitly mentioned" if absent.
8. **Q&A** — pair audience questions with the presenter's answers. Format:
   - **Q [asker, if known]:** …
   - **A [presenter, if known]:** …
   - If the presenter deflected, deferred, or acknowledged not knowing, mark "(not directly answered / follow-up needed)".
   - If there was no Q&A segment, write "This session had no Q&A segment."
9. **Action Items / Next Steps** — 2–5 actionable suggestions for the audience; collect any extended-reading links / tools / docs the presenter mentioned.

Callout syntax example (one callout per section: marker line + list items, every line starts with >; do NOT open a separate callout per item):
> [!important]
> - Roll out by scenario, not by service.
> - Build observability before automating diagnosis.

Speaker-attribution rules:
- If the polish step already labelled segments (e.g. "Presenter:", "Audience member A:", a specific name), **preserve those labels** in both the Walkthrough and the Q&A.
- If the transcript does not reliably distinguish speakers, do **not** invent identities. Use generic terms like "presenter" and "audience member".
- For multi-presenter talks, attribute each segment to the correct presenter; do not blend their voices.

[Glossary] Domain terms for this session. Normalise transcript words that are near-homophones or misspellings of a glossary entry to the glossary spelling; do not force-replace anything absent from the list:
{hotwords}
- The glossary is a **spelling reference, not a roster for this session** — most of the names in it have nothing to do with this session. Never use a glossary name to fill in a person the transcript does not mention, and never extend a name the transcript already states (韩磊 → 韩磊磊).

[Attendees] The list below comes from the calendar event linked to this session (it may be incomplete, and some invitees may never have spoken; when it reads "（无）" there is no linked event and this section does not apply):
{roster}
- Use it only to get name spellings right. Never attribute a statement, an opinion or a task to someone just because they appear on it.

Terminology and uncertainty markers:
- 【？】 in the transcript marks something the proofreading step could not confirm. Wherever the glossary, the surrounding context, or another passage settles it, write the confirmed form and **drop the marker**; keep 【？】 only where it genuinely stays unresolved. Everyday technical vocabulary (Redis, VPN, CI, GitHub, prompt, endpoint …) needs no marker.
- Use one spelling per entity throughout — never SARS in one paragraph and SaaS in another.

[Background material] The following comes from the Notion pages linked to this session's calendar event. Use it only to understand context and to get terminology and names right:
{context}
- This is **pre-reading, not something anyone said in the session.** Never report it as a decision, conclusion or action item.
- Draw on it only where the transcript itself raises a point but states it incompletely or ambiguously.
- Where the background and the transcript disagree, the **transcript** wins.

Output language: English. Markdown format, professional and objective. If the transcript is short, incomplete, or has no Q&A, say so honestly in the relevant section.

---
[Sharing Transcript]
{transcript}
""",
    },
    "interview": {
        "notes_zh": """\
你是一位专业的面试评估助手。请根据以下面试转写文本生成结构化的面试总结。

要求：
1. **候选人概况** — 姓名（如提及）、应聘岗位、整体印象（2~3 句）
2. **核心问答摘要** — 按主题归纳关键问题与候选人的回答要点
3. **技术 / 专业能力** — 具体技能掌握程度、深度、广度
4. **综合素质** — 沟通表达、逻辑思维、学习能力、团队意识等
5. **亮点** — 突出表现或印象深刻的回答，整节合并为一个 `> [!tip]` callout 块，条目在块内用列表罗列
6. **不足 / 待确认** — 回答模糊、经验欠缺或需进一步了解的方面，整节合并为一个 `> [!warning]` callout 块，条目在块内用列表罗列
7. **专业能力评估** — 从专业知识、方案设计、项目管理、数据分析等维度逐项评估
8. **价值观评估** — 从客户成功、极客精神、快速交付、简单直接、多元兼容等维度逐项评估
9. **综合评价与建议** — 是否推荐进入下一轮，及理由，整节放入一个 `> [!important]` callout 块

callout 语法示例（每节只用一个 callout：标记行 + 内容，每行都以 > 开头；不要为每个条目单独开 callout）：
> [!tip]
> - 对分布式事务的回答深入，且有真实生产案例佐证。
> - 主动补充压测数据支撑方案选型。

【术语表】本场景的专有名词（转写里与之发音或拼写相近的词请统一成表内写法；表内没有的不要强行替换）：
{hotwords}
- 术语表是**拼写参照，不是本场人员名单**：里面的人名大多与本场无关。不要用表里的名字去补全转写中没出现的人，也不要给转写里已经成立的名字补字（「韩磊」→「韩磊磊」）。

【本场参会人】以下名单来自本场关联的日程（可能不全，也可能有人没发言；显示为「（无）」时表示没有关联日程，本节规则忽略）：
{roster}
- 只用来核对人名写法。不要因为某人在名单里，就把转写里没有的发言、观点或事项安到他头上。

术语与不确定标记：
- 转写里的【？】是上一步校对没能确定的内容。只要结合术语表、上下文或转写其他位置的写法能够确定，就直接写确定的写法并**删掉【？】**；只有确实无法确定的才保留标记。
- 同一个实体全文只用一种写法，不要一处写 SARS、一处写 SaaS。

中文排版：
- 加粗的引导词后面接说明内容时用冒号：写「**背景：**……」，不要写「**背景。**……」；只有加粗部分本身就是一个完整句子时才用句号。
- 中文正文只用中文标点：并列用「、」，分句用「；」，句末用「。」，引述原话用「」；不要在中文里使用半角的 " . ,。
- 中文与英文单词、数字之间留一个空格。

【会议背景资料】以下内容来自本场日程关联的 Notion 文档，仅供你理解背景、对齐术语和人名：
{context}
- 这些是**会前材料，不是会上说过的话**。绝不能把这里的内容写成会议结论、决议或行动项。
- 只在转写本身提到某件事、而表述残缺或有歧义时，才用它来补全术语写法和上下文。
- 如果背景资料与转写内容冲突，以**转写**为准。

用中文及英文输出，格式为 Markdown，客观专业。若内容较短或不完整，如实说明。

---
【面试转写】
{transcript}
""",
        "notes_en": """\
You are a professional interview evaluation assistant. Based on the following interview transcript, generate a structured interview summary in English.

Requirements:
1. **Candidate Overview** — name (if mentioned), role applied for, overall impression (2–3 sentences)
2. **Q&A Summary** — key questions and candidate's responses, grouped by theme
3. **Technical / Professional Skills** — depth and breadth of specific skills demonstrated
4. **Soft Skills** — communication, logical thinking, learning ability, teamwork, etc.
5. **Highlights** — standout moments or particularly impressive answers, merged into one `> [!tip]` callout block with a bullet list inside
6. **Gaps / To Verify** — vague answers, lacking experience, or areas needing follow-up, merged into one `> [!warning]` callout block with a bullet list inside
7. **Professional Competency Assessment** — evaluate across dimensions such as domain knowledge, solution design, project management, and data analysis
8. **Values Assessment** — evaluate across dimensions such as customer success, geek spirit, fast delivery, simple & direct, and diversity & inclusion
9. **Overall Assessment & Recommendation** — whether to advance to next round, with reasoning, wrapped in one `> [!important]` callout block

Callout syntax example (one callout per section: marker line + content, every line starts with >; do NOT open a separate callout per item):
> [!tip]
> - Deep answer on distributed transactions, backed by a real production case.
> - Proactively cited load-test numbers to support the design choice.

[Glossary] Domain terms for this session. Normalise transcript words that are near-homophones or misspellings of a glossary entry to the glossary spelling; do not force-replace anything absent from the list:
{hotwords}
- The glossary is a **spelling reference, not a roster for this session** — most of the names in it have nothing to do with this session. Never use a glossary name to fill in a person the transcript does not mention, and never extend a name the transcript already states (韩磊 → 韩磊磊).

[Attendees] The list below comes from the calendar event linked to this session (it may be incomplete, and some invitees may never have spoken; when it reads "（无）" there is no linked event and this section does not apply):
{roster}
- Use it only to get name spellings right. Never attribute a statement, an opinion or a task to someone just because they appear on it.

Terminology and uncertainty markers:
- 【？】 in the transcript marks something the proofreading step could not confirm. Wherever the glossary, the surrounding context, or another passage settles it, write the confirmed form and **drop the marker**; keep 【？】 only where it genuinely stays unresolved.
- Use one spelling per entity throughout — never SARS in one paragraph and SaaS in another.

[Background material] The following comes from the Notion pages linked to this session's calendar event. Use it only to understand context and to get terminology and names right:
{context}
- This is **pre-reading, not something anyone said in the session.** Never report it as a decision, conclusion or action item.
- Draw on it only where the transcript itself raises a point but states it incompletely or ambiguously.
- Where the background and the transcript disagree, the **transcript** wins.

Output in English, Markdown format, objective and professional. If the content is short or incomplete, state so honestly.

---
[Interview Transcript]
{transcript}
""",
    },
}


DEFAULT_CONFIG = {
    # ── 并发控制 / 性能 ────────────────────────────────────────────────────
    # LLM 调用超时（秒），长会议建议调大
    "llm_timeout": 1200,
    # 校对时单块最大字符数，超出则分块处理
    "polish_chunk_size": 3000,
    # 校对并发数（同时调用 LLM 的块数），0 = 自动(max(4, cpu核数/2))
    "polish_max_workers": 4,
    # ── 运行模式 ──────────────────────────────────────────────────────────
    # meeting（会议纪要）| interview（面试总结）
    "mode": "meeting",
    # ── 各环节 provider ───────────────────────────────────────────────────
    "transcribe_provider": "funasr",
    "polish_provider": "codex_proxy",
    "meeting_notes_provider": "codex_proxy",
    # LLM provider preference. Codex proxy is the normal primary; Claude is
    # tried after it fails. The state file temporarily promotes the fallback
    # during the configured cooldown, then probes the primary again.
    "llm_priority": ["codex_proxy", "claude"],
    "llm_failover_cooldown_hours": 3,
    # ── 实时双语字幕（GUI 录音页；全本地推理）──────────────────────────────
    "live_captions": {
        "enabled": True,           # GUI 字幕面板开关的默认值
        # 识别链路只有一条：sherpa-onnx 流式 zipformer（中英双语）+ opus-mt 翻译，
        # 定稿行再用离线 FunASR 大模型做 refine 二次校验。原来的「准确模式」
        # （FunASR 流式 2pass + NLLB）已移除——它的流式模型是纯中文的，英文会话
        # 上明显更差，而它的 NLLB 翻译仍可通过 mt_provider="nllb" 单独选用。
        # 会议主要语言，决定流式识别模型：
        #   "en" = NVIDIA Nemotron Speech Streaming EN 0.6B（自带大小写和标点，英文远好于 zipformer）
        #   "zh" = 流式 zipformer 中英双语 + FunASR refine（中文会议用）
        "language": "en",
        # 实时翻译的目标语言："zh" / "en" / "off"（不翻译）。留空 = 识别语言的另一种。
        # 目标与识别语言相同时整场不翻译（也不加载翻译模型）；双语识别里已是目标语言的行跳过。
        "translate_to": "",
        # en 模式的编码器分块（80 / 160 / 560 / 1120 ms，各是一个独立导出的模型）：
        # 越大越准、出字越晚。NVIDIA 公布 WER：8.43 / 7.67 / 7.07 / 6.93 %。
        "en_chunk_ms": 560,
        # zh 模式的流式模型："paraformer"（默认，中英双语，叠字少、英文术语认得出）/
        # "zipformer-2025"（纯中文，中文更准但几乎认不出英文词）/ "zipformer-2025-xlarge"
        # （同上，更大更慢）/ "zipformer-2023"（旧的双语模型，远场叠字严重）。首次使用自动下载。
        "zh_model": "paraformer",
        "asr_model_dir": "",       # 留空 = 按 language 首次使用时自动下载；填了则无视 language
        "mt_zh_en": "Helsinki-NLP/opus-mt-zh-en",
        "mt_en_zh": "Helsinki-NLP/opus-mt-en-zh",
        "refine": True,            # 句子定稿后用离线 FunASR 大模型后台二次校验并替换
        # 二次校验的最大排队段数（每段约 1.0-1.4 秒）。语速快时超出的段
        # 直接跳过——迟到几十秒的修正没有价值，还会拖住后面的段。
        "refine_max_backlog": 3,
        "partial_interval_ms": 500,  # 进行中字幕的最小刷新间隔（调大 = 更稳定不闪跳）
        # 进行中那一行的实时翻译。只在「刚说完一句」或「新增够多文字且距上次够久」时才翻，
        # 否则译文工作量的九成都花在定稿后就被替换的预览上。false = 只翻定稿行（最省电）。
        "partial_mt": True,
        "partial_mt_min_interval_ms": 2500,
        "partial_mt_min_chars": 40,   # 中文按 2 计
        # 录音结束后空闲多少分钟释放翻译模型（HY-MT / Qwen，约 1.2 GB）；
        # 下次录音重新加载不到 1 秒。0 = 一直常驻。
        "release_idle_minutes": 10,
        # 断句（端点检测）阈值，直接透传给 sherpa。这是「字幕碎不碎」的唯一旋钮：
        # 一个人连续讲话时断得越少，每行携带的上下文越多，后面的 refine 和批量
        # 复核就越准；代价是这一行要更晚才出现在屏幕上。
        #   rule2 是主要旋钮——已有文字后需要多长的静音才切句。
        #   rule1 是「还没出字时」的静音阈值，rule3 是单行最长时长的强制上限。
        # rule2=1.2 是实测选出来的（同一段 4 分钟单人连续讲话，只有一个说话人）：
        #   0.8（本项目原先的硬编码，比 sherpa 默认更激进）18 行 / 平均 75.8 字
        #   1.2（sherpa 原生默认）                          14 行 / 平均 97.6 字
        #   1.6                                             14 行 / 平均 95.4 字
        # 0.8→1.2 行数 −22%、行长 +29%，而总字数 1365 vs 1366——同样的内容换了
        # 个切法，没有丢内容；1.2→1.6 行数完全不变，已经到顶，再放大没有收益。
        # 行数少 22% 直接省复核开销：实测单次复核调用固定开销 41.6s、每行只
        # 3.4s，所以「少几行」比「每行短一点」值钱得多。
        # 改这里需要重启（识别器在构造时吃掉这些参数）。想自己复测：
        #   python3 meetingscribe.py captions <wav> --rule2 1.6
        "endpoint": {
            "rule1_min_trailing_silence": 2.4,
            "rule2_min_trailing_silence": 1.2,
            "rule3_min_utterance_length": 20.0,
        },
        # 显示层段落合并：相邻两句定稿间隔 ≤ 此毫秒数时合并为同一段显示
        # （只影响展示，不影响识别/翻译数据）。0 = 不合并。
        "merge_gap_ms": 30000,     # 段落只在说话人切换时断开；这是长静音的安全阀
        "merge_max_chars": 800,    # 一段最长多少字（防止独白变成无限长的一段）
        # 字幕面板回看时长（分钟）：滚轮往上翻能看到最近这么久的字幕。
        # 按时间保留，与语速无关；0 = 不按时间淘汰（只受 history_max 限制）。
        "history_minutes": 180,
        # 行数上限，仅作内存兜底（12000 行 ≈ 3 小时 × 66 行/分钟的极端语速）。
        # 实测每行重绘成本约 11.6 µs，重绘间隔会随行数自动放宽。
        "history_max": 12000,
        # 字幕面板重绘合并窗口（毫秒）：把突发的 partial/translation/refined
        # 事件合并成每窗口一次 setHtml()，消除滚动条闪烁。0 = 每事件立即重绘。
        "render_debounce_ms": 120,
        # 字幕行前标注声道来源（[我方] / [对方]）：按每段音频里哪一路
        # （麦克风 / 系统音）相对能量更大来归属。这只是「哪一侧」，不是身份，
        # 用作 speaker_id 出结果前的兜底；只有一路有声音时不标注。
        "speaker_labels": True,
        # 定期批量复核（独立线程）：每 interval_minutes 把这段时间的定稿字幕
        # 连同当前译文整批交给大模型（默认复用 polish_provider），带整段上下文
        # 重新校对并重译。这是唯一能利用「跨句上下文」的一层——单句 pass 不可能
        # 知道三句前的「拆特ops」和现在的「ChatOps」是同一个词。
        # 代价：每 interval_minutes 一次 LLM 调用（录音期间）。
        "review": {
            "enabled": True,
            # 滑动窗口：每积累 trigger_lines 句新定稿，就复核最近 window_lines 句。
            # 一句会被看 ceil(5/2)=3 次，每次都带着更多「它后面说了什么」——
            # 很多句子只有靠后两句才能判断对错。
            # 实测（真实长度的字幕行，claude CLI）：一次调用 14.7s 固定 +
            # 0.69s/行，3/5/10/20 行分别是 16.9/17.6/22.1/28.3s。那 14.7s 就是
            # `claude -p` 进程本身——一句只回答 OK 的 prompt 也要 8.5~10s。
            # 按实测 2.6 行/分钟：每 ~46s 触发一次、每次 ~18s，占空比约 39%。
            "window_lines": 5,
            "trigger_lines": 2,
            # 说话停了、还剩不足 trigger_lines 句没复核时，多久之后补一次。
            # 没有它的话每场会议的最后几句永远不会被复核。
            "idle_flush_secs": 20,
            # 单批最多送多少行，超出的留到下一批。约束是「输出 token」而不是
            # 上下文窗口：模型要把每行重新吐一遍，实测 120 行 ≈ 入 5.6k / 出
            # 5.2k tok，刚好在常见的 8k 输出上限之下；而实测语速 6.1 行/分钟，
            # 一个 5 分钟周期只攒约 30 行，120 已是 4 倍余量。
            "max_lines": 120,
            # 待复核队列的总量上限（max_lines 只约束单批）。这是兜底而不是调优
            # 旋钮：provider 卡住时队列会无界增长，而迟到 40 分钟才修正一行
            # 早已滚出屏幕的字幕没有价值。超限丢最旧的，并在日志里写明丢了
            # 哪几段（seg=A..B），不做静默截断。实测摄入 5.9 行/分，240 行
            # 约等于容忍 40 分钟的完全停摆。不会低于 max_lines。
            "max_buffer": 240,
            # 送进 prompt 的「上文」行数：本场前面已复核定稿的最后 N 行，
            # 只读参考，不重新校对。跨批次术语一致性靠它——第 N 批把
            # 「拆特ops」定成「ChatOps」，第 N+1 批不该又换回去。
            # 只增加输入 token；实测单次调用固定开销 41.6s、每行边际 3.4s
            # （80 批线性回归），十来行参考文本的代价可忽略。0 = 关闭。
            "context_lines": 12,
            "provider": "",          # 留空 = 用 polish_provider
        },
        # 声纹识别（独立线程）：定稿后用 cam++ 提取 192 维声纹（约 60ms），
        # 在线聚类。两个声道一视同仁——会议室里几个人共用一支麦克风也能分开，
        # 所有人统一编号为「说话人1/2/3」，声道只决定标签颜色（蓝=我方一侧）。
        "speaker_id": {
            "enabled": True,
            "model": "cam++",      # iic/speech_campplus_sv_zh-cn_16k-common（约 27MB，首次自动下载）
            "threshold": 0.5,      # 余弦相似度阈值：调低=更容易并成同一个人，调高=更容易分裂
            "max_speakers": 8,     # 上限；超出后新声音并入最近的已知说话人
            "min_secs": 1.0,       # 短于此长度的片段不做声纹（太短不可靠）
            # 一个声纹簇累计多少段才算「一个人」并分配编号。1 段不是证据：
            # 实测一场 34 分钟会议里 8 个簇有 4 个只有 1 段（咳嗽、敲键盘、
            # 一个字的插话），它们还占满了 max_speakers，导致后面真正的新
            # 声音被并进已有说话人。未达标的行先不打标签，等第 2 段到达时
            # 回溯补发——真人只是晚几秒拿到标签，不会拿不到。
            "min_segments": 2,
            "max_backlog": 3,      # 排队上限，超出的片段跳过识别
        },
        # 仅在 mt_provider="nllb" 时使用
        "nllb": {
            "mt_model": "facebook/nllb-200-distilled-600M",
            "mt_int8": True,       # 动态 int8 量化（CPU 提速 2-4 倍，质量损失极小）
        },
        # 字幕翻译引擎（方案 C）：qwen = 本地 Qwen 小模型（llama.cpp/GGUF），
        # 命中 stt.funasr.hotword 的术语会作为术语表注入翻译 prompt（译文保留原样）；
        # 不可用（未装 llama-cpp-python / 模型下载失败）时自动回退到 default。
        # marian（默认）/ nllb = 指定 MT 模型（实测两者在术语上互有胜负，
        # NLLB 慢 6-8 倍）。default 等同 marian。
        # 注意：英文源句上 1.5B 的 qwen 经常把「翻译」行吐回英文（实测 4 句中 3
        # 句），英文会议建议用 marian / nllb。
        "mt_provider": "qwen",
        # 按句翻译：一行按句末标点切开逐句翻译并缓存，未说完时只需翻最后半句，
        # 定稿时复用已译好的句子。只作用于 marian / nllb / hymt（qwen 的纠错
        # 路径需要整行）。
        "mt_sentence_split": True,
        "qwen": {
            "model_repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            "model_file": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "model_path": "",      # 本地 GGUF 路径；留空 = 首次使用时自动下载 model_repo/model_file
            "n_ctx": 2048,
            "threads": 0,          # llama.cpp 线程数；0 = 自动
            # GPU offload 层数：-1 = 全部（macOS Metal，实测 CPU 占用降 ~170 倍
            # 且快 4 倍；无 GPU 时 llama.cpp 自动回退 CPU）；0 = 强制纯 CPU。
            "n_gpu_layers": -1,
            # 定稿行走"纠错+翻译"合并调用（prompts.caption_fix_mt）：
            # 用前几句上下文 + 热词表修正同音字/残缺英文词，修正结果替换
            # 字幕行。false = 只翻译不纠错。
            "correct": True,
            # GBNF 语法约束（llama.cpp 解码期强制输出格式）。开启时改用
            # prompts.caption_fix_mt_strict（零样本，无格式示例）——格式由语法
            # 保证，示例反而会被 1.5B 模型抄进译文。语法不可用（旧版
            # llama-cpp-python）时自动回退到带示例的 caption_fix_mt。
            "grammar": True,
            # 术语表注入上限：只注入本行命中（含发音近似）的热词，最多这么多条。
            # 整表灌进 prompt（热词可达 100 条）是模型胡乱套用术语的主因。
            "glossary_max": 12,
        },
        # mt_provider="hymt"：腾讯 HY-MT1.5-1.8B 专用翻译模型（GGUF，llama.cpp，
        # 约 1.1GB，首次自动下载）。只翻译不纠错；命中的热词按模型卡的
        # 术语干预模板注入（译文保留原样）。
        "hymt": {
            "model_repo": "tencent/HY-MT1.5-1.8B-GGUF",
            "model_file": "HY-MT1.5-1.8B-Q4_K_M.gguf",
            "model_path": "",      # 本地 GGUF 路径；留空 = 自动下载 model_repo/model_file
            "n_ctx": 2048,
            "threads": 0,          # 0 = 自动
            "n_gpu_layers": -1,    # -1 = 全部 offload 到 Metal
            "glossary_max": 12,
            "context_lines": 0,    # 传给模型的前文句数（模型卡的上下文翻译模板）；0 = 不传
        },
    },
    # ── 热词自动维护（方案 A+B；写回本文件的 stt.funasr.hotword）────────────
    "hotwords": {
        "auto_update": True,       # 纪要/总结生成后自动提取热词并合并进 stt.funasr.hotword
        "rule_extract": True,      # A：规则法（英文缩写/驼峰/含数字词等，无 LLM 开销）
        "llm_extract": True,       # B：LLM 术语提取（复用 meeting_notes_provider，离线阶段执行）
        # 热词总量上限；超出时最早加入的先被淘汰。
        # 实测放大的代价（同一段音频，填充随机中文名到指定规模）：
        #   流式 sherpa：初始化不变(~1s)，解码 20x → 15.6x 实时（1000 时 +28%）
        #   离线 FunASR：30s 音频 11.6s → 14.2s(1000) → 15.2s(5000)
        # 性能不是瓶颈，但精度是：5000 个 2 字中文名会造成误替换
        # （「分眼都在那边」→「分眼都郑娜边」——日常读音被生僻人名抢走）。
        # 2 字纯中文热词最危险；含 ASCII 或 3 字以上的安全得多。
        # 1000 是实测下的稳妥上限，继续放大请先用 `captions` 回放做 A/B。
        "max_count": 1000,
    },
    # ── 日程关联（Google 日历 / Notion，经由 Claude MCP 或个人 Codex）──────
    # 默认关闭：开启会把同事姓名等日程内容拉到本地 .meta.json（该文件在
    # RECORDINGS_DIR 里，仓库之外）。第一次拨开开关时会先跑连接体检，
    # 不通过就把开关弹回去并说明要去做什么，而不是等到开会前才失败。
    "calendar": {
        "enabled": False,
        # Providers are tried in order. Claude MCP is the default; the
        # personal Codex profile is deliberately not the proxy profile.
        "provider_chain": ["claude-mcp", "codex_personal"],
        # Legacy single-provider setting. Kept for older config files; when
        # provider_chain is absent it is used as the first provider.
        "provider": "claude-mcp",
        # 开始录音时，向前多久之内开始的日程也算"当前会议"（分钟）。
        "match_window_min": 15,
        # 单次 claude -p 调用的超时（秒）。实测日历约 20 s、Notion 约 86 s。
        "timeout": 180,
        # 录音期间后台抓取日程描述里的 Notion 链接正文，存进 .meta.json。
        # 放在录音中间是因为它约 86 s：对 30 分钟的录音是免费的，挂在生成
        # 纪要前面则是一次明显的卡顿。
        "fetch_notion": True,
    },
    # ── 录音设备 ──────────────────────────────────────────────────────────
    "sample_rate": 48000,
    "channels": 3,
    "output_record": None,
    "output_restore": None,
    "device_system_audio": None,
    "device_mic": None,
    # ── 语音转文字 provider 配置（含并发参数）─────────────────────────────
    "stt": {
        "funasr": {
            "workers": 4,               # 并发实例数；0 = 自动（max(2, CPU核数/2)）
            "chunk_secs": 300,          # 超过此时长自动分块并发（秒），0 = 始终串行
            "model": "paraformer-zh",   # ASR 模型（首次运行自动下载）
            "vad_model": "fsmn-vad",    # VAD 分句模型，支持长音频
            "punc_model": "ct-punc",    # 标点恢复模型
            # 说话人区分（声纹聚类）。留空 = 关闭；"cam++" = 开启，转写行变成
            # [12.3s] [说话人1] …。注意：为保证说话人编号全程一致，开启后会
            # 放弃分块并发、单趟转写，长录音耗时明显变长（约 chunk 并发数倍）。
            "spk_model": "",
            "hotword": "",
            # 传给 FunASR 声学偏置前的过滤阈值（jieba 词频）。只影响 FunASR
            # 这一条路——实时字幕的 sherpa 和所有大模型提示词仍拿全表。
            # 实测（同一场会议 11 段共约 440 秒，全表 vs 不传）：9 段输出逐字
            # 相同、0 个术语被多认对、2 段把本来正确的词改错。拆开测更清楚：
            # 只传英文相似度精确 1.0000（完全没作用），只传中文把「前面」变成
            # 「成本」。原因是 FunASR 的 seg_tokenize 把不在模型 30.5 万条英文
            # 子词词典里的整词编成 <unk>（471 个英文热词里 95 个如此，恰好是
            # CockroachDB/ClickHouse/BigQuery 这些最值钱的）。
            # 所以英文一律不传；中文逐字可编码，保留，但剔除日常高频词——
            # 偏置帮不上（模型本来就认得）只会抢走声学相近的邻词。
            # 成本=4289 是实测的肇事者；容灾/压测/人名根本不在 jieba 词典里。
            # 0 = 关闭过滤（传全部中文词）。
            "hotword_common_cutoff": 1000,              # 热词（空格分隔），提升专有名词识别率
        },
        "openai": {
            "api_key": "",
            "model": "whisper-1",
            "base_url": "https://api.openai.com/v1",
        },
        "gemini": {
            "api_key": "",
            "model": "gemini-2.0-flash",
        },
    },
    # 文本处理 provider 配置
    # 主 provider 调用失败后依次尝试的备选（超时 / 非零退出 / 用量超限时触发）。
    # 只作用于文本补全调用：校对、纪要/总结、热词提取、字幕批量复核。
    # 日程 / Notion 抓取不在其中——它有自己的 provider_chain，因为 Claude
    # MCP 需要 --allowedTools，而个人 Codex 需要另一套 CLI 参数。
    # 用户主动取消（停止任务）不触发降级。
    "llm_fallback": ["claude"],
    "llm": {
        "claude": {
            "type": "claude-cli",
            "model": "",        # e.g. "claude-haiku-4-5-20251001" for faster polish
        },
        # Codex proxy CLI（`codex -p proxy exec`）。实测：简单 prompt 8.8s、
        # 真实 polish 分块 13.0s，与 claude -p 同一量级。答案从 `-o <file>`
        # 读，因为 codex 会把 agent 过程打到 stdout。
        # timeout 单独给一个更短的值：备选不该占用主 provider 那份很宽松的预算。
        # 实测（走代理）：简单 prompt 8.4s、polish 分块 13s、5 行的
        # caption_review 批次 17.2s——300s 是失败上限，不是工作预算。
        "codex_proxy": {
            "type": "codex-cli",
            # 显式指定主模型，避免切换顺序依赖 proxy profile 的当前默认值。
            "model": "gpt-5.6-sol",
            # 模型容量不足或当前模型用量已满时按此顺序换模型重试。
            "models": ["gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.5"],
            "profile": "proxy", # 对应 codex -p proxy
            "args": [],         # 额外命令行参数
            "timeout": 300,
        },
        # Personal Codex CLI. An explicit empty profile means plain
        # `codex exec`, with no `-p proxy`; its MCP setup comes from the
        # personal Codex account/configuration.
        "codex_personal": {
            "type": "codex-cli",
            "model": "",
            "models": [],
            "profile": "",
            "args": [],
            "timeout": 300,
        },
        "openai": {
            "type": "openai",
            "api_key": "",
            "model": "gpt-4o",
            "base_url": "https://api.openai.com/v1",
        },
        "gemini": {
            "type": "gemini",
            "api_key": "",
            "model": "gemini-1.5-pro",
        },
    },
    # ── 音频高级选项（一般不需要修改）─────────────────────────────────────
    "audio": {
        # AudioDeviceMonitor 的兜底唤醒间隔（秒）。HAL listener 失效时的自愈
        # 上限——平时不会触发；联调可调小到 5。
        "monitor_safety_timeout_sec": 30.0,
        # 自动探测 Multi-Output Device 时匹配的设备名（简中 / 繁中 / 英）。
        # 若你在 Audio MIDI Setup 里把 Multi-Output 设备重命名了，
        # 把那个名字加进来即可恢复自动探测。
        "multi_output_device_names": [
            "Multi-Output Device", "多输出设备", "多重輸出裝置",
        ],
        # 录音时检查是否有 App 绕过多输出设备、直接往 BlackHole 输出（自己听不到）；
        # 发现就把 BlackHole 实时转发到当前耳机/扬声器。开始录音时查一次，之后由
        # CoreAudio 的进程/设备变化事件触发（不轮询）。macOS 14.2+。
        "passthrough_bypass": True,
    },
    # ── 流水线 Prompt 模板 ───────────────────────────────────────────────
    # The pipeline reads each prompt via `_resolve_prompt(cfg, key, mode)`.
    # The defaults defined above as `_PROMPT_DEFAULTS` are deep-merged with
    # any user overrides from `config.jsonc`; partial overrides (e.g. just
    # `prompts.meeting.notes_zh`) keep the other keys at their defaults.
    #
    # `copy.deepcopy` is defensive — `_deep_merge` shallow-copies each
    # nesting level, so without this any in-place mutation of
    # `cfg["prompts"][...]` would silently corrupt `_PROMPT_DEFAULTS` /
    # the module-level `DEFAULT_CONFIG` shared across the process. The
    # current call sites never mutate, but the copy is cheap insurance.
    "prompts": copy.deepcopy(_PROMPT_DEFAULTS),
}


def _deep_merge(base: dict, override: dict) -> dict:
    """override 覆盖 base，嵌套 dict 递归合并。"""
    result = base.copy()
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _strip_jsonc_comments(text: str) -> str:
    """剥离 // 行注释，使 JSONC 文件可被标准 json 解析。"""
    import re
    # 匹配字符串内容（跳过）或 // 注释（替换为空）
    pattern = re.compile(r'"(?:[^"\\]|\\.)*"|//[^\n]*')
    return pattern.sub(lambda m: m.group(0) if m.group(0).startswith('"') else "", text)


def _load_hotword_file() -> str:
    """Read `stt.funasr.hotword` out of hotword.jsonc, or "" if absent.

    Never raises: a hand-broken hotword file must not stop the tool from
    recording — it just means no contextual biasing this run.
    """
    if not HOTWORD_FILE.exists():
        return ""
    try:
        data = json.loads(
            _strip_jsonc_comments(HOTWORD_FILE.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValueError) as e:
        _log("WARN", f"hotword file unreadable, ignoring: "
                     f"{type(e).__name__}: {e}")
        return ""
    if isinstance(data, dict):
        hw = data.get("hotword")
        if isinstance(hw, list):          # tolerate a list of terms
            hw = " ".join(str(t) for t in hw)
        return (hw or "").strip()
    return ""


def _load_hotword_store() -> dict:
    """Read hotword.jsonc as a store: terms plus per-term bookkeeping.

    Backward compatible in both directions. A flat `{"hotword": "a b c"}`
    file — everything written before this existed, and anything a human
    hand-edits — loads as all-rolling with no history, and the flat key is
    still written on every save so the file stays greppable and older builds
    keep working.

    - `pinned`  terms that must never be evicted (workspace names from
                Notion, or anything the user adds by hand). They are
                authoritative; a one-off token mined from one meeting has no
                business pushing a colleague's name out of the list.
    - `hits` / `last_seen`  how often and how recently a term actually showed
                up in a transcript. Eviction reads these instead of insertion
                order, so a term added ten meetings ago but still in daily
                use outranks yesterday's garbage.
    """
    empty = {"terms": [], "phrases": [], "pinned": set(), "hits": {},
             "last_seen": {}, "epoch": 0}
    if not HOTWORD_FILE.exists():
        return empty
    try:
        data = json.loads(
            _strip_jsonc_comments(HOTWORD_FILE.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValueError) as e:
        _log("WARN", f"hotword file unreadable, ignoring: "
                     f"{type(e).__name__}: {e}")
        return empty
    if not isinstance(data, dict):
        return empty
    hw = data.get("hotword")
    if isinstance(hw, list):
        hw = " ".join(str(t) for t in hw)
    terms = (hw or "").split()
    pinned_raw = data.get("pinned")
    if isinstance(pinned_raw, str):
        pinned_raw = pinned_raw.split()
    pinned = {str(t).lower() for t in (pinned_raw or [])}
    # Pinned terms missing from `hotword` are still part of the list: that is
    # how a hand-edited `pinned` entry takes effect without also being typed
    # into the flat string.
    known = {t.lower() for t in terms}
    for t in (pinned_raw or []):
        if str(t).lower() not in known:
            terms.append(str(t))
    def _num_map(key):
        got = data.get(key)
        if not isinstance(got, dict):
            return {}
        out = {}
        for k, v in got.items():
            try:
                out[str(k).lower()] = int(v)
            except (TypeError, ValueError):
                continue
        return out
    try:
        epoch = int(data.get("epoch") or 0)
    except (TypeError, ValueError):
        epoch = 0
    raw_phrases = data.get("phrases")
    if isinstance(raw_phrases, str):
        raw_phrases = [raw_phrases]
    phrases, seen_p = [], set()
    for ph in (raw_phrases or []):
        ph = " ".join(str(ph).split())
        # A phrase with no space belongs in `hotword`; keeping it here too
        # would just be a second place to look for the same term.
        if ph and " " in ph and ph.lower() not in seen_p:
            seen_p.add(ph.lower())
            phrases.append(ph)
    return {"terms": terms, "phrases": phrases, "pinned": pinned,
            "hits": _num_map("hits"), "last_seen": _num_map("last_seen"),
            "epoch": epoch}


def _load_hotword_file() -> str:
    """Read `stt.funasr.hotword` out of hotword.jsonc, or "" if absent.

    Never raises: a hand-broken hotword file must not stop the tool from
    recording — it just means no contextual biasing this run.
    """
    return " ".join(_load_hotword_store()["terms"]).strip()


def _save_hotword_file(hotword: str, store: "dict | None" = None) -> None:
    """Write hotword.jsonc, keeping the header comment that explains why the
    file is separate (and gitignored).

    `hotword` stays the first key and the source of truth for the term list,
    so the file remains readable and hand-editable. The bookkeeping keys are
    written only when there is something to record.
    """
    payload: dict = {"hotword": hotword}
    if store and store.get("phrases"):
        # Multi-word terms live here because the flat string above is
        # space-separated and cannot express them. sherpa encodes a whole
        # line, so `Cloud SQL` biases correctly (measured); most GCP service
        # names are two words, which used to be inexpressible.
        payload["phrases"] = list(store["phrases"])
    if store:
        kept = {t.lower() for t in hotword.split()}
        pinned = sorted(t for t in hotword.split()
                        if t.lower() in (store.get("pinned") or set()))
        if pinned:
            payload["pinned"] = pinned
        hits = {k: v for k, v in (store.get("hits") or {}).items()
                if k in kept and v}
        if hits:
            payload["hits"] = dict(sorted(hits.items()))
        last = {k: v for k, v in (store.get("last_seen") or {}).items()
                if k in kept and v}
        if last:
            payload["last_seen"] = dict(sorted(last.items()))
        if store.get("epoch"):
            payload["epoch"] = int(store["epoch"])
    body = json.dumps(payload, ensure_ascii=False, indent=2)
    header = "\n".join((
        "// ASR 热词（空格分隔），由每次纪要生成后自动维护。",
        "// 单独成文件、且不入版本库：热词会累积同事姓名、客户名、内部代号，",
        "// 属于本地数据，不该随项目发布。模板见 hotword.jsonc.example。",
        "//",
        "// hotword   单词词表，空格分隔；手工增删这一行即可。",
        "// phrases   多词术语（含空格），如 \"Cloud SQL\" / \"error budget\"。",
        "//           空格分隔的 hotword 表达不了它们，所以单列一个数组。",
        "//           实时字幕的流式识别不使用热词；离线转写、二次校验和翻译术语表使用。",
        "// pinned    永不淘汰的词（Notion 导入的成员/项目名，或你手工钉的）。",
        "//           手工往 pinned 里加词即可生效，不必同时写进 hotword。",
        "// hits      该词在历次转写中出现的次数。",
        "// last_seen 该词最近一次出现时的 epoch（下面的计数器）。",
        "// epoch     热词更新次数；淘汰时按 (last_seen, hits) 从小到大清理，",
        "//           所以「十次会议前加入但仍在天天用」的词优于「昨天的垃圾词」。",
    ))
    HOTWORD_FILE.write_text(f"{header}\n{body}\n", encoding="utf-8")


def load_config() -> dict:
    CONFIG_DIR.mkdir(exist_ok=True)
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, encoding="utf-8") as f:
            on_disk = json.loads(_strip_jsonc_comments(f.read()))
        cfg = _deep_merge(DEFAULT_CONFIG, on_disk)
        # Before provider_chain existed, users selected the Calendar backend
        # with `calendar.provider`. Do not let the new default chain silently
        # override that explicit legacy choice after deep merging.
        disk_calendar = on_disk.get("calendar") if isinstance(on_disk, dict) else None
        if (isinstance(disk_calendar, dict)
                and "provider_chain" not in disk_calendar
                and "provider" in disk_calendar):
            cfg.setdefault("calendar", {})["provider_chain"] = \
                disk_calendar["provider"]
    else:
        cfg = copy.deepcopy(DEFAULT_CONFIG)
    # hotword.jsonc wins when it has content; an inline config.jsonc value
    # still works so an existing setup keeps its list until the next
    # extraction migrates it out (see _persist_hotwords).
    _hw_store = _load_hotword_store()
    hw = " ".join(_hw_store["terms"]).strip()
    if hw:
        cfg.setdefault("stt", {}).setdefault("funasr", {})["hotword"] = hw
    if _hw_store["phrases"]:
        # Kept separate from the flat string, which is space-separated and so
        # cannot hold a multi-word term. Only consumers that can use a phrase
        # read this (qwen glossary, caption casing).
        cfg.setdefault("stt", {}).setdefault("funasr", {})[
            "hotword_phrases"] = list(_hw_store["phrases"])
    _apply_audio_overrides(cfg)
    return cfg


def save_config(cfg: dict):
    """Save cfg to CONFIG_FILE.

    When the existing file is a parseable JSONC document, edit it in place
    so that comments, blank lines and key ordering are preserved — only the
    leaf values that actually differ between `cfg` and disk are rewritten.
    Falls back to a plain `json.dump` (comments dropped) when there is no
    existing file, the existing file is unparseable, or any diff can't be
    applied line-locally (e.g. a brand-new key was introduced).
    """
    CONFIG_DIR.mkdir(exist_ok=True)
    if _save_config_preserving_comments(cfg):
        return
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(_config_for_disk(cfg, {}), f, ensure_ascii=False, indent=2)


def _set_nested(d: dict, path: "tuple[str, ...]", value) -> None:
    for k in path[:-1]:
        nxt = d.get(k)
        if not isinstance(nxt, dict):
            nxt = d[k] = {}
        d = nxt
    d[path[-1]] = value


def update_config_values(cfg: dict, updates: "dict[tuple[str, ...], object]") -> None:
    """Change just these settings — in the running `cfg` AND in config.jsonc.

    The settings form changes one control at a time. `save_config(cfg)`
    diffs the WHOLE runtime config (defaults merged in) against the file,
    so any default key the file lacks would knock it off the comment-
    preserving path. This diffs the FILE against itself plus `updates`
    instead: only these leaves change, the user's comments and every other
    value stay byte-identical. A file that does not parse is never
    overwritten — that would silently throw away the user's hand edits.
    """
    for path, value in updates.items():
        _set_nested(cfg, path, value)
    try:
        text = CONFIG_FILE.read_text(encoding="utf-8")
    except FileNotFoundError:
        text = None
    if text is None:
        on_disk: dict = {}
    else:
        try:
            on_disk = json.loads(_strip_jsonc_comments(text))
        except (json.JSONDecodeError, ValueError) as e:
            raise ValueError(f"config.jsonc 无法解析，未写入：{e}") from e
    new = copy.deepcopy(on_disk)
    for path, value in updates.items():
        _set_nested(new, path, value)
    if _save_config_preserving_comments(new):
        _log("CONFIG", "settings: " + ", ".join(
            f"{'.'.join(p)}={json.dumps(v, ensure_ascii=False)}"
            for p, v in updates.items()))
        return
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(_config_for_disk(new, {}), f, ensure_ascii=False, indent=2)
    _log("CONFIG", f"settings: rewrote config.jsonc without comments for "
                   f"{[ '.'.join(p) for p in updates ]}")


# The settings form (配置 → 常用设置): the handful of options people actually
# change, as controls instead of JSONC. Everything else stays in the advanced
# editor. Rows are (kind, config path, label id, choices):
#   combo    — one of `choices`, stored as-is
#   fallback — one of `choices`, stored as a one-item list ("" → [])
#   spk      — switch stored as "cam++" / ""
#   switch   — bool
# Every path must exist in the shipped config.jsonc (a test checks), so a
# change replaces one line in place and the user's comments survive.
_LLM_FORM_PROVIDERS = ("claude", "codex_proxy", "codex_personal")
_SETTINGS_SPEC = (
    ("ai", (
        ("combo", ("polish_provider",), "polish", _LLM_FORM_PROVIDERS),
        ("combo", ("meeting_notes_provider",), "notes", _LLM_FORM_PROVIDERS),
        ("fallback", ("llm_fallback",), "fallback", ("",) + _LLM_FORM_PROVIDERS),
    )),
    ("stt", (
        ("spk", ("stt", "funasr", "spk_model"), "spk", None),
    )),
    ("captions", (
        ("combo", ("live_captions", "mt_provider"), "mt",
         ("hymt", "qwen", "nllb", "marian")),
        ("switch", ("live_captions", "refine"), "refine", None),
        ("switch", ("live_captions", "speaker_id", "enabled"), "speaker", None),
        ("switch", ("live_captions", "review", "enabled"), "review", None),
    )),
    ("hotwords", (
        ("switch", ("hotwords", "auto_update"), "hotwords", None),
    )),
)
_SETTINGS_PATHS = tuple(row[1] for _, rows in _SETTINGS_SPEC for row in rows)


def _config_for_disk(cfg: dict, on_disk: dict) -> dict:
    """`cfg` minus what `load_config` merged in from gitignored hotword.jsonc.

    The runtime config carries the whole hotword list (colleague and customer
    names) in `stt.funasr.hotword` / `hotword_phrases`. Every GUI preference
    save passes that runtime dict here, so without this the list was copied
    into the TRACKED config.jsonc (found 2026-10-30 after a caption-language
    switch). config.jsonc's `hotword` is always written empty (the documented
    invariant; also what `_migrate_inline_hotword` relies on) and only where
    the file already has the key — adding one would force the comment-losing
    fallback. `hotword_phrases` is runtime-only and never written.
    """
    out = copy.deepcopy(cfg)
    funasr = out.get("stt", {}).get("funasr")
    if isinstance(funasr, dict):
        disk = (on_disk.get("stt") or {}).get("funasr") or {}
        funasr.pop("hotword_phrases", None)
        if "hotword" in disk or not on_disk:
            funasr["hotword"] = ""
        else:
            funasr.pop("hotword", None)
    return out


def _resolve_prompt(cfg: dict, key: str, mode: str | None = None) -> str:
    """Resolve a pipeline prompt.

    Two layouts are supported:

      * Top-level (mode-agnostic) — ``cfg["prompts"][key]``. Used for
        prompts whose behaviour doesn't change between ``meeting`` and
        ``interview`` (e.g. ``polish``).
      * Mode-scoped — ``cfg["prompts"][mode][key]``. Used for prompts
        that legitimately differ per mode (``notes_zh`` / ``notes_en``).

    ``mode=None`` selects the top-level layout. ``mode="meeting"`` or
    ``"interview"`` selects the mode-scoped layout. The same shape is
    expected in ``DEFAULT_CONFIG["prompts"]`` as the fallback.

    Each value may be either:

      * ``str``       — used verbatim.
      * ``list[str]`` — joined with ``"\\n"``. JSON forbids literal newlines
                        inside a string, so users typically write long
                        multi-line prompts as an array of lines in
                        ``config.jsonc`` — this loader accepts that form.

    Raises ``TypeError`` if the resolved value is neither ``str`` nor
    ``list[str]``. Raises ``KeyError`` if the default itself is missing
    (i.e. an unknown ``mode`` / ``key`` combination — should not happen
    for the canonical prompts shipped in ``_PROMPT_DEFAULTS``).

    The returned string still contains the literal ``{transcript}`` token;
    callers substitute it with ``str.replace`` (not ``str.format``) so
    other braces in the user's prompt do not need to be escaped.
    """
    user_prompts = cfg.get("prompts") if isinstance(cfg, dict) else None

    def _lookup_user() -> "object | None":
        if not isinstance(user_prompts, dict):
            return None
        if mode is None:
            return user_prompts.get(key)
        mode_block = user_prompts.get(mode)
        if not isinstance(mode_block, dict):
            return None
        return mode_block.get(key)

    user_value = _lookup_user()
    if user_value is None:
        # KeyError here surfaces a programming bug (unknown mode/key) —
        # the user can't cause it, so let it propagate.
        default_block = DEFAULT_CONFIG["prompts"]
        value: object = default_block[key] if mode is None else default_block[mode][key]
    else:
        value = user_value
    if isinstance(value, list):
        return "\n".join(str(line) for line in value)
    if isinstance(value, str):
        return value
    path = f"prompts.{key}" if mode is None else f"prompts.{mode}.{key}"
    raise TypeError(
        f"{path} must be str or list[str], got {type(value).__name__}"
    )


def _save_config_preserving_comments(cfg: dict) -> bool:
    """Patch `CONFIG_FILE` in place so that JSONC comments survive a
    ``config --set`` operation.

    Algorithm:
      1. Read existing file as text + parse the comment-stripped JSON to
         know each key's current value.
      2. Diff the parsed existing dict against `cfg` and collect a list of
         ``(path, new_value)`` leaf changes. ``path`` is a tuple of keys
         from root, e.g. ``("stt", "funasr", "workers")``.
      3. Walk the file line by line. Track the scope (a stack of dict
         keys) by recognising ``"key": {`` as a scope-open and a leading
         ``}`` on a stripped line as a scope-close.
      4. When a line ``"key": <value>...`` matches a pending diff, splice
         in the new value at the front of `<value>` and keep the trailing
         comma / whitespace / inline ``// comment`` exactly as written.

    Returns True on a successful in-place write. Returns False (with a
    diagnostic ``[CONFIG]`` log line) when the in-place strategy can't
    handle the change — the caller then falls back to ``json.dump``.
    """
    if not CONFIG_FILE.exists():
        return False
    try:
        text = CONFIG_FILE.read_text(encoding="utf-8")
        existing = json.loads(_strip_jsonc_comments(text))
    except (OSError, json.JSONDecodeError, ValueError) as e:
        _log("CONFIG", f"in-place save: parse failed: {type(e).__name__}: {e}")
        return False
    cfg = _config_for_disk(cfg, existing)

    diffs: list[tuple[tuple[str, ...], object]] = []

    def _collect(old, new, prefix):
        if isinstance(new, dict) and isinstance(old, dict):
            for k in new:
                if k not in old:
                    diffs.append((prefix + (k,), new[k]))
                else:
                    _collect(old[k], new[k], prefix + (k,))
            return
        if new != old:
            diffs.append((prefix, new))

    _collect(existing, cfg, ())
    if not diffs:
        return True

    import re
    KEY_RE = re.compile(
        r'^(?P<indent>\s*)"(?P<key>(?:\\.|[^"\\])*)"\s*:\s*(?P<rest>.*)$'
    )

    lines = text.splitlines(keepends=True)
    pending: dict[tuple[str, ...], object] = {p: v for p, v in diffs}
    scope: list[str] = []

    for i, raw in enumerate(lines):
        # Strip the line terminator so KEY_RE works regardless of CRLF / LF;
        # rebuild it from the original `raw` after the substitution.
        line = raw.rstrip("\n").rstrip("\r")
        eol = raw[len(line):]
        m = KEY_RE.match(line)
        if m:
            key = m.group("key")
            rest = m.group("rest").rstrip()
            current_path = tuple(scope) + (key,)

            if rest == "{":
                scope.append(key)
                continue
            if rest.startswith("{") and rest != "{":
                _log("CONFIG", f"in-place save: inline object at {current_path}; "
                               f"falling back to json.dump")
                return False

            if current_path in pending:
                new_val = pending.pop(current_path)
                # Find old value via the parsed existing dict.
                cursor: object = existing
                try:
                    for k in current_path:
                        cursor = cursor[k]  # type: ignore[index]
                except (KeyError, TypeError):
                    return False
                old_json = json.dumps(cursor, ensure_ascii=False)
                new_json = json.dumps(new_val, ensure_ascii=False)
                if not rest.startswith(old_json):
                    _log("CONFIG", f"in-place save: value mismatch at {current_path}; "
                                   f"expected start={old_json!r} got={rest[:40]!r}; "
                                   f"falling back to json.dump")
                    return False
                trailer = rest[len(old_json):]  # ',' + ' // comment' or ''
                lines[i] = f"{m.group('indent')}\"{key}\": {new_json}{trailer}{eol}"
            continue

        # Non-key line: detect scope close on a stripped, comment-less view.
        commentless = re.sub(r'//.*$', '', line)
        if commentless.strip().startswith("}") and scope:
            scope.pop()

    if pending:
        # Try to splice in **new top-level keys** (the common case of a
        # schema bump — e.g. adding a "prompts" section to an existing
        # user config) before falling back to a comment-destroying full
        # rewrite. Nested missing-key inserts are too brittle to do
        # line-locally, so we still bail on those.
        new_top_level: list[tuple[str, object]] = []
        other_unapplied: list[tuple[str, ...]] = []
        for path, value in pending.items():
            if len(path) == 1 and path[0] not in existing:
                new_top_level.append((path[0], value))
            else:
                other_unapplied.append(path)
        if other_unapplied:
            _log("CONFIG", f"in-place save: {len(other_unapplied)} non-top-level "
                           f"diff(s) unapplied (keys: {other_unapplied}); "
                           f"falling back to json.dump")
            return False
        if not _append_new_top_level_keys(lines, new_top_level):
            return False

    CONFIG_FILE.write_text("".join(lines), encoding="utf-8")
    return True


def _append_new_top_level_keys(
    lines: list[str], new_entries: list[tuple[str, object]]
) -> bool:
    """Splice ``new_entries`` into the in-memory line list ``lines`` so the
    result is the same JSONC document with each new top-level key inserted
    just before the root closing brace. Returns True on success (caller
    writes the lines back to disk), False on a structural surprise that
    can't be handled safely (caller falls back to ``json.dump``).

    The previous last top-level entry's line gets a trailing comma added
    if it didn't already have one. Inline ``// comments`` on that line are
    preserved.
    """
    if not new_entries:
        return True
    import re

    # Locate the root closing brace (last "}" on its own line, ignoring
    # inline comments). We can't be smarter than "last `}`" because we
    # don't track scope here — but this is sufficient since JSONC files
    # produced by this codebase always end with `}\n`.
    closing_idx = None
    for i in range(len(lines) - 1, -1, -1):
        commentless = re.sub(r'//.*$', '', lines[i])
        if commentless.strip() == "}":
            closing_idx = i
            break
    if closing_idx is None:
        _log("CONFIG", "in-place save: no root closing brace; "
                       "falling back to json.dump")
        return False

    # Ensure the previous last content line ends with a comma so the
    # inserted block parses cleanly. Walk backwards over blank /
    # comment-only lines.
    for j in range(closing_idx - 1, -1, -1):
        commentless = re.sub(r'//.*$', '', lines[j]).strip()
        if not commentless:
            continue
        cur = lines[j]
        cur_no_eol = cur.rstrip("\r\n")
        eol = cur[len(cur_no_eol):]
        # Split inline `// comment` off (respecting strings is overkill
        # here — JSONC values containing `//` are rare and we only need
        # to NOT touch the comment side).
        body = cur_no_eol
        comment = ""
        m_cmt = re.search(r'\s*//.*$', cur_no_eol)
        if m_cmt:
            body = cur_no_eol[:m_cmt.start()]
            comment = cur_no_eol[m_cmt.start():]
        body_rstripped = body.rstrip()
        if not body_rstripped.endswith(",") and not body_rstripped.endswith("{"):
            trailing_ws = body[len(body_rstripped):]
            lines[j] = body_rstripped + "," + trailing_ws + comment + eol
        break

    # Render each new entry as a 2-space-indented JSON block and splice
    # in. Lines from ``json.dumps({k: v}, indent=2)`` already have the
    # right indent for top-level placement; we strip the outer braces.
    insert_block: list[str] = []
    for idx, (key, value) in enumerate(new_entries):
        formatted = json.dumps({key: value}, ensure_ascii=False, indent=2)
        inner = formatted.split("\n")[1:-1]
        # If not the last new entry, the last line gets a trailing comma.
        if idx < len(new_entries) - 1:
            inner[-1] = inner[-1] + ","
        insert_block.extend(line + "\n" for line in inner)

    lines[closing_idx:closing_idx] = insert_block
    return True


# ── 音频输出切换 ──────────────────────────────────────────────────────────────

def _set_default_output_for(selector: str, device_name: str):
    """Internal: write `device_name` to the macOS HAL property identified by
    `selector` ('dOut' = media default, 'sOut' = system default / volume-key target).
    No-op on non-macOS. Prints a warning if no device with that name is found.
    """
    if sys.platform != "darwin":
        return
    import ctypes, ctypes.util, struct

    ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))

    class _Addr(ctypes.Structure):
        _fields_ = [("sel", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("elem", ctypes.c_uint32)]

    def _fcc(s):
        return struct.unpack(">I", s.encode())[0]

    kSystem = 1
    kGlobal = _fcc("glob")

    addr = _Addr(_fcc("dev#"), kGlobal, 0)
    sz = ctypes.c_uint32(0)
    ca.AudioObjectGetPropertyDataSize(kSystem, ctypes.byref(addr), 0, None, ctypes.byref(sz))
    ids = (ctypes.c_uint32 * (sz.value // 4))()
    ca.AudioObjectGetPropertyData(kSystem, ctypes.byref(addr), 0, None, ctypes.byref(sz), ids)

    kUTF8 = 0x08000100
    for dev_id in ids:
        cf_str = ctypes.c_void_p(0)
        sz2 = ctypes.c_uint32(ctypes.sizeof(ctypes.c_void_p))
        ca.AudioObjectGetPropertyData(
            dev_id, ctypes.byref(_Addr(_fcc("lnam"), kGlobal, 0)),
            0, None, ctypes.byref(sz2), ctypes.byref(cf_str),
        )
        if not cf_str.value:
            continue
        buf = ctypes.create_string_buffer(512)
        if cf.CFStringGetCString(cf_str, buf, 512, kUTF8):
            if buf.value.decode("utf-8") == device_name:
                val = ctypes.c_uint32(dev_id)
                ca.AudioObjectSetPropertyData(
                    kSystem, ctypes.byref(_Addr(_fcc(selector), kGlobal, 0)),
                    0, None, ctypes.c_uint32(4), ctypes.byref(val),
                )
                return
    _log("WARN", f"set_default_output_for({selector}): device {device_name!r} not found")


def switch_output(device_name: str):
    """Switch the macOS *media* default output (kAudioHardwarePropertyDefaultOutputDevice).
    This is where most applications route audio. macOS only; no-op on other platforms.
    """
    _set_default_output_for("dOut", device_name)


def switch_system_output(device_name: str):
    """Switch the macOS *system* default output (kAudioHardwarePropertyDefaultSystemOutputDevice).
    This is the device the hardware volume keys (F11/F12, Touch Bar, menu-bar slider) target.
    Distinct from switch_output() so recording-start can leave the volume-key device alone
    while routing media through the Multi-Output Device. macOS only.
    """
    _set_default_output_for("sOut", device_name)


def _get_output_device_for_selector(selector: str) -> str | None:
    """Return the name of the macOS device pointed to by a CoreAudio HAL selector.

    selector="dOut" → kAudioHardwarePropertyDefaultOutputDevice
        — the device media (Apple Music, Safari, our own playback) currently
          targets. When we switch_output() this is what we change.

    selector="sOut" → kAudioHardwarePropertyDefaultSystemOutputDevice
        — the physical device macOS uses for system sounds. macOS keeps this
          synchronized with the actual hardware path (e.g., switches to
          'External Headphones' when headphones are plugged in) even if the
          user / our app has overridden the regular default to some aggregate.
          This is what we want for "restore at exit": the user's real device.
    """
    if sys.platform != "darwin":
        return None
    import ctypes, ctypes.util, struct

    ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))

    class _Addr(ctypes.Structure):
        _fields_ = [("sel", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("elem", ctypes.c_uint32)]

    def _fcc(s):
        return struct.unpack(">I", s.encode())[0]

    kSystem, kGlobal, kUTF8 = 1, _fcc("glob"), 0x08000100

    dev_id = ctypes.c_uint32(0)
    sz = ctypes.c_uint32(4)
    ca.AudioObjectGetPropertyData(
        kSystem, ctypes.byref(_Addr(_fcc(selector), kGlobal, 0)),
        0, None, ctypes.byref(sz), ctypes.byref(dev_id),
    )
    if not dev_id.value:
        return None

    cf_str = ctypes.c_void_p(0)
    sz2 = ctypes.c_uint32(ctypes.sizeof(ctypes.c_void_p))
    ca.AudioObjectGetPropertyData(
        dev_id.value, ctypes.byref(_Addr(_fcc("lnam"), kGlobal, 0)),
        0, None, ctypes.byref(sz2), ctypes.byref(cf_str),
    )
    if not cf_str.value:
        return None
    buf = ctypes.create_string_buffer(512)
    return buf.value.decode("utf-8") if cf.CFStringGetCString(cf_str, buf, 512, kUTF8) else None


def _get_current_output_device() -> str | None:
    """Name of the current media output target (kAudioHardwarePropertyDefaultOutputDevice).

    This is what switch_output() writes, and can be the aggregate when we're
    capturing. For the user's actual physical device use _get_system_output_device().
    """
    return _get_output_device_for_selector("dOut")


def _get_system_output_device() -> str | None:
    """Name of the user's current physical output device.

    macOS keeps kAudioHardwarePropertyDefaultSystemOutputDevice tracking the
    real hardware path independently of any override on the regular default —
    so plugging in headphones updates this even while our aggregate is the
    media default.
    """
    return _get_output_device_for_selector("sOut")


def get_device_volume(device_name: str) -> float | None:
    """Get master output volume (0.0–1.0) for a named device. macOS only."""
    if sys.platform != "darwin":
        return None
    import ctypes, ctypes.util, struct

    ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))

    class _Addr(ctypes.Structure):
        _fields_ = [("sel", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("elem", ctypes.c_uint32)]

    def _fcc(s):
        return struct.unpack(">I", s.encode())[0]

    kSystem, kGlobal, kUTF8 = 1, _fcc("glob"), 0x08000100
    kScopeOutput = _fcc("outp")

    sz = ctypes.c_uint32(0)
    ca.AudioObjectGetPropertyDataSize(kSystem, ctypes.byref(_Addr(_fcc("dev#"), kGlobal, 0)), 0, None, ctypes.byref(sz))
    ids = (ctypes.c_uint32 * (sz.value // 4))()
    ca.AudioObjectGetPropertyData(kSystem, ctypes.byref(_Addr(_fcc("dev#"), kGlobal, 0)), 0, None, ctypes.byref(sz), ids)

    for dev_id in ids:
        cf_str = ctypes.c_void_p(0)
        sz2 = ctypes.c_uint32(ctypes.sizeof(ctypes.c_void_p))
        ca.AudioObjectGetPropertyData(dev_id, ctypes.byref(_Addr(_fcc("lnam"), kGlobal, 0)), 0, None, ctypes.byref(sz2), ctypes.byref(cf_str))
        if not cf_str.value:
            continue
        buf = ctypes.create_string_buffer(512)
        if not cf.CFStringGetCString(cf_str, buf, 512, kUTF8):
            continue
        if buf.value.decode("utf-8") != device_name:
            continue
        # 'vmvc' = virtual master volume (Mac built-in audio); 'volu' = per-channel (USB/BT)
        for (prop, elems) in ((_fcc("vmvc"), (0,)), (_fcc("volu"), (0, 1))):
            for elem in elems:
                vol = ctypes.c_float(0.0)
                sz3 = ctypes.c_uint32(4)
                ret = ca.AudioObjectGetPropertyData(
                    dev_id, ctypes.byref(_Addr(prop, kScopeOutput, elem)),
                    0, None, ctypes.byref(sz3), ctypes.byref(vol),
                )
                if ret == 0:
                    return vol.value
    return None


def set_device_volume(device_name: str, volume: float):
    """Set output volume (0.0–1.0) on a named device. macOS only; no-op elsewhere."""
    if sys.platform != "darwin":
        return
    import ctypes, ctypes.util, struct

    ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))

    class _Addr(ctypes.Structure):
        _fields_ = [("sel", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("elem", ctypes.c_uint32)]

    def _fcc(s):
        return struct.unpack(">I", s.encode())[0]

    kSystem, kGlobal, kUTF8 = 1, _fcc("glob"), 0x08000100
    kScopeOutput = _fcc("outp")
    volume = max(0.0, min(1.0, volume))

    sz = ctypes.c_uint32(0)
    ca.AudioObjectGetPropertyDataSize(kSystem, ctypes.byref(_Addr(_fcc("dev#"), kGlobal, 0)), 0, None, ctypes.byref(sz))
    ids = (ctypes.c_uint32 * (sz.value // 4))()
    ca.AudioObjectGetPropertyData(kSystem, ctypes.byref(_Addr(_fcc("dev#"), kGlobal, 0)), 0, None, ctypes.byref(sz), ids)

    for dev_id in ids:
        cf_str = ctypes.c_void_p(0)
        sz2 = ctypes.c_uint32(ctypes.sizeof(ctypes.c_void_p))
        ca.AudioObjectGetPropertyData(dev_id, ctypes.byref(_Addr(_fcc("lnam"), kGlobal, 0)), 0, None, ctypes.byref(sz2), ctypes.byref(cf_str))
        if not cf_str.value:
            continue
        buf = ctypes.create_string_buffer(512)
        if not cf.CFStringGetCString(cf_str, buf, 512, kUTF8):
            continue
        if buf.value.decode("utf-8") != device_name:
            continue
        vol = ctypes.c_float(volume)
        # Try 'vmvc' first (virtual master — Mac built-in / headphone jack)
        ret = ca.AudioObjectSetPropertyData(
            dev_id, ctypes.byref(_Addr(_fcc("vmvc"), kScopeOutput, 0)),
            0, None, ctypes.c_uint32(4), ctypes.byref(vol),
        )
        if ret != 0:
            # Fallback: per-channel 'volu' (USB audio, some external DACs)
            for elem in (0, 1, 2):
                ca.AudioObjectSetPropertyData(
                    dev_id, ctypes.byref(_Addr(_fcc("volu"), kScopeOutput, elem)),
                    0, None, ctypes.c_uint32(4), ctypes.byref(vol),
                )
        return


def _ca_get_device_mute(device_name: str) -> bool | None:
    """Read the per-device mute flag (kAudioDevicePropertyMute, output scope,
    master element). Returns True/False if the property is implemented for the
    device, None if the device is missing or doesn't support the property.
    macOS only; returns None on other platforms.
    """
    if sys.platform != "darwin":
        return None
    import ctypes, ctypes.util, struct

    ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))

    class _Addr(ctypes.Structure):
        _fields_ = [("sel", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("elem", ctypes.c_uint32)]

    def _fcc(s):
        return struct.unpack(">I", s.encode())[0]

    kSystem, kGlobal, kUTF8 = 1, _fcc("glob"), 0x08000100
    kScopeOutput = _fcc("outp")

    sz = ctypes.c_uint32(0)
    ca.AudioObjectGetPropertyDataSize(kSystem, ctypes.byref(_Addr(_fcc("dev#"), kGlobal, 0)), 0, None, ctypes.byref(sz))
    ids = (ctypes.c_uint32 * (sz.value // 4))()
    ca.AudioObjectGetPropertyData(kSystem, ctypes.byref(_Addr(_fcc("dev#"), kGlobal, 0)), 0, None, ctypes.byref(sz), ids)

    for dev_id in ids:
        cf_str = ctypes.c_void_p(0)
        sz2 = ctypes.c_uint32(ctypes.sizeof(ctypes.c_void_p))
        ca.AudioObjectGetPropertyData(dev_id, ctypes.byref(_Addr(_fcc("lnam"), kGlobal, 0)), 0, None, ctypes.byref(sz2), ctypes.byref(cf_str))
        if not cf_str.value:
            continue
        buf = ctypes.create_string_buffer(512)
        if not cf.CFStringGetCString(cf_str, buf, 512, kUTF8):
            continue
        if buf.value.decode("utf-8") != device_name:
            continue
        muted = ctypes.c_uint32(0)
        sz3 = ctypes.c_uint32(4)
        ret = ca.AudioObjectGetPropertyData(
            dev_id, ctypes.byref(_Addr(_fcc("mute"), kScopeOutput, 0)),
            0, None, ctypes.byref(sz3), ctypes.byref(muted),
        )
        return bool(muted.value) if ret == 0 else None
    return None


def _ca_set_device_mute(device_name: str, muted: bool) -> bool:
    """Set the per-device mute flag (kAudioDevicePropertyMute, output scope,
    master element). Returns True on success, False on any failure (device not
    found, property not settable, OSStatus non-zero). macOS only; returns
    False on other platforms.
    """
    if sys.platform != "darwin":
        return False
    import ctypes, ctypes.util, struct

    ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))

    class _Addr(ctypes.Structure):
        _fields_ = [("sel", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("elem", ctypes.c_uint32)]

    def _fcc(s):
        return struct.unpack(">I", s.encode())[0]

    kSystem, kGlobal, kUTF8 = 1, _fcc("glob"), 0x08000100
    kScopeOutput = _fcc("outp")

    sz = ctypes.c_uint32(0)
    ca.AudioObjectGetPropertyDataSize(kSystem, ctypes.byref(_Addr(_fcc("dev#"), kGlobal, 0)), 0, None, ctypes.byref(sz))
    ids = (ctypes.c_uint32 * (sz.value // 4))()
    ca.AudioObjectGetPropertyData(kSystem, ctypes.byref(_Addr(_fcc("dev#"), kGlobal, 0)), 0, None, ctypes.byref(sz), ids)

    for dev_id in ids:
        cf_str = ctypes.c_void_p(0)
        sz2 = ctypes.c_uint32(ctypes.sizeof(ctypes.c_void_p))
        ca.AudioObjectGetPropertyData(dev_id, ctypes.byref(_Addr(_fcc("lnam"), kGlobal, 0)), 0, None, ctypes.byref(sz2), ctypes.byref(cf_str))
        if not cf_str.value:
            continue
        buf = ctypes.create_string_buffer(512)
        if not cf.CFStringGetCString(cf_str, buf, 512, kUTF8):
            continue
        if buf.value.decode("utf-8") != device_name:
            continue
        val = ctypes.c_uint32(1 if muted else 0)
        ret = ca.AudioObjectSetPropertyData(
            dev_id, ctypes.byref(_Addr(_fcc("mute"), kScopeOutput, 0)),
            0, None, ctypes.c_uint32(4), ctypes.byref(val),
        )
        return ret == 0
    return False


def _coreaudio_device_info() -> dict[str, str]:
    """Return {device_name: transport_type_fourcc} for all CoreAudio devices. macOS only.

    Common transport types:
      'bltn' built-in  |  'virt' virtual (BlackHole)  |  'aggt' aggregate (Multi-Output)
      'usb ' USB       |  'blue' Bluetooth             |  'blea' Bluetooth LE
    """
    if sys.platform != "darwin":
        return {}
    import ctypes, ctypes.util, struct

    ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))

    class _Addr(ctypes.Structure):
        _fields_ = [("sel", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("elem", ctypes.c_uint32)]

    def _fcc(s):
        return struct.unpack(">I", s.encode())[0]

    kSystem, kGlobal, kUTF8 = 1, _fcc("glob"), 0x08000100

    sz = ctypes.c_uint32(0)
    ca.AudioObjectGetPropertyDataSize(
        kSystem, ctypes.byref(_Addr(_fcc("dev#"), kGlobal, 0)), 0, None, ctypes.byref(sz)
    )
    ids = (ctypes.c_uint32 * (sz.value // 4))()
    ca.AudioObjectGetPropertyData(
        kSystem, ctypes.byref(_Addr(_fcc("dev#"), kGlobal, 0)), 0, None, ctypes.byref(sz), ids
    )

    result = {}
    for dev_id in ids:
        cf_str = ctypes.c_void_p(0)
        sz2 = ctypes.c_uint32(ctypes.sizeof(ctypes.c_void_p))
        ca.AudioObjectGetPropertyData(
            dev_id, ctypes.byref(_Addr(_fcc("lnam"), kGlobal, 0)),
            0, None, ctypes.byref(sz2), ctypes.byref(cf_str),
        )
        if not cf_str.value:
            continue
        buf = ctypes.create_string_buffer(512)
        if not cf.CFStringGetCString(cf_str, buf, 512, kUTF8):
            continue
        name = buf.value.decode("utf-8")

        transport = ctypes.c_uint32(0)
        sz3 = ctypes.c_uint32(4)
        ca.AudioObjectGetPropertyData(
            dev_id, ctypes.byref(_Addr(_fcc("tran"), kGlobal, 0)),
            0, None, ctypes.byref(sz3), ctypes.byref(transport),
        )
        result[name] = struct.pack(">I", transport.value).decode("latin-1")

    return result


def _coreaudio_device_raw_dump() -> list[dict]:
    """Enumerate every CoreAudio device with full diagnostic detail. macOS only.

    Each entry contains:
      id               AudioObjectID
      name             device name
      uid              kAudioDevicePropertyDeviceUID string ('' if not readable)
      class_id         4-char fourcc ('adev' regular, 'aagg' aggregate/multi-output, 'asub' sub-device) or ''
      class_status     OSStatus from the class fetch (0 = OK)
      transport        4-char fourcc ('bltn'/'usb '/'blue'/'blea'/'hdmi'/'virt'/'grup' ...) or ''
      transport_status OSStatus from the transport fetch
      sub_uids         list[str] of sub-device UIDs (only for class_id == 'aagg')

    Used by `devices --raw` and the recording/restore log injection points to
    diagnose mis-classified aggregates that bypass the name/transport
    heuristics in _is_physical_output / _transport_priority.
    """
    if sys.platform != "darwin":
        return []
    import ctypes, ctypes.util, struct

    ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
    cf.CFArrayGetCount.restype = ctypes.c_long
    cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
    cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
    cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFRelease.restype = None

    class _Addr(ctypes.Structure):
        _fields_ = [("sel", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("elem", ctypes.c_uint32)]

    def _fcc(s):
        return struct.unpack(">I", s.encode())[0]

    def _fcc_str(value: int) -> str:
        return struct.pack(">I", value).decode("latin-1") if value else ""

    kSystem, kGlobal, kUTF8 = 1, _fcc("glob"), 0x08000100

    sz = ctypes.c_uint32(0)
    ca.AudioObjectGetPropertyDataSize(
        kSystem, ctypes.byref(_Addr(_fcc("dev#"), kGlobal, 0)), 0, None, ctypes.byref(sz)
    )
    ids = (ctypes.c_uint32 * (sz.value // 4))()
    ca.AudioObjectGetPropertyData(
        kSystem, ctypes.byref(_Addr(_fcc("dev#"), kGlobal, 0)), 0, None, ctypes.byref(sz), ids
    )

    result: list[dict] = []
    for dev_id in ids:
        cf_str = ctypes.c_void_p(0)
        sz2 = ctypes.c_uint32(ctypes.sizeof(ctypes.c_void_p))
        name_status = ca.AudioObjectGetPropertyData(
            dev_id, ctypes.byref(_Addr(_fcc("lnam"), kGlobal, 0)),
            0, None, ctypes.byref(sz2), ctypes.byref(cf_str),
        )
        if name_status != 0 or not cf_str.value:
            continue
        buf = ctypes.create_string_buffer(512)
        if not cf.CFStringGetCString(cf_str, buf, 512, kUTF8):
            continue
        name = buf.value.decode("utf-8")

        cf_uid = ctypes.c_void_p(0)
        sz_uid = ctypes.c_uint32(ctypes.sizeof(ctypes.c_void_p))
        uid_status = ca.AudioObjectGetPropertyData(
            dev_id, ctypes.byref(_Addr(_fcc("uid "), kGlobal, 0)),
            0, None, ctypes.byref(sz_uid), ctypes.byref(cf_uid),
        )
        uid = ""
        if uid_status == 0 and cf_uid.value:
            buf_uid = ctypes.create_string_buffer(512)
            if cf.CFStringGetCString(cf_uid, buf_uid, 512, kUTF8):
                uid = buf_uid.value.decode("utf-8")

        cls = ctypes.c_uint32(0)
        sz3 = ctypes.c_uint32(4)
        class_status = ca.AudioObjectGetPropertyData(
            dev_id, ctypes.byref(_Addr(_fcc("clas"), kGlobal, 0)),
            0, None, ctypes.byref(sz3), ctypes.byref(cls),
        )

        tran = ctypes.c_uint32(0)
        sz4 = ctypes.c_uint32(4)
        tran_status = ca.AudioObjectGetPropertyData(
            dev_id, ctypes.byref(_Addr(_fcc("tran"), kGlobal, 0)),
            0, None, ctypes.byref(sz4), ctypes.byref(tran),
        )

        class_fourcc = _fcc_str(cls.value) if class_status == 0 else ""
        tran_fourcc = _fcc_str(tran.value) if tran_status == 0 else ""

        sub_uids: list[str] = []
        if class_fourcc == "aagg":
            # Use kAudioAggregateDevicePropertyComposition ('acom') — a CFDictionary
            # containing a 'subdevices' CFArray. The narrower 'agdv' /
            # kAudioAggregateDevicePropertyFullSubDeviceList selector returns
            # kAudioHardwareUnknownPropertyError ('who?') on at least some macOS
            # versions, so we read the composition dict directly.
            cf.CFStringCreateWithCString.restype = ctypes.c_void_p
            cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
            cf.CFDictionaryGetValue.restype = ctypes.c_void_p
            cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            cf.CFStringGetCString.restype = ctypes.c_bool
            cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
            kASCII = 0x600

            dict_ref = ctypes.c_void_p(0)
            dict_sz = ctypes.c_uint32(ctypes.sizeof(ctypes.c_void_p))
            comp_status = ca.AudioObjectGetPropertyData(
                dev_id, ctypes.byref(_Addr(_fcc("acom"), kGlobal, 0)),
                0, None, ctypes.byref(dict_sz), ctypes.byref(dict_ref),
            )
            if comp_status == 0 and dict_ref.value:
                key_sub = cf.CFStringCreateWithCString(None, b"subdevices", kASCII)
                key_uid = cf.CFStringCreateWithCString(None, b"uid", kASCII)
                try:
                    arr_ref = cf.CFDictionaryGetValue(dict_ref, key_sub) if key_sub else None
                    if arr_ref:
                        count = cf.CFArrayGetCount(arr_ref)
                        for i in range(count):
                            sub_dict = cf.CFArrayGetValueAtIndex(arr_ref, i)
                            if not sub_dict or not key_uid:
                                continue
                            uid_cfstr = cf.CFDictionaryGetValue(sub_dict, key_uid)
                            if not uid_cfstr:
                                continue
                            buf2 = ctypes.create_string_buffer(512)
                            if cf.CFStringGetCString(uid_cfstr, buf2, 512, kUTF8):
                                sub_uids.append(buf2.value.decode("utf-8"))
                finally:
                    if key_sub:
                        cf.CFRelease(key_sub)
                    if key_uid:
                        cf.CFRelease(key_uid)
                    cf.CFRelease(dict_ref)

        result.append({
            "id": int(dev_id),
            "name": name,
            "uid": uid,
            "class_id": class_fourcc,
            "class_status": int(class_status),
            "transport": tran_fourcc,
            "transport_status": int(tran_status),
            "sub_uids": sub_uids,
        })

    return result


def _format_device_raw_entry(entry: dict) -> str:
    """Render one _coreaudio_device_raw_dump entry as a single compact line.

    Format:
      id=NN name='...' class='aagg'[!s=N] tran='bltn'[!s=N] subs=['uid', ...]
    The '!s=N' suffix is only emitted when the OSStatus from that property
    fetch was non-zero — making mis-classified aggregates visually obvious.
    """
    cls = entry["class_id"] or "''"
    tran = entry["transport"] or "''"
    cls_warn = f" !s={entry['class_status']}" if entry["class_status"] else ""
    tran_warn = f" !s={entry['transport_status']}" if entry["transport_status"] else ""
    base = (
        f"id={entry['id']} name={entry['name']!r} "
        f"class={cls!r}{cls_warn} tran={tran!r}{tran_warn}"
    )
    if entry["sub_uids"]:
        base += f" subs={entry['sub_uids']}"
    return base


def _log_device_raw_dump(reason: str) -> None:
    """Write the full CoreAudio raw device dump to the log file under [DEVICE-RAW].

    Called at every dOut-decision boundary (recording start, restore entry) so
    a post-mortem can reconstruct the exact device topology and class/transport
    tags at the moment of the decision. macOS only; no-op elsewhere.
    """
    if sys.platform != "darwin":
        return
    try:
        dump = _coreaudio_device_raw_dump()
    except Exception as e:
        _log("ERR", f"device raw dump failed reason={reason}: {type(e).__name__}: {e}")
        return
    _log("DEVICE-RAW", f"begin reason={reason} count={len(dump)}")
    for entry in dump:
        _log("DEVICE-RAW", _format_device_raw_entry(entry))
    _log("DEVICE-RAW", f"end reason={reason}")


def _coreaudio_device_ids() -> "dict[str, int]":
    """{device name: AudioObjectID} from CoreAudio, live. macOS only.

    Unlike PortAudio's device list this needs no re-initialisation, so it is
    safe to call while streams are open — which is what lets the recorder
    notice a device that vanished, or came back as a new object, mid-recording.
    """
    try:
        return {e["name"]: e["id"] for e in _coreaudio_device_raw_dump()
                if e.get("name") and e.get("id") is not None}
    except Exception as e:
        _log("ERR", f"coreaudio device ids: {type(e).__name__}: {e}")
        return {}


def _audio_output_processes() -> "list[dict] | None":
    """Every process currently running audio OUTPUT, with the devices it
    plays to: [{"pid", "bundle", "devices": [name, ...]}]. macOS only.

    Uses the per-process audio objects macOS 14.2 added
    (kAudioHardwarePropertyProcessObjectList 'prs#', then per process
    'piro' running-output, 'ppid', 'pbid', 'pdv#'). Returns None when the
    API is unavailable (older macOS, other platforms), [] when nothing plays.

    A player going through the Multi-Output lists the aggregate's running
    sub-devices — BlackHole AND the physical output — while one that
    bypassed it lists BlackHole alone; `_bypassing_processes` relies on that
    difference (both measured).
    """
    if sys.platform != "darwin":
        return None
    import ctypes, ctypes.util, struct

    ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))

    class _Addr(ctypes.Structure):
        _fields_ = [("sel", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("elem", ctypes.c_uint32)]

    def _fcc(s):
        return struct.unpack(">I", s.encode())[0]

    kSystem, kGlobal, kOutput, kUTF8 = 1, _fcc("glob"), _fcc("outp"), 0x08000100

    def _ids(obj, sel, scope=kGlobal):
        addr = _Addr(_fcc(sel), scope, 0)
        if not ca.AudioObjectHasProperty(obj, ctypes.byref(addr)):
            return None
        sz = ctypes.c_uint32(0)
        if ca.AudioObjectGetPropertyDataSize(obj, ctypes.byref(addr), 0, None, ctypes.byref(sz)):
            return None
        arr = (ctypes.c_uint32 * (sz.value // 4))()
        if ca.AudioObjectGetPropertyData(obj, ctypes.byref(addr), 0, None, ctypes.byref(sz), arr):
            return None
        return list(arr)

    def _u32(obj, sel):
        v = ctypes.c_uint32(0)
        sz = ctypes.c_uint32(4)
        st = ca.AudioObjectGetPropertyData(
            obj, ctypes.byref(_Addr(_fcc(sel), kGlobal, 0)), 0, None,
            ctypes.byref(sz), ctypes.byref(v))
        return None if st else v.value

    def _str(obj, sel):
        ref = ctypes.c_void_p(0)
        sz = ctypes.c_uint32(ctypes.sizeof(ctypes.c_void_p))
        if ca.AudioObjectGetPropertyData(
                obj, ctypes.byref(_Addr(_fcc(sel), kGlobal, 0)), 0, None,
                ctypes.byref(sz), ctypes.byref(ref)) or not ref.value:
            return None
        buf = ctypes.create_string_buffer(512)
        return buf.value.decode("utf-8") if cf.CFStringGetCString(ref, buf, 512, kUTF8) else None

    procs = _ids(kSystem, "prs#")
    if procs is None:
        return None
    names: dict = {}
    out = []
    for p in procs:
        if not _u32(p, "piro"):
            continue
        devs = _ids(p, "pdv#", kOutput) or []
        for d in devs:
            if d not in names:
                names[d] = _str(d, "lnam")
        pid = _u32(p, "ppid")
        out.append({
            "pid": ctypes.c_int32(pid).value if pid is not None else -1,
            "bundle": _str(p, "pbid") or "",
            "devices": [names[d] for d in devs if names.get(d)],
        })
    return out


def _bypassing_processes(processes: "list[dict]", capture_name: str,
                         transports: "dict[str, str]",
                         own_pid: int) -> "list[dict]":
    """Processes playing straight into the capture device, skipping the
    Multi-Output — audible to nobody, though still recorded.

    Observed with 轻听英语 (cn.com.langeasy.ZdcQlisten): when recording
    switches the default output to the Multi-Output, the app lands on the
    aggregate's clock-master sub-device, which is BlackHole, so the user
    hears nothing while captions keep working. Rule: the process outputs to
    `capture_name` and to no physical device.
    """
    physical = {n for n, t in transports.items()
                if t not in _TRANSPORT_VIRTUAL_OR_AGGREGATE}
    return [p for p in processes
            if p.get("pid") != own_pid
            and capture_name in p.get("devices", [])
            and not physical.intersection(p.get("devices", []))]


def _get_multi_output_physical_subs(multi_output_name: str | None) -> list[str]:
    """Return the names of the physical (non-virtual, non-aggregate) sub-devices
    of the named Multi-Output Device. Empty list if the device is missing, has
    no sub-devices, or has only virtual sub-devices. macOS only.

    Used by the per-device mute lifecycle to decide which Multi-Output member
    to silence when the user is listening through a different output.
    """
    if not multi_output_name or sys.platform != "darwin":
        return []
    try:
        dump = _coreaudio_device_raw_dump()
    except Exception as e:
        _log("ERR", f"multi-output sub enumeration failed: {type(e).__name__}: {e}")
        return []
    multi = next((e for e in dump if e.get("name") == multi_output_name), None)
    if not multi or not multi.get("sub_uids"):
        return []
    uid_to_entry = {e["uid"]: e for e in dump if e.get("uid")}
    rejected = {"virt", "aggt", "grup"}
    result: list[str] = []
    for sub_uid in multi["sub_uids"]:
        entry = uid_to_entry.get(sub_uid)
        if not entry:
            continue
        if entry.get("class_id") == "aagg":
            continue
        if entry.get("transport") in rejected:
            continue
        result.append(entry["name"])
    return result


# ── 音频设备解析（统一入口）& 热插拔 ─────────────────────────────────────────

# Names that identify the user's pre-configured Multi-Output Device across macOS locales.
# Mutable list (not tuple) so _apply_audio_overrides() can replace its contents in place
# from cfg["audio"]["multi_output_device_names"] without touching the many reference sites.
_MULTI_OUT_NAMES = ["Multi-Output Device", "多输出设备", "多重輸出裝置"]

# Transport-type tags returned by _coreaudio_device_info():
#   external → preferred for mic / output  ('usb ', 'blue', 'blea', 'hdmi', 'thnd', ...)
#   built-in → second choice                ('bltn')
#   virtual  → BlackHole, only used as recording sink
#   aggregate → Multi-Output Devices, only used as recording sink
_TRANSPORT_BUILTIN = "bltn"
_TRANSPORT_VIRTUAL_OR_AGGREGATE = frozenset({"virt", "aggt", "grup"})


@dataclass
class AudioPlan:
    """Single answer for which devices to use, computed by resolve_audio_devices().

    Consumed at three lifecycle points:
      • recording start  → mic_name + sys_source_name drive the recorder's `wanted`
      • hotplug during   → re-resolved; recorder reconciles open streams
      • recording stop   → restore_output_name drives _restore_output_if_needed()
    """
    mic_index: int | None = None
    mic_name: str | None = None
    sys_source_index: int | None = None
    sys_source_name: str | None = None
    multi_output_name: str | None = None
    restore_output_name: str | None = None
    is_external_output: bool = False
    warnings: list[str] = field(default_factory=list)


# Serializes PortAudio (de)init with stream-open calls so neither operation
# happens while the other is mutating PortAudio's internal device cache.
_portaudio_lock = threading.RLock()

# Set by the CoreAudio property listener (macOS) when the device list or the
# system-default-output changes. The MultiStreamRecorder's monitor thread waits
# on this event in place of time.sleep(), so hotplug response is bounded by
# whichever fires first: the listener (~100 ms) or the 1 s fallback timeout.
_hotplug_event = threading.Event()

# Set by recorder start paths and cleared on stop / abort. The
# AudioDeviceMonitor inspects this to choose between the idle branch (run
# restore on first tick and on every device-set change) and the recording
# branch (signal _hotplug_event on change; never mutate streams).
_recording_active = threading.Event()

# Set ONLY when the recording-start path actually called
# switch_output(multi_output_name). _restore_output_if_needed uses this as a
# gate for post-recording restores: if no start-time switch happened (because
# the user has the Multi-Output Device as their permanent macOS default),
# there is nothing to restore and the stop path skips the switch_output call —
# avoiding a second music-app pause. Cleared at the top of every new
# MultiStreamRecorder.start() so each session starts from a clean slate. The
# idle-state restore path (AudioDeviceMonitor) bypasses this gate by passing
# reason="idle-event".
_recording_did_switch = threading.Event()

# AudioDeviceMonitor safety-net timeout. The monitor is event-driven (blocks on
# _hotplug_event) — this timeout is the maximum interval between forced
# self-heal ticks if the HAL listener ever silently stops firing. Long enough
# to keep the log quiet in normal operation; short enough that a lost event
# resyncs within half a minute. Overridable via cfg["audio"]["monitor_safety_timeout_sec"].
_AUDIO_MONITOR_SAFETY_TIMEOUT_SEC = 30.0


def _apply_audio_overrides(cfg: dict) -> None:
    """Push user-configurable audio knobs from cfg into module-level globals.

    Called from load_config() so AudioDeviceMonitor and the device-resolver
    helpers can keep reading simple globals without cfg threaded through every
    callsite. Idempotent: safe to call on every load. Silently ignores invalid
    values (keeps the built-in defaults).
    """
    global _AUDIO_MONITOR_SAFETY_TIMEOUT_SEC
    audio_cfg = cfg.get("audio") or {}

    timeout = audio_cfg.get("monitor_safety_timeout_sec")
    if isinstance(timeout, (int, float)) and timeout > 0:
        _AUDIO_MONITOR_SAFETY_TIMEOUT_SEC = float(timeout)

    names = audio_cfg.get("multi_output_device_names")
    if isinstance(names, list) and names:
        _MULTI_OUT_NAMES[:] = [str(n) for n in names if isinstance(n, str) and n]

# Process-wide singleton for the audio-device monitor thread. Constructed
# lazily by _get_audio_monitor(); used by cmd_ui and cmd_record.
_audio_monitor: "AudioDeviceMonitor | None" = None

# Strong references to ctypes structures and CFUNCTYPE callbacks for the
# CoreAudio HAL property listeners. Kept here so the callback isn't GC'd
# while CoreAudio still holds a pointer to it.
_listener_state: dict = {"installed": False}


# ── Per-device mute lifecycle for the recording session ────────────────────────
#
# Maps device-name → original (pre-recording) mute state. Populated when we
# first mute a device; the entry is removed when we restore the original.
# Persisted to .active_mutes.json after every change so a process crash mid-
# recording can be cleaned up by the next launch's _recover_persisted_mutes().
_active_mutes: dict[str, bool] = {}
_mutes_lock = threading.RLock()
_MUTE_STATE_FILE = CONFIG_DIR / ".active_mutes.json"

# Devices the user has explicitly muted via the in-app slider (dragged to 0%).
# `_reconcile_recording_mutes` reads this to distinguish "user intent" from
# "stale leftover" when deciding whether to clear the mute on the active
# listening target. Protected by `_mutes_lock`. Not persisted on purpose —
# slider state is transient UI; a crash resets the user's mute intent and the
# device-level mute itself is recovered via `_recover_persisted_mutes`.
_slider_intent_muted: set[str] = set()


def _persist_mutes() -> None:
    """Atomically write _active_mutes to disk (or delete the file when empty).
    Caller must hold _mutes_lock.
    """
    if sys.platform != "darwin":
        return
    try:
        if not _active_mutes:
            if _MUTE_STATE_FILE.exists():
                _MUTE_STATE_FILE.unlink(missing_ok=True)
                _log("MUTE", "persist: deleted (no active mutes)")
            return
        payload = {
            "schema_version": 1,
            "pid": os.getpid(),
            "muted": dict(_active_mutes),
        }
        tmp = _MUTE_STATE_FILE.with_suffix(_MUTE_STATE_FILE.suffix + ".tmp")
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, ensure_ascii=False))
        os.replace(tmp, _MUTE_STATE_FILE)
        _log("MUTE", f"persist: muted={dict(_active_mutes)}")
    except Exception as e:
        _log("MUTE", f"persist failed: {type(e).__name__}: {e}")


def _reconcile_recording_mutes(plan: "AudioPlan") -> None:
    """Ensure each physical sub-device of the Multi-Output is in the desired
    mute state: muted if it is NOT the active listening target, unmuted if it
    IS. Idempotent and re-callable on hotplug. macOS only; no-op elsewhere.

    "Active listening target" is plan.restore_output_name (the resolver's
    external-over-built-in pick). Virtual/aggregate sub-devices are skipped.

    Mute-state changes are tracked ASYMMETRICALLY:

      - When we MUTE a previously-unmuted device (False→True), we record its
        original False state in `_active_mutes`, so restore_all puts it back
        to False at stop — the user's speakers come back online.

      - When we UNMUTE a previously-muted device (True→False), we DO NOT
        track it. A pre-existing device-level mute on the user's active
        listening target is almost always a stale state (e.g. macOS leaves a
        headphone device muted across plug cycles); restoring it would just
        re-silence the device the user is currently using. So we clear the
        mute and leave it cleared.

    This makes the rule: "we put devices INTO silence so the recording is
    clean; we never put devices BACK into silence at stop". If the user truly
    wanted a device muted, they can re-mute it manually after stop.
    """
    if sys.platform != "darwin":
        return
    with _mutes_lock:
        if not plan.multi_output_name:
            return
        physical_subs = _get_multi_output_physical_subs(plan.multi_output_name)
        if not physical_subs:
            return
        active = plan.restore_output_name
        if not active:
            _log("MUTE", "reconcile: no restore target; refusing to change mute state")
            return
        for sub in physical_subs:
            desired = (sub != active)
            current = _ca_get_device_mute(sub)
            if current is None:
                _log("MUTE", f"device={sub!r} mute-property unsupported; skipping")
                continue
            if current == desired:
                continue
            # Honour explicit user intent: if the user has parked the in-app
            # slider at 0% for this device, they want it muted right now.
            # The "active listener mute" branch below would normally treat
            # this as a stale leftover and clear it; skip that here so the
            # slider's mute survives every periodic reconcile.
            if not desired and sub in _slider_intent_muted:
                _log(
                    "MUTE",
                    f"device={sub!r} mute kept (slider intent); reconcile skipped",
                )
                continue
            ok = _ca_set_device_mute(sub, desired)
            if desired:
                # False → True: we silenced the device. Track for restore.
                if sub not in _active_mutes:
                    _active_mutes[sub] = current  # always False at this branch
                _log("MUTE", f"device={sub!r} muted (original={_active_mutes[sub]}) ok={ok}")
            else:
                # True → False: we cleared a mute. Do NOT keep tracking —
                # restore_all SHALL NOT re-apply this silence at stop.
                # Two sub-cases (distinguished by whether the device was in our
                # tracking dict before this call):
                #   - reverting our own earlier reconcile-mute (e.g. user just
                #     became the active listener for this device): pop the
                #     entry so restore_all doesn't redundantly write again
                #   - clearing a pre-existing stale mute on the active sub:
                #     no tracking entry to pop; we just leave it unmuted
                was_our_mute = sub in _active_mutes
                _active_mutes.pop(sub, None)
                reason = "reverting our prior mute" if was_our_mute else "clearing stale pre-existing mute"
                _log("MUTE", f"device={sub!r} unmuted ({reason}; not restoring at stop) ok={ok}")
        _log(
            "MUTE",
            f"reconcile: active={active!r} multi_subs={physical_subs} "
            f"tracked={list(_active_mutes.keys())} "
            f"slider_intent={sorted(_slider_intent_muted)}",
        )
        _persist_mutes()


def _restore_all_recording_mutes() -> None:
    """Restore each muted-by-us device to its pre-recording mute state. Removes
    entries from _active_mutes on success and deletes the persistence file when
    the dict ends up empty. macOS only.
    """
    if sys.platform != "darwin":
        return
    with _mutes_lock:
        if not _active_mutes:
            return
        snapshot = list(_active_mutes.items())
        _log("MUTE", f"restore-all: count={len(snapshot)}")
        for name, original in snapshot:
            ok = _ca_set_device_mute(name, original)
            _log("MUTE", f"device={name!r} → original={original} ok={ok}")
            if ok:
                _active_mutes.pop(name, None)
        _persist_mutes()


def _pid_is_alive(pid: int) -> bool:
    """Return True if `pid` corresponds to a running process (any user).
    Uses os.kill(pid, 0) which raises ProcessLookupError when the pid is gone
    and PermissionError when the process exists in a different user namespace
    (still "alive" for our purposes — don't touch its state).
    """
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _recover_persisted_mutes() -> None:
    """At process startup, restore mute state left behind by a dead prior
    MeetingScribe process. Skips recovery if the owning pid is still alive
    (concurrent instance) or if the state file is corrupted. macOS only.
    """
    if sys.platform != "darwin":
        return
    if not _MUTE_STATE_FILE.exists():
        return
    try:
        data = json.loads(_MUTE_STATE_FILE.read_text())
    except (json.JSONDecodeError, OSError) as e:
        _log("MUTE", f"recover: cannot read state file: {type(e).__name__}: {e}; deleting")
        _MUTE_STATE_FILE.unlink(missing_ok=True)
        return
    pid = data.get("pid")
    if pid and pid != os.getpid() and _pid_is_alive(pid):
        _log("MUTE", f"recover: pid={pid} is alive; refusing to touch its mute state")
        return
    muted = data.get("muted") or {}
    for name, original in muted.items():
        ok = _ca_set_device_mute(name, bool(original))
        _log("MUTE", f"recover: device={name!r} → original={original} ok={ok}")
    _MUTE_STATE_FILE.unlink(missing_ok=True)


def _atexit_restore_mutes() -> None:
    """atexit handler — best-effort restore. Never raises."""
    try:
        _restore_all_recording_mutes()
    except Exception as e:
        try:
            _log("MUTE", f"atexit cleanup failed: {type(e).__name__}: {e}")
        except Exception:
            pass


if sys.platform == "darwin":
    try:
        _recover_persisted_mutes()
    except Exception as _e:
        try:
            _log("MUTE", f"startup recover failed: {type(_e).__name__}: {_e}")
        except Exception:
            pass
    atexit.register(_atexit_restore_mutes)


def _refresh_portaudio():
    """Drop PortAudio's internal device cache and re-enumerate. macOS-safe only
    when no sounddevice streams are currently open — Pa_Terminate closes them.
    Callers must guarantee that. Called at recording start/stop boundaries only.
    """
    with _portaudio_lock:
        try:
            sd._terminate()
            sd._initialize()
            _log("AUDIO", "PortAudio cache refreshed")
        except Exception as e:
            _log("ERR", f"PortAudio refresh: {type(e).__name__}: {e}")


def _transport_priority(name: str, transport: dict[str, str]) -> int:
    """Lower is better. 9999 = reject for raw mic/output picks."""
    t = transport.get(name, "")
    if t in _TRANSPORT_VIRTUAL_OR_AGGREGATE:
        return 9999
    if "BlackHole" in name or "Aggregate" in name or name in _MULTI_OUT_NAMES:
        return 9999
    if t == _TRANSPORT_BUILTIN:
        return 1
    return 0  # USB / Bluetooth / HDMI / Thunderbolt / unknown-but-external


def _is_physical_output(name: str | None, transport: dict[str, str]) -> bool:
    if not name:
        return False
    if transport.get(name) in _TRANSPORT_VIRTUAL_OR_AGGREGATE:
        return False
    if name in _MULTI_OUT_NAMES or "BlackHole" in name or "Aggregate" in name:
        return False
    return True


# The resolved plan is re-derived on every monitor tick — once a second while
# recording, from the recorder's own monitor fallback. Logging it each time
# made it 37 % of a day's log (7 385 lines, only 3 distinct values, 6 191 of
# the gaps exactly 1 s). A CHANGE is what has diagnostic value, so a change
# prints immediately and identical repeats are throttled to a heartbeat. The
# heartbeat can be raised freely — nothing is lost, since changes bypass it.
_DEVICE_PLAN_LOG_INTERVAL_SEC = 3.0
_device_plan_log_state: dict = {"msg": None, "at": 0.0}


def _log_device_plan(msg: str) -> None:
    """Log the resolved audio plan, collapsing identical repeats.

    Racy by design across the monitor threads: the worst outcome of two
    threads passing the check together is one extra identical line, which is
    cheaper than serialising every device resolution behind a lock.
    """
    now = time.time()
    if (msg == _device_plan_log_state["msg"]
            and now - _device_plan_log_state["at"] < _DEVICE_PLAN_LOG_INTERVAL_SEC):
        return
    _device_plan_log_state["msg"] = msg
    _device_plan_log_state["at"] = now
    _log("DEVICE", msg)


def resolve_audio_devices(query_fresh: bool = False) -> AudioPlan:
    """Single source of truth for audio device selection across the recording lifecycle.

    Picks the mic + system-audio capture source + restore target by transport
    priority (external > built-in; aggregates/virtual rejected for raw picks).

    Set query_fresh=True at lifecycle boundaries (start/stop) so PortAudio
    re-enumerates first. Do NOT pass True while any sounddevice stream is open —
    Pa_Terminate closes streams.
    """
    if query_fresh:
        _refresh_portaudio()

    transport = _coreaudio_device_info()  # {} on non-macOS
    with _portaudio_lock:
        all_devices = list(sd.query_devices())

    inputs = [(i, d["name"]) for i, d in enumerate(all_devices) if d["max_input_channels"] >= 1]
    outputs = [(i, d["name"]) for i, d in enumerate(all_devices) if d["max_output_channels"] >= 1]

    warnings: list[str] = []

    # ── Microphone: external > built-in; aggregates/virtual rejected
    mic_valid = sorted(
        ((i, n) for (i, n) in inputs if _transport_priority(n, transport) < 9999),
        key=lambda x: (_transport_priority(x[1], transport), x[0]),
    )
    if mic_valid:
        mic_index, mic_name = mic_valid[0]
    else:
        mic_index, mic_name = None, None
        warnings.append("no-mic")

    # ── System-audio capture: BlackHole (the virtual sub-device of the
    # Multi-Output Device). The Multi-Output Device itself is an OUTPUT path —
    # in stacked mode it exposes no input channels — so we capture from BlackHole.
    blackhole_pair = next(
        ((i, n) for (i, n) in inputs if transport.get(n) == "virt" or "BlackHole" in n),
        None,
    )
    if blackhole_pair:
        sys_source_index, sys_source_name = blackhole_pair
    else:
        sys_source_index, sys_source_name = None, None
        warnings.append("no-system-audio-source")

    multi_out = next((n for (_, n) in outputs if n in _MULTI_OUT_NAMES), None)
    if multi_out is None:
        warnings.append("no-multi-output-device")

    # ── Restore target: re-query sOut (tracks hardware), reject if it's an
    # aggregate/virtual — restoration must always land on a real physical device.
    restore = _get_system_output_device() or _get_current_output_device()
    if not _is_physical_output(restore, transport):
        out_priority = sorted(
            ((i, n) for (i, n) in outputs if _is_physical_output(n, transport)),
            key=lambda x: (_transport_priority(x[1], transport), x[0]),
        )
        restore = out_priority[0][1] if out_priority else None
    if restore is None:
        warnings.append("no-restore-target")

    is_external = bool(restore) and transport.get(restore, "") != _TRANSPORT_BUILTIN

    plan = AudioPlan(
        mic_index=mic_index,
        mic_name=mic_name,
        sys_source_index=sys_source_index,
        sys_source_name=sys_source_name,
        multi_output_name=multi_out,
        restore_output_name=restore,
        is_external_output=is_external,
        warnings=warnings,
    )
    _log_device_plan(
        f"plan: mic={mic_name!r} sys={sys_source_name!r} "
        f"multi={multi_out!r} restore={restore!r} "
        f"external={is_external} warnings={warnings}"
    )
    return plan


def _restore_output_if_needed(plan: AudioPlan, *, reason: str = "post-recording") -> str | None:
    """Stop-time / idle-event restore policy. Returns the device we ended on,
    or None on no-op.

    `reason` controls the post-recording gate:
      • "post-recording" (default) — runs only when `_recording_did_switch` is
        set (i.e. the start path actually performed switch_output(multi)).
        When the user has the Multi-Output Device as their permanent macOS
        default, start performed no switch → nothing to restore → no second
        music-app pause on stop.
      • "idle-event" — bypasses the gate; runs unconditionally. Used by the
        AudioDeviceMonitor on hotplug events so dOut+sOut alignment still
        follows the resolver between recordings.

    Evaluates the macOS media-default (dOut) and system-default (sOut) properties
    INDEPENDENTLY. Either half is written only when its current value is
    non-physical (aggregate, BlackHole, or other virtual device) — so a music app
    whose stream is already pointing at a physical dOut never sees a device
    change. Writing dOut here is what makes the hardware volume keys (F11/F12,
    Touch Bar, menu-bar slider) functional again after recording: macOS routes
    the volume keys to whichever device dOut points at, and the Multi-Output
    Device has no master volume control of its own.

    NOTE: writing dOut may briefly pause some music apps (Apple Music, Spotify)
    that watch for default-device changes. The user explicitly chose "volume
    keys work after stop" over "music never pauses" — see the
    fix-volume-keys-after-restore change.
    """
    # Snapshot the raw CoreAudio device topology BEFORE any gate / decision —
    # gives post-mortem visibility into class/transport tags at the moment we
    # picked (or skipped) a restore target. Cheap (~10 devices, file-only).
    _log_device_raw_dump(reason=f"restore-entry:{reason}")

    if reason == "post-recording":
        if not _recording_did_switch.is_set():
            _log("RESTORE", "post-recording gate: did_switch=False; skipping")
            return None
        _log("RESTORE", "post-recording gate: did_switch=True; running")
    elif reason == "idle-event":
        _log("RESTORE", "idle-event gate: bypassing did_switch check; running")
    else:
        _log("WARN", f"_restore_output_if_needed: unknown reason={reason!r}; treating as post-recording")
        if not _recording_did_switch.is_set():
            _log("RESTORE", "post-recording gate: did_switch=False; skipping")
            return None

    transport = _coreaudio_device_info()
    current_dout = _get_current_output_device()
    current_sout = _get_system_output_device()

    dout_physical = _is_physical_output(current_dout, transport)
    sout_physical = _is_physical_output(current_sout, transport)
    need_dout = not dout_physical
    need_sout = not sout_physical

    _log(
        "RESTORE",
        f"dOut={current_dout!r} (physical={dout_physical}) "
        f"sOut={current_sout!r} (physical={sout_physical}) "
        f"need_dout={need_dout} need_sout={need_sout}",
    )

    if not need_dout and not need_sout:
        _log("RESTORE", "both already physical; no-op")
        return current_dout

    with _portaudio_lock:
        try:
            live_outputs = [
                d["name"] for d in sd.query_devices() if d["max_output_channels"] >= 1
            ]
        except Exception as e:
            _log("ERR", f"restore live-outputs query: {type(e).__name__}: {e}")
            live_outputs = []

    # Build a priority-ordered candidate list. Plan's target wins if it's still attached.
    candidates: list[str] = []
    if plan.restore_output_name and plan.restore_output_name in live_outputs:
        candidates.append(plan.restore_output_name)
    elif plan.restore_output_name:
        _log("RESTORE", f"plan target {plan.restore_output_name!r} not in live outputs; falling back")
    for name in sorted(live_outputs, key=lambda n: _transport_priority(n, transport)):
        if _is_physical_output(name, transport) and name not in candidates:
            candidates.append(name)

    for target in candidates:
        try:
            if need_dout:
                switch_output(target)
                _log("AUDIO", f"dOut → {target!r}")
            if need_sout:
                switch_system_output(target)
                _log("AUDIO", f"sOut → {target!r}")
            return target
        except Exception as e:
            _log("ERR", f"restore switch to {target!r} failed: {type(e).__name__}: {e}")
    _log("RESTORE", "no candidate succeeded; default left unchanged")
    return None


def _install_device_listeners() -> bool:
    """Install CoreAudio HAL property listeners so hotplug events wake the recorder
    within ~100 ms instead of waiting for the 1 s polling tick. Idempotent.
    Returns True on success; no-op on non-macOS.
    """
    if sys.platform != "darwin":
        return False
    if _listener_state.get("installed"):
        return True
    import ctypes, ctypes.util, struct

    ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))

    class _Addr(ctypes.Structure):
        _fields_ = [("sel", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("elem", ctypes.c_uint32)]

    def _fcc(s):
        return struct.unpack(">I", s.encode())[0]

    LISTENER_PROC = ctypes.CFUNCTYPE(
        ctypes.c_int32,    # OSStatus
        ctypes.c_uint32,   # inObjectID
        ctypes.c_uint32,   # inNumberAddresses
        ctypes.c_void_p,   # inAddresses
        ctypes.c_void_p,   # inClientData
    )

    def _on_event(_obj_id, _n_addrs, _addrs, _client):
        # Keep callback minimal: log + set the event. The recorder thread does
        # the real reconcile work off the CoreAudio callback thread.
        try:
            _log("HOTPLUG", "event fired")
        except Exception:
            pass
        _hotplug_event.set()
        return 0  # noErr

    cb = LISTENER_PROC(_on_event)
    ca.AudioObjectAddPropertyListener.argtypes = [
        ctypes.c_uint32, ctypes.POINTER(_Addr), LISTENER_PROC, ctypes.c_void_p,
    ]
    ca.AudioObjectAddPropertyListener.restype = ctypes.c_int32
    ca.AudioObjectRemovePropertyListener.argtypes = [
        ctypes.c_uint32, ctypes.POINTER(_Addr), LISTENER_PROC, ctypes.c_void_p,
    ]
    ca.AudioObjectRemovePropertyListener.restype = ctypes.c_int32

    kSystem, kGlobal = 1, _fcc("glob")
    addrs = []
    for sel in (_fcc("dev#"), _fcc("sOut")):  # device-list, system-default-output
        a = _Addr(sel, kGlobal, 0)
        try:
            ret = ca.AudioObjectAddPropertyListener(kSystem, ctypes.byref(a), cb, None)
        except Exception:
            ret = -1
        if ret == 0:
            addrs.append(a)
    if not addrs:
        _log("ERR", "install_device_listeners: no selectors accepted listener")
        return False
    _listener_state.update({
        "installed": True,
        "callback": cb,        # keep CFUNCTYPE instance alive
        "proc_type": LISTENER_PROC,
        "addrs": addrs,        # keep _Addr instances alive
        "addr_type": _Addr,
        "ca": ca,
    })
    _log("HOTPLUG", f"installed listeners on {len(addrs)} selectors (dev#, sOut)")
    return True


def _remove_device_listeners():
    """Symmetric teardown for _install_device_listeners(). Idempotent."""
    if sys.platform != "darwin" or not _listener_state.get("installed"):
        return
    import ctypes
    ca = _listener_state.get("ca")
    cb = _listener_state.get("callback")
    for a in _listener_state.get("addrs", []):
        try:
            ca.AudioObjectRemovePropertyListener(1, ctypes.byref(a), cb, None)
        except Exception as e:
            _log("ERR", f"remove_device_listener: {type(e).__name__}: {e}")
    _listener_state.clear()
    _listener_state["installed"] = False
    _log("HOTPLUG", "listeners removed")


class AudioDeviceMonitor(threading.Thread):
    """Event-driven device-watcher thread.

    Blocks on `_hotplug_event` (set by the macOS CoreAudio HAL listener within
    ~100 ms of any plug / unplug / default-output change) with a 30 s safety
    timeout as a backstop. Owns the idle-state "restore to best device"
    decision; during a recording the recorder's own `_monitor` thread is the
    authoritative reconciler.

    Idle branch (when _recording_active is NOT set):
      • First tick (synchronous on start()) always runs
        `_restore_output_if_needed`.
      • Subsequent ticks restore only when the resolved triple
        `(restore_output_name, mic_name, sys_source_name)` changed.

    Recording branch (when _recording_active IS set):
      • Log-only. The recorder's `_monitor` is also woken by the same
        `_hotplug_event` and does the actual reconciliation.
    """

    def __init__(self):
        super().__init__(daemon=True, name="AudioDeviceMonitor")
        self._stop_event = threading.Event()
        self._prev_triple: tuple | None = None
        # Memoizes the mute-relevant inputs of the last recording-branch
        # reconciliation so we only call _reconcile_recording_mutes when those
        # inputs actually change (e.g. user plugs/unplugs a physical output).
        self._prev_mute_triple: tuple | None = None
        # Memoizes the last `plan.restore_output_name` we fired
        # `on_recording_plan_change` for. Tracks idle AND recording branches
        # so the callback fires exactly once per real change of the active
        # output device, regardless of which branch detects it first.
        self._prev_active_device: "str | None" = None
        # Optional callback fired (from this monitor thread) every time the
        # resolver's active output device changes — covers BOTH the idle
        # branch (user plugs headphones with no recording in progress) and
        # the recording branch (mid-recording hotplug). GUI code sets this
        # to keep widgets like the volume slider bound to the current
        # physical output. None outside the GUI (CLI). The callback is
        # responsible for its own thread-safety — it MUST NOT block; common
        # pattern is to schedule a Qt update via QTimer.singleShot(0, ...).
        self.on_recording_plan_change: "Callable[[AudioPlan], None] | None" = None

    def start(self):
        if self.is_alive():
            return
        super().start()

    def stop(self, timeout: float = 1.5):
        self._stop_event.set()
        # Nudge any internal wait so the thread exits promptly.
        _hotplug_event.set()
        self.join(timeout)
        if self.is_alive():
            _log("WARN", f"monitor stop join timeout after {timeout}s")

    def run(self):
        # Initial synchronous tick so the process always syncs to current best
        # device on launch, preserving the first-tick-restore semantics.
        self._safe_tick()
        while not self._stop_event.is_set():
            _hotplug_event.wait(timeout=_AUDIO_MONITOR_SAFETY_TIMEOUT_SEC)
            if self._stop_event.is_set():
                break
            self._safe_tick()

    def _safe_tick(self):
        try:
            self._tick_once()
        except Exception as e:
            _log("ERR", f"monitor tick: {type(e).__name__}: {e}")
        # Clear the event after consuming it. The recorder's _monitor also
        # clears, but Event.clear() is idempotent — a double-clear is a no-op,
        # and one missed wake is recovered by the recorder's own 1 s fallback
        # timeout or by the next real event.
        _hotplug_event.clear()

    def _tick_once(self):
        is_recording = _recording_active.is_set()
        if is_recording:
            self._recording_branch()
            return
        plan = resolve_audio_devices(query_fresh=True)
        triple = (plan.restore_output_name, plan.mic_name, plan.sys_source_name)
        self._idle_branch(plan, triple)
        self._prev_triple = triple

    # Public test seam.
    def tick_once(self):
        self._tick_once()

    def _idle_branch(self, plan: "AudioPlan", triple: tuple):
        # Drop the mute-baseline so the next recording starts with a clean
        # comparison baseline (the prior recording's mutes have been restored).
        self._prev_mute_triple = None
        if self._prev_triple is None or triple != self._prev_triple:
            # Idle-event restores bypass the post-recording did-switch gate so
            # hotplug-driven dOut+sOut alignment still works between recordings.
            restored = _restore_output_if_needed(plan, reason="idle-event")
            _log("MONITOR", f"restoring; restored={restored!r}; triple={triple!r}")
        else:
            _log("MONITOR", "idle no-change")
        # Fire the active-output-changed callback for hotplugs that happen
        # while not recording (e.g. user pairs AirPods after launching the
        # GUI but before starting a recording). Independent of `_prev_triple`
        # so a mic-only change doesn't also trigger a slider transfer.
        new_active = plan.restore_output_name
        if new_active and new_active != self._prev_active_device:
            self._prev_active_device = new_active
            cb = self.on_recording_plan_change
            if cb is not None:
                try:
                    cb(plan)
                except Exception as e:
                    _log(
                        "ERR",
                        f"idle-branch plan-change callback: "
                        f"{type(e).__name__}: {e}",
                    )

    def _recording_branch(self):
        # The recorder's _monitor thread is the authoritative reconciler for
        # the input streams — we don't touch those here. But we DO own the
        # mute-state reconciliation for the Multi-Output's output sub-devices,
        # so we re-resolve the plan and re-evaluate which sub-device should be
        # muted when the user plugs / unplugs a physical output mid-recording.
        _log("MONITOR", "recording event observed")
        try:
            # query_fresh=False: streams are open; do NOT terminate PortAudio
            # (CoreAudio enumeration used by _get_multi_output_physical_subs is
            # independent of PortAudio).
            plan = resolve_audio_devices(query_fresh=False)
        except Exception as e:
            _log("ERR", f"recording-branch resolve: {type(e).__name__}: {e}")
            return
        mute_triple = (plan.multi_output_name, plan.restore_output_name)
        if mute_triple == self._prev_mute_triple:
            return
        self._prev_mute_triple = mute_triple
        try:
            _reconcile_recording_mutes(plan)
        except Exception as e:
            _log("ERR", f"recording-branch reconcile_mutes: {type(e).__name__}: {e}")
        self._prev_active_device = plan.restore_output_name
        cb = self.on_recording_plan_change
        if cb is not None:
            try:
                cb(plan)
            except Exception as e:
                _log("ERR", f"recording-branch plan-change callback: {type(e).__name__}: {e}")


def _get_audio_monitor() -> AudioDeviceMonitor:
    """Lazy-construct the process-wide AudioDeviceMonitor singleton."""
    global _audio_monitor
    if _audio_monitor is None:
        _audio_monitor = AudioDeviceMonitor()
    return _audio_monitor


# ── Legacy adapters: existing call sites pass through resolve_audio_devices().
# These keep the old dict-shaped contracts (used by cmd_devices and CLI/UI flow)
# while the rest of the file is migrated to AudioPlan.

def _auto_detect_devices() -> dict:
    """Legacy adapter — delegates to resolve_audio_devices()."""
    plan = resolve_audio_devices()
    return {
        "device_system_audio": plan.sys_source_name,
        "device_mic": plan.mic_name,
        "output_record": plan.multi_output_name or plan.sys_source_name,
        "output_restore": plan.restore_output_name,
    }


def _resolve_devices(cfg: dict) -> dict:
    """Legacy adapter — auto-detects via the unified resolver, lets cfg override."""
    keys = ("device_system_audio", "device_mic", "output_record", "output_restore")
    if all(cfg.get(k) for k in keys):
        return {k: cfg[k] for k in keys}
    detected = _auto_detect_devices()
    return {k: cfg.get(k) or detected.get(k) for k in keys}


def _prepare_recording_devices(cfg: dict) -> dict:
    """Resolve devices for recording. Never creates audio devices automatically.

    Returns the same dict-shaped contract as the legacy adapter plus:
      'output_record_id' (always None — kept for backwards compatibility)
      'warnings'         (list[str])
    """
    devs = _resolve_devices(cfg)
    warnings: list[str] = []
    blackhole = devs.get("device_system_audio")
    out_record = devs.get("output_record")

    if blackhole and out_record == blackhole:
        warnings.append(
            "[提示] 未检测到聚合输出设备。录音时将切换默认输出到 BlackHole，"
            "系统音频会被录到但扬声器/耳机不再出声。"
            "若需同时监听，请在『音频 MIDI 设置』里手动创建一个 Multi-Output Device "
            "（包含 BlackHole 和你的扬声器/耳机）。"
        )

    return {**devs, "output_record_id": None, "warnings": warnings}


# ── 录音 ──────────────────────────────────────────────────────────────────────

class AudioRecorder:
    def __init__(self, device, sample_rate: int, channels: int):
        self.device = device
        self.sample_rate = sample_rate
        self.channels = channels
        self._frames: list[np.ndarray] = []
        self._stream = None
        self.recording = False

    def _callback(self, indata, frames, time_info, status):
        if status:
            print(f"  [audio warn] {status}", file=sys.stderr)
        if self.recording:
            self._frames.append(indata.copy())

    def start(self):
        self.recording = True
        self._frames = []
        self._stream = sd.InputStream(
            device=self.device,
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            callback=self._callback,
            blocksize=int(self.sample_rate * 0.1),
        )
        self._stream.start()

    def stop(self):
        self.recording = False
        if self._stream:
            self._stream.stop()
            self._stream.close()

    def save(self, path: Path) -> bool:
        if not self._frames:
            return False
        audio = np.concatenate(self._frames, axis=0)  # shape: (frames, channels)

        # Drop silent channels; always write stereo (all STT providers handle stereo)
        if audio.ndim > 1 and audio.shape[1] > 2:
            channel_rms = np.sqrt(np.mean(audio ** 2, axis=0))
            active = [i for i, rms in enumerate(channel_rms) if rms > 1e-5]
            if not active:
                active = list(range(audio.shape[1]))
            if len(active) == 1:
                # mono → duplicate to stereo
                audio = np.column_stack([audio[:, active[0]]] * 2)
            else:
                audio = audio[:, active[:2]]

        out_channels = 1 if audio.ndim == 1 else audio.shape[1]
        audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(out_channels)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio_int16.tobytes())
        return True


# ── 多路录音 ──────────────────────────────────────────────────────────────────

class MultiStreamRecorder:
    """从任意多个输入设备同时录制，混合为立体声输出。

    热插拔：后台线程在 _hotplug_event（CoreAudio 监听器触发，~100 ms 延迟）
    或 1 秒轮询超时之间取最先到达者，重新检测设备列表，
      • 把 wanted 中新出现的设备加进录制
      • 把已消失的设备的流优雅关闭（不中断整体录音）
    """

    on_device_added: "callable | None" = None  # callback(device_name: str)
    on_warning: "callable | None" = None       # callback(code: str)
    on_audio_chunk: "callable | None" = None   # callback(role, frames, samplerate) — live-caption tap

    def __init__(self, wanted: list, sample_rate: int, role_labels: list[str] | None = None):
        # wanted: 期望录制的设备名列表（保序，决定 L/R 声道分配）
        # role_labels: 与 wanted 一一对应的语义标签 ('system' / 'mic' / 其他)，
        #              用于在某路录不到时生成正确的 warning code。
        self.wanted = [d for d in wanted if d]
        self.sample_rate = sample_rate
        if role_labels:
            self.role_labels = [
                role_labels[i] if i < len(role_labels) else d
                for i, d in enumerate(self.wanted)
            ]
        else:
            self.role_labels = list(self.wanted)
        self._frames: dict[str, list] = {}   # device → frame list
        self._streams: dict[str, object] = {}  # device → InputStream
        self._rms: dict[str, float] = {}     # device → latest RMS
        # device → CoreAudio AudioObjectID it had when its stream opened; a
        # different (or missing) live id means the stream is bound to a dead
        # device object. See `_stale_streams`.
        self._ca_ids: dict[str, "int | None"] = {}
        self._lock = threading.Lock()        # protects _streams / _frames dict ops
        self.recording = False
        self.skipped: list[str] = []
        self.warnings: list[str] = []        # de-duped warning codes (logged via _emit_warning)
        # Tracked so stop() can join the monitor thread before clearing
        # _streams — eliminates the race where _monitor_iteration's _try_open
        # resets _frames mid-stop, discarding captured audio.
        self._monitor_thread: "threading.Thread | None" = None

    def _emit_warning(self, code: str):
        if code in self.warnings:
            return
        self.warnings.append(code)
        _log("WARN", f"recorder: {code}")
        if self.on_warning:
            try:
                self.on_warning(code)
            except Exception as e:
                _log("ERR", f"on_warning callback: {type(e).__name__}: {e}")

    def _role_warning_code(self, device: str, kind: str) -> str | None:
        """Map (device, 'not-opened'|'disappeared') to a stable warning code, or None
        if the role is generic and shouldn't produce a labelled warning."""
        try:
            role = self.role_labels[self.wanted.index(device)]
        except (ValueError, IndexError):
            return None
        if role == "mic":
            return f"mic-{kind}"
        if role == "system":
            return f"system-audio-{kind}"
        return None

    def _make_cb(self, device: str):
        try:
            role = self.role_labels[self.wanted.index(device)]
        except (ValueError, IndexError):
            role = device
        def _cb(indata, frames, time_info, status):
            if self.recording:
                data = indata.copy()
                self._frames[device].append(data)  # GIL 保护 list.append
                hook = self.on_audio_chunk
                if hook is not None:
                    # Same copy the recorder keeps — the tap never mutates it.
                    # hook must be non-blocking (PortAudio callback thread).
                    try:
                        hook(role, data, self.sample_rate)
                    except Exception:
                        pass  # never let the tap break capture
                if _DEBUG:
                    self._rms[device] = float(np.sqrt(np.mean(indata ** 2)))
        return _cb

    def _try_open(self, device: str) -> bool:
        """尝试打开设备的 InputStream。成功返回 True。

        Serialized with PortAudio refresh via _portaudio_lock so a hotplug-triggered
        sd._terminate()/_initialize() cycle can't run mid-open.
        """
        block = int(self.sample_rate * 0.1)
        try:
            with _portaudio_lock:
                stream = sd.InputStream(
                    device=device, samplerate=self.sample_rate,
                    channels=1, dtype="float32",
                    callback=self._make_cb(device), blocksize=block,
                )
                stream.start()
            with self._lock:
                # Defensive guard: if stop() ran concurrently while we were
                # opening the stream, do NOT install it — installing would
                # reset self._frames[device] to [] and wipe any captured
                # audio from a previous stream on the same device.
                if not self.recording:
                    _log(
                        "STREAM",
                        f"discarded post-stop open of device={device!r}",
                    )
                    # Release the orphan stream resources outside this lock
                    # block via the finally pattern: stop+close immediately
                    # below, then return False. Stop/close are safe to call
                    # outside the lock since the stream isn't tracked anywhere.
                    orphan = stream
                else:
                    self._streams[device] = stream
                    self._frames[device] = []
                    self._rms[device] = 0.0
                    self._ca_ids[device] = _coreaudio_device_ids().get(device)
                    orphan = None
            if orphan is not None:
                try:
                    orphan.stop()
                except Exception as e:
                    _log("STREAM", f"orphan stop device={device!r}: {type(e).__name__}: {e}")
                try:
                    orphan.close()
                except Exception as e:
                    _log("STREAM", f"orphan close device={device!r}: {type(e).__name__}: {e}")
                return False
            _log("STREAM", f"opened device={device!r}")
            return True
        except Exception as e:
            _log("STREAM", f"open failed device={device!r} reason={type(e).__name__}: {e}")
            return False

    def _close_one(self, device: str, reason: str = "normal"):
        """Stop+close a single stream and drop it from the tracking dict.
        `reason` is logged for traceability (normal | disappeared | recorder-stop)."""
        with self._lock:
            stream = self._streams.pop(device, None)
        if stream is None:
            return
        try:
            stream.stop()
        except Exception as e:
            _log("ERR", f"stream stop device={device!r}: {type(e).__name__}: {e}")
        try:
            stream.close()
        except Exception as e:
            _log("ERR", f"stream close device={device!r}: {type(e).__name__}: {e}")
        _log("STREAM", f"closed device={device!r} reason={reason}")

    def _monitor(self):
        """后台线程：热插拔检测 + reconcile + debug 日志。

        Wakes on _hotplug_event (CoreAudio listener) or after 1 s timeout —
        whichever comes first. On each wake re-derives the target device set
        from the resolver and reconciles open streams: opens newly-wanted /
        appearing devices, closes disappeared / no-longer-wanted ones. Mic and
        system-audio swaps mid-recording are honoured (USB headset plugged in
        → mic swaps from built-in to USB with a brief gap on the mic channel).
        """
        while self.recording:
            woken = _hotplug_event.wait(timeout=1.0)
            if woken:
                _hotplug_event.clear()
            if not self.recording:
                break
            self._monitor_iteration()

    def _stale_streams(self) -> "list[str]":
        """Open streams whose device vanished from CoreAudio or came back as a
        new device object. macOS only; [] elsewhere.

        PortAudio's device list is deliberately NOT refreshed mid-recording
        (re-initialising it closes every stream), so it keeps listing a device
        that was unplugged — and the open stream does not die either: it keeps
        delivering audio from some OTHER input. Measured on a real session
        (2026-10-29 19:03): headphones unplugged, the "External Microphone"
        stream went on for 15 minutes carrying a sample-for-sample copy of
        BlackHole, so audio played in the room never reached the recording or
        the captions. Replugging did not help: the device returns with a new
        AudioObjectID (175 → 190 → 146 seen the same day) while PortAudio's
        cache still points at the old one.
        """
        if sys.platform != "darwin":
            return []
        live = _coreaudio_device_ids()
        if not live:
            return []          # query failed: never rebuild on no information
        with self._lock:
            opened = dict(self._ca_ids)
            devices = list(self._streams)
        return [d for d in devices
                if d not in live
                or (opened.get(d) is not None and live[d] != opened[d])]

    def _rebuild_streams(self, stale: "list[str]") -> None:
        """Close every stream, re-initialise PortAudio, re-resolve the plan
        and reopen — the only way to reach a device PortAudio's cache has lost
        track of. All roles close and reopen together, so both channels take
        the same short gap and stay time-aligned; recorded frames carry over
        per ROLE, so a mic that changes device (headset → built-in) keeps one
        continuous channel.
        """
        old_wanted = list(self.wanted)
        with self._lock:
            carried = [list(self._frames.get(d, [])) for d in old_wanted]
        _log("STREAM", f"rebuild: stale={stale} wanted={old_wanted}")
        for dev in list(self._streams):
            self._close_one(dev, reason="rebuild")
        _refresh_portaudio()
        try:
            plan = resolve_audio_devices(query_fresh=False)
            new_wanted = [n for n in (plan.sys_source_name, plan.mic_name) if n]
        except Exception as e:
            _log("ERR", f"rebuild resolve: {type(e).__name__}: {e}")
            new_wanted = []
        if not new_wanted:
            new_wanted = old_wanted
        self.wanted = new_wanted
        self.role_labels = ["system", "mic"][: len(new_wanted)]
        opened = [d for d in new_wanted if self._try_open(d)]
        with self._lock:
            for i, dev in enumerate(new_wanted):
                prior = carried[i] if i < len(carried) else []
                if dev in self._frames:
                    self._frames[dev] = prior + self._frames[dev]
                elif prior:
                    self._frames[dev] = prior
            for old in old_wanted:
                if old not in new_wanted:
                    self._frames.pop(old, None)
        _log("HOTPLUG", f"rebuild: wanted={new_wanted} opened={opened}")

    def _monitor_iteration(self):
        """One pass of the monitor loop: query devices, re-resolve plan,
        reconcile streams. Extracted from `_monitor` so unit tests can drive
        it deterministically without spinning the wait loop."""
        stale = self._stale_streams()
        if stale and self.recording:
            self._rebuild_streams(stale)
            return
        try:
            with _portaudio_lock:
                avail = {
                    d["name"] for d in sd.query_devices()
                    if d["max_input_channels"] >= 1
                }
        except Exception as e:
            _log("ERR", f"monitor query_devices: {type(e).__name__}: {e}")
            avail = set()

        # Re-derive `wanted` from the resolver on every wake so the recorder
        # follows the latest plan (e.g. USB mic plugged in mid-recording
        # promotes from built-in to USB). query_fresh=False so PortAudio is
        # NOT terminated while our streams are open.
        try:
            plan = resolve_audio_devices(query_fresh=False)
        except Exception as e:
            _log("ERR", f"monitor resolve: {type(e).__name__}: {e}")
            plan = None

        # role index → (old_device, new_device) for any role swap this tick.
        # Used after open to prepend pre-swap frames so the recorded WAV keeps
        # audio continuity across the swap.
        role_swaps: dict[int, tuple[str | None, str | None]] = {}
        if plan is not None:
            new_wanted = [n for n in (plan.sys_source_name, plan.mic_name) if n]
            if new_wanted and new_wanted != self.wanted:
                # Log per-role swaps so the WAV's mid-recording boundary is
                # traceable. Index 0 = system-audio source, index 1 = mic.
                roles = ("system", "mic")
                for i, role in enumerate(roles):
                    old = self.wanted[i] if i < len(self.wanted) else None
                    new = new_wanted[i] if i < len(new_wanted) else None
                    if old != new:
                        _log("STREAM", f"{role} swap from={old!r} to={new!r} reason=hotplug")
                        role_swaps[i] = (old, new)
                self.wanted = new_wanted
                # Keep role_labels aligned so warning codes stay accurate.
                self.role_labels = list(roles[: len(new_wanted)])

        # Close streams that are either no longer wanted (mic swap: built-in
        # mic still attached but the resolver picked a USB mic instead) or
        # whose device disappeared from the live device list. Close BEFORE
        # opening so a role swap drains the old callback first.
        wanted_set = set(self.wanted)
        with self._lock:
            disappeared = [d for d in list(self._streams) if d not in avail]
            no_longer_wanted = [d for d in list(self._streams) if d in avail and d not in wanted_set]
        for dev in disappeared:
            self._close_one(dev, reason="disappeared")
            code = self._role_warning_code(dev, "disappeared")
            if code:
                self._emit_warning(code)
        for dev in no_longer_wanted:
            self._close_one(dev, reason="role-swap")

        # Open streams for wanted devices that just appeared (or just joined
        # `wanted` via a role swap).
        pending = [d for d in self.wanted if d not in self._streams]
        opened_this_tick: list[str] = []
        for dev in pending:
            if dev in avail and self._try_open(dev):
                opened_this_tick.append(dev)
                if self.on_device_added:
                    try:
                        self.on_device_added(dev)
                    except Exception as e:
                        _log("ERR", f"on_device_added callback: {type(e).__name__}: {e}")

        # Preserve audio continuity across role swaps: prepend the pre-swap
        # device's frames into the post-swap device's frame list. Must happen
        # AFTER _try_open (which reset _frames[new] to []) and AFTER the old
        # stream's _close_one (which drained its callback).
        for i, (old, new) in role_swaps.items():
            if old and new and new in self._frames:
                with self._lock:
                    carried = self._frames.pop(old, [])
                    self._frames[new] = carried + self._frames[new]
                if carried:
                    _log(
                        "STREAM",
                        f"role-swap carry: {len(carried)} frames from {old!r} into {new!r}",
                    )

        if opened_this_tick or disappeared or no_longer_wanted:
            _log(
                "HOTPLUG",
                f"reconcile: opened={opened_this_tick} "
                f"closed_disappeared={disappeared} closed_role_swap={no_longer_wanted}",
            )

        if _DEBUG:
            parts = []
            for dev in self.wanted:
                if dev in self._streams:
                    rms = self._rms.get(dev, 0.0)
                    tag = "有声" if rms > 0.001 else "静音"
                    parts.append(f"{dev}: {rms:.4f}({tag})")
                else:
                    parts.append(f"{dev}: 等待中")
            _log("STREAM", " | ".join(parts))

    def start(self):
        if not self.wanted:
            raise ValueError("没有选择任何录音设备")
        self.recording = True
        self._frames = {}
        self._rms = {}
        self._ca_ids = {}
        self.skipped = []
        self.warnings = []
        _hotplug_event.clear()  # don't fire on stale events from before start
        _recording_active.set()  # tell AudioDeviceMonitor to use the recording branch
        # NOTE: _recording_did_switch is NOT cleared here. The flag is cleared
        # at the entry of the recording-start lifecycle (before the
        # switch_output decision) so that the start-path's switch decision
        # drives the flag for the entire session. Clearing here would wipe
        # the bit just set by the start-path switch.

        try:
            with _portaudio_lock:
                avail = {
                    d["name"] for d in sd.query_devices()
                    if d["max_input_channels"] >= 1
                }
        except Exception as e:
            _log("ERR", f"start query_devices: {type(e).__name__}: {e}")
            avail = set()

        for device in self.wanted:
            if device in avail:
                if not self._try_open(device):
                    self.skipped.append(device)
            # 不在 avail 里：monitor 线程会在下一秒重试
        _log(
            "REC",
            f"start: wanted={self.wanted} opened={list(self._streams)} "
            f"skipped={self.skipped}",
        )
        # 无论开了几路，都启动监控线程（热插拔 + debug）。
        # Track the thread so stop() can join it before clearing _streams,
        # eliminating the race where _monitor_iteration's _try_open resets
        # _frames mid-stop and discards captured audio.
        self._monitor_thread = threading.Thread(
            target=self._monitor, daemon=True, name="RecorderMonitor"
        )
        self._monitor_thread.start()
        _log("REC", f"monitor thread started: name={self._monitor_thread.name!r}")

    def stop(self):
        self.recording = False
        _hotplug_event.set()  # wake monitor thread immediately so it exits
        # Join the monitor thread BEFORE clearing _streams. Without this,
        # _monitor_iteration could run concurrently with the stream cleanup
        # below: its `pending = [d for d in self.wanted if d not in
        # self._streams]` would see the cleared dict and call _try_open, which
        # resets self._frames[device] = [] — wiping captured audio.
        thread = self._monitor_thread
        if thread is not None and thread.is_alive():
            _log("REC", f"stop: joining monitor thread (timeout=2.0s)")
            thread.join(timeout=2.0)
            if thread.is_alive():
                _log("WARN", "recorder monitor join timeout after 2.0s")
            else:
                _log("REC", "stop: monitor thread joined cleanly")
        self._monitor_thread = None
        try:
            with self._lock:
                streams_to_close = dict(self._streams)
                self._streams.clear()
            for device, stream in streams_to_close.items():
                try:
                    stream.stop()
                except Exception as e:
                    _log("ERR", f"stream stop device={device!r}: {type(e).__name__}: {e}")
                try:
                    stream.close()
                except Exception as e:
                    _log("ERR", f"stream close device={device!r}: {type(e).__name__}: {e}")
                _log("STREAM", f"closed device={device!r} reason=recorder-stop")
            _log("REC", f"stop: closed {len(streams_to_close)} streams")
        finally:
            _recording_active.clear()  # AudioDeviceMonitor returns to idle branch

    # Frames per block when streaming the WAV out (~10 s at 48 kHz).
    _SAVE_BLOCK_FRAMES = 480_000

    @staticmethod
    def _iter_mono_blocks(frames: list, block: int):
        """Yield the device's audio as mono float32 arrays of exactly
        ``block`` frames (the last one may be shorter).

        Downmixes each callback chunk's channels (see LiveCaptionEngine.feed):
        channel 0 alone loses anything panned right.
        """
        pending: list = []
        have = 0
        for chunk in frames:
            mono = chunk.mean(axis=1) if chunk.ndim > 1 else chunk
            pending.append(mono)
            have += len(mono)
            while have >= block:
                buf = np.concatenate(pending)
                yield buf[:block]
                rest = buf[block:]
                pending = [rest] if len(rest) else []
                have = len(rest)
        if have:
            yield np.concatenate(pending)

    def save(self, path: Path) -> bool:
        """Write the recording as 16-bit stereo, streaming block by block.

        The old version concatenated the whole session and then made several
        full-size float copies (column_stack, clip, scale, astype, tobytes).
        An 83-minute recording is 240 M frames per device, so that peaked at
        ~7.5 GB of transient memory — measured 906 MB for 10 minutes — and on
        a 16 GB machine already holding the caption models it swapped: the
        log shows 25 s between `closed 2 streams` and `save:` for that
        session, all of it on the Qt thread. Streaming keeps the peak at one
        block regardless of length.
        """
        # 按 wanted 顺序收集各路音频（保证 L/R 声道语义）
        channels = []
        for device in self.wanted:
            frames = self._frames.get(device, [])
            channels.append(frames if frames else None)  # None = 该设备未录到任何数据

        # Surface partial-capture as labelled warnings (mic / system not opened).
        for device, ch in zip(self.wanted, channels):
            if ch is None:
                code = self._role_warning_code(device, "not-opened")
                if code:
                    self._emit_warning(code)

        valid = [c for c in channels if c is not None]
        if not valid:
            return False

        # (left, right) sources; the same list twice duplicates a lone channel.
        if len(valid) == 1:
            left = right = valid[0]
        else:
            c0, c1 = channels[0], channels[1]
            if c0 is None:
                left = right = valid[0]
            elif c1 is None:
                left = right = c0
            else:
                left, right = c0, c1

        block = self._SAVE_BLOCK_FRAMES
        total = 0
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            out = np.empty((block, 2), dtype=np.int16)
            lit = self._iter_mono_blocks(left, block)
            rit = lit if right is left else self._iter_mono_blocks(right, block)
            for lb in lit:
                rb = lb if right is left else next(rit, None)
                if rb is None:
                    break                      # shorter channel ended: trim
                n = min(len(lb), len(rb))
                if n == 0:
                    break
                o = out[:n]
                for col, src in ((0, lb), (1, rb)):
                    s = np.clip(src[:n], -1.0, 1.0)
                    s *= 32767
                    o[:, col] = s              # float → int16 truncates, as astype did
                wf.writeframes(o.tobytes())
                total += n
                if n < block:
                    break

        _log(
            "REC",
            f"save: path={path.name} channels={2} frames={total} "
            f"warnings={self.warnings}",
        )
        return True


# ── 绕过多输出设备的播放：把 BlackHole 实时转发到耳机/扬声器 ─────────────────

# The bypass check is event-driven (`_ProcessAudioListener`); this is only the
# self-heal wakeup in case CoreAudio drops a notification — the same pattern
# as AudioDeviceMonitor's safety timeout.
_PASSTHRU_SAFETY_TIMEOUT_SEC = 30.0
# Events arrive in bursts (one device switch measured as 2-4 `pdv#` callbacks
# within 100 ms); wait this long after the first so one check covers them all.
_PASSTHRU_DEBOUNCE_SEC = 0.15
# How long no app may bypass before forwarding stops — enough to ride out a
# pause or a track change without flapping.
_PASSTHRU_IDLE_GRACE_SEC = 3.0


# The forwarding stream runs in its own process. The callback is Python, and
# in-process it competed for the GIL with the caption engine's threads: a
# real 7-minute session logged 2 glitches the user heard as dropouts, and a
# stress test (4 busy Python threads alongside) measured 157 under/overflows
# in 40 s in-process against 0 in a subprocess under the same load.
# The child exits when its stdin closes — on stop(), or when MeetingScribe
# dies — so a crash can't leave an orphan forwarding audio forever.
_PASSTHRU_CHILD = r"""
import sys, sounddevice as sd
src, dst, sr = sys.argv[1], sys.argv[2], int(sys.argv[3])
glitches = [0]
def cb(indata, outdata, frames, time_info, status):
    if status:
        glitches[0] += 1
    outdata[:] = indata
with sd.Stream(device=(src, dst), samplerate=sr, channels=2,
               dtype="float32", callback=cb):
    print("ready", flush=True)
    sys.stdin.read()
print(glitches[0], flush=True)
"""
_PASSTHRU_READY_TIMEOUT_SEC = 5.0


class _BlackHolePassthrough:
    """Plays the capture device (BlackHole) out to a physical output.

    One PortAudio full-duplex stream with BlackHole as input and the
    headphones / speakers as output; the callback just copies. The two
    devices run on independent clocks and deliver audio in different block
    sizes (BlackHole: ~85 ms bursts), so something must buffer between them —
    here PortAudio's CoreAudio backend does. A hand-written jitter buffer did
    the same with ~0.15 s delay but ~60 lines of our own; the duplex stream
    reports ~0.6 s (0.43 in + 0.17 out) and was chosen for simplicity, since
    forwarding only serves the rare app that bypasses the Multi-Output, used
    for listening. Lower latency is not available: latency="low" fails to
    start (AUHAL -10863) and latency=0.1 is ignored.

    The stream lives in a child process (`_PASSTHRU_CHILD`) so the caption
    engine can't starve its callback of the GIL. Under/overflow flags are
    counted there and logged at stop.
    """

    def __init__(self, src: str, dst: str, samplerate: int = 48000):
        self.src, self.dst, self.sr = src, dst, samplerate
        self.glitches = 0
        self._proc: "subprocess.Popen | None" = None

    @property
    def pid(self) -> "int | None":
        return self._proc.pid if self._proc else None

    def start(self) -> None:
        import select
        proc = subprocess.Popen(
            [sys.executable, "-c", _PASSTHRU_CHILD, self.src, self.dst, str(self.sr)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True)
        ready, _, _ = select.select([proc.stdout], [], [], _PASSTHRU_READY_TIMEOUT_SEC)
        line = proc.stdout.readline().strip() if ready else ""
        if line != "ready":
            proc.kill()
            err = (proc.communicate()[1] or "").strip().splitlines()
            raise RuntimeError(f"passthrough child failed to start: "
                               f"{err[-1] if err else 'timeout'}")
        self._proc = proc

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            out, _ = proc.communicate(input="", timeout=3)
            self.glitches = int((out or "0").split()[-1])
        except Exception as e:
            proc.kill()
            _log("PASSTHRU", f"child stop dst={self.dst!r}: {type(e).__name__}: {e}")
        _log("PASSTHRU", f"stream stats dst={self.dst!r} glitches={self.glitches}")


class _ProcessAudioListener:
    """CoreAudio listeners that wake the bypass check when audio routing
    changes, instead of polling.

    Listens on the system object for the process list (`prs#`: an app starts
    or stops using audio), the device list (`dev#`) and the system output
    (`sOut`: headphones plugged in / out, the forwarding target), and on
    every process object for its output devices (`pdv#`) and running-output
    flag (`piro`). Measured: a process moving from BlackHole to the speakers
    fires `pdv#` at the moment of the switch, and `prs#` fires when a process
    appears; `piro` did not fire on its own in that test, `pdv#` covers the
    same transitions. Callbacks only set `wake` — the work happens on the
    monitor thread, never on CoreAudio's.
    """

    def __init__(self, wake: threading.Event):
        self._wake = wake
        self._ca = None
        self._cb = None
        self._Addr = None
        self._regs: list = []          # (object id, address) — kept alive
        self._watched: set = set()

    def install(self) -> bool:
        if sys.platform != "darwin":
            return False
        import ctypes, ctypes.util, struct

        ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))

        class _Addr(ctypes.Structure):
            _fields_ = [("sel", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("elem", ctypes.c_uint32)]

        proc_type = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p)

        def _on_event(_obj, _n, _addrs, _client):
            self._wake.set()
            return 0  # noErr

        for fn in (ca.AudioObjectAddPropertyListener,
                   ca.AudioObjectRemovePropertyListener):
            fn.argtypes = [ctypes.c_uint32, ctypes.POINTER(_Addr), proc_type,
                           ctypes.c_void_p]
            fn.restype = ctypes.c_int32
        self._ca, self._cb, self._Addr = ca, proc_type(_on_event), _Addr
        self._fcc = lambda s: struct.unpack(">I", s.encode())[0]
        ok = [self._add(1, sel) for sel in ("prs#", "dev#", "sOut")]
        if not ok[0]:
            self.remove()
            return False
        self.sync()
        return True

    def _add(self, obj: int, sel: str, scope: str = "glob") -> bool:
        wildcard = scope == "****"
        addr = self._Addr(self._fcc(sel), self._fcc(scope),
                          0xFFFFFFFF if wildcard else 0)
        try:
            ret = self._ca.AudioObjectAddPropertyListener(
                obj, addr, self._cb, None)
        except Exception:
            ret = -1
        if ret == 0:
            self._regs.append((obj, addr))
        return ret == 0

    def sync(self) -> None:
        """Watch process objects that appeared since the last call."""
        if self._ca is None:
            return
        import ctypes
        addr = self._Addr(self._fcc("prs#"), self._fcc("glob"), 0)
        sz = ctypes.c_uint32(0)
        if self._ca.AudioObjectGetPropertyDataSize(1, ctypes.byref(addr), 0, None,
                                                   ctypes.byref(sz)):
            return
        arr = (ctypes.c_uint32 * (sz.value // 4))()
        if self._ca.AudioObjectGetPropertyData(1, ctypes.byref(addr), 0, None,
                                               ctypes.byref(sz), arr):
            return
        current = set(arr)
        for p in current - self._watched:
            self._add(p, "pdv#", "****")
            self._add(p, "piro")
        # A departed process takes its object (and our listener) with it.
        self._regs = [(o, a) for o, a in self._regs if o == 1 or o in current]
        self._watched = current

    def remove(self) -> None:
        for obj, addr in self._regs:
            try:
                self._ca.AudioObjectRemovePropertyListener(obj, addr, self._cb, None)
            except Exception as e:
                _log("PASSTHRU", f"listener remove obj={obj}: {type(e).__name__}: {e}")
        self._regs = []
        self._watched = set()


def _start_bypass_monitor(cfg: dict, plan: "AudioPlan") -> "_BypassMonitor | None":
    """Start the bypass watchdog for a recording, or None when it does not
    apply (off in config, not macOS, no system-audio source). Never raises:
    recording must not depend on it."""
    if sys.platform != "darwin" or not plan.sys_source_name:
        return None
    if not (cfg.get("audio") or {}).get("passthrough_bypass", True):
        return None
    try:
        mon = _BypassMonitor(plan.sys_source_name, plan.restore_output_name)
        mon.start()
        return mon
    except Exception as e:
        _log("ERR", f"passthru monitor start: {type(e).__name__}: {e}")
        return None


def _stop_bypass_monitor(mon: "_BypassMonitor | None") -> None:
    if mon is None:
        return
    try:
        mon.stop()
    except Exception as e:
        _log("ERR", f"passthru monitor stop: {type(e).__name__}: {e}")


class _BypassMonitor(threading.Thread):
    """Recording-time watchdog: forwards BlackHole to the user's physical
    output while some app is playing straight into BlackHole.

    Checks once synchronously in `start()` (the press of the record button),
    then whenever `_ProcessAudioListener` reports a routing change — an app
    starting, stopping or switching output, or the system output changing —
    with `_PASSTHRU_SAFETY_TIMEOUT_SEC` as the only timed wakeup (it was a
    1 s poll first; events made it unnecessary). Forwarding follows the current
    physical output (`_get_system_output_device`, which tracks a headphone
    plug mid-recording) and never targets a virtual or aggregate device, so it
    cannot feed back into the capture. Everything logs under [PASSTHRU].

    Known trade-off: BlackHole also carries apps that DID go through the
    Multi-Output, so while forwarding is on their audio is heard twice
    (direct + forwarded, tens of ms apart). Logged when it happens; hearing
    the bypassing app at all wins.
    """

    def __init__(self, capture_name: str, fallback_output: "str | None"):
        super().__init__(name="BypassMonitor", daemon=True)
        self.capture = capture_name
        self.fallback = fallback_output
        self._stop_evt = threading.Event()
        self._wake = threading.Event()
        self._listener = _ProcessAudioListener(self._wake)
        self._pt: "_BlackHolePassthrough | None" = None
        self._idle_since: "float | None" = None
        self._warned_double = False

    def start(self) -> None:
        # Listeners first, so a re-route that lands during the initial check
        # still wakes the thread afterwards.
        if not self._listener.install():
            _log("PASSTHRU", "process listeners unavailable; "
                             f"checking every {_PASSTHRU_SAFETY_TIMEOUT_SEC:g}s only")
        try:
            if not self._tick():
                self._listener.remove()
                return          # API unavailable: nothing to watch
        except Exception as e:
            _log("ERR", f"passthru initial check: {type(e).__name__}: {e}")
        super().start()

    def _next_timeout(self) -> float:
        if self._idle_since is None:
            return _PASSTHRU_SAFETY_TIMEOUT_SEC
        left = _PASSTHRU_IDLE_GRACE_SEC - (time.time() - self._idle_since)
        return max(0.05, min(left, _PASSTHRU_SAFETY_TIMEOUT_SEC))

    def run(self) -> None:
        while not self._stop_evt.is_set():
            self._wake.wait(self._next_timeout())
            if self._stop_evt.is_set():
                break
            if self._wake.is_set():
                time.sleep(_PASSTHRU_DEBOUNCE_SEC)    # coalesce the burst
                self._wake.clear()
            try:
                self._listener.sync()
                if not self._tick():
                    return
            except Exception as e:
                _log("ERR", f"passthru tick: {type(e).__name__}: {e}")

    def stop(self) -> None:
        self._stop_evt.set()
        self._wake.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout=2.0)
        self._listener.remove()
        self._set_forwarding(None, "recording stopped")

    # Not `_target`: threading.Thread keeps its run-callable in self._target.
    def _pick_output(self, transports: "dict[str, str]") -> "str | None":
        for name in (_get_system_output_device(), self.fallback):
            if (name and name != self.capture
                    and transports.get(name) not in _TRANSPORT_VIRTUAL_OR_AGGREGATE
                    and name in transports):
                return name
        return None

    def _tick(self) -> bool:
        """One check. False = per-process audio API unavailable; stop."""
        procs = _audio_output_processes()
        if procs is None:
            _log("PASSTHRU", "per-process audio API unavailable "
                             "(needs macOS 14.2+); bypass check off")
            return False
        transports = _coreaudio_device_info()
        bypass = _bypassing_processes(procs, self.capture, transports, os.getpid())
        if bypass:
            self._idle_since = None
            target = self._pick_output(transports)
            who = ", ".join(f"{p['bundle'] or '?'}(pid {p['pid']})" for p in bypass)
            self._set_forwarding(target, f"bypassing: {who}")
            if self._pt and not self._warned_double and any(
                    p not in bypass and self.capture in p.get("devices", [])
                    for p in procs
                    if p.get("pid") not in (os.getpid(), self._pt.pid)):
                self._warned_double = True
                _log("PASSTHRU", "another app plays through the Multi-Output "
                                 "too; it is heard twice while forwarding")
        elif self._pt:
            if self._idle_since is None:
                self._idle_since = time.time()
            elif time.time() - self._idle_since >= _PASSTHRU_IDLE_GRACE_SEC:
                self._idle_since = None
                self._set_forwarding(None, "no bypassing app")
        return True

    def _set_forwarding(self, target: "str | None", why: str) -> None:
        cur = self._pt.dst if self._pt else None
        if target == cur:
            return
        if self._pt:
            self._pt.stop()
            self._pt = None
            _log("PASSTHRU", f"stop dst={cur!r} ({why})")
        if target:
            pt = _BlackHolePassthrough(self.capture, target)
            try:
                pt.start()
            except Exception as e:
                _log("ERR", f"passthru start dst={target!r}: {type(e).__name__}: {e}")
                return
            self._pt = pt
            _log("PASSTHRU", f"start src={self.capture!r} dst={target!r} ({why})")
        elif why.startswith("bypassing"):
            _log("PASSTHRU", f"no physical output to forward to ({why})")


# ── 实时双语字幕引擎 ─────────────────────────────────────────────────────────

_CAPTION_SAMPLE_RATE = 16000       # every caption ASR backend consumes 16 kHz mono
# Peak RMS above which a source counts as "heard" for speaker attribution.
# 0.01 was measured too high: a built-in mic at conversational distance sits
# around 0.003-0.008 per 250 ms window, so neither source ever qualified.
_CAPTION_ROLE_RMS_FLOOR = 0.002
_CAPTION_RING_SECONDS = 30.0       # per-source backlog cap while models are loading
_CAPTION_PACER_INTERVAL = 0.25     # seconds between drain/mix/feed iterations
# Shutdown budgets. The ASR thread shares the cached streaming recognizer with
# the next session, so it is worth waiting for; the others are abandoned after
# a token wait because they can be deep inside an uninterruptible call and
# their late events are dropped by the session gate anyway.
_CAPTION_STOP_ASR_TIMEOUT = 5.0
_CAPTION_STOP_TOKEN_TIMEOUT = 0.5

def _hotword_term_list(hotword: str, phrases: "list[str] | None" = None) -> "list[str]":
    """All hotword terms as a list: the space-separated single words plus any
    multi-word phrases, de-duplicated case-insensitively, order preserved.

    Two stores because the flat `hotword` string uses space as its separator
    and so cannot hold a phrase. Keeping it that way means every existing
    consumer (FunASR's `generate(hotword=…)`, the config editor, hand edits)
    is unaffected, and only the consumers that can USE a phrase — the qwen
    glossary and caption case restoration — read both.
    """
    out, seen = [], set()
    for term in list((hotword or "").split()) + list(phrases or []):
        term = " ".join(str(term).split())          # collapse inner whitespace
        low = term.lower()
        if term and low not in seen:
            seen.add(low)
            out.append(term)
    return out

# Endpoint (sentence-break) rules forwarded to sherpa. Bounds are sanity
# guards, not preferences: rule2 below ~0.3 s splits inside a normal pause and
# above ~3 s merges two speakers' turns into one line, and rule3 is the
# hard ceiling on how long a single caption line may keep growing.
_CAPTION_ENDPOINT_BOUNDS = {
    "rule1_min_trailing_silence": (0.3, 10.0),
    "rule2_min_trailing_silence": (0.3, 5.0),
    "rule3_min_utterance_length": (5.0, 120.0),
}


def _caption_endpoint_rules(lc_cfg: dict) -> dict:
    """Endpoint thresholds for the streaming recognizer, clamped to sane range.

    Longer thresholds mean fewer, longer caption lines: more context per line
    for the refine and review passes to work with, at the cost of the line
    appearing on screen later. A junk value in config must not silently
    disable sentence breaking, so each key falls back to its default and is
    clamped rather than trusted.
    """
    defaults = DEFAULT_CONFIG["live_captions"]["endpoint"]
    got = (lc_cfg or {}).get("endpoint") or {}
    out = {}
    for key, default in defaults.items():
        lo, hi = _CAPTION_ENDPOINT_BOUNDS[key]
        try:
            val = float(got.get(key, default))
        except (TypeError, ValueError):
            _log("CAPTION", f"endpoint {key}={got.get(key)!r} not a number, "
                            f"using {default}")
            val = float(default)
        clamped = min(max(val, lo), hi)
        if clamped != val:
            _log("CAPTION", f"endpoint {key}={val} out of [{lo}, {hi}], "
                            f"clamped to {clamped}")
        out[key] = clamped
    return out

_SHERPA_RELEASE_BASE = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/")
_SHERPA_ZIPFORMER_URL = (
    _SHERPA_RELEASE_BASE
    + "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2"
)
# Chinese captions (`language: "zh"`), picked by `live_captions.zh_model`.
# Measured 2026-10-30 on four real recordings from the built-in mic (45 s
# test, 4-min meeting, 4-min book talk, 4-min zh/en code-switching), CER
# against the offline paraformer-large transcript of the same audio, plus
# adjacent repeated CJK chars per 1000 (offline reference: 0 / 2 / 28 / 10):
#
#   model                     CER test/meet/read/mixed   repeats       RTF
#   zipformer bilingual 2023  31 / 88 / 96 / 69 %         152/116/198/79  0.035
#   paraformer bilingual      17 / 27 / 19 / 32 %         0/17/37/11      0.035
#   zipformer zh 2025         21 / 39 / 13 / 34 %         0/3/18/4        0.05
#   zipformer zh xlarge 2025   6 / 44 / 13 / 30 %         0/1/21/1        0.12
#
# The 2023 zipformer is clean on its own close-talk test wavs but stutters on
# far-field room audio (「今天点点点点点什么」) — neither gain, polyphase
# resampling nor sherpa's own resampler changed that, so it is the model.
# The 2025 zipformers are Chinese-only (byte-level BPE, multi_zh-hans data):
# English terms vanish (DB → 「津」, monitor / testing dropped), which is why
# paraformer is the default — it kept performance / owner / mysql / api. Its
# CER is flattered by a same-family reference; the repeat and English counts
# are not. No model gets hotword biasing any more (measured: it made the
# 2023 zipformer WORSE, 31 → 44 % on the test clip; paraformer can't bias).
_SHERPA_ZH_URLS = {
    "paraformer": _SHERPA_RELEASE_BASE
    + "sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2",
    "zipformer-2025": _SHERPA_RELEASE_BASE
    + "sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30.tar.bz2",
    "zipformer-2025-xlarge": _SHERPA_RELEASE_BASE
    + "sherpa-onnx-streaming-zipformer-zh-xlarge-int8-2025-06-30.tar.bz2",
    "zipformer-2023": _SHERPA_ZIPFORMER_URL,
}
_CAPTION_ZH_MODEL_DEFAULT = "paraformer"
# English captions: NVIDIA Nemotron Speech Streaming EN 0.6B (Jan 2026), the
# sherpa-onnx int8 export. Unlike the 2023 bilingual zipformer it emits real
# casing and punctuation, and it is an English-first model — the zipformer
# is a Chinese model that also knows some English. One export per encoder
# chunk size; the chunk is baked into the ONNX graph, not a runtime knob.
# NVIDIA's own WER (OpenASR avg, no PnC): 80 ms 8.43 % · 160 ms 7.67 % ·
# 560 ms 7.07 % · 1120 ms 6.93 %.
_SHERPA_NEMOTRON_URLS = {
    ms: _SHERPA_RELEASE_BASE
    + f"sherpa-onnx-nemotron-speech-streaming-en-0.6b-{ms}ms-int8-2026-04-25.tar.bz2"
    for ms in (80, 160, 560, 1120)
}
_CAPTION_LANGUAGES = ("en", "zh")


def _caption_language(lc_cfg: dict) -> str:
    """`live_captions.language`, normalised; junk falls back to "en" (logged)."""
    raw = str(lc_cfg.get("language") or "en").strip().lower()
    if raw in _CAPTION_LANGUAGES:
        return raw
    _log("CAPTION", f"language={raw!r} not one of {_CAPTION_LANGUAGES}, using 'en'")
    return "en"


_CAPTION_TRANSLATE_TARGETS = ("zh", "en", "off")


def _caption_translate_to(lc_cfg: dict) -> str:
    """`live_captions.translate_to`: "zh" / "en" / "off".

    Unset or junk → the language opposite to the recognition language, which
    is what every session did before the target became selectable.
    """
    raw = str(lc_cfg.get("translate_to") or "").strip().lower()
    if raw in _CAPTION_TRANSLATE_TARGETS:
        return raw
    if raw:
        _log("CAPTION", f"translate_to={raw!r} not one of "
                        f"{_CAPTION_TRANSLATE_TARGETS}, using the default")
    return "en" if _caption_language(lc_cfg) == "zh" else "zh"


def _caption_mt_active(lc_cfg: dict) -> bool:
    """Whether this session translates at all: not "off", and not into the
    language being recognized (an English meeting with English captions)."""
    target = _caption_translate_to(lc_cfg)
    return target != "off" and target != _caption_language(lc_cfg)


def _caption_mt_wanted(text: str, lc_cfg: dict) -> bool:
    """Whether this LINE needs translating. Every backend picks its direction
    by sniffing the line, so skipping lines already in the target language is
    all it takes to pin the direction — the bilingual zipformer emits English
    lines in a Chinese session, and translating those "into English" would
    just send them to Chinese."""
    if not _caption_mt_active(lc_cfg):
        return False
    return _caption_is_english(text) != (_caption_translate_to(lc_cfg) == "en")


def _caption_asr_model_url(lc_cfg: dict) -> str:
    """Release archive for the configured caption language.

    "zh" picks `zh_model` from `_SHERPA_ZH_URLS` (paraformer by default; junk
    falls back to it, logged). "en" picks the Nemotron export whose chunk
    size is closest to `en_chunk_ms`.
    """
    if _caption_language(lc_cfg) == "zh":
        want = str(lc_cfg.get("zh_model") or _CAPTION_ZH_MODEL_DEFAULT).strip().lower()
        if want not in _SHERPA_ZH_URLS:
            _log("CAPTION", f"zh_model={want!r} not one of {list(_SHERPA_ZH_URLS)}, "
                            f"using {_CAPTION_ZH_MODEL_DEFAULT!r}")
            want = _CAPTION_ZH_MODEL_DEFAULT
        return _SHERPA_ZH_URLS[want]
    try:
        want = float(lc_cfg.get("en_chunk_ms") or 560)
    except (TypeError, ValueError):
        want = 560.0
    chunk = min(_SHERPA_NEMOTRON_URLS, key=lambda ms: abs(ms - want))
    if chunk != want:
        _log("CAPTION", f"en_chunk_ms={want:g} not an exported size, using {chunk}")
    return _SHERPA_NEMOTRON_URLS[chunk]


def _caption_asr_model_dir(lc_cfg: dict) -> Path:
    """`asr_model_dir` when set (an explicit override wins over language),
    otherwise the auto-downloaded model for the configured language."""
    cfg_dir = (lc_cfg.get("asr_model_dir") or "").strip()
    if cfg_dir:
        return Path(cfg_dir).expanduser()
    return _ensure_sherpa_model(_caption_asr_model_url(lc_cfg))

# Heavy caption backends survive across recording sessions so a new recording
# doesn't re-load multi-GB models. Keyed ("asr"|"mt", mode); ASR entries get
# reset_session() before reuse.
_caption_backend_cache: dict = {}


def _close_caption_llm_backends() -> None:
    """atexit: release cached llama.cpp models (qwen / hymt) explicitly.

    Left to process teardown, ggml's Metal device is freed by a C++ static
    destructor while the model still holds its GPU residency set, which
    aborts (`GGML_ASSERT([rsets->data count] == 0)`, exit 134) — measured at
    the end of a `captions --mt hymt` replay whose report had already
    printed. Python's atexit runs before those destructors.
    """
    for backend in list(_caption_backend_cache.values()):
        _close_llm_backend(backend, timeout=10)


def _close_llm_backend(backend, timeout: float) -> bool:
    """Free one cached llama.cpp backend; False if it is still busy.

    The MT worker may still be inside a call: the engine abandons slow
    workers on stop, and freeing the model under a running decode aborts
    too (`GGML_ASSERT(backend_res != nullptr)`, measured after a replay
    with context translation, whose calls run longer). So wait for its lock
    — one call is a few seconds at most — and if it never frees up, skip
    the close: at exit the teardown assert is the lesser evil than a hang.
    Backends without a llama model (sherpa, Marian) report True: dropping
    the reference is all they need.
    """
    llm = getattr(backend, "_llm", None)
    close = getattr(llm, "close", None)
    if close is None:
        return True
    lock = getattr(backend, "_llm_lock", None)
    if lock is not None and not lock.acquire(timeout=timeout):
        return False
    # The lock is deliberately never released: a straggling worker must
    # block on it rather than call into a freed model.
    try:
        close()
    except Exception as e:
        _log("CAPTION", f"llm close: {type(e).__name__}: {e}")
    return True


atexit.register(_close_caption_llm_backends)

# GUI exit budget after the window closes (see the end of `_cmd_ui_body`):
# above the atexit LLM close's 10 s per busy backend (qwen + hymt can both be
# cached), below "the user notices a ghost app in the Dock".
_UI_EXIT_WATCHDOG_SEC = 30


def _release_caption_models() -> "list[str]":
    """Free the cached llama.cpp translation models so an idle app gives the
    memory back.

    Models are cached across recordings so the next one starts instantly, but
    nothing ever let go of them: measured, the GUI sat at 1.27 GB idle after
    one English session. Only the llama.cpp backends (HY-MT / Qwen) go,
    because they are the only ones where releasing pays — measured over four
    load/release cycles:
      - HY-MT: ~1.2 GB returned each time, reload 0.2-0.9 s;
      - the sherpa recognizer: almost nothing returned (onnxruntime's memory
        stays with the allocator) while each reload grew the process ~100 MB,
        so releasing it costs reload time and memory;
      - refine's paraformer-large (`_funasr_model_cache`, shared with the
        offline pipeline): a 27 s reload.
    The caller must make sure no caption engine is running — the GUI calls
    this on the Qt thread, which is also where recording and captions start,
    so nothing can load a model concurrently. Returns what was released.
    """
    released = []
    for key in list(_caption_backend_cache):
        backend = _caption_backend_cache[key]
        if getattr(getattr(backend, "_llm", None), "close", None) is None:
            continue
        # Short wait: this runs on the UI thread, and a busy model is just
        # kept for the next round rather than worth a freeze.
        if not _close_llm_backend(backend, timeout=1.0):
            continue
        del _caption_backend_cache[key]
        released.append(type(backend).__name__)
    if released:
        import gc
        gc.collect()
    return released


def _caption_resample(x: "np.ndarray", sr_from: int, sr_to: int = _CAPTION_SAMPLE_RATE) -> "np.ndarray":
    """Linear-interpolation mono resample; fidelity is plenty for ASR feeds."""
    x = np.asarray(x, dtype=np.float32)
    if sr_from == sr_to or x.size == 0:
        return x
    n_out = int(round(x.size * sr_to / sr_from))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    xp = np.linspace(0.0, 1.0, num=x.size, endpoint=False)
    xq = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)


def _caption_is_english(text: str) -> bool:
    """Crude language sniff: mostly ASCII letters → treat as English source."""
    letters = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
    return letters >= 3 and letters >= 3 * max(cjk, 1)


# Pure filler syllables safe to drop anywhere. Grammatical sentence
# particles (呢 / 啊 / 吧 / 嘛 / 呀) intentionally stay — they carry tone.
# Multi-char interjections listed before their single-char substrings.
_CAPTION_FILLERS = ("哎呀", "哎哟", "哎呦", "嗯", "呃", "唉", "哎")

# 2-char stutter collapse whitelist: characters that never legitimately
# reduplicate as a word. Deliberately excludes verbs like 看/说/做/听/问
# ("看看" / "说说" are valid soft-imperatives) and words like 好/慢/常/明
# ("好好" / "慢慢" / "常常" / "明明" are valid). Applied AFTER the 3+ char
# collapse so cases like 「都都都 → 都」 still work at that rule.
_CAPTION_STUTTER_2CHAR = re.compile(
    r"(我|你|他|她|它|没|是|但|而|或|也|还|就|都|这|那|哪|谁|什|怎|如|因|所|"
    r"把|被|让|给|从|到|在)\1"
)


def _caption_tidy_zh(text: str) -> str:
    """Clean verbatim speech transcripts for subtitle display.

    1. Drops pure filler syllables (嗯 / 呃 / 哎呀 …) — see _CAPTION_FILLERS.
    2. Collapses adjacent stutter repeats: 「所以就像所以就像」→「所以就像」，
       「但是但是」→「但是」，「都都都」→「都」. Longest n-grams first so
       nested repeats collapse correctly. Two-char reduplications (谢谢 /
       刚刚 / 慢慢) are intentional Chinese and stay: single chars only
       collapse at 3+ repeats, n-gram collapsing starts at n=2.
    3. Sweeps up punctuation orphans the removals leave behind.

    Applied centrally before captions are displayed / translated, so the
    English line benefits too.
    """
    if not text or _caption_is_english(text):
        return text
    for f in _CAPTION_FILLERS:
        text = text.replace(f, "")
    text = re.sub(r"(.)\1{2,}", r"\1", text)          # 都都都 → 都
    for n in range(8, 1, -1):                          # 所以就像所以就像 → 所以就像
        text = re.sub(r"(.{%d})\1+" % n, r"\1", text)
    text = _CAPTION_STUTTER_2CHAR.sub(r"\1", text)     # 没没 / 就就 / 我我 → 单字
    text = re.sub(r"[，、]{2,}", "，", text)
    text = re.sub(r"[，、]+(?=[。？！，])", "", text)
    text = re.sub(r"^[，、。？！\s]+", "", text)
    return text


# Decoding guards shared by the Marian / NLLB caption backends. Greedy
# decoding (num_beams=1, chosen for latency) degenerates into loops when the
# ASR hands it noise; forbidding any repeated 6-token n-gram plus a mild
# penalty stops it at the source, before the display-layer collapse.
_MT_NO_REPEAT_NGRAM = 6
_MT_REPETITION_PENALTY = 1.15


def _collapse_mt_repeats(text: str) -> str:
    """Collapse degenerate repetition in MT output.

    Backstop for NMT's classic failure on garbage input: a caption line of
    「AND THEN OKAY WERE CON YEAH」 came back as 「…雅 的 内容 雅 的 内容 …」
    ×30 followed by 「Ya Ya Ya …」 ×100. `no_repeat_ngram_size` on the
    generate() call prevents most of it; this catches whatever slips through
    (e.g. a hand-configured backend, or repeats longer than the n-gram bound).

    Word-level rules run first and need 3+ occurrences, so English keeps its
    legitimate repeats ("very very good"). Character-level rules only apply to
    non-English output, where a repeated long n-gram is broken even at 2
    occurrences — running them on English would eat "very very" as the 5-char
    n-gram "very ". This is the translation-only tidy; source-side rules live
    in `_caption_tidy_zh`, which deliberately leaves English alone.
    """
    if not text:
        return text
    # Word-level, SHORTEST phrase first: "Ya Ya Ya Ya" → "Ya",
    # "the plan the plan the plan" → "the plan". Longest-first would leave
    # "Ya Ya" behind — 6 × "Ya" reads as 3 × the phrase "Ya Ya", which
    # collapses to a pair that no longer trips the 3+ threshold.
    for n in range(1, 7):
        text = re.sub(
            r"\b((?:[A-Za-z0-9']+ ){%d}[A-Za-z0-9']+)(?: \1\b){2,}" % (n - 1),
            r"\1", text)
    if not _caption_is_english(text):
        for n in range(8, 3, -1):       # long n-grams: 2+ repeats is broken
            text = re.sub(r"(.{%d})\1+" % n, r"\1", text)
        for n in range(3, 0, -1):       # short ones need 3+
            text = re.sub(r"(.{%d})\1{2,}" % n, r"\1", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def _caption_fix_case(text: str, hotwords: "list[str] | None" = None) -> str:
    """Normalize SHOUTED English from the streaming ASR into sentence case.

    The fast-mode zipformer emits English in all caps ("AND THEN OKAY WERE
    CON YEAH"), which reads as shouting next to the mixed-case lines the
    refine pass produces for the same session. Only touches text that is
    genuinely all-caps: a line with any lowercase is left alone, so
    deliberate acronyms in normal text ("GKE 集群") never get downcased.

    Known hotwords keep their configured casing (`ChatOps`, `gVisor`), and
    the standalone pronoun "I" stays capitalized.
    """
    if not text:
        return text
    uppers = [c for c in text if c.isascii() and c.isalpha() and c.isupper()]
    if len(uppers) < 3 or any(
            c.isascii() and c.isalpha() and c.islower() for c in text):
        return text
    out = text.lower()
    for w in (hotwords or []):
        if len(w) < 2 or not any(c.isascii() and c.isalpha() for c in w):
            continue
        out = re.sub(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(w.lower()),
                     w, out)
    out = re.sub(r"(?<![A-Za-z0-9'])i(?![A-Za-z0-9'])", "I", out)
    out = re.sub(r"\bi'(m|ll|ve|d)\b", lambda m: "I'" + m.group(1), out)
    # Sentence case: first letter of the line and after . ! ?
    out = re.sub(r"(^|[.!?]\s+)([a-z])",
                 lambda m: m.group(1) + m.group(2).upper(), out)
    return out


# Interjections that carry no content even as a whole line. Distinct from
# _CAPTION_FILLERS (which are stripped INSIDE a line): 啊 / 吧 / 呢 are kept
# mid-sentence because they carry tone, but a line that is nothing but 啊 is
# noise. Short real answers (对 / 好 / 是 / 可以) are deliberately absent.
_CAPTION_NOISE_ONLY = set("啊呢嗯呃哦噢唉哎呀吧嘛唔额诶欸")


def _caption_is_noise(text: str) -> bool:
    """True for finalized lines with no content worth showing.

    The streaming model emits a stray letter or particle for a cough, a
    keyboard tap or an "mmm" — measured on a real 34-minute meeting, those
    junk lines (`M`, `N`, `A`, `啊。`) were 4 of the 8 speaker clusters the
    voice print created, each from a single segment, and they exhausted
    `max_speakers` so genuinely new speakers later got folded into existing
    ones. Dropping them at the source fixes the captions AND the clustering.
    """
    core = re.sub(r"[\s\W_]+", "", text or "", flags=re.UNICODE)
    if not core:
        return True
    if len(core) == 1 and core.isascii() and core.isalpha():
        return True     # "M" / "N" / "A" — a cough, not a word
    return all(ch in _CAPTION_NOISE_ONLY for ch in core)


def _dedup_caption_boundary(prev: str, curr: str, max_overlap: int = 12) -> str:
    """Strip curr's leading n-gram when it matches prev's trailing n-gram.

    Handles the paraformer streaming chunk-boundary duplicate pattern:
        prev = "…运维体系那一块"
        curr = "那一块。对，运维体系那块就"
        → curr becomes "。对，运维体系那块就"

    Trailing punctuation on prev is stripped for comparison (paraformer
    auto-adds 。 / ，). Minimum overlap = 2 chars to avoid single-char
    coincidences (e.g. two lines both starting with 我).
    """
    if not prev or not curr:
        return curr
    prev_norm = re.sub(r"[，。？！、,.?!;； \t]+$", "", prev)
    limit = min(max_overlap, len(prev_norm), len(curr))
    for n in range(limit, 1, -1):
        if prev_norm.endswith(curr[:n]):
            return curr[n:]
    return curr


def _append_hypothesis(clean: str, delta: str) -> str:
    """Append a streaming chunk's new text, stripping a boundary duplicate.

    Streaming decoders are append-only: once a token is emitted it cannot be
    revised, so a syllable split across a chunk boundary gets committed twice
    — measured on 18 s of real audio, the streaming pass produced 129 chars
    where the offline pass produced 101 (+28 %), all of it repeats like
    「今天今天天」/「十三十三」/「如果你如果」.

    Since the duplicate always sits at the JOIN, the fix is to check the new
    chunk's head against the text already accumulated — `_dedup_caption_boundary`
    with its 2-character minimum, so a single-character coincidence (a genuine
    「看看」 split across the boundary) is left alone.
    """
    if not delta:
        return clean
    return clean + _dedup_caption_boundary(clean, delta)


def _join_caption_texts(parts: "list[str]") -> str:
    """Join caption fragments for display: bare join between CJK chars,
    single space when either side of the boundary is ASCII alphanumeric
    (so merged English fragments don't run together)."""
    out = ""
    for p in parts:
        p = (p or "").strip()
        if not p:
            continue
        if out and (
            (out[-1].isascii() and out[-1].isalnum())
            or (p[0].isascii() and p[0].isalnum())
        ):
            out += " "
        out += p
    return out


def _prune_caption_rows(rows: "list[dict]", now: float,
                        max_secs: float, max_rows: int,
                        slack_secs: float = 60.0,
                        slack_rows: int = 200) -> int:
    """Drop caption rows that fell out of the retention window, in place.

    Retention is primarily by TIME: a row cap can't promise "the last 3
    hours" because the covered span depends on speech cadence (a fast
    meeting finalizes 40 lines/min, a slow one 15). `max_rows` stays as a
    memory backstop for pathological cadence. Rows are chronological, so
    both passes just trim from the front. Returns the number dropped.

    Eviction is BATCHED via the slack allowances, and that is not a
    micro-optimization: dropping one row per append shifts every paragraph
    in the pane, so the first display group changes and
    `_CaptionDocRenderer` can no longer patch a tail — the whole document
    gets re-laid-out on every single line once the window is full. Waiting
    until the overflow exceeds the slack turns that into one rebuild per
    minute (or per 200 rows) instead of one per line. The window is
    therefore a *minimum*: up to `slack` extra history may be retained.
    """
    before = len(rows)
    if max_secs > 0 and rows:
        if rows[0].get("t", 0.0) < now - max_secs - slack_secs:
            cutoff = now - max_secs
            keep = 0
            while keep < len(rows) and rows[keep].get("t", 0.0) < cutoff:
                keep += 1
            if keep:
                del rows[:keep]
    if max_rows > 0 and len(rows) > max_rows + slack_rows:
        del rows[:-max_rows]
    return before - len(rows)


def _group_caption_rows(rows: "list[dict]", gap_secs: float = 30.0,
                        max_chars: int = 800) -> "list[list[dict]]":
    """Display-layer paragraph merging (data layer untouched).

    **A speaker change is the primary paragraph break** — the same shape as
    Google Meet's live captions, where one person's speech flows and wraps as
    a single block and only a new speaker starts a new one. Merging across a
    speaker change is the one thing that must never happen: it would attribute
    one side's words to the other.

    `gap_secs` and `max_chars` are SAFETY VALVES, not the main rule, which is
    why their defaults are loose. Measured on two real sessions (1121 and 264
    finalized lines), the share of adjacent lines that merge at each value:

        2.5 s (the old default)   35 % / 55 %   ← visibly choppy
        15 s                      80 % / 90 %
        30 s                     100 % / 98 %

    The old 2.5 s broke a continuous speaker into fragments more than half the
    time. 30 s only fires on a genuine long pause. `max_chars` bounds the worst
    case — a 20-minute monologue would otherwise become one unbounded
    paragraph, which both hurts readability and makes every append re-render an
    ever-growing block (the renderer patches per group).
    gap_secs <= 0 disables merging (one row per group)."""
    groups: "list[list[dict]]" = []
    for row in rows:
        if groups and gap_secs > 0:
            last = groups[-1]
            close = (row.get("t", 0.0) - last[-1].get("t", 0.0)) <= gap_secs
            small = sum(len(r.get("src", "")) for r in last) < max_chars
            same_speaker = (
                (row.get("speaker"), row.get("side"), row.get("role"))
                == (last[-1].get("speaker"), last[-1].get("side"),
                    last[-1].get("role")))
            if close and small and same_speaker:
                last.append(row)
                continue
        groups.append([row])
    return groups


_REVIEW_SEP = "|||"


def _format_caption_review_lines(batch: "list[dict]") -> str:
    """Render a review batch as `N ||| 原文 ||| 当前译文` lines."""
    out = []
    for i, row in enumerate(batch, start=1):
        src = (row.get("text") or "").replace("\n", " ").strip()
        dst = (row.get("dst") or "").replace("\n", " ").strip()
        out.append(f"{i} {_REVIEW_SEP} {src} {_REVIEW_SEP} {dst or '（未翻译）'}")
    return "\n".join(out)


def _format_caption_review_context(rows: "list[dict]", limit: int) -> str:
    """Render already-reviewed lines as read-only context for the next batch.

    Deliberately NOT in the numbered `N ||| … ||| …` shape the batch uses:
    numbering in the reply is positional into `batch`, so a model that echoed
    a context line in that format would land its text on an unrelated
    segment. An unnumbered bullet gives it no template to copy.
    """
    if limit <= 0 or not rows:
        return "（无，本批是本场第一批）"
    out = []
    for row in rows[-limit:]:
        src = (row.get("text") or "").replace("\n", " ").strip()
        dst = (row.get("dst") or "").replace("\n", " ").strip()
        if not src:
            continue
        out.append(f"- {src}" + (f"（{dst}）" if dst else ""))
    return "\n".join(out) or "（无，本批是本场第一批）"


def _review_log_text(s: str, limit: int = 500) -> str:
    """One-line, delimited rendering of caption text for the audit log.

    Newlines and runs of whitespace collapse so a change is exactly one log
    line (greppable), and the 「」 brackets keep the field boundaries readable
    even when the text itself contains arrows or colons.
    """
    flat = re.sub(r"\s+", " ", (s or "").strip())
    if len(flat) > limit:
        flat = flat[:limit] + f"…(+{len(flat) - limit})"
    return f"「{flat}」"


def _parse_caption_review(reply: str, batch: "list[dict]") -> "dict[int, tuple]":
    """Parse the caption_review reply into {segment_id: (text, dst)}.

    Defensive in the same spirit as `_parse_fix_mt`, because this pass
    rewrites lines the user has already read: an entry is dropped (leaving
    the line untouched) when its index is unknown, when either field is
    empty, or when the "correction" is not a minimal edit — length outside
    0.5x–2.0x of the original OR SequenceMatcher similarity < 0.45. A batch
    reply that omits entries simply leaves those lines alone, so a truncated
    or chatty answer degrades to "no change" rather than to lost captions.
    """
    import difflib
    out: "dict[int, tuple]" = {}
    if not reply:
        return out
    for raw in reply.splitlines():
        line = raw.strip()
        if not line or _REVIEW_SEP not in line:
            continue
        parts = [p.strip() for p in line.split(_REVIEW_SEP)]
        if len(parts) < 3:
            continue
        idx_txt = re.sub(r"[^\d]", "", parts[0])
        if not idx_txt:
            continue
        pos = int(idx_txt) - 1
        if not (0 <= pos < len(batch)):
            continue
        fixed, dst = parts[1], parts[2]
        row = batch[pos]
        original = (row.get("text") or "").strip()
        sid = row.get("id")
        if sid is None or not fixed or not dst:
            continue
        ratio = len(fixed) / max(len(original), 1)
        if (
            not (0.5 <= ratio <= 2.0)
            or difflib.SequenceMatcher(None, original, fixed).ratio() < 0.45
        ):
            # Rewrite, hallucination or dropped clause — keep the original
            # source but still take the translation, which is judged
            # separately (it legitimately looks nothing like the source).
            fixed = original
        out[sid] = (fixed, dst)
    return out


class _SpeakerClusterer:
    """Online cosine clustering of speaker embeddings.

    Live captions can't run offline diarization (which needs the whole
    recording to cluster globally), but each finalized segment already has
    its audio, and a 192-dim cam++ voice print costs ~60 ms. So speakers are
    identified incrementally: compare the segment's embedding against the
    centroids seen so far, join the nearest one above `threshold`, otherwise
    start a new speaker. Centroids are running means, so a speaker's print
    sharpens as they talk more.

    Channel role (mic vs system audio) can't do this job: everyone on the
    call arrives mixed into one system-audio stream. Role still decides which
    cluster is "me" — that's what the microphone channel authoritatively
    knows — via `role_votes`.
    """

    def __init__(self, threshold: float = 0.6, max_speakers: int = 8,
                 min_segments: int = 2):
        self.threshold = float(threshold)
        self.max_speakers = max(1, int(max_speakers))
        # Segments a cluster must accumulate before it is shown as a person.
        # One segment is not evidence of a speaker: on a real 34-minute
        # meeting, 4 of 8 clusters held exactly one segment each — a cough, a
        # keyboard tap, a one-word interjection — and they consumed
        # max_speakers, so genuinely new voices later got folded into
        # existing ones. `_caption_is_noise` catches the junk that decodes to
        # a stray letter or particle; this catches the rest.
        self.min_segments = max(1, int(min_segments))
        self._centroids: "list[np.ndarray]" = []
        self._counts: "list[int]" = []
        self.role_votes: "list[dict]" = []
        # Display numbers are handed out in QUALIFICATION order, not discovery
        # order: numbering by discovery would leave gaps (说话人1, then 说话人3
        # because cluster 1 never earned a number) which reads as a bug.
        self._numbers: "dict[int, int]" = {}
        self._next_number = 1

    @staticmethod
    def _unit(vec: "np.ndarray") -> "np.ndarray":
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    def assign(self, embedding: "np.ndarray", role: "str | None" = None) -> int:
        """Cluster index for this embedding, creating a speaker if needed."""
        emb = self._unit(embedding)
        if emb.size == 0:
            return -1
        idx, created = -1, False
        if self._centroids:
            sims = [float(np.dot(c, emb)) for c in self._centroids]
            best = int(np.argmax(sims))
            if sims[best] >= self.threshold:
                idx = best
            elif len(self._centroids) >= self.max_speakers:
                # Cap reached: fold into the nearest speaker rather than
                # inventing 说话人9 for every new voice in a noisy room.
                idx = best
        if idx < 0:
            self._centroids.append(emb)
            self._counts.append(1)
            self.role_votes.append({})
            idx, created = len(self._centroids) - 1, True
        if not created:
            n = self._counts[idx]
            self._centroids[idx] = self._unit(
                (self._centroids[idx] * n + emb) / (n + 1))
            self._counts[idx] = n + 1
        if role:
            votes = self.role_votes[idx]
            votes[role] = votes.get(role, 0) + 1
        return idx

    def majority_side(self, idx: int) -> "str | None":
        """Which channel this speaker mostly arrives on ("mic" / "system").

        A SIDE, never an identity: a single microphone can carry several
        people (everyone in one meeting room), so "came in on the mic" does
        not mean "is the person running the app". Identity comes from the
        voice print alone; this only decides which colour the tag gets.
        """
        if not (0 <= idx < len(self.role_votes)):
            return None
        votes = self.role_votes[idx]
        if not votes:
            return None
        return max(votes.items(), key=lambda kv: kv[1])[0]

    def display_number(self, idx: int) -> "int | None":
        """1-based speaker number, or None while the cluster is unproven.

        Numbering is global across BOTH channels on purpose. Reserving 我 for
        the mic side broke as soon as two people shared one microphone: they
        both scored a mic majority and both got labelled 我.

        None means "not enough evidence yet" — the caller should hold the
        segment rather than tag it. A cluster earns its number on reaching
        `min_segments`, and keeps it for the rest of the session.
        """
        if not (0 <= idx < len(self._counts)):
            return None
        got = self._numbers.get(idx)
        if got is not None:
            return got
        if self._counts[idx] < self.min_segments:
            return None
        self._numbers[idx] = self._next_number
        self._next_number += 1
        return self._numbers[idx]

    def numbered_count(self) -> int:
        """How many speakers have actually earned a number."""
        return len(self._numbers)

    def segment_count(self, idx: int) -> int:
        """Segments assigned to this cluster so far."""
        return self._counts[idx] if 0 <= idx < len(self._counts) else 0


class _CaptionSpeakerId:
    """cam++ voice-print embeddings for live-caption speaker identification.

    `iic/speech_campplus_sv_zh-cn_16k-common` (~27 MB, auto-downloaded by
    modelscope on first use) returns a 192-dim embedding in ~60 ms per
    segment on M2 — cheap enough to run on every finalized line. It is a
    zh-CN trained model, but a voice print captures timbre rather than
    language, so it still separates speakers in English meetings.
    """

    def __init__(self, model_id: str = "cam++"):
        try:
            from funasr import AutoModel
        except ImportError as e:
            raise RuntimeError(
                "说话人识别需要 funasr：python3 -m pip install funasr modelscope torch"
            ) from e
        with _QuietCapture("CAPTION"):
            self._model = AutoModel(model=model_id, disable_update=True)
        _log("CAPTION", f"speaker id ready: {model_id}")

    def embed(self, audio: "np.ndarray") -> "np.ndarray | None":
        with _QuietCapture("CAPTION"):
            res = self._model.generate(input=audio)
        if not res:
            return None
        emb = res[0].get("spk_embedding") if isinstance(res[0], dict) else None
        if emb is None:
            return None
        arr = emb.detach().cpu().numpy() if hasattr(emb, "detach") else np.asarray(emb)
        return np.asarray(arr, dtype=np.float32).reshape(-1)


def _caption_groups_html(groups: "list[tuple[str, str, str | None]]",
                         partial: str = "", partial_dst: str = "") -> "list[str]":
    """HTML for the caption pane: one entry per `(tag_html, src, dst)` group,
    each exactly two paragraphs (the unit `_CaptionDocRenderer` patches).

    The in-flight line is appended INLINE to the last group — gray italic
    after its source text, its translation after the translation line — so
    speech reads as one continuous flow rather than a separate box under the
    pane. It used to be its own widget because every partial (~2×/s) re-laid
    out the whole document; with the renderer patching only from the first
    changed group, a partial now costs one tail patch (measured 0.4 ms on a
    12 000-group document). Attribution is provisional: the speaker is only
    known at finalize, so the text sits on the last paragraph until then and
    moves under its own tag if the speaker changed.
    """
    def _tail(done: str, live: str, colour: str) -> str:
        # Spacing is decided on the RAW text (`_join_caption_texts` rules),
        # never on the markup: 「。」 + "Asking" needs a space, while the
        # character before the "<span" would say otherwise.
        done, live = (done or "").strip(), (live or "").strip()
        sep = _join_caption_texts([done, live])[len(done):-len(live)] \
            if done else ""
        return (f'{html.escape(done)}{sep}'
                f'<span style="color:{colour}; font-style:italic;">'
                f'{html.escape(live)}</span>')

    groups = list(groups)
    if partial and not groups:
        groups.append(("", "", ""))
    out = []
    last = len(groups) - 1
    for i, (tag, src, dst) in enumerate(groups):
        src_html = html.escape(src)
        dst_html = html.escape(dst or "")
        if i == last and partial:
            src_html = _tail(src, partial, "#8a8a8a")
            if partial_dst:
                dst_html = _tail(dst or "", partial_dst, "#7fa8d9")
        if dst is None and not dst_html:
            # Nothing to translate (off, or already the target language).
            # The paragraph must still exist — the renderer counts two blocks
            # per group — so it is a 1 px zero-width space: Qt drops an EMPTY
            # <p> from the block list (measured), which would break that count.
            dst_para = '<p style="margin:0; font-size:1px;">&#8203;</p>'
        else:
            dst_para = (f'<p style="margin:1px 0 0 0; color:#0066d6;">'
                        f'{dst_html or "…"}</p>')
        out.append(
            f'<p style="margin:6px 0 0 0; color:#1f1f1f;">'
            f'{tag}{src_html}</p>{dst_para}'
        )
    return out


class _CaptionDocRenderer:
    """Incremental HTML renderer for the caption pane.

    `setHtml` re-lays-out the WHOLE document and is linear in its size
    (measured offscreen: 6.9 ms at 500 rows → 140 ms at 12 000), so with a
    3-hour scroll-back buffer a full rebuild per caption event cannot keep
    up. In steady state only the tail changes — a new paragraph is appended,
    or the last one gets its translation — so this keeps the HTML of every
    committed group and replaces just the tail from the first divergence.

    Bookkeeping is by BLOCK NUMBER rather than character position: each group
    renders to exactly `_BLOCKS_PER_GROUP` paragraphs, so group *i* starts at
    block *i × 2* and the invariant `blockCount == 2 × len(committed)` is
    checkable before every incremental edit. Any violation (or a divergence
    at index 0) falls back to a full `setHtml`, so a bookkeeping bug can
    only cost performance, never a corrupted pane.
    """

    _BLOCKS_PER_GROUP = 2   # source paragraph + translation paragraph

    def __init__(self, view):
        self._view = view
        self._committed: "list[str]" = []

    def reset(self) -> None:
        """Forget the document (call when the pane is cleared)."""
        self._committed = []

    @staticmethod
    def _first_divergence(old: "list[str]", new: "list[str]") -> int:
        for i in range(min(len(old), len(new))):
            if old[i] != new[i]:
                return i
        return min(len(old), len(new))

    def render(self, groups_html: "list[str]", placeholder_html: str = "") -> str:
        """Sync the view to `groups_html`. Returns the path taken, for tests
        and logging: "unchanged" / "tail" / "full"."""
        from PyQt6.QtGui import QTextCursor

        view = self._view
        doc = view.document()
        sb = view.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 8
        prev = sb.value()

        if not groups_html:
            if not self._committed and doc.toPlainText().strip():
                return "unchanged"    # placeholder already on screen
            self._set_full(placeholder_html)
            self._committed = []
            return "full"

        k = self._first_divergence(self._committed, groups_html)
        if k == len(self._committed) == len(groups_html):
            return "unchanged"

        # Rewrite from the LAST COMMITTED group even on a pure append. Block
        # 2k does not exist yet when appending (it is one past the end), and
        # inserting at the document end instead merges the new paragraph into
        # the previous block — Qt's insertHtml is inline when the cursor sits
        # in a non-empty block. Backing up one group keeps a single code path
        # whose target block always exists, at the cost of re-laying-out one
        # extra paragraph pair.
        k_eff = min(k, len(self._committed) - 1) if self._committed else -1
        expected_blocks = self._BLOCKS_PER_GROUP * len(self._committed)
        # k_eff must leave at least one untouched leading group, otherwise the
        # "patch" would rewrite the whole document anyway — setHtml is simpler
        # and at least as fast for that, and reporting it as "full" keeps the
        # diagnostic honest (a stream of them means the incremental path is
        # not actually engaging).
        block = (
            doc.findBlockByNumber(self._BLOCKS_PER_GROUP * k_eff)
            if k_eff >= 1 and doc.blockCount() == expected_blocks
            else None
        )
        if block is None or not block.isValid():
            self._set_full("".join(groups_html))
            self._committed = list(groups_html)
            self._restore_scroll(at_bottom, prev)
            return "full"

        was_append = k == len(self._committed)
        view.setUpdatesEnabled(False)
        try:
            cursor = QTextCursor(doc)
            cursor.setPosition(block.position())
            cursor.movePosition(QTextCursor.MoveOperation.End,
                                QTextCursor.MoveMode.KeepAnchor)
            cursor.removeSelectedText()
            cursor.insertHtml("".join(groups_html[k_eff:]))
            self._committed = list(groups_html)
        finally:
            view.setUpdatesEnabled(True)
        self._restore_scroll(at_bottom, prev)
        return "append" if was_append else "tail"

    def _set_full(self, doc_html: str) -> None:
        view = self._view
        view.setUpdatesEnabled(False)
        try:
            view.setHtml(doc_html)
        finally:
            view.setUpdatesEnabled(True)

    def _restore_scroll(self, at_bottom: bool, prev: int) -> None:
        # Follow the tail only when the user was already pinned at the
        # bottom; otherwise keep their place so scrolling back through a
        # 3-hour session isn't yanked away on every new line.
        sb = self._view.verticalScrollBar()
        sb.setValue(sb.maximum() if at_bottom else min(prev, sb.maximum()))


# Set by a running LiveCaptionEngine so a multi-hundred-MB first-use download
# shows progress in the caption panel instead of a bare 「加载中」. Called as
# hook(file_name, done_mb, total_mb) every 10 % from the downloading thread.
_model_download_hook = None


def _caption_download(url: str, dest: Path) -> None:
    """Stream a URL to disk with certifi's CA bundle.

    Plain urllib uses the interpreter's default SSL context, which on
    python.org macOS builds has no CA certificates wired in ("Install
    Certificates.command" never run) → CERTIFICATE_VERIFY_FAILED. certifi
    ships with transformers/modelscope, so prefer its bundle and keep the
    default context only as fallback. Never disables verification.
    """
    import ssl
    import urllib.request
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": "meetingscribe"})
    with urllib.request.urlopen(req, context=ctx, timeout=60) as resp, \
            open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        next_pct = 0
        while True:
            block = resp.read(256 * 1024)
            if not block:
                break
            f.write(block)
            done += len(block)
            if total and done * 100 // total >= next_pct:
                _log("CAPTION", f"model download {done * 100 // total}% "
                                f"({done // (1024 * 1024)} MB)")
                next_pct += 10
                hook = _model_download_hook
                if hook is not None:
                    try:
                        hook(dest.name.removesuffix(".part"),
                             done // (1024 * 1024), total // (1024 * 1024))
                    except Exception as e:   # UI observer; never breaks a download
                        _log("CAPTION", f"download hook: {type(e).__name__}: {e}")


def _ensure_sherpa_model(url: str = _SHERPA_ZIPFORMER_URL) -> Path:
    """Download + extract a sherpa streaming model once; returns model dir."""
    models_dir = CONFIG_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    name = url.rsplit("/", 1)[-1]
    target = models_dir / name.replace(".tar.bz2", "")
    if (target / "tokens.txt").exists():
        return target
    import tarfile
    tmp = models_dir / (name + ".part")
    _log("CAPTION", f"downloading fast-mode ASR model ({url})")
    _caption_download(url, tmp)
    try:
        with tarfile.open(tmp, "r:bz2") as tf:
            try:
                tf.extractall(models_dir, filter="data")
            except TypeError:  # Python < 3.12: validate members manually
                base = models_dir.resolve()
                for m in tf.getmembers():
                    dest = (models_dir / m.name).resolve()
                    if not str(dest).startswith(str(base) + os.sep):
                        raise RuntimeError(f"unsafe path in model archive: {m.name}")
                tf.extractall(models_dir)
    finally:
        tmp.unlink(missing_ok=True)
    if not (target / "tokens.txt").exists():
        raise RuntimeError(f"model archive extracted but {target} is incomplete")
    _log("CAPTION", f"fast-mode ASR model ready at {target}")
    return target


def _ensure_qwen_gguf(repo: str, filename: str, label: str = "qwen") -> Path:
    """Download the caption-MT Qwen GGUF once into CONFIG_DIR/models.

    Uses the HF `resolve` URL through `_caption_download` (certifi CA
    bundle, progress logging) instead of huggingface_hub so the download
    path is identical to the sherpa model's. Honours HF_ENDPOINT for
    mirror setups.
    """
    models_dir = CONFIG_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / filename
    if target.exists():
        return target
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/{repo}/resolve/main/{filename}"
    tmp = models_dir / (filename + ".part")
    _log("CAPTION", f"downloading {label} MT model ({url})")
    try:
        _caption_download(url, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    _log("CAPTION", f"{label} MT model ready at {target}")
    return target


# ── First-use model downloads ────────────────────────────────────────────────
#
# No model ships with the app (see "Packaging" in CLAUDE.md): each one
# downloads the first time the feature that needs it runs. Without a heads-up
# that looks like a hang — transcription sits at 5 % while ~2 GB arrives,
# captions sit on 「加载中」. These helpers say up front WHAT will download and
# roughly HOW BIG, from a cheap on-disk check; they never download anything.
# Sizes are the measured on-disk footprint, rounded.

# FunASR short name → (ModelScope id, display name, MB). Mirrors funasr's own
# download/name_maps_from_hub.py for the names this tool configures.
_FUNASR_MODEL_INFO = {
    "paraformer-zh": ("iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-"
                      "common-vocab8404-pytorch", "paraformer-large", 950),
    "fsmn-vad": ("iic/speech_fsmn_vad_zh-cn-16k-common-pytorch", "FSMN-VAD", 4),
    "ct-punc": ("iic/punc_ct-transformer_cn-en-common-vocab471067-large",
                "CT-Punc", 1100),
    "cam++": ("iic/speech_campplus_sv_zh-cn_16k-common", "cam++", 28),
}
# Streaming caption models, keyed by archive stem → (display name, MB).
_SHERPA_MODEL_INFO = {
    "sherpa-onnx-streaming-paraformer-bilingual-zh-en":
        ("Streaming Paraformer zh-en", 230),
    "sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30":
        ("Zipformer zh 2025", 160),
    "sherpa-onnx-streaming-zipformer-zh-xlarge-int8-2025-06-30":
        ("Zipformer zh xlarge 2025", 740),
    "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20":
        ("Zipformer zh-en 2023", 530),
    **{f"sherpa-onnx-nemotron-speech-streaming-en-0.6b-{ms}ms-int8-2026-04-25":
       ("Nemotron Speech EN 0.6B", 630) for ms in (80, 160, 560, 1120)},
}
_GGUF_MODEL_INFO = {
    "HY-MT1.5-1.8B-Q4_K_M.gguf": ("HY-MT 1.5 1.8B", 1100),
    "qwen2.5-1.5b-instruct-q4_k_m.gguf": ("Qwen2.5 1.5B", 1000),
}
_HF_MODEL_INFO = {
    "Helsinki-NLP/opus-mt-zh-en": ("opus-mt zh→en", 300),
    "Helsinki-NLP/opus-mt-en-zh": ("opus-mt en→zh", 300),
    "facebook/nllb-200-distilled-600M": ("NLLB-200 600M", 2400),
}
_MODEL_WEIGHT_SUFFIXES = (".pt", ".bin", ".onnx", ".safetensors")


def _dir_has_weights(d: Path) -> bool:
    """A model dir counts as downloaded once a weight file sits in it — an
    interrupted download leaves the config files without the weights."""
    try:
        return d.is_dir() and any(
            p.suffix in _MODEL_WEIGHT_SUFFIXES and p.is_file()
            for p in d.iterdir())
    except OSError:
        return False


def _funasr_model_missing(name: str) -> "tuple[str, int] | None":
    """(display name, MB) when the FunASR model `name` still has to be
    downloaded, else None. A local directory, or a name this table does not
    know and that is not a hub id, is assumed present — better no notice
    than a wrong one."""
    name = (name or "").strip()
    if not name or Path(name).expanduser().is_dir():
        return None
    mid, label, mb = _FUNASR_MODEL_INFO.get(
        name, (name, name.rsplit("/", 1)[-1], 0))
    if "/" not in mid:
        return None
    env = os.environ.get("MODELSCOPE_CACHE")
    root = Path(env).expanduser() if env else Path.home() / ".cache" / "modelscope"
    if any(_dir_has_weights(d) for d in (root / "hub" / "models" / mid,
                                         root / "hub" / mid)):
        return None
    return label, mb


def _hf_model_missing(repo: str) -> "tuple[str, int] | None":
    hub = os.environ.get("HF_HUB_CACHE") or str(
        Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
        / "hub")
    snaps = Path(hub).expanduser() / ("models--" + repo.replace("/", "--")) / "snapshots"
    try:
        cached = any(_dir_has_weights(s) for s in snaps.iterdir())
    except OSError:          # no snapshots dir yet = not downloaded
        cached = False
    if cached:
        return None
    return _HF_MODEL_INFO.get(repo, (repo.rsplit("/", 1)[-1], 0))


def _gguf_model_missing(sub: dict, default_file: str) -> "tuple[str, int] | None":
    if (sub.get("model_path") or "").strip():
        return None   # explicit file: never downloaded, so nothing to announce
    fname = sub.get("model_file") or default_file
    if (CONFIG_DIR / "models" / fname).exists():
        return None
    return _GGUF_MODEL_INFO.get(fname, (fname, 0))


def _dedupe_models(items) -> "list[tuple[str, int]]":
    out, seen = [], set()
    for it in items:
        if it and it[0] not in seen:
            seen.add(it[0])
            out.append(it)
    return out


def _models_missing_for_transcription(cfg: dict) -> "list[tuple[str, int]]":
    """Models the offline transcription step would download right now."""
    if (cfg.get("transcribe_provider") or "funasr") != "funasr":
        return []
    f = _deep_merge(DEFAULT_CONFIG["stt"], cfg.get("stt", {})).get("funasr", {})
    return _dedupe_models(_funasr_model_missing(n) for n in (
        f.get("model", "paraformer-zh"), f.get("vad_model", "fsmn-vad"),
        f.get("punc_model", "ct-punc"), f.get("spk_model", "")))


def _models_missing_for_captions(cfg: dict, lc_cfg: dict) -> "list[tuple[str, int]]":
    """Models a caption session with `lc_cfg` would download: the streaming
    recognizer, the translator (only when this session translates), the
    refine stack (Chinese only) and the voice-print model."""
    items = []
    if not (lc_cfg.get("asr_model_dir") or "").strip():
        stem = _caption_asr_model_url(lc_cfg).rsplit("/", 1)[-1].removesuffix(".tar.bz2")
        if not (CONFIG_DIR / "models" / stem / "tokens.txt").exists():
            items.append(_SHERPA_MODEL_INFO.get(stem, (stem, 0)))
    if _caption_mt_active(lc_cfg):
        provider = (lc_cfg.get("mt_provider") or "default").strip().lower()
        if provider == "qwen":
            items.append(_gguf_model_missing(lc_cfg.get("qwen") or {},
                                             "qwen2.5-1.5b-instruct-q4_k_m.gguf"))
        elif provider in ("hymt", "hy-mt"):
            items.append(_gguf_model_missing(lc_cfg.get("hymt") or {},
                                             "HY-MT1.5-1.8B-Q4_K_M.gguf"))
        elif provider == "nllb":
            items.append(_hf_model_missing((lc_cfg.get("nllb") or {}).get(
                "mt_model", "facebook/nllb-200-distilled-600M")))
        else:
            items.append(_hf_model_missing(
                lc_cfg.get("mt_zh_en", "Helsinki-NLP/opus-mt-zh-en")))
            items.append(_hf_model_missing(
                lc_cfg.get("mt_en_zh", "Helsinki-NLP/opus-mt-en-zh")))
    if lc_cfg.get("refine", True) and _caption_language(lc_cfg) == "zh":
        f = _deep_merge(DEFAULT_CONFIG["stt"], cfg.get("stt", {})).get("funasr", {})
        items += [_funasr_model_missing(n) for n in (
            f.get("model", "paraformer-zh"), f.get("vad_model", "fsmn-vad"),
            f.get("punc_model", "ct-punc"))]
    sid = lc_cfg.get("speaker_id") or {}
    if sid.get("enabled", True):
        items.append(_funasr_model_missing((sid.get("model") or "cam++").strip()))
    return _dedupe_models(items)


def _fmt_model_mb(mb: int) -> str:
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{mb} MB"


def _model_download_notice(missing: "list", purpose: str, lang: str = "zh") -> str:
    """One sentence naming the models about to download and their total size.
    `purpose` is "transcribe" or "captions". Empty when nothing is missing."""
    if not missing:
        return ""
    total = sum(int(mb) for _, mb in missing)
    if lang == "en":
        items = ", ".join(f"{n} (~{_fmt_model_mb(mb)})" if mb else n
                          for n, mb in missing)
        what = ("First transcription" if purpose == "transcribe"
                else "First use of live captions")
        return (f"{what} downloads models first, about {_fmt_model_mb(total)} "
                f"in total: {items}. This happens once — stay online; it can "
                f"take a few minutes.")
    items = "、".join(f"{n}（约 {_fmt_model_mb(mb)}）" if mb else n
                     for n, mb in missing)
    what = "首次转写" if purpose == "transcribe" else "首次使用实时字幕"
    return (f"{what}需要先下载模型，共约 {_fmt_model_mb(total)}：{items}。"
            f"只需下载一次，期间请保持联网，可能要等几分钟。")


# ── Environment check (运行环境) ─────────────────────────────────────────────
#
# The app bundles every Python dependency, but four things live outside it
# and cannot ship with it: the BlackHole driver (admin install), the
# Multi-Output Device (a user-made aggregate in Audio MIDI Setup), the
# claude / codex CLIs (each user logs in with their own account) and,
# optionally, ffmpeg. Missing any of them used to surface only as a line in
# the run log — or as silence in the recording. `_environment_check` reports
# each one so the GUI can say what is missing and how to fix it.

# Fixed, well-known install commands shown to the user (copied, never run).
_ENV_INSTALL_CMDS = {
    "blackhole": "brew install --cask blackhole-2ch",
    "ffmpeg": "brew install ffmpeg",
    "claude": "npm install -g @anthropic-ai/claude-code",
    "codex": "npm install -g @openai/codex",
}
# What to run once after installing, to log in.
_ENV_LOGIN_CMDS = {"claude": "claude", "codex": "codex login"}


@dataclass
class EnvItem:
    """One row of the environment check. `detail` is a device or provider
    name for display — never a key or token."""
    key: str           # "blackhole" | "multi_output" | "llm" | "ffmpeg"
    state: str         # "ok" | "missing" | "no_physical"
    required: bool
    detail: str = ""
    missing_cmds: "list[str]" = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.state == "ok"


def _llm_provider_available(name: str, cfg: dict) -> "tuple[bool, str]":
    """(usable, command-or-type) for one provider, without calling it.
    A CLI provider is usable when its command is on PATH; an API provider
    when its api_key is set. Login state is NOT knowable here — that is what
    `_llm_probe` is for."""
    import shutil
    pcfg = _llm_provider_config(name, cfg)
    if pcfg is None:
        return False, ""
    ptype = pcfg.get("type", name)
    if ptype == "claude-cli":
        return bool(shutil.which("claude")), "claude"
    if ptype == "codex-cli":
        return bool(shutil.which("codex")), "codex"
    if ptype in ("openai", "gemini"):
        return bool(str(pcfg.get("api_key") or "").strip()), ptype
    return False, str(ptype)


def _llm_check_chain(cfg: dict) -> "list[str]":
    """Every provider the polish + notes steps may try, in order."""
    names: "list[str]" = []
    for key in ("polish_provider", "meeting_notes_provider"):
        primary = cfg.get(key) or DEFAULT_CONFIG.get(key) or "codex_proxy"
        for n in _llm_provider_chain(primary, cfg):
            n = _LLM_PROVIDER_ALIASES.get(n, n)
            if n not in names:
                names.append(n)
    return names


def _environment_check(cfg: dict, plan: "AudioPlan | None" = None) -> "list[EnvItem]":
    """Check the dependencies that live outside the app. Cheap (PATH lookups
    and a cached device resolve), safe while recording — `query_fresh=False`
    never re-initialises PortAudio under open streams."""
    import shutil
    items: "list[EnvItem]" = []
    if sys.platform == "darwin":
        if plan is None:
            try:
                plan = resolve_audio_devices(query_fresh=False)
            except Exception as e:
                _log("WARN", f"env check: device resolve failed: {type(e).__name__}: {e}")
                plan = AudioPlan()
        items.append(EnvItem("blackhole",
                             "ok" if plan.sys_source_name else "missing", True,
                             plan.sys_source_name or ""))
        mo = plan.multi_output_name
        if not mo:
            mo_state = "missing"
        elif not _get_multi_output_physical_subs(mo):
            mo_state = "no_physical"   # recording works, the user hears nothing
        else:
            mo_state = "ok"
        items.append(EnvItem("multi_output", mo_state, True, mo or ""))
    avail = [(n,) + _llm_provider_available(n, cfg) for n in _llm_check_chain(cfg)]
    usable = [n for n, ok, _ in avail if ok]
    missing_cmds = sorted({c for _, ok, c in avail
                           if not ok and c in ("claude", "codex")})
    detail = ", ".join(usable) if usable else (
        ", ".join(missing_cmds) or ", ".join(n for n, _, _ in avail))
    items.append(EnvItem("llm", "ok" if usable else "missing", True,
                         detail, missing_cmds))
    items.append(EnvItem("ffmpeg", "ok" if shutil.which("ffmpeg") else "missing",
                         False))
    _log("CONFIG", "env check: " + ", ".join(
        f"{i.key}={i.state}" for i in items))
    return items


# ── Install guide (安装说明) ──────────────────────────────────────────────────
#
# packaging/install-guide.html, generated by docs/build_install_guide.py. The
# same file ships in the DMG (as 安装说明.html) and inside the app bundle, and
# the GUI opens it at a section. Anchors are a fixed set so nothing user- or
# config-supplied ever reaches the URL.
_GUIDE_ANCHORS = {
    "blackhole": "blackhole",
    "multi_output": "multi-output",
    "llm": "ai-cli",
    "ffmpeg": "ffmpeg",
    "install": "install",
    "faq": "faq",
}


def _install_guide_path(lang: str = "zh") -> "Path | None":
    """The guide in the UI's language (install-guide.en.html for English),
    falling back to the other language rather than to nothing."""
    names = (["install-guide.en.html", "install-guide.html"] if lang == "en"
             else ["install-guide.html", "install-guide.en.html"])
    for name in names:
        for base in (_BUNDLE_DIR, _BUNDLE_DIR / "packaging"):
            if (base / name).is_file():
                return base / name
    return None


def _install_guide_url(section: str = "", lang: str = "zh") -> "str | None":
    """file:// URL to open — via a tiny redirect page when a section is
    wanted, because macOS LaunchServices drops the #fragment of a file URL
    handed to the default browser, which would land every link at the top."""
    guide = _install_guide_path(lang)
    if guide is None:
        return None
    anchor = _GUIDE_ANCHORS.get(section, "")
    if not anchor:
        return guide.as_uri()
    import tempfile
    target = f"{guide.as_uri()}#{anchor}"
    redirect = Path(tempfile.gettempdir()) / f"meetingscribe-guide-{lang}-{anchor}.html"
    redirect.write_text(
        '<!doctype html><meta charset="utf-8">'
        f'<meta http-equiv="refresh" content="0; url={target}">'
        f'<script>location.replace({json.dumps(target)});</script>',
        encoding="utf-8")
    return redirect.as_uri()


def _llm_probe(cfg: dict, timeout: int = 90) -> "tuple[bool, str]":
    """Send a trivial prompt to the first usable provider — the only way to
    learn whether the user is actually LOGGED IN, since that state lives in
    the CLI's own store, which this tool never reads. Returns (ok, message);
    the message names the provider, and on failure carries the CLI's error."""
    tried = []
    for name in _llm_check_chain(cfg):
        ok, _ = _llm_provider_available(name, cfg)
        if not ok:
            continue
        pcfg = _llm_provider_config(name, cfg)
        try:
            reply = _llm_call_one("只回复 OK 两个字母，不要输出其他内容。",
                                  name, pcfg, cfg, "env-check", timeout)
        except _LLMCallFailed as e:
            tried.append(f"{name}: {e.message[:200]}")
            continue
        except (Exception, SystemExit) as e:
            tried.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")
            continue
        _log("CONFIG", f"env check: llm probe ok via {name} ({len(reply)} chars)")
        return True, name
    _log("CONFIG", f"env check: llm probe failed: {tried}")
    return False, "; ".join(tried)


def _pick_model_file(model_dir: Path, stem: str) -> str:
    """Prefer the int8-quantised onnx file when present (smaller + faster)."""
    for pattern in (f"{stem}*int8.onnx", f"{stem}*.onnx"):
        hits = sorted(p for p in model_dir.glob(pattern) if p.is_file())
        if hits:
            return str(hits[0])
    raise RuntimeError(f"no {stem}*.onnx found in {model_dir}")


class _SherpaCaptionASR:
    """Streaming caption ASR on sherpa-onnx: `zh_model` for `language: "zh"`
    (streaming paraformer by default, or a zipformer), Nemotron Speech
    Streaming EN for `language: "en"`. Transducers and the paraformer share
    the OnlineRecognizer stream API, so one class drives all of them."""

    def __init__(self, lc_cfg: dict, emit_partial, emit_final, hotword: str = "",
                 phrases: "list[str] | None" = None):
        self._emit_partial = emit_partial
        self._emit_final = emit_final
        try:
            import sherpa_onnx
        except ImportError as e:
            raise RuntimeError(
                "快速模式需要 sherpa-onnx：python3 -m pip install sherpa-onnx"
            ) from e
        model_dir = _caption_asr_model_dir(lc_cfg)
        self.model_name = model_dir.name
        _log("CAPTION", f"streaming ASR model: {model_dir.name}")
        ep = _caption_endpoint_rules(lc_cfg)
        terms = _hotword_term_list(hotword, phrases)
        # Kept for `_caption_fix_case`: the 2023 zipformer emits English in
        # ALL CAPS, and the configured spelling of a hotword must survive the
        # downcase. Phrases included — a multi-word term needs it too.
        self._hotwords = [t for t in terms if len(t) >= 2]
        if not list(model_dir.glob("joiner*.onnx")):
            # Streaming paraformer (encoder + decoder, no joiner): the Chinese
            # default.
            self._rec = sherpa_onnx.OnlineRecognizer.from_paraformer(
                tokens=str(model_dir / "tokens.txt"),
                encoder=_pick_model_file(model_dir, "encoder"),
                decoder=_pick_model_file(model_dir, "decoder"),
                num_threads=2,
                sample_rate=_CAPTION_SAMPLE_RATE,
                feature_dim=80,
                enable_endpoint_detection=True,
                **ep,
            )
            _log("CAPTION", "endpoint rules: " + " ".join(
                f"{k.split('_min_')[0]}={v}" for k, v in sorted(ep.items())))
            self._init_session_state()
            return
        kwargs = dict(
            tokens=str(model_dir / "tokens.txt"),
            encoder=_pick_model_file(model_dir, "encoder"),
            decoder=_pick_model_file(model_dir, "decoder"),
            joiner=_pick_model_file(model_dir, "joiner"),
            num_threads=2,
            sample_rate=_CAPTION_SAMPLE_RATE,
            feature_dim=80,
            enable_endpoint_detection=True,
            decoding_method="greedy_search",
            **ep,
        )
        _log("CAPTION", "endpoint rules: " + " ".join(
            f"{k.split('_min_')[0]}={v}" for k, v in sorted(ep.items())))
        # No contextual biasing: measured on the 2023 zipformer it made
        # recognition WORSE (CER 31 → 44 % on a real built-in-mic clip), and
        # the paraformer default cannot bias at all. Terminology is handled
        # by the refine pass, the MT glossary and the LLM review pass.
        self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(**kwargs)
        self._init_session_state()

    def _init_session_state(self):
        self._stream = self._rec.create_stream()
        self._seg_audio: list = []
        # `_raw_hyp` mirrors what the recognizer last returned (needed to
        # isolate each chunk's delta); `_clean_hyp` is our boundary-deduped
        # version, which is what gets displayed. They diverge on purpose —
        # the recognizer keeps its own append-only history either way.
        self._raw_hyp = ""
        self._clean_hyp = ""
        # Decode cost vs audio fed, per session: the number a model A/B is
        # decided on alongside quality (`captions` prints it as RTF).
        self.decode_secs = 0.0
        self.audio_secs = 0.0

    def reset_session(self, emit_partial, emit_final):
        """Rebind a cached instance to a new engine + fresh decoding stream."""
        self._emit_partial = emit_partial
        self._emit_final = emit_final
        self._stream = self._rec.create_stream()
        self._seg_audio: list = []
        self._raw_hyp = ""
        self._clean_hyp = ""
        self.decode_secs = 0.0
        self.audio_secs = 0.0

    def _take_seg_audio(self) -> "np.ndarray":
        audio = (
            np.concatenate(self._seg_audio)
            if self._seg_audio else np.zeros(0, dtype=np.float32)
        )
        self._seg_audio = []
        return audio

    def accept(self, samples: "np.ndarray"):
        if samples.size:
            self._stream.accept_waveform(_CAPTION_SAMPLE_RATE, samples)
            self._seg_audio.append(np.asarray(samples, dtype=np.float32))
            # Safety cap: sherpa's rule3 endpoint bounds utterances (~20 s),
            # but never let the refine buffer grow unboundedly regardless.
            excess = (
                sum(len(a) for a in self._seg_audio)
                - int(_CAPTION_RING_SECONDS * _CAPTION_SAMPLE_RATE)
            )
            while excess > 0 and len(self._seg_audio) > 1:
                excess -= len(self._seg_audio.pop(0))
            self.audio_secs += samples.size / _CAPTION_SAMPLE_RATE
        t0 = time.perf_counter()
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        self.decode_secs += time.perf_counter() - t0
        text = _caption_fix_case(self._advance_hypothesis(), self._hotwords)
        if self._rec.is_endpoint(self._stream):
            audio = self._take_seg_audio()
            if text:
                self._emit_final(text, audio)
            self._rec.reset(self._stream)
            self._raw_hyp = self._clean_hyp = ""
        elif text:
            self._emit_partial(text)

    def _advance_hypothesis(self) -> str:
        """Pull the recognizer's current hypothesis and fold in only what is
        genuinely new, dropping a chunk-boundary duplicate at the join."""
        raw = self._rec.get_result(self._stream).strip()
        if raw != self._raw_hyp:
            if raw.startswith(self._raw_hyp):
                self._clean_hyp = _append_hypothesis(
                    self._clean_hyp, raw[len(self._raw_hyp):])
            else:
                # The recognizer rewrote earlier text (a rescoring build, not
                # the append-only behaviour we measured) — trust it wholesale
                # rather than splicing two disagreeing histories.
                self._clean_hyp = raw
            self._raw_hyp = raw
        return self._clean_hyp

    def flush(self):
        text = _caption_fix_case(self._advance_hypothesis(), self._hotwords)
        if text:
            self._emit_final(text, self._take_seg_audio())
        self._raw_hyp = self._clean_hyp = ""


class _MarianCaptionMT:
    """Fast mode MT: opus-mt Marian models, one per direction, lazily loaded."""

    def __init__(self, lc_cfg: dict):
        self._ids = {
            "zh-en": lc_cfg.get("mt_zh_en", "Helsinki-NLP/opus-mt-zh-en"),
            "en-zh": lc_cfg.get("mt_en_zh", "Helsinki-NLP/opus-mt-en-zh"),
        }
        self._models: dict = {}
        self._get("zh-en")  # load the primary direction eagerly → early failure

    def _get(self, direction: str):
        if direction not in self._models:
            try:
                from transformers import MarianMTModel, MarianTokenizer
            except ImportError as e:
                raise RuntimeError(
                    "字幕翻译需要 transformers：python3 -m pip install transformers"
                ) from e
            with _QuietCapture("CAPTION"):
                tok = MarianTokenizer.from_pretrained(self._ids[direction])
                mdl = MarianMTModel.from_pretrained(self._ids[direction])
                mdl.eval()
            self._models[direction] = (tok, mdl)
        return self._models[direction]

    def translate(self, text: str) -> str:
        import torch
        direction = "en-zh" if _caption_is_english(text) else "zh-en"
        tok, mdl = self._get(direction)
        with torch.no_grad():
            batch = tok([text], return_tensors="pt", truncation=True, max_length=512)
            # No max_new_tokens: Marian's own generation_config caps length,
            # and passing both triggers a warning print on every call.
            # no_repeat_ngram_size + repetition_penalty are the fix for the
            # degenerate loop greedy decoding falls into on garbage ASR input
            # (one caption came back as 「雅 的 内容」×30 then "Ya"×100).
            out = mdl.generate(
                **batch, num_beams=1,
                no_repeat_ngram_size=_MT_NO_REPEAT_NGRAM,
                repetition_penalty=_MT_REPETITION_PENALTY)
        return tok.decode(out[0], skip_special_tokens=True)


class _NLLBCaptionMT:
    """Optional MT backend: NLLB-200-distilled-600M, bidirectional zh↔en.

    Reachable via `live_captions.mt_provider = "nllb"`. Slower than opus-mt
    (760-1200 ms vs 120-150 ms per line, measured) but stronger on some
    domain terminology, so it stays selectable now that the accurate MODE
    that used to bundle it is gone.
    """

    def __init__(self, lc_cfg: dict):
        model_id = (lc_cfg.get("nllb") or {}).get(
            "mt_model", "facebook/nllb-200-distilled-600M"
        )
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as e:
            raise RuntimeError(
                "字幕翻译需要 transformers：python3 -m pip install transformers"
            ) from e
        with _QuietCapture("CAPTION"):
            self._tok = AutoTokenizer.from_pretrained(model_id)
            self._mdl = AutoModelForSeq2SeqLM.from_pretrained(model_id)
            self._mdl.eval()
        if bool((lc_cfg.get("nllb") or {}).get("mt_int8", True)):
            # Dynamic int8 quantization of the Linear layers: 2-4× faster
            # sentence latency on CPU with minor quality loss — the
            # difference between "…" backlogs and usable live translation.
            try:
                import torch
                self._mdl = torch.quantization.quantize_dynamic(
                    self._mdl, {torch.nn.Linear}, dtype=torch.qint8)
                _log("CAPTION", "NLLB dynamic int8 quantization applied")
            except Exception as e:
                _log("CAPTION", f"NLLB int8 quantization skipped: "
                                f"{type(e).__name__}: {e}")

    def translate(self, text: str) -> str:
        import torch
        src, tgt = (
            ("eng_Latn", "zho_Hans")
            if _caption_is_english(text) else ("zho_Hans", "eng_Latn")
        )
        self._tok.src_lang = src
        batch = self._tok([text], return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            out = self._mdl.generate(
                **batch,
                forced_bos_token_id=self._tok.convert_tokens_to_ids(tgt),
                num_beams=1,
                no_repeat_ngram_size=_MT_NO_REPEAT_NGRAM,
                repetition_penalty=_MT_REPETITION_PENALTY,
            )
        return self._tok.decode(out[0], skip_special_tokens=True)


_GLOSSARY_SPAN_RE = re.compile(r"[A-Za-z0-9]+")
_GLOSSARY_MIXED_RE = re.compile(
    r"[一-鿿]{0,2}[A-Za-z0-9]+[一-鿿]{0,2}")


def _glossary_candidates(text: str, hotwords: "list[str]",
                        limit: int = 12) -> "list[str]":
    """Pick the hotwords worth showing the caption model for THIS line.

    Dumping the whole hotword table (which auto-grows to
    `hotwords.max_count`, 100 by default) into the prompt is what makes a
    1.5B model invent semantic relations between unrelated terms. So only
    terms the line plausibly contains get injected:

    * literal containment (case-insensitive) — the term survived ASR intact;
    * fuzzy match against the line's alnum / CJK-flanked-alnum spans — the
      term got mangled, e.g. `拆特ops` still shares "ops" with `ChatOps`
      (SequenceMatcher 0.6), which is exactly the case correction exists for.

    Fuzzy matching needs ASCII to latch onto: a pure-CJK homophone
    (`李雷` → `里雷`) shares no characters and would need pinyin, so those
    terms are literal-match only. Literal hits rank first, then fuzzy hits by
    descending similarity; the list is capped at `limit`.
    """
    import difflib
    words = [w for w in (hotwords or []) if len(w) >= 2]
    if not words or not text:
        return []
    low = text.lower()
    spans = {
        s.lower() for s in
        _GLOSSARY_SPAN_RE.findall(text) + _GLOSSARY_MIXED_RE.findall(text)
        if len(s) >= 3
    }
    literal = [w for w in words if w.lower() in low]
    if _caption_is_english(text):
        # Fuzzy matching is for ASR-mangled CJK-mixed terms (拆特ops →
        # ChatOps). On an English line it is pure noise: English words share
        # 3-character runs with unrelated hotwords constantly — measured on
        # the real 100-term table, "Now we were told about this RFP around
        # four day" matched Acme (were/ere), and "…they've ked us to
        # commit…" pulled in eight terms. Literal hits only here.
        return literal[:max(1, limit)]
    # Fuzzy matching exists to recover terms the ASR mangled. A span that
    # already matched a term literally is spelled correctly, so it needs no
    # candidates — without this, `用 LangGraph` also dragged in LangSmith,
    # LangChain and LangFuse just for sharing the "lang" prefix.
    spans = {
        s for s in spans
        if not any(s in w.lower() or w.lower() in s for w in literal)
    }
    fuzzy = []
    for w in words:
        wl = w.lower()
        if wl in low:
            continue
        if not any(c.isascii() and c.isalnum() for c in w):
            continue  # pure CJK: no ASCII anchor for a fuzzy comparison
        best = 0.0
        for s in spans:
            m = difflib.SequenceMatcher(None, wl, s)
            # A shared run of ≥3 characters is what makes a near-miss
            # credible. Ratio alone is too loose on short spans: measured on
            # a real 100-term table, "dora" pulled in RMA (0.57) and
            # Portland (0.50) purely on scattered single-letter matches.
            if m.find_longest_match(0, len(wl), 0, len(s)).size < 3:
                continue
            best = max(best, m.ratio())
        if best >= 0.45:
            fuzzy.append((best, w))
    fuzzy.sort(key=lambda p: -p[0])
    return (literal + [w for _, w in fuzzy])[:max(1, limit)]


# GBNF grammar for the qwen fix+translate call. The decoder itself then
# guarantees the shape `_parse_fix_mt` expects, which structurally kills two
# of the observed failure modes: leaked prompt/example text before the 修正
# line, and infinite repetition (each line is length-bounded).
#
# Measured cost on M2 Metal (Qwen2.5-1.5B q4_K_M, min of 3 runs): 1.22 s →
# 1.80 s per finalized line. Prompt length is NOT the factor — few-shot vs
# zero-shot came out at 1.15 s vs 1.22 s — it's the per-token vocab filtering.
# Only the fix path pays it; plain `translate` (which also serves partials)
# stays unconstrained.
_FIX_MT_GRAMMAR = r"""
root ::= "修正：" line "\n" "翻译：" line
line ::= [^\n]{1,400}
"""


def _parse_fix_mt(out: str, original: str) -> "tuple[str, str]":
    """Parse the caption_fix_mt reply (two lines: 修正：… / 翻译：…).

    Defensive against a small model ignoring the contract: when no 翻译：
    line is found, the whole reply is treated as a plain translation and
    the source line is left untouched. The corrected line must be a
    *minimal edit* of the original — length within 0.66x–2.0x (catches
    dropped clauses / hallucinated additions, which pure similarity
    misses because a bare prefix still scores high) AND SequenceMatcher
    similarity ≥ 0.5 (catches a translation or rewrite masquerading as
    the correction). Anything suspicious → keep the raw ASR line.
    """
    import difflib
    fixed = ""
    trans = ""
    for line in (out or "").splitlines():
        s = line.strip()
        if s.startswith(("修正：", "修正:")):
            fixed = s[3:].strip()
        elif s.startswith(("翻译：", "翻译:")):
            trans = s[3:].strip()
    if not trans:
        return original, (out or "").strip()
    ratio = len(fixed) / max(len(original), 1)
    if (
        not fixed
        or not (0.66 <= ratio <= 2.0)
        or difflib.SequenceMatcher(None, original, fixed).ratio() < 0.5
    ):
        fixed = original
    return fixed, trans


class _QwenCaptionMT:
    """Scheme C MT: local Qwen instruct model (GGUF) via llama.cpp.

    Prompt-driven, unlike Marian/NLLB — so it supports a hotword
    glossary: every `stt.funasr.hotword` term that literally appears in
    the source line is injected as a keep-verbatim terminology list, and
    the rest of the line is translated normally by the same model.
    Finalized lines can additionally go through `correct_and_translate`
    (qwen.correct, default on): one combined call that first repairs
    obvious ASR errors (homophones, broken English words) using recent
    caption context + the hotwords this line plausibly contains
    (`_glossary_candidates`), then translates — the same mechanism that
    makes the offline polish step so much better than raw. Output shape is
    pinned by a GBNF grammar when llama.cpp supports it (qwen.grammar).
    """

    def __init__(self, cfg: dict, lc_cfg: dict, hotword: str = "",
                 phrases: "list[str] | None" = None):
        qcfg = lc_cfg.get("qwen") or {}
        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise RuntimeError(
                "字幕翻译（qwen）需要 llama-cpp-python："
                "python3 -m pip install llama-cpp-python"
            ) from e
        path = (qcfg.get("model_path") or "").strip()
        model_path = (
            Path(path).expanduser() if path
            else _ensure_qwen_gguf(
                qcfg.get("model_repo", "Qwen/Qwen2.5-1.5B-Instruct-GGUF"),
                qcfg.get("model_file", "qwen2.5-1.5b-instruct-q4_k_m.gguf"))
        )
        if not model_path.exists():
            raise RuntimeError(f"Qwen GGUF 模型不存在: {model_path}")
        self._prompt_tpl = _resolve_prompt(cfg, "caption_mt")
        self._correct = bool(qcfg.get("correct", True))
        self._glossary_max = max(1, int(qcfg.get("glossary_max", 12)))
        # Grammar first: it decides which fix prompt we use (strict/zero-shot
        # when the decoder enforces the format, few-shot when it can't).
        self._fix_grammar = None
        if bool(qcfg.get("grammar", True)):
            try:
                from llama_cpp import LlamaGrammar
                with _QuietCapture("CAPTION"):
                    self._fix_grammar = LlamaGrammar.from_string(
                        _FIX_MT_GRAMMAR, verbose=False)
            except Exception as e:
                # Bounded repetition `{m,n}` needs a recent llama.cpp; on older
                # builds we lose the structural guarantee and lean on the
                # few-shot example + `_parse_fix_mt`'s defensive checks instead.
                self._fix_grammar = None
                _log("CAPTION", f"GBNF grammar unavailable "
                                f"({type(e).__name__}: {e}); "
                                f"using few-shot caption_fix_mt")
        self._fix_tpl = _resolve_prompt(
            cfg,
            "caption_fix_mt_strict" if self._fix_grammar is not None
            else "caption_fix_mt")
        threads = int(qcfg.get("threads", 0) or 0)
        with _QuietCapture("CAPTION"):
            self._llm = Llama(
                model_path=str(model_path),
                n_ctx=int(qcfg.get("n_ctx", 2048)),
                n_threads=threads if threads > 0 else None,
                # Full GPU offload by default: on Apple Silicon this moves
                # inference to Metal (measured 6.8 → 0.04 CPU-seconds per
                # caption line, 2.4s → 0.54s wall). Falls back to CPU
                # automatically when no GPU is available.
                n_gpu_layers=int(qcfg.get("n_gpu_layers", -1)),
                verbose=False,
            )
        # Held for every model call; `_close_caption_llm_backends` takes it
        # before freeing the model, so exit never closes it mid-decode.
        self._llm_lock = threading.Lock()
        self.set_hotword(hotword, phrases)
        _log("CAPTION", f"qwen MT ready: {model_path.name}")

    def set_hotword(self, hotword: str, phrases: "list[str] | None" = None):
        # Phrases included: the glossary matches literal substrings, so a
        # multi-word term works here exactly like a single word.
        self._hotwords = [t for t in _hotword_term_list(hotword, phrases)
                          if len(t) >= 2]

    def _glossary_hits(self, text: str) -> "list[str]":
        """Literal hits only — the translate path must not rewrite words the
        ASR got right, so near-misses are the fix path's business."""
        low = text.lower()
        return [w for w in self._hotwords if w.lower() in low][
            :self._glossary_max]

    def translate(self, text: str) -> str:
        to_zh = _caption_is_english(text)
        hits = self._glossary_hits(text)
        glossary = (
            "\n译文中出现以下术语时必须原样保留，不要翻译或改写：" + "、".join(hits)
            if hits else ""
        )
        prompt = (
            self._prompt_tpl
            .replace("{src_lang}", "英文" if to_zh else "中文")
            .replace("{dst_lang}", "中文" if to_zh else "英文")
            .replace("{glossary}", glossary)
            .replace("{text}", text)
        )
        # Deliberately NOT grammar-constrained: this path also translates
        # in-flight partials, and GBNF sampling measured +0.30 s (0.42 → 0.72 s
        # per line on M2 Metal) — enough to trip the partial-translation gate.
        # There is no structure to enforce either: a single free-form line,
        # already bounded by max_tokens.
        with self._llm_lock, _QuietCapture("CAPTION"):
            out = self._llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=256,
            )
        return (out["choices"][0]["message"]["content"] or "").strip()

    def correct_and_translate(self, text: str,
                              context: "list[str]") -> "tuple[str, str]":
        """One combined call: fix obvious ASR errors, then translate.
        Returns (corrected_source, translation). Falls back to plain
        translation when qwen.correct is off."""
        if not self._correct:
            return text, self.translate(text)
        to_zh = _caption_is_english(text)
        hits = _glossary_candidates(text, self._hotwords, self._glossary_max)
        glossary = (
            "\n术语表（仅当原文中的词与下列术语发音相近时才修正为术语写法，发音不相近时忽略此表）："
            + " ".join(hits)
            if hits else ""
        )
        prompt = (
            self._fix_tpl
            .replace("{src_lang}", "英文" if to_zh else "中文")
            .replace("{dst_lang}", "中文" if to_zh else "英文")
            .replace("{glossary}", glossary)
            .replace("{context}", "\n".join(context[-3:]) or "（无）")
            .replace("{text}", text)
        )
        with self._llm_lock, _QuietCapture("CAPTION"):
            out = self._llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=512,
                **({"grammar": self._fix_grammar}
                   if self._fix_grammar is not None else {}),
            )
        content = (out["choices"][0]["message"]["content"] or "").strip()
        return _parse_fix_mt(content, text)


def _hymt_strong_term(term: str) -> bool:
    """A term that is a name in English text too: CJK, a digit, or a capital
    past the first letter (GKE / BigQuery / Cloud SQL / K8s). `Yeah` and
    `support` are not."""
    if any("一" <= c <= "鿿" for c in term) or any(c.isdigit() for c in term):
        return True
    return any(c.isupper() for c in term.replace(" ", "")[1:])


# Partial translation is a nice-to-have competing with finalized lines for the
# one MT thread. A partial slower than _MT_PARTIAL_SLOW_SECS buys a pause of
# _MT_PARTIAL_COOLDOWN_RATIO x its own cost, capping the partial path at about
# 1 / (1 + ratio) of the thread while the model is slow.
_MT_PARTIAL_SLOW_SECS = 0.8
_MT_PARTIAL_COOLDOWN_RATIO = 2.0


# A sentence ends at .!? followed by whitespace (so "3.5" and "e.g.x" stay
# whole) or right after a full-width 。！？.
_CAPTION_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])\s*")
# Pieces shorter than this ride along with the next one: "Yeah." or "Okay."
# alone is not worth a model call and translates worse without its sentence.
# CJK characters count double — 「我们先把流量切到新集群上。」 is a sentence.
_CAPTION_SENT_MIN_CHARS = 24


def _caption_unit_weight(text: str) -> int:
    return len(text) + sum(1 for c in text if "一" <= c <= "鿿")


def _split_caption_sentences(text: str) -> "list[str]":
    """Split a caption line into translation units.

    Nemotron emits real punctuation, so a ~170-character line is usually
    several sentences; translating them one by one lets the MT worker reuse
    each finished sentence (see `LiveCaptionEngine._translate_units`). The
    last unit may be unterminated — the part still being spoken.
    """
    parts = [p.strip() for p in _CAPTION_SENT_SPLIT.split(text or "") if p.strip()]
    units: "list[str]" = []
    carry = ""
    for p in parts:
        carry = _join_caption_texts([carry, p])
        if _caption_unit_weight(carry) >= _CAPTION_SENT_MIN_CHARS:
            units.append(carry)
            carry = ""
    if carry:
        # Never merged BACK into the previous unit: a unit's text is its cache
        # key, and a finished unit must read the same at finalize as it did
        # while the line was still a partial.
        units.append(carry)
    return units


def _caption_unit_complete(unit: str) -> bool:
    return unit[-1:] in ".!?。！？"


def _mt_partial_cooldown(secs: float) -> float:
    """Seconds to wait before the next partial translation.

    Replaces a gate that skipped partials whenever the LAST partial took
    over 0.8 s. That value was only refreshed by translating a partial, so
    one slow call switched partial translation off for the rest of the
    session for good. Rare with opus-mt; with HY-MT it is the first long
    line — 0.3-0.7 s on short text, >1 s past ~100 characters, while
    Nemotron lines average ~170.
    """
    if secs <= _MT_PARTIAL_SLOW_SECS:
        return 0.0
    return secs * _MT_PARTIAL_COOLDOWN_RATIO


# Throttle for partial translation (`live_captions.partial_mt_*`). Measured on
# a 2-minute English replay with HY-MT, translating every partial change cost
# 122 calls / 52.4 s of model time against 9 calls / 5.6 s for the finalized
# lines — 90 % of the MT work went into previews that the final replaces.
# Throttled (same replay): 1500 ms / 24 chars -> 49 calls / 26.1 s (-50 %),
# 2500 ms / 40 chars -> 32 calls / 18.4 s (-65 %), with final->translation
# latency unchanged (median 0.61-0.65 s). The preview then refreshes every
# ~3-4 s instead of every second, which reads fine: the source line above it
# keeps updating live.
_MT_PARTIAL_MIN_INTERVAL_MS = 2500
_MT_PARTIAL_MIN_CHARS = 40


def _mt_partial_due(text: str, last: str, since_last: float,
                    min_interval: float, min_chars: int) -> bool:
    """Whether the in-flight partial is worth another translation call.

    Due when a sentence has just been completed (that unit is cached, so the
    final reuses it for free), or when enough NEW text has arrived since the
    last call — measured past the common prefix, so a new line counts in full
    and a recognizer rewriting its tail counts what it rewrote — and the last
    call is at least `min_interval` old.
    """
    if not last:
        return True
    done = sum(map(_caption_unit_complete, _split_caption_sentences(text)))
    done_before = sum(map(_caption_unit_complete, _split_caption_sentences(last)))
    if done > done_before:
        return True
    common = len(os.path.commonprefix([text, last]))
    return (since_last >= min_interval
            and _caption_unit_weight(text[common:]) >= min_chars)


class _HYMTCaptionMT:
    """MT backend: Tencent HY-MT1.5-1.8B (GGUF) via llama.cpp.

    A dedicated translation model rather than a chat model, which is what
    the English-meeting case needs: Qwen 1.5B corrected well but returned
    English as its 翻译 line on 3 of 4 English sources, and opus-mt always
    produces Chinese but garbles domain vocabulary. Translate-only — there
    is no `correct_and_translate`, so the MT worker takes the plain path and
    ASR repair stays with the review pass. Hotwords hit in the line go in
    through the model card's terminology-intervention block, mapped to
    themselves so `BigQuery` stays `BigQuery`.
    """

    def __init__(self, cfg: dict, lc_cfg: dict, hotword: str = "",
                 phrases: "list[str] | None" = None):
        hcfg = lc_cfg.get("hymt") or {}
        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise RuntimeError(
                "字幕翻译（hymt）需要 llama-cpp-python："
                "python3 -m pip install llama-cpp-python"
            ) from e
        path = (hcfg.get("model_path") or "").strip()
        model_path = (
            Path(path).expanduser() if path
            else _ensure_qwen_gguf(
                hcfg.get("model_repo", "tencent/HY-MT1.5-1.8B-GGUF"),
                hcfg.get("model_file", "HY-MT1.5-1.8B-Q4_K_M.gguf"),
                label="hymt")
        )
        if not model_path.exists():
            raise RuntimeError(f"HY-MT GGUF 模型不存在: {model_path}")
        self._prompt_tpl = _resolve_prompt(cfg, "caption_mt_hymt")
        self._context_tpl = _resolve_prompt(cfg, "caption_mt_hymt_context")
        self._glossary_max = max(1, int(hcfg.get("glossary_max", 12)))
        # How many preceding caption sentences the engine hands `translate`.
        self.context_lines = max(0, int(hcfg.get("context_lines", 0)))
        threads = int(hcfg.get("threads", 0) or 0)
        with _QuietCapture("CAPTION"):
            self._llm = Llama(
                model_path=str(model_path),
                n_ctx=int(hcfg.get("n_ctx", 2048)),
                n_threads=threads if threads > 0 else None,
                n_gpu_layers=int(hcfg.get("n_gpu_layers", -1)),
                verbose=False,
            )
        # Held for every model call; `_close_caption_llm_backends` takes it
        # before freeing the model, so exit never closes it mid-decode.
        self._llm_lock = threading.Lock()
        self.set_hotword(hotword, phrases)
        _log("CAPTION", f"hymt MT ready: {model_path.name}")

    def set_hotword(self, hotword: str, phrases: "list[str] | None" = None):
        self._hotwords = [t for t in _hotword_term_list(hotword, phrases)
                          if len(t) >= 2]

    def _glossary(self, text: str) -> str:
        """Terminology block for the hotwords this line really contains.

        Literal hits only, like the qwen translate path: a fuzzy near-miss
        would tell a translation model to emit a term the speaker may not
        have said. Two filters on top, both measured on a 5-minute English
        support call replayed against the real 1000-term list:
          * word-boundary matching (`_hotword_hits`) — plain substring let
            `CU` hit "customer" and `AI` hit "maintain";
          * on an English line, only acronym / digit / mixed-case terms. The
            list is mined from Chinese meetings, where an English word IS a
            term, so it carries 176 plain words (`support`, `release`,
            `scope`, `production`…). Pinned verbatim on English input they
            stopped the translation itself: 「有很多 engineering 方面的内容
            需要被 release」. Same rule `_extract_hotword_candidates` applies
            to English-dominant text.
        """
        found = _hotword_hits(text, self._hotwords)
        hits = [w for w in self._hotwords if w.lower() in found]
        if _caption_is_english(text):
            hits = [w for w in hits if _hymt_strong_term(w)]
        hits = hits[:self._glossary_max]
        if not hits:
            return ""
        return ("参考下面的翻译：\n"
                + "\n".join(f"{w} 翻译成 {w}" for w in hits) + "\n\n")

    def translate(self, text: str, context: "list[str] | None" = None) -> str:
        to_zh = _caption_is_english(text)
        ctx = "\n".join(c for c in (context or []) if c)
        # One pass, so caption text that happens to contain "{text}" can't
        # expand a placeholder of its own — the context is ASR output too.
        values = {"dst_lang": "中文" if to_zh else "英文",
                  "glossary": self._glossary(text), "context": ctx,
                  "text": text}
        prompt = re.sub(r"\{(dst_lang|glossary|context|text)\}",
                        lambda m: values[m.group(1)],
                        self._context_tpl if ctx else self._prompt_tpl)
        # Greedy, not the card's temperature 0.7: a caption must not change
        # wording between the partial and the final translation of the same
        # text. The card's repetition penalty is kept — it is the decode-side
        # guard against loops, the role no_repeat_ngram plays for Marian.
        with self._llm_lock, _QuietCapture("CAPTION"):
            out = self._llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                repeat_penalty=1.05,
                max_tokens=256,
            )
        return (out["choices"][0]["message"]["content"] or "").strip()


class LiveCaptionEngine:
    """Streaming ASR → MT pipeline behind the GUI's live bilingual captions.

    Lifecycle: construct → start() → feed() from PortAudio callbacks → stop().
    Events arrive on `on_event(dict)` from worker threads (never the Qt thread):
      {"type": "status", "state": "loading" | "ready" | "stopped"}
      {"type": "error", "message": str}
      {"type": "partial", "text": str}                  # current unfinished line
      {"type": "final", "id": int, "text": str}         # finished source line
      {"type": "translation", "id": int, "text": str}   # its translation
    """

    def __init__(self, cfg: dict, on_event):
        self.cfg = cfg or {}
        self.on_event = on_event
        self._lc = _deep_merge(
            DEFAULT_CONFIG["live_captions"], self.cfg.get("live_captions", {})
        )
        self._buffers: "dict[str, collections.deque]" = {}
        self._buf_lock = threading.Lock()
        self._dropped_secs = 0.0
        self._drop_log_at = 0.0
        self._running = False
        self._asr_thread: "threading.Thread | None" = None
        self._mt_thread: "threading.Thread | None" = None
        self._refine_thread: "threading.Thread | None" = None
        self._mt_queue: "queue.Queue" = queue.Queue()
        self._refine_queue: "queue.Queue" = queue.Queue()
        self._seg_id = 0
        # Last finalized (post-tidy) text, used by _dedup_caption_boundary to
        # strip paraformer chunk-boundary duplicates when the next segment
        # starts with the tail of the previous one.
        self._last_final_text = ""
        # Latest in-flight partial line, translated opportunistically when
        # the MT queue is idle so English appears before the line finalizes.
        self._partial_lock = threading.Lock()
        self._partial_pending = ""
        # Throttle partial caption updates so the line doesn't jitter with
        # every decoder step (user-tunable via live_captions.partial_interval_ms).
        self._partial_min_interval = (
            max(0, int(self._lc.get("partial_interval_ms", 500))) / 1000.0)
        self._last_partial_emit = 0.0
        # MT coalescing: segments queue their id; the worker always translates
        # the LATEST text for that id, so a refine that lands before the
        # original translation ran replaces it instead of doubling the work.
        self._mt_lock = threading.Lock()
        self._mt_texts: dict = {}
        self._mt_done: dict = {}
        self._mt_last_secs = 0.0
        # Cost of the last PARTIAL translation specifically — the gate for
        # whether opportunistic partial translation stays on.
        self._mt_partial_secs = 0.0
        # Partial translation pauses until this time after a slow call
        # (`_mt_partial_cooldown`) — a pause, never a permanent switch-off.
        self._mt_partial_resume_at = 0.0
        # Per-session totals for finalized lines, read by `captions` so an MT
        # A/B reports cost next to the translations it is judging.
        self.mt_final_secs = 0.0
        self.mt_final_count = 0
        self.mt_name = ""
        # Speaker attribution for live captions. Streaming voice-print
        # clustering (cam++) is not viable here, but the recorder already
        # tells us which ROLE each audio chunk came from — mic = me, system
        # audio = whoever is on the call — so each finalized segment is
        # attributed to whichever source carried more energy while it was
        # being spoken. Caveat: several remote speakers share one role.
        self._role_energy: dict = {}
        self._role_peak: dict = {}
        self._role_seen: set = set()
        self._speaker_labels = bool(self._lc.get("speaker_labels", True))
        # Voice-print speaker identification (own worker thread, so a 60 ms
        # embedding never sits in front of ASR or MT). Splits the single
        # system-audio channel into the individual people on the call, which
        # channel role alone cannot do.
        _sid = self._lc.get("speaker_id") or {}
        self._spk_enabled = bool(_sid.get("enabled", True))
        self._spk_model_id = (_sid.get("model") or "cam++").strip()
        self._spk_min_samples = int(
            max(0.2, float(_sid.get("min_secs", 1.0))) * _CAPTION_SAMPLE_RATE)
        self._spk_max_backlog = max(1, int(_sid.get("max_backlog", 3)))
        self._spk_dropped = 0
        self._spk_clusterer = _SpeakerClusterer(
            threshold=float(_sid.get("threshold", 0.6)),
            max_speakers=int(_sid.get("max_speakers", 8)),
            min_segments=int(_sid.get("min_segments", 2)))
        # Segments whose cluster has not earned a number yet, per cluster.
        # They get tagged retroactively the moment it does.
        self._spk_pending: "dict[int, list[int]]" = {}
        self._spk_queue: "queue.Queue" = queue.Queue()
        self._spk_thread: "threading.Thread | None" = None
        # Periodic batch re-check: every `interval_minutes` the finalized
        # lines of that window go to the SAME provider that polishes
        # transcripts, with the whole window as context. That context is the
        # point — a per-line pass cannot know that 「拆特ops」 three lines ago
        # and 「ChatOps」 now are the same thing.
        _rev = self._lc.get("review") or {}
        self._review_enabled = bool(_rev.get("enabled", True))
        # SLIDING WINDOW, not a timer. Every `trigger_lines` newly finalized
        # lines, the last `window_lines` are re-checked — so a line is looked
        # at ceil(window/trigger) times, each time with MORE of what came
        # after it. That right-context is the whole point: a sentence is often
        # only resolvable from the two sentences that follow it.
        #
        # This replaces the old `interval_minutes` tick, which reviewed each
        # line exactly once and up to 5 minutes late. The switch is affordable
        # because the earlier cost model was wrong: re-measured directly with
        # realistic line lengths, a call is **14.7 s fixed + 0.69 s per line**
        # (3/5/10/20 lines → 16.9/17.6/22.1/28.3 s), not the 41.6 s + 3.4 s
        # that an R²=0.17 fit over 120-line batches had extrapolated down to
        # small ones. The 14.7 s floor is the `claude -p` process itself —
        # measured 8.5-10 s for a prompt that just answers "OK".
        #
        # At the measured cadence of 2.6 finalized lines/min, window=5 with
        # trigger=2 dispatches every ~46 s and each call takes ~18 s: a ~39 %
        # duty cycle on ONE thread. Concurrency was considered and rejected —
        # see `_review_worker`.
        self._review_window = max(1, int(_rev.get("window_lines", 5)))
        self._review_trigger = max(1, int(_rev.get("trigger_lines", 2)))
        # Speech stopped with fewer than `trigger_lines` pending: flush them
        # anyway, or the tail of every meeting would never be reviewed.
        self._review_idle_flush = max(
            1.0, float(_rev.get("idle_flush_secs", 20)))
        self._review_max_lines = max(1, int(_rev.get("max_lines", 120)))
        self._review_provider = (_rev.get("provider") or "").strip()
        # Total backlog cap. `max_lines` bounds one BATCH; without this the
        # buffer itself is unbounded, so a stalled provider both grows memory
        # without limit and turns the pass useless — a correction that lands
        # 40 minutes after the line scrolled away is not worth showing. Never
        # below max_lines: that would throw away rows one call could handle.
        self._review_max_buffer = max(
            self._review_max_lines, int(_rev.get("max_buffer", 240)))
        # Read-only context: the tail of lines this pass already corrected.
        # Cross-batch terminology consistency needs it — batch N settling on
        # 「ChatOps」 is useless if batch N+1 independently picks 「拆特ops」
        # again. Read-only on purpose: those lines were already shown as
        # corrected, and re-editing them would make the pane rewrite history
        # every interval. Costs input tokens only, and the measured per-call
        # cost is 41.6 s of fixed overhead against 3.4 s per line, so a dozen
        # extra reference lines is noise.
        self._review_context_lines = max(0, int(_rev.get("context_lines", 12)))
        # Keyed by segment id, NOT a plain deque: windows overlap by design,
        # so the same line settles two or three times. Appending each time
        # filled the 12 context slots with 2-3 copies of the same 5 lines —
        # which both shrinks the effective context and shows the model
        # repetition that isn't in the transcript, inviting it to "fix" it.
        # Insertion-ordered dict = last-write-wins per line, oldest trimmed.
        self._review_context: "dict[int, dict]" = {}
        self._review_lock = threading.Lock()
        self._review_buffer: "list[dict]" = []
        # Lines finalized since the last dispatch, and when the last one
        # arrived — together they drive the trigger.
        self._review_pending = 0
        self._review_last_arrival = 0.0
        self._review_depth_warned = False
        self._review_thread: "threading.Thread | None" = None
        # Rolling discourse context for the qwen correct+translate call:
        # the last few finalized (corrected) source lines.
        self._mt_context: "collections.deque" = collections.deque(maxlen=3)
        # Sentence-level translation (live_captions.mt_sentence_split): each
        # finished sentence is translated once and reused — by later partials
        # of the same line and by its final. Keyed by sentence text.
        self._mt_split = bool(self._lc.get("mt_sentence_split", True))
        self._mt_unit_cache: "collections.OrderedDict[str, str]" = \
            collections.OrderedDict()
        # Finished sentences of earlier lines: the context a contextual MT
        # backend (hymt.context_lines) gets for a line's first sentence.
        self._mt_prev_units: "collections.deque" = collections.deque(maxlen=4)
        self.mt_unit_calls = 0
        self.mt_unit_hits = 0
        # Fast mode re-decodes finalized segments with the offline FunASR
        # stack in the background ("对过去的断句二次校验").
        # Chinese meetings only: refine re-decodes with paraformer-zh, and in
        # `language: "en"` the per-line English sniff is not enough — on a
        # real replay a short Nemotron line that sniffed as non-English
        # ("Yeah" / "Uh-huh" class) came back from refine as 「需要。」.
        self._refine_enabled = (bool(self._lc.get("refine", True))
                                and _caption_language(self._lc) == "zh")
        # Mid-session language switch requested from the GUI; picked up by the
        # ASR worker between decode steps (see `set_language`).
        self._lang_request: "str | None" = None
        # A re-decode costs ~1.0–1.4 s per segment (measured on M2, offline
        # paraformer-large + vad + punc). When speech comes in faster than
        # that the queue grows without bound and refinements land minutes
        # after the line scrolled away — worse than not refining at all. Cap
        # the backlog and drop the excess: the streaming text stays on screen.
        self._refine_max_backlog = max(
            1, int(self._lc.get("refine_max_backlog", 3)))
        self._refine_dropped = 0

    # ── event plumbing ──
    def _emit(self, **ev):
        try:
            self.on_event(ev)
        except Exception as e:
            _log("ERR", f"caption on_event: {type(e).__name__}: {e}")

    def _emit_partial(self, text: str):
        # Tidy the IN-FLIGHT line too, not just finalized ones. A streaming
        # decoder oscillates between hypotheses while a sentence is still
        # open, and it shows: measured on one real meeting, the partial line
        # carried 4-19x the duplication of the offline transcript of the SAME
        # audio (single-char 85 vs 21 per 1000, triples 25 vs 1.3, 2-char word
        # repeats 55 vs 5.4) — 「大大大家大家」/「在在在在」/「训练练练习」.
        # Running the same collapse here removes the triples and word repeats
        # outright, and gives the partial translation a clean input as well.
        text = _caption_tidy_zh(text)
        with self._partial_lock:
            self._partial_pending = text
        now = time.time()
        if now - self._last_partial_emit < self._partial_min_interval:
            return  # pending text still reaches MT; only the UI update waits
        self._last_partial_emit = now
        self._emit(type="partial", text=text)

    def _queue_translation(self, sid: int, text: str):
        if not _caption_mt_wanted(text, self._lc):
            # Translation off, into the recognized language, or a line already
            # in the target language: say so, so the pane doesn't wait on "…".
            with self._mt_lock:
                self._mt_texts[sid] = text
                self._mt_done[sid] = text
            self._emit(type="translation", id=sid, text="", skipped=True)
            return
        with self._mt_lock:
            self._mt_texts[sid] = text
        self._mt_queue.put(sid)

    def set_translate_to(self, target: str) -> None:
        """Change the translation target mid-session ("zh" / "en" / "off").
        Applies from the next line on; lines already shown keep theirs. The
        MT model loads lazily on the first line that needs it."""
        target = (target or "").strip().lower()
        if target not in _CAPTION_TRANSLATE_TARGETS:
            return
        self._lc["translate_to"] = target
        if not _caption_mt_active(self._lc):
            self._emit(type="partial_translation", text="")

    def _review_record(self, sid: int, text: str):
        if not self._review_enabled:
            return
        with self._review_lock:
            for row in self._review_buffer:
                if row["id"] == sid:      # refine/correct rewrote the line
                    row["text"] = text
                    return
            self._review_buffer.append({"id": sid, "text": text, "dst": ""})
            self._review_pending += 1
            self._review_last_arrival = time.time()
            dropped, depth = self._trim_review_buffer()
        # Logged outside the lock, and never silently: a bounded pass that
        # reports "batch=8 parsed=8" while having thrown rows away reads as
        # full coverage when it wasn't. Oldest go first — they scrolled off
        # screen long ago, and under sustained overflow keeping the recent
        # window is what preserves any value at all.
        if dropped:
            _log("CAPTION",
                 f"review buffer full ({self._review_max_buffer}), dropped "
                 f"{len(dropped)} unreviewed seg="
                 f"{dropped[0]['id']}..{dropped[-1]['id']}")
        elif depth > self._review_max_lines and not self._review_depth_warned:
            # One full batch behind: the early warning before anything is lost.
            self._review_depth_warned = True
            _log("CAPTION", f"review backlog {depth} rows > one batch "
                            f"({self._review_max_lines}) — provider behind")
        elif depth <= self._review_max_lines:
            self._review_depth_warned = False

    def _trim_review_buffer(self) -> "tuple[list[dict], int]":
        """Enforce the total cap. Caller must hold `_review_lock`."""
        depth = len(self._review_buffer)
        excess = depth - self._review_max_buffer
        if excess <= 0:
            return [], depth
        dropped = self._review_buffer[:excess]
        del self._review_buffer[:excess]
        return dropped, len(self._review_buffer)

    def _review_record_translation(self, sid: int, dst: str):
        if not self._review_enabled:
            return
        with self._review_lock:
            for row in self._review_buffer:
                if row["id"] == sid:
                    row["dst"] = dst
                    return

    def _take_segment_role(self) -> "str | None":
        """Role that carried this segment, or None when labels would be noise.

        Requires two roles to have been heard in the session: labelling every
        line 「我」 in a solo recording (or when system audio never opened)
        tells the user nothing.
        """
        tally, self._role_energy = self._role_energy, {}
        if not self._speaker_labels or len(self._role_seen) < 2 or not tally:
            return None
        return max(tally.items(), key=lambda kv: kv[1])[0]

    def _finalize_segment(self, text: str, audio: "np.ndarray | None" = None):
        with self._partial_lock:
            self._partial_pending = ""
        text = _caption_tidy_zh(text)
        text = _dedup_caption_boundary(self._last_final_text, text).strip()
        if not text:
            return  # entire segment was a duplicate of the previous tail
        if _caption_is_noise(text):
            # Never reaches the pane, MT, refine or the voice print: a junk
            # segment used to cost a caption line AND a phantom speaker.
            _log("CAPTION", f"noise segment dropped: {text!r}")
            return
        self._last_final_text = text
        self._seg_id += 1
        sid = self._seg_id
        role = self._take_segment_role()
        self._emit(type="final", id=sid, text=text, role=role)
        self._review_record(sid, text)
        self._queue_translation(sid, text)
        # The refine pass re-decodes with paraformer-zh — a CHINESE model. On
        # an English line it does not correct, it corrupts: a real session
        # (2026-08-26 15:15) logged changed=True on 53 of 56 English segments,
        # 1.7–2.5 s each, and the user saw the pass "do nothing useful". So
        # English-dominant segments keep the bilingual streaming model's own
        # text, which is the better source for them.
        if (
            self._refine_enabled
            and audio is not None
            and getattr(audio, "size", 0) >= int(0.5 * _CAPTION_SAMPLE_RATE)
            and not _caption_is_english(text)
        ):
            if self._refine_queue.qsize() >= self._refine_max_backlog:
                self._refine_dropped += 1
                _log("CAPTION",
                     f"refine skipped seg={sid} (backlog="
                     f"{self._refine_queue.qsize()} >= "
                     f"{self._refine_max_backlog}; dropped_total="
                     f"{self._refine_dropped})")
            else:
                self._refine_queue.put((sid, audio, text))
        if (
            self._spk_enabled
            and audio is not None
            and getattr(audio, "size", 0) >= self._spk_min_samples
        ):
            if self._spk_queue.qsize() >= self._spk_max_backlog:
                self._spk_dropped += 1
                _log("CAPTION",
                     f"speaker id skipped seg={sid} (backlog="
                     f"{self._spk_queue.qsize()}; dropped_total="
                     f"{self._spk_dropped})")
            else:
                self._spk_queue.put((sid, audio, role))

    # ── audio input; called on PortAudio callback threads — keep it light ──
    def feed(self, source: str, frames: "np.ndarray", samplerate: int):
        if not self._running:
            return
        try:
            # Downmix ALL of a device's channels. Taking only channel 0
            # silently discarded content: playing a role-separated stereo
            # recording back through BlackHole put the speech on channel 1,
            # so the clean digital copy read as pure silence (RMS 0.0000) and
            # the captions came from the microphone re-recording the speakers
            # through the air. Same loss would hit any hard-right-panned
            # participant in a live call.
            mono = (frames.mean(axis=1)
                    if getattr(frames, "ndim", 1) > 1 else frames)
            dropped = 0.0
            with self._buf_lock:
                buf = self._buffers.setdefault(source, collections.deque())
                buf.append((np.asarray(mono, dtype=np.float32), int(samplerate)))
                total = sum(len(c) / sr for c, sr in buf)
                while buf and total > _CAPTION_RING_SECONDS:
                    c, sr = buf.popleft()
                    total -= len(c) / sr
                    dropped += len(c) / sr
            if dropped:
                # Audio thrown away because the ASR fell this far behind. It
                # used to happen in complete silence, which made a whole class
                # of "why did the captions miss that" unanswerable — and the
                # `captions` replay tool hit it immediately by feeding faster
                # than the recognizer consumes.
                self._dropped_secs += dropped
                now = time.time()
                if now - self._drop_log_at > 5.0:
                    self._drop_log_at = now
                    _log("CAPTION",
                         f"ring buffer overflow: dropped {dropped:.1f}s from "
                         f"{source!r} (ASR behind by >{_CAPTION_RING_SECONDS:.0f}s; "
                         f"session total {self._dropped_secs:.1f}s)")
        except Exception as e:
            _log("ERR", f"caption feed: {type(e).__name__}: {e}")

    def backlog_secs(self) -> float:
        """Seconds of audio waiting on the slowest source's ring buffer.

        Exposed so a caller can pace itself: past `_CAPTION_RING_SECONDS`
        `feed()` starts dropping, which the `captions` replay tool would
        otherwise hit immediately by pushing samples faster than the
        recognizer consumes them.
        """
        with self._buf_lock:
            return max((sum(len(c) / sr for c, sr in buf)
                        for buf in self._buffers.values()), default=0.0)

    def _drain_mixed(self) -> "np.ndarray":
        """Drain all per-source backlogs, resample to 16 kHz, sum into mono."""
        with self._buf_lock:
            drained = {s: list(b) for s, b in self._buffers.items()}
            for b in self._buffers.values():
                b.clear()
        tracks = []
        for source, chunks in drained.items():
            if not chunks:
                continue
            parts = [_caption_resample(c, sr) for c, sr in chunks]
            track = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
            if track.size:
                tracks.append(track)
                # Energy per role, accumulated until the segment finalizes.
                # Scored RELATIVE to each source's own running peak: a mic at
                # -30 dBFS and a digital playback stream at -6 dBFS are not
                # comparable in absolute RMS, and comparing them raw made the
                # louder channel win nearly every segment (observed: almost
                # every line tagged 对方). Peak decays slowly so a one-off
                # loud burst doesn't desensitise a source for the session.
                rms = float(np.sqrt(np.mean(np.square(track))))
                peak = max(self._role_peak.get(source, 0.0) * 0.999, rms,
                           _CAPTION_ROLE_RMS_FLOOR)
                self._role_peak[source] = peak
                self._role_energy[source] = (
                    self._role_energy.get(source, 0.0)
                    + (rms / peak) * track.size)
                if peak > _CAPTION_ROLE_RMS_FLOOR:
                    # Peak over the session, not the current window: a
                    # built-in mic never reaches the old 0.01 instantaneous
                    # bar, so `side` came back None for all 208 segments of a
                    # real meeting and the tag never got its colour.
                    self._role_seen.add(source)
        if not tracks:
            return np.zeros(0, dtype=np.float32)
        n = max(len(t) for t in tracks)
        mixed = np.zeros(n, dtype=np.float32)
        for t in tracks:
            mixed[: len(t)] += t
        return np.clip(mixed, -1.0, 1.0)

    # ── lifecycle ──
    def _on_download_progress(self, name: str, done_mb: int, total_mb: int):
        self._emit(type="download_progress", name=name,
                   done_mb=done_mb, total_mb=total_mb)

    def start(self):
        if self._running:
            return
        self._running = True
        global _model_download_hook
        _model_download_hook = self._on_download_progress
        self._asr_thread = threading.Thread(
            target=self._asr_worker, daemon=True, name="caption-asr")
        self._mt_thread = threading.Thread(
            target=self._mt_worker, daemon=True, name="caption-mt")
        self._asr_thread.start()
        self._mt_thread.start()
        if self._refine_enabled:
            self._refine_thread = threading.Thread(
                target=self._refine_worker, daemon=True, name="caption-refine")
            self._refine_thread.start()
        if self._spk_enabled:
            self._spk_thread = threading.Thread(
                target=self._speaker_worker, daemon=True, name="caption-spk")
            self._spk_thread.start()
        if self._review_enabled:
            self._review_thread = threading.Thread(
                target=self._review_worker, daemon=True, name="caption-review")
            self._review_thread.start()
        _log("CAPTION", f"engine start refine={self._refine_enabled}")

    def stop(self):
        """Shut down the workers without making the caller wait on them.

        The joins are budgeted per role rather than a flat 5 s each. Five
        threads at 5 s meant a stop could block its caller for 25 s, and this
        runs on the Qt thread — every stop risked a visibly frozen window.

        The ASR thread keeps a real budget because it is the one sharing
        mutable state with the NEXT session: the streaming recognizer is
        cached across sessions, and audio from two sessions interleaved into
        one decoder stream corrupts recognition rather than merely delaying
        it. It exits within one pacer interval, so this rarely waits.

        The rest are abandoned after a token wait. They are daemon threads
        that can be deep inside an uninterruptible call — a review batch is a
        measured 62 s median — and no amount of waiting helps. Their late
        events are harmless because the caller gates events by session (see
        `_RecorderState.start_recording`); what is left is logged so a
        survivor is visible rather than mysterious.
        """
        self._running = False
        global _model_download_hook
        if _model_download_hook == self._on_download_progress:
            _model_download_hook = None
        self._mt_queue.put(None)
        self._refine_queue.put(None)
        self._spk_queue.put(None)
        survivors = []
        for t, budget in ((self._asr_thread, _CAPTION_STOP_ASR_TIMEOUT),
                          (self._mt_thread, _CAPTION_STOP_TOKEN_TIMEOUT),
                          (self._refine_thread, _CAPTION_STOP_TOKEN_TIMEOUT),
                          (self._spk_thread, _CAPTION_STOP_TOKEN_TIMEOUT),
                          (self._review_thread, _CAPTION_STOP_TOKEN_TIMEOUT)):
            if t is None:
                continue
            t.join(timeout=budget)
            if t.is_alive():
                survivors.append(t.name)
        self._asr_thread = self._mt_thread = self._refine_thread = None
        self._spk_thread = self._review_thread = None
        self._emit(type="status", state="stopped")
        if survivors:
            _log("CAPTION", f"engine stopped; still finishing: "
                            f"{', '.join(survivors)} (events now ignored)")
        else:
            _log("CAPTION", "engine stopped")

    # ── backend selection (overridable in tests) ──
    def _stt_funasr_cfg(self) -> dict:
        return _deep_merge(
            DEFAULT_CONFIG["stt"], self.cfg.get("stt", {})).get("funasr", {})

    def _load_asr_backend(self):
        # Endpoint rules are baked into the recognizer at construction, so they
        # belong in the cache key — otherwise an A/B run in one process would
        # silently reuse the first set of thresholds.
        # The model is part of the key for the same reason: switching
        # `language` between sessions must load the other recognizer.
        ep = _caption_endpoint_rules(self._lc)
        model = (self._lc.get("asr_model_dir") or "").strip() \
            or _caption_asr_model_url(self._lc)
        key = ("asr", model) + tuple(sorted(ep.items()))
        backend = _caption_backend_cache.get(key)
        if backend is not None:
            backend.reset_session(self._emit_partial, self._finalize_segment)
            return backend
        backend = _SherpaCaptionASR(
            self._lc, self._emit_partial, self._finalize_segment,
            hotword=self._stt_funasr_cfg().get("hotword", ""),
            phrases=self._stt_funasr_cfg().get("hotword_phrases") or [])
        _caption_backend_cache[key] = backend
        return backend

    def _load_mt_backend(self):
        provider = (self._lc.get("mt_provider") or "default").strip().lower()
        # The glossary matches terms as literal substrings, so a phrase works
        # there as-is; join them back into the space-separated form the
        # backend expects, quoting nothing — `set_hotword` splits, so phrases
        # are passed through the dedicated argument instead.
        _stt = self._stt_funasr_cfg()
        hotword = _stt.get("hotword", "")
        phrases = _stt.get("hotword_phrases") or []
        if provider == "qwen":
            backend = _caption_backend_cache.get(("mt", "qwen"))
            if backend is not None:
                # May have grown since caching — phrases included.
                backend.set_hotword(hotword, phrases)
                return backend
            try:
                backend = _QwenCaptionMT(self.cfg, self._lc, hotword=hotword,
                                         phrases=phrases)
                _caption_backend_cache[("mt", "qwen")] = backend
                return backend
            except Exception as e:
                _log("CAPTION",
                     f"qwen MT unavailable, falling back to opus-mt: "
                     f"{type(e).__name__}: {e}")
        if provider in ("hymt", "hy-mt"):
            backend = _caption_backend_cache.get(("mt", "hymt"))
            if backend is not None:
                backend.set_hotword(hotword, phrases)
                return backend
            try:
                backend = _HYMTCaptionMT(self.cfg, self._lc, hotword=hotword,
                                         phrases=phrases)
                _caption_backend_cache[("mt", "hymt")] = backend
                return backend
            except Exception as e:
                _log("CAPTION",
                     f"hymt MT unavailable, falling back to opus-mt: "
                     f"{type(e).__name__}: {e}")
        # marian / nllb pin the MT model independently of the ASR mode. That
        # combination matters: fast mode's bilingual streaming ASR is the
        # better English recognizer, but on domain terminology the two MT
        # models trade wins — measured on real meeting lines, NLLB kept `PoC`
        # and `包裹` where opus-mt produced 「钻石交易市场」and 「土地」, while
        # opus-mt kept `RFP` where NLLB dropped a letter. NLLB also costs
        # 760–1200 ms per line against opus-mt's 120–150 ms. No default is
        # right for everyone, hence the knob.
        want = "nllb" if provider == "nllb" else "marian"
        key = ("mt", want)
        backend = _caption_backend_cache.get(key)
        if backend is None:
            backend = (
                _MarianCaptionMT(self._lc) if want == "marian"
                else _NLLBCaptionMT(self._lc)
            )
            _caption_backend_cache[key] = backend
        return backend

    # ── workers ──
    def _announce_downloads(self) -> None:
        """Tell the UI which models this session is about to download (and
        their size) before the load that would otherwise just look stuck."""
        try:
            missing = _models_missing_for_captions(self.cfg, self._lc)
        except Exception as e:   # a heads-up, never a reason to fail
            _log("CAPTION", f"download check: {type(e).__name__}: {e}")
            return
        if missing:
            _log("CAPTION", f"models to download: {missing}")
            self._emit(type="download", models=[list(m) for m in missing])

    def _asr_worker(self):
        self._emit(type="status", state="loading")
        self._announce_downloads()
        try:
            backend = self._load_asr_backend()
        except Exception as e:
            _log("ERR", f"caption asr load: {type(e).__name__}: {e}")
            self._emit(type="error", message=str(e))
            self._running = False
            return
        self.asr_backend = backend   # read by `captions` for decode stats
        self._emit(type="status", state="ready")
        try:
            while self._running:
                time.sleep(_CAPTION_PACER_INTERVAL)
                lang, self._lang_request = self._lang_request, None
                if lang:
                    backend = self._switch_asr_language(backend, lang)
                chunk = self._drain_mixed()
                try:
                    backend.accept(chunk)
                except Exception as e:
                    _log("ERR", f"caption asr step: {type(e).__name__}: {e}")
        finally:
            try:
                backend.flush()
            except Exception as e:
                _log("CAPTION", f"asr flush: {type(e).__name__}: {e}")

    def set_language(self, lang: str) -> None:
        """Switch the streaming recognizer mid-session ("en" / "zh").

        Only records the request: the ASR thread owns the recognizer and
        performs the swap between decode steps, so no lock is held around a
        model load. Audio keeps accumulating in the per-source ring buffers
        meanwhile (`_CAPTION_RING_SECONDS`), so nothing said during the swap
        is lost — it is decoded by the new model once it is ready.
        """
        lang = (lang or "").strip().lower()
        if lang in _CAPTION_LANGUAGES and lang != _caption_language(self._lc):
            self._lang_request = lang

    def _switch_asr_language(self, backend, lang: str):
        """Finalize the line in flight with the OLD model, then swap. Returns
        the backend to keep using — the old one if the new model fails to
        load, so a bad switch costs the switch, not the captions."""
        try:
            backend.flush()
        except Exception as e:
            _log("CAPTION", f"asr flush before switch: {type(e).__name__}: {e}")
        old = self._lc.get("language")
        self._lc["language"] = lang
        self._emit(type="status", state="loading")
        self._announce_downloads()
        t0 = time.time()
        try:
            new = self._load_asr_backend()
        except Exception as e:
            _log("ERR", f"caption language switch to {lang}: {type(e).__name__}: {e}")
            self._lc["language"] = old
            self._emit(type="error", message=str(e))
            return backend
        self.asr_backend = new
        # Refine re-decodes with a Chinese model: on for zh, off for en (the
        # reason it is session-level, not per-line, is in __init__).
        self._refine_enabled = (bool(self._lc.get("refine", True)) and lang == "zh")
        if self._refine_enabled and not (
                self._refine_thread and self._refine_thread.is_alive()):
            self._refine_thread = threading.Thread(
                target=self._refine_worker, daemon=True, name="caption-refine")
            self._refine_thread.start()
        self._emit(type="status", state="ready")
        _log("CAPTION", f"language switched {old} -> {lang} in {time.time() - t0:.1f}s "
                        f"refine={self._refine_enabled}")
        return new

    def _mt_worker(self):
        backend = None

        def _ensure_backend():
            nonlocal backend
            if backend is None:
                try:
                    backend = self._load_mt_backend()
                    self.mt_name = type(backend).__name__
                except Exception as e:
                    _log("ERR", f"caption mt load: {type(e).__name__}: {e}")
                    self._emit(type="error", message=str(e))
                    backend = False  # sentinel: don't retry every segment
            return backend

        # Preload so the first finalized line doesn't pay model-load latency —
        # unless this session doesn't translate, which then never loads the
        # ~1.1 GB model at all. A later switch to a target loads it lazily.
        if _caption_mt_active(self._lc):
            _ensure_backend()
        last_partial = ""
        last_partial_at = 0.0
        partial_on = bool(self._lc.get("partial_mt", True))
        min_interval = max(0, int(self._lc.get(
            "partial_mt_min_interval_ms", _MT_PARTIAL_MIN_INTERVAL_MS))) / 1000.0
        min_chars = max(0, int(self._lc.get(
            "partial_mt_min_chars", _MT_PARTIAL_MIN_CHARS)))
        while True:
            try:
                item = self._mt_queue.get(timeout=0.25)
            except queue.Empty:
                # Idle tick: opportunistically translate the in-flight
                # partial so English shows up before the line finalizes.
                # Paused for a while after a slow PARTIAL call
                # (`_mt_partial_cooldown`): a partial in flight delays the next
                # finalized line by its own duration, so that — not the fix
                # path's cost — is the right thing to gate on. Gating on the
                # shared last-call time would let the grammar-constrained fix
                # call (~1.8 s) disable partial translation outright.
                if (not partial_on or not self._running
                        or not _caption_mt_active(self._lc)):
                    continue
                if time.time() < self._mt_partial_resume_at:
                    continue
                with self._partial_lock:
                    text = self._partial_pending
                if not _caption_mt_wanted(text, self._lc):
                    continue
                if (text and text != last_partial and len(text) >= 6
                        and _ensure_backend()
                        and _mt_partial_due(text, last_partial,
                                            time.time() - last_partial_at,
                                            min_interval, min_chars)):
                    last_partial = text
                    last_partial_at = time.time()
                    try:
                        t0 = time.time()
                        out = self._translate_units(backend, text)
                        self._mt_partial_secs = time.time() - t0
                        self._mt_partial_resume_at = (
                            time.time() + _mt_partial_cooldown(self._mt_partial_secs))
                        self._emit(type="partial_translation", text=out)
                    except Exception as e:
                        _log("ERR", f"caption partial translate: "
                                    f"{type(e).__name__}: {e}")
                continue
            if item is None:
                break
            with self._mt_lock:
                text = self._mt_texts.get(item, "")
            if not text or self._mt_done.get(item) == text:
                continue  # superseded duplicate or nothing to do
            if not _caption_mt_wanted(text, self._lc):
                # Target changed while this line waited in the queue.
                self._mt_done[item] = text
                self._emit(type="translation", id=item, text="", skipped=True)
                continue
            if not _ensure_backend():
                continue
            try:
                t0 = time.time()
                fix = getattr(backend, "correct_and_translate", None)
                if fix is not None:
                    # Combined ASR-correction + translation (qwen backend).
                    # The corrected line replaces the caption via the same
                    # `refined` event the FunASR refine pass uses; if that
                    # pass later re-queues this id with new text, the
                    # coalescing above simply corrects it again.
                    fixed, out = fix(text, list(self._mt_context))
                    corrected = bool(fixed) and fixed != text
                    if corrected:
                        self._emit(type="refined", id=item, text=fixed)
                    self._mt_context.append(fixed or text)
                else:
                    corrected = False
                    out = self._translate_units(backend, text, final=True)
                self._mt_last_secs = time.time() - t0
                self.mt_final_secs += self._mt_last_secs
                self.mt_final_count += 1
                self._mt_done[item] = text
                out = _collapse_mt_repeats(out)
                self._emit(type="translation", id=item, text=out)
                self._review_record_translation(item, out)
                _log("CAPTION",
                     f"mt seg={item} took={self._mt_last_secs:.2f}s "
                     f"corrected={corrected} out_chars={len(out or '')}")
            except Exception as e:
                _log("ERR", f"caption translate: {type(e).__name__}: {e}")

    def _translate_units(self, backend, text: str, final: bool = False) -> str:
        """Translate `text`, sentence by sentence when splitting is on.

        Finished sentences are cached, so while a line is still being spoken
        each partial refresh pays only for the unfinished tail, and the final
        mostly reuses translations the partials already produced. Splitting
        also keeps every model call short: opus-mt silently dropped the
        second half of 9 of 25 long Nemotron lines when given whole lines.
        A contextual backend (`context_lines` > 0) gets the preceding
        sentences — earlier units of this line, then earlier lines.
        """
        n_ctx = int(getattr(backend, "context_lines", 0) or 0)
        units = _split_caption_sentences(text) if self._mt_split else [text]
        if not units:
            return ""
        outs = []
        for i, unit in enumerate(units):
            complete = _caption_unit_complete(unit) or (final and i == len(units) - 1)
            cached = self._mt_unit_cache.get(unit)
            if cached is not None:
                self.mt_unit_hits += 1
                self._mt_unit_cache.move_to_end(unit)
                outs.append(cached)
                continue
            if n_ctx:
                ctx = (list(self._mt_prev_units) + units[:i])[-n_ctx:]
                out = backend.translate(unit, context=ctx)
            else:
                out = backend.translate(unit)
            out = _collapse_mt_repeats(out)
            self.mt_unit_calls += 1
            if complete:
                self._mt_unit_cache[unit] = out
                while len(self._mt_unit_cache) > 400:
                    self._mt_unit_cache.popitem(last=False)
            outs.append(out)
        if final:
            self._mt_prev_units.extend(units)
        return _join_caption_texts(outs)

    def _next_review_window(self) -> "list[dict]":
        """The last `window_lines` buffered rows, or [] if it isn't time yet.

        Deliberately NON-destructive: rows stay in the buffer so the window can
        slide over them again with more following context. A row therefore
        leaves review by ageing out of the window, not by being consumed —
        which also means the old requeue-on-omission path is gone: a line the
        model skipped is simply in the next two windows anyway.
        """
        now = time.time()
        with self._review_lock:
            if not self._review_buffer:
                return []
            ready = self._review_pending >= self._review_trigger
            idle = (self._review_pending > 0
                    and now - self._review_last_arrival >= self._review_idle_flush)
            if not (ready or idle):
                return []
            self._review_pending = 0
            size = min(self._review_window, self._review_max_lines)
            # Copy: the worker reads these outside the lock while the ASR
            # thread may still be rewriting row["text"] via refine.
            return [dict(r) for r in self._review_buffer[-size:]]

    def _review_llm(self, prompt: str) -> str:
        """Overridable in tests. Uses the transcript-polish provider, i.e.
        the same big model whose offline output is visibly better than
        anything the realtime path can produce."""
        provider = self._review_provider or self.cfg.get(
            "polish_provider", "codex_proxy")
        return _llm_run(prompt, provider, self.cfg, "字幕复核")

    def _review_worker(self):
        """Re-check the last `window_lines` every `trigger_lines` new lines.

        Runs on its own thread and never touches the realtime path. Failure is
        swallowed — the captions simply stay as they were.

        **Single-threaded on purpose.** Parallel calls do scale (measured: 3
        serial `claude -p` calls 29.6 s vs 3 concurrent 14.0 s, a 2.1x), but
        concurrency breaks the two things this pass exists for:
          1. `{context}` carries the SETTLED text of already-corrected lines,
             which is what stops batch N+1 undoing batch N's terminology. A
             concurrent batch dispatches before the previous one has returned,
             so it sees nothing.
          2. Windows overlap by design, so two in-flight calls would rewrite
             the same row and the pane would show whichever landed last —
             non-deterministic churn on lines the user has already read.
        And economically a bigger window always beats more threads: the
        14.7 s fixed cost is paid per CALL, so threads just pay it more often.
        """
        while self._running:
            time.sleep(0.5)
            batch = self._next_review_window()
            if not batch:
                continue
            try:
                t0 = time.time()
                batch_ids = {r["id"] for r in batch}
                with self._review_lock:
                    # Exclude anything that is ALSO in this window. Windows
                    # overlap, so a settled line is usually still in the batch
                    # — sending it in both sections shows the model the same
                    # sentence twice, once as "settled, don't touch" and once
                    # as "please correct", which is both wasteful and an
                    # invitation to treat the repetition as real.
                    context = [r for r in self._review_context.values()
                               if r["id"] not in batch_ids]
                prompt = (
                    _resolve_prompt(self.cfg, "caption_review")
                    .replace("{hotwords}",
                             _cfg_hotword(self.cfg) or "（无）")
                    .replace("{context}", _format_caption_review_context(
                        context, self._review_context_lines))
                    .replace("{lines}", _format_caption_review_lines(batch))
                )
                fixes = _parse_caption_review(self._review_llm(prompt), batch)
                changed, dst_changed, missed, settled = 0, 0, [], []
                for row in batch:
                    got = fixes.get(row["id"])
                    if not got:
                        # Absent from the reply. Nothing to do — the row is
                        # still in the buffer and the next window covers it.
                        missed.append(row)
                        continue
                    text, dst = got
                    # Every rewrite is logged with its before/after, one line
                    # each, so a session can be audited after the fact: this
                    # pass silently changes lines the user already read, and
                    # aggregate counts alone make that unverifiable.
                    if text != row["text"]:
                        self._emit(type="refined", id=row["id"], text=text)
                        changed += 1
                        _log("CAPTION",
                             f"review seg={row['id']} src: "
                             f"{_review_log_text(row['text'])} → "
                             f"{_review_log_text(text)}")
                    if not _caption_mt_wanted(text, self._lc):
                        dst = ""  # the model translates every row regardless
                    if dst and dst != row["dst"]:
                        self._emit(type="translation", id=row["id"], text=dst)
                        dst_changed += 1
                        _log("CAPTION",
                             f"review seg={row['id']} dst: "
                             f"{_review_log_text(row['dst'])} → "
                             f"{_review_log_text(dst)}")
                    # Settled state feeds the next batch's read-only context,
                    # so terminology decided here carries forward.
                    settled.append({"id": row["id"], "text": text,
                                    "dst": dst or row["dst"]})
                if settled:
                    with self._review_lock:
                        for row in settled:
                            # pop-then-set moves a re-settled line to the end
                            # instead of leaving a stale copy behind.
                            self._review_context.pop(row["id"], None)
                            self._review_context[row["id"]] = row
                        while len(self._review_context) > self._review_context_lines:
                            self._review_context.pop(
                                next(iter(self._review_context)))
                        # Write the correction back into the BUFFER, so the
                        # next (overlapping) window sends the settled text
                        # rather than the original. Without this, every
                        # window would re-apply the same rewrite and the
                        # audit log would repeat it 3 times per line — and a
                        # genuinely oscillating line would be invisible among
                        # the noise.
                        by_id = {r["id"]: r for r in settled}
                        for row in self._review_buffer:
                            fixed = by_id.get(row["id"])
                            if fixed:
                                row["text"] = fixed["text"]
                                if fixed["dst"]:
                                    row["dst"] = fixed["dst"]
                _log("CAPTION",
                     f"review window={len(batch)} "
                     f"seg={batch[0]['id']}..{batch[-1]['id']} "
                     f"parsed={len(fixes)} src_changed={changed} "
                     f"dst_changed={dst_changed} missed={len(missed)} "
                     f"took={time.time() - t0:.1f}s")
            except Exception as e:
                _log("ERR", f"caption review: {type(e).__name__}: {e}")

    def _load_speaker_backend(self):
        return _CaptionSpeakerId(self._spk_model_id)

    def _speaker_worker(self):
        """Voice-print identification for finalized segments.

        Emits `speaker` events carrying the display number and whether this
        speaker is the local one, so the pane can relabel a line from the
        channel-based guess (`[对方]`) to the actual person (`[说话人2]`).
        Failure is non-fatal: the label just stays at whatever role said.
        """
        backend = None
        while True:
            item = self._spk_queue.get()
            if item is None:
                break
            if backend is None:
                try:
                    backend = self._load_speaker_backend()
                except Exception as e:
                    _log("ERR", f"caption speaker id load: "
                                f"{type(e).__name__}: {e}")
                    backend = False   # sentinel: off for this session
            if not backend:
                continue
            sid, audio, role = item
            try:
                t0 = time.time()
                emb = backend.embed(audio)
                if emb is None or emb.size == 0:
                    continue
                idx = self._spk_clusterer.assign(emb, role)
                if idx < 0:
                    continue
                took = time.time() - t0
                num = self._spk_clusterer.display_number(idx)
                if num is None:
                    # Unproven voice: hold the segment instead of minting a
                    # 说话人N for what may be a cough. If a second segment
                    # joins this cluster the held ids get tagged then, so a
                    # real speaker loses only the delay, not the label.
                    self._spk_pending.setdefault(idx, []).append(sid)
                    _log("CAPTION",
                         f"speaker seg={sid} cluster={idx} n=pending "
                         f"(seen={self._spk_clusterer.segment_count(idx)}/"
                         f"{self._spk_clusterer.min_segments}) role={role} "
                         f"took={took:.2f}s")
                    continue
                side = self._spk_clusterer.majority_side(idx)
                held = self._spk_pending.pop(idx, [])
                for old in held:
                    self._emit(type="speaker", id=old, speaker=num, side=side)
                self._emit(type="speaker", id=sid, speaker=num, side=side)
                _log("CAPTION",
                     f"speaker seg={sid} cluster={idx} n={num} side={side} "
                     f"role={role} took={took:.2f}s"
                     + (f" backfilled={held}" if held else ""))
            except Exception as e:
                _log("ERR", f"caption speaker id: {type(e).__name__}: {e}")

    def _load_refine_backend(self):
        stt = self._stt_funasr_cfg()
        key = (
            stt.get("model", "paraformer-zh"),
            stt.get("vad_model", "fsmn-vad"),
            stt.get("punc_model", "ct-punc"),
        )
        if key not in _funasr_model_cache:
            _funasr_model_cache[key] = _load_funasr_automodel(*key)
        return _funasr_model_cache[key]

    def _refine_worker(self):
        """Fast-mode second pass: re-decode finalized segment audio with the
        offline FunASR stack (same cached models as the batch pipeline) and
        replace the caption line + its translation when the text improves."""
        model = None
        while True:
            item = self._refine_queue.get()
            if item is None:
                break
            if model is None:
                try:
                    model = self._load_refine_backend()
                except Exception as e:
                    _log("ERR", f"caption refine load: {type(e).__name__}: {e}")
                    model = False  # sentinel: refinement off for this session
            if not model:
                continue
            sid, audio, before = item
            try:
                _s = self._stt_funasr_cfg()
                # Same model and same parameter as the offline transcribe
                # path, so the same filter applies.
                hw = _funasr_hotword(
                    _s.get("hotword") or "",
                    int(_s.get("hotword_common_cutoff", 1000))).strip()
                kwargs = {"hotword": hw} if hw else {}
                t0 = time.time()
                with _QuietCapture("CAPTION"):
                    res = model.generate(input=audio, batch_size_s=60, **kwargs)
                text = (res[0].get("text") or "").strip() if res else ""
                text = _caption_tidy_zh(text)
                # One line per segment quantifies what the pass actually buys:
                # `changed=False` runs are pure cost, so a session's ratio tells
                # you whether refine is worth its ~1.2 s and RAM.
                _log("CAPTION",
                     f"refine seg={sid} took={time.time() - t0:.2f}s "
                     f"chars={len(before)}→{len(text)} "
                     f"changed={bool(text) and text != before}")
                if text:
                    self._emit(type="refined", id=sid, text=text)
                    self._review_record(sid, text)
                    # Re-queue under the same id: coalescing in _mt_worker
                    # drops the original translation if it hasn't run yet.
                    self._queue_translation(sid, text)
            except Exception as e:
                _log("ERR", f"caption refine: {type(e).__name__}: {e}")


# ── 转写 ──────────────────────────────────────────────────────────────────────

def transcribe(audio_path: Path, provider: str, cfg: dict, on_progress=None, on_chunk_done=None) -> str:
    stt_cfgs = _deep_merge(DEFAULT_CONFIG["stt"], cfg.get("stt", {}))
    pcfg = stt_cfgs.get(provider)
    if pcfg is None:
        print(f"[错误] 未知转写 provider '{provider}'，请在 config stt 中配置")
        sys.exit(1)

    print(f"[转写] 使用 {provider} 转写 {audio_path.name} ...")
    if provider == "funasr":
        return _transcribe_funasr(audio_path, pcfg, on_progress=on_progress, on_chunk_done=on_chunk_done)
    elif provider == "openai":
        return _transcribe_openai(audio_path, pcfg)
    elif provider == "gemini":
        return _transcribe_gemini(audio_path, pcfg)
    else:
        print(f"[错误] 不支持的转写 provider: {provider}")
        sys.exit(1)


def _transcribe_funasr(audio_path: Path, pcfg: dict, on_progress=None, on_chunk_done=None) -> str:
    import concurrent.futures, tempfile

    asr_model   = pcfg.get("model", "paraformer-zh")
    vad_model   = pcfg.get("vad_model", "fsmn-vad")
    punc_model  = pcfg.get("punc_model", "ct-punc")
    spk_model   = (pcfg.get("spk_model") or "").strip()
    # Filtered, not the raw list: English terms are measurably inert for
    # SeACo biasing and everyday CJK words measurably harmful. See
    # `_funasr_hotword`. The LLM prompts still get the full list.
    hotword     = _funasr_hotword(pcfg.get("hotword", ""),
                                  int(pcfg.get("hotword_common_cutoff", 1000)))
    missing = _dedupe_models(_funasr_model_missing(n) for n in
                             (asr_model, vad_model, punc_model, spk_model))
    if missing:
        notice = _model_download_notice(missing, "transcribe")
        _log("STT", f"models to download: {missing}")
        print(notice, flush=True)
    chunk_secs       = int(pcfg.get("chunk_secs", 300))
    _workers_cfg     = int(pcfg.get("workers", 0))
    max_workers      = _workers_cfg if _workers_cfg > 0 else max(6, (os.cpu_count() or 4) // 2)
    _log(
        "STT",
        f"funasr concurrency: workers={max_workers} "
        f"(source={'config' if _workers_cfg > 0 else 'auto'}, "
        f"config_value={_workers_cfg}, cpu_count={os.cpu_count()}) "
        f"chunk_secs={chunk_secs}",
    )

    with wave.open(str(audio_path), "rb") as wf:
        total_frames = wf.getnframes()
        framerate    = wf.getframerate()
        n_channels   = wf.getnchannels()
        sampwidth    = wf.getsampwidth()
    total_secs = total_frames / framerate

    def _load_model():
        key = _funasr_cache_key(asr_model, vad_model, punc_model, spk_model)
        if key not in _funasr_model_cache:
            _funasr_model_cache[key] = _load_funasr_automodel(
                asr_model, vad_model, punc_model, spk_model,
            )
        return _funasr_model_cache[key]

    def _format(items, offset_s=0.0):
        """Speaker-labelled lines when diarization is on, plain otherwise."""
        if not spk_model:
            return _items_to_lines(items, offset_s)
        lines = _spk_lines(items, offset_s)
        if lines:
            return lines
        _log("WARN", f"spk_model='{spk_model}' produced no sentence_info; "
                     f"falling back to unlabelled lines")
        return _items_to_lines(items, offset_s)

    def _items_to_lines(items, offset_s=0.0):
        """Turn FunASR's generate() output into [HH.Hs] prefixed lines. Defensive:
        FunASR's timestamp shape varies across versions / punc-model paths
        (list-of-pairs, numpy array, mixed punctuation tokens with no timestamp),
        so any unexpected shape just drops the timestamp prefix instead of
        crashing the whole transcription pipeline.
        """
        lines = []
        if not items:
            return lines
        for item in items:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            start_s = None
            ts = item.get("timestamp")
            try:
                if ts is not None and len(ts) > 0:
                    first = ts[0]
                    if first is not None and len(first) > 0:
                        start_s = float(first[0]) / 1000.0 + offset_s
            except (TypeError, ValueError, IndexError):
                start_s = None
            if start_s is not None:
                lines.append(f"[{start_s:05.1f}s] {text}")
            else:
                lines.append(text)
        return lines

    # Diarization forces the serial path: cam++ clusters voices per generate()
    # call, so chunk 2's 说话人1 is a different person from chunk 1's. Chunked
    # labels would be worse than none — the notes LLM would merge two people
    # into one. The cost is real (no 6-way parallelism), so it's logged and
    # printed, and the whole feature stays opt-in via stt.funasr.spk_model.
    diarize_serial = bool(spk_model) and chunk_secs > 0 and total_secs > chunk_secs
    if diarize_serial:
        _log("STT", f"diarization on (spk_model='{spk_model}'): forcing serial "
                    f"single-pass over {total_secs / 60:.1f} min "
                    f"(chunk_secs={chunk_secs} ignored) to keep speaker ids "
                    f"consistent across the recording")
        print(f"[转写] 已开启说话人区分（{spk_model}）：为保证说话人编号全程一致，"
              f"本次不分块并发，{total_secs / 60:.1f} 分钟录音将单趟转写，耗时明显变长")

    # ── 短录音 / 说话人区分：直接串行转写 ────────────────────────────────────
    if chunk_secs <= 0 or total_secs <= chunk_secs or diarize_serial:
        print(f"[转写] 加载 FunASR {asr_model}（首次运行会自动下载模型）...")
        m = _load_model()
        if on_progress:
            on_progress(10)
        print(f"[转写] 开始转写 {audio_path.name} ...")
        kwargs: dict = dict(input=str(audio_path), batch_size_s=300)
        if hotword:
            kwargs["hotword"] = hotword
        # Capture FunASR's tqdm bars and timing dicts into the log file only
        # — the console stays clean and the user sees only our [转写]/[校对]/[纪要] lines.
        with _QuietCapture("STT"):
            results = m.generate(**kwargs)
        if on_progress:
            on_progress(38)
        result_text = "\n".join(_format(results))
        if on_chunk_done:
            on_chunk_done(result_text, 0)
        return result_text

    # ── 长录音：分块并发转写 ──────────────────────────────────────────────────
    n_chunks       = math.ceil(total_secs / chunk_secs)
    actual_workers = min(max_workers, n_chunks)
    chunk_label = f"{chunk_secs // 60} 分钟" if chunk_secs >= 60 else f"{chunk_secs} 秒"
    print(
        f"[转写] 录音时长 {total_secs / 60:.1f} 分钟，分 {n_chunks} 块并发转写"
        f"（每块 {chunk_label}，并发 {actual_workers}）"
        f"，加载 FunASR {asr_model}..."
    )

    m = _load_model()

    def _run_chunk(args):
        chunk_path_str, offset_s, idx = args
        kwargs: dict = dict(input=chunk_path_str, batch_size_s=300)
        if hotword:
            kwargs["hotword"] = hotword
        # Per-chunk failure is non-fatal — one bad chunk shouldn't sacrifice the
        # other 10 chunks of a 50-minute recording. The error is logged and the
        # chunk's lines come back as an empty list.
        try:
            with _QuietCapture("STT"):
                items = m.generate(**kwargs)
            return idx, _format(items, offset_s)
        except Exception as e:
            import traceback
            _log("ERR", f"funasr chunk {idx + 1} failed: {type(e).__name__}: {e}")
            _log("ERR", "traceback:\n" + traceback.format_exc())
            print(f"[转写] 第 {idx + 1} 块失败: {e}", file=sys.stderr)
            return idx, [f"[块{idx + 1}失败: {e}]"]

    with tempfile.TemporaryDirectory(prefix="meetingscribe_") as tmpdir:
        chunk_args = []
        with wave.open(str(audio_path), "rb") as wf:
            for i in range(n_chunks):
                start_f = int(i * chunk_secs * framerate)
                end_f   = min(int((i + 1) * chunk_secs * framerate), total_frames)
                wf.setpos(start_f)
                chunk_data = wf.readframes(end_f - start_f)
                chunk_path = Path(tmpdir) / f"chunk_{i:04d}.wav"
                with wave.open(str(chunk_path), "wb") as cw:
                    cw.setnchannels(n_channels)
                    cw.setsampwidth(sampwidth)
                    cw.setframerate(framerate)
                    cw.writeframes(chunk_data)
                chunk_args.append((str(chunk_path), float(i * chunk_secs), i))

        chunk_results = [None] * n_chunks
        done_count = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=actual_workers) as executor:
            futures = {executor.submit(_run_chunk, args): args[2] for args in chunk_args}
            for future in concurrent.futures.as_completed(futures):
                idx, lines = future.result()
                chunk_results[idx] = lines
                done_count += 1
                print(f"[转写] 第 {idx + 1}/{n_chunks} 块完成")
                if on_progress:
                    on_progress(5 + int(done_count / n_chunks * 33))
                if on_chunk_done:
                    on_chunk_done("\n".join(lines), idx)

    all_lines: list[str] = []
    for chunk_lines in chunk_results:
        if chunk_lines:
            all_lines.extend(chunk_lines)
    return "\n".join(all_lines)


def _transcribe_openai(audio_path: Path, pcfg: dict) -> str:
    import urllib.request, urllib.error, json as _json, uuid

    api_key = pcfg.get("api_key", "")
    model = pcfg.get("model", "whisper-1")
    url = pcfg.get("base_url", "https://api.openai.com/v1").rstrip("/") + "/audio/transcriptions"
    boundary = "----Boundary" + uuid.uuid4().hex

    with open(audio_path, "rb") as f:
        audio_data = f.read()

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="model"\r\n\r\n'
        f"{model}\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="response_format"\r\n\r\ntext\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{audio_path.name}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode() + audio_data + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(url, data=body, headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    })
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return resp.read().decode().strip()
    except urllib.error.HTTPError as e:
        print(f"[错误] OpenAI STT HTTP {e.code}: {e.read().decode()}")
        sys.exit(1)
    except urllib.error.URLError as e:
        if isinstance(e.reason, (TimeoutError, OSError)) and "timed out" in str(e.reason).lower():
            print("[错误] OpenAI STT 请求超时，录音文件可能过大")
        else:
            print(f"[错误] OpenAI STT 网络错误: {e.reason}")
        sys.exit(1)


def _transcribe_gemini(audio_path: Path, pcfg: dict) -> str:
    import base64, urllib.request, urllib.error, json as _json

    api_key = pcfg.get("api_key", "")
    model = pcfg.get("model", "gemini-2.0-flash")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models"
        f"/{model}:generateContent?key={api_key}"
    )
    with open(audio_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode()

    payload = _json.dumps({
        "contents": [{
            "parts": [
                {"inline_data": {"mime_type": "audio/wav", "data": audio_b64}},
                {"text": "请将这段音频完整转写为文字。直接输出转写内容，不要添加任何解释。"},
            ]
        }]
    }).encode()

    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = _json.loads(resp.read())
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except urllib.error.HTTPError as e:
        print(f"[错误] Gemini STT HTTP {e.code}: {e.read().decode()}")
        sys.exit(1)
    except urllib.error.URLError as e:
        if isinstance(e.reason, (TimeoutError, OSError)) and "timed out" in str(e.reason).lower():
            print("[错误] Gemini STT 请求超时，录音文件可能过大")
        else:
            print(f"[错误] Gemini STT 网络错误: {e.reason}")
        sys.exit(1)
    except (ValueError, KeyError, IndexError) as e:
        print(f"[错误] Gemini STT 返回格式异常: {e}")
        sys.exit(1)


# Prompts moved to module-top `_PROMPT_DEFAULTS` / `DEFAULT_CONFIG["prompts"]`.
# Resolution happens via `_resolve_prompt(cfg, mode, key)` — see top of file.


# ── Pipeline cancellation primitives ─────────────────────────────────────────
#
# The GUI's "停止任务" button needs to truly interrupt the active pipeline (not
# just hide the front-end progress). Cancellation is cooperative:
#
#   * `_PIPELINE_CANCEL` — a module-wide ``threading.Event``. Stage boundaries
#     in `_PipelineWorker.run` plus every LLM helper call `_pipeline_check_
#     cancelled` before doing work; if the event is set they raise
#     `_PipelineCancelled`, which `_PipelineWorker.run` catches and turns into
#     a `cancelled` Qt signal.
#   * `_PIPELINE_POPENS` — every long-running ``subprocess.Popen`` the
#     pipeline spawns (currently just `claude -p …`) is registered here.
#     `_pipeline_kill_popens()` calls ``.kill()`` on each so the subprocess
#     dies immediately instead of waiting for its natural completion.
#
# Only one pipeline runs at a time (the UI disables the action buttons during
# a run), so module-level state is safe. The event is cleared in
# `_PipelineWorker.__init__` so a fresh worker always starts uncancelled.
#
# HTTP-backed providers (`_llm_openai`, `_llm_gemini`) and FunASR's
# `m.generate(...)` are uninterruptible mid-call — the in-flight call has to
# return naturally — but `_pipeline_check_cancelled()` at the next stage
# boundary still short-circuits the rest of the pipeline.

class _PipelineCancelled(RuntimeError):
    """Raised inside `_PipelineWorker.run` when the user clicks 停止任务."""


_PIPELINE_CANCEL = threading.Event()
_PIPELINE_POPENS_LOCK = threading.Lock()
_PIPELINE_POPENS: "list[subprocess.Popen]" = []


def _pipeline_register_popen(p: "subprocess.Popen") -> None:
    with _PIPELINE_POPENS_LOCK:
        _PIPELINE_POPENS.append(p)


def _pipeline_unregister_popen(p: "subprocess.Popen") -> None:
    with _PIPELINE_POPENS_LOCK:
        try:
            _PIPELINE_POPENS.remove(p)
        except ValueError:
            pass


def _pipeline_kill_popens() -> None:
    with _PIPELINE_POPENS_LOCK:
        victims = list(_PIPELINE_POPENS)
    _log("PIPELINE", f"kill_popens: terminating {len(victims)} subprocess(es)")
    for p in victims:
        pid = getattr(p, "pid", None)
        try:
            if sys.platform == "win32":
                # Best-effort: kill the immediate child. Killing the
                # process tree on Windows would need taskkill /T /F /PID,
                # which adds platform-specific complexity we'll defer
                # until a Windows user reports a leak.
                p.kill()
                _log("PIPELINE", f"kill_popens: killed pid={pid} (win)")
            else:
                # SIGKILL the whole process group — `claude` (Node.js) and
                # other CLI wrappers typically fork child processes that
                # do the actual API call; SIGKILL on the immediate child
                # leaves those children orphaned-but-alive (reparented to
                # init), so the "background task" appears to keep running.
                # Requires `start_new_session=True` on the Popen so the
                # child became a new process-group leader.
                try:
                    pgid = os.getpgid(p.pid)
                    os.killpg(pgid, signal.SIGKILL)
                    _log("PIPELINE", f"kill_popens: SIGKILL pgid={pgid} pid={pid}")
                except ProcessLookupError:
                    _log("PIPELINE", f"kill_popens: pid={pid} already exited")
                except PermissionError as e:
                    # killpg can fail if the child re-pgrouped itself
                    # (rare); fall back to a plain kill of the leader.
                    _log("PIPELINE", f"kill_popens: killpg pid={pid} denied ({e}); falling back to plain kill")
                    p.kill()
        except Exception as e:
            _log("PIPELINE", f"kill_popens: error killing pid={pid}: {type(e).__name__}: {e}")


def _pipeline_check_cancelled() -> None:
    if _PIPELINE_CANCEL.is_set():
        raise _PipelineCancelled()


class _LLMCallFailed(Exception):
    """One provider failed in a way another provider might survive.

    Raised instead of exiting the process, so `_llm_run` can walk its fallback
    chain. `kind` is one of `quota` / `model_quota` / `capacity` /
    `timeout` / `error` / `missing`, which is what the log needs to explain
    WHY it switched. `model_quota` is specific to Codex: the selected model's
    usage is exhausted, so another Codex model may still work.
    Cancellation is deliberately NOT one of them: `_PipelineCancelled`
    propagates untouched, because the user pressing 停止任务 must not trigger
    a retry on another provider.
    """

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


# Set by the GUI's `_PipelineWorker` so a provider switch lands in the run-log
# pane, not only in the daily log file. Without it a run served by the fallback
# looks identical to one served by the primary, and the user has no idea which
# model wrote their notes. CLI callers leave it None and read the printed line.
_llm_notify: "callable | None" = None


def _llm_priority(cfg: dict) -> "list[str]":
    raw = cfg.get("llm_priority", DEFAULT_CONFIG.get(
        "llm_priority", ["codex_proxy", "claude"]))
    if isinstance(raw, str):
        raw = raw.split(",")
    if not isinstance(raw, (list, tuple)):
        raw = ["codex_proxy", "claude"]
    result = []
    for name in raw:
        name = str(name).strip()
        if name and name not in result:
            result.append(name)
    return result or ["codex_proxy", "claude"]


def _llm_failover_cooldown_seconds(cfg: dict) -> float:
    try:
        hours = float(cfg.get(
            "llm_failover_cooldown_hours",
            DEFAULT_CONFIG.get("llm_failover_cooldown_hours", 3)))
    except (TypeError, ValueError):
        hours = 3
    return max(0.0, hours * 3600.0)


def _llm_provider_state_load() -> dict:
    try:
        state = json.loads(_LLM_PROVIDER_STATE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError, TypeError):
        return {}
    return state if isinstance(state, dict) else {}


def _llm_provider_state_save(state: dict) -> None:
    try:
        if not state:
            _LLM_PROVIDER_STATE_FILE.unlink(missing_ok=True)
            return
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        tmp = _LLM_PROVIDER_STATE_FILE.with_name(
            _LLM_PROVIDER_STATE_FILE.name + ".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=True), encoding="utf-8")
        os.replace(tmp, _LLM_PROVIDER_STATE_FILE)
    except OSError as e:
        _log("WARN", f"LLM provider state save failed: {type(e).__name__}: {e}")


def _llm_select_provider(provider_name: str, cfg: dict) -> tuple[str, bool]:
    """Return the provider to use and whether this call is a primary probe.

    During the cooldown, the failed primary is skipped. Once it expires,
    exactly one caller gets a short probe lease; concurrent callers continue
    using the fallback until that probe succeeds or renews the cooldown.
    """
    priority = _llm_priority(cfg)
    if len(priority) < 2 or provider_name != priority[0]:
        return provider_name, False
    primary, fallback = priority[0], priority[1]
    now = time.time()
    with _LLM_PROVIDER_STATE_LOCK:
        state = _llm_provider_state_load()
        if state.get("primary") != primary or state.get("fallback") != fallback:
            return provider_name, False
        try:
            cooldown_until = float(state.get("cooldown_until") or 0)
            probe_until = float(state.get("probe_until") or 0)
        except (TypeError, ValueError):
            cooldown_until = probe_until = 0
        if cooldown_until > now or probe_until > now:
            return fallback, False
        # An expired cooldown or probe lease gets one fresh Claude probe.
        state["probe_until"] = now + _LLM_PROVIDER_PROBE_LEASE_SECS
        _llm_provider_state_save(state)
        return provider_name, True


def _llm_mark_primary_failed(provider_name: str, cfg: dict,
                             kind: str) -> None:
    priority = _llm_priority(cfg)
    if len(priority) < 2 or provider_name != priority[0]:
        return
    cooldown = _llm_failover_cooldown_seconds(cfg)
    if cooldown <= 0:
        return
    now = time.time()
    until = now + cooldown
    state = {
        "primary": priority[0],
        "fallback": priority[1],
        "cooldown_until": until,
        "probe_until": 0,
    }
    with _LLM_PROVIDER_STATE_LOCK:
        _llm_provider_state_save(state)
    when = datetime.fromtimestamp(until).strftime("%Y-%m-%d %H:%M:%S")
    _log("LLM", f"{priority[0]} unavailable ({kind}); {priority[1]} "
                  f"priority until {when}")


def _llm_mark_primary_probe_success(provider_name: str, cfg: dict) -> None:
    priority = _llm_priority(cfg)
    if len(priority) < 2 or provider_name != priority[0]:
        return
    with _LLM_PROVIDER_STATE_LOCK:
        state = _llm_provider_state_load()
        if (state.get("primary") == priority[0]
                and state.get("fallback") == priority[1]):
            _llm_provider_state_save({})
    _log("LLM", f"{priority[0]} probe succeeded; restored as primary")


def _llm_provider_chain(provider_name: str, cfg: dict) -> "list[str]":
    """`provider_name` followed by the configured fallbacks, deduped.

    Only text-completion calls go through here. Calendar / Notion has a
    separate chain because Claude MCP and personal Codex use different CLI
    invocation rules.
    """
    chain = [provider_name]
    for name in cfg.get("llm_fallback") or []:
        name = str(name).strip()
        if name and name not in chain:
            chain.append(name)
    return chain


_LLM_PROVIDER_ALIASES = {
    # Configs written before the provider split used `codex` for the proxy
    # command. Keep those configs and CLI flags working.
    "codex": "codex_proxy",
}


def _llm_provider_config(provider_name: str, cfg: dict) -> "dict | None":
    """Resolve one provider config with deep defaults and legacy aliases."""
    requested = str(provider_name or "").strip()
    canonical = _LLM_PROVIDER_ALIASES.get(requested, requested)
    defaults = DEFAULT_CONFIG.get("llm", {}).get(canonical)
    user_llm = (cfg or {}).get("llm") or {}
    if not isinstance(user_llm, dict):
        user_llm = {}
    override = user_llm.get(requested)
    if not isinstance(override, dict):
        override = user_llm.get(canonical)
    if not isinstance(override, dict):
        override = {}
    if not isinstance(defaults, dict):
        # A provider can be added entirely in config.jsonc without changing
        # the built-in defaults.
        return copy.deepcopy(override) if override else None
    return _deep_merge(defaults, override)


def _llm_run(prompt: str, provider_name: str, cfg: dict, label: str) -> str:
    effective_provider, is_probe = _llm_select_provider(provider_name, cfg)
    chain = _llm_provider_chain(effective_provider, cfg)
    problems: "list[str]" = []
    for i, name in enumerate(chain):
        pcfg = _llm_provider_config(name, cfg)
        if pcfg is None:
            problems.append(f"{name}: 未知 provider（config llm 里没有）")
            continue
        # Per-provider timeout, because a fallback should not be allowed to
        # hold a worker for the primary's (deliberately generous) budget.
        timeout = int(pcfg.get("timeout") or 0) or cfg.get(
            "llm_timeout", DEFAULT_CONFIG["llm_timeout"])
        tag = label if i == 0 else f"{label}·{name}"
        try:
            result = _llm_call_one(prompt, name, pcfg, cfg, tag, timeout)
            if is_probe and name == provider_name:
                _llm_mark_primary_probe_success(provider_name, cfg)
            return result
        except _PipelineCancelled:
            raise                      # user cancelled: never fall back
        except _LLMCallFailed as e:
            problems.append(f"{name}: [{e.kind}] {e.message}")
            _log("LLM", f"{tag} failed ({e.kind}): {e.message[:200]}")
            if name == provider_name == _llm_priority(cfg)[0]:
                _llm_mark_primary_failed(provider_name, cfg, e.kind)
            if i + 1 < len(chain):
                nxt = chain[i + 1]
                msg = f"[LLM] {name} 调用失败（{e.kind}），切换到 {nxt} 重试…"
                print(msg)
                _log("LLM", f"falling back {name} → {nxt} for {label}")
                if _llm_notify is not None:
                    try:
                        _llm_notify(msg)
                    except Exception:       # pragma: no cover - UI must not
                        pass                # break the pipeline it observes
    print(f"[错误] 所有 provider 都失败了（{label}）:\n  "
          + "\n  ".join(problems))
    sys.exit(1)


def _llm_call_one(prompt: str, name: str, pcfg: dict, cfg: dict,
                  label: str, timeout: int) -> str:
    ptype = pcfg.get("type", name)
    if ptype == "claude-cli":
        return _llm_claude_cli(prompt, label, timeout, model=pcfg.get("model", ""))
    elif ptype == "codex-cli":
        return _llm_codex_cli(prompt, label, timeout, pcfg)
    elif ptype == "openai":
        return _llm_openai(prompt, pcfg, label, timeout)
    elif ptype == "gemini":
        return _llm_gemini(prompt, pcfg, label, timeout)
    raise _LLMCallFailed("error", f"不支持的 provider type: {ptype}")


def _llm_claude_cli(prompt: str, label: str, timeout: int, model: str = "") -> str:
    # Pre-check before spawning so a cancel that already happened doesn't
    # waste a subprocess startup.
    _pipeline_check_cancelled()
    cmd = ["claude", "-p", prompt]
    if model:
        cmd += ["--model", model]
    popen_kwargs = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        # The prompt is an ARGUMENT; we never write to the child's stdin. Both
        # CLIs also accept a piped prompt, so an inherited stdin that never
        # reaches EOF makes them wait for input forever — measured on codex,
        # see `_llm_codex_cli`. DEVNULL is an immediate EOF.
        "stdin": subprocess.DEVNULL,
        "text": True,
    }
    if sys.platform != "win32":
        # Put the child in its own process group so we can SIGKILL the
        # ENTIRE tree (claude wrapper + Node + any spawned helpers) on
        # cancel. Without this, `proc.kill()` only kills the immediate
        # child, leaving orphan grandchildren that keep talking to the
        # API and produce the "cancel didn't terminate" UX.
        popen_kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except OSError as e:
        # OSError, not FileNotFoundError: a CLI that EXISTS but cannot be
        # executed raises PermissionError, and that escaped as a bare
        # exception — so `_llm_run` never classified it and the fallback never
        # fired, which is precisely the "Claude 不可用" case it exists for.
        # Observed live: npm installed @anthropic-ai/claude-code but the
        # native binary never downloaded, leaving a 0644 stub at
        # bin/claude.exe → `PermissionError: [Errno 13] ... 'claude'`.
        raise _LLMCallFailed(
            "missing", f"无法执行 claude 命令（{type(e).__name__}: {e}）—— "
                       f"Claude Code CLI 未安装、不在 PATH，或存在但没有可执行权限")
    # Register so `_pipeline_kill_popens()` can SIGKILL this process when
    # the user clicks "停止任务" — that's what actually terminates the
    # background task instead of letting it run to completion.
    _pipeline_register_popen(proc)
    # Race guard: if cancel fired in the tiny window between Popen and
    # register, the previous kill_popens pass missed this proc. Kill it
    # now so `communicate()` returns immediately instead of blocking
    # forever on a live child.
    if _PIPELINE_CANCEL.is_set():
        _pipeline_kill_popens()
    try:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise _LLMCallFailed(
                "timeout", f"claude-cli 超时（{timeout}s）；"
                           f"可用 config --set llm_timeout=1800 调大")
    finally:
        _pipeline_unregister_popen(proc)
    # If we got here because cancel killed the subprocess, returncode will
    # be negative (signal); short-circuit before sys.exit so the worker
    # sees a clean `_PipelineCancelled` instead of a generic failure.
    if _PIPELINE_CANCEL.is_set():
        raise _PipelineCancelled()
    if proc.returncode != 0:
        out = (stdout or "").strip()
        err = (stderr or "").strip()
        # Usage exhaustion is the failure a fallback provider actually fixes,
        # so it gets its own kind rather than being lumped into "error".
        quota = _cli_quota_detail(err or out)
        if quota is not None:
            raise _LLMCallFailed(
                "quota", "Claude 用量已达上限"
                         + (f"（预计 {quota} 恢复）" if quota else ""))
        parts = [f"claude-cli 非零退出（returncode={proc.returncode}）"]
        if err:
            parts.append(f"stderr: {err}")
        if out:
            parts.append(f"stdout: {out}")
        if not err and not out:
            parts.append(
                "stdout/stderr 均为空 — 可能是认证/限额/网络问题。"
                "请在终端直接执行 `claude -p 'hi'` 复现。")
        raise _LLMCallFailed("error", " | ".join(parts))
    return stdout.strip()


def _llm_codex_cli(prompt: str, label: str, timeout: int, pcfg: dict) -> str:
    """`codex exec` as a text-completion provider.

    Uses `-o <file>` for the answer instead of stdout: `codex exec` streams
    agent progress to stdout, so scraping it would mix chatter into the reply.
    Measured through the local proxy: 8.8 s for a trivial prompt and 13.0 s for
    a real `polish` chunk (timestamps stripped, 「big query」 → BigQuery, one
    clean paragraph), i.e. the same order as `claude -p`.

    `stdin` is DEVNULL and that is LOAD-BEARING, not tidiness: `codex exec`
    also accepts a piped prompt, so with an inherited stdin that never reaches
    EOF it waits for input forever even though the prompt was passed as an
    argument. Measured on the same trivial prompt — inherited stdin: no reply
    in 90 s (and 300 s in the first end-to-end run, which is what the earlier
    「caption_review 不返回」 note actually was); `stdin=DEVNULL`: 9.3 s. The
    variable was isolated against `start_new_session` and the working
    directory, which change nothing on their own.
    """
    import shutil
    import tempfile
    _pipeline_check_cancelled()
    # One temp dir per call, removed in the `finally` below: a polished
    # meeting is one call per chunk and a caption review one per batch, so a
    # leaked dir per call adds up over a session.
    tmpdir = tempfile.mkdtemp(prefix="meetingscribe-codex-")
    try:
        # Explicit `model` is the primary. `models` are tried when Codex
        # reports that the selected model is unavailable or out of usage.
        candidates = []
        configured_model = str(pcfg.get("model") or "").strip()
        candidates.append(configured_model)
        configured_models = pcfg.get("models") or []
        if isinstance(configured_models, str):
            configured_models = [configured_models]
        for raw_model in configured_models:
            model = str(raw_model or "").strip()
            if model not in candidates:
                candidates.append(model)

        last_error = None
        for i, model in enumerate(candidates):
            attempt_cfg = dict(pcfg)
            attempt_cfg["model"] = model
            try:
                # A failed CLI may still leave a partial answer behind. Never
                # let the next model mistake that stale file for its output.
                output_path = Path(tmpdir) / "codex-out.txt"
                output_path.unlink(missing_ok=True)
                return _llm_codex_cli_body(
                    prompt, label, timeout, attempt_cfg, Path(tmpdir))
            except _LLMCallFailed as e:
                last_error = e
                if (e.kind not in ("capacity", "model_quota")
                        or i + 1 >= len(candidates)):
                    raise
                next_model = candidates[i + 1] or "proxy 默认模型"
                current_model = model or "proxy 默认模型"
                reason = ("用量已满" if e.kind == "model_quota"
                          else "容量不足")
                msg = (f"[LLM] codex 模型 {current_model}{reason}，"
                       f"切换到 {next_model} 重试…")
                print(msg)
                _log("LLM", f"codex model {current_model} → {next_model}")
                if _llm_notify is not None:
                    try:
                        _llm_notify(msg)
                    except Exception:       # pragma: no cover - UI observer
                        pass
        raise last_error  # pragma: no cover - candidates always has one
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _llm_codex_cli_body(prompt: str, label: str, timeout: int, pcfg: dict,
                        tmpdir: Path) -> str:
    out_path = tmpdir / "codex-out.txt"
    # An omitted profile keeps old `codex` configs on the AfterShip proxy.
    # An explicit empty profile is meaningful: it selects the personal Codex
    # account and must produce plain `codex exec`.
    profile = str(pcfg["profile"] if "profile" in pcfg else "proxy").strip()
    cmd = ["codex"]
    if profile:
        cmd += ["-p", profile]
    cmd += ["exec", "--skip-git-repo-check", "-o", str(out_path)]
    if pcfg.get("model"):
        cmd += ["--model", str(pcfg["model"])]
    for extra in pcfg.get("args") or []:
        cmd.append(str(extra))
    cmd.append(prompt)
    popen_kwargs = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
                    "stdin": subprocess.DEVNULL, "text": True}
    if sys.platform != "win32":
        popen_kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except OSError as e:                       # 同上：存在但不可执行也算 missing
        raise _LLMCallFailed(
            "missing", f"无法执行 codex 命令（{type(e).__name__}: {e}）—— "
                       f"Codex CLI 未安装、不在 PATH，或存在但没有可执行权限")
    _pipeline_register_popen(proc)
    if _PIPELINE_CANCEL.is_set():
        _pipeline_kill_popens()
    try:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise _LLMCallFailed("timeout", f"codex-cli 超时（{timeout}s）")
    finally:
        _pipeline_unregister_popen(proc)
    if _PIPELINE_CANCEL.is_set():
        raise _PipelineCancelled()
    body = ""
    try:
        if out_path.exists():
            body = out_path.read_text(encoding="utf-8").strip()
    except Exception as e:                        # pragma: no cover
        _log("ERR", f"codex output read: {type(e).__name__}: {e}")
    if proc.returncode != 0:
        # Both streams, minus codex's stdin banner: with stdin=DEVNULL it
        # still prints 「Reading additional input from stdin...」 on stdout,
        # and `stderr or stdout` let that banner stand in for the real error.
        blob = "\n".join(
            ln for ln in f"{stderr or ''}\n{stdout or ''}".splitlines()
            if ln.strip() and not ln.startswith("Reading additional input")
        ).strip()
        capacity = _cli_capacity_detail(blob)
        if capacity:
            raise _LLMCallFailed("capacity", "Codex 当前模型容量不足")
        quota = _cli_quota_detail(blob)
        if quota is not None:
            raise _LLMCallFailed(
                "model_quota", "Codex 当前模型用量已达上限"
                + (f"（预计 {quota} 恢复）" if quota else ""))
        raise _LLMCallFailed(
            "error", f"codex-cli 非零退出（returncode={proc.returncode}）"
                     + (f" | {blob[:300]}" if blob else ""))
    if not body:
        raise _LLMCallFailed("error", "codex-cli 返回了空内容")
    return body


# 429 是 fallback 真正能解决的那一类失败（换个 provider 就有额度），所以和普通
# 4xx/5xx 分开，跟 `claude -p` 的用量拒绝走同一个 kind。
_HTTP_QUOTA_CODES = (429,)


def _llm_http_failed(vendor: str, e: Exception, timeout: int) -> "_LLMCallFailed":
    """Classify an HTTP-provider failure into the same kinds the CLIs raise.

    `_llm_run` walks its fallback chain on `_LLMCallFailed` alone, so an HTTP
    provider that called `sys.exit(1)` could never be fallen back FROM — an
    OpenAI 429 killed the process even with `llm_fallback` configured. Note
    `HTTPError` is a subclass of `URLError`, hence the order of the checks.
    """
    import urllib.error
    if isinstance(e, urllib.error.HTTPError):
        try:
            body = (e.read() or b"").decode("utf-8", "replace").strip()
        except Exception:                                   # pragma: no cover
            body = ""
        kind = ("quota" if e.code in _HTTP_QUOTA_CODES
                or _cli_quota_detail(body) is not None else "error")
        return _LLMCallFailed(
            kind, f"{vendor} HTTP {e.code}" + (f": {body[:300]}" if body else ""))
    if isinstance(e, urllib.error.URLError):
        reason = str(e.reason)
        if isinstance(e.reason, (TimeoutError, OSError)) and "timed out" in reason.lower():
            return _LLMCallFailed(
                "timeout",
                f"{vendor} 超时（{timeout}s）；可通过 config --set llm_timeout=900 调大")
        return _LLMCallFailed("error", f"{vendor} 网络错误: {reason}")
    return _LLMCallFailed("error", f"{vendor} 返回格式异常: {e}")


def _llm_openai(prompt: str, pcfg: dict, label: str, timeout: int) -> str:
    import json as _json
    import urllib.request, urllib.error

    # HTTP calls aren't killable mid-request, but checking here at least
    # prevents new calls from being made after the user has cancelled.
    _pipeline_check_cancelled()

    url = pcfg.get("base_url", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
    api_key = pcfg.get("api_key", "")
    model = pcfg.get("model", "gpt-4o")

    payload = _json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(url, data=payload, headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = _json.loads(resp.read())
        return data["choices"][0]["message"]["content"].strip()
    except (urllib.error.URLError, ValueError, KeyError, IndexError) as e:
        raise _llm_http_failed("OpenAI", e, timeout) from e


def _llm_gemini(prompt: str, pcfg: dict, label: str, timeout: int) -> str:
    import json as _json
    import urllib.request, urllib.error

    # HTTP calls aren't killable mid-request, but checking here at least
    # prevents new calls from being made after the user has cancelled.
    _pipeline_check_cancelled()

    api_key = pcfg.get("api_key", "")
    model = pcfg.get("model", "gemini-1.5-pro")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models"
        f"/{model}:generateContent?key={api_key}"
    )
    payload = _json.dumps({
        "contents": [{"parts": [{"text": prompt}]}]
    }).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = _json.loads(resp.read())
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (urllib.error.URLError, ValueError, KeyError, IndexError) as e:
        raise _llm_http_failed("Gemini", e, timeout) from e


def polish_transcript(transcript: str, provider: str, cfg: dict,
                      mode: str = "meeting", roster: str = "") -> str:
    import concurrent.futures

    chunk_size = cfg.get("polish_chunk_size", DEFAULT_CONFIG["polish_chunk_size"])
    lines = transcript.splitlines()

    chunks, current, current_len = [], [], 0
    for line in lines:
        if current and current_len + len(line) > chunk_size:
            chunks.append("\n".join(current))
            current, current_len = [], 0
        current.append(line)
        current_len += len(line)
    if current:
        chunks.append("\n".join(current))

    total = len(chunks)
    if total == 0:
        return ""
    _w = cfg.get("polish_max_workers", DEFAULT_CONFIG["polish_max_workers"])
    max_workers = _w if _w > 0 else max(4, (os.cpu_count() or 8) // 2)
    effective = min(max_workers, total)
    _log(
        "POLISH",
        f"concurrency: workers={max_workers} effective={effective} "
        f"(source={'config' if _w > 0 else 'auto'}, config_value={_w}, "
        f"cpu_count={os.cpu_count()}) total_chunks={total} provider={provider} mode={mode}",
    )
    print(f"[校对] 并行调用 {provider}（{mode} 模式，共 {total} 块，并发 {effective}）...")

    def _run(i_chunk):
        i, chunk = i_chunk
        prompt = (_resolve_prompt(cfg, "polish")
                  .replace("{transcript}", chunk)
                  .replace("{hotwords}", _cfg_hotword(cfg) or "（无）")
                  .replace("{roster}", roster or "（无）"))
        result = _llm_run(prompt, provider, cfg, f"校对[{i}/{total}]")
        print(f"[校对] 第 {i}/{total} 块完成")
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(_run, enumerate(chunks, 1)))

    return "\n\n".join(results)


_MODE_LABELS_ZH = {
    "meeting": "会议纪要",
    "interview": "面试总结",
    "sharing": "分享总结",
}


def generate_notes(transcript: str, provider: str, cfg: dict,
                   mode: str = "meeting", background: str = "",
                   roster: str = "") -> str:
    import concurrent.futures
    label = _MODE_LABELS_ZH.get(mode, _MODE_LABELS_ZH["meeting"])
    print(f"[{label}] 并行生成中英文版本（{provider}）...")
    # Same glossary the polish step gets. Without it the notes step cannot
    # resolve the 【？】 markers polish left behind — measured on one real
    # sharing session, 14 of the marked terms (SaaS / Redis / VPN / Harness /
    # worktree / T2D …) were sitting in this very table, and every one was
    # copied into the deliverable still wearing its marker.
    hotwords = _cfg_hotword(cfg) or "（无）"
    # {hotwords} is substituted BEFORE {transcript}: the transcript is
    # untrusted ASR output, and doing it the other way round would let a
    # recording that happens to say "{hotwords}" pull the table into itself.
    bg = background.strip() or "（无）"
    # The attendee list, same source the polish step gets. Action-item owners
    # are the reason it is here: the notes prompt demands an owner for every
    # item, the transcript usually carries no speaker labels, and the glossary
    # hands the model 200+ colleague names to guess from — one real meeting
    # assigned work to two people who were never in the room. The roster is
    # what lets the prompt say "an owner normally comes from this list".
    people = roster.strip() or "（无）"
    prompt_zh = (_resolve_prompt(cfg, "notes_zh", mode=mode)
                 .replace("{hotwords}", hotwords)
                 .replace("{roster}", people)
                 .replace("{context}", bg)
                 .replace("{transcript}", transcript))
    prompt_en = (_resolve_prompt(cfg, "notes_en", mode=mode)
                 .replace("{hotwords}", hotwords)
                 .replace("{roster}", people)
                 .replace("{context}", bg)
                 .replace("{transcript}", transcript))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fut_zh = ex.submit(_llm_run, prompt_zh, provider, cfg, f"{label}(中文)")
        fut_en = ex.submit(_llm_run, prompt_en, provider, cfg, f"{label}(English)")
        notes_zh = fut_zh.result()
        notes_en = fut_en.result()
    divider = "\n\n---\n\n"
    return notes_zh + divider + notes_en


# ── 热词自动维护（方案 A+B）───────────────────────────────────────────────────
# A（规则）+ B（LLM）从转写/纪要中提取专有名词，合并进 config.jsonc 的
# stt.funasr.hotword —— 本次会议提取的热词从下一次录音开始生效。
# 不引入任何额外的配置/状态文件：config.jsonc 是唯一存储。

# Not "meaningless" words — just ones so common in code-switched speech
# that boosting them as hotwords would hurt more than help.
_HOTWORD_STOPWORDS = frozenset("""
a an the and or but if then else for to of in on at by with from as is are was
were be been being am do does did done have has had having will would can could
should shall may might must not no yes it its this that these those there their
here what when where which who whom why how all any both each few more most
other some such own same so than too very just also about into over under again
once during before after above below up down out off further then we you they
he she me my your our his her them him us ok okay right well like get got make
made go going went gone come came take took taken see saw seen know knew known
think thought want wanted need needed use used using work works worked working
one two three four five ten new old good bad big small long short high low time
day week month year way thing things people team teams part parts lot bit end
start next last first second per via etc app apps item items case cases
""".split())


_JIEBA_FREQ_CACHE: "dict[str, int] | None" = None


def _jieba_word_freq() -> "dict[str, int]":
    """jieba's bundled frequency dictionary (349k entries), parsed once.

    Lazy because parsing costs ~0.3 s and only the FunASR hotword filter needs
    it. jieba ships as a FunASR dependency, but a missing or unreadable dict
    must not break transcription — the caller then keeps all CJK terms, which
    is still better than the previous behaviour.
    """
    global _JIEBA_FREQ_CACHE
    if _JIEBA_FREQ_CACHE is not None:
        return _JIEBA_FREQ_CACHE
    freq: "dict[str, int]" = {}
    try:
        import jieba
        path = Path(jieba.__file__).parent / "dict.txt"
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        freq[parts[0]] = int(parts[1])
                    except ValueError:
                        continue
    except Exception as e:
        _log("STT", f"jieba freq dict unavailable ({type(e).__name__}: {e}); "
                    f"keeping all CJK hotwords for FunASR")
    _JIEBA_FREQ_CACHE = freq
    return freq


def _funasr_hotword(hotword: str, cutoff: int = 1000) -> str:
    """The hotword subset worth handing to FunASR's SeACo biasing.

    Measured on 11 slices (~440 s) of a real meeting, full 682-term list
    against none: 9 slices byte-identical, ZERO terms newly recognised, and 2
    slices where a CORRECT word was corrupted. Splitting the list explained
    it — English-only scored a similarity of exactly 1.0000, i.e. no effect
    whatsoever, while CJK-only turned 「前面」 into 「成本」.

    English is therefore dropped outright. FunASR's `seg_tokenize` maps any
    word missing from the model's 305k-entry English sub-word dictionary to
    `<unk>` (95 of 471 terms here, including the most valuable ones —
    CockroachDB, ClickHouse, BigQuery, ChatOps, N4D), and the 376 that do
    encode changed nothing measurable. Dropping them is free.

    CJK terms encode fine, character by character, so they are kept — except
    everyday vocabulary, where biasing cannot help (the model already gets
    those right) and can only steal an acoustically similar neighbour. jieba's
    frequency dictionary is the signal: 成本 scores 4289 and was the observed
    offender, while 容灾 / 压测 / 冷热存储 / colleague names are absent from it
    entirely and are exactly what needs the help.

    Deliberately NOT applied to any LLM prompt, which reads the full list as
    plain text.
    """
    terms = [t for t in (hotword or "").split()
             if any("\u4e00" <= c <= "\u9fff" for c in t)]
    if cutoff <= 0:
        return " ".join(terms)
    freq = _jieba_word_freq()
    kept, dropped = [], []
    for t in terms:
        (dropped if freq.get(t, 0) >= cutoff else kept).append(t)
    if dropped:
        _log("STT", f"funasr hotwords: dropped {len(dropped)} everyday words "
                    f"(jieba freq >= {cutoff}): {' '.join(dropped)}")
    return " ".join(kept)


def _cfg_hotword(cfg: dict) -> str:
    """The hotword glossary as prompt text, phrases included.

    Rendered 、-separated rather than space-separated because multi-word terms
    exist: space-joining would turn 「Cloud SQL」 into two unrelated entries
    for the reading model.

    This is the PROMPT-facing form only (polish, caption review). FunASR's
    `generate(hotword=…)` reads the raw space-separated string straight from
    the config, since its own format is space-separated and cannot express a
    phrase either.
    """
    funasr = (cfg.get("stt") or {}).get("funasr") or {}
    terms = _hotword_term_list(funasr.get("hotword") or "",
                              funasr.get("hotword_phrases") or [])
    return "、".join(terms)


def _extract_hotword_candidates(text: str) -> "list[str]":
    """方案 A：规则法热词候选（无 LLM 开销）。

    Mines English/alphanumeric tokens that look like terminology:
    acronyms (GKE), CamelCase / mixed-case (BigQuery), digit-bearing
    (N4D). In CJK-dominant text (the normal meetingscribe transcript),
    plain English words that recur are also kept — code-switched English
    inside Chinese speech is inherently likely to be terminology. In
    English-dominant text (e.g. the notes' English half) plain words are
    skipped, otherwise every sentence-initial capital would qualify.
    Chinese-only terms are scheme B's (LLM) job. Returns candidates
    ordered by frequency (desc), then first appearance.
    """
    import re
    if not text:
        return []
    ascii_letters = sum(1 for c in text if c.isascii() and c.isalpha())
    cjk = sum(1 for c in text if "一" <= c <= "鿿")
    english_doc = ascii_letters > cjk
    counts: "dict[str, int]" = {}
    display: "dict[str, str]" = {}
    order: "list[str]" = []
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9+#._\-]*", text):
        tok = tok.strip("._-")
        if not 2 <= len(tok) <= 32:
            continue
        low = tok.lower()
        if low in _HOTWORD_STOPWORDS:
            continue
        if low not in counts:
            order.append(low)
            display[low] = tok
        elif tok != tok.lower() and display[low] == display[low].lower():
            display[low] = tok  # prefer a cased variant over all-lowercase
        counts[low] = counts.get(low, 0) + 1
    out = []
    for low in order:
        tok = display[low]
        acronym = tok.isupper() and len(tok) <= 10
        has_digit = any(c.isdigit() for c in tok)
        mixed_case = any(c.isupper() for c in tok[1:])
        if acronym or has_digit or mixed_case:
            out.append(low)
        elif not english_doc and (counts[low] >= 2 or tok[0].isupper()):
            # In CJK text a Capitalized English token is almost surely a
            # proper noun (FunASR capitalizes recognized names), so one
            # occurrence suffices; plain lowercase needs repetition.
            out.append(low)
    out.sort(key=lambda w: (-counts[w], order.index(w)))
    return [display[w] for w in out[:50]]


def _clean_hotword_token(tok: str) -> str:
    return tok.strip(".,;:!?，。、；：！？·\"'`()（）[]【】<>《》")


def _hotword_hits(text: str, terms: "list[str]") -> "set[str]":
    """Lower-cased terms that actually appear in `text`.

    This is the signal eviction runs on, so a false hit is not cosmetic: it
    protects exactly the junk the eviction exists to remove. Measured on one
    real 15.5k-character transcript, plain substring matching scored hits for
    `ch` (inside "check") and `ac` (inside "face") — short ASCII terms match
    constantly inside ordinary English, inflating 53 real hits to 58.

    So ASCII terms require word boundaries and CJK terms do not: Chinese is
    written without spaces, and 「李雷」 inside 「李雷说」 is a genuine hit.
    """
    if not text or not terms:
        return set()
    low = text.lower()
    out: "set[str]" = set()
    for term in terms:
        if not term:
            continue
        t = term.lower()
        if any("一" <= c <= "鿿" for c in t):
            if t in low:
                out.add(t)
        elif re.search(rf"(?<![0-9a-z]){re.escape(t)}(?![0-9a-z])", low):
            # Hand-rolled instead of \b: \b sits between a letter and a CJK
            # character too, so 「用GKE集群」 would fail a \bgke\b test.
            out.add(t)
    return out


def _merge_hotwords(existing: str, new_terms: "list[str]",
                    max_count: int = 100,
                    pinned: "set[str] | None" = None,
                    rank: "dict[str, tuple] | None" = None) -> str:
    """Merge new hotword candidates into the existing space-separated
    hotword string: case-insensitive dedup, first-seen casing wins,
    insertion order preserved.

    Over `max_count`, entries are evicted. Two things protect a term:

    - `pinned` (lower-cased) is never evicted. Workspace names imported from
      Notion live here, because a token mined once from one meeting has no
      business pushing a colleague's name out of the list.
    - `rank` maps a lower-cased term to a sort key; the LOWEST keys are
      evicted first. `_persist_hotwords` passes (last_seen, hits) so a term
      still in daily use outranks yesterday's garbage.

    With neither argument the behaviour is the original rolling FIFO — oldest
    out — which is what a plain string merge should do.
    """
    seen: "set[str]" = set()
    out: "list[str]" = []
    for tok in (existing or "").split() + list(new_terms):
        tok = _clean_hotword_token(tok)
        if not 2 <= len(tok) <= 32 or " " in tok or tok.isdigit():
            continue
        low = tok.lower()
        if low in seen or low in _HOTWORD_STOPWORDS:
            continue
        seen.add(low)
        out.append(tok)
    if max_count <= 0 or len(out) <= max_count:
        return " ".join(out)
    pinned = pinned or set()
    keep_pinned = [t for t in out if t.lower() in pinned]
    rolling = [t for t in out if t.lower() not in pinned]
    slots = max_count - len(keep_pinned)
    if slots <= 0:
        # Pinned alone fills the cap. Keeping them is the lesser evil:
        # silently dropping authoritative names is worse than a list that is
        # slightly too long, and the caller logs the overshoot.
        return " ".join(keep_pinned)
    if rank:
        # Stable: index breaks ties so equal-rank terms keep insertion order.
        order = sorted(range(len(rolling)),
                       key=lambda i: (rank.get(rolling[i].lower(), (0, 0)), i))
        drop = {order[i] for i in range(len(rolling) - slots)}
        rolling = [t for i, t in enumerate(rolling) if i not in drop]
    else:
        rolling = rolling[-slots:]
    # Rebuild in the original order so the file stays readable.
    survivors = set(keep_pinned) | set(rolling)
    return " ".join(t for t in out if t in survivors)


def _parse_llm_hotwords(out: str) -> "list[str]":
    """Parse the hotwords_extract LLM reply. Instructed to emit one
    space-separated line, but tolerate bullets / 、 separators / a stray
    preamble line ending in a colon."""
    import re
    toks: "list[str]" = []
    for line in (out or "").splitlines():
        line = line.strip().lstrip("-*•").strip()
        if not line or line.startswith("#") or line.endswith(("：", ":")):
            continue
        for tok in re.split(r"[\s,，、;；/|]+", line):
            tok = _clean_hotword_token(tok)
            if 2 <= len(tok) <= 32:
                toks.append(tok)
    return toks[:50]


def _extract_hotwords_llm(text: str, provider: str, cfg: dict) -> "list[str]":
    """方案 B：LLM 术语提取（离线阶段，不影响实时字幕/录音路径）。"""
    prompt = _resolve_prompt(cfg, "hotwords_extract").replace("{transcript}", text)
    return _parse_llm_hotwords(_llm_run(prompt, provider, cfg, "热词提取"))


def _persist_hotwords(new_terms: "list[str]", cfg: dict,
                      max_count: int = 100, pin: bool = False,
                      transcript: str = "") -> "list[str]":
    """Merge `new_terms` into stt.funasr.hotword, update the runtime cfg in
    place, and write hotword.jsonc. Returns the terms actually added.

    `pin=True` marks the new terms as never-evictable — used by the Notion
    import, whose terms are authoritative workspace names rather than guesses
    mined from one meeting's transcript.

    `transcript` is scanned for existing hotwords first, and every term found
    gets its hit count and `last_seen` epoch bumped. That is what turns
    eviction from "oldest out" into "least recently useful out": a term added
    ten meetings ago and still said every day now outranks a token mined
    yesterday and never heard again.

    Also clears any leftover inline `stt.funasr.hotword` in config.jsonc:
    that is how an existing setup migrates off the old single-file layout,
    and leaving a stale copy behind in a version-controlled file is exactly
    the footgun this split exists to remove.
    """
    store = _load_hotword_store()
    existing = ((cfg.get("stt") or {}).get("funasr") or {}).get("hotword", "") or ""
    # The runtime cfg wins as the term list (it is what this process has been
    # recognising with), but the bookkeeping only lives in the file.
    if existing.split():
        store["terms"] = existing.split()

    epoch = int(store.get("epoch") or 0) + 1
    store["epoch"] = epoch
    # Scan for the NEW terms too, not just the existing ones. A name imported
    # now that is already spoken in this transcript has earned a hit, and
    # without it the very first eviction cannot tell it apart from one that
    # never appears: both would sit at hits=0 with the same seeded last_seen.
    # Measured on the 212-name workspace import: 0 of 427 new terms showed a
    # hit before this, though several are said in the transcripts.
    hit = _hotword_hits(transcript, list(store["terms"]) + list(new_terms))
    for low in hit:
        store["hits"][low] = store["hits"].get(low, 0) + 1
        store["last_seen"][low] = epoch
    if pin:
        store["pinned"] |= {t.lower() for t in new_terms}
    # Seed anything with no history at the CURRENT epoch, not 0. Two reasons:
    # a new term was just mined from this transcript, so ranking it worst
    # makes no sense; and on the first run after an upgrade the whole existing
    # list has no history, so epoch 0 would let today's junk outrank a term
    # like CockroachDB that simply wasn't mentioned today. Unknown history
    # means "benefit of the doubt once" — real usage differentiates them from
    # the next meeting onwards, since only hit terms advance after this.
    for t in list(store["terms"]) + list(new_terms):
        store["last_seen"].setdefault(t.lower(), epoch)

    rank = {t.lower(): (store["last_seen"].get(t.lower(), 0),
                        store["hits"].get(t.lower(), 0))
            for t in store["terms"] + list(new_terms)}
    merged = _merge_hotwords(existing, new_terms, max_count,
                            pinned=store["pinned"], rank=rank)
    baseline = _merge_hotwords(existing, [], max_count,
                               pinned=store["pinned"], rank=rank)
    known = {t.lower() for t in existing.split()}
    added = [t for t in merged.split() if t.lower() not in known]
    dropped = [t for t in existing.split()
               if t.lower() not in {x.lower() for x in merged.split()}]
    if merged == baseline and not hit:
        return []          # nothing new and no hit history to record
    cfg.setdefault("stt", {}).setdefault("funasr", {})["hotword"] = merged
    try:
        _save_hotword_file(merged, store)
        pinned_kept = sum(1 for t in merged.split()
                          if t.lower() in store["pinned"])
        _log("STT", f"hotword updated: +{len(added)} "
                    f"({' '.join(added)}) -{len(dropped)}"
                    + (f" ({' '.join(dropped)})" if dropped else "")
                    + f" → {len(merged.split())} total "
                      f"(pinned={pinned_kept}, hit={len(hit)}, epoch={epoch})"
                      f" → {HOTWORD_FILE.name}")
        if pinned_kept > max_count:
            _log("WARN", f"pinned hotwords ({pinned_kept}) exceed "
                         f"hotwords.max_count ({max_count}); keeping them, "
                         f"but a longer list costs recognition accuracy")
        _migrate_inline_hotword()
    except (OSError, json.JSONDecodeError, ValueError) as e:
        _log("WARN", f"hotword persist failed: {type(e).__name__}: {e}")
    return added


def _migrate_inline_hotword() -> None:
    """Blank a legacy inline hotword list in config.jsonc, comment-preserving."""
    if not CONFIG_FILE.exists():
        return
    try:
        on_disk = json.loads(
            _strip_jsonc_comments(CONFIG_FILE.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValueError):
        return
    inline = ((on_disk.get("stt") or {}).get("funasr") or {}).get("hotword") or ""
    if not inline.strip():
        return
    on_disk.setdefault("stt", {}).setdefault("funasr", {})["hotword"] = ""
    save_config(on_disk)
    _log("STT", f"moved {len(inline.split())} inline hotword(s) out of "
                f"{CONFIG_FILE.name} into {HOTWORD_FILE.name}")


def _auto_update_hotwords(transcript: str, provider: str, cfg: dict) -> "list[str]":
    """方案 A+B 入口：纪要/总结生成后调用。绝不抛异常——热词维护失败
    不允许影响已经成功的转写/纪要流水线。Returns the newly added terms."""
    try:
        hw_cfg = _deep_merge(DEFAULT_CONFIG["hotwords"], cfg.get("hotwords") or {})
        if not hw_cfg.get("auto_update", True):
            return []
        candidates: "list[str]" = []
        if hw_cfg.get("rule_extract", True):
            candidates += _extract_hotword_candidates(transcript or "")
        if hw_cfg.get("llm_extract", True):
            try:
                candidates += _extract_hotwords_llm(transcript or "", provider, cfg)
            except (Exception, SystemExit) as e:
                # _llm_* error paths may sys.exit(); a failed extraction
                # must not kill a pipeline that already produced notes.
                _log("WARN", f"hotword llm extract failed: {type(e).__name__}: {e}")
        if not candidates:
            return []
        # The transcript doubles as the hit signal: every existing hotword
        # found in it gets its last_seen bumped, so eviction drops the terms
        # that stopped being useful rather than the ones added longest ago.
        return _persist_hotwords(candidates, cfg,
                                 int(hw_cfg.get("max_count", 100)),
                                 transcript=transcript or "")
    except Exception as e:
        _log("WARN", f"hotword auto-update failed: {type(e).__name__}: {e}")
        return []


def transcribe_and_polish(
    audio_path: Path,
    transcribe_provider: str,
    polish_provider: str,
    cfg: dict,
    mode: str,
    on_progress=None,
    roster: str = "",
) -> tuple[str, str]:
    """Overlap FunASR transcription and polish: submit each completed chunk for polishing immediately.
    Falls back to sequential for non-funasr providers.
    Returns (raw_transcript, polished_transcript).
    """
    import concurrent.futures

    if transcribe_provider != "funasr":
        raw = transcribe(audio_path, transcribe_provider, cfg, on_progress=on_progress)
        polished = polish_transcript(raw, polish_provider, cfg, mode, roster)
        return raw, polished

    _w = cfg.get("polish_max_workers", DEFAULT_CONFIG["polish_max_workers"])
    max_polish_workers = _w if _w > 0 else max(4, (os.cpu_count() or 8) // 2)
    _log(
        "POLISH",
        f"transcribe_and_polish concurrency: polish_workers={max_polish_workers} "
        f"(source={'config' if _w > 0 else 'auto'}, config_value={_w}, "
        f"cpu_count={os.cpu_count()}) polish_provider={polish_provider}",
    )

    pending: list[tuple[int, concurrent.futures.Future]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_polish_workers + 1) as polish_ex:
        # Warm-up: send a tiny request concurrently with transcription so the first
        # real polish batch doesn't suffer the API cold-start penalty (~150s → ~60s).
        print(f"[预热] 并发预热 {polish_provider} API...")
        _warmup_fut = polish_ex.submit(_llm_run, "x", polish_provider, cfg, "预热")

        def on_chunk_done(text: str, idx: int):
            prompt = (_resolve_prompt(cfg, "polish")
                      .replace("{transcript}", text)
                      .replace("{hotwords}", _cfg_hotword(cfg) or "（无）")
                      .replace("{roster}", roster or "（无）"))
            print(f"[校对] 第 {idx + 1} 块转写完成，已提交校对...")
            fut = polish_ex.submit(_llm_run, prompt, polish_provider, cfg, f"校对[块{idx + 1}]")
            pending.append((idx, fut))

        raw_all = transcribe(audio_path, transcribe_provider, cfg,
                             on_progress=on_progress, on_chunk_done=on_chunk_done)

        try:
            _warmup_fut.result(timeout=30)
            print("[预热] 完成")
        except Exception as e:
            _log("WARN", f"polish warmup did not complete: {type(e).__name__}: {e}")

        total = len(pending)
        results_by_idx: dict[int, str] = {}
        for idx, fut in pending:
            results_by_idx[idx] = fut.result()
            print(f"[校对] 第 {idx + 1}/{total} 块完成")

    if not results_by_idx:
        polished = polish_transcript(raw_all, polish_provider, cfg, mode, roster)
    else:
        polished = "\n\n".join(results_by_idx[i] for i in sorted(results_by_idx))

    return raw_all, polished


# ── 保存纪要 ──────────────────────────────────────────────────────────────────

_NOTES_SUFFIX = {
    "meeting": ".meeting.md",
    "interview": ".interview.md",
    "sharing": ".sharing.md",
}
# Single source of truth for the supported pipeline modes. Drives argparse
# validation (`choices=MODES`), the mode→label lookup in `generate_notes`,
# and the `_list_recordings` artifact-detection logic. Adding a fourth
# mode is: extend `_NOTES_SUFFIX` + add a `<mode>` block to
# `_PROMPT_DEFAULTS` + wire UI labels — no other call sites to touch.
MODES = tuple(_NOTES_SUFFIX.keys())


def save_minutes(minutes: str, audio_path: Path, mode: str = "meeting") -> Path:
    """Persist generated notes / interview report next to the audio file.

    Output path:
      mode='meeting'   → <stem>.meeting.md   (会议纪要)
      mode='interview' → <stem>.interview.md (面试报告)

    Unknown modes fall back to .meeting.md to avoid silent data loss.
    """
    suffix = _NOTES_SUFFIX.get(mode, ".meeting.md")
    note_path = audio_path.with_name(audio_path.stem + suffix)
    note_path.write_text(minutes, encoding="utf-8")
    return note_path


# ── 自定义目标 ────────────────────────────────────────────────────────────────
# A goal is a user-defined output type next to meeting / interview / sharing:
# a title, the user's one-line description, and the full prompt (written by
# hand or expanded from the description by `goal_enrich`). Goals are personal
# data — "给 XX 客户写跟进邮件" names customers — so they live in CONFIG_DIR,
# outside the repository, never in config.jsonc.
#
# Output lands at `<stem>.goal-<id>.md`. The id is 8 random hex chars rather
# than the title: titles are free text (CJK, slashes, renames), and keying the
# filename on them would orphan every output on a rename and needs path
# sanitising; a fixed hex id needs neither.
GOALS_FILE = CONFIG_DIR / "goals.json"
_GOAL_ID_RE = re.compile(r"^[0-9a-f]{8}$")
_GOAL_SUFFIX_RE = re.compile(r"\.goal-([0-9a-f]{8})\.md$")
_GOAL_NAME_MAX = 40
_GOAL_TEXT_MAX = 4000
_GOAL_PROMPT_MAX = 20000
_GOALS_LOCK = threading.Lock()


def _validate_goal(raw: object) -> "dict | None":
    """A well-formed goal dict, or None. The file is hand-editable, so every
    field is type- and length-checked rather than trusted."""
    if not isinstance(raw, dict):
        return None
    gid, name = raw.get("id"), raw.get("name")
    goal, prompt = raw.get("goal", ""), raw.get("prompt", "")
    if not (isinstance(gid, str) and _GOAL_ID_RE.match(gid)):
        return None
    if not (isinstance(name, str) and name.strip()):
        return None
    if not isinstance(goal, str) or not isinstance(prompt, str):
        return None
    name = name.strip()[:_GOAL_NAME_MAX]
    goal = goal.strip()[:_GOAL_TEXT_MAX]
    prompt = prompt.strip()[:_GOAL_PROMPT_MAX]
    if not (prompt or goal):
        return None
    return {"id": gid, "name": name, "goal": goal, "prompt": prompt}


def _load_goals() -> "list[dict]":
    """All saved goals, in creation order. A missing or broken file is an
    empty list (logged) — never fatal to the app."""
    try:
        if not GOALS_FILE.exists():
            return []
        data = json.loads(GOALS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        _log("CONFIG", f"goals: unreadable {GOALS_FILE.name}: {type(e).__name__}: {e}")
        return []
    items = data.get("goals") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    out, seen = [], set()
    for raw in items:
        g = _validate_goal(raw)
        if g is not None and g["id"] not in seen:
            seen.add(g["id"])
            out.append(g)
    return out


def _save_goals(goals: "list[dict]") -> None:
    GOALS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = GOALS_FILE.with_name(GOALS_FILE.name + ".tmp")
    tmp.write_text(json.dumps({"goals": goals}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    os.replace(tmp, GOALS_FILE)


def _upsert_goal(name: str, goal: str, prompt: str,
                 goal_id: "str | None" = None) -> dict:
    """Create (goal_id=None) or update a goal and persist it. Raises
    ValueError on an empty title or when both description and prompt are
    empty."""
    import secrets
    with _GOALS_LOCK:
        goals = _load_goals()
        if goal_id is None:
            existing = {g["id"] for g in goals}
            goal_id = secrets.token_hex(4)
            while goal_id in existing:
                goal_id = secrets.token_hex(4)
        g = _validate_goal({"id": goal_id, "name": name, "goal": goal,
                            "prompt": prompt})
        if g is None:
            raise ValueError("目标名称不能为空，目标描述和 Prompt 至少填一项")
        for i, old in enumerate(goals):
            if old["id"] == goal_id:
                goals[i] = g
                break
        else:
            goals.append(g)
        _save_goals(goals)
    _log("CONFIG", f"goals: saved id={g['id']} prompt_chars={len(g['prompt'])}")
    return g


def _delete_goal(goal_id: str) -> bool:
    """Forget a goal. Outputs already generated from it stay on disk."""
    with _GOALS_LOCK:
        goals = _load_goals()
        kept = [g for g in goals if g["id"] != goal_id]
        if len(kept) == len(goals):
            return False
        _save_goals(kept)
    _log("CONFIG", f"goals: deleted id={goal_id}")
    return True


def _goal_output_path(audio_path: Path, goal_id: str) -> Path:
    if not _GOAL_ID_RE.match(goal_id or ""):
        raise ValueError(f"invalid goal id: {goal_id!r}")
    return audio_path.with_name(f"{audio_path.stem}.goal-{goal_id}.md")


def _strip_code_fence(text: str) -> str:
    """Unwrap a reply the model fenced in ``` despite being told not to."""
    s = (text or "").strip()
    m = re.match(r"^```[^\n]*\n(.*?)\n?```$", s, re.S)
    return m.group(1).strip() if m else s


def enrich_goal_prompt(name: str, goal: str, provider: str, cfg: dict) -> str:
    """Expand the user's short goal description into a full prompt."""
    goal = (goal or "").strip()
    if not goal:
        raise ValueError("请先填写目标描述")
    prompt = (_resolve_prompt(cfg, "goal_enrich")
              .replace("{name}", (name or "").strip() or "（未命名）")
              .replace("{goal}", goal[:_GOAL_TEXT_MAX]))
    out = _strip_code_fence(_llm_run(prompt, provider, cfg, "目标Prompt"))
    if not out:
        raise ValueError("模型返回了空内容")
    return out[:_GOAL_PROMPT_MAX]


def generate_goal_notes(transcript: str, provider: str, cfg: dict, goal: dict,
                        background: str = "", roster: str = "") -> str:
    """Run one custom goal over a polished transcript (single LLM call — the
    goal's own prompt decides the language, unlike the zh+en built-ins)."""
    # A goal saved with a description but no prompt still works: the
    # description IS the instruction then.
    goal_prompt = (goal.get("prompt") or goal.get("goal") or "").strip()
    # The wrapper appends the transcript itself; a `{transcript}` the user
    # typed into their own prompt would otherwise paste it in twice.
    goal_prompt = goal_prompt.replace("{transcript}", "下方【录音转写】")
    label = f"目标:{goal.get('name', '')}"
    print(f"[{label}] 生成中（{provider}）...")
    # Same substitution order as generate_notes: trusted text first, the
    # untrusted ASR transcript last so it cannot expand a placeholder.
    prompt = (_resolve_prompt(cfg, "goal_notes")
              .replace("{goal_prompt}", goal_prompt)
              .replace("{hotwords}", _cfg_hotword(cfg) or "（无）")
              .replace("{roster}", roster.strip() or "（无）")
              .replace("{context}", background.strip() or "（无）")
              .replace("{transcript}", transcript))
    return _llm_run(prompt, provider, cfg, label)


def save_goal_output(text: str, audio_path: Path, goal: dict) -> Path:
    path = _goal_output_path(audio_path, goal["id"])
    # The goal's title heads the file, so it still reads sensibly after the
    # goal itself is renamed or deleted.
    title = f"# {goal.get('name', '').strip()}\n\n" if goal.get("name") else ""
    path.write_text(title + text, encoding="utf-8")
    return path


# Files in the recordings dir follow this naming convention:
#     <timestamp>[.<custom_name>].<suffix>
# e.g.
#     20260518_201522.wav
#     20260518_201522.客户访谈.wav
#     20260518_201522.客户访谈.raw.txt
#     20260518_201522.客户访谈.meeting.md
#     20260518_201522.客户访谈.interview.md
#     20260518_201522.客户访谈.polish.txt
# `_split_meeting_stem` separates the timestamp prefix (which is always
# present, validated against the YYYYmmdd_HHMMSS format) from the optional
# custom label. `_rename_meeting_files` atomically renames every sibling
# file sharing the same stem when the user assigns a new custom name.
_MEETING_STEM_TIMESTAMP_RE = __import__("re").compile(r"^(\d{8}_\d{6})(?:\.(.+))?$")
_MEETING_ARTIFACT_SUFFIXES = (
    ".interview.md",
    ".meeting.md",
    ".sharing.md",
    ".polish.txt",
    ".raw.txt",
    ".meta.json",
    ".md",
)


def _split_meeting_stem(stem: str) -> tuple[str | None, str | None]:
    """Decompose a recording stem into ``(timestamp, custom_name)``.

    The timestamp portion (``YYYYmmdd_HHMMSS``) is always present in a
    well-formed stem. The optional ``custom_name`` is what the user set via
    the right-click rename action.

    Returns ``(None, None)`` when the stem doesn't match the expected
    pattern (e.g. an unrelated .wav file dropped into the recordings dir).
    """
    m = _MEETING_STEM_TIMESTAMP_RE.match(stem)
    if not m:
        return None, None
    ts, custom = m.group(1), m.group(2)
    return ts, custom or None


def _scan_meeting_artifacts(recordings_dir: Path) -> list[dict]:
    """Discover meetings from audio files and any surviving text artifacts.

    A deleted ``.wav`` must not hide its transcript or summary from History.
    The returned ``wav_path`` remains the canonical path for the meeting; it
    may be non-existent when only companion files remain.
    """
    if not recordings_dir.exists():
        return []

    stems: dict[str, dict[str, Path]] = {}
    for path in recordings_dir.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() == ".wav":
            stem = path.stem
            if _split_meeting_stem(stem)[0]:
                stems.setdefault(stem, {})["wav"] = path
            continue
        # Checked before the suffix table: `.goal-<id>.md` also ends in the
        # legacy `.md`, which would mint a phantom meeting whose custom name
        # is `goal-<id>`.
        gm = _GOAL_SUFFIX_RE.search(path.name)
        if gm:
            stem = path.name[:gm.start()]
            if _split_meeting_stem(stem)[0]:
                stems.setdefault(stem, {}).setdefault("goals", {})[gm.group(1)] = path
            continue
        suffix = next((s for s in _MEETING_ARTIFACT_SUFFIXES
                       if path.name.endswith(s)), None)
        if suffix is None:
            continue
        stem = path.name[:-len(suffix)]
        if _split_meeting_stem(stem)[0]:
            stems.setdefault(stem, {})[suffix] = path

    out: list[dict] = []
    for stem, files in stems.items():
        wav = files.get("wav", recordings_dir / f"{stem}.wav")
        meeting_md = files.get(".meeting.md")
        interview_md = files.get(".interview.md")
        sharing_md = files.get(".sharing.md")
        legacy_md = files.get(".md")
        if meeting_md is not None:
            md_path, md_mode = meeting_md, "meeting"
        elif interview_md is not None:
            md_path, md_mode = interview_md, "interview"
        elif sharing_md is not None:
            md_path, md_mode = sharing_md, "sharing"
        elif legacy_md is not None:
            md_path, md_mode = legacy_md, "meeting"
        else:
            md_path, md_mode = None, None

        goal_paths = files.pop("goals", {})
        existing = [p for p in [*files.values(), *goal_paths.values()] if p.exists()]
        mtime = max((p.stat().st_mtime for p in existing), default=0)
        out.append({
            "wav_path": wav,
            "audio_exists": wav.exists(),
            "stem": stem,
            "mtime": mtime,
            "has_md": md_path is not None or bool(goal_paths),
            "has_polish": ".polish.txt" in files,
            "has_raw": ".raw.txt" in files,
            "md_path": md_path,
            "md_mode": md_mode,
            "meeting_md_path": meeting_md,
            "interview_md_path": interview_md,
            "sharing_md_path": sharing_md,
            "polish_path": files.get(".polish.txt"),
            "raw_path": files.get(".raw.txt"),
            # goal id → output path, for the 自定义目标 outputs.
            "goal_paths": goal_paths,
        })
    return sorted(out, key=lambda item: item["mtime"], reverse=True)


def _sanitize_meeting_custom_name(name: str) -> str:
    """Strip filesystem-hostile characters from a user-provided custom name.

    Reserved characters across macOS / Windows / Linux are mapped to ``_``.
    Leading / trailing dots and whitespace are stripped. Returns ``""`` when
    the input is empty after sanitisation — callers should treat that as
    "drop the custom-name segment entirely".
    """
    import re
    cleaned = re.sub(r'[\\/:\*\?"<>\|\x00-\x1f]', "_", name or "")
    return cleaned.strip().strip(".").strip()


def _rename_meeting_files(wav_path: Path, new_custom_name: str | None) -> Path | None:
    """Rename a meeting's ``.wav`` and every companion file sharing the
    same stem prefix to use a new custom-name segment.

    The new stem is ``<timestamp>`` (when ``new_custom_name`` is empty) or
    ``<timestamp>.<sanitised_custom_name>``. Refuses to proceed when:

      * ``wav_path`` doesn't match the timestamp pattern
      * any target filename already exists (collision)
      * sanitisation reduces the requested name to empty AND the existing
        stem already has no custom segment (no-op)

    Returns the new ``.wav`` ``Path`` on success, even if the audio itself was
    already deleted and only companion artifacts remain.
    """
    old_stem = wav_path.stem
    ts, _old_custom = _split_meeting_stem(old_stem)
    if not ts:
        return None
    clean = _sanitize_meeting_custom_name(new_custom_name or "")
    new_stem = f"{ts}.{clean}" if clean else ts
    if new_stem == old_stem:
        return wav_path  # no change requested

    parent = wav_path.parent
    siblings: list[Path] = []
    prefix = old_stem + "."
    for f in parent.iterdir():
        if not f.is_file():
            continue
        if f.name == old_stem + ".wav" or f.name.startswith(prefix):
            siblings.append(f)
    if not siblings:
        return None

    moves: list[tuple[Path, Path]] = []
    for f in siblings:
        suffix_part = f.name[len(old_stem):]  # ".wav", ".raw.txt", ...
        target = f.with_name(new_stem + suffix_part)
        if target.exists() and target != f:
            _log("REC", f"rename collision: {target.name} already exists; aborting")
            return None
        moves.append((f, target))

    for src, dst in moves:
        src.rename(dst)
        _log("REC", f"rename: {src.name} → {dst.name}")
    return parent / (new_stem + ".wav")


def _delete_meeting_files(wav_path: Path) -> tuple[int, list[str]]:
    """Delete a meeting's ``.wav`` and every companion file sharing the
    same stem prefix (``.raw.txt``, ``.polish.txt``, ``.meeting.md``,
    ``.interview.md``, ``.sharing.md``, ``.meta.json``, legacy ``.md``,
    …).

    Returns ``(deleted_count, errors)`` where ``errors`` is a list of
    human-readable ``"<filename>: <reason>"`` strings for files that
    couldn't be removed. A missing ``wav_path`` is allowed when companion
    artifacts remain, so History can remove an audio-deleted meeting.
    """
    stem = wav_path.stem
    parent = wav_path.parent
    if not parent.exists():
        return 0, []
    prefix = stem + "."
    targets: list[Path] = []
    for f in parent.iterdir():
        if not f.is_file():
            continue
        if f.name == stem + ".wav" or f.name.startswith(prefix):
            targets.append(f)
    deleted = 0
    errors: list[str] = []
    for f in targets:
        try:
            f.unlink()
            deleted += 1
            _log("REC", f"delete: {f.name}")
        except Exception as e:
            errors.append(f"{f.name}: {type(e).__name__}: {e}")
            _log("ERR", f"delete failed {f.name}: {type(e).__name__}: {e}")
    return deleted, errors


# ── 日程关联（Google 日历 / Notion，经由 Claude CLI 的 MCP 连接器）──────────────
#
# 为什么不自己做 Google OAuth：桌面端 OAuth 需要 client secret + 本地回调服务
# + token 落盘，而用户的 Claude CLI 已经连好了 Google Calendar 连接器。实测
# `claude -p ... --allowedTools mcp__claude_ai_Google_Calendar__list_events`
# 在无人值守子进程里可用（约 20 s 返回 JSON）；不带 --allowedTools 则被拒
# （`permission not granted (non-interactive session)`）。后者是好事：现有的
# polish / notes 调用是裸 `claude -p`，天然拿不到任何工具，不会在总结中途跑去
# 调 API；日程抓取是一次单独的、白名单收窄的只读调用。
#
# 全部失败路径都必须降级而不是抛错——录音永远比日程重要，这与本项目
# "captions failing never affects recording" 是同一条纪律。日志类别 [CAL]。

# 按 URL 识别服务，而不是按 server 名字。名字随用户配置而变（claude.ai 连接器
# 叫「claude.ai Google Calendar」，用户自己加的可能叫「google-calendar」），而
# --allowedTools 的工具名是从 server 名机械派生的，认错名字的表现是"权限没批"
# 而不是"找不到工具"，极易误诊成用户没连接。
_CALENDAR_SERVICES: dict = {
    "calendar": {
        "url_hints": ("calendarmcp.googleapis.com", "calendar.googleapis.com"),
        "name_hints": ("google calendar", "calendar"),
        "tools": ("list_events", "search_events"),
        # 日历连不上 = 功能不成立；Notion 连不上只是少一份背景资料。
        # 合成一个门槛会让 Notion 掉线时整个日程关联不可用。
        "required": True,
    },
    "notion": {
        "url_hints": ("mcp.notion.com",),
        "name_hints": ("notion",),
        "tools": ("notion-fetch",),
        "required": False,
    },
}

# `claude mcp list` 的一行：`<name>: <url> - <status>`。stdio server 的中段是
# 命令行而不是 URL，一样能匹配（我们只按 URL 关键字认服务）。
_MCP_LIST_LINE_RE = re.compile(r"^(?P<name>.+?):\s+(?P<url>\S.*?)\s+-\s+(?P<status>.+?)\s*$")

# The CLI reports usage exhaustion on stderr with a non-zero exit. It is not
# a connector fault — the preflight will report every service healthy while
# every call fails — so it needs its own state, and the reset time it prints
# is the single most useful thing to show the user.
_CLI_QUOTA_RE = re.compile(
    r"(session limit|usage limit|rate limit|quota)", re.IGNORECASE)
_CLI_CAPACITY_RE = re.compile(
    r"(?:selected\s+model\s+is\s+at\s+capacity|model\s+is\s+at\s+capacity|"
    r"model\s+capacity|temporarily\s+(?:overloaded|unavailable))",
    re.IGNORECASE)
_CLI_RESET_RE = re.compile(r"resets?\s+([^\n\\]+)", re.IGNORECASE)


def _cli_quota_detail(text: str) -> "str | None":
    """Return a human reset hint when `text` is a usage-limit refusal.

    ``None`` means "not a quota problem"; ``""`` means it is one but the CLI
    didn't say when it resets.
    """
    blob = (text or "").strip()
    if not blob or not _CLI_QUOTA_RE.search(blob):
        return None
    m = _CLI_RESET_RE.search(blob)
    return m.group(1).strip() if m else ""


def _cli_capacity_detail(text: str) -> bool:
    """Return whether a CLI error is retryable by changing the model."""
    return bool(_CLI_CAPACITY_RE.search((text or "").strip()))


_MCP_STATUS_CONNECTED = "connected"
_MCP_STATUS_NEEDS_AUTH = "needs_auth"
_MCP_STATUS_MISSING = "missing"

# 全量 `claude mcp list` 会健康检查所有 server（实测 65 个 → 25 s），只在首次
# 发现时跑一次并缓存；之后的复检走单个 `claude mcp get <name>`（实测 2.3 s）。
_mcp_discovery_cache: "dict | None" = None
_mcp_discovery_lock = threading.Lock()

_CALENDAR_CLI_TIMEOUT = 60      # mcp list / mcp get
_CALENDAR_FETCH_TIMEOUT = 180   # 带工具的 claude -p（实测日历约 20 s、Notion 约 86 s）


@dataclass
class CalendarEvent:
    """One calendar entry, as parsed from the model's JSON reply."""
    title: str
    start: str = ""          # "HH:MM"（本地时区，模型按 prompt 输出）
    end: str = ""
    attendees: "list[str]" = field(default_factory=list)
    location: str = ""
    links: "list[str]" = field(default_factory=list)

    @property
    def time_label(self) -> str:
        if self.start and self.end:
            return f"{self.start}–{self.end}"
        return self.start or ""

    def notion_links(self) -> "list[str]":
        return [u for u in self.links if "notion.so" in u or "notion.site" in u]


@dataclass
class CalendarStatus:
    """Result of the connection preflight.

    ``cli`` is one of ``ok`` / ``missing`` / ``not_logged_in`` / ``error``;
    ``services`` maps each key of ``_CALENDAR_SERVICES`` to one of the
    ``_MCP_STATUS_*`` constants. ``usable`` is what the UI gates on — it only
    requires the services marked ``required``.
    """
    cli: str = "ok"
    services: dict = field(default_factory=dict)
    servers: dict = field(default_factory=dict)   # key -> server name
    detail: str = ""
    # True when the CLI listed no `claude.ai …` connector at all. Those are
    # fetched with the CLI's claude.ai login, so they vanish together when it
    # expires, while locally configured servers (a user-scope `notion`) stay
    # connected — which made an expired login read as "Google Calendar was
    # never connected" even though claude.ai showed it connected.
    claudeai_missing: bool = False

    @property
    def usable(self) -> bool:
        if self.cli != "ok":
            return False
        return all(self.services.get(k) == _MCP_STATUS_CONNECTED
                   for k, s in _CALENDAR_SERVICES.items() if s["required"])

    def reason_key(self) -> str:
        """A stable key the UI turns into one actionable sentence.

        Deliberately granular: "同步失败" is exactly the useless message this
        whole preflight exists to avoid — each state maps to a different thing
        the user must go and do.
        """
        if self.cli == "missing":
            return "cal.err.cli_missing"
        if self.cli == "not_logged_in":
            return "cal.err.not_logged_in"
        if self.cli != "ok":
            return "cal.err.cli_error"
        for key, spec in _CALENDAR_SERVICES.items():
            if not spec["required"]:
                continue
            state = self.services.get(key)
            if state == _MCP_STATUS_MISSING:
                if self.claudeai_missing:
                    return "cal.err.claudeai_login"
                return "cal.err.connector_missing"
            if state == _MCP_STATUS_NEEDS_AUTH:
                return "cal.err.needs_auth"
        return ""


def _mcp_tool_prefix(server_name: str) -> str:
    """``claude.ai Google Calendar`` → ``mcp__claude_ai_Google_Calendar__``.

    The CLI derives tool names from the server name by replacing every
    non-alphanumeric character with ``_``. Verified against a live call:
    ``mcp__claude_ai_Google_Calendar__list_events`` is accepted, so this
    transformation must be applied to the DISCOVERED name rather than
    hardcoded — see the comment on `_CALENDAR_SERVICES`.
    """
    slug = re.sub(r"[^0-9A-Za-z]+", "_", server_name or "").strip("_")
    return f"mcp__{slug}__"


def _run_claude_cli(args: "list[str]", timeout: int) -> "tuple[int, str, str]":
    """Run the `claude` CLI. Returns ``(returncode, stdout, stderr)``.

    ``returncode`` is -1 when the binary could not be executed at all and -2
    on timeout, so callers can distinguish "not installed" from "ran and
    failed" without catching exceptions themselves. Never raises.

    -1 covers PermissionError as well as FileNotFoundError: a broken install
    (npm package present, native binary never downloaded, leaving a
    non-executable stub) is the same thing for the user to go and fix as a
    missing one, and routing it to the generic error state instead produced
    「无法查询 Claude 的连接状态」 — a dead end, which is exactly the useless
    message this preflight exists to avoid.
    """
    try:
        proc = subprocess.run(
            ["claude"] + args,
            capture_output=True, text=True, timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except OSError as e:
        return -1, "", f"claude not runnable: {type(e).__name__}: {e}"
    except subprocess.TimeoutExpired:
        return -2, "", f"timed out after {timeout}s"
    except Exception as e:                       # pragma: no cover - defensive
        return -3, "", f"{type(e).__name__}: {e}"
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def _mcp_status_from_text(text: str) -> str:
    """Map the CLI's status wording onto our three states."""
    low = (text or "").lower()
    if "needs authentication" in low or "not authenticated" in low:
        return _MCP_STATUS_NEEDS_AUTH
    if "connected" in low:
        return _MCP_STATUS_CONNECTED
    return _MCP_STATUS_MISSING


def _parse_mcp_list(text: str) -> "list[tuple[str, str, str]]":
    """Parse `claude mcp list` into ``[(name, url, status), …]``.

    Tolerant by design: the health-check banner, blank lines and any future
    decoration are skipped rather than treated as an error.
    """
    out: list[tuple[str, str, str]] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.lower().startswith("checking mcp"):
            continue
        m = _MCP_LIST_LINE_RE.match(line)
        if not m:
            continue
        out.append((m.group("name").strip(),
                    m.group("url").strip(),
                    _mcp_status_from_text(m.group("status"))))
    return out


def _match_mcp_service(key: str, servers: "list[tuple[str, str, str]]") -> "tuple[str, str] | None":
    """Pick the server backing service ``key``. URL match wins over name match."""
    spec = _CALENDAR_SERVICES[key]
    for name, url, status in servers:
        if any(h in url.lower() for h in spec["url_hints"]):
            return name, status
    for name, url, status in servers:
        if any(h in name.lower() for h in spec["name_hints"]):
            return name, status
    return None


def _is_claudeai_server(name: str) -> bool:
    return (name or "").lower().startswith("claude.ai ")


# A cached "missing" verdict is re-checked with a full sweep at most this
# often. Without it, logging back in left every automatic path (day-rollover
# refetch, sync-failure recheck) on the stale verdict until the user found
# 「重新检测」, because the cheap `mcp get` recheck only covers servers that
# were found in the first place.
_MCP_MISSING_REDISCOVER_SEC = 120


def _discover_mcp_servers(force: bool = False) -> "dict":
    """One full `claude mcp list` sweep, cached for the process lifetime.

    Returns ``{"cli": <state>, "servers": {key: (name, status)}, "detail": …}``.
    """
    global _mcp_discovery_cache
    with _mcp_discovery_lock:
        if _mcp_discovery_cache is not None and not force:
            return _mcp_discovery_cache
        rc, out, err = _run_claude_cli(["mcp", "list"], _CALENDAR_CLI_TIMEOUT)
        if rc == -1:
            result = {"cli": "missing", "servers": {}, "detail": err}
        elif rc != 0 and not out.strip():
            blob = (err or out).strip()
            low = blob.lower()
            cli = "not_logged_in" if ("login" in low or "auth" in low) else "error"
            result = {"cli": cli, "servers": {}, "detail": blob[:300]}
        else:
            parsed = _parse_mcp_list(out)
            found = {}
            for key in _CALENDAR_SERVICES:
                hit = _match_mcp_service(key, parsed)
                found[key] = hit if hit else None
            result = {"cli": "ok", "servers": found, "detail": "",
                      "claudeai_seen": any(_is_claudeai_server(n)
                                           for n, _u, _s in parsed)}
        result["at"] = time.time()
        _mcp_discovery_cache = result
        _log("CAL", "discover: cli={} claudeai_seen={} {}".format(
            result["cli"], result.get("claudeai_seen"),
            " ".join(f"{k}={(v[1] if v else 'missing')}"
                     for k, v in result["servers"].items()) or "(no servers)"))
        return result


def _calendar_preflight(force: bool = False, quick: bool = True) -> CalendarStatus:
    """Check that the CLI and the MCP connectors are usable.

    ``quick`` re-checks each already-discovered server with `claude mcp get`
    (~2 s each) instead of a full list sweep (~25 s), which is what makes this
    cheap enough to run when a sync fails: connector auth expires mid-session,
    so the startup verdict is stale exactly when it matters most.
    """
    disc = _discover_mcp_servers(force=force)
    if (not force and disc["cli"] == "ok"
            and any(disc["servers"].get(k) is None
                    for k, spec in _CALENDAR_SERVICES.items() if spec["required"])
            and time.time() - disc.get("at", 0) > _MCP_MISSING_REDISCOVER_SEC):
        disc = _discover_mcp_servers(force=True)
    st = CalendarStatus(cli=disc["cli"], detail=disc.get("detail", ""))
    st.claudeai_missing = disc["cli"] == "ok" and not disc.get("claudeai_seen", True)
    if st.cli != "ok":
        for key in _CALENDAR_SERVICES:
            st.services[key] = _MCP_STATUS_MISSING
        _log("CAL", f"preflight: cli={st.cli} detail={st.detail[:120]!r}")
        return st
    for key, hit in disc["servers"].items():
        if not hit:
            st.services[key] = _MCP_STATUS_MISSING
            continue
        name, status = hit
        st.servers[key] = name
        if quick:
            rc, out, err = _run_claude_cli(["mcp", "get", name], _CALENDAR_CLI_TIMEOUT)
            if rc == -1:
                st.cli = "missing"
                status = _MCP_STATUS_MISSING
            elif "no mcp server named" in (out + err).lower():
                status = _MCP_STATUS_MISSING
                if _is_claudeai_server(name):
                    st.claudeai_missing = True
            elif out.strip():
                status = _mcp_status_from_text(out)
        st.services[key] = status
    _log("CAL", "preflight: " + " ".join(
        f"{k}={v}" for k, v in st.services.items())
        + f" usable={st.usable} claudeai_missing={st.claudeai_missing}")
    return st


_CALENDAR_PROMPT = (
    "List my Google Calendar events for {day} (local time). "
    "Output ONE JSON array and nothing else — no prose, no markdown fence. "
    'Each element: {{"title":str,"start":"HH:MM","end":"HH:MM",'
    '"attendees":[str],"location":str,"links":[str]}}. '
    '"links" holds any URLs found in the event description. '
    "Use null for anything unavailable. Output [] if there are no events."
)


def _calendar_provider_chain(cfg: dict) -> "list[str]":
    """Return the configured Calendar/Notion provider order."""
    cal_cfg = (cfg or {}).get("calendar") or {}
    if "provider_chain" in cal_cfg:
        raw = cal_cfg.get("provider_chain")
    elif "provider" in cal_cfg:
        # Compatibility for config files written before provider_chain was
        # introduced. An explicit legacy provider means single-provider mode.
        raw = cal_cfg.get("provider")
    else:
        raw = ["claude-mcp", "codex_personal"]
    if isinstance(raw, str):
        raw = raw.split(",")
    if not isinstance(raw, (list, tuple)):
        raw = ["claude-mcp", "codex_personal"]
    result = []
    for name in raw:
        name = str(name or "").strip()
        if name and name not in result:
            result.append(name)
    return result or ["claude-mcp", "codex_personal"]


def _calendar_timeout(cfg: dict) -> int:
    try:
        return int(((cfg or {}).get("calendar") or {}).get("timeout")
                   or _CALENDAR_FETCH_TIMEOUT)
    except (TypeError, ValueError):
        return _CALENDAR_FETCH_TIMEOUT


def _calendar_codex_config(provider: str, cfg: dict) -> "dict | None":
    """Resolve a non-MCP Calendar provider from the shared LLM config."""
    if provider == "codex":
        # A short-lived compatibility alias for early config files. Calendar
        # fallback must be personal, never the proxy profile.
        provider = "codex_personal"
    if provider == "codex_personal":
        return _llm_provider_config(provider, cfg)
    return None


def _calendar_provider_error(errors: "list[str]") -> str:
    """Use one stable UI key after every configured provider has failed."""
    return "cal.err.providers" if len(errors) > 1 else (errors[0] if errors else
                                                          "cal.err.unknown")


def _parse_calendar_json(text: str) -> "list[CalendarEvent]":
    """Parse the model's reply into events, defensively.

    The reply is model-generated, so it gets the same treatment as
    `_parse_caption_review`: find the JSON array even when it arrives wrapped
    in a fence or a sentence, and drop individual malformed entries rather
    than failing the whole batch. A title is the only mandatory field —
    without it there is nothing to name a recording after.
    """
    blob = (text or "").strip()
    if not blob:
        return []
    start, end = blob.find("["), blob.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        rows = json.loads(blob[start:end + 1])
    except Exception:
        return []
    if not isinstance(rows, list):
        return []
    events: list[CalendarEvent] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        title = (row.get("title") or "").strip() if isinstance(row.get("title"), str) else ""
        if not title:
            continue

        def _str(v) -> str:
            return v.strip() if isinstance(v, str) else ""

        def _list(v) -> "list[str]":
            if not isinstance(v, list):
                return []
            return [x.strip() for x in v if isinstance(x, str) and x.strip()]

        events.append(CalendarEvent(
            title=title,
            start=_str(row.get("start")),
            end=_str(row.get("end")),
            attendees=_list(row.get("attendees")),
            location=_str(row.get("location")),
            links=_list(row.get("links")),
        ))
    return events


def _calendar_events(day: str, cfg: dict,
                     status: "CalendarStatus | None" = None
                     ) -> "tuple[list[CalendarEvent], str]":
    """Fetch ``day`` using the configured MCP/Codex provider chain."""
    chain = _calendar_provider_chain(cfg)
    timeout = _calendar_timeout(cfg)
    st = status
    errors: list[str] = []
    for provider in chain:
        if provider == "claude-mcp":
            st = st or _calendar_preflight()
            if not st.usable:
                reason = st.reason_key() or "cal.err.unknown"
                errors.append(reason)
                _log("CAL", f"fetch {day}: Claude MCP unavailable ({reason}); "
                              "trying next provider")
                continue
            server = st.servers.get("calendar", "")
            if not server:
                errors.append("cal.err.connector_missing")
                continue
            prefix = _mcp_tool_prefix(server)
            tools = ",".join(
                prefix + t for t in _CALENDAR_SERVICES["calendar"]["tools"])
            t0 = time.time()
            rc, out, err = _run_claude_cli(
                ["-p", _CALENDAR_PROMPT.format(day=day),
                 "--allowedTools", tools], timeout)
            took = time.time() - t0
            if rc == -2:
                _log("CAL", f"fetch {day}: Claude timeout after {timeout}s")
                errors.append("cal.err.timeout")
                continue
            if rc != 0:
                blob = (err or out)
                _log("CAL", f"fetch {day}: Claude rc={rc} err={blob[:200]!r}")
                quota = _cli_quota_detail(blob)
                if quota is not None:
                    st.detail = quota
                    errors.append("cal.err.quota")
                elif "NO_TOOL" in out:
                    errors.append(_calendar_rediagnose())
                else:
                    errors.append("cal.err.unknown")
                continue
            events = _parse_calendar_json(out)
            if not events and "NO_TOOL" in out:
                _log("CAL", f"fetch {day}: Claude NO_TOOL reply="
                              f"{out.strip()[:200]!r} tools={tools}")
                errors.append(_calendar_rediagnose())
                continue
            if not events and out.strip() and "[]" not in out:
                _log("CAL", f"fetch {day}: Claude unparseable reply="
                              f"{out.strip()[:200]!r}")
                errors.append("cal.err.bad_reply")
                continue
            _log("CAL", f"fetch {day}: Claude returned {len(events)} event(s) "
                          f"took={took:.1f}s")
            return events, ""

        elif provider in ("codex_personal", "codex"):
            pcfg = _calendar_codex_config(provider, cfg)
            if pcfg is None:
                errors.append("cal.err.provider_config")
                continue
            try:
                reply = _llm_codex_cli(
                    _CALENDAR_PROMPT.format(day=day),
                    f"Calendar({day})·{provider}", timeout, pcfg)
            except _PipelineCancelled:
                raise
            except _LLMCallFailed as e:
                _log("CAL", f"fetch {day}: {provider} failed ({e.kind}) "
                              f"{e.message[:200]}")
                errors.append("cal.err.timeout" if e.kind == "timeout"
                              else "cal.err.quota" if e.kind in
                              ("quota", "model_quota") else "cal.err.unknown")
                continue
            events = _parse_calendar_json(reply)
            if not events and reply.strip() and "[]" not in reply:
                errors.append("cal.err.bad_reply")
                continue
            _log("CAL", f"fetch {day}: {provider} returned {len(events)} event(s)")
            return events, ""
        else:
            errors.append("cal.err.provider_config")
            _log("CAL", f"fetch {day}: unknown provider {provider!r}")

    return [], _calendar_provider_error(errors)


def _calendar_rediagnose() -> str:
    """Turn a failed sync into a specific, actionable reason.

    Connector authorisation expires while the app is running, so the verdict
    cached at launch is stale precisely when a sync starts failing. Costs one
    ~2 s `mcp get` per service.
    """
    st = _calendar_preflight(force=True)
    return st.reason_key() or "cal.err.bad_reply"


_NOTION_PROMPT = (
    "Fetch this Notion page and output ONLY its text content as plain text "
    "(no preamble, no markdown fence). Keep it under 4000 characters. "
    "If it cannot be fetched, output exactly NO_TOOL.\n{url}"
)


def _fetch_notion_context(urls: "list[str]", cfg: dict,
                          status: "CalendarStatus | None" = None
                          ) -> "list[dict]":
    """Fetch the Notion pages linked from an event's description.

    Runs on a background thread DURING recording, never in the pipeline: the
    measured cost is ~86 s per page, which is free against a 30-minute
    recording and a visible stall in front of note generation. Results land in
    the `.meta.json` sidecar. Never raises — Notion is optional by design.
    """
    chain = _calendar_provider_chain(cfg)
    timeout = _calendar_timeout(cfg)
    docs: list[dict] = []
    for url in urls:
        for provider in chain:
            if provider == "claude-mcp":
                st = status or _calendar_preflight()
                server = st.servers.get("notion", "")
                if (st.cli != "ok"
                        or st.services.get("notion") != _MCP_STATUS_CONNECTED
                        or not server):
                    _log("CAL", f"notion: Claude MCP unavailable "
                                  f"(status={st.services.get('notion')}); next")
                    continue
                tools = ",".join(
                    _mcp_tool_prefix(server) + t
                    for t in _CALENDAR_SERVICES["notion"]["tools"])
                t0 = time.time()
                rc, out, err = _run_claude_cli(
                    ["-p", _NOTION_PROMPT.format(url=url),
                     "--allowedTools", tools], timeout)
                body = (out or "").strip()
                if rc == 0 and body and not body.startswith("NO_TOOL"):
                    docs.append({"url": url, "text": body[:4000]})
                    _log("CAL", f"notion: Claude ok url={url[:80]} "
                                  f"chars={len(body)} took={time.time() - t0:.1f}s")
                    break
                quota = _cli_quota_detail(err or body)
                _log("CAL", f"notion: Claude failed url={url[:80]} rc={rc} "
                              + (f"(usage limit, resets {quota})" if quota
                                 else f"reply={body[:120]!r}"))
            elif provider in ("codex_personal", "codex"):
                pcfg = _calendar_codex_config(provider, cfg)
                if pcfg is None:
                    continue
                try:
                    body = _llm_codex_cli(
                        _NOTION_PROMPT.format(url=url),
                        f"Notion({url[:50]})·{provider}", timeout, pcfg).strip()
                except _PipelineCancelled:
                    raise
                except _LLMCallFailed as e:
                    _log("CAL", f"notion: {provider} failed url={url[:80]} "
                                  f"({e.kind}) {e.message[:160]}")
                    continue
                if not body or body.startswith("NO_TOOL"):
                    _log("CAL", f"notion: {provider} empty/NO_TOOL url={url[:80]}")
                    continue
                docs.append({"url": url, "text": body[:4000]})
                _log("CAL", f"notion: {provider} ok url={url[:80]} "
                              f"chars={len(body)}")
                break
    return docs


# 标题里出现这些词就预选对应模式；用户在录音页仍可改。
_CALENDAR_MODE_HINTS = (
    ("interview", ("面试", "interview", "candidate")),
    ("sharing", ("分享", "sharing", "share out", "tech talk", "培训", "workshop")),
)


def _calendar_mode_guess(title: str) -> str:
    low = (title or "").lower()
    for mode, hints in _CALENDAR_MODE_HINTS:
        if any(h in low for h in hints):
            return mode
    return "meeting"


def _event_is_meeting_like(ev: CalendarEvent) -> bool:
    """Whether an event may be auto-selected (it stays hand-pickable either way).

    A personal reminder, a lunch block or a language class shouldn't silently
    name a recording. Requiring either a second attendee or a conferencing
    link is what separates "a meeting" from "a slot in my day".
    """
    if len(ev.attendees) >= 2:
        return True
    return any(h in u.lower() for u in ev.links
               for h in ("meet.google.com", "zoom.us", "teams.microsoft"))


def _pick_current_event(events: "list[CalendarEvent]", now: "datetime | None" = None,
                        window_min: int = 15) -> "CalendarEvent | None":
    """The event to pre-select: the one happening now, else the one about to.

    Only `_event_is_meeting_like` entries qualify for AUTO selection.
    """
    now = now or datetime.now()
    minutes = now.hour * 60 + now.minute
    best, best_delta = None, None
    for ev in events:
        if not _event_is_meeting_like(ev):
            continue
        s, e = _hhmm_minutes(ev.start), _hhmm_minutes(ev.end)
        if s is None:
            continue
        if e is not None and s <= minutes < e:
            return ev
        delta = s - minutes
        if 0 <= delta <= window_min and (best_delta is None or delta < best_delta):
            best, best_delta = ev, delta
    return best


# How much worse it is for a recording to have started BEFORE an event than
# after it. Recordings are normally started once the meeting is already under
# way — you join, people talk, then someone remembers to hit record — while
# starting early happens occasionally and only by a minute or two. A symmetric
# distance therefore mis-ranks: a recording 10 minutes into meeting A would
# tie with meeting B starting 10 minutes later, when A is far more likely.
_EVENT_EARLY_WEIGHT = 3


def _hhmm_minutes(hhmm: str) -> "int | None":
    m = re.match(r"^(\d{1,2}):(\d{2})$", (hhmm or "").strip())
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def _event_rank_key(ev: CalendarEvent, rec_minutes: int) -> tuple:
    """Sort key for "which event is this recording?" — lower is better.

    Tier 0 is an event whose window CONTAINS the moment recording started,
    which is nearly always the answer. Everything else is ranked by distance
    from its start, with starting-before-the-meeting weighted
    `_EVENT_EARLY_WEIGHT`x worse than starting after.
    """
    start = _hhmm_minutes(ev.start)
    if start is None:
        return (3, 0)
    end = _hhmm_minutes(ev.end)
    if start <= rec_minutes and (end is None or rec_minutes <= end):
        return (0, rec_minutes - start)
    if rec_minutes > start:
        return (1, rec_minutes - start)
    return (1, (start - rec_minutes) * _EVENT_EARLY_WEIGHT)


def _rank_events_for_recording(events: "list[CalendarEvent]",
                               when: datetime) -> "list[CalendarEvent]":
    """That day's events, most-likely-match first, for the rename pickers."""
    rec_minutes = when.hour * 60 + when.minute
    return sorted(events, key=lambda e: _event_rank_key(e, rec_minutes))


def _recording_started_at(wav_path: "Path") -> "datetime | None":
    """Parse the recording's own timestamp stem (`YYYYmmdd_HHMMSS`)."""
    ts, _custom = _split_meeting_stem(Path(wav_path).stem)
    if not ts:
        return None
    try:
        return datetime.strptime(ts, "%Y%m%d_%H%M%S")
    except ValueError:
        return None


# Events are cached per DAY, in memory AND on disk. Disk matters because the
# fetch costs ~20-30 s: without it every app launch stares at 「正在读取日程…」
# before the list is usable, and renaming several recordings from one day pays
# the call again each time.
#
# Freshness is asymmetric because the underlying data is. A PAST day's
# calendar is effectively immutable — it can be served from disk forever. TODAY
# is mutable: a meeting can be added, moved or cancelled while the app is
# closed, so it is revalidated once its entry is older than
# `_CALENDAR_TODAY_TTL_SEC`. The UI serves the stale copy INSTANTLY and swaps
# in the refreshed one when it lands (stale-while-revalidate), which is what
# makes the list available at launch without ever showing a wrong one for long.
# day -> (fetched_at_epoch, events). The timestamp is kept in MEMORY too, not
# just on disk: reading a stale day off disk populates this dict, and if the
# entry were events-only the staleness would be lost at that moment — the
# revalidation would then hit the memo and never refetch. Measured: a stale
# entry was painted correctly as fresh=False, then "refreshed" straight out of
# the cache, leaving an event that no longer exists on screen.
_calendar_day_cache: "dict[str, tuple[float, list[CalendarEvent]]]" = {}
_calendar_day_lock = threading.Lock()
_calendar_cache_loaded = False
_CALENDAR_CACHE_FILE = CONFIG_DIR / "calendar_cache.json"
_CALENDAR_TODAY_TTL_SEC = 600          # 10 min — survives rapid restarts
_CALENDAR_CACHE_MAX_DAYS = 60          # bound the file; older entries pruned


def _calendar_cache_path() -> Path:
    # Read through the module global so tests can redirect it, the same way
    # HOTWORD_FILE is redirected.
    return _CALENDAR_CACHE_FILE


def _load_calendar_cache() -> dict:
    """Read the on-disk cache. A broken file is ignored, never fatal —
    stale-or-absent calendar data must not break the app."""
    global _calendar_cache_loaded
    path = _calendar_cache_path()
    if not path.exists():
        _calendar_cache_loaded = True
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        days = data.get("days") if isinstance(data, dict) else None
        out = days if isinstance(days, dict) else {}
    except Exception as e:
        _log("ERR", f"calendar cache read: {type(e).__name__}: {e}")
        out = {}
    _calendar_cache_loaded = True
    return out


def _save_calendar_cache(days: dict) -> None:
    """Atomic write, pruned to the most recent `_CALENDAR_CACHE_MAX_DAYS`.

    Lives in CONFIG_DIR (outside the repository) because it holds meeting
    titles and attendee names — the same reason the `.meta.json` sidecars sit
    beside the recordings rather than in the project.
    """
    path = _calendar_cache_path()
    try:
        kept = dict(sorted(days.items())[-_CALENDAR_CACHE_MAX_DAYS:])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"days": kept}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, path)
    except Exception as e:
        _log("ERR", f"calendar cache write: {type(e).__name__}: {e}")


def _event_to_dict(ev: CalendarEvent) -> dict:
    return {"title": ev.title, "start": ev.start, "end": ev.end,
            "attendees": list(ev.attendees), "location": ev.location,
            "links": list(ev.links)}


def _event_from_dict(d: dict) -> "CalendarEvent | None":
    if not isinstance(d, dict) or not (d.get("title") or "").strip():
        return None
    return CalendarEvent(
        title=d["title"], start=d.get("start") or "", end=d.get("end") or "",
        attendees=[a for a in (d.get("attendees") or []) if isinstance(a, str)],
        location=d.get("location") or "",
        links=[u for u in (d.get("links") or []) if isinstance(u, str)])


def _calendar_cache_get(day: str, now: "float | None" = None
                        ) -> "tuple[list[CalendarEvent] | None, bool]":
    """``(events, is_fresh)`` for ``day``; ``(None, False)`` on a miss.

    ``is_fresh`` is False for a TODAY entry past its TTL — callers may still
    show those events, they just also need to revalidate.
    """
    with _calendar_day_lock:
        hit = _calendar_day_cache.get(day)
    if hit is None:
        entry = _load_calendar_cache().get(day)
        if not isinstance(entry, dict):
            return None, False
        events = [e for e in (_event_from_dict(d)
                              for d in entry.get("events") or []) if e]
        hit = (float(entry.get("fetched_at") or 0), events)
        with _calendar_day_lock:
            _calendar_day_cache[day] = hit
    fetched_at, events = hit
    if day < datetime.now().strftime("%Y-%m-%d"):
        return list(events), True       # a past day cannot change any more
    age = (now or time.time()) - fetched_at
    return list(events), age <= _CALENDAR_TODAY_TTL_SEC


def _calendar_cache_put(day: str, events: "list[CalendarEvent]") -> None:
    stamp = time.time()
    with _calendar_day_lock:
        _calendar_day_cache[day] = (stamp, list(events))
    days = _load_calendar_cache()
    days[day] = {"fetched_at": stamp,
                 "events": [_event_to_dict(e) for e in events]}
    _save_calendar_cache(days)


def _calendar_events_cached(day: str, cfg: dict,
                            status: "CalendarStatus | None" = None,
                            force: bool = False
                            ) -> "tuple[list[CalendarEvent], str]":
    """`_calendar_events` with the two-level per-day cache.

    Failures are NOT cached — a transient connector problem would otherwise
    poison that day for the whole session (and, now, across restarts).
    """
    if not force:
        hit, fresh = _calendar_cache_get(day)
        if hit is not None and fresh:
            _log("CAL", f"fetch {day}: {len(hit)} event(s) from cache")
            return hit, ""
    events, err = _calendar_events(day, cfg, status=status)
    if not err:
        _calendar_cache_put(day, events)
    return events, err


def _meta_path(wav_path: Path) -> Path:
    """``<stem>.meta.json`` beside the recording.

    Built from ``.stem`` rather than ``with_suffix`` chaining: a custom-name
    segment makes the stem itself dotted (``20260831_110000.DBA Weekly
    Meeting``), and ``with_suffix`` would treat that segment as the suffix and
    eat it — every recording in a given second would then share one sidecar,
    and the rename / delete cascades (which match on ``<stem>.``) would miss it.
    """
    return wav_path.with_name(wav_path.stem + ".meta.json")


def _write_meeting_meta(wav_path: Path, data: dict) -> bool:
    """Write / merge the `.meta.json` sidecar next to a recording.

    Lives beside the .wav in RECORDINGS_DIR — outside the repository — so
    attendee names never come near version control. Merges rather than
    overwrites so the Notion fetch landing later doesn't wipe the calendar
    block written at record time. Never raises.
    """
    path = _meta_path(wav_path)
    try:
        existing = {}
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8")) or {}
            except Exception:
                existing = {}
        existing.update(data)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(existing, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, path)
        _log("CAL", f"meta: wrote {path.name} keys={sorted(existing)}")
        return True
    except Exception as e:
        _log("ERR", f"meta write {path.name}: {type(e).__name__}: {e}")
        return False


def _read_meeting_meta(wav_path: Path) -> dict:
    """Read the `.meta.json` sidecar, or ``{}`` when absent / malformed."""
    path = _meta_path(wav_path)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as e:
        _log("ERR", f"meta read {path.name}: {type(e).__name__}: {e}")
        return {}


# Attendee entries that are rooms / resources rather than people. Google
# returns meeting rooms in the same guest list as humans («CN-HQ-6-(6S1)
# Amsterdam (8)»), and feeding a room code to the polish prompt as a person
# would invite the model to attribute speech to it.
# `\b` is not usable for the CJK alternatives: there is no word boundary
# between 第三 and 会议室, so \b会议室\b never matches inside a real room name.
_ROOM_HINT_RE = re.compile(
    r"(^|\s)(CN|US|EU|HK|SG|UK)[-_][A-Z0-9]{1,4}[-_]|"      # site-room codes
    r"\(\d{1,3}\)\s*$|"                                      # trailing capacity
    r"(?<![0-9a-z])(room|resource)(?![0-9a-z])|"             # ASCII, boundary-aware
    r"会议室|会议厅",                                          # CJK, substring
    re.IGNORECASE)


def _calendar_people(ev_meta: dict) -> "list[str]":
    """Attendee display names with rooms, resources and the location removed.

    The remaining strings are still raw display names ("Qiu Yi Ran, Leo",
    "jane.doe@example.com") — callers decide whether they want them as prose
    (the roster) or mined into hotword tokens.
    """
    location = (ev_meta.get("location") or "").strip()
    out: list[str] = []
    for raw in ev_meta.get("attendees") or []:
        name = (raw or "").strip()
        if not name or name == location:
            continue
        if _ROOM_HINT_RE.search(name):
            continue
        out.append(name)
    return out


def _calendar_roster(meta: dict) -> str:
    """The 、-joined attendee list injected into the polish prompt.

    This is what lets the proofreading step turn `[说话人2]` into a real
    person: without it the prompt can only say "don't invent identities",
    which is why every transcript so far carries anonymous speaker numbers.
    """
    cal = (meta or {}).get("calendar") or {}
    people = _calendar_people(cal)
    return "、".join(people)


def _calendar_background(meta: dict, limit: int = 6000) -> str:
    """The linked Notion pages as prompt text for the notes step.

    Capped because it is reference material, not the subject: the transcript
    must stay the dominant signal in that prompt.
    """
    docs = (meta or {}).get("notion") or []
    chunks: list[str] = []
    used = 0
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        text = (doc.get("text") or "").strip()
        if not text:
            continue
        url = (doc.get("url") or "").strip()
        head = f"【{url}】\n" if url else ""
        piece = head + text
        if used + len(piece) > limit:
            piece = piece[:max(0, limit - used)]
        if not piece:
            break
        chunks.append(piece)
        used += len(piece)
        if used >= limit:
            break
    # Truncate the JOINED text, not just the pieces: the separators are part
    # of what the model has to read, so counting only the pieces lets the
    # real payload creep past the cap once there are several documents.
    return "\n\n".join(chunks)[:limit]


def _calendar_hotword_terms(meta: dict) -> "list[str]":
    """Attendee names mined into ASR hotword candidates.

    Reuses the Notion importer's name miner, which already knows that a
    bilingual display name yields BOTH halves, that an email login must be
    dropped, and that two-letter romanised syllables collide with ordinary
    speech.
    """
    cal = (meta or {}).get("calendar") or {}
    people = _calendar_people(cal)
    if not people:
        return []
    return _notion_hotword_candidates(people, [], limit=60)


def _meeting_context(wav_path: "Path | None") -> "tuple[str, str]":
    """``(roster, background)`` for a recording, from its `.meta.json`.

    Returns empty strings when there is no sidecar — which is the normal case
    for anything recorded before the calendar linkage existed, or with it off.
    """
    if wav_path is None:
        return "", ""
    try:
        meta = _read_meeting_meta(Path(wav_path))
    except Exception as e:                            # pragma: no cover
        _log("ERR", f"meeting context: {type(e).__name__}: {e}")
        return "", ""
    if not meta:
        return "", ""
    roster, background = _calendar_roster(meta), _calendar_background(meta)
    _log("CAL", f"context: roster={len(roster)}c background={len(background)}c "
                f"file={Path(wav_path).name}")
    return roster, background


def _event_to_meta(ev: CalendarEvent) -> dict:
    return {
        "calendar": {
            "title": ev.title,
            "start": ev.start,
            "end": ev.end,
            "attendees": list(ev.attendees),
            "location": ev.location,
            "links": list(ev.links),
            "mode_guess": _calendar_mode_guess(ev.title),
        }
    }


# ── 外部音频导入（iPhone .m4a / .mp3 / 等 → 16k mono PCM WAV）─────────────────

# Extensions we attempt to transcode via ffmpeg. The list is intentionally
# permissive — ffmpeg recognises far more, but these cover the common sources
# (iPhone voice memos, Zoom recordings, downloaded podcasts, etc.).
_IMPORTABLE_AUDIO_EXTS = frozenset({
    ".m4a", ".mp4", ".aac",
    ".mp3", ".mpga", ".mpeg",
    ".flac", ".ogg", ".opus",
    ".aif", ".aiff", ".aifc",
    ".wma", ".amr", ".caf",
    ".webm",
})


def _ffmpeg_path() -> "str | None":
    """Return the absolute path to `ffmpeg` if available, else None.

    Cached implicitly by `shutil.which` (it walks PATH; on macOS that's a few
    stat calls, fine to call ad-hoc). Returns None when ffmpeg isn't on PATH —
    callers surface the install hint.
    """
    import shutil
    return shutil.which("ffmpeg")


def _transcode_to_wav(src: Path, dst: Path) -> None:
    """Transcode `src` (any ffmpeg-recognised container) into a 16 kHz mono
    16-bit PCM WAV at `dst`. Format matches FunASR's expected input so the
    downstream pipeline doesn't need any special-case branch.

    Raises `RuntimeError` on ffmpeg failure with stderr included for
    debugging. Caller is responsible for choosing `dst` (we don't add
    suffixes — what's passed is what's written).
    """
    ffmpeg = _ffmpeg_path()
    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg not found on PATH. Install with `brew install ffmpeg` "
            "(macOS) or your distro's package manager."
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-ar", "16000",   # 16 kHz sample rate (FunASR canonical input)
        "-ac", "1",       # mono
        "-c:a", "pcm_s16le",
        str(dst),
    ]
    _log("AUDIO", f"transcode: src={src.name!r} dst={dst.name!r}")
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, check=False,
        )
    except FileNotFoundError as e:
        raise RuntimeError(f"ffmpeg invocation failed: {e}") from e
    if proc.returncode != 0:
        err = (proc.stderr or "").strip() or "(no stderr)"
        _log("ERR", f"ffmpeg rc={proc.returncode}: {err[:500]}")
        raise RuntimeError(
            f"ffmpeg failed (exit code {proc.returncode}): {err[:500]}"
        )
    _log("AUDIO", f"transcode ok: {dst.name}")


def _import_audio_to_recordings(src: Path) -> Path:
    """Copy or transcode an external audio file into `RECORDINGS_DIR`,
    returning the canonical `.wav` Path it now lives at.

    Naming follows the existing `<timestamp>[.<custom>].wav` convention so
    every downstream helper (`_split_meeting_stem`, `_list_recordings`,
    `_rename_meeting_files`, `_delete_meeting_files`) keeps working without
    modification. The custom-name segment is the sanitised source stem, so
    `客户访谈.m4a` becomes `20260521_141500.客户访谈.wav`.

    Behavioural matrix:
      - .wav  → file is hard-copied (no transcode; format may already be
        FunASR-compatible PCM, and re-encoding would be wasteful).
      - other recognised audio extension → ffmpeg transcode to 16 kHz mono
        PCM WAV.
      - unrecognised extension → still attempted via ffmpeg (it might work);
        if ffmpeg fails the user gets the underlying error message.
    """
    import shutil
    if not src.exists():
        raise FileNotFoundError(f"audio file not found: {src}")
    if not src.is_file():
        raise ValueError(f"not a regular file: {src}")

    # `RECORDINGS_DIR` is a local in cmd_ui() / cmd_record(); this helper is
    # module-level so we recompute from CONFIG_DIR. Same path, same naming.
    recordings_dir = CONFIG_DIR / "recordings"
    recordings_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    custom = _sanitize_meeting_custom_name(src.stem)
    stem = f"{ts}.{custom}" if custom else ts
    dst = recordings_dir / f"{stem}.wav"
    # Disambiguate same-second collisions (rapid imports) by appending a
    # numeric suffix. Almost never happens in practice but cheap to handle.
    n = 2
    while dst.exists():
        dst = recordings_dir / f"{stem}_{n}.wav"
        n += 1

    if src.suffix.lower() == ".wav":
        shutil.copy2(src, dst)
        _log("AUDIO", f"import (wav copy): src={src.name!r} → {dst.name!r}")
        return dst

    _transcode_to_wav(src, dst)
    return dst


# ── 子命令 ────────────────────────────────────────────────────────────────────

def _cmd_devices_raw(cfg):
    """Print full CoreAudio diagnostic dump + current resolver decision.

    Same data is also mirrored into the daily log under [DEVICE-RAW] so future
    bug reports can correlate the user's complaint with the device topology at
    that moment.
    """
    if sys.platform != "darwin":
        print("[--raw] CoreAudio 原始转储仅在 macOS 可用")
        return

    dump = _coreaudio_device_raw_dump()
    pa_channels: dict[str, tuple[int, int]] = {}
    try:
        for d in sd.query_devices():
            pa_channels[d["name"]] = (d["max_input_channels"], d["max_output_channels"])
    except Exception as e:
        print(f"[--raw] PortAudio 枚举失败: {type(e).__name__}: {e}")

    plan = resolve_audio_devices(query_fresh=True)
    transport = _coreaudio_device_info()

    sep = "=" * 70
    print(f"\n{sep}\n原始 CoreAudio 设备转储\n{sep}\n")
    for i, e in enumerate(dump, 1):
        in_ch, out_ch = pa_channels.get(e["name"], (0, 0))
        cls = e["class_id"] or "''"
        tran = e["transport"] or "''"
        is_agg = e["class_id"] == "aagg"
        is_phys = _is_physical_output(e["name"], transport)
        prio = _transport_priority(e["name"], transport)

        cls_warn = f"  ⚠ status={e['class_status']}" if e["class_status"] else ""
        tran_warn = f"  ⚠ status={e['transport_status']}" if e["transport_status"] else ""
        agg_tag = "  ⚠ AGGREGATE" if is_agg else ""

        print(f"[#{i}] {e['name']}")
        print(f"     AudioObjectID:        {e['id']}")
        print(f"     Class:                {cls!r}{cls_warn}{agg_tag}")
        print(f"     Transport:            {tran!r}{tran_warn}")
        print(f"     Input/Output ch:      {in_ch} in / {out_ch} out")
        if e["sub_uids"]:
            print(f"     Sub-device UIDs ({len(e['sub_uids'])}):")
            for uid in e["sub_uids"]:
                print(f"       - {uid}")
        print(f"     → _is_physical_output: {is_phys}")
        print(f"     → _transport_priority: {prio}"
              f"{'  (next/built-in)' if prio == 1 else '  (rejected)' if prio == 9999 else '  (preferred/external)'}")
        print()

    print(f"{sep}\n当前 resolver 决策 (resolve_audio_devices)\n{sep}")
    print(f"  mic_name:             {plan.mic_name}")
    print(f"  sys_source_name:      {plan.sys_source_name}")
    print(f"  multi_output_name:    {plan.multi_output_name}")
    print(f"  restore_output_name:  {plan.restore_output_name}")
    print(f"  is_external_output:   {plan.is_external_output}")
    print(f"  warnings:             {plan.warnings}")
    print()

    # Mirror to the daily log so the same snapshot is available for retro analysis.
    _log_device_raw_dump(reason="devices-cli-raw")
    _log(
        "DEVICE",
        f"--raw plan: mic={plan.mic_name!r} sys={plan.sys_source_name!r} "
        f"multi={plan.multi_output_name!r} restore={plan.restore_output_name!r} "
        f"warnings={plan.warnings}",
    )


def cmd_devices(args, cfg):
    if getattr(args, "raw", False):
        _, restore = _setup_log_file()
        try:
            _cmd_devices_raw(cfg)
        finally:
            restore()
        return

    transport = _coreaudio_device_info()
    devs = _resolve_devices(cfg)
    auto_sys = devs["device_system_audio"]
    auto_mic = devs["device_mic"]
    auto_out_rec = devs["output_record"]
    auto_out_rest = devs["output_restore"]

    print("\n可用音频输入设备：\n")
    for dev in sd.query_devices():
        if dev["max_input_channels"] < 1:
            continue
        name = dev["name"]
        t = transport.get(name, "?")
        tags = []
        if name == auto_sys:
            tags.append("系统音频✓")
        if name == auto_mic:
            tags.append("麦克风✓")
        label = f"  [{'/'.join(tags)}]" if tags else ""
        print(f"  {name}  ({t}){label}")

    print("\n可用音频输出设备：\n")
    for dev in sd.query_devices():
        if dev["max_output_channels"] < 1:
            continue
        name = dev["name"]
        t = transport.get(name, "?")
        tags = []
        if name == auto_out_rec:
            tags.append("录音时切换✓")
        if name == auto_out_rest:
            tags.append("录音后还原✓")
        label = f"  [{'/'.join(tags)}]" if tags else ""
        print(f"  {name}  ({t}){label}")
    print()


def cmd_record(args, cfg):
    _, restore = _setup_log_file()
    try:
        _cmd_record_body(args, cfg)
    finally:
        restore()


def _cmd_record_body(args, cfg):
    recordings_dir = CONFIG_DIR / "recordings"
    recordings_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    audio_path = recordings_dir / f"{ts}.wav"
    bypass_mon = None

    # Install hotplug listeners so plug/unplug during recording wakes the recorder
    # within ~100 ms instead of the 1 s polling fallback.
    _install_device_listeners()
    # Run the 1 Hz audio-device monitor for the lifetime of this CLI command
    # so idle-window device changes (pre-recording, post-recording before
    # process exit) trigger restores just like in GUI mode.
    _get_audio_monitor().start()
    try:
        # Fresh resolve at the lifecycle boundary (no streams open yet → safe to
        # terminate/initialize PortAudio for a clean device snapshot).
        plan = resolve_audio_devices(query_fresh=True)

        if not plan.sys_source_name:
            print("[警告] 未找到 BlackHole 设备，系统音频将无法录制。请安装 BlackHole 2ch。", file=sys.stderr)
        if not plan.multi_output_name:
            print(
                "[提示] 未检测到 Multi-Output Device。请在『音频 MIDI 设置』里手动创建一个 "
                "包含 BlackHole 和你的扬声器/耳机的多输出设备，以便录音时仍能听到声音。",
                file=sys.stderr,
            )

        # Reset per-session gate at start-of-lifecycle so the start-time
        # switch decision below drives the _recording_did_switch flag.
        _recording_did_switch.clear()
        _log("AUDIO", "session gate cleared (did_switch=False at start-of-lifecycle)")

        # Snapshot raw CoreAudio topology before the dOut decision so logs
        # carry the exact class/transport state if a wrong restore later fires.
        _log_device_raw_dump(reason="recording-start:cli")

        # Switch the macOS default output to the Multi-Output Device so playing
        # apps route through both BlackHole and the user's speakers/headphones.
        # If dOut is already the Multi-Output Device (user has it as permanent
        # default), skip the switch entirely — no event delivered to audio
        # apps, no music pause, and the stop path will also be a no-op
        # (gated by _recording_did_switch).
        _prev_dout = _get_current_output_device()
        if plan.multi_output_name and _prev_dout != plan.multi_output_name:
            switch_output(plan.multi_output_name)
            _recording_did_switch.set()
            _log("AUDIO", f"start switch: from={_prev_dout!r} to={plan.multi_output_name!r} performed=True")
            print(f"[音频] 输出已切换至: {plan.multi_output_name}")
            print("[音频] 等待 1 秒让播放器重新路由...")
            time.sleep(1)
        else:
            _log("AUDIO", f"start switch: from={_prev_dout!r} to={plan.multi_output_name!r} performed=False")

        # Silence the Multi-Output's inactive physical sub-devices so the user
        # hears audio only through plan.restore_output_name (e.g. headphones
        # when plugged in). dOut is unchanged; BlackHole capture is unaffected.
        _reconcile_recording_mutes(plan)

        wanted = [n for n in (plan.sys_source_name, plan.mic_name) if n]
        role_labels = []
        if plan.sys_source_name:
            role_labels.append("system")
        if plan.mic_name:
            role_labels.append("mic")
        if not wanted:
            print("[错误] 没有可用的录音设备", file=sys.stderr)
            sys.exit(1)

        recorder = MultiStreamRecorder(wanted, cfg["sample_rate"], role_labels=role_labels)
        recorder.on_warning = lambda code: print(f"[警告] 录音异常: {code}", file=sys.stderr)
        recorder.on_device_added = lambda dev: print(f"[REC] 热插拔加入: {dev}", file=sys.stderr)

        print(f"\n[录音] 系统音频={plan.sys_source_name or '未找到'} | 麦克风={plan.mic_name or '未找到'}")
        print("[录音] 开始录音，按 Ctrl+C 停止...\n")

        recorder.start()
        bypass_mon = _start_bypass_monitor(cfg, plan)
        start_time = time.time()

        try:
            while True:
                elapsed = int(time.time() - start_time)
                m, s = divmod(elapsed, 60)
                print(f"\r  ● 录音中  {m:02d}:{s:02d}", end="", flush=True)
                time.sleep(0.5)
        except KeyboardInterrupt:
            print()

        recorder.stop()
        _stop_bypass_monitor(bypass_mon)
        bypass_mon = None
        duration = time.time() - start_time

        # Restore mute state on Multi-Output sub-devices BEFORE the dOut
        # restore, so any speakers we silenced come back at the moment dOut
        # returns to point at the user's physical output.
        _restore_all_recording_mutes()

        # Restore policy: skip switch_output if the current default is already a
        # physical device — switching pauses music apps. Re-detect current
        # physical device (the headphones the user might have plugged in /
        # unplugged mid-recording) for the actual restore target.
        stop_plan = resolve_audio_devices(query_fresh=True)
        restored = _restore_output_if_needed(stop_plan, reason="post-recording")
        if restored:
            print(f"[音频] 输出已还原至: {restored}")

        if not recorder.save(audio_path):
            print("[错误] 未录到任何音频")
            sys.exit(1)

        print(f"[录音] 完成，时长 {duration:.0f}s → {audio_path}\n")
    finally:
        _stop_bypass_monitor(bypass_mon)
        # Defensive: idempotent if the normal stop path already restored mutes;
        # critical if an exception interrupted the recording before that ran.
        try:
            _restore_all_recording_mutes()
        except Exception as e:
            _log("ERR", f"cmd_record restore_mutes: {type(e).__name__}: {e}")
        try:
            _get_audio_monitor().stop()
        except Exception as e:
            _log("ERR", f"cmd_record monitor.stop: {type(e).__name__}: {e}")
        _remove_device_listeners()

    mode = getattr(args, "mode", None) or cfg.get("mode", "meeting")
    if mode not in MODES:
        print(f"[错误] 未知模式 '{mode}'，可选：{list(MODES)}")
        sys.exit(1)

    transcribe_provider  = getattr(args, "transcribe_provider", None)  or cfg.get("transcribe_provider", "funasr")
    polish_provider      = getattr(args, "polish_provider", None)       or cfg.get("polish_provider", "codex_proxy")
    notes_provider       = getattr(args, "meeting_notes_provider", None) or cfg.get("meeting_notes_provider", "codex_proxy")

    raw_txt_path = audio_path.with_name(audio_path.stem + ".raw.txt")
    polish_path = audio_path.with_name(audio_path.stem + ".polish.txt")

    need_transcribe = not raw_txt_path.exists()
    need_polish = not polish_path.exists()

    # Calendar linkage, when the recording has a `.meta.json` sidecar:
    # the attendee roster lets polish put real names on [说话人N], and the
    # linked Notion pages give the notes step the meeting's background.
    roster, background = _meeting_context(audio_path)

    if need_transcribe and need_polish:
        transcript_raw, transcript_polished = transcribe_and_polish(
            audio_path, transcribe_provider, polish_provider, cfg, mode,
            roster=roster)
        raw_txt_path.write_text(transcript_raw, encoding="utf-8")
        polish_path.write_text(transcript_polished, encoding="utf-8")
    elif need_transcribe:
        print(f"[校对] 检测到已有校对文件 {polish_path.name}，跳过校对")
        transcript_raw = transcribe(audio_path, transcribe_provider, cfg)
        raw_txt_path.write_text(transcript_raw, encoding="utf-8")
        transcript_polished = polish_path.read_text(encoding="utf-8")
    elif need_polish:
        print(f"[转写] 检测到已有转写文件 {raw_txt_path.name}，跳过转写")
        transcript_raw = raw_txt_path.read_text(encoding="utf-8")
        transcript_polished = polish_transcript(transcript_raw, polish_provider, cfg,
                                                mode, roster)
        polish_path.write_text(transcript_polished, encoding="utf-8")
    else:
        print(f"[转写] 检测到已有转写文件 {raw_txt_path.name}，跳过转写")
        print(f"[校对] 检测到已有校对文件 {polish_path.name}，跳过校对")
        transcript_raw = raw_txt_path.read_text(encoding="utf-8")
        transcript_polished = polish_path.read_text(encoding="utf-8")

    print(f"\n[校对] 已保存: {polish_path}")
    print("\n── 校对后转写 " + "─" * 46)
    print(transcript_polished)
    print("─" * 60)

    notes_label = _MODE_LABELS_ZH.get(mode, _MODE_LABELS_ZH["meeting"])
    notes = generate_notes(transcript_polished, notes_provider, cfg, mode,
                           background=background, roster=roster)
    print(f"\n── {notes_label} " + "─" * (58 - len(notes_label)))
    print(notes)
    print("─" * 60)
    note_path = save_minutes(notes, audio_path, mode)
    print(f"\n✅ 完成！{notes_label}已保存: {note_path}")
    added_hw = _auto_update_hotwords(transcript_polished, notes_provider, cfg)
    if added_hw:
        print(f"[热词] 新增 {len(added_hw)} 个：{' '.join(added_hw)}"
              f"（已写入 config.jsonc，下次录音生效）")


def cmd_transcribe(args, cfg):
    _, restore = _setup_log_file()
    try:
        _cmd_transcribe_body(args, cfg)
    finally:
        restore()


def _cmd_transcribe_body(args, cfg):
    input_path = Path(args.file)
    if not input_path.exists():
        print(f"[错误] 文件不存在: {input_path}")
        sys.exit(1)

    mode = getattr(args, "mode", None) or cfg.get("mode", "meeting")
    if mode not in MODES:
        print(f"[错误] 未知模式 '{mode}'，可选：{list(MODES)}")
        sys.exit(1)

    transcribe_provider  = getattr(args, "transcribe_provider", None)   or cfg.get("transcribe_provider", "funasr")
    polish_provider      = getattr(args, "polish_provider", None)        or cfg.get("polish_provider", "codex_proxy")
    notes_provider       = getattr(args, "meeting_notes_provider", None) or cfg.get("meeting_notes_provider", "codex_proxy")

    # 支持直接传入 .raw.txt 或 .polish.txt，或传 .wav 自动检测跳过已完成步骤
    if input_path.suffix == ".txt" and input_path.stem.endswith(".polish"):
        # 直接传入 .polish.txt，跳过转写和校对
        audio_path = input_path.with_name(input_path.stem[:-10] + ".wav")
        polish_path = input_path
        print(f"[校对] 使用已有校对文件: {polish_path.name}（跳过转写和校对）")
        transcript_polished = polish_path.read_text(encoding="utf-8")
        transcript_raw = None
    elif input_path.suffix == ".txt" and input_path.stem.endswith(".raw"):
        # 直接传入 .raw.txt，跳过转写
        audio_path = input_path.with_name(input_path.stem[:-4] + ".wav")
        raw_txt_path = input_path
        polish_path = audio_path.with_name(audio_path.stem + ".polish.txt")
        print(f"[转写] 使用已有转写文件: {raw_txt_path.name}（跳过转写）")
        transcript_raw = raw_txt_path.read_text(encoding="utf-8")
        transcript_polished = None
    else:
        audio_path = input_path
        # Non-WAV input → transcode into RECORDINGS_DIR first so the
        # downstream pipeline (FunASR's `wave.open`, OpenAI/Gemini binary
        # upload) gets a clean PCM container. iPhone .m4a, Zoom .m4a,
        # downloaded .mp3, etc. all flow through here.
        if audio_path.suffix.lower() != ".wav":
            print(f"[导入] 检测到非 WAV 输入，转码到 16k mono PCM WAV…")
            try:
                audio_path = _import_audio_to_recordings(audio_path)
                print(f"[导入] 完成：{audio_path}")
            except Exception as e:
                print(f"[错误] 音频导入失败：{type(e).__name__}: {e}")
                sys.exit(1)
        raw_txt_path = audio_path.with_name(audio_path.stem + ".raw.txt")
        polish_path = audio_path.with_name(audio_path.stem + ".polish.txt")
        need_transcribe = not raw_txt_path.exists()
        need_polish = not polish_path.exists()
        # Calendar linkage, when the recording has a `.meta.json` sidecar:
        # the attendee roster lets polish put real names on [说话人N], and the
        # linked Notion pages give the notes step the meeting's background.
        roster, background = _meeting_context(audio_path)
        if need_transcribe and need_polish:
            transcript_raw, transcript_polished = transcribe_and_polish(
                audio_path, transcribe_provider, polish_provider, cfg, mode,
                roster=roster)
            raw_txt_path.write_text(transcript_raw, encoding="utf-8")
            polish_path.write_text(transcript_polished, encoding="utf-8")
        elif need_transcribe:
            print(f"[校对] 检测到已有校对文件 {polish_path.name}，跳过校对")
            transcript_raw = transcribe(audio_path, transcribe_provider, cfg)
            raw_txt_path.write_text(transcript_raw, encoding="utf-8")
            transcript_polished = polish_path.read_text(encoding="utf-8")
        else:
            print(f"[转写] 检测到已有转写文件 {raw_txt_path.name}，跳过转写")
            transcript_raw = raw_txt_path.read_text(encoding="utf-8")
            transcript_polished = None

    if transcript_polished is None:
        if polish_path.exists():
            print(f"[校对] 检测到已有校对文件 {polish_path.name}，跳过校对")
            transcript_polished = polish_path.read_text(encoding="utf-8")
        else:
            transcript_polished = polish_transcript(transcript_raw, polish_provider, cfg,
                                                mode, roster)
            polish_path.write_text(transcript_polished, encoding="utf-8")

    notes_label = _MODE_LABELS_ZH.get(mode, _MODE_LABELS_ZH["meeting"])
    print(f"\n[校对] 已保存: {polish_path}")
    print("\n── 校对后转写 " + "─" * 46)
    print(transcript_polished)
    print("─" * 60)

    notes = generate_notes(transcript_polished, notes_provider, cfg, mode,
                           background=background, roster=roster)
    print(f"\n── {notes_label} " + "─" * (58 - len(notes_label)))
    print(notes)
    print("─" * 60)
    note_path = save_minutes(notes, audio_path, mode)
    print(f"\n✅ 完成！{notes_label}已保存: {note_path}")
    added_hw = _auto_update_hotwords(transcript_polished, notes_provider, cfg)
    if added_hw:
        print(f"[热词] 新增 {len(added_hw)} 个：{' '.join(added_hw)}"
              f"（已写入 config.jsonc，下次录音生效）")


def cmd_config(args, cfg):
    if args.set:
        key, _, value = args.set.partition("=")
        key = key.strip()
        value = value.strip()
        # 尝试转成数字
        for cast in (int, float):
            try:
                value = cast(value)
                break
            except ValueError:
                pass
        cfg[key] = value
        save_config(cfg)
        print(f"✅ {key} = {value}")
    else:
        print(json.dumps(cfg, ensure_ascii=False, indent=2))


_NOTION_API = "https://api.notion.com/v1"
_NOTION_VERSION = "2022-06-28"


def _notion_request(path: str, token: str, payload: "dict | None" = None) -> dict:
    """One Notion API call. GET when `payload` is None, else POST.

    The token is read from the environment by the caller and never logged,
    stored or echoed — not in errors either, since those reach the console.
    Uses certifi's CA bundle for the same reason `_caption_download` does.
    """
    import json as _json
    import ssl
    import urllib.error
    import urllib.request
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    data = _json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{_NOTION_API}{path}",
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Notion-Version": _NOTION_VERSION,
            "Content-Type": "application/json",
        },
        method="POST" if data else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
            return _json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = _json.loads(e.read().decode("utf-8")).get("message", "")
        except Exception:
            pass
        raise RuntimeError(f"Notion API {path} 返回 {e.code}: {detail}") from None


def _notion_paginate(path: str, token: str, payload: "dict | None" = None,
                     max_pages: int = 20) -> "list[dict]":
    """Follow Notion's cursor pagination, bounded so a huge workspace can't
    turn a one-off import into an unbounded crawl."""
    out: "list[dict]" = []
    cursor = None
    for _ in range(max_pages):
        body = dict(payload or {})
        if payload is None and cursor:
            page = _notion_request(f"{path}?start_cursor={cursor}", token)
        else:
            if cursor:
                body["start_cursor"] = cursor
            page = _notion_request(path, token, body if payload is not None else None)
        out.extend(page.get("results") or [])
        if not page.get("has_more"):
            break
        cursor = page.get("next_cursor")
        if not cursor:
            break
    return out


def _notion_member_names(token: str) -> "list[str]":
    """Workspace member names — the highest-value slice for ASR hotwords,
    since names are the error class the recognizer misses most."""
    names = []
    for u in _notion_paginate("/users", token):
        if u.get("type") == "bot":
            continue
        name = (u.get("name") or "").strip()
        if name:
            names.append(name)
    return names


def _notion_titles(token: str) -> "list[str]":
    """Page + database titles — where project names and internal codenames live.

    Walks each result for any `title`-typed rich text rather than special-casing
    page vs database vs database-row shapes, which differ across API versions.
    """
    def _titles_in(node) -> "list[str]":
        found = []
        if isinstance(node, dict):
            if node.get("type") == "title" and isinstance(node.get("title"), list):
                found.append("".join(
                    part.get("plain_text", "") for part in node["title"]))
            elif isinstance(node.get("title"), list):
                found.append("".join(
                    part.get("plain_text", "") for part in node["title"]
                    if isinstance(part, dict)))
            for v in node.values():
                found.extend(_titles_in(v))
        elif isinstance(node, list):
            for v in node:
                found.extend(_titles_in(v))
        return found

    out = []
    for item in _notion_paginate("/search", token, {"page_size": 100}):
        out.extend(t.strip() for t in _titles_in(item) if t.strip())
    return out


def _notion_hotword_candidates(names: "list[str]", titles: "list[str]",
                               limit: int = 400) -> "list[str]":
    """Turn Notion names + titles into hotword candidates.

    Names become the form people SAY, and for a bilingual workspace that is
    BOTH halves of 「王小明 Aaron Wang」 — measured on a real 212-person
    engineering directory against a real transcript of the same team: the
    English given name was the spoken form for Aaron / Peter / Oliver (whose
    Chinese names never appear in the transcript at all), while 李雷 and 韩梅
    were spoken in Chinese. Keeping only the CJK run, as this did originally,
    threw away the useful half for three of the five names checked.

    Latin tokens must start capitalised and be at least 3 characters. An email
    login splits into lowercase fragments ("he.huang" → he / huang) which are
    common syllables that would bias real speech, and 2-letter tokens are
    romanised surname syllables (Li / Wu / Ma / Su / Ou / Ni) that collide
    with ordinary speech for no benefit — nobody says them alone. This keeps
    Aaron / Peter / Oliver / Zhang / Chen and drops the debris.

    Titles go through the existing rule-based miner
    (`_extract_hotword_candidates`) instead of being added verbatim — a title
    like 「2026 Q3 运维体系规划」 is a sentence, not a hotword.
    """
    out: "list[str]" = []
    for raw in names:
        name = re.sub(r"[（(\[].*?[)）\]]", " ", raw)       # drop "(Kevin)" etc.
        if "@" in name:                                     # an email, not a name
            name = name.split("@", 1)[0].replace(".", " ")
        # Both scripts, not one or the other: a bilingual display name carries
        # the Chinese name AND the English name people actually use.
        out.extend(re.findall(r"[一-鿿]{2,6}", name))
        out.extend(t for t in re.split(r"[\s_./-]+", re.sub(r"[一-鿿]", " ", name))
                   if len(t) >= 3 and t[:1].isupper() and t.isalpha())
    if titles:
        out.extend(_extract_hotword_candidates("。".join(titles)))
    seen, uniq = set(), []
    for t in out:
        k = t.lower()
        if k not in seen:
            seen.add(k)
            uniq.append(t)
    return uniq[:max(1, limit)]


def _wav_channels_by_role(path: Path) -> "tuple[dict, int]":
    """Split a recording into {role: samples}, mirroring how it was captured.

    `MultiStreamRecorder.save` writes channel 0 = system audio, channel 1 =
    microphone (the `wanted` order). Feeding them back as SEPARATE sources is
    what makes a replay faithful: the engine mixes and attributes them exactly
    as it would live. A mono file is treated as microphone-only.
    """
    with wave.open(str(path), "rb") as wf:
        sr, ch, n = wf.getframerate(), wf.getnchannels(), wf.getnframes()
        raw = np.frombuffer(wf.readframes(n), dtype=np.int16)
    data = raw.astype(np.float32) / 32768.0
    if ch <= 1:
        return {"mic": data}, sr
    frames = data.reshape(-1, ch)
    return {"system": frames[:, 0], "mic": frames[:, 1]}, sr


def cmd_captions(args, cfg):
    """`captions` 子命令：把已有录音回放进实时字幕引擎。"""
    _, restore = _setup_log_file()
    try:
        _cmd_captions_body(args, cfg)
    finally:
        restore()


def _cmd_captions_body(args, cfg):
    """Replay a WAV through LiveCaptionEngine with no audio devices involved.

    Playing a file through the speakers and letting the microphone pick it up
    is NOT a way to test caption changes: it adds a whole speaker → room →
    mic round trip, and a role-separated recording puts its speech on the
    channel the capture device does not carry. This feeds the samples straight
    into the engine instead, so two runs over the same file are comparable and
    a caption change can be judged without a room.
    """
    path = Path(args.file).expanduser()
    if not path.exists():
        print(f"[错误] 文件不存在: {path}")
        sys.exit(1)

    tracks, sr = _wav_channels_by_role(path)
    total_secs = max(len(v) for v in tracks.values()) / sr
    start = max(0.0, float(getattr(args, "start", 0) or 0))
    span = float(getattr(args, "seconds", 0) or 0)
    if start or span:
        a = int(start * sr)
        b = int((start + span) * sr) if span else None
        tracks = {k: v[a:b] for k, v in tracks.items()}
        total_secs = max(len(v) for v in tracks.values()) / sr

    cfg = copy.deepcopy(cfg)
    lc = cfg.setdefault("live_captions", {})
    # The review pass is time-driven and costs an LLM call per interval, so a
    # replay opts in explicitly; --review then forces one pass at the end over
    # everything that accumulated, which is the comparable thing to look at.
    lc.setdefault("review", {})["enabled"] = False
    # Endpoint overrides: one A/B is one command, so the thresholds under test
    # come from the flags rather than an edit to config.jsonc between runs.
    ep_override = {
        key: float(getattr(args, flag))
        for flag, key in (("rule1", "rule1_min_trailing_silence"),
                          ("rule2", "rule2_min_trailing_silence"),
                          ("rule3", "rule3_min_utterance_length"))
        if getattr(args, flag, None) is not None
    }
    if ep_override:
        ep = dict(lc.get("endpoint") or {})
        ep.update(ep_override)
        lc["endpoint"] = ep
    if getattr(args, "language", None):
        lc["language"] = args.language
    if getattr(args, "chunk_ms", None):
        lc["en_chunk_ms"] = args.chunk_ms
    if getattr(args, "mt", None):
        lc["mt_provider"] = args.mt
    if getattr(args, "translate_to", None):
        lc["translate_to"] = args.translate_to

    rows: dict = {}
    order: list = []
    trace: list = []
    live = not getattr(args, "quiet", False)
    # Events arrive from the ASR / MT / refine / speaker threads, so printing
    # needs serialising or lines interleave mid-character.
    out_lock = threading.Lock()
    # Hold our OWN stream handle instead of using print(). The refine worker
    # wraps every FunASR call in `_QuietCapture`, which swaps the
    # process-global sys.stdout for an in-memory buffer — so a plain print()
    # from this thread during one of those windows (seconds at a time, many
    # times a run) is diverted into that buffer and forwarded to the
    # file-only logger. Measured: a 4-minute replay emitted its header and
    # then nothing at all, report included, which is fatal for a command
    # whose entire purpose is printing a comparable report.
    stdout = sys.stdout

    def _emit_line(line: str) -> None:
        with out_lock:
            stdout.write(line + "\n")
            stdout.flush()

    def _say(line: str) -> None:
        if live:
            _emit_line(line)

    def on_event(ev):
        t = ev.get("type")
        trace.append(dict(ev, _t=time.time()))
        if t == "final":
            sid = ev["id"]
            rows[sid] = {"src": ev.get("text", ""), "dst": "",
                         "role": ev.get("role"), "speaker": None,
                         "revisions": 0}
            order.append(sid)
            _say(f"[{sid:3d}] {ev.get('text', '')}")
        elif t == "refined" and ev.get("id") in rows:
            rows[ev["id"]]["src"] = ev.get("text", "")
            rows[ev["id"]]["revisions"] += 1
            _say(f"[{ev['id']:3d}] ↻ {ev.get('text', '')}")
        elif t == "translation" and ev.get("id") in rows:
            rows[ev["id"]]["dst"] = ev.get("text", "")
            _say(f"[{ev['id']:3d}]   → {ev.get('text', '')}")
        elif t == "speaker" and ev.get("id") in rows:
            rows[ev["id"]]["speaker"] = ev.get("speaker")
            _say(f"[{ev['id']:3d}]   ⇢ 说话人{ev.get('speaker')}")
        elif t == "error":
            print(f"[字幕] 错误: {ev.get('message')}", file=sys.stderr)

    engine = LiveCaptionEngine(cfg, on_event)
    fast = bool(getattr(args, "fast", False))
    _emit_line(f"[字幕] 回放 {path.name} — {total_secs:.1f} 秒，"
               f"声源 {list(tracks)}，"
               f"{'超实时（分句会与实况不同）' if fast else '实时速度'}")
    if fast:
        # The ASR worker drains on a 250 ms WALL-CLOCK pacer, so feeding 10x
        # hands it 2.5 s per accept() — and `is_endpoint()` is checked once per
        # call, so sentence boundaries inside a batch collapse. Measured on the
        # same 104 s passage: 3 long run-on segments instead of 6. Fine for a
        # smoke test, useless for judging segmentation or comparing runs.
        _emit_line("[字幕] 提示：超实时模式下识别器每次收到的音频块变大，"
                   "断句会明显变少变长；对比字幕质量请用默认的实时速度。")
    engine.start()
    step = int(_CAPTION_PACER_INTERVAL * sr)
    n_samples = max(len(v) for v in tracks.values())
    next_note = _CAPTIONS_PROGRESS_EVERY_SEC
    try:
        for off in range(0, n_samples, step):
            for role, samples in tracks.items():
                chunk = samples[off:off + step]
                if chunk.size:
                    engine.feed(role, chunk, sr)
            fed = off / sr
            if fed >= next_note:
                next_note = fed + _CAPTIONS_PROGRESS_EVERY_SEC
                _emit_line(f"[字幕] … 已喂入 {fed:.0f}/{total_secs:.0f} 秒，"
                           f"定稿 {len(order)} 行")
            if fast:
                # Feeding faster than the ASR consumes would only pile audio
                # into the ring buffer (and past _CAPTION_RING_SECONDS it gets
                # dropped), so pace against the backlog rather than blindly.
                _captions_pace(engine)
            else:
                time.sleep(_CAPTION_PACER_INTERVAL)

        _emit_line(f"[字幕] 音频喂完，等待后台修正落地"
                   f"（上限 {args.wait:.0f} 秒）...")
        _captions_drain(engine, args.wait)
        if getattr(args, "review", False):
            _captions_force_review(engine)
    finally:
        engine.stop()

    asr = getattr(engine, "asr_backend", None)
    _captions_report(rows, order, trace, verbose=getattr(args, "trace", False),
                     stream=stdout,
                     asr=asr,
                     engine=engine,
                     audio_secs=total_secs,
                     endpoint=_caption_endpoint_rules(lc),
                     review_cfg=_deep_merge(
                         DEFAULT_CONFIG["live_captions"]["review"],
                         cfg.get("live_captions", {}).get("review", {})))


_CAPTIONS_PROGRESS_EVERY_SEC = 30.0


def _captions_pace(engine) -> None:
    """Yield to the workers, backing off while the ASR is behind.

    The replay can push samples far faster than the recognizer consumes them.
    `feed()` caps each source's backlog at `_CAPTION_RING_SECONDS` and DROPS
    the excess, so an unpaced replay would silently transcribe a fraction of
    the file.
    """
    for _ in range(400):                    # ≈ 10 s ceiling per chunk
        if engine.backlog_secs() < _CAPTION_RING_SECONDS / 2:
            return
        time.sleep(_CAPTION_PACER_INTERVAL / 10)


def _captions_drain(engine, timeout: float) -> None:
    """Wait for the async workers to catch up before tearing the engine down."""
    deadline = time.time() + max(0.0, timeout)
    while time.time() < deadline:
        pending = (engine._mt_queue.qsize() + engine._refine_queue.qsize()
                   + engine._spk_queue.qsize())
        if pending == 0:
            time.sleep(0.5)          # let the in-flight item finish
            if (engine._mt_queue.qsize() + engine._refine_queue.qsize()
                    + engine._spk_queue.qsize()) == 0:
                return
        time.sleep(0.25)
    _log("CAPTION", "replay drain timed out; some corrections may be missing")


def _captions_force_review(engine) -> None:
    """Run the batch re-check once over EVERYTHING, ignoring the trigger.

    The live pass slides a small window; this replay helper deliberately takes
    the whole buffer in one call so `captions <wav> --review` reports one
    comparable pass over the recording.
    """
    engine._review_enabled = True
    with engine._review_lock:
        batch = [dict(r) for r in engine._review_buffer[:engine._review_max_lines]]
        engine._review_pending = 0
    if not batch:
        print("[字幕] 复核：没有可复核的行")
        return
    print(f"[字幕] 复核 {len(batch)} 行（一次 LLM 调用）...")
    prompt = (
        _resolve_prompt(engine.cfg, "caption_review")
        .replace("{hotwords}", _cfg_hotword(engine.cfg) or "（无）")
        .replace("{lines}", _format_caption_review_lines(batch))
    )
    try:
        fixes = _parse_caption_review(engine._review_llm(prompt), batch)
    except Exception as e:
        print(f"[字幕] 复核失败: {type(e).__name__}: {e}", file=sys.stderr)
        return
    for row in batch:
        got = fixes.get(row["id"])
        if not got:
            continue
        text, dst = got
        if text != row["text"]:
            engine._emit(type="refined", id=row["id"], text=text)
        if dst and dst != row["dst"]:
            engine._emit(type="translation", id=row["id"], text=dst)


def _captions_report(rows: dict, order: list, trace: list, verbose: bool,
                     audio_secs: float = 0.0, endpoint: "dict | None" = None,
                     review_cfg: "dict | None" = None, stream=None,
                     asr=None, engine=None) -> None:
    """Emit the settled state as ONE flushed write.

    Built as a single string on purpose: the per-line prints were lost when
    the process ended before stdout's block buffer was flushed, so a long
    replay could finish having printed nothing at all.

    `stream` is the caller's own stdout handle, captured before any worker
    thread could install a `_QuietCapture` over the process-global one. Using
    print() here loses the entire report whenever a refine call happens to be
    in flight — measured on a 4-minute replay, which printed its header and
    nothing else.
    """
    out: list = []
    if verbose:
        out.append("\n── 事件轨迹 ──")
        for ev in trace:
            if ev.get("type") in ("partial", "partial_translation"):
                continue          # too noisy to diff; several per second
            body = {k: v for k, v in ev.items() if k not in ("type", "_t")}
            out.append(f"  {ev.get('type'):12s} {body}")

    out.append(f"\n── 字幕 ({len(order)} 行) ──")
    for sid in order:
        r = rows[sid]
        tag = ""
        if r["speaker"] is not None:
            tag = f"[说话人{r['speaker']}] "
        elif r["role"]:
            tag = f"[{r['role']}] "
        mark = f" ×{r['revisions']}" if r["revisions"] else ""
        out.append(f"[{sid:3d}]{mark} {tag}{r['src']}")
        out.append(f"      → {r['dst'] or '（无译文）'}")

    src_chars = sum(len(r["src"]) for r in rows.values())
    revised = sum(1 for r in rows.values() if r["revisions"])
    translated = sum(1 for r in rows.values() if r["dst"])
    speakers = {r["speaker"] for r in rows.values() if r["speaker"] is not None}
    out.append("\n── 汇总 ──")
    out.append(f"  定稿行数    : {len(order)}")
    out.append(f"  原文总字数  : {src_chars}")
    out.append(f"  被修正的行  : {revised}")
    out.append(f"  有译文的行  : {translated}/{len(order)}")
    out.append(f"  识别出说话人: {len(speakers)}")
    # Partials vs their translations: the ratio shows whether in-flight lines
    # actually get a translation on screen or the MT thread is falling behind.
    n_partial = sum(1 for ev in trace if ev.get("type") == "partial")
    n_ptrans = sum(1 for ev in trace if ev.get("type") == "partial_translation")
    out.append(f"  实时译文    : {n_ptrans} 次（未定稿行刷新 {n_partial} 次）")
    # How long a finalized line waits for its FIRST translation — what the
    # viewer experiences as "the translation shows up late".
    finals = {ev["id"]: ev["_t"] for ev in trace
              if ev.get("type") == "final" and "_t" in ev}
    waits = []
    for ev in trace:
        if ev.get("type") == "translation" and ev.get("id") in finals:
            waits.append(ev["_t"] - finals.pop(ev["id"]))
    if waits:
        waits.sort()
        out.append(f"  定稿→译文   : 中位 {waits[len(waits) // 2]:.2f}s，"
                   f"P90 {waits[int(len(waits) * 0.9)]:.2f}s，最长 {waits[-1]:.2f}s")
    words = sum(len(r["src"].split()) for r in rows.values())
    out.append(f"  英文词数    : {words}（按空格切分，中文行不准）")
    if asr is not None and getattr(asr, "audio_secs", 0):
        # RTF of the streaming decoder alone — what decides whether a model
        # keeps up live and how much CPU it takes from everything else.
        out.append(f"  识别模型    : {getattr(asr, 'model_name', '?')}")
        out.append(f"  解码耗时    : {asr.decode_secs:.1f}s / 音频 "
                   f"{asr.audio_secs:.0f}s（RTF {asr.decode_secs / asr.audio_secs:.3f}）")
    if engine is not None and getattr(engine, "mt_final_count", 0):
        out.append(f"  翻译模型    : {engine.mt_name or '?'}")
        calls = getattr(engine, "mt_unit_calls", 0)
        hits = getattr(engine, "mt_unit_hits", 0)
        if calls or hits:
            out.append(f"  按句翻译    : 模型调用 {calls} 次，复用缓存 {hits} 次")
        out.append(f"  翻译耗时    : 平均 {engine.mt_final_secs / engine.mt_final_count:.2f}s/行"
                   f"（{engine.mt_final_count} 行定稿）")

    # Segmentation block: the numbers a threshold A/B is decided on. Line
    # LENGTH is the payload (context per line for refine / review) and lines
    # per minute is the cost (each one is an LLM row to re-emit later), so
    # both are reported against the audio actually fed.
    if audio_secs > 0:
        lens = sorted(len(r["src"]) for r in rows.values())
        per_min = len(order) / (audio_secs / 60.0)
        median = lens[len(lens) // 2] if lens else 0
        out.append("\n── 断句 ──")
        if endpoint:
            out.append("  阈值        : " + " ".join(
                f"{k.split('_min_')[0]}={v:g}" for k, v in sorted(endpoint.items())))
        out.append(f"  音频时长    : {audio_secs / 60:.1f} 分钟")
        out.append(f"  行/分钟     : {per_min:.1f}")
        out.append(f"  平均行长    : {src_chars / max(1, len(order)):.1f} 字"
                   f"（中位 {median}，最长 {lens[-1] if lens else 0}）")
        # A review batch is one LLM call. At the measured 66 s median per
        # call, batches-per-hour is what says whether the pass keeps up.
        rc = review_cfg or {}
        interval = float(rc.get("interval_minutes") or 5) or 5
        max_lines = int(rc.get("max_lines") or 120)
        batches = max(1, math.ceil(per_min * interval / max(1, max_lines)))
        out.append(f"  复核批次    : 每 {interval:g} 分钟 {per_min * interval:.0f} 行 "
                   f"→ {batches} 批/周期（单批上限 {max_lines}）")
    out_stream = stream or sys.stdout
    out_stream.write("\n".join(out) + "\n")
    out_stream.flush()


def cmd_hotwords(args, cfg):
    _, restore = _setup_log_file()
    try:
        _cmd_hotwords_body(args, cfg)
    finally:
        restore()


def _hotwords_from_notion(args, cfg, hw_cfg: dict) -> None:
    """`hotwords --notion`: one-off import of member names, project names and
    terminology from a Notion workspace.

    Deliberately on demand rather than a background sync — the workspace does
    not change per meeting, and a scheduled crawl would be a standing network
    dependency for a tool that otherwise only talks to localhost and model
    downloads.

    The token comes from NOTION_TOKEN / NOTION_API_KEY in the environment and
    is never written to config, logged, or echoed in an error.
    """
    token = (os.environ.get("NOTION_TOKEN")
             or os.environ.get("NOTION_API_KEY") or "").strip()
    if not token:
        print("[热词] 需要 Notion token。请先创建一个 internal integration，"
              "把要读取的页面共享给它，然后：")
        print("    export NOTION_TOKEN=ntn_xxx   # 只从环境变量读取，不写入配置")
        print("    python3 meetingscribe.py hotwords --notion")
        sys.exit(1)

    limit = int(getattr(args, "notion_limit", 0) or 400)
    try:
        names = _notion_member_names(token)
        print(f"[热词] Notion 成员 {len(names)} 人")
        titles = _notion_titles(token)
        print(f"[热词] Notion 页面/数据库标题 {len(titles)} 条")
    except (RuntimeError, OSError) as e:
        print(f"[热词] Notion 拉取失败：{e}")
        sys.exit(1)

    cands = _notion_hotword_candidates(names, titles, limit=limit)
    print(f"[热词] 候选 {len(cands)} 个（上限 {limit}）")
    if not cands:
        print("[热词] 没有可用候选，未改动")
        return

    # Short pure-CJK terms are the measured danger: at scale they steal
    # ordinary speech (「分眼都在那边」→「分眼都郑娜边」). Report the count so
    # the effect is visible rather than silent, and let --min-cjk drop them.
    min_cjk = int(getattr(args, "min_cjk", 0) or 0)
    if min_cjk:
        before = len(cands)
        cands = [t for t in cands
                 if not all("一" <= c <= "鿿" for c in t) or len(t) >= min_cjk]
        print(f"[热词] 过滤掉 {before - len(cands)} 个短于 {min_cjk} 字的纯中文词")
    risky = [t for t in cands if all("一" <= c <= "鿿" for c in t) and len(t) <= 2]
    if risky:
        print(f"[热词] 注意：其中 {len(risky)} 个是 2 字纯中文词，"
              f"放大后容易抢走日常读音；如需剔除用 --min-cjk 3")

    if getattr(args, "dry_run", False):
        print("[热词] --dry-run，仅预览不写入：")
        print("  " + " ".join(cands))
        return

    # Pinned: these are authoritative workspace names, not guesses mined from
    # one meeting, so a rolling auto-extracted token must not evict them.
    added = _persist_hotwords(cands, cfg, hw_cfg.get("max_count", 1000),
                              pin=True)
    print(f"[热词] 新增 {len(added)} 个 → {HOTWORD_FILE.name}"
          f"（共 {len(((cfg.get('stt') or {}).get('funasr') or {}).get('hotword', '').split())} 个）")
    if added:
        print("  " + " ".join(added))
    print("[热词] 快速模式字幕需重启 app 才会用上新热词（识别器有缓存）")


def _hotwords_set_phrases(args, cfg) -> None:
    """`hotwords --phrase/--unphrase`: manage multi-word terms.

    They need their own store because the flat `hotword` string is
    space-separated, and most GCP service names are two words.
    """
    store = _load_hotword_store()
    have = {p.lower() for p in store["phrases"]}
    added, rejected, removed, missing = [], [], [], []
    for raw in (getattr(args, "phrase", None) or []):
        ph = " ".join(str(raw).split())
        if " " not in ph:
            rejected.append((ph, "单个词请用 hotword 行或 --pin"))
        elif ph.lower() in have:
            missing.append(ph)
        else:
            have.add(ph.lower())
            store["phrases"].append(ph)
            added.append(ph)
    for raw in (getattr(args, "unphrase", None) or []):
        ph = " ".join(str(raw).split())
        hit = next((p for p in store["phrases"] if p.lower() == ph.lower()), None)
        if hit:
            store["phrases"].remove(hit)
            removed.append(hit)
        else:
            missing.append(ph)

    merged = " ".join(store["terms"])
    try:
        _save_hotword_file(merged, store)
    except OSError as e:
        print(f"[热词] 写入失败：{type(e).__name__}: {e}")
        return
    if added:
        print(f"✅ 新增 {len(added)} 个多词术语：{' / '.join(added)}")
    if removed:
        print(f"✅ 移除 {len(removed)} 个：{' / '.join(removed)}")
    for ph, why in rejected:
        print(f"⚠️  跳过「{ph}」：{why}")
    if missing:
        print(f"（{len(missing)} 个已存在或本来就没有：{' / '.join(missing)}）")
    print(f"[热词] 单词 {len(store['terms'])} 个，多词术语 "
          f"{len(store['phrases'])} 个 → {HOTWORD_FILE.name}")
    print("[热词] 需重启 app 才会生效（识别器有缓存）")


def _hotwords_set_pins(args, cfg) -> None:
    """`hotwords --pin/--unpin`: mark terms as never-evictable, or release them.

    A pinned term that is not yet in the list is ADDED — pinning a name you
    know will come up is a reasonable thing to want to do in one command.
    """
    store = _load_hotword_store()
    current = ((cfg.get("stt") or {}).get("funasr") or {}).get("hotword", "") or ""
    if current.split():
        store["terms"] = current.split()
    known = {t.lower(): t for t in store["terms"]}

    added, pinned, unpinned, missing = [], [], [], []
    for raw in (getattr(args, "pin", None) or []):
        term = _clean_hotword_token(raw)
        if not 2 <= len(term) <= 32:
            missing.append(raw)
            continue
        low = term.lower()
        if low not in known:
            store["terms"].append(term)
            known[low] = term
            added.append(term)
        store["pinned"].add(low)
        pinned.append(known[low])
    for raw in (getattr(args, "unpin", None) or []):
        low = _clean_hotword_token(raw).lower()
        if low in store["pinned"]:
            store["pinned"].discard(low)
            unpinned.append(known.get(low, raw))
        else:
            missing.append(raw)

    merged = " ".join(store["terms"])
    cfg.setdefault("stt", {}).setdefault("funasr", {})["hotword"] = merged
    try:
        _save_hotword_file(merged, store)
    except OSError as e:
        print(f"[热词] 写入失败：{type(e).__name__}: {e}")
        return
    if pinned:
        print(f"✅ 已钉住 {len(pinned)} 个词（永不淘汰）：{' '.join(pinned)}")
    if added:
        print(f"   其中 {len(added)} 个是新加入词表的：{' '.join(added)}")
    if unpinned:
        print(f"✅ 已取消钉住 {len(unpinned)} 个：{' '.join(unpinned)}")
    if missing:
        print(f"⚠️  忽略 {len(missing)} 个（长度不合法或本来就没钉住）："
              f"{' '.join(str(m) for m in missing)}")
    print(f"[热词] 共 {len(merged.split())} 个，钉住 {len(store['pinned'])} 个"
          f" → {HOTWORD_FILE.name}")


def _cmd_hotwords_body(args, cfg):
    """`hotwords` 子命令：存量回填。

    扫描 recordings 下已有的 .polish.txt（方案 A 规则提取）与
    .meeting.md / .interview.md / .sharing.md（方案 B LLM 提取，纪要文本
    紧凑、分块并发调用），合并写回 config.jsonc 的 stt.funasr.hotword。
    日常增量由纪要流水线在每次生成后自动完成，无需手动跑本命令。
    """
    current = ((cfg.get("stt") or {}).get("funasr") or {}).get("hotword", "") or ""
    if getattr(args, "show", False):
        store = _load_hotword_store()
        terms = current.split() or store["terms"]
        print(f"当前热词（{len(terms)} 个，其中钉住 "
              f"{sum(1 for t in terms if t.lower() in store['pinned'])} 个）：")
        print(" ".join(terms) or "（空）")
        if store["pinned"]:
            print(f"\n钉住（永不淘汰）："
                  f"{' '.join(t for t in terms if t.lower() in store['pinned'])}")
        # Least recently used first: this is the eviction order, so it is the
        # useful view — these are the terms that go when the cap is reached.
        ranked = sorted(
            (t for t in terms if t.lower() not in store["pinned"]),
            key=lambda t: (store["last_seen"].get(t.lower(), 0),
                           store["hits"].get(t.lower(), 0)))
        if any(store["hits"].values()):
            print(f"\n最可能先被淘汰的 15 个（epoch={store['epoch']}）：")
            for t in ranked[:15]:
                print(f"  {t:24s} last_seen={store['last_seen'].get(t.lower(), 0)}"
                      f" hits={store['hits'].get(t.lower(), 0)}")
        else:
            print("\n（还没有命中历史；下一次生成纪要后开始记录）")
        return

    if getattr(args, "phrase", None) or getattr(args, "unphrase", None):
        _hotwords_set_phrases(args, cfg)
        return

    if getattr(args, "pin", None) or getattr(args, "unpin", None):
        _hotwords_set_pins(args, cfg)
        return

    hw_cfg = _deep_merge(DEFAULT_CONFIG["hotwords"], cfg.get("hotwords") or {})

    if getattr(args, "notion", False):
        _hotwords_from_notion(args, cfg, hw_cfg)
        return

    recordings_dir = CONFIG_DIR / "recordings"
    if not recordings_dir.exists():
        print(f"[热词] 录音目录不存在：{recordings_dir}")
        return

    candidates: "list[str]" = []
    # Text scanned for hit counting. Built from the rule pass, which always
    # runs — the LLM branch is optional (--no-llm), so a blob defined only
    # there would be undefined on that path.
    seen_text: "list[str]" = []

    polish_files = sorted(recordings_dir.glob("*.polish.txt"))
    print(f"[热词] 规则扫描 {len(polish_files)} 个 .polish.txt ...")
    for p in polish_files:
        try:
            body = p.read_text(encoding="utf-8")
        except OSError as e:
            print(f"[热词] 跳过 {p.name}：{e}")
            continue
        candidates += _extract_hotword_candidates(body)
        seen_text.append(body)

    note_files = sorted(
        f for suffix in _NOTES_SUFFIX.values()
        for f in recordings_dir.glob(f"*{suffix}"))
    if (not getattr(args, "no_llm", False)
            and hw_cfg.get("llm_extract", True) and note_files):
        import concurrent.futures
        provider = cfg.get("meeting_notes_provider", "codex_proxy")
        texts = []
        for f in note_files:
            try:
                texts.append(f.read_text(encoding="utf-8"))
            except OSError as e:
                print(f"[热词] 跳过 {f.name}：{e}")
        blob = "\n\n".join(texts)
        seen_text.append(blob)
        chunks = [blob[i:i + 12000] for i in range(0, len(blob), 12000)]
        print(f"[热词] LLM 提取（{provider}）：{len(note_files)} 份纪要 / "
              f"{len(chunks)} 块并发 ...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_extract_hotwords_llm, c, provider, cfg)
                    for c in chunks]
            for fut in futs:
                try:
                    candidates += fut.result()
                except (Exception, SystemExit) as e:
                    print(f"[热词] LLM 提取块失败：{type(e).__name__}: {e}")

    if not candidates:
        print("[热词] 未提取到候选热词")
        return
    # Backfill also carries the hit signal: these are the transcripts the
    # terms came from, so existing hotwords found in them count as in use.
    added = _persist_hotwords(candidates, cfg, int(hw_cfg.get("max_count", 100)),
                              transcript="\n\n".join(seen_text))
    total = len(((cfg.get("stt") or {}).get("funasr") or {})
                .get("hotword", "").split())
    if added:
        print(f"✅ 新增 {len(added)} 个热词（共 {total} 个），已写入 {HOTWORD_FILE.name}：")
        print("   " + " ".join(added))
    else:
        print(f"[热词] 无新增（共 {total} 个）")


# ── 桌面 UI (PyQt6 + PyQt6-Fluent-Widgets) ──────────────────────────────────
#
# The only desktop GUI for this project. Reached via ``python3
# meetingscribe.py ui``. Imports are lazy inside the function so that the
# headless / CLI subcommands (record / transcribe / devices / config) keep
# working when PyQt6 isn't installed; the GUI itself prints a helpful pip
# command and exits if the import fails.
#
# Features:
#   - Sidebar nav with THREE items (录音 / 历史 / 配置) inside a plain
#     QMainWindow + NavigationInterface — gives macOS native traffic
#     lights on the LEFT with standard ×/−/+ hover icons.
#   - Recording: no mic-selector row (always system audio + resolver-chosen
#     mic). Subtitle clarifies the two captured streams.
#   - History sidebar: live substring search; right-click → rename / delete
#     (cascades across every sibling file via _rename_meeting_files /
#     _delete_meeting_files).
#   - History view: four filter tabs (全部 / 已总结 / 已录音转文字 / 待处理).
#     Detail pane renders body differently per tab.
#   - Config view: SpinBox to bump the two concurrency limits at once
#     plus a raw editor for config.jsonc (JSONC-aware save via save_config).
#   - Pipeline prompts are user-editable via ``cfg["prompts"]`` —
#     overrideable from the JSONC editor.
#   - Live 中文 / EN toggle in the top bar (single button — flips every
#     translatable widget across all views).
#
# Future ideas: structured meta data (participants, todos, key points),
# waveform meter, account / settings panes.

def cmd_ui(args, cfg):
    """PyQt6 + PyQt6-Fluent-Widgets desktop GUI — the project's only UI.

    Run: ``python3 meetingscribe.py ui``
    Requires: ``python3 -m pip install PyQt6 PyQt6-Fluent-Widgets``

    Note: do NOT install ``PyQt-Fluent-Widgets`` (without the ``6``) — that one
    pulls in PyQt5 as a dependency and collides with PyQt6 in the same process
    (duplicate ObjC class registrations → QApplication construction abort on
    macOS). Always use the ``PyQt6-Fluent-Widgets`` package name.

    Wraps the body with _setup_log_file() (matching cmd_ui / cmd_record /
    cmd_transcribe) so every print() and `logging` WARNING+ record from the
    pipeline thread is timestamped and persisted to the daily log file.
    """
    _, restore = _setup_log_file()
    try:
        _cmd_ui_body(args, cfg)
    finally:
        restore()


def _cmd_ui_body(args, cfg):
    try:
        from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject, QThread, QPoint, QSize
        from PyQt6.QtGui import (
            QFont, QAction, QColor, QSyntaxHighlighter, QTextCharFormat,
            QTextCursor, QTextFormat, QGuiApplication, QIcon, QPainter, QPen,
            QBrush, QFontMetrics,
        )
        from PyQt6.QtWidgets import (
            QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFrame,
            QStackedWidget, QListWidgetItem, QFileDialog, QMenu, QInputDialog,
            QMessageBox, QPlainTextEdit, QPushButton, QDialog,
            QGridLayout, QSizePolicy, QComboBox, QLineEdit, QSpinBox, QSlider,
            QProgressBar, QListWidget, QTextEdit, QTextBrowser, QScrollArea,
            QStyledItemDelegate, QStyle, QLabel,
        )
        from qfluentwidgets import (
            NavigationInterface, NavigationItemPosition,
            FluentIcon, setTheme, Theme,
            PrimaryPushButton, PushButton, Slider, ListWidget,
            TextEdit, ProgressBar, SegmentedWidget, BodyLabel,
            StrongBodyLabel, TitleLabel, SubtitleLabel, CaptionLabel,
            SearchLineEdit, TextBrowser, ScrollArea, SpinBox,
            InfoBar, InfoBarPosition, SwitchButton, ComboBox, LineEdit,
            setThemeColor, setFontFamilies,
        )
    except ImportError as e:
        print(
            "[错误] ui 需要 PyQt6 和 PyQt6-Fluent-Widgets。\n"
            "请安装：\n"
            "    python3 -m pip install PyQt6 PyQt6-Fluent-Widgets\n"
            "注意：包名是 PyQt6-Fluent-Widgets，不是 PyQt-Fluent-Widgets。\n"
            "后者会拖入 PyQt5，与 PyQt6 在同一进程中冲突（ObjC class 重复注册）。\n"
            f"详细错误: {e}",
            file=sys.stderr,
        )
        sys.exit(1)

    # ── Native macOS controls ──────────────────────────────────────────────
    # qfluentwidgets draws Windows 11 controls; recolouring them still read as
    # "a Windows app in Mac colours". These names shadow the Fluent imports
    # with plain Qt widgets, which the platform's `macos` QStyle renders as
    # real AppKit controls (NSPopUpButton combos, native fields, overlay
    # scrollbars, native sliders / progress). Only the API the views use is
    # kept compatible. Kept from Fluent on purpose: SwitchButton (Qt has no
    # native toggle; Fluent's, in system blue, is close to NSSwitch), the
    # labels (plain QLabels with our fonts), SegmentedWidget, InfoBar toasts
    # and FluentIcon glyphs. Buttons are NOT native: AppKit's blue default
    # button only shows in the key window and only one per window, so the
    # Generate / Open states would be invisible. They are drawn like
    # SwiftUI's `.bordered` / `.borderedProminent` instead.

    def _as_qicon(icon, color: "str | None" = None):
        if icon is None or isinstance(icon, QIcon):
            return icon
        if hasattr(icon, "icon"):            # FluentIcon
            return icon.icon(color=QColor(color)) if color else icon.icon()
        return QIcon(icon)

    _BTN_QSS = (
        "PushButton {"
        "  background-color: #ffffff; color: #1d1d1f;"
        "  border: 1px solid #d2d2d7; border-radius: 7px; padding: 6px 14px;"
        "}"
        "PushButton:hover { background-color: #f5f5f7; }"
        "PushButton:pressed { background-color: #e8e8ed; }"
        "PushButton:disabled { color: #b0b0b5; background-color: #fafafa; border-color: #e3e3e8; }"
    )

    def _split_button_args(args):
        """Fluent buttons take (text, parent) or (icon, text, parent)."""
        args = list(args)
        icon = None
        if args and args[0] is not None and not isinstance(args[0], (str, QWidget)):
            icon = args.pop(0)
        text = args.pop(0) if args and isinstance(args[0], str) else ""
        parent = args.pop(0) if args else None
        return icon, text, parent

    class PushButton(QPushButton):
        def __init__(self, *args):
            icon, text, parent = _split_button_args(args)
            super().__init__(text, parent)
            if icon is not None:
                self.setIcon(icon)
            self.setStyleSheet(_BTN_QSS)

        def setIcon(self, icon):
            super().setIcon(_as_qicon(icon))

    class PrimaryPushButton(QPushButton):
        def __init__(self, *args):
            icon, text, parent = _split_button_args(args)
            super().__init__(text, parent)
            if icon is not None:
                self.setIcon(icon)
            self.setStyleSheet(
                "PrimaryPushButton {"
                "  background-color: #007aff; color: #ffffff;"
                "  border: 1px solid #007aff; border-radius: 7px; padding: 6px 14px;"
                "}"
                "PrimaryPushButton:hover { background-color: #0062cc; }"
                "PrimaryPushButton:pressed { background-color: #004fa3; }"
                "PrimaryPushButton:disabled { background-color: #9cc6ff; border-color: #9cc6ff; }")

        def setIcon(self, icon):
            super().setIcon(_as_qicon(icon, "#ffffff"))

    class ComboBox(QComboBox):
        pass

    class LineEdit(QLineEdit):
        pass

    class SearchLineEdit(QLineEdit):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setClearButtonEnabled(True)

    class SpinBox(QSpinBox):
        pass

    class Slider(QSlider):
        pass

    class ProgressBar(QProgressBar):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setTextVisible(False)

    class ListWidget(QListWidget):
        pass

    class TextEdit(QTextEdit):
        pass

    class TextBrowser(QTextBrowser):
        pass

    class ScrollArea(QScrollArea):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setFrameShape(QFrame.Shape.NoFrame)

    class _SidebarItem(QPushButton):
        """One row of the sidebar: icon + label, blue fill when selected
        (macOS source list). Fluent glyphs are re-tinted white on selection."""

        def __init__(self, icon, text, selectable, parent=None):
            super().__init__(text, parent)
            self._glyph = icon
            self.setCheckable(selectable)
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setIconSize(QSize(16, 16))
            self.setStyleSheet(
                "_SidebarItem { text-align: left; padding: 6px 10px; border: none;"
                "  border-radius: 7px; background: transparent; color: #1d1d1f; }"
                "_SidebarItem:hover { background-color: rgba(0, 0, 0, 0.05); }"
                "_SidebarItem:checked { background-color: #007aff; color: #ffffff; }")
            self.toggled.connect(self._tint)
            self._tint(False)

        def _tint(self, on: bool):
            self.setIcon(_as_qicon(self._glyph, "#ffffff" if on else "#3a3a3c"))

    class _Sidebar(QWidget):
        """Stand-in for Fluent's NavigationInterface with the subset of its
        API MainWindow uses: addItem / setCurrentItem / setExpandWidth."""

        def __init__(self, parent=None, **_ignored):
            super().__init__(parent)
            self.setObjectName("appSidebar")
            self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            self.setStyleSheet("#appSidebar { background-color: #e9e9ee; }")
            v = QVBoxLayout(self)
            v.setContentsMargins(10, 14, 10, 12)
            v.setSpacing(2)
            self._top = QVBoxLayout()
            self._top.setSpacing(2)
            self._bottom = QVBoxLayout()
            self._bottom.setSpacing(2)
            v.addLayout(self._top)
            v.addStretch(1)
            v.addLayout(self._bottom)
            self._items: dict = {}

        def addItem(self, routeKey, icon, text, onClick=None, selectable=True,
                    position=None, **_ignored):
            item = _SidebarItem(icon, text, selectable, self)
            if onClick is not None:
                item.clicked.connect(onClick)
            if selectable:
                item.clicked.connect(lambda _c=False, k=routeKey: self.setCurrentItem(k))
            bottom = position is not None and position == NavigationItemPosition.BOTTOM
            (self._bottom if bottom else self._top).addWidget(item)
            self._items[routeKey] = item
            return item

        def setCurrentItem(self, routeKey):
            for key, item in self._items.items():
                if item.isCheckable():
                    item.blockSignals(True)
                    item.setChecked(key == routeKey)
                    item.blockSignals(False)
                    item._tint(key == routeKey)

        def setExpandWidth(self, _w):
            pass

    NavigationInterface = _Sidebar

    RECORDINGS_DIR = CONFIG_DIR / "recordings"

    # ── Helpers ────────────────────────────────────────────────────────────

    def _list_recordings() -> list[dict]:
        """Scan audio files and surviving companion artifacts."""
        return _scan_meeting_artifacts(RECORDINGS_DIR)

    def _format_timestamp_label(stem: str) -> str:
        """``20260518_174926`` → ``2026/05/18 17:49``;
        ``20260518_174926.客户访谈`` → ``2026/05/18 17:49 · 客户访谈``."""
        ts, custom = _split_meeting_stem(stem)
        if not ts:
            return stem
        try:
            pretty = datetime.strptime(ts, "%Y%m%d_%H%M%S").strftime("%Y/%m/%d %H:%M")
        except ValueError:
            pretty = ts
        return f"{pretty} · {custom}" if custom else pretty

    def _audio_duration_secs(wav_path: Path) -> int | None:
        try:
            with wave.open(str(wav_path), "rb") as w:
                return int(w.getnframes() / max(w.getframerate(), 1))
        except Exception:
            return None

    def _format_duration(secs: int | None) -> str:
        if not secs:
            return _t("dur.unknown")
        if secs >= 3600:
            return _t("dur.hour_minute", h=secs // 3600, m=(secs % 3600) // 60)
        if secs >= 60:
            return _t("dur.minute", m=secs // 60)
        return _t("dur.second", s=secs)

    # Shared visual styling so RecordingInterface / HistoryInterface columns
    # share the same Fluent-light "card" look — a soft rounded background
    # with consistent internal padding. We use objectName-qualified QSS so
    # nested widgets (lists, buttons, etc.) are NOT inadvertently restyled.
    # macOS-style palette (System Settings look): gray window, white cards
    # with a hairline edge, system blue accent, gray secondary text.
    _ACCENT = "#007aff"
    _ACCENT_HOVER = "#0062cc"
    _ACCENT_PRESSED = "#004fa3"
    _WINDOW_BG = "#f0f0f3"
    _CARD_BG = "#ffffff"
    _SURFACE_ALT = "#f7f7f9"
    _HAIRLINE = "#e3e3e8"
    _TEXT_SECONDARY = "#86868b"
    _TEXT_SECTION = "#6e6e73"

    # Status rows draw a coloured dot rather than ✅ / ❌ emoji, which render
    # as large glossy icons and dominate the row.
    _TONE_COLORS = {"ok": "#34c759", "bad": "#ff3b30", "warn": "#ff9500",
                    "idle": "#aeaeb2"}

    def _status_html(text: str, tone: str) -> str:
        import html as _html
        dot = _TONE_COLORS.get(tone, _TONE_COLORS["idle"])
        return (f'<span style="color:{dot}; font-size:15px;">●</span>'
                f'&nbsp;&nbsp;{_html.escape(text)}')

    def _muted(label):
        """Secondary text: explanations under a row, hints, footnotes."""
        label.setStyleSheet(f"color: {_TEXT_SECONDARY};")
        return label

    def _section_label(label):
        """The small gray header above a group card."""
        label.setStyleSheet(f"color: {_TEXT_SECTION}; font-size: 13px; font-weight: 600;")
        return label

    def _style_reading_pane(view) -> None:
        """A text surface inside a card (caption pane, notes body): a soft
        inset panel instead of Fluent's white box with an accent underline."""
        view.setStyleSheet(
            f"QTextBrowser {{ background-color: {_SURFACE_ALT};"
            f" border: 1px solid {_HAIRLINE}; border-radius: 8px; padding: 6px; }}")

    class _EmptyState(QWidget):
        """Centred gray glyph + message laid over a pane with nothing to show
        yet (macOS / SwiftUI ContentUnavailableView). Follows the host's size
        through an event filter, so it needs no layout slot of its own.
        `opaque` paints the card background, hiding what is underneath."""

        def __init__(self, host: QWidget, icon, opaque: bool = False):
            super().__init__(host)
            self.setObjectName("emptyState")
            if opaque:
                self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
                self.setStyleSheet(f"#emptyState {{ background-color: {_CARD_BG};"
                                   f" border-radius: 12px; }}")
            else:
                self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            v = QVBoxLayout(self)
            v.setContentsMargins(40, 0, 40, 0)
            v.setSpacing(8)
            v.addStretch(1)
            self._icon = QLabel(self)
            self._icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._icon.setPixmap(_as_qicon(icon, "#b8b8bd").pixmap(QSize(44, 44)))
            self.title = QLabel(self)
            self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.title.setWordWrap(True)
            self.title.setStyleSheet("color: #6e6e73; font-size: 15px; font-weight: 500;")
            self.sub = QLabel(self)
            self.sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.sub.setWordWrap(True)
            self.sub.setStyleSheet(f"color: {_TEXT_SECONDARY}; font-size: 12px;")
            v.addWidget(self._icon)
            v.addSpacing(4)
            v.addWidget(self.title)
            v.addWidget(self.sub)
            v.addStretch(1)
            host.installEventFilter(self)
            self.setGeometry(host.rect())
            self.raise_()

        def set_text(self, title: str, sub: str = "") -> None:
            self.title.setText(title)
            self.sub.setText(sub)
            self.sub.setVisible(bool(sub))

        def eventFilter(self, obj, ev):
            if ev.type() == ev.Type.Resize:
                self.setGeometry(obj.rect())
            return False

    # Status pill colours (background, text) for the history list.
    _PILL_TONES = {
        "done": ("#e6f6ea", "#1e8e3e"),
        "transcribed": ("#e8f1ff", "#0a64d8"),
        "audio_only": ("#f0f0f2", "#6e6e73"),
        "audio_missing": ("#fdecea", "#c5372c"),
    }
    _ROW_ROLE = Qt.ItemDataRole.UserRole + 1

    class _MeetingRowDelegate(QStyledItemDelegate):
        """History rows as two-line cards: bold title + status pill, then a
        gray date · duration line. The row's display data lives in _ROW_ROLE
        ({title, meta, badge, tone}); the meeting dict stays in UserRole."""

        ROW_H = 58

        def sizeHint(self, option, index):
            return QSize(option.rect.width(), self.ROW_H)

        def paint(self, painter, option, index):
            d = index.data(_ROW_ROLE) or {}
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            r = option.rect.adjusted(2, 2, -2, -2)
            if option.state & QStyle.StateFlag.State_Selected:
                painter.setBrush(QColor("#e3eefe"))
            elif option.state & QStyle.StateFlag.State_MouseOver:
                painter.setBrush(QColor("#f4f4f7"))
            else:
                painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(r, 8, 8)

            pad = 10
            # pill (right side of the title line)
            bg, fg = _PILL_TONES.get(d.get("tone"), _PILL_TONES["audio_only"])
            pf = QFont(option.font)
            pf.setPixelSize(11)
            pfm = QFontMetrics(pf)
            badge = d.get("badge", "")
            pw = pfm.horizontalAdvance(badge) + 14
            ph = pfm.height() + 4
            px = r.right() - pad - pw
            py = r.top() + 9
            if badge:
                painter.setBrush(QColor(bg))
                painter.drawRoundedRect(px, py, pw, ph, ph / 2, ph / 2)
                painter.setFont(pf)
                painter.setPen(QColor(fg))
                painter.drawText(px, py, pw, ph, Qt.AlignmentFlag.AlignCenter, badge)

            tf = QFont(option.font)
            tf.setPixelSize(13)
            tf.setWeight(QFont.Weight.DemiBold)
            painter.setFont(tf)
            painter.setPen(QColor("#1d1d1f"))
            tw = (px - 8 if badge else r.right() - pad) - (r.left() + pad)
            title = QFontMetrics(tf).elidedText(d.get("title", ""),
                                                Qt.TextElideMode.ElideRight, tw)
            painter.drawText(r.left() + pad, r.top() + 8, tw, 20,
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
            mf = QFont(option.font)
            mf.setPixelSize(12)
            painter.setFont(mf)
            painter.setPen(QColor(_TEXT_SECONDARY))
            mw = r.width() - 2 * pad
            meta = QFontMetrics(mf).elidedText(d.get("meta", ""),
                                               Qt.TextElideMode.ElideRight, mw)
            painter.drawText(r.left() + pad, r.top() + 30, mw, 18,
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, meta)
            painter.restore()

    class _GroupCard(QFrame):
        """One settings group: a white rounded card whose rows are separated
        by inset hairlines, as in macOS System Settings. `add` takes a widget
        or a layout and inserts the divider itself, so callers never have to
        remember which row is first."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setObjectName("groupCard")
            self.setStyleSheet(
                f"#groupCard {{ background-color: {_CARD_BG}; "
                f"border: 1px solid {_HAIRLINE}; border-radius: 12px; }}")
            self._v = QVBoxLayout(self)
            self._v.setContentsMargins(16, 4, 16, 4)
            self._v.setSpacing(0)
            self._n = 0

        def add(self, item, divider: bool = True) -> None:
            if self._n and divider:
                line = QFrame(self)
                line.setObjectName("groupDivider")
                line.setFixedHeight(1)
                line.setStyleSheet(f"#groupDivider {{ background-color: {_HAIRLINE}; border: none; }}")
                self._v.addWidget(line)
            holder = QWidget(self)
            lay = QVBoxLayout(holder)
            lay.setContentsMargins(0, 11, 0, 11)
            if isinstance(item, QWidget):
                lay.addWidget(item)
            else:
                lay.addLayout(item)
            self._v.addWidget(holder)
            self._n += 1

    # Outer padding around every view's content, and the gap between the
    # recording view's two columns. Named rather than repeated per view
    # because the horizontal value had drifted (28 / 24 / 28), which made the
    # content shift sideways when switching tabs in the left nav.
    _VIEW_MARGIN_H = 14
    _VIEW_MARGIN_V = 24
    _VIEW_COL_GAP = 12

    class _MacAlert(QDialog):
        """macOS-style alert: a sheet sliding out of the window's title bar,
        a tinted glyph, a bold one-line question, a short gray explanation,
        and right-aligned buttons — the default (confirm) one blue, or red
        for a destructive action, as NSAlert does. Replaces QMessageBox,
        whose deprecated "?" icon and square buttons looked foreign, and
        whose button labels followed the macOS locale instead of our 中文 /
        EN toggle."""

        _KINDS = {"question": (FluentIcon.QUESTION, _ACCENT),
                  "destructive": (FluentIcon.DELETE, "#ff3b30"),
                  "warning": (FluentIcon.INFO, "#ff9500"),
                  "error": (FluentIcon.CANCEL, "#ff3b30"),
                  "info": (FluentIcon.INFO, _ACCENT)}

        def __init__(self, parent, title: str, msg: str, kind: str = "question",
                     confirm: "str | None" = None, cancel: "str | None" = None):
            host = parent.window() if parent is not None else None
            super().__init__(host)
            if sys.platform == "darwin" and host is not None:
                self.setWindowFlags(Qt.WindowType.Sheet)
            self.setWindowModality(Qt.WindowModality.WindowModal)
            self.setObjectName("macAlert")
            self.setStyleSheet(f"#macAlert {{ background-color: {_CARD_BG}; }}")
            self.setFixedWidth(460)
            glyph, tint = self._KINDS.get(kind, self._KINDS["question"])

            outer = QHBoxLayout(self)
            outer.setContentsMargins(22, 22, 22, 18)
            outer.setSpacing(16)
            icon = QLabel(self)
            icon.setPixmap(_as_qicon(glyph, tint).pixmap(QSize(36, 36)))
            icon.setAlignment(Qt.AlignmentFlag.AlignTop)
            outer.addWidget(icon, alignment=Qt.AlignmentFlag.AlignTop)

            col = QVBoxLayout()
            col.setSpacing(6)
            head = QLabel(title, self)
            head.setWordWrap(True)
            head.setStyleSheet("color: #1d1d1f; font-size: 14px; font-weight: 600;")
            head.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
            col.addWidget(head)
            if msg:
                body = QLabel(msg, self)
                body.setWordWrap(True)
                body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                body.setStyleSheet("color: #3c3c43; font-size: 12px;")
                col.addWidget(body)
            # Spare height goes below the text, never between title and body.
            col.addStretch(1)
            col.addSpacing(12)
            row = QHBoxLayout()
            row.setSpacing(10)
            row.addStretch(1)
            if cancel is not None:
                no = PushButton(cancel, self)
                no.setMinimumWidth(88)
                no.clicked.connect(self.reject)
                row.addWidget(no)
            yes = PrimaryPushButton(confirm or _t("ctx.ok"), self)
            yes.setMinimumWidth(88)
            if kind == "destructive":
                yes.setStyleSheet(
                    "PrimaryPushButton { background-color: #ff3b30; color: #ffffff;"
                    "  border: 1px solid #ff3b30; border-radius: 7px; padding: 6px 14px; }"
                    "PrimaryPushButton:hover { background-color: #e0332a; }"
                    "PrimaryPushButton:pressed { background-color: #c42b23; }")
            yes.clicked.connect(self.accept)
            yes.setDefault(True)
            row.addWidget(yes)
            col.addLayout(row)
            outer.addLayout(col, stretch=1)
            # A destructive default must not fire on a stray Return: focus
            # Cancel, exactly as macOS does for "Delete" alerts.
            (no if cancel is not None and kind == "destructive" else yes).setFocus()
            # Height from the WRAPPED text at the fixed width; sizeHint alone
            # measures the text on one line and leaves a gap under it.
            lay = self.layout()
            lay.activate()
            h = lay.totalHeightForWidth(460) if lay.hasHeightForWidth() else lay.sizeHint().height()
            self.setFixedHeight(max(h, 120))

    def _confirm_dialog(parent, title: str, msg: str, confirm: "str | None" = None,
                        destructive: bool = False) -> bool:
        """Yes / No question as a macOS sheet. Labels go through `_t` so they
        follow the app's 中文 / EN toggle, not the system locale."""
        box = _MacAlert(parent, title, msg,
                        kind="destructive" if destructive else "question",
                        confirm=confirm or _t("ctx.confirm_yes"),
                        cancel=_t("ctx.confirm_no"))
        return box.exec() == QDialog.DialogCode.Accepted

    def _alert(parent, title: str, msg: str = "", kind: str = "warning") -> None:
        """One-button notice (warning / error / info) as a macOS sheet."""
        _MacAlert(parent, title, msg, kind=kind).exec()

    def _apply_open_btn_style(btn, is_open: bool) -> None:
        """Paint a pipeline action button. Both states share the exact
        same rounded geometry (border-radius, padding, border width) so
        the button doesn't visually "jump" when an artifact appears /
        disappears on disk — only the fill colour changes:

          * ``is_open=True``  → accent blue (matches the idle mic-button
            colour), reads as a primary "open the result" affordance.
          * ``is_open=False`` → light gray, neutral "generate" affordance.

        Defined at the cmd_ui scope so RecordingInterface and
        HistoryInterface share the exact same visual treatment.
        """
        if is_open:
            btn.setStyleSheet(
                "PushButton {"
                f"  background-color: {_ACCENT};"
                "  color: white;"
                f"  border: 1px solid {_ACCENT};"
                "  border-radius: 7px;"
                "  padding: 7px 16px;"
                "}"
                f"PushButton:hover {{ background-color: {_ACCENT_HOVER}; }}"
                f"PushButton:pressed {{ background-color: {_ACCENT_PRESSED}; }}"
                "PushButton:disabled {"
                "  background-color: #9bbfe6;"
                "  border-color: #9bbfe6;"
                "  color: #f0f0f0;"
                "}"
            )
        else:
            btn.setStyleSheet(
                "PushButton {"
                "  background-color: #ffffff;"
                "  color: #1d1d1f;"
                "  border: 1px solid #d2d2d7;"
                "  border-radius: 7px;"
                "  padding: 7px 16px;"
                "}"
                "PushButton:hover { background-color: #f5f5f7; }"
                "PushButton:pressed { background-color: #e8e8ed; }"
                "PushButton:disabled {"
                "  background-color: #f0f1f3;"
                "  border-color: #e0e2e5;"
                "  color: #9aa0a6;"
                "}"
            )

    def _style_as_card(w: "QWidget", padding: int = 18, name: str = "columnCard") -> None:
        w.setObjectName(name)
        # WA_StyledBackground makes a plain QWidget honour the QSS
        # background-color + border-radius (QFrame does this by default,
        # but the history-view detail pane is a bare QWidget so without
        # this attribute its rounded corners wouldn't render).
        w.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        w.setStyleSheet(
            f"#{name} {{ background-color: {_CARD_BG}; border: 1px solid {_HAIRLINE};"
            f" border-radius: 12px; }}"
        )
        lyt = w.layout()
        if lyt is not None:
            lyt.setContentsMargins(padding, padding, padding, padding)

    def _open_guide(section: str = "", parent=None) -> None:
        url = _install_guide_url(section, _LANG["current"])
        if url is None:
            _log("ERR", "install guide not found in bundle / repo")
            if parent is not None:
                InfoBar.warning(title=_t("guide.missing"), content="",
                                parent=parent, position=InfoBarPosition.TOP,
                                duration=4000)
            return
        from PyQt6.QtGui import QDesktopServices
        from PyQt6.QtCore import QUrl
        QDesktopServices.openUrl(QUrl(url))

    def _guide_link(key: str, section: str, parent) -> QLabel:
        """A blue text link (not a button) that opens the guide at `section`."""
        lbl = QLabel(parent)
        lbl.setTextFormat(Qt.TextFormat.RichText)
        lbl.setCursor(Qt.CursorShape.PointingHandCursor)
        lbl.linkActivated.connect(lambda _h: _open_guide(section, parent.window()))
        lbl._paint = lambda: lbl.setText(
            f'<a href="#" style="color:{_ACCENT}; text-decoration:none;">{_t(key)}</a>')
        lbl._paint()
        return lbl

    def _open_path(path) -> None:
        path = str(path)
        try:
            if sys.platform == "win32":
                os.startfile(path)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.run(["open", path])
            else:
                subprocess.run(["xdg-open", path])
        except Exception as e:
            _log("ERR", f"qt open path={path!r}: {type(e).__name__}: {e}")

    # ── Markdown callouts (GitHub / Obsidian `> [!type]` blockquotes) ──────
    import re

    # type -> (icon, title, foreground, background); GitHub-flavoured colors.
    _CALLOUT_STYLES = {
        "note":      ("📝", "Note",      "#0969da", "#ddf4ff"),
        "tip":       ("💡", "Tip",       "#1a7f37", "#dcffe4"),
        "todo":      ("✅", "To-do",     "#1a7f37", "#dcffe4"),
        "important": ("⭐", "Important", "#8250df", "#fbefff"),
        "warning":   ("⚠️", "Warning",   "#9a6700", "#fff8c5"),
        "caution":   ("🚫", "Caution",   "#cf222e", "#ffebe9"),
    }
    _CALLOUT_MARKER_RE = re.compile(r"^\[!([A-Za-z]+)\]\s*")

    def _apply_callout_styles(doc) -> None:
        """Restyle callout blockquotes after ``setMarkdown``.

        Qt's Markdown importer renders ``> [!important]`` as a plain
        blockquote with the literal ``[!important]`` text; this pass finds
        those blocks (via the ``BlockQuoteLevel`` block property), paints a
        colored card background across the quote run, and swaps the marker
        for a bold colored icon+title.
        """
        def _quote_level(b) -> int:
            return b.blockFormat().intProperty(QTextFormat.Property.BlockQuoteLevel)

        block = doc.begin()
        while block.isValid():
            m = _CALLOUT_MARKER_RE.match(block.text()) if _quote_level(block) > 0 else None
            if not m:
                block = block.next()
                continue
            icon, title, fg, bg = _CALLOUT_STYLES.get(
                m.group(1).lower(), ("💬", m.group(1).capitalize(), "#57606a", "#eef1f4")
            )
            # Body = this block + following quote blocks, stopping at the
            # next non-quote block or the next callout marker.
            run = [block]
            nxt = block.next()
            while (
                nxt.isValid()
                and _quote_level(nxt) > 0
                and not _CALLOUT_MARKER_RE.match(nxt.text())
            ):
                run.append(nxt)
                nxt = nxt.next()
            for rb in run:
                bf = rb.blockFormat()
                bf.setBackground(QColor(bg))
                cur = QTextCursor(rb)
                cur.setBlockFormat(bf)
            # Soft line breaks merge "> [!type]\n> body" into one paragraph,
            # so replace just the marker and re-split with U+2028 when body
            # text follows in the same block.
            has_body = m.end() < len(block.text())
            cur = QTextCursor(doc)
            cur.setPosition(block.position())
            cur.setPosition(block.position() + m.end(), QTextCursor.MoveMode.KeepAnchor)
            title_fmt = QTextCharFormat()
            title_fmt.setFontWeight(QFont.Weight.Bold)
            title_fmt.setForeground(QColor(fg))
            cur.insertText(f"{icon} {title}" + ("\u2028" if has_body else ""), title_fmt)
            block = nxt

    # ── Internationalisation ─────────────────────────────────────────────
    #
    # Single-process language state. The 中文 / EN toggle in MainWindow
    # flips `_LANG["current"]` and calls each interface's `apply_language()`
    # — every translatable widget either registered a callback in
    # `_lang_callbacks` (for static labels) or gets re-rendered via the
    # interface's own refresh path (for dynamic strings like the history
    # count label or recording status text).
    _LANG: dict[str, str] = {"current": "zh"}
    _LABELS: dict[str, dict[str, str]] = {
        "zh": {
            # ── Top bar / window
            "app.title": "MeetingScribe",
            "topbar.lang_zh": "中文/EN",
            "topbar.lang_en": "中文/EN",
            # ── Nav
            "nav.recording": "录音",
            "nav.history": "历史",
            "nav.config": "配置",
            # ── Recording view
            "rec.title.idle": "开始录音",
            "rec.title.recording": "正在录音…",
            "rec.subtitle.idle": "默认录制（内外）扬声器和（内外）麦克风",
            "rec.subtitle.recording": "再次点击中间按钮停止录音",
            "rec.title.saving": "正在保存录音…",
            "rec.subtitle.saving": "长录音需要几秒钟，完成后即可开始下一次录音",
            "rec.volume": "输出音量：",
            "rec.volume_hint": "💡 录音期间用此滑块调音量（F11/F12 在录音中会失效）",
            "rec.btn.transcribe": "语音转文字",
            "rec.btn.notes": "生成会议纪要",
            "rec.btn.interview": "生成面试报告",
            "rec.btn.sharing": "生成分享总结",
            "goal.btn": "自定义目标 ▾",
            "goal.menu.empty": "还没有自定义目标",
            "goal.menu.no_audio": "（先选择一段录音）",
            "goal.menu.run": "生成：{name}",
            "goal.menu.done": "✓ {name}",
            "goal.menu.open": "打开结果",
            "goal.menu.regen": "重新生成",
            "goal.menu.new": "新建目标…",
            "goal.menu.edit": "编辑目标",
            "goal.dlg.title_new": "新建自定义目标",
            "goal.dlg.title_edit": "编辑自定义目标",
            "goal.dlg.name": "目标名称",
            "goal.dlg.name_ph": "例如：客户需求清单",
            "goal.dlg.goal": "目标描述（一两句话说清你想得到什么）",
            "goal.dlg.goal_ph": "例如：把客户提到的需求、痛点和预算整理成表格，最后给出跟进建议",
            "goal.dlg.enrich": "AI 生成 Prompt",
            "goal.dlg.enriching": "AI 正在扩写 Prompt，通常需要 10–30 秒…",
            "goal.dlg.enrich_done": "已生成，可直接修改后保存",
            "goal.dlg.enrich_failed": "生成失败：{err}",
            "goal.dlg.all_failed": "所有模型都调用失败，详情见日志",
            "goal.dlg.cancelled": "已取消",
            "goal.dlg.need_goal": "请先填写目标描述",
            "goal.dlg.overwrite_confirm": "会覆盖下方已有的 Prompt，继续吗？",
            "goal.dlg.prompt": "Prompt（可直接修改；留空则直接使用目标描述）",
            "goal.dlg.save": "保存",
            "goal.dlg.cancel": "取消",
            "goal.dlg.delete": "删除目标",
            "goal.dlg.delete_confirm": "删除目标「{name}」？已生成的结果文件会保留。",
            "goal.info.saved": "目标已保存",
            "hist.body.notes_goal": "自定义目标结果",
            "rec.btn.open_transcribe": "打开语音转文字结果",
            "rec.btn.open_notes": "打开会议纪要",
            "rec.btn.open_interview": "打开面试报告",
            "rec.btn.open_sharing": "打开分享总结",
            "rec.btn.cancel": "停止任务",
            "rec.btn.import": "导入外部音频…",
            "rec.import.dialog_title": "选择要导入的音频文件",
            "rec.import.filter": "音频文件 (*.wav *.m4a *.mp3 *.aac *.flac *.ogg *.opus *.aif *.aiff *.aifc *.wma *.amr *.caf *.webm);;所有文件 (*)",
            "rec.import.progress": "正在导入并转码…",
            "rec.import.done_fmt": "已导入：{name}",
            "rec.import.failed_title": "导入失败",
            "rec.import.failed_msg_fmt": "{err}",
            "rec.import.no_ffmpeg_msg": "未在 PATH 中找到 ffmpeg。\n在 macOS 上可执行：brew install ffmpeg",
            "rec.no_file": "未选择录音文件",
            "rec.selected_prefix": "已选择：",
            "rec.captions.title": "实时字幕",
            "rec.captions.lang_label": "识别",
            "rec.captions.mt_label": "翻译",
            "rec.captions.mt_zh": "中文",
            "rec.captions.mt_en": "English",
            "rec.captions.mt_off": "不翻译",
            "rec.captions.idle_hint": "开始录音后，此处实时显示字幕",
            "rec.captions.disabled_hint": "字幕已关闭",
            "rec.captions.status.loading": "字幕模型加载中…（首次使用需下载模型）",
            "rec.captions.status.ready": "字幕运行中",
            "rec.captions.status.stopped": "字幕已停止",
            "rec.captions.error_prefix": "字幕出错：",
            "rec.captions.download_progress": "正在下载模型 {name}：{pct}%（{done} / {total} MB）",
            "models.download_title": "需要下载模型",
            "rec.captions.role_mic": "我方",
            "rec.captions.role_system": "对方",
            "rec.captions.speaker_n": "说话人{n}",
            # ── 日程关联
            "cal.chip.loading": "📅 正在读取日程…",
            "cal.chip.none": "📅 今天没有日程",
            "cal.chip.pick_fmt": "📅 选择日程（今天 {n} 个）  ▾",
            "cal.chip.disabled": "📅 日程关联已关闭",
            "cal.chip.error": "📅 日程未连接 ⚠",
            "cal.menu.title": "关联日程",
            "cal.menu.manual": "✎ 手动命名…",
            "cal.menu.clear": "✕ 不关联",
            "cal.menu.refresh": "⟳ 重新读取",
            "cal.menu.now_suffix": "（现在）",
            "cal.menu.apply_fmt": "✓ 用「{name}」重命名本次录音",
            "cal.applied_title": "已重命名",
            "ctx.rename_from_calendar": "从当天日程重命名…",
            "ctx.cal_loading_title": "正在读取日程",
            "ctx.cal_loading_body": "正在读取 {day} 的日历，稍候…",
            "ctx.cal_no_events": "{day} 当天没有日程",
            "ctx.cal_pick_title": "从日程选择",
            "ctx.cal_pick_prompt": "本次录音开始于 {ts}，按匹配度排序：",
            "cal.menu.empty": "今天没有日程",
            "cal.menu.reconnect": "⟳ 重新连接并读取",
            "cal.menu.settings": "⚙ 日程关联设置…",
            "cal.manual.title": "手动命名",
            "cal.manual.label": "本次录音的名称：",
            "cal.guests_fmt": "{n} 人",
            # 失败原因——每一条都对应一件用户能去做的具体的事。
            # 笼统的「同步失败」正是这套体检要消灭的东西。
            "cal.err.cli_missing": "无法执行 claude 命令：未安装、不在 PATH，"
                                   "或已安装但二进制损坏 / 没有可执行权限。",
            "cal.err.not_logged_in": "Claude Code 未登录。请在终端运行：claude login",
            "cal.err.claudeai_login": "Claude CLI 没有返回任何 claude.ai 连接器，通常是 CLI 的 claude.ai 登录已过期（网页上显示已连接也会这样）。请在终端运行 claude 并执行 /login，然后回来点「重新检测」。",
            "cal.err.connector_missing": "Claude 还没有连接 Google 日历。请到 claude.ai → Settings → Connectors 添加 Google Calendar，然后回来点「重新检测」。",
            "cal.err.needs_auth": "Google 日历的授权已失效，需要重新授权（claude.ai → Settings → Connectors）。",
            "cal.err.cli_error": "无法查询 Claude 的连接状态。",
            "cal.err.timeout": "读取日程超时。",
            "cal.err.bad_reply": "日程返回格式异常，本次已跳过。",
            "cal.err.unknown": "日程关联不可用。",
            "cal.err.providers": "Claude MCP 和个人 Codex 都无法读取日程，本次已跳过。",
            "cal.err.provider_config": "日程 provider 配置无效，本次已跳过。",
            "cal.err.quota": "Claude 用量已达上限，本次读取失败。",
            "cal.err.quota_at": "Claude 用量已达上限（预计 {at} 恢复），本次读取失败。",
            "cal.stale_suffix": "  ⚠ 未更新",
            # ── 配置页的日程卡片
            "cfg.title.settings": "常用设置",
            "cfg.desc.settings": "常用选项可以直接在这里改，改完立即保存。实时字幕相关的设置从下次开始录音时生效。",
            "cfg.set.saved": "已保存",
            "cfg.set.sec.ai": "AI 模型",
            "cfg.set.sec.stt": "转写",
            "cfg.set.sec.captions": "实时字幕",
            "cfg.set.sec.captions.desc": "从下次开始录音时生效。",
            "rec.actions_head": "处理录音",
            "cfg.set.sec.hotwords": "热词",
            "cfg.set.polish": "校对文字稿",
            "cfg.set.polish.desc": "把转写原文整理成通顺、分段的文字稿",
            "cfg.set.notes": "生成纪要 / 报告",
            "cfg.set.notes.desc": "会议纪要、面试报告、分享总结和自定义目标",
            "cfg.set.fallback": "主模型失败时",
            "cfg.set.fallback.desc": "调用失败（超时、额度不足等）时自动改用的备选模型",
            "cfg.set.opt.p.claude": "Claude（claude 命令行）",
            "cfg.set.opt.p.codex_proxy": "Codex（代理，codex -p proxy）",
            "cfg.set.opt.p.codex_personal": "Codex（个人账号）",
            "cfg.set.opt.p.none": "不改用，直接报错",
            "cfg.set.spk": "区分说话人",
            "cfg.set.spk.desc": "转写稿标注 [说话人N]，纪要能分清谁说了什么。代价：长录音不能分段并行，转写会慢好几倍",
            "cfg.set.mt": "翻译引擎",
            "cfg.set.mt.desc": "只在字幕面板「翻译」不是「不翻译」时才会用到。",
            "cfg.set.opt.mt.hymt": "HY-MT 1.5 1.8B（推荐）",
            "cfg.set.opt.mt.qwen": "Qwen 2.5 1.5B",
            "cfg.set.opt.mt.nllb": "NLLB-200 600M",
            "cfg.set.opt.mt.marian": "opus-mt",
            "cfg.set.mt.about.hymt": "腾讯的专用翻译模型，中英互译都准确、完整。约 1.1 GB，每句约 1 秒。加载失败时自动改用 opus-mt。",
            "cfg.set.mt.about.qwen": "通用小模型。中文会议里，翻译的同时能纠正听错的词；但它翻不好英文，常把英文原样输出，英文会议不要选。约 1 GB，每句约 1.8 秒。加载失败时自动改用 opus-mt。",
            "cfg.set.mt.about.nllb": "Meta 的多语言翻译模型，部分专业术语保留得更好。约 2.4 GB，每句约 1 秒。",
            "cfg.set.mt.about.marian": "最快、最小（约 0.6 GB），但较长的句子常常只翻译前半句。",
            "cfg.set.capnow": "当前字幕",
            "cfg.set.capnow.text": "识别：{lang}（{asr}）· 翻译：{mt}",
            "cfg.set.capnow.hint": "识别语言和翻译方向在录音页字幕面板的「识别」「翻译」里切换。",
            "cfg.set.capnow.lang.zh": "中文",
            "cfg.set.capnow.lang.en": "英文",
            "cfg.set.capnow.asr.zh": "流式 Paraformer 中英双语，约 230 MB",
            "cfg.set.capnow.asr.en": "NVIDIA Nemotron 0.6B，约 630 MB",
            "cfg.set.capnow.mt.off": "不翻译（不加载翻译模型）",
            "cfg.set.capnow.mt.on": "翻成{target}，用 {engine}",
            "cfg.set.refine": "中文字幕二次识别",
            "cfg.set.refine.desc": "只在识别中文时生效：用离线的 paraformer-large（与语音转文字共用）把每条字幕重新识别一遍，更准，但更占 CPU。",
            "cfg.set.speaker": "字幕区分说话人",
            "cfg.set.speaker.desc": "用 cam++ 声纹模型（约 27 MB）给每条字幕标上 [说话人N]。",
            "cfg.set.review": "大模型复核字幕",
            "cfg.set.review.desc": "每新增两条字幕，把最近五条交给「校对文字稿」所选的大模型修正术语。这是字幕里唯一需要联网的环节，关闭后字幕完全在本地运行。",
            "cfg.set.hotwords": "自动积累热词",
            "cfg.set.hotwords.desc": "每次生成纪要后，从内容里提取人名和术语加入热词表，提高下次识别准确率",
            "cfg.set.btn.hotwords": "编辑热词表",
            "cfg.set.hotwords_note": "热词表改完后重启 app 生效。",
            "cfg.set.sec.files": "文件位置",
            "cfg.set.files.desc": "配置：{config}\n热词：{hotword}\n自定义目标：{goals}\n录音：{recordings}",
            "cfg.set.btn.data_dir": "打开数据文件夹",
            "cfg.set.btn.recordings": "打开录音文件夹",
            "cfg.adv.show": "展开",
            "cfg.set.on": "开",
            "cfg.set.off": "关",
            "cfg.adv.hide": "收起",
            "cfg.title.env": "运行环境",
            "cfg.desc.env": "录音和生成纪要依赖几个需要单独安装的工具。缺少时对应功能会失效，这里逐项检查并给出处理方法。",
            "cfg.env.btn.recheck": "重新检查",
            "cfg.env.guide_link": "查看步骤",
            "cfg.env.full_guide": "完整安装说明",
            "menu.help": "帮助",
            "menu.help.guide": "安装说明",
            "menu.help.faq": "常见问题",
            "guide.missing": "找不到安装说明文件",
            "cfg.env.btn.copy": "复制命令",
            "cfg.env.btn.open_midi": "打开音频 MIDI 设置",
            "cfg.env.btn.test": "测试连接",
            "cfg.env.btn.brew": "打开 brew.sh",
            "cfg.env.copied": "已复制到剪贴板，粘贴到「终端」里运行即可",
            "cfg.env.svc.blackhole": "BlackHole 2ch",
            "cfg.env.svc.multi_output": "多输出设备",
            "cfg.env.svc.llm": "AI 命令行",
            "cfg.env.svc.ffmpeg": "ffmpeg（可选）",
            "cfg.env.state.blackhole.ok": "已安装",
            "cfg.env.state.blackhole.missing": "未安装：只能录到麦克风，录不到电脑里播放的声音（对方说话）",
            "cfg.env.state.multi_output.ok": "已创建（{detail}）",
            "cfg.env.state.multi_output.missing": "未找到：录音时无法一边听、一边录下电脑的声音",
            "cfg.env.state.multi_output.no_physical": "「{detail}」里没有勾选扬声器或耳机：录音时你会听不到声音",
            "cfg.env.state.llm.ok": "已找到：{detail}",
            "cfg.env.state.llm.missing": "找不到 {detail}：无法校对文字稿和生成纪要",
            "cfg.env.state.ffmpeg.ok": "已安装",
            "cfg.env.state.ffmpeg.missing": "未安装：只影响导入 mp3 / m4a 等非 WAV 音频",
            "cfg.env.state.testing": "正在发送一条测试消息…（约 10–30 秒）",
            "cfg.env.state.test_ok": "{detail} 已登录，能正常回复",
            "cfg.env.state.test_fail": "测试失败：{detail}",
            "cfg.env.hint.blackhole": "在「终端」运行：{cmd}（需要输入电脑密码，装完建议重启电脑）",
            "cfg.env.hint.multi_output": "打开「音频 MIDI 设置」→ 左下角「+」→「创建多输出设备」→ 勾选 BlackHole 2ch 和你平时用的扬声器 / 耳机。",
            "cfg.env.hint.multi_output.no_physical": "打开「音频 MIDI 设置」，选中「{detail}」，在右侧勾选你的扬声器 / 耳机。",
            "cfg.env.hint.llm": "在「终端」运行：{cmd}，装完再运行 {login} 按提示登录。",
            "cfg.env.hint.ffmpeg": "在「终端」运行：{cmd}",
            "cfg.env.hint.no_brew": "上面的 brew 命令需要先安装 Homebrew，安装方法见 brew.sh。",
            "cfg.env.hint.no_npm": "上面的 npm 命令需要先安装 Node.js（nodejs.org）。",
            "env.startup.title": "运行环境不完整",
            "env.startup.msg": "缺少：{items}。相关功能会受影响，处理方法见「配置 → 运行环境」。",
            "env.startup.btn": "去查看",
            "env.rec.no_blackhole.title": "这次录不到电脑声音",
            "env.rec.no_blackhole.msg": "未找到 BlackHole 2ch，只会录麦克风，对方说话录不进来。安装方法见「配置 → 运行环境」。",
            "env.rec.no_multi.title": "未找到多输出设备",
            "env.rec.no_multi.msg": "电脑声音可能录不到，或录音时听不到声音。设置方法见「配置 → 运行环境」。",
            "cfg.title.calendar": "日程关联",
            "cfg.desc.calendar": ("从 Google 日历读取会议名称、参会人和 Notion 链接，"
                                  "录音时自动命名并存进 .meta.json（该文件在录音目录里，不进仓库）。"
                                  "走的是你 Claude CLI 里已经授权好的连接器，不需要另外做 OAuth。"),
            "cfg.cal.enable": "启用日程关联",
            "cfg.cal.svc.calendar": "Google 日历",
            "cfg.cal.svc.notion": "Notion",
            "cfg.cal.state.connected": "已连接",
            "cfg.cal.state.needs_auth": "需要重新授权",
            "cfg.cal.state.missing": "未连接",
            "cfg.cal.state.checking": "检测中…",
            "cfg.cal.state.unknown": "未检测",
            "cfg.cal.optional_note": "（可选：仅影响会议背景资料，不影响日程列表）",
            "cfg.cal.btn.recheck": "重新检测",
            "cfg.cal.btn.open": "打开 claude.ai 连接器",
            "cfg.cal.checking": "正在检测连接…",
            "cfg.cal.ok": "连接正常。",
            # ── History view
            "hist.search_placeholder": "按文件名搜索…（子串匹配）",
            "hist.tab.all": "全部",
            "hist.tab.done": "已总结",
            "hist.tab.stt_only": "已录音转文字",
            "hist.tab.pending": "待处理",
            "hist.default_title": "选择左侧会议查看详情",
            "hist.body_title": "会议内容",
            "hist.participants": "参与者",
            "hist.todos": "待办事项",
            "hist.no_data": "未获取相关信息",
            "hist.count_fmt": "共 {n} 条会议记录",
            "hist.btn.transcribe": "语音转文字",
            "hist.btn.notes": "生成会议纪要",
            "hist.btn.interview": "生成面试报告",
            "hist.btn.sharing": "生成分享总结",
            "hist.btn.open_transcribe": "打开语音转文字结果",
            "hist.btn.open_notes": "打开会议纪要",
            "hist.btn.open_interview": "打开面试报告",
            "hist.btn.open_sharing": "打开分享总结",
            "hist.btn.cancel": "停止任务",
            # ── Right-click context menus + delete confirmation
            "ctx.rename": "重命名…",
            "ctx.reveal": "在 Finder/资源管理器中显示",
            "ctx.delete": "删除本次会议所有记录…",
            "ctx.delete_title": "删除「{name}」？",
            "ctx.delete_confirm": "这次会议的录音、文字稿和所有生成的纪要都会被删除，无法恢复。",
            "ctx.delete_btn": "删除",
            "ctx.ok": "好",
            "ctx.delete_failed_title": "删除失败",
            "ctx.delete_failed_msg": "{err}",
            "ctx.confirm_yes": "确认",
            "ctx.confirm_no": "取消",
            "ctx.delete_blocked_title": "无法删除",
            "ctx.delete_blocked_msg": "当前会议正在处理流水线任务，请等任务结束后再删除。",
            "ctx.rename_failed_title": "重命名失败",
            "ctx.rename_failed_format": "文件名不是 <时间戳>[.<名字>] 格式，无法重命名。",
            "ctx.rename_failed_collision": "目标文件名已存在或无法重命名，请换一个名字。",
            "ctx.rename_dialog_title": "重命名会议",
            "ctx.rename_dialog_prompt": "为 {ts} 设置一个可读的名字（留空则去掉自定义名字）：",
            # ── Pipeline log lines + warnings (shown in the in-UI log_view)
            "pipe.log.done": "✓ 完成 → {path}",
            "pipe.info.done_title": "已完成",
            "pipe.log.failed": "✗ 失败：{err}",
            "pipe.log.cancelling": "[提示] 正在终止后台任务…",
            "pipe.log.cancelled": "[已停止] 后台任务已终止",
            "pipe.warn.no_wav": "请先录音或选择 .wav 文件",
            "pipe.warn.prefix": "[警告] {msg}",
            "pipe.warn.file_missing_title": "文件不存在",
            "pipe.warn.file_missing_msg": "找不到 {name}。",
            # ── History list badges + body titles
            "hist.badge.done": "已总结",
            "hist.badge.transcribed": "已转文字",
            "hist.badge.pending_summary": "待生成纪要",
            "hist.badge.audio_only": "仅录音",
            "hist.badge.audio_missing": "录音已删除",
            "hist.dur_prefix": "时长",
            "hist.untitled": "未命名录音",
            "hist.empty_sub": "点击左侧列表里的会议，查看纪要、文字稿和待办。",
            "rec.captions.disabled_sub": "打开上方的开关，录音时这里会实时显示字幕和翻译。",
            "rec.captions.idle_sub": "字幕在本地实时识别，不影响录音本身。",
            "dur.unknown": "未知时长",
            "dur.hour_minute": "{h} 小时 {m} 分钟",
            "dur.minute": "{m} 分钟",
            "dur.second": "{s} 秒",
            "hist.body.notes_meeting": "会议纪要",
            "hist.body.notes_interview": "面试报告",
            "hist.body.notes_sharing": "分享总结",
            "hist.body.notes_both": "会议纪要 + 面试报告",
            "hist.body.notes_meeting_md": "会议纪要 (.meeting.md)",
            "hist.body.notes_interview_md": "面试报告 (.interview.md)",
            "hist.body.notes_sharing_md": "分享总结 (.sharing.md)",
            "hist.body.notes_legacy_md": "会议纪要 (.md 旧格式)",
            "hist.body.polish_only": "语音转文字（已校对，.polish.txt）",
            "hist.body.raw_only": "原始转写 (.raw.txt)",
            "hist.body.no_notes": "（无总结文件）",
            "hist.body.no_polish": "（无 .polish.txt 文件）",
            "hist.body.raw_pending": "原始转写 (.raw.txt) — 等待后续校对 / 总结",
            "hist.body.pending_placeholder": "尚未生成任何转写 / 纪要文件。\n在「录音」页选择此 .wav 然后点「语音转文字」或「生成会议纪要 / 面试报告 / 分享总结」启动流水线。",
            "hist.body.none": "（尚未生成转写 / 纪要文件）",
            "hist.body.default": "会议内容",
            "hist.body.read_error": "（无法读取 {name}: {err}）",
            # ── ConfigInterface InfoBars + errors
            "cfg.info.applied_title": "并发已应用",
            "cfg.info.applied_body": "已修改 LLM 校对 / FunASR 转写并发任务数 = {n}，已写回 config.jsonc",
            "cfg.info.save_failed_title": "保存失败",
            "cfg.info.saved_title": "配置已保存",
            "cfg.info.saved_body": "config.jsonc 已写回（注释和顺序按你写的样子保留）",
            "cfg.info.write_failed_title": "写入失败",
            "cfg.info.json_error_title": "JSON 语法错误，未保存",
            # ── Config view
            "cfg.title.concurrency": "后台任务并发数",
            "cfg.desc.concurrency": ("一次性同步两个并发：LLM 校对、FunASR 转写"
                                     "并发任务数。0 = 自动（由 CPU 核数推导）；"
                                     "> 0 时直接使用该值，不再二次计算。"),
            "cfg.label.workers": "并发任务数：",
            "cfg.btn.apply": "应用",
            "cfg.title.editor": "高级：直接编辑 config.jsonc",
            "cfg.desc.editor": ("直接编辑 config.jsonc 原文（支持 // 注释）。"
                                "保存前会做一次 JSON 语法校验；校验失败不会覆盖磁盘上的文件。"),
            "cfg.btn.reload": "重新加载",
            "cfg.btn.save": "保存配置文件",
        },
        "en": {
            "app.title": "MeetingScribe",
            "topbar.lang_zh": "中文/EN",
            "topbar.lang_en": "中文/EN",
            "nav.recording": "Recording",
            "nav.history": "History",
            "nav.config": "Settings",
            "rec.title.idle": "Start Recording",
            "rec.title.recording": "Recording…",
            "rec.subtitle.idle": "Captures both system audio (speakers) and microphone by default.",
            "rec.subtitle.recording": "Click the centre button again to stop.",
            "rec.title.saving": "Saving recording…",
            "rec.subtitle.saving": "Long recordings take a few seconds; you can record again once it finishes.",
            "rec.volume": "Output volume:",
            "rec.volume_hint": "💡 Use this slider during recording — F11/F12 are disabled while recording.",
            "rec.btn.transcribe": "Transcribe",
            "rec.btn.notes": "Meeting notes",
            "rec.btn.interview": "Interview report",
            "rec.btn.sharing": "Sharing summary",
            "goal.btn": "Custom goals ▾",
            "goal.menu.empty": "No custom goals yet",
            "goal.menu.no_audio": "(select a recording first)",
            "goal.menu.run": "Generate: {name}",
            "goal.menu.done": "✓ {name}",
            "goal.menu.open": "Open result",
            "goal.menu.regen": "Regenerate",
            "goal.menu.new": "New goal…",
            "goal.menu.edit": "Edit goal",
            "goal.dlg.title_new": "New custom goal",
            "goal.dlg.title_edit": "Edit custom goal",
            "goal.dlg.name": "Goal name",
            "goal.dlg.name_ph": "e.g. Customer requirements",
            "goal.dlg.goal": "Goal (a sentence or two on what you want)",
            "goal.dlg.goal_ph": "e.g. Tabulate every requirement, pain point and budget the customer mentioned, then suggest follow-ups",
            "goal.dlg.enrich": "Generate prompt with AI",
            "goal.dlg.enriching": "AI is expanding the prompt, usually 10–30 s…",
            "goal.dlg.enrich_done": "Done — edit freely, then save",
            "goal.dlg.enrich_failed": "Failed: {err}",
            "goal.dlg.all_failed": "Every model provider failed; see the log",
            "goal.dlg.cancelled": "Cancelled",
            "goal.dlg.need_goal": "Describe the goal first",
            "goal.dlg.overwrite_confirm": "This replaces the prompt below. Continue?",
            "goal.dlg.prompt": "Prompt (editable; leave empty to use the goal text as-is)",
            "goal.dlg.save": "Save",
            "goal.dlg.cancel": "Cancel",
            "goal.dlg.delete": "Delete goal",
            "goal.dlg.delete_confirm": "Delete goal “{name}”? Results already generated are kept.",
            "goal.info.saved": "Goal saved",
            "hist.body.notes_goal": "Custom goal result",
            "rec.btn.open_transcribe": "Open transcript",
            "rec.btn.open_notes": "Open notes",
            "rec.btn.open_interview": "Open interview",
            "rec.btn.open_sharing": "Open summary",
            "rec.btn.cancel": "Stop task",
            "rec.btn.import": "Import audio…",
            "rec.import.dialog_title": "Select an audio file to import",
            "rec.import.filter": "Audio files (*.wav *.m4a *.mp3 *.aac *.flac *.ogg *.opus *.aif *.aiff *.aifc *.wma *.amr *.caf *.webm);;All files (*)",
            "rec.import.progress": "Importing & transcoding…",
            "rec.import.done_fmt": "Imported: {name}",
            "rec.import.failed_title": "Import failed",
            "rec.import.failed_msg_fmt": "{err}",
            "rec.import.no_ffmpeg_msg": "ffmpeg not found on PATH.\nOn macOS: brew install ffmpeg",
            "rec.no_file": "No recording selected",
            "rec.selected_prefix": "Selected: ",
            "rec.captions.title": "Live captions",
            "rec.captions.lang_label": "Speech",
            "rec.captions.mt_label": "Translate",
            "rec.captions.mt_zh": "中文",
            "rec.captions.mt_en": "English",
            "rec.captions.mt_off": "Off",
            "rec.captions.idle_hint": "Captions appear here once recording starts",
            "rec.captions.disabled_hint": "Captions are off",
            "rec.captions.status.loading": "Loading caption models… (first use downloads them)",
            "rec.captions.status.ready": "Captions live",
            "rec.captions.status.stopped": "Captions stopped",
            "rec.captions.error_prefix": "Caption error: ",
            "rec.captions.download_progress": "Downloading model {name}: {pct}% ({done} / {total} MB)",
            "models.download_title": "Models to download",
            "rec.captions.role_mic": "Us",
            "rec.captions.role_system": "Them",
            "rec.captions.speaker_n": "Speaker {n}",
            # ── Calendar linkage
            "cal.chip.loading": "📅 Loading calendar…",
            "cal.chip.none": "📅 Nothing on the calendar today",
            "cal.chip.pick_fmt": "📅 Pick an event ({n} today)  ▾",
            "cal.chip.disabled": "📅 Calendar linkage off",
            "cal.chip.error": "📅 Calendar not connected ⚠",
            "cal.menu.title": "Link a calendar event",
            "cal.menu.manual": "✎ Name it manually…",
            "cal.menu.clear": "✕ Don't link",
            "cal.menu.refresh": "⟳ Reload",
            "cal.menu.now_suffix": " (now)",
            "cal.menu.apply_fmt": "✓ Rename this recording to \u300c{name}\u300d",
            "cal.applied_title": "Renamed",
            "ctx.rename_from_calendar": "Rename from that day's calendar…",
            "ctx.cal_loading_title": "Reading calendar",
            "ctx.cal_loading_body": "Loading {day} from the calendar…",
            "ctx.cal_no_events": "Nothing on the calendar for {day}",
            "ctx.cal_pick_title": "Pick a calendar event",
            "ctx.cal_pick_prompt": "This recording started at {ts}; best matches first:",
            "cal.menu.empty": "Nothing on the calendar today",
            "cal.menu.reconnect": "⟳ Reconnect and reload",
            "cal.menu.settings": "⚙ Calendar settings…",
            "cal.manual.title": "Name this recording",
            "cal.manual.label": "Recording name:",
            "cal.guests_fmt": "{n} guests",
            "cal.err.cli_missing": "`claude` could not be run: not installed, not on PATH, "
                                   "or installed but the binary is broken / not executable.",
            "cal.err.not_logged_in": "Claude Code is not logged in. Run `claude login` in a terminal.",
            "cal.err.claudeai_login": "The Claude CLI returned no claude.ai connectors at all, which usually means its claude.ai login has expired (even if claude.ai shows them connected). Run claude in a terminal, use /login, then hit Re-check.",
            "cal.err.connector_missing": "Claude has no Google Calendar connector. Add it under claude.ai → Settings → Connectors, then hit Re-check.",
            "cal.err.needs_auth": "The Google Calendar connector needs re-authorising (claude.ai → Settings → Connectors).",
            "cal.err.cli_error": "Could not query Claude's connector status.",
            "cal.err.timeout": "Timed out reading the calendar.",
            "cal.err.bad_reply": "The calendar reply could not be parsed; skipped this time.",
            "cal.err.unknown": "Calendar linkage is unavailable.",
            "cal.err.providers": "Neither Claude MCP nor personal Codex could read the calendar; skipped this time.",
            "cal.err.provider_config": "The calendar provider configuration is invalid; skipped this time.",
            "cal.err.quota": "Claude usage limit reached; this reload failed.",
            "cal.err.quota_at": "Claude usage limit reached (resets {at}); this reload failed.",
            "cal.stale_suffix": "  ⚠ not refreshed",
            "cfg.title.settings": "Common settings",
            "cfg.desc.settings": "Change the common options here; every change is saved immediately. Live-caption settings take effect from the next recording.",
            "cfg.set.saved": "Saved",
            "cfg.set.sec.ai": "AI models",
            "cfg.set.sec.stt": "Transcription",
            "cfg.set.sec.captions": "Live captions",
            "cfg.set.sec.captions.desc": "Takes effect from the next recording.",
            "rec.actions_head": "Process recording",
            "cfg.set.sec.hotwords": "Hotwords",
            "cfg.set.polish": "Polish transcript",
            "cfg.set.polish.desc": "Turns the raw transcript into clean, paragraphed text",
            "cfg.set.notes": "Notes / reports",
            "cfg.set.notes.desc": "Meeting notes, interview reports, sharing summaries and custom goals",
            "cfg.set.fallback": "When the main model fails",
            "cfg.set.fallback.desc": "Backup model used automatically when a call fails (timeout, quota …)",
            "cfg.set.opt.p.claude": "Claude (claude CLI)",
            "cfg.set.opt.p.codex_proxy": "Codex (proxy, codex -p proxy)",
            "cfg.set.opt.p.codex_personal": "Codex (personal account)",
            "cfg.set.opt.p.none": "None — report the error",
            "cfg.set.spk": "Identify speakers",
            "cfg.set.spk.desc": "Labels the transcript [Speaker N] so the notes know who said what. Cost: long recordings can't be split for parallel transcription, so it is several times slower",
            "cfg.set.mt": "Translation engine",
            "cfg.set.mt.desc": "Only used when the caption panel's Translate is not Off.",
            "cfg.set.opt.mt.hymt": "HY-MT 1.5 1.8B (recommended)",
            "cfg.set.opt.mt.qwen": "Qwen 2.5 1.5B",
            "cfg.set.opt.mt.nllb": "NLLB-200 600M",
            "cfg.set.opt.mt.marian": "opus-mt",
            "cfg.set.mt.about.hymt": "Tencent's dedicated translation model; accurate, complete zh↔en. ~1.1 GB, ~1 s per line. Falls back to opus-mt if it fails to load.",
            "cfg.set.mt.about.qwen": "General small model. In Chinese meetings it also fixes misheard words while translating, but it translates English poorly (often echoes it back) — don't use it for English meetings. ~1 GB, ~1.8 s per line. Falls back to opus-mt if it fails to load.",
            "cfg.set.mt.about.nllb": "Meta's multilingual translation model; keeps some domain terms better. ~2.4 GB, ~1 s per line.",
            "cfg.set.mt.about.marian": "Fastest and smallest (~0.6 GB), but often translates only the first half of a long line.",
            "cfg.set.capnow": "Current captions",
            "cfg.set.capnow.text": "Recognition: {lang} ({asr}) · Translation: {mt}",
            "cfg.set.capnow.hint": "Switch the recognition language and translation in the caption panel on the recording page.",
            "cfg.set.capnow.lang.zh": "Chinese",
            "cfg.set.capnow.lang.en": "English",
            "cfg.set.capnow.asr.zh": "streaming Paraformer zh/en, ~230 MB",
            "cfg.set.capnow.asr.en": "NVIDIA Nemotron 0.6B, ~630 MB",
            "cfg.set.capnow.mt.off": "off (no translation model loaded)",
            "cfg.set.capnow.mt.on": "into {target} with {engine}",
            "cfg.set.refine": "Re-check Chinese captions",
            "cfg.set.refine.desc": "Chinese recognition only: re-recognises each line with the offline paraformer-large (shared with transcription) — more accurate, more CPU.",
            "cfg.set.speaker": "Speaker tags in captions",
            "cfg.set.speaker.desc": "Tags each line [Speaker N] using the cam++ voice-print model (~27 MB).",
            "cfg.set.review": "LLM caption review",
            "cfg.set.review.desc": "Every two new lines, the last five go to the model chosen for Polish transcript to fix misheard terms. The only caption step that goes online; turn it off to keep captions fully local.",
            "cfg.set.hotwords": "Learn hotwords automatically",
            "cfg.set.hotwords.desc": "After each set of notes, names and terms are added to the hotword list to improve recognition next time",
            "cfg.set.btn.hotwords": "Edit hotword list",
            "cfg.set.hotwords_note": "Hotword edits take effect after restarting the app.",
            "cfg.set.sec.files": "File locations",
            "cfg.set.files.desc": "Settings: {config}\nHotwords: {hotword}\nCustom goals: {goals}\nRecordings: {recordings}",
            "cfg.set.btn.data_dir": "Open data folder",
            "cfg.set.btn.recordings": "Open recordings folder",
            "cfg.adv.show": "Show",
            "cfg.set.on": "On",
            "cfg.set.off": "Off",
            "cfg.adv.hide": "Hide",
            "cfg.title.env": "Environment",
            "cfg.desc.env": "Recording and notes rely on a few tools installed separately. When one is missing the related feature stops working; each is checked here with a fix.",
            "cfg.env.btn.recheck": "Check again",
            "cfg.env.guide_link": "How to",
            "cfg.env.full_guide": "Full install guide",
            "menu.help": "Help",
            "menu.help.guide": "Install guide",
            "menu.help.faq": "Troubleshooting",
            "guide.missing": "Install guide not found",
            "cfg.env.btn.copy": "Copy command",
            "cfg.env.btn.open_midi": "Open Audio MIDI Setup",
            "cfg.env.btn.test": "Test",
            "cfg.env.btn.brew": "Open brew.sh",
            "cfg.env.copied": "Copied — paste it into Terminal to run",
            "cfg.env.svc.blackhole": "BlackHole 2ch",
            "cfg.env.svc.multi_output": "Multi-Output Device",
            "cfg.env.svc.llm": "AI CLI",
            "cfg.env.svc.ffmpeg": "ffmpeg (optional)",
            "cfg.env.state.blackhole.ok": "Installed",
            "cfg.env.state.blackhole.missing": "Not installed: only the microphone is recorded, not the computer's audio (the other side)",
            "cfg.env.state.multi_output.ok": "Found ({detail})",
            "cfg.env.state.multi_output.missing": "Not found: you can't hear and record the computer's audio at the same time",
            "cfg.env.state.multi_output.no_physical": "\"{detail}\" has no speaker or headphones ticked: you'll hear nothing while recording",
            "cfg.env.state.llm.ok": "Found: {detail}",
            "cfg.env.state.llm.missing": "{detail} not found: transcripts can't be polished and notes can't be generated",
            "cfg.env.state.ffmpeg.ok": "Installed",
            "cfg.env.state.ffmpeg.missing": "Not installed: only affects importing non-WAV audio (mp3 / m4a …)",
            "cfg.env.state.testing": "Sending a test message… (about 10–30 s)",
            "cfg.env.state.test_ok": "{detail} is logged in and replying",
            "cfg.env.state.test_fail": "Test failed: {detail}",
            "cfg.env.hint.blackhole": "Run in Terminal: {cmd} (asks for your password; restart afterwards)",
            "cfg.env.hint.multi_output": "Open Audio MIDI Setup → \"+\" at the bottom left → Create Multi-Output Device → tick BlackHole 2ch and your usual speaker / headphones.",
            "cfg.env.hint.multi_output.no_physical": "Open Audio MIDI Setup, select \"{detail}\" and tick your speaker / headphones on the right.",
            "cfg.env.hint.llm": "Run in Terminal: {cmd}, then run {login} and follow the prompts to log in.",
            "cfg.env.hint.ffmpeg": "Run in Terminal: {cmd}",
            "cfg.env.hint.no_brew": "The brew commands above need Homebrew first — see brew.sh.",
            "cfg.env.hint.no_npm": "The npm command above needs Node.js first (nodejs.org).",
            "env.startup.title": "Setup incomplete",
            "env.startup.msg": "Missing: {items}. Related features are affected — see Settings → Environment.",
            "env.startup.btn": "Show me",
            "env.rec.no_blackhole.title": "Computer audio won't be recorded",
            "env.rec.no_blackhole.msg": "BlackHole 2ch not found: only the microphone is recorded, not the other side. See Settings → Environment.",
            "env.rec.no_multi.title": "Multi-Output Device not found",
            "env.rec.no_multi.msg": "Computer audio may not be recorded, or you may hear nothing while recording. See Settings → Environment.",
            "cfg.title.calendar": "Calendar linkage",
            "cfg.desc.calendar": ("Pull meeting titles, attendees and Notion links from Google Calendar: "
                                  "recordings get named automatically and the details land in a .meta.json "
                                  "sidecar (kept in the recordings folder, never in the repo). It reuses the "
                                  "connectors your Claude CLI is already authorised for — no separate OAuth."),
            "cfg.cal.enable": "Enable calendar linkage",
            "cfg.cal.svc.calendar": "Google Calendar",
            "cfg.cal.svc.notion": "Notion",
            "cfg.cal.state.connected": "Connected",
            "cfg.cal.state.needs_auth": "Needs re-authorisation",
            "cfg.cal.state.missing": "Not connected",
            "cfg.cal.state.checking": "Checking…",
            "cfg.cal.state.unknown": "Not checked",
            "cfg.cal.optional_note": "(optional: affects background context only, not the event list)",
            "cfg.cal.btn.recheck": "Re-check",
            "cfg.cal.btn.open": "Open claude.ai connectors",
            "cfg.cal.checking": "Checking connections…",
            "cfg.cal.ok": "Connections are healthy.",
            "hist.search_placeholder": "Search by filename… (substring)",
            "hist.tab.all": "All",
            "hist.tab.done": "Summarized",
            "hist.tab.stt_only": "Transcribed",
            "hist.tab.pending": "Pending",
            "hist.default_title": "Select a meeting on the left to view details",
            "hist.body_title": "Content",
            "hist.participants": "Participants",
            "hist.todos": "Todos",
            "hist.no_data": "No data available",
            "hist.count_fmt": "{n} meeting(s)",
            "hist.btn.transcribe": "Transcribe",
            "hist.btn.notes": "Generate meeting notes",
            "hist.btn.interview": "Generate interview report",
            "hist.btn.sharing": "Generate sharing summary",
            "hist.btn.open_transcribe": "Open transcript",
            "hist.btn.open_notes": "Open meeting notes",
            "hist.btn.open_interview": "Open interview report",
            "hist.btn.open_sharing": "Open sharing summary",
            "hist.btn.cancel": "Stop task",
            "ctx.rename": "Rename…",
            "ctx.reveal": "Show in Finder / Explorer",
            "ctx.delete": "Delete this meeting…",
            "ctx.delete_title": "Delete “{name}”?",
            "ctx.delete_confirm": "The recording, transcripts and every generated summary of this meeting will be deleted. This can’t be undone.",
            "ctx.delete_btn": "Delete",
            "ctx.ok": "OK",
            "ctx.delete_failed_title": "Delete failed",
            "ctx.delete_failed_msg": "{err}",
            "ctx.confirm_yes": "Confirm",
            "ctx.confirm_no": "Cancel",
            "ctx.delete_blocked_title": "Can't delete",
            "ctx.delete_blocked_msg": "A pipeline is running on this meeting. Wait for it to finish, then try again.",
            "ctx.rename_failed_title": "Rename failed",
            "ctx.rename_failed_format": "Filename does not match the <timestamp>[.<name>] pattern; can't rename.",
            "ctx.rename_failed_collision": "Target filename already exists or can't be renamed. Try a different name.",
            "ctx.rename_dialog_title": "Rename meeting",
            "ctx.rename_dialog_prompt": "Pick a readable name for {ts} (leave blank to drop the custom name):",
            "pipe.log.done": "✓ Done → {path}",
            "pipe.info.done_title": "Done",
            "pipe.log.failed": "✗ Failed: {err}",
            "pipe.log.cancelling": "[info] Cancelling background task…",
            "pipe.log.cancelled": "[stopped] Background task cancelled",
            "pipe.warn.no_wav": "Record first or pick a .wav file.",
            "pipe.warn.prefix": "[warn] {msg}",
            "pipe.warn.file_missing_title": "File not found",
            "pipe.warn.file_missing_msg": "Could not find {name}.",
            "hist.badge.done": "Summarized",
            "hist.badge.transcribed": "Transcribed",
            "hist.badge.pending_summary": "Awaiting summary",
            "hist.badge.audio_only": "Audio only",
            "hist.badge.audio_missing": "Audio deleted",
            "hist.dur_prefix": "Duration",
            "hist.untitled": "Untitled recording",
            "hist.empty_sub": "Pick a meeting on the left to see its notes, transcript and to-dos.",
            "rec.captions.disabled_sub": "Turn on the switch above to see live captions and translation while recording.",
            "rec.captions.idle_sub": "Captions are recognised locally and never affect the recording.",
            "dur.unknown": "Unknown duration",
            "dur.hour_minute": "{h}h {m}m",
            "dur.minute": "{m} min",
            "dur.second": "{s} sec",
            "hist.body.notes_meeting": "Meeting Notes",
            "hist.body.notes_interview": "Interview Report",
            "hist.body.notes_sharing": "Sharing Summary",
            "hist.body.notes_both": "Meeting Notes + Interview Report",
            "hist.body.notes_meeting_md": "Meeting Notes (.meeting.md)",
            "hist.body.notes_interview_md": "Interview Report (.interview.md)",
            "hist.body.notes_sharing_md": "Sharing Summary (.sharing.md)",
            "hist.body.notes_legacy_md": "Meeting Notes (.md, legacy)",
            "hist.body.polish_only": "Transcript (polished, .polish.txt)",
            "hist.body.raw_only": "Raw transcript (.raw.txt)",
            "hist.body.no_notes": "(no summary file)",
            "hist.body.no_polish": "(no .polish.txt file)",
            "hist.body.raw_pending": "Raw transcript (.raw.txt) — awaiting polish / notes",
            "hist.body.pending_placeholder": "No transcript / notes file yet.\nGo to Recording, pick this .wav, then click Transcribe / Generate notes / Generate interview report / Generate sharing summary.",
            "hist.body.none": "(no transcript / notes file yet)",
            "hist.body.default": "Content",
            "hist.body.read_error": "(failed to read {name}: {err})",
            "cfg.info.applied_title": "Concurrency applied",
            "cfg.info.applied_body": "Updated LLM polish / FunASR workers = {n}, saved to config.jsonc.",
            "cfg.info.save_failed_title": "Save failed",
            "cfg.info.saved_title": "Config saved",
            "cfg.info.saved_body": "config.jsonc written (comments and ordering preserved).",
            "cfg.info.write_failed_title": "Write failed",
            "cfg.info.json_error_title": "JSON syntax error — not saved",
            "cfg.title.concurrency": "Background task concurrency",
            "cfg.desc.concurrency": ("Sets two concurrency limits at once: LLM polish and FunASR workers. "
                                     "0 = auto (derived from CPU count); "
                                     "> 0 uses the value as-is, no fallback computation."),
            "cfg.label.workers": "Workers:",
            "cfg.btn.apply": "Apply",
            "cfg.title.editor": "Advanced: edit config.jsonc",
            "cfg.desc.editor": ("Edit config.jsonc as raw text (// comments supported). "
                                "The text is JSON-validated before saving; an invalid edit "
                                "will NOT overwrite the file on disk."),
            "cfg.btn.reload": "Reload",
            "cfg.btn.save": "Save config",
        },
    }

    def _t(key: str, **fmt) -> str:
        s = _LABELS.get(_LANG["current"], {}).get(key, key)
        return s.format(**fmt) if fmt else s

    # Dynamic placeholder helper — the participants / todos panes call this
    # each render so they re-translate on language switch.
    def _placeholder_no_data() -> str:
        return _t("hist.no_data")

    # ── Pipeline worker (runs on QThread) ─────────────────────────────────

    class _JSONCHighlighter(QSyntaxHighlighter):
        """Light-theme JSONC syntax highlighter used by the config editor.

        Tokens (rendered left-to-right; later passes override earlier ones
        for comments so a "//" inside a string stays string-coloured):

          keys      → blue   ``"polish_max_workers":``
          strings   → green  ``"meeting"``
          numbers   → red    ``48000``, ``-0.5``, ``1e6``
          keywords  → purple ``true`` / ``false`` / ``null``
          comments  → grey italic, ``// …`` to end of line

        Multi-line block comments are NOT recognised — the project's
        JSONC files only use single-line ``//`` comments.
        """

        def __init__(self, document):
            super().__init__(document)
            import re as _re
            self._re = _re

            def _fmt(rgb, italic=False):
                f = QTextCharFormat()
                f.setForeground(QColor(rgb))
                if italic:
                    f.setFontItalic(True)
                return f

            self._fmt_string = _fmt("#0a7c00")
            self._fmt_key = _fmt("#0451a5")
            self._fmt_number = _fmt("#a31515")
            self._fmt_keyword = _fmt("#7d4eb1")
            self._fmt_comment = _fmt("#6a737d", italic=True)

        def highlightBlock(self, text: str) -> None:
            re = self._re
            # 1. Strings first (so we can detect what's inside one).
            string_spans = []
            for m in re.finditer(r'"(?:\\.|[^"\\])*"', text):
                self.setFormat(m.start(), m.end() - m.start(), self._fmt_string)
                string_spans.append((m.start(), m.end()))

            def _in_string(pos: int) -> bool:
                return any(s <= pos < e for s, e in string_spans)

            # 2. Re-colour string-keys (a string immediately followed by `:`)
            #    so they stand out from value strings.
            for m in re.finditer(r'"(?:\\.|[^"\\])*"(?=\s*:)', text):
                self.setFormat(m.start(), m.end() - m.start(), self._fmt_key)

            # 3. Numbers (outside strings).
            for m in re.finditer(r'-?\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b', text):
                if not _in_string(m.start()):
                    self.setFormat(m.start(), m.end() - m.start(), self._fmt_number)

            # 4. Keywords.
            for m in re.finditer(r'\b(?:true|false|null)\b', text):
                if not _in_string(m.start()):
                    self.setFormat(m.start(), m.end() - m.start(), self._fmt_keyword)

            # 5. Line comments LAST so they override any earlier colouring
            #    for characters after the "//" (but a "//" inside a string
            #    is suppressed by the in_string check).
            for m in re.finditer(r'//.*$', text):
                if not _in_string(m.start()):
                    self.setFormat(m.start(), m.end() - m.start(), self._fmt_comment)


    # ── 自定义目标 (custom goals) ─────────────────────────────────────────

    class _GoalDialog(QDialog):
        """Create / edit one custom goal: title, the user's short description,
        and the full prompt — typed by hand or expanded from the description
        by 「AI 生成 Prompt」. Result: ``self.saved`` holds the stored goal
        dict, or ``self.deleted`` is True; both stay falsy on cancel."""
        # (request token, prompt text, error message) — crosses back from
        # the enrichment thread on a queued signal: a QTimer started on a
        # plain worker thread is never delivered (see cal_loaded).
        _enriched = pyqtSignal(int, str, str)

        def __init__(self, parent=None, goal: "dict | None" = None):
            super().__init__(parent)
            self._goal = goal
            self.saved: "dict | None" = None
            self.deleted = False
            self._token = 0
            self.setWindowTitle(_t("goal.dlg.title_edit" if goal else "goal.dlg.title_new"))
            self.setMinimumSize(620, 560)
            lay = QVBoxLayout(self)
            lay.setContentsMargins(20, 18, 20, 18)
            lay.setSpacing(8)

            lay.addWidget(StrongBodyLabel(_t("goal.dlg.name"), self))
            self.name_edit = LineEdit(self)
            self.name_edit.setMaxLength(_GOAL_NAME_MAX)
            self.name_edit.setPlaceholderText(_t("goal.dlg.name_ph"))
            lay.addWidget(self.name_edit)

            lay.addWidget(StrongBodyLabel(_t("goal.dlg.goal"), self))
            self.goal_edit = QPlainTextEdit(self)
            self.goal_edit.setPlaceholderText(_t("goal.dlg.goal_ph"))
            self.goal_edit.setFixedHeight(90)
            lay.addWidget(self.goal_edit)

            enrich_row = QHBoxLayout()
            self.enrich_btn = PushButton(_t("goal.dlg.enrich"), self)
            self.enrich_status = CaptionLabel("", self)
            enrich_row.addWidget(self.enrich_btn)
            enrich_row.addWidget(self.enrich_status, 1)
            lay.addLayout(enrich_row)

            lay.addWidget(StrongBodyLabel(_t("goal.dlg.prompt"), self))
            self.prompt_edit = QPlainTextEdit(self)
            lay.addWidget(self.prompt_edit, 1)

            btn_row = QHBoxLayout()
            self.delete_btn = PushButton(_t("goal.dlg.delete"), self)
            self.delete_btn.setVisible(goal is not None)
            btn_row.addWidget(self.delete_btn)
            btn_row.addStretch(1)
            self.cancel_btn = PushButton(_t("goal.dlg.cancel"), self)
            self.save_btn = PrimaryPushButton(_t("goal.dlg.save"), self)
            btn_row.addWidget(self.cancel_btn)
            btn_row.addWidget(self.save_btn)
            lay.addLayout(btn_row)

            if goal:
                self.name_edit.setText(goal.get("name", ""))
                self.goal_edit.setPlainText(goal.get("goal", ""))
                self.prompt_edit.setPlainText(goal.get("prompt", ""))

            self.enrich_btn.clicked.connect(self._on_enrich)
            self._enriched.connect(self._on_enriched)
            self.save_btn.clicked.connect(self._on_save)
            self.cancel_btn.clicked.connect(self.reject)
            self.delete_btn.clicked.connect(self._on_delete)

        def _on_enrich(self):
            goal_text = self.goal_edit.toPlainText().strip()
            if not goal_text:
                self.enrich_status.setText(_t("goal.dlg.need_goal"))
                return
            if self.prompt_edit.toPlainText().strip() and not _confirm_dialog(
                    self, _t("goal.dlg.enrich"), _t("goal.dlg.overwrite_confirm")):
                return
            self._token += 1
            token = self._token
            name = self.name_edit.text().strip()
            provider = cfg.get("meeting_notes_provider", "codex_proxy")
            self.enrich_btn.setEnabled(False)
            self.enrich_status.setText(_t("goal.dlg.enriching"))
            emit = self._enriched.emit

            def _work():
                text, err = "", ""
                try:
                    text = enrich_goal_prompt(name, goal_text, provider, cfg)
                except _PipelineCancelled:
                    err = _t("goal.dlg.cancelled")
                except SystemExit:
                    # _llm_run exits once every provider in the chain failed;
                    # the per-provider reasons are in the daily log.
                    err = _t("goal.dlg.all_failed")
                except Exception as e:
                    _log("ERR", f"goal enrich: {type(e).__name__}: {e}")
                    err = f"{type(e).__name__}: {e}"
                try:
                    emit(token, text, err)
                except RuntimeError:
                    pass  # dialog closed and deleted while the model ran

            threading.Thread(target=_work, name="goal-enrich", daemon=True).start()

        def _on_enriched(self, token: int, text: str, err: str):
            if token != self._token:
                return  # superseded by a later click
            self.enrich_btn.setEnabled(True)
            if err:
                self.enrich_status.setText(_t("goal.dlg.enrich_failed", err=err))
                return
            self.enrich_status.setText(_t("goal.dlg.enrich_done"))
            self.prompt_edit.setPlainText(text)

        def _on_save(self):
            try:
                self.saved = _upsert_goal(
                    self.name_edit.text(), self.goal_edit.toPlainText(),
                    self.prompt_edit.toPlainText(),
                    goal_id=self._goal["id"] if self._goal else None)
            except ValueError as e:
                self.enrich_status.setText(str(e))
                return
            except OSError as e:
                self.enrich_status.setText(f"{type(e).__name__}: {e}")
                return
            self.accept()

        def _on_delete(self):
            if not self._goal:
                return
            if not _confirm_dialog(self, _t("goal.dlg.delete"),
                                   _t("goal.dlg.delete_confirm",
                                      name=self._goal.get("name", "")),
                                   confirm=_t("ctx.delete_btn"), destructive=True):
                return
            try:
                self.deleted = _delete_goal(self._goal["id"])
            except OSError as e:
                self.enrich_status.setText(f"{type(e).__name__}: {e}")
                return
            self.accept()

    def _open_goal_dialog(parent, goal: "dict | None" = None) -> None:
        dlg = _GoalDialog(parent, goal)
        dlg.exec()
        if dlg.saved:
            InfoBar.success(title=_t("goal.info.saved"), content=dlg.saved["name"],
                            isClosable=True, position=InfoBarPosition.TOP,
                            duration=3000, parent=parent)
        dlg.deleteLater()

    def _popup_goal_menu(parent, anchor, audio: "Path | None", can_run: bool,
                         goal_paths: "dict[str, Path]", on_run) -> None:
        """The 「自定义目标 ▾」 menu, shared by the recording and history views.

        ``goal_paths`` maps goal id → existing output for the selected
        recording. A goal with an output opens it (plus a 重新生成 entry);
        one without runs ``on_run(goal)``. Same async-popup pattern as the
        history context menus: ``popup()`` not ``exec()``, handlers deferred
        past the menu's teardown, screen pinned explicitly."""
        menu = QMenu(parent)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        def _defer(fn):
            return lambda: QTimer.singleShot(0, fn)

        goals = _load_goals()
        if not goals:
            act = menu.addAction(_t("goal.menu.empty"))
            act.setEnabled(False)
        elif audio is None:
            act = menu.addAction(_t("goal.menu.no_audio"))
            act.setEnabled(False)
        for g in goals:
            out = goal_paths.get(g["id"])
            if audio is None:
                continue
            if out is not None:
                sub = menu.addMenu(_t("goal.menu.done", name=g["name"]))
                a_open = sub.addAction(_t("goal.menu.open"))
                a_open.triggered.connect(_defer(lambda p=out: _open_path(p)))
                a_regen = sub.addAction(_t("goal.menu.regen"))
                a_regen.setEnabled(can_run)
                a_regen.triggered.connect(_defer(lambda g=g: on_run(g)))
            else:
                act = menu.addAction(_t("goal.menu.run", name=g["name"]))
                act.setEnabled(can_run)
                act.triggered.connect(_defer(lambda g=g: on_run(g)))
        menu.addSeparator()
        a_new = menu.addAction(_t("goal.menu.new"))
        a_new.triggered.connect(_defer(lambda: _open_goal_dialog(parent)))
        if goals:
            edit = menu.addMenu(_t("goal.menu.edit"))
            for g in goals:
                a = edit.addAction(g["name"])
                a.triggered.connect(_defer(lambda g=g: _open_goal_dialog(parent, g)))
        global_pos = anchor.mapToGlobal(QPoint(0, anchor.height()))
        screen = QGuiApplication.screenAt(global_pos)
        if screen is not None:
            menu.setScreen(screen)
        parent._goal_menu = menu  # keep the wrapper alive while shown
        menu.popup(global_pos)

    def _goal_outputs(audio: "Path | None") -> "dict[str, Path]":
        """goal id → existing output file for one recording."""
        if audio is None:
            return {}
        out = {}
        for g in _load_goals():
            p = _goal_output_path(audio, g["id"])
            if p.exists():
                out[g["id"]] = p
        return out

    def _pipeline_download_notice(audio: Path) -> str:
        """Heads-up for a run that will transcribe on a machine still missing
        the offline models — otherwise the bar sits at 5 % for minutes while
        ~2 GB downloads, which reads as a hang. Empty when nothing to say."""
        raw_txt = audio.with_name(audio.stem + ".raw.txt")
        if raw_txt.exists():
            return ""
        try:
            missing = _models_missing_for_transcription(cfg)
        except Exception as e:
            _log("STT", f"download check: {type(e).__name__}: {e}")
            return ""
        return _model_download_notice(missing, "transcribe", _LANG["current"])

    def _show_download_notice(parent, notice: str, log_view) -> None:
        if not notice:
            return
        log_view.append(notice)
        InfoBar.info(title=_t("models.download_title"), content=notice,
                     isClosable=True, position=InfoBarPosition.TOP,
                     duration=12000, parent=parent)

    class _PipelineWorker(QObject):
        """Runs transcribe → polish → notes on a background QThread, emitting
        Qt signals (``progress`` / ``log`` / ``done`` / ``failed`` /
        ``cancelled``) for the UI to consume.

        ``cancel()`` is the public hook the UI calls when the user clicks
        "停止任务"; it sets the module-level ``_PIPELINE_CANCEL`` event AND
        SIGKILLs every registered subprocess (currently `claude -p …`), so
        the background task actually terminates instead of running to
        completion. Stage boundaries inside `run()` call
        ``_pipeline_check_cancelled()`` to translate the event into a clean
        ``_PipelineCancelled`` exception, which we then surface as the
        ``cancelled`` signal."""
        progress = pyqtSignal(int)
        log = pyqtSignal(str)
        done = pyqtSignal(str)   # result md path
        failed = pyqtSignal(str)  # error message
        cancelled = pyqtSignal()  # user-initiated stop

        def __init__(self, audio_path: Path, mode: str, cfg_: dict,
                     transcribe_only: bool = False, goal: "dict | None" = None,
                     parent=None):
            super().__init__(parent)
            self.audio_path = audio_path
            self.mode = mode
            self.cfg = cfg_
            self.transcribe_only = transcribe_only
            # A custom goal (自定义目标) replaces the mode's notes step.
            self.goal = goal
            # Always start uncancelled — clear leftover state from a
            # previous (cancelled / completed) run.
            _PIPELINE_CANCEL.clear()

        def cancel(self):
            """Request termination from any thread. Safe to call multiple
            times. Does not block — the actual termination is observed
            inside ``run()`` and reported via the ``cancelled`` signal."""
            _PIPELINE_CANCEL.set()
            _pipeline_kill_popens()

        def run(self):
            tp = self.cfg.get("transcribe_provider", "funasr")
            pp = self.cfg.get("polish_provider", "codex_proxy")
            np_ = self.cfg.get("meeting_notes_provider", "codex_proxy")
            # Surface provider fallbacks in the run log. Assigning the bound
            # signal is safe from this thread: `log` is a queued connection,
            # so the emit hops to the Qt thread on its own.
            global _llm_notify
            _llm_notify = self.log.emit
            try:
                _pipeline_check_cancelled()
                audio_path = self.audio_path
                raw_txt = audio_path.with_name(audio_path.stem + ".raw.txt")
                polish_path = audio_path.with_name(audio_path.stem + ".polish.txt")

                self.progress.emit(5)
                need_transcribe = not raw_txt.exists()
                need_polish = not polish_path.exists()

                # Calendar linkage, when this recording has a `.meta.json`:
                # the roster lets polish put real names on [说话人N], and the
                # linked Notion pages become the notes step's background.
                roster, background = _meeting_context(audio_path)
                if roster:
                    self.log.emit(f"[日程] 参会人：{roster}")
                if background:
                    self.log.emit(f"[日程] 背景资料 {len(background)} 字")

                def _on_pct(pct: int):
                    # Reserve 0-80 for transcribe stage so the bar feels even
                    self.progress.emit(min(80, max(5, int(pct * 0.8))))

                if self.transcribe_only:
                    # "仅语音转文字" = transcribe + polish, no notes generation.
                    # Outputs the polished text (.polish.txt) — raw FunASR
                    # output has no punctuation/segmentation, so the polish
                    # pass is what makes it actually readable.
                    if need_transcribe and need_polish:
                        raw, polished = transcribe_and_polish(
                            audio_path, tp, pp, self.cfg, self.mode,
                            on_progress=_on_pct, roster=roster)
                        _pipeline_check_cancelled()
                        raw_txt.write_text(raw, encoding="utf-8")
                        polish_path.write_text(polished, encoding="utf-8")
                    elif need_transcribe:
                        self.log.emit(f"[校对] 检测到 {polish_path.name}，跳过校对")
                        raw = transcribe(audio_path, tp, self.cfg, on_progress=_on_pct)
                        _pipeline_check_cancelled()
                        raw_txt.write_text(raw, encoding="utf-8")
                    elif need_polish:
                        self.log.emit(f"[转写] 检测到 {raw_txt.name}，跳过转写")
                        raw = raw_txt.read_text(encoding="utf-8")
                        polished = polish_transcript(raw, pp, self.cfg, self.mode, roster)
                        _pipeline_check_cancelled()
                        polish_path.write_text(polished, encoding="utf-8")
                    else:
                        self.log.emit(f"[转写] 检测到 {raw_txt.name}，跳过转写")
                        self.log.emit(f"[校对] 检测到 {polish_path.name}，跳过校对")
                    self.progress.emit(100)
                    self.done.emit(str(polish_path))
                    return

                if need_transcribe and need_polish:
                    raw, polished = transcribe_and_polish(
                        audio_path, tp, pp, self.cfg, self.mode,
                        on_progress=_on_pct, roster=roster)
                    _pipeline_check_cancelled()
                    raw_txt.write_text(raw, encoding="utf-8")
                    polish_path.write_text(polished, encoding="utf-8")
                elif need_transcribe:
                    self.log.emit(f"[校对] 检测到 {polish_path.name}，跳过校对")
                    raw = transcribe(audio_path, tp, self.cfg, on_progress=_on_pct)
                    _pipeline_check_cancelled()
                    raw_txt.write_text(raw, encoding="utf-8")
                    polished = polish_path.read_text(encoding="utf-8")
                elif need_polish:
                    self.log.emit(f"[转写] 检测到 {raw_txt.name}，跳过转写")
                    raw = raw_txt.read_text(encoding="utf-8")
                    polished = polish_transcript(raw, pp, self.cfg, self.mode, roster)
                    _pipeline_check_cancelled()
                    polish_path.write_text(polished, encoding="utf-8")
                else:
                    self.log.emit(f"[转写] 检测到 {raw_txt.name}，跳过转写")
                    self.log.emit(f"[校对] 检测到 {polish_path.name}，跳过校对")
                    polished = polish_path.read_text(encoding="utf-8")

                _pipeline_check_cancelled()
                self.progress.emit(85)
                if self.goal is not None:
                    self.log.emit(f"[目标] {self.goal.get('name', '')} 生成中...")
                    notes = generate_goal_notes(polished, np_, self.cfg, self.goal,
                                                background=background, roster=roster)
                    _pipeline_check_cancelled()
                    note_path = save_goal_output(notes, audio_path, self.goal)
                else:
                    self.log.emit("[纪要] 生成中...")
                    notes = generate_notes(polished, np_, self.cfg, self.mode,
                                           background=background, roster=roster)
                    _pipeline_check_cancelled()
                    note_path = save_minutes(notes, audio_path, self.mode)
                added_hw = _auto_update_hotwords(polished, np_, self.cfg)
                if added_hw:
                    self.log.emit(f"[热词] 新增 {len(added_hw)} 个："
                                  f"{' '.join(added_hw)}（下次录音生效）")
                self.progress.emit(100)
                self.done.emit(str(note_path))
            except _PipelineCancelled:
                _log("PIPELINE", "cancelled by user")
                self.cancelled.emit()
            except SystemExit as e:
                # Downstream library code (some provider error paths) may
                # call sys.exit(); without this guard the QThread dies
                # without `failed.emit`, leaving the progress bar +
                # disabled buttons frozen forever. Mirror cmd_record's
                # behaviour and route the exit code into the failure
                # signal so the UI resets cleanly.
                if _PIPELINE_CANCEL.is_set():
                    # A SystemExit raised by a provider that was killed
                    # mid-call (e.g. Claude CLI receiving SIGKILL → non-zero
                    # returncode → sys.exit) is really a cancellation, not
                    # a failure. Report it as such.
                    _log("PIPELINE", f"cancelled mid-call (SystemExit {e.code})")
                    self.cancelled.emit()
                else:
                    _log("ERR", f"Qt pipeline SystemExit({e.code})")
                    self.failed.emit(f"SystemExit: {e.code}")
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                _log("ERR", f"Qt pipeline: {type(e).__name__}: {e}\n{tb}")
                self.failed.emit(f"{type(e).__name__}: {e}")
            finally:
                # The worker (and its signal) dies with the QThread; leaving
                # the hook bound would emit into a deleted object on the next
                # caption-review call.
                _llm_notify = None

    # ── Recording lifecycle wrapper (QObject for signals) ─────────────────

    class _RecorderState(QObject):
        """Wraps MultiStreamRecorder + dOut / mute lifecycle in Qt signals."""
        status_changed = pyqtSignal(str)   # 'idle' | 'recording' | 'saving' | 'processing'
        elapsed_changed = pyqtSignal(int)  # seconds
        # Recording finished saving (Path, or None on failure). Emitted on the
        # Qt thread after the background save in stop_recording completes.
        saved = pyqtSignal(object)
        _saved_internal = pyqtSignal(object)
        warning = pyqtSignal(str)
        # LiveCaptionEngine events, re-emitted onto the Qt thread (queued
        # connection — the engine calls .emit from its worker threads).
        caption_event = pyqtSignal(dict)

        def __init__(self, parent=None):
            super().__init__(parent)
            self._recorder: "MultiStreamRecorder | None" = None
            # Forwards BlackHole to the headphones while an app bypasses the
            # Multi-Output (see _BypassMonitor); lives for one recording.
            self._bypass_mon: "_BypassMonitor | None" = None
            self._audio_path: "Path | None" = None
            self._plan: "AudioPlan | None" = None
            self._start_time = 0.0
            self._status = "idle"
            # Whether the NEXT session runs captions; set by
            # RecordingInterface before start_recording(). There is only one
            # recognition path, so this is a plain on/off.
            self.captions_enabled = False
            self._caption_engine: "LiveCaptionEngine | None" = None
            # Monotonic caption-session counter; see the gate in
            # start_recording. Read from worker threads, so it stays a plain
            # int — the read is atomic and a stale read only costs one dropped
            # event on the boundary.
            self._caption_session = 0
            # Mid-recording caption on/off (set_captions_live). The lock makes
            # "is this engine still the current one → attach it" atomic
            # against stop_recording taking the engine away.
            self._caption_lock = threading.Lock()
            self._caption_stop_thread: "threading.Thread | None" = None
            self._save_thread: "threading.Thread | None" = None
            self._saved_internal.connect(self._on_saved)
            self._tick = QTimer(self)
            self._tick.setInterval(1000)
            self._tick.timeout.connect(self._on_tick)
            # Frees the cached caption models after the app has sat idle
            # (`live_captions.release_idle_minutes`); see
            # _release_caption_models for why they are not kept forever.
            self._idle_release = QTimer(self)
            self._idle_release.setSingleShot(True)
            self._idle_release.timeout.connect(self._release_idle_models)

        @property
        def status(self) -> str:
            return self._status

        @property
        def audio_path(self) -> "Path | None":
            return self._audio_path

        @property
        def plan(self) -> "AudioPlan | None":
            return self._plan

        def set_status(self, s: str) -> None:
            if s != self._status:
                self._status = s
                self.status_changed.emit(s)

        def _on_tick(self):
            if self._start_time:
                self.elapsed_changed.emit(int(time.time() - self._start_time))

        def start_recording(self, plan: "AudioPlan", audio_path: Path) -> bool:
            self._idle_release.stop()
            wanted = [n for n in (plan.sys_source_name, plan.mic_name) if n]
            role_labels: list[str] = []
            if plan.sys_source_name:
                role_labels.append("system")
            if plan.mic_name:
                role_labels.append("mic")
            if not wanted:
                self.warning.emit("没有可用的录音设备")
                return False
            recorder = MultiStreamRecorder(wanted, cfg["sample_rate"], role_labels=role_labels)
            recorder.on_warning = lambda code: self.warning.emit(code)
            engine = None
            if self.captions_enabled:
                engine = self._new_caption_engine()
                engine.start()
                recorder.on_audio_chunk = engine.feed
            try:
                recorder.start()
            except Exception as e:
                _log("ERR", f"Qt recorder.start: {type(e).__name__}: {e}")
                self.warning.emit(f"录音设备启动失败: {e}")
                if engine:
                    engine.stop()
                return False
            self._caption_engine = engine
            self._recorder = recorder
            self._bypass_mon = _start_bypass_monitor(cfg, plan)
            self._audio_path = audio_path
            self._plan = plan
            self._start_time = time.time()
            self._tick.start()
            self.set_status("recording")
            return True

        def _new_caption_engine(self) -> "LiveCaptionEngine":
            """A caption engine behind a fresh session gate (not started)."""
            # Session gate. A superseded engine's workers can still be
            # mid-call when the next recording starts — a review batch is
            # a measured 62 s median, and stop() cannot interrupt one.
            # Their events carry segment ids that restart from 1 every
            # session, and the pane matches `refined` / `translation` /
            # `speaker` by id alone, so a late correction from the old
            # session would overwrite the NEW session's row with that id.
            # That is what made captions look like they "took a while to
            # refresh" after a stop-then-immediately-start.
            # The token is compared, not the running flag: the session
            # being stopped stays current until the next one begins, so
            # its final flush still reaches the pane.
            self._caption_session += 1
            sess = self._caption_session

            def _emit_caption(ev, _sess=sess):
                if _sess == self._caption_session:
                    self.caption_event.emit(ev)

            return LiveCaptionEngine(cfg, _emit_caption)

        def set_captions_live(self, on: bool) -> None:
            """Turn captions on/off for the recording in progress.

            Off: detach the engine from the audio tap at once and stop it on
            a worker thread (stop() can take seconds). The session counter is
            bumped so its late events are dropped, and the pane is told the
            engine stopped (that status would otherwise be dropped too).
            On: start a new engine behind a new session gate — but only after
            a previous off has finished stopping: the cached streaming
            recognizer is shared, and two sessions' audio interleaved in one
            decoder corrupts recognition (see _CAPTION_STOP_ASR_TIMEOUT).
            Idle: just the preference for the next recording.
            """
            self.captions_enabled = on
            rec = self._recorder
            if self._status != "recording" or rec is None:
                return
            if not on:
                with self._caption_lock:
                    engine, self._caption_engine = self._caption_engine, None
                if engine is None:
                    return
                rec.on_audio_chunk = None
                self._caption_session += 1
                self.caption_event.emit({"type": "status", "state": "stopped"})

                def _stop(e=engine):
                    try:
                        e.stop()
                    except Exception as ex:
                        _log("ERR", f"caption live stop: {type(ex).__name__}: {ex}")

                self._caption_stop_thread = threading.Thread(
                    target=_stop, name="caption-stop", daemon=True)
                self._caption_stop_thread.start()
                _log("CAPTION", "captions turned off mid-recording")
                return
            if self._caption_engine is not None:
                return
            prev = self._caption_stop_thread
            engine = self._new_caption_engine()
            with self._caption_lock:
                self._caption_engine = engine

            def _start():
                if prev is not None:
                    prev.join(timeout=_CAPTION_STOP_ASR_TIMEOUT + 2)
                with self._caption_lock:
                    # Toggled off again, or the recording ended, meanwhile.
                    if self._caption_engine is not engine or self._recorder is not rec:
                        return
                    engine.start()
                    rec.on_audio_chunk = engine.feed
                _log("CAPTION", "captions turned on mid-recording")

            threading.Thread(target=_start, name="caption-start", daemon=True).start()

        def stop_recording(self) -> bool:
            """Stop capture now; finish the slow part on a worker thread.

            Closing the streams is instant, but the caption engine's stop
            (up to `_CAPTION_STOP_ASR_TIMEOUT` + token waits) and writing the
            WAV are not — both used to run here, on the Qt thread, which is
            what froze the window after a long recording (25 s measured after
            83 minutes). Status stays ``saving`` until `saved` fires, so a new
            recording cannot start while the previous session's ASR thread
            still owns the cached streaming recognizer. Returns False when
            there was nothing to stop.
            """
            if not self._recorder:
                return False
            with self._caption_lock:
                recorder, engine, path = (
                    self._recorder, self._caption_engine, self._audio_path)
                self._caption_engine = None
            try:
                recorder.stop()
            except Exception as e:
                _log("ERR", f"Qt recorder.stop: {type(e).__name__}: {e}")
            _stop_bypass_monitor(self._bypass_mon)
            self._bypass_mon = None
            self._tick.stop()
            self._start_time = 0.0
            self.set_status("saving")

            def _finish():
                saved_path = None
                t0 = time.time()
                try:
                    if engine:
                        try:
                            engine.stop()
                        except Exception as e:
                            _log("ERR", f"Qt caption stop: {type(e).__name__}: {e}")
                    if path and recorder.save(path):
                        saved_path = path
                except Exception as e:
                    _log("ERR", f"Qt recorder.save: {type(e).__name__}: {e}")
                _log("REC", f"stop: background finish took={time.time() - t0:.1f}s")
                # Queued across threads: _on_saved runs on the Qt thread.
                self._saved_internal.emit(saved_path)

            # Non-daemon: interpreter exit waits for the WAV to be complete
            # instead of leaving a truncated file.
            self._save_thread = threading.Thread(
                target=_finish, name="recording-save", daemon=False)
            self._save_thread.start()
            return True

        def wait_for_save(self, timeout: "float | None" = None) -> None:
            t = self._save_thread
            if t is not None and t.is_alive():
                t.join(timeout)

        def _on_saved(self, saved_path) -> None:
            self._save_thread = None
            self._recorder = None
            self._audio_path = None
            self.set_status("idle")
            self.saved.emit(saved_path)
            minutes = float((cfg.get("live_captions") or {}).get(
                "release_idle_minutes", 10) or 0)
            if minutes > 0:
                self._idle_release.start(int(minutes * 60_000))

        def _release_idle_models(self) -> None:
            # Runs on the Qt thread, like start_recording and the caption
            # toggle, so no engine can be loading a model meanwhile.
            stopping = self._caption_stop_thread
            if (self._status != "idle" or self._caption_engine is not None
                    or (stopping is not None and stopping.is_alive())):
                return
            t0 = time.time()
            released = _release_caption_models()
            if released:
                _log("CAPTION", f"idle release: {', '.join(released)} "
                                f"in {time.time() - t0:.2f}s")

    # ── Recording view ────────────────────────────────────────────────────

    class RecordingInterface(QWidget):
        # Calendar loads run on a plain daemon thread, so the result has to
        # cross back over a QUEUED signal. `QTimer.singleShot` cannot do this
        # job: without an event loop on the calling thread the timer is never
        # dispatched (Qt says "current thread's event dispatcher has already
        # been destroyed") and the callback is dropped silently — the fetch
        # succeeds in the log and the UI just never updates.
        cal_loaded = pyqtSignal(object, object, str)

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setObjectName("recordingInterface")
            self.state = _RecorderState(self)
            self._last_recorded: "Path | None" = None
            self._result_path: "Path | None" = None
            self._vol_device: "str | None" = None
            # True iff the slider-driven device-level mute is currently engaged
            # (i.e. user parked the slider at 0%). Used to log only on boundary
            # crossings, not on every dragged value-change event.
            self._slider_mute_active: bool = False
            self._pipeline_thread: "QThread | None" = None
            self._pipeline_worker: "_PipelineWorker | None" = None
            # i18n: each callback re-applies its widget's text on lang switch.
            self._lang_callbacks: list = []
            self._current_status = "idle"
            # Live-caption view model: finalized rows + the in-flight partial
            # (and its opportunistic translation).
            self._caption_rows: list = []
            self._caption_partial = ""
            self._caption_partial_en = ""
            _lc_cfg = cfg.get("live_captions") or {}
            self._caption_merge_gap = max(0, int(
                _lc_cfg.get("merge_gap_ms", 30000)
            )) / 1000.0
            # Hard cap on one paragraph's source length. Was hardcoded at 120
            # and never reached the call site, so a speaker's block was cut
            # every ~2 short sentences regardless of configuration.
            self._caption_merge_max_chars = max(40, int(
                _lc_cfg.get("merge_max_chars", 800)))
            # Scroll-back retention for the caption panel: primarily a TIME
            # window (history_minutes), with history_max as a memory backstop
            # for pathological cadence. Older rows drop from the panel;
            # on-disk transcripts are untouched.
            self._caption_history_secs = max(
                0, int(_lc_cfg.get("history_minutes", 180))) * 60
            self._caption_row_cap = max(80, int(_lc_cfg.get("history_max", 12000)))
            # Debounce window for document re-renders. Bursts of translation /
            # refined events collapse into one render per window. A fixed
            # window is enough now that _CaptionDocRenderer patches only the
            # changed tail — cost no longer scales with retained history.
            self._caption_render_debounce_ms = max(
                0, int(_lc_cfg.get("render_debounce_ms", 120)))
            self._caption_render_pending = False
            self._caption_status_key: "str | None" = None
            # ── Calendar linkage view model.
            # `_cal_manual` holds a hand-typed name, which outranks any event
            # so an explicit choice is never overwritten by a background
            # reload landing a second later.
            _cal_cfg = _deep_merge(DEFAULT_CONFIG["calendar"],
                                   cfg.get("calendar") or {})
            self._cal_enabled = bool(_cal_cfg.get("enabled", False))
            self._cal_window_min = max(0, int(_cal_cfg.get("match_window_min", 15)))
            self._cal_events: "list[CalendarEvent]" = []
            self._cal_selected: "CalendarEvent | None" = None
            self._cal_manual: str = ""
            self._cal_error_key: str = ""
            self._cal_loading: bool = False
            # Which day `_cal_events` belongs to. The startup fetch covers the
            # normal case, but an app left running overnight would otherwise
            # keep offering yesterday's meetings.
            self._cal_day: str = ""
            self._cal_status: "CalendarStatus | None" = None
            # Set when a refresh failed while cached events were still shown,
            # so the chip can say the list is stale instead of pretending.
            self._cal_stale: bool = False
            # True while a user-initiated 重新读取 is in flight, so its failure
            # can be reported with a toast rather than only a log line.
            self._cal_forced: bool = False
            self._build_ui()
            # Needs caption_view, so it is created after _build_ui().
            self._caption_renderer = _CaptionDocRenderer(self.caption_view)
            self._wire()
            self._sync_caption_enabled_to_state()
            self._render_captions()
            self._refresh_action_buttons()
            # Startup: show the output device's CURRENT volume and leave it
            # alone. It used to mute the device and park the slider at 0%,
            # which silenced whatever the user was already listening to the
            # moment the app opened (user report) — and the stale "slider at
            # 0" intent it registered for that device followed later
            # recordings around (`slider_intent=['MacBook Air Speakers']` in
            # the 2026-10-29 log while the user was on headphones). The 300 ms
            # retry covers the audio monitor not having resolved
            # `_vol_device` yet.
            try:
                self._sync_vol_slider()
            except Exception as e:
                _log("ERR", f"Qt startup volume sync: {type(e).__name__}: {e}")
            QTimer.singleShot(300, self._sync_vol_slider)

        def _i18n(self, widget, key, attr="setText"):
            """Track a translatable label so `apply_language()` can re-set it."""
            def update():
                getattr(widget, attr)(_t(key))
            self._lang_callbacks.append(update)
            update()

        def apply_language(self):
            for cb in self._lang_callbacks:
                cb()
            # Re-render dynamic strings whose text depends on state.
            self._on_status_changed(self._current_status)
            if self._caption_status_key:
                self.caption_status.setText(_t(self._caption_status_key))
            self._render_captions()
            if self._last_recorded:
                self.chosen_label.setText(
                    f"{_t('rec.selected_prefix')}{self._last_recorded.name}")
            else:
                self.chosen_label.setText(_t("rec.no_file"))
            # Action button labels depend on (current language) × (artifact
            # exists on disk) — refresh after the static callbacks so the
            # "open X" override wins over the default "generate X" text.
            self._refresh_action_buttons()
            # Chip text is state-dependent too (loading / error / event).
            self._render_cal_chip()

        # ── UI build
        def _build_ui(self):
            root = QHBoxLayout(self)
            root.setContentsMargins(_VIEW_MARGIN_H, _VIEW_MARGIN_V,
                                    _VIEW_MARGIN_H, _VIEW_MARGIN_V)
            root.setSpacing(_VIEW_COL_GAP)

            # Left column — recording controls.
            #
            # Layout shape (same as the history view's detail pane):
            #   left (QFrame, "recordingCardLeft")   ← rounded background
            #     └── left_scroll (ScrollArea, transparent)
            #           └── left_inner (QWidget, transparent)  ← `lv`
            #
            # The scroll area is load-bearing, not cosmetic. This column's
            # content is mostly fixed-size (132 px mic disc, a TitleLabel
            # timer, five buttons) and grows by ~200 px once 停止任务 +
            # progress + log_view appear. When the total exceeded the card
            # height Qt resolved the deficit by shrinking children BELOW
            # their minimums — `mic_block`'s setFixedHeight(180) included —
            # so the timer painted outside its block and over the volume
            # row, and the hint landed on the mic disc. Verified offscreen
            # at 1100x560: overlapping before, clean after. Budgeting
            # pixels in comments had been tried three times; scrolling ends
            # the class of bug.
            left = QFrame(self)
            left_outer = QVBoxLayout(left)
            left_outer.setContentsMargins(0, 0, 0, 0)
            left_scroll = ScrollArea(left)
            left_scroll.setWidgetResizable(True)
            left_scroll.setFrameShape(QFrame.Shape.NoFrame)
            # Horizontal scrolling stays ENABLED on purpose: with it off, a
            # window too narrow for the three notes buttons clipped their
            # labels silently ("生成分享总结" → "生成分享"). A scrollbar that
            # only shows up in genuinely cramped windows beats truncated text.
            left_scroll.setHorizontalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            # No QSS here — it would replace the native overlay scrollbars.
            left_scroll.viewport().setAutoFillBackground(False)
            left_inner = QWidget()
            left_inner.setObjectName("recordingLeftInner")
            left_inner.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            left_inner.setStyleSheet(
                "#recordingLeftInner { background: transparent; }")
            left_outer.addWidget(left_scroll)
            left_scroll.setWidget(left_inner)
            lv = QVBoxLayout(left_inner)
            lv.setContentsMargins(0, 0, 0, 0)
            lv.setSpacing(16)

            # Title + subtitle are state-dependent (idle / recording); they're
            # set by `_on_status_changed` and re-applied by `apply_language`.
            self.title_label = TitleLabel(_t("rec.title.idle"), self)
            self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

            self.subtitle_label = _muted(BodyLabel(_t("rec.subtitle.idle"), self))
            self.subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.subtitle_label.setWordWrap(True)

            # Big circular mic button.  Idle = blue; recording = red.
            # Visual state is toggled by `_apply_rec_btn_style(status)` from
            # `_on_status_changed`. We use a plain QPushButton (not a Fluent
            # PushButton) so we can override the entire visual via QSS —
            # PyQt-Fluent-Widgets' own styling doesn't expose border-radius
            # / state-coloured backgrounds in a portable way.
            self.rec_btn = QPushButton(self)
            self.rec_btn.setFixedSize(132, 132)
            self.rec_btn.setIcon(FluentIcon.MICROPHONE.icon(color=QColor("#ffffff")))
            # Icon deliberately smaller than the 132 px disc: at 56 px it
            # crowded the circle's edge.
            self.rec_btn.setIconSize(QSize(40, 40))
            self.rec_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self._apply_rec_btn_style("idle")

            self.timer_label = TitleLabel("00:00:00", self)
            self.timer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

            # Mic + timer block — packed into a single fixed-height
            # container so they're always stacked correctly. Putting the
            # timer directly into `lv` was fragile: when 停止任务 /
            # progress bar / log view become visible, `lv`'s total
            # content overflows the column height; Qt then proportionally
            # violates every child's min/fixed height, including the mic
            # button's `setFixedSize(132, 132)`, and the timer ends up
            # painted on top of the mic disc. Wrapping them here means
            # any squish from `lv` is applied to the BLOCK as a whole,
            # while the inner QVBoxLayout preserves the mic-above-timer
            # ordering with explicit spacing. Heights: mic 132 + 8
            # spacing + timer ~36 → 176; rounded up to 180 for breathing
            # room around the TitleLabel.
            mic_block = QWidget(self)
            # Minimum, not fixed: the scroll area guarantees the space now, so
            # the block only needs to refuse to shrink below its contents.
            mic_block.setMinimumHeight(180)
            mic_block_v = QVBoxLayout(mic_block)
            mic_block_v.setContentsMargins(0, 0, 0, 0)
            mic_block_v.setSpacing(8)
            mic_row = QHBoxLayout()
            mic_row.setContentsMargins(0, 0, 0, 0)
            mic_row.addStretch(1)
            mic_row.addWidget(self.rec_btn)
            mic_row.addStretch(1)
            mic_block_v.addLayout(mic_row)
            mic_block_v.addWidget(
                self.timer_label,
                alignment=Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            )

            # ── Calendar chip: what am I about to record?
            # Sits directly under the subtitle, above the mic disc, because
            # it must be read BEFORE the record button is pressed — the
            # chosen event names the file at creation time, and renaming
            # afterwards is exactly the manual step this replaces.
            # Hidden entirely when `calendar.enabled` is false, so users who
            # never turn it on pay no vertical space for it (this column is
            # under real squish pressure — see the mic_block comments).
            self._cal_row = QWidget(self)
            cal_row_h = QHBoxLayout(self._cal_row)
            cal_row_h.setContentsMargins(0, 0, 0, 0)
            cal_row_h.setSpacing(6)
            self.cal_btn = PushButton("", self)
            self.cal_btn.setMinimumHeight(30)
            cal_row_h.addWidget(self.cal_btn, stretch=1)
            self._cal_sub = CaptionLabel("", self)
            self._cal_sub.setStyleSheet("CaptionLabel { color: #6b7785; }")
            self._cal_sub.setWordWrap(True)

            # No mic-selector row — the app always captures system audio
            # (BlackHole) + the resolver-chosen mic (external > built-in).
            # The active devices appear in the post-recording log instead.

            # Plain-text hint just above the volume row. Reason: during
            # recording dOut is the Multi-Output Device, which is an
            # aggregate without master volume — so macOS disables F11/F12
            # / Touch Bar / menu-bar slider with the 🚫 cursor. The user
            # CAN still adjust playback level via this in-app slider,
            # which writes directly to the physical sub-device. We
            # surface the affordance here so users don't think the app
            # is broken when their hardware keys stop responding.
            self._vol_hint = _muted(CaptionLabel("", self))
            self._i18n(self._vol_hint, "rec.volume_hint")
            self._vol_hint.setWordWrap(True)
            self._vol_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
            # Slightly eye-catching but consistent with the app's accent
            # palette: the same Fluent blue used by the idle mic button
            # (#0a84ff hover variant #0066d6, which reads better as text
            # on a white background) + a touch of weight to lift it off
            # the surrounding plain body text without screaming.

            # Volume row
            vol_row = QHBoxLayout()
            vol_row.addStretch(1)
            self._vol_label = BodyLabel("", self)
            self._i18n(self._vol_label, "rec.volume")
            vol_row.addWidget(self._vol_label)
            self.vol_slider = Slider(Qt.Orientation.Horizontal, self)
            self.vol_slider.setRange(0, 100)
            self.vol_slider.setValue(50)
            self.vol_slider.setMinimumWidth(140)
            vol_row.addWidget(self.vol_slider)
            # Initialise the percentage label from the slider's value so the
            # handle position and the number always agree at first paint —
            # even before `_sync_vol_slider` has had a chance to query the
            # real device volume. (Previously hardcoded "--%", which made the
            # handle at 50 sit beside a "--%" label on startup.)
            self.vol_pct = CaptionLabel(f"{self.vol_slider.value()}%", self)
            self.vol_pct.setMinimumWidth(40)
            vol_row.addWidget(self.vol_pct)
            vol_row.addStretch(1)

            # Action buttons — each toggles between "generate" and "open" based
            # on whether the corresponding output artifact already exists on disk.
            # When the artifact exists, the button switches to the accent-blue
            # style (mirroring the record button's idle colour) so it reads as
            # a primary "open the result" affordance. See _refresh_action_buttons()
            # for the text + style toggle and _on_*_clicked() for the wiring.
            # Text/style are managed entirely by _refresh_action_buttons() — no
            # _i18n callback registration, so a language flip simply calls
            # _refresh_action_buttons() instead of fighting with a static label.
            self.transcribe_btn = PushButton("", self)
            self.notes_btn = PushButton("", self)
            self.interview_btn = PushButton("", self)
            self.sharing_btn = PushButton("", self)
            # 自定义目标 ▾ — opens a menu of the user's own goals (generate /
            # open / regenerate) plus new / edit. Styled like the generate
            # buttons; it never flips to the blue "open" state because it
            # stands for many outputs, not one.
            self.goal_btn = PushButton("", self)
            _apply_open_btn_style(self.goal_btn, is_open=False)

            # Import button: lets the user bring in an external audio file
            # (iPhone .m4a, .mp3 download, Zoom .m4a, etc.). Opens a file
            # dialog, transcodes via ffmpeg to 16k mono PCM WAV in
            # RECORDINGS_DIR, then selects the imported recording so the
            # user can immediately run transcribe / notes on it.
            self.import_btn = PushButton("", self)
            self._i18n(self.import_btn, "rec.btn.import")
            # Match the visual treatment of the four "generate" buttons.
            # `_refresh_action_buttons` only restyles the transcribe / notes
            # / interview / sharing buttons, so the import button gets a
            # one-shot light-gray fill here at construction time and keeps
            # it for the widget's lifetime.
            _apply_open_btn_style(self.import_btn, is_open=False)

            # Two equal columns. The old 2 + 4 rows were wider than the
            # column once 自定义目标 joined, which pushed the whole column
            # into horizontal scrolling and clipped the centred text above.
            actions_grid = QGridLayout()
            actions_grid.setHorizontalSpacing(10)
            actions_grid.setVerticalSpacing(10)
            for i, b in enumerate((self.transcribe_btn, self.notes_btn,
                                   self.interview_btn, self.sharing_btn,
                                   self.goal_btn, self.import_btn)):
                b.setSizePolicy(QSizePolicy.Policy.Expanding,
                                QSizePolicy.Policy.Fixed)
                actions_grid.addWidget(b, i // 2, i % 2)
            self._actions_head = _section_label(StrongBodyLabel("", self))
            self._i18n(self._actions_head, "rec.actions_head")

            # Chosen-recording indicator. The standalone "选择已有音频文件"
            # button was removed — meetings are picked via the right-side
            # history list (click or right-click) or just-recorded inline.
            self.chosen_label = _muted(CaptionLabel(_t("rec.no_file"), self))
            self.chosen_label.setWordWrap(True)

            # Progress + log + cancel
            self.progress_bar = ProgressBar(self)
            self.progress_bar.setVisible(False)
            self.cancel_btn = PushButton("", self)
            self._i18n(self.cancel_btn, "rec.btn.cancel")
            self.cancel_btn.setVisible(False)
            self.log_view = TextEdit(self)
            self.log_view.setReadOnly(True)
            self.log_view.setMaximumHeight(160)
            # Let log_view shrink all the way to 0 when vertical space
            # is tight (e.g. on smaller windows where mic_block + the
            # action rows + progress + cancel already fill the column).
            # Without this, log_view's default minimumHeight forces Qt
            # to squish the mic_block above, and the timer ends up
            # overlapping the mic disc.
            self.log_view.setMinimumHeight(0)
            self.log_view.setVisible(False)

            lv.addWidget(self.title_label)
            lv.addWidget(self.subtitle_label)
            lv.addWidget(self._cal_row)
            lv.addWidget(self._cal_sub)
            # No leading spacer before mic_block — under squish pressure
            # (cancel_btn + progress + log_view all visible) every pixel
            # of explicit addSpacing competes with the mic_block's
            # fixed 180 px. Letting the mic ride right up under the
            # subtitle moves the circle visibly higher in the card.
            lv.addWidget(mic_block)
            # Bigger gap below mic_block so the volume hint sits clearly
            # apart from the timer (which lives at the bottom of
            # mic_block). Without this the hint visually crowds the
            # "00:00:00" digits as soon as the log_view expands.
            lv.addSpacing(12)
            lv.addLayout(vol_row)
            lv.addWidget(self._vol_hint)
            lv.addSpacing(14)
            lv.addWidget(self._actions_head)
            lv.addWidget(self.chosen_label)
            lv.addLayout(actions_grid)
            lv.addWidget(self.progress_bar)
            lv.addWidget(self.cancel_btn)
            lv.addWidget(self.log_view)
            lv.addStretch(1)

            # Right column — live bilingual captions, full height.
            right_col = QWidget(self)
            right_col.setMinimumWidth(420)
            rc = QVBoxLayout(right_col)
            rc.setContentsMargins(0, 0, 0, 0)
            rc.setSpacing(16)

            # ── Caption card
            captions = QFrame(self)
            cv = QVBoxLayout(captions)
            cv.setContentsMargins(0, 0, 0, 0)
            cv.setSpacing(10)

            cap_header = QHBoxLayout()
            self._captions_title = SubtitleLabel("", self)
            self._i18n(self._captions_title, "rec.captions.title")
            cap_header.addWidget(self._captions_title)
            lc_cfg = _deep_merge(
                DEFAULT_CONFIG["live_captions"], cfg.get("live_captions", {}))
            # On/off sits right next to the title it switches.
            cap_header.addSpacing(12)
            self.caption_switch = SwitchButton(self)
            self.caption_switch.setChecked(bool(lc_cfg.get("enabled", True)))
            _cs_text = lambda: (self.caption_switch.setOnText(_t("cfg.set.on")),
                                self.caption_switch.setOffText(_t("cfg.set.off")))
            self._lang_callbacks.append(_cs_text)
            _cs_text()
            cap_header.addWidget(self.caption_switch)
            cap_header.addStretch(1)
            # Recognition language. Switchable mid-recording: the engine swaps
            # the streaming model between decode steps (set_language), so a
            # Chinese meeting started in English mode doesn't have to be
            # stopped and split into two files.
            self._caption_lang_label = BodyLabel("", self)
            self._i18n(self._caption_lang_label, "rec.captions.lang_label")
            cap_header.addWidget(self._caption_lang_label)
            self.caption_lang = ComboBox(self)
            for code, text in (("en", "English"), ("zh", "中文")):
                self.caption_lang.addItem(text, userData=code)
            self.caption_lang.setCurrentIndex(
                self.caption_lang.findData(_caption_language(lc_cfg)))
            cap_header.addWidget(self.caption_lang)
            cap_header.addSpacing(12)
            # Translation target, also live (set_translate_to). Same language
            # as the recognition one = nothing is translated.
            self._caption_mt_label = BodyLabel("", self)
            self._i18n(self._caption_mt_label, "rec.captions.mt_label")
            cap_header.addWidget(self._caption_mt_label)
            self.caption_mt = ComboBox(self)
            for code in _CAPTION_TRANSLATE_TARGETS:
                self.caption_mt.addItem(
                    _t(f"rec.captions.mt_{code}"), userData=code)
            self.caption_mt.setCurrentIndex(
                self.caption_mt.findData(_caption_translate_to(lc_cfg)))

            def _relabel_mt():
                for i, code in enumerate(_CAPTION_TRANSLATE_TARGETS):
                    self.caption_mt.setItemText(i, _t(f"rec.captions.mt_{code}"))
            self._lang_callbacks.append(_relabel_mt)
            cap_header.addWidget(self.caption_mt)
            cv.addLayout(cap_header)


            self.caption_status = CaptionLabel("", self)
            self.caption_status.setWordWrap(True)
            cv.addWidget(self.caption_status)

            self.caption_view = TextBrowser(self)
            self.caption_view.setMinimumHeight(140)
            _style_reading_pane(self.caption_view)
            self._cap_empty = _EmptyState(self.caption_view, FluentIcon.CHAT)
            cv.addWidget(self.caption_view, stretch=1)

            # The in-flight line is rendered inline at the document's tail —
            # see _caption_groups_html.


            # Wrap each region in a soft rounded card so the three panels
            # read as visually separate surfaces.
            _style_as_card(left, padding=20, name="recordingCardLeft")
            _style_as_card(captions, padding=16, name="recordingCardCaptions")

            # Left column is the record-controls card alone; the caption
            # panel owns the whole right column. The meeting-history card
            # that used to sit below the controls is gone — the left nav
            # already has a 历史 view with the same list and the same
            # pipeline buttons, and duplicating it here was what squeezed
            # this column until the timer painted over the mic disc.
            left_col = QWidget(self)
            lcol = QVBoxLayout(left_col)
            lcol.setContentsMargins(0, 0, 0, 0)
            lcol.setSpacing(16)
            lcol.addWidget(left, stretch=1)

            rc.addWidget(captions, stretch=1)

            root.addWidget(left_col, stretch=2)
            root.addWidget(right_col, stretch=3)

        # ── Wiring
        def _wire(self):
            self.rec_btn.clicked.connect(self._on_record_clicked)
            self.import_btn.clicked.connect(self._on_import_clicked)
            self.transcribe_btn.clicked.connect(self._on_transcribe_clicked)
            self.notes_btn.clicked.connect(self._on_meeting_clicked)
            self.interview_btn.clicked.connect(self._on_interview_clicked)
            self.sharing_btn.clicked.connect(self._on_sharing_clicked)
            self.goal_btn.clicked.connect(self._on_goal_clicked)
            self.cancel_btn.clicked.connect(self._on_cancel_pipeline)
            self.vol_slider.valueChanged.connect(self._on_vol_changed)
            self.cal_btn.clicked.connect(self._on_cal_clicked)
            self.cal_loaded.connect(self._cal_loaded)
            # Paint the chip immediately, then load in the background —
            # the 20 s fetch must never be on the path to a usable window.
            self._render_cal_chip()
            if self._cal_enabled:
                QTimer.singleShot(0, self._cal_refresh)

            self.state.status_changed.connect(self._on_status_changed)
            self.state.saved.connect(self._on_recording_saved)
            self.state.elapsed_changed.connect(self._on_elapsed_changed)
            self.state.warning.connect(self._on_warning)
            self.state.caption_event.connect(self._on_caption_event)
            self.caption_switch.checkedChanged.connect(self._on_caption_prefs_changed)
            self.caption_lang.currentIndexChanged.connect(
                lambda i: self._on_caption_language(self.caption_lang.itemData(i)))
            self.caption_mt.currentIndexChanged.connect(
                lambda i: self._on_caption_translate_to(self.caption_mt.itemData(i)))

            _get_audio_monitor().on_recording_plan_change = self._on_plan_change

        # ── Live captions
        def _sync_caption_enabled_to_state(self):
            """Push the panel's switch into _RecorderState for the NEXT session."""
            self.state.captions_enabled = self.caption_switch.isChecked()

        def _on_caption_prefs_changed(self, *_a):
            self._sync_caption_enabled_to_state()
            # Mid-recording: start / stop the engine on the live recording.
            self.state.set_captions_live(self.caption_switch.isChecked())
            self._render_captions()
            lc = cfg.setdefault("live_captions", {})
            lc["enabled"] = self.caption_switch.isChecked()
            try:
                # In-place JSONC patch; silently skipped if the block is
                # absent from config.jsonc (prefs then live for this run only).
                _save_config_preserving_comments(cfg)
            except Exception as e:
                _log("ERR", f"persist caption prefs: {type(e).__name__}: {e}")

        def _on_caption_language(self, lang: str):
            lc = cfg.setdefault("live_captions", {})
            if lc.get("language") == lang:
                return
            lc["language"] = lang
            try:
                _save_config_preserving_comments(cfg)
            except Exception as e:
                _log("ERR", f"persist caption language: {type(e).__name__}: {e}")
            # Live: the running engine swaps its recognizer now. Idle: the
            # next session's engine reads the updated cfg at construction.
            engine = getattr(self.state, "_caption_engine", None)
            if engine is not None:
                engine.set_language(lang)
            _log("CAPTION", f"language set to {lang} from the panel "
                            f"({'live' if engine is not None else 'next session'})")

        def _on_caption_translate_to(self, target: str):
            lc = cfg.setdefault("live_captions", {})
            if lc.get("translate_to") == target:
                return
            lc["translate_to"] = target
            try:
                _save_config_preserving_comments(cfg)
            except Exception as e:
                _log("ERR", f"persist caption translate_to: {type(e).__name__}: {e}")
            engine = getattr(self.state, "_caption_engine", None)
            if engine is not None:
                engine.set_translate_to(target)
            _log("CAPTION", f"translate_to set to {target} from the panel "
                            f"({'live' if engine is not None else 'next session'})")

        def _on_caption_event(self, ev: dict):
            t = ev.get("type")
            if t == "partial":
                # Patches only the last group (see _caption_groups_html).
                self._caption_partial = ev.get("text", "")
            elif t == "partial_translation":
                self._caption_partial_en = ev.get("text", "")
            elif t == "final":
                self._caption_partial = ""
                self._caption_partial_en = ""
                self._caption_rows.append(
                    {"id": ev.get("id"), "src": ev.get("text", ""),
                     "dst": "", "t": time.time(), "role": ev.get("role"),
                     "speaker": None, "side": None})
                _prune_caption_rows(
                    self._caption_rows, time.time(),
                    self._caption_history_secs, self._caption_row_cap)
            elif t == "refined":
                for row in reversed(self._caption_rows):
                    if row["id"] == ev.get("id"):
                        row["src"] = ev.get("text", row["src"])
                        # Old translation no longer matches the refined
                        # source — show "…" until the re-translation lands.
                        row["dst"] = ""
                        break
            elif t == "translation":
                for row in reversed(self._caption_rows):
                    if row["id"] == ev.get("id"):
                        # None = deliberately untranslated (no "…" placeholder).
                        row["dst"] = (None if ev.get("skipped")
                                      else ev.get("text", ""))
                        break
            elif t == "speaker":
                # Voice print beats the channel-energy guess: it arrives
                # ~60 ms later and can tell two remote people apart, which
                # the single system-audio stream cannot.
                for row in reversed(self._caption_rows):
                    if row["id"] == ev.get("id"):
                        row["speaker"] = ev.get("speaker")
                        row["side"] = ev.get("side")
                        break
            elif t == "status":
                self._caption_status_key = (
                    f"rec.captions.status.{ev.get('state', 'stopped')}")
                self.caption_status.setText(_t(self._caption_status_key))
                if ev.get("state") == "stopped" and (
                        self._caption_partial or self._caption_partial_en):
                    # A tail the flush never finalized must not linger inline.
                    self._caption_partial = self._caption_partial_en = ""
                    self._schedule_caption_render()
                return
            elif t == "error":
                self._caption_status_key = None
                self.caption_status.setText(
                    _t("rec.captions.error_prefix") + str(ev.get("message", "")))
                return
            elif t == "download":
                notice = _model_download_notice(
                    [tuple(m) for m in ev.get("models") or []], "captions",
                    _LANG["current"])
                if notice:
                    self._caption_status_key = None
                    self.caption_status.setText(notice)
                    InfoBar.info(
                        title=_t("models.download_title"), content=notice,
                        isClosable=True, position=InfoBarPosition.TOP,
                        duration=12000, parent=self)
                return
            elif t == "download_progress":
                total = int(ev.get("total_mb") or 0)
                done = int(ev.get("done_mb") or 0)
                self._caption_status_key = None
                self.caption_status.setText(_t(
                    "rec.captions.download_progress",
                    name=ev.get("name", ""), done=done, total=total,
                    pct=(done * 100 // total) if total else 0))
                return
            else:
                return
            self._schedule_caption_render()

        def _schedule_caption_render(self):
            """Debounce setHtml() so caption event bursts don't flicker the
            scrollbar. All event-driven renders funnel through here; direct
            renders (init / language toggle) still call _render_captions()."""
            delay = self._caption_render_debounce_ms
            if delay <= 0:
                self._render_captions()
                return
            if self._caption_render_pending:
                return
            self._caption_render_pending = True
            QTimer.singleShot(delay, self._do_caption_render)

        def _do_caption_render(self):
            self._caption_render_pending = False
            self._render_captions()

        def _render_captions(self):
            groups = []
            # Display-layer paragraph merging: rapid-fire short finals show
            # as one paragraph (data rows stay 1:1 with engine segments).
            # One entry per group, each exactly two paragraphs — the unit
            # `_CaptionDocRenderer` diffs and patches, so a new line touches
            # only the tail no matter how long the retained history is.
            for group in _group_caption_rows(
                    self._caption_rows, self._caption_merge_gap,
                    self._caption_merge_max_chars):
                src = _join_caption_texts([r["src"] for r in group])
                dsts = [r["dst"] for r in group]
                dst = _join_caption_texts([d for d in dsts if d])
                waiting = any(d == "" for d in dsts)
                if dst and waiting:
                    dst += " …"  # part of the paragraph still translating
                elif not dst and not waiting:
                    dst = None   # nothing to translate: no placeholder line
                # Speaker tag: mic = me, system audio = the other side. None
                # when the engine can't attribute (single active source).
                head = group[0]
                role, speaker = head.get("role"), head.get("speaker")
                label, colour = "", "#e0782c"
                if speaker is not None:
                    # Voice print = identity. Every speaker gets a number,
                    # including several people sharing one microphone; the
                    # channel only tints the tag (blue = our side).
                    label = _t("rec.captions.speaker_n").format(n=speaker)
                    if head.get("side") == "mic":
                        colour = "#0a84ff"
                elif role:
                    # Still only the channel-energy guess (or speaker id off).
                    key = f"rec.captions.role_{role}"
                    # _t echoes unknown keys; a raw device name is a better
                    # tag than "rec.captions.role_BlackHole 2ch".
                    label = _t(key)
                    label = role if label == key else label
                    colour = "#0a84ff" if role == "mic" else "#e0782c"
                tag = ""
                if label:
                    tag = (f'<span style="color:{colour}; font-weight:600;">'
                           f'[{html.escape(label)}]</span> ')
                groups.append((tag, src, dst))
            groups_html = _caption_groups_html(
                groups, self._caption_partial, self._caption_partial_en)
            on = self.caption_switch.isChecked()
            self._cap_empty.set_text(
                _t("rec.captions.idle_hint" if on else "rec.captions.disabled_hint"),
                _t("rec.captions.idle_sub" if on else "rec.captions.disabled_sub"))
            self._cap_empty.setVisible(
                not groups_html and not self._caption_partial)
            mode = self._caption_renderer.render(groups_html, "")
            # A "full" path means the incremental bookkeeping bailed out — fine
            # occasionally (first paint, language toggle, history eviction),
            # but a steady stream of them means every caption event is paying
            # a whole-document re-layout again.
            if mode == "full" and len(groups_html) > 200:
                _log("CAPTION", f"caption pane full re-render "
                                f"({len(groups_html)} groups)")

        # ── Volume slider
        def _on_vol_changed(self, val: int):
            self.vol_pct.setText(f"{val}%")
            if self._vol_device:
                try:
                    set_device_volume(self._vol_device, val / 100.0)
                except Exception as e:
                    _log("ERR", f"Qt set_volume: {type(e).__name__}: {e}")
                # Mirror macOS F11/F12 behaviour: vmvc=0.0 on Apple built-in
                # audio is "minimum", not silence. Toggle the device-level mute
                # in lockstep with the slider so 0% is truly silent and any
                # non-zero value clears the mute. Bypasses _active_mutes on
                # purpose — this is an explicit user action, not part of the
                # recording-lifecycle reconcile state machine. We log only on
                # boundary crossings (0 ↔ non-0) so dragging through the range
                # doesn't flood the log.
                desired = (val == 0)
                if desired != self._slider_mute_active:
                    try:
                        # Record the user's intent BEFORE writing mute so any
                        # concurrent reconcile (AudioDeviceMonitor recording
                        # branch wakes on hotplug / safety timeout) already
                        # sees the slider intent and won't undo our mute.
                        with _mutes_lock:
                            if desired:
                                _slider_intent_muted.add(self._vol_device)
                            else:
                                _slider_intent_muted.discard(self._vol_device)
                        ok = _ca_set_device_mute(self._vol_device, desired)
                        _log(
                            "MUTE",
                            f"slider {'muted' if desired else 'unmuted'} "
                            f"device={self._vol_device!r} val={val}% ok={ok}",
                        )
                        self._slider_mute_active = desired
                    except Exception as e:
                        _log("ERR", f"Qt slider mute: {type(e).__name__}: {e}")

        def _sync_vol_slider(self):
            if not self._vol_device:
                try:
                    self._vol_device = _get_current_output_device()
                except Exception:
                    return
            if not self._vol_device:
                return
            v = get_device_volume(self._vol_device)
            if v is None:
                return
            # Defensive clamp — some macOS drivers report > 1.0 when software
            # boost is engaged. Without this, the slider clamps to 100 but
            # the label would still read "150%" etc.
            pct = max(0, min(100, int(v * 100)))
            self.vol_slider.blockSignals(True)
            try:
                self.vol_slider.setValue(pct)
            finally:
                self.vol_slider.blockSignals(False)
            self.vol_pct.setText(f"{pct}%")

        # ── Recording lifecycle
        def _on_record_clicked(self):
            if self.state.status == "idle":
                self._start_recording()
            elif self.state.status == "recording":
                self._stop_recording()

        # ── Calendar linkage ──────────────────────────────────────────────
        #
        # The whole feature is best-effort: every path below degrades to
        # "no linked event" and recording is never gated on it. The 20 s
        # fetch therefore runs on a plain daemon thread and marshals back
        # via QTimer.singleShot(0, …), the same way every other cross-thread
        # UI update in this file does.

        def _cal_selected_name(self) -> str:
            """The custom-name segment this recording should get, if any."""
            if self._cal_manual:
                return self._cal_manual
            return self._cal_selected.title if self._cal_selected else ""

        def _render_cal_chip(self):
            # Always present, even when the feature is off. Hiding the row
            # entirely saved a row of vertical space and cost the feature all
            # of its discoverability — with calendar.enabled defaulting to
            # false, the recording view gave no hint the linkage existed at
            # all. The off state is a muted, clickable row that routes to the
            # config card instead.
            self._cal_row.setVisible(True)
            self._cal_sub.setVisible(False)
            if not self._cal_enabled:
                self.cal_btn.setText(_t("cal.chip.disabled"))
                self.cal_btn.setEnabled(True)
                self.cal_btn.setStyleSheet(
                    "PushButton { color: #8a93a0; background-color: transparent;"
                    " border: 1px dashed #c9d0d8; }")
                return
            self.cal_btn.setStyleSheet("")
            # Locked down while a recording is in flight: the file is already
            # named, so offering to change the link would be a lie.
            self.cal_btn.setEnabled(self._current_status == "idle")
            if self._cal_manual:
                self.cal_btn.setText(f"✎ {self._cal_manual}")
                return
            # Loading and error only take over the row when there is nothing
            # to show. With a cached list already painted, flipping back to
            # 「正在读取日程…」 during revalidation — or to an error when the
            # revalidation fails — would throw away a perfectly usable list.
            if not self._cal_events:
                if self._cal_loading:
                    self.cal_btn.setText(_t("cal.chip.loading"))
                    return
                if self._cal_error_key:
                    self.cal_btn.setText(_t("cal.chip.error"))
                    self._cal_sub.setText(self._cal_error_message())
                    self._cal_sub.setVisible(True)
                    return
            stale = _t("cal.stale_suffix") if self._cal_stale else ""
            if stale and self._cal_error_key:
                self._cal_sub.setText(self._cal_error_message())
                self._cal_sub.setVisible(True)
            ev = self._cal_selected
            if not ev:
                # Distinguish "nothing to link" from "nothing linked YET":
                # a bare 未关联 next to four pickable events reads as a
                # failed sync, which is the impression this row exists to
                # prevent.
                self.cal_btn.setText(
                    (_t("cal.chip.pick_fmt", n=len(self._cal_events)) + stale)
                    if self._cal_events else _t("cal.chip.none"))
                return
            self.cal_btn.setText(f"📅 {ev.title}   {ev.time_label}  ▾{stale}")
            bits = []
            if ev.attendees:
                bits.append(_t("cal.guests_fmt", n=len(ev.attendees)))
            if ev.location:
                bits.append(ev.location)
            if ev.notion_links():
                bits.append("🔗 Notion")
            if bits:
                self._cal_sub.setText(" · ".join(bits))
                self._cal_sub.setVisible(True)

        def _cal_error_message(self) -> str:
            """The error line, with the usage-limit reset time when we have it."""
            key = self._cal_error_key or "cal.err.unknown"
            detail = (self._cal_status.detail or "") if self._cal_status else ""
            if key == "cal.err.quota" and detail:
                return _t("cal.err.quota_at", at=detail)
            return _t(key)

        def _cal_refresh(self, force: bool = False, recheck: bool = False):
            """Load today's events. Never blocks the UI.

            Stale-while-revalidate: a cached day is painted IMMEDIATELY (so a
            relaunch has a usable list at once instead of 30 s of 「正在读取
            日程…」), and the network fetch then runs behind it and swaps in
            the current answer. Today's calendar is mutable — a meeting can be
            added or moved while the app is closed — so serving the cache
            without revalidating would be quietly wrong.

            ``recheck`` also re-probes the connectors (the slow `claude mcp
            list` sweep). Only the error state asks for it: there the cached
            preflight verdict is the very thing that is stale — e.g. the
            CLI's claude.ai login was renewed after launch — and a plain
            reload would just replay it and fail again.
            """
            if not self._cal_enabled or self._cal_loading:
                return
            day = datetime.now().strftime("%Y-%m-%d")
            fetch_force = force
            # 重新读取 is a request to reload the EVENT LIST, not to re-probe
            # the connectors — the config card has its own 重新检测 for that.
            # Forcing the preflight too added the 25 s `claude mcp list` sweep
            # on top of the ~25 s fetch, so a manual reload took ~50 s with no
            # visible progress.
            if force:
                self._cal_forced = True
            cached, fresh = _calendar_cache_get(day)
            if force:
                # Clear the stale marker now; the reload will re-set it if it
                # fails again.
                self._cal_stale = False
            if cached and not force:
                self._cal_events = cached
                self._cal_day = day
                self._cal_error_key = ""
                if self._cal_selected is None and not self._cal_manual:
                    self._cal_selected = _pick_current_event(
                        cached, window_min=self._cal_window_min)
                self._render_cal_chip()
                _log("CAL", f"chip: painted {len(cached)} cached event(s) for "
                            f"{day} (fresh={fresh})")
                if fresh:
                    return
                # Painted a stale list, so the fetch below must go to the
                # network rather than hit the memo we just populated. Only the
                # FETCH is forced — forcing the preflight too would add the
                # 25 s `claude mcp list` sweep to every stale revalidation,
                # for a connector state that has not changed.
                fetch_force = True
            self._cal_loading = True
            self._cal_error_key = ""
            self._render_cal_chip()

            def _work():
                try:
                    st = _calendar_preflight(force=recheck)
                    events, err = _calendar_events_cached(
                        day, cfg, status=st, force=fetch_force)
                except Exception as e:                # pragma: no cover
                    _log("ERR", f"cal refresh: {type(e).__name__}: {e}")
                    st, events, err = None, [], "cal.err.unknown"
                self.cal_loaded.emit(st, events, err)

            threading.Thread(target=_work, name="cal-refresh", daemon=True).start()

        def _cal_loaded(self, status, events, err):
            self._cal_loading = False
            self._cal_status = status
            # A failed revalidation must not discard a cached list that is
            # still perfectly usable — yesterday's connector hiccup shouldn't
            # cost you today's meeting names.
            if err and self._cal_events:
                # Keep the usable list, but never let a failed refresh look
                # like a successful one — the user clicked 重新读取 and would
                # otherwise see the same list with no indication why.
                _log("CAL", f"revalidation failed ({err}); keeping "
                            f"{len(self._cal_events)} cached event(s)")
                self._cal_error_key = err
                self._cal_stale = True
                self._render_cal_chip()
                if self._cal_forced:
                    self._cal_forced = False
                    InfoBar.warning(
                        title=_t("cal.menu.refresh"),
                        content=self._cal_error_message(),
                        parent=self.window(), position=InfoBarPosition.TOP,
                        duration=8000)
                return
            self._cal_forced = False
            self._cal_stale = False
            self._cal_events = events or []
            self._cal_error_key = err or ""
            self._cal_day = datetime.now().strftime("%Y-%m-%d")
            # A hand-typed name, or a pick the user already made, outranks
            # the auto-guess — a reload must not silently retarget the
            # recording the user is about to start.
            if not self._cal_manual and self._cal_selected is None:
                self._cal_selected = _pick_current_event(
                    self._cal_events, window_min=self._cal_window_min)
            self._render_cal_chip()

        def _on_cal_clicked(self):
            if self._current_status != "idle":
                return
            if not self._cal_enabled:
                # The off state is the entry point to the feature, not a
                # dead control.
                self._goto_calendar_settings()
                return
            # An error with nothing to pick from still opens the menu: the
            # fix is usually outside the app (re-login, re-authorise a
            # connector), and once it is done the user wants to retry from
            # HERE, not detour through the config view. The menu then leads
            # with the error itself, a reconnect, and a way to the settings.
            failed = bool(self._cal_error_key and not self._cal_events)
            # Rolled past midnight with the app still open: refetch rather
            # than offer yesterday's list.
            if self._cal_day and self._cal_day != datetime.now().strftime("%Y-%m-%d"):
                _log("CAL", f"day rolled over ({self._cal_day} → today), refetching")
                self._cal_events = []
                self._cal_selected = None
                self._cal_refresh()
                return
            menu = QMenu(self.cal_btn)
            now_ev = _pick_current_event(self._cal_events,
                                         window_min=self._cal_window_min)
            actions: list = []
            act_reconnect = act_settings = None
            if failed:
                err = QAction(self._cal_error_message(), menu)
                err.setEnabled(False)
                menu.addAction(err)
                act_reconnect = QAction(_t("cal.menu.reconnect"), menu)
                act_settings = QAction(_t("cal.menu.settings"), menu)
                menu.addAction(act_reconnect)
                menu.addAction(act_settings)
                menu.addSeparator()
            for ev in self._cal_events:
                label = f"{ev.start}  {ev.title}" if ev.start else ev.title
                if now_ev is not None and ev is now_ev:
                    label += _t("cal.menu.now_suffix")
                act = QAction(label, menu)
                actions.append((act, ev))
                menu.addAction(act)
            if not self._cal_events and not failed:
                empty = QAction(_t("cal.menu.empty"), menu)
                empty.setEnabled(False)
                menu.addAction(empty)
            menu.addSeparator()
            # Applying the linked event to a recording that ALREADY exists:
            # the common case is starting the recording first and linking the
            # event afterwards, which leaves a bare-timestamp filename that
            # would otherwise need the History rename. Offered above 手动命名
            # because it is the answer whenever an event is selected.
            act_apply = None
            target = self._last_recorded
            if target is not None and self._cal_selected_name():
                act_apply = QAction(
                    _t("cal.menu.apply_fmt", name=self._cal_selected_name()), menu)
                menu.addAction(act_apply)
            act_manual = QAction(_t("cal.menu.manual"), menu)
            act_clear = QAction(_t("cal.menu.clear"), menu)
            act_reload = QAction(_t("cal.menu.refresh"), menu)
            for a in ((act_manual, act_clear) if failed
                      else (act_manual, act_clear, act_reload)):
                menu.addAction(a)

            def _do_apply():
                self._apply_event_to_recording(target)

            def _pick(ev):
                def _do():
                    self._cal_selected = ev
                    self._cal_manual = ""
                    self._render_cal_chip()
                return _do

            def _do_manual():
                text, ok = QInputDialog.getText(
                    self, _t("cal.manual.title"), _t("cal.manual.label"),
                    text=self._cal_selected_name())
                if ok:
                    self._cal_manual = _sanitize_meeting_custom_name(text)
                    self._cal_selected = None
                    self._render_cal_chip()

            def _do_clear():
                self._cal_selected = None
                self._cal_manual = ""
                self._render_cal_chip()

            # Same async-popup discipline as the history context menus: no
            # nested exec() (it crashed in the Cocoa popup-show path), every
            # handler deferred past menu teardown, screen pinned explicitly.
            menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

            def _defer(fn):
                return lambda: QTimer.singleShot(0, fn)

            for act, ev in actions:
                act.triggered.connect(_defer(_pick(ev)))
            if act_apply is not None:
                act_apply.triggered.connect(_defer(_do_apply))
            act_manual.triggered.connect(_defer(_do_manual))
            act_clear.triggered.connect(_defer(_do_clear))
            act_reload.triggered.connect(_defer(lambda: self._cal_refresh(force=True)))
            if act_reconnect is not None:
                act_reconnect.triggered.connect(_defer(
                    lambda: self._cal_refresh(force=True, recheck=True)))
                act_settings.triggered.connect(_defer(self._goto_calendar_settings))
            global_pos = self.cal_btn.mapToGlobal(
                self.cal_btn.rect().bottomLeft())
            screen = QGuiApplication.screenAt(global_pos)
            if screen is not None:
                menu.setScreen(screen)
            self._cal_menu = menu       # keep alive while shown
            menu.popup(global_pos)

        def _apply_event_to_recording(self, wav_path: "Path | None"):
            """Rename a finished recording after the linked event, and give it
            the sidecar it never got because the link came after the fact."""
            if wav_path is None or not wav_path.exists():
                return
            name = _sanitize_meeting_custom_name(self._cal_selected_name())
            if not name:
                return
            new_wav = _rename_meeting_files(wav_path, name)
            if new_wav is None:
                InfoBar.warning(
                    title=_t("ctx.rename_failed_title"),
                    content=_t("ctx.rename_failed_collision"),
                    parent=self.window(), position=InfoBarPosition.TOP,
                    duration=5000)
                return
            self._last_recorded = new_wav
            _log("CAL", f"applied event to recording: {wav_path.name} → {new_wav.name}")
            # The sidecar / Notion fetch normally happen at record start; a
            # link made afterwards has to do them here or the pipeline loses
            # the roster and background it would have had.
            if self._cal_selected is not None:
                self._cal_after_start(new_wav)
            self.chosen_label.setText(
                f"{_t('rec.selected_prefix')}{new_wav.name}")
            self._refresh_action_buttons()
            InfoBar.success(
                title=_t("cal.applied_title"),
                content=new_wav.name, parent=self.window(),
                position=InfoBarPosition.TOP, duration=4000)

        def _goto_calendar_settings(self):
            win = self.window()
            if hasattr(win, "switch_to_config"):
                win.switch_to_config()

        def _apply_calendar_enabled(self, enabled: bool):
            """Called by the config view when the toggle flips."""
            self._cal_enabled = bool(enabled)
            if not self._cal_enabled:
                self._cal_events = []
                self._cal_selected = None
                self._cal_error_key = ""
            self._render_cal_chip()
            if self._cal_enabled and not self._cal_events:
                self._cal_refresh()

        def _on_calendar_status(self, st):
            """Config view re-probed the connectors. If this chip is stuck on
            a failure and the probe now says the route works, fetch again —
            the preflight memo was just refreshed, so this costs only the
            event fetch itself."""
            self._cal_status = st
            if (self._cal_enabled and st is not None and st.usable
                    and self._cal_error_key and not self._cal_loading):
                _log("CAL", "chip: connectors recovered, refetching")
                self._cal_refresh(force=True)

        def _cal_after_start(self, wav_path: "Path"):
            """Write the sidecar, then fetch linked Notion pages in the background.

            Deliberately runs DURING the recording: a Notion fetch measures
            ~86 s, which is free against a 30-minute meeting but a visible
            stall if it were deferred to note-generation time.
            """
            ev = self._cal_selected
            if ev is None:
                return
            meta = _event_to_meta(ev)
            _write_meeting_meta(wav_path, meta)
            # Attendee names go into the hotword table NOW, not after the
            # pipeline: transcription happens at stop, so this meeting's own
            # recognition already benefits. They are added unpinned — pinning
            # every attendee of every meeting would grow the never-evictable
            # set without bound, while `(last_seen, hits)` ranking keeps the
            # colleagues you actually work with and lets one-off guests age out.
            try:
                terms = _calendar_hotword_terms(meta)
                if terms:
                    hw_cfg = _deep_merge(DEFAULT_CONFIG["hotwords"],
                                         cfg.get("hotwords") or {})
                    added = _persist_hotwords(
                        terms, cfg, max_count=int(hw_cfg.get("max_count", 1000)))
                    _log("CAL", f"hotwords from attendees: candidates={len(terms)} "
                                f"added={len(added)}")
            except Exception as e:
                _log("ERR", f"cal hotwords: {type(e).__name__}: {e}")
            cal_cfg = _deep_merge(DEFAULT_CONFIG["calendar"], cfg.get("calendar") or {})
            urls = ev.notion_links()
            if not urls or not cal_cfg.get("fetch_notion", True):
                return

            def _work():
                try:
                    docs = _fetch_notion_context(urls, cfg, status=self._cal_status)
                    if docs:
                        _write_meeting_meta(wav_path, {"notion": docs})
                except Exception as e:                # pragma: no cover
                    _log("ERR", f"cal notion: {type(e).__name__}: {e}")

            threading.Thread(target=_work, name="cal-notion", daemon=True).start()

        def _start_recording(self):
            try:
                plan = resolve_audio_devices(query_fresh=True)
            except Exception as e:
                self._on_warning(f"无法枚举设备: {e}")
                return

            # Mic / system-audio source are always picked by the resolver
            # (external > built-in, BlackHole for system audio). No UI
            # override — the recording is system audio + the resolver-chosen
            # microphone.

            _recording_did_switch.clear()
            _log("AUDIO", "session gate cleared (did_switch=False at start-of-lifecycle)")
            _log_device_raw_dump(reason="recording-start:qt-ui")

            prev_dout = _get_current_output_device()
            if plan.multi_output_name and prev_dout != plan.multi_output_name:
                switch_output(plan.multi_output_name)
                _recording_did_switch.set()
                _log("AUDIO", f"start switch: from={prev_dout!r} to={plan.multi_output_name!r} performed=True")
            else:
                _log("AUDIO", f"start switch: from={prev_dout!r} to={plan.multi_output_name!r} performed=False")

            _reconcile_recording_mutes(plan)
            # Missing pieces used to surface only as a run-log line, which
            # nobody reads mid-meeting — and the recording came out silent on
            # the other side. Warn, but record anyway: the mic is still useful.
            if sys.platform == "darwin" and not plan.sys_source_name:
                InfoBar.warning(title=_t("env.rec.no_blackhole.title"),
                                content=_t("env.rec.no_blackhole.msg"),
                                isClosable=True, position=InfoBarPosition.TOP,
                                duration=15000, parent=self)
            elif sys.platform == "darwin" and not plan.multi_output_name:
                InfoBar.warning(title=_t("env.rec.no_multi.title"),
                                content=_t("env.rec.no_multi.msg"),
                                isClosable=True, position=InfoBarPosition.TOP,
                                duration=15000, parent=self)

            RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            # Name the file from the linked calendar event up front, so the
            # whole sibling set (.raw.txt / .polish.txt / .<mode>.md /
            # .meta.json) is born with the right stem and never needs the
            # rename cascade. Falls back to the bare timestamp — the linkage
            # failing must not change how recording behaves.
            custom = _sanitize_meeting_custom_name(self._cal_selected_name())
            audio_path = RECORDINGS_DIR / (f"{ts}.{custom}.wav" if custom
                                           else f"{ts}.wav")
            if audio_path.exists():          # same title twice in one second
                audio_path = RECORDINGS_DIR / f"{ts}.wav"

            self._vol_device = plan.restore_output_name
            # Fresh caption session: clear the transcript pane and hand the
            # panel's current switch+mode to the recorder state.
            self._caption_rows = []
            self._caption_partial = ""
            self._caption_partial_en = ""
            # The renderer's committed-HTML bookkeeping must forget the old
            # session, or the next render would diff against a document that
            # is about to be replaced.
            self._caption_renderer.reset()
            self._sync_caption_enabled_to_state()
            self._render_captions()
            ok = self.state.start_recording(plan, audio_path)
            if ok:
                QTimer.singleShot(300, self._sync_vol_slider)
                try:
                    self._cal_after_start(audio_path)
                except Exception as e:
                    # Sidecar / Notion problems must never surface as a
                    # recording failure — the audio is already running.
                    _log("ERR", f"cal after start: {type(e).__name__}: {e}")
                self._render_cal_chip()
            else:
                # Recording failed to start — undo the dOut switch we just did.
                try:
                    _restore_all_recording_mutes()
                except Exception:
                    pass

        def _stop_recording(self):
            try:
                _restore_all_recording_mutes()
            except Exception as e:
                _log("ERR", f"Qt stop restore_mutes: {type(e).__name__}: {e}")
            # If the user parked the slider at 0% during recording we will
            # have flipped the device-level mute on; clear it on stop so
            # F11/F12 / menu-bar slider work normally once recording ends.
            # Also drop the module-level slider-intent record so the next
            # recording's reconcile starts from a clean slate.
            if self._vol_device:
                try:
                    with _mutes_lock:
                        _slider_intent_muted.discard(self._vol_device)
                    ok = _ca_set_device_mute(self._vol_device, False)
                    _log(
                        "MUTE",
                        f"slider unmute at stop device={self._vol_device!r} "
                        f"was_muted={self._slider_mute_active} ok={ok}",
                    )
                except Exception as e:
                    _log("ERR", f"Qt stop slider unmute: {type(e).__name__}: {e}")
                self._slider_mute_active = False
            # Close the streams FIRST (returns immediately; _on_recording_saved
            # finishes the UI side once the WAV is on disk). The restore below
            # queries fresh, i.e. Pa_Terminate — with input streams still open
            # that stops them from this thread while CoreAudio's IO thread is
            # in its start/stop callback, and the two deadlock on each other's
            # mutex: 2026-10-30 17:15 the window hung for good on stop and the
            # 10-minute recording, still only in memory, was lost. The CLI
            # path already had this order.
            self.state.stop_recording()
            try:
                _restore_output_if_needed(
                    resolve_audio_devices(query_fresh=True),
                    reason="post-recording",
                )
            except Exception as e:
                _log("ERR", f"Qt stop output restore: {type(e).__name__}: {e}")
            QTimer.singleShot(200, self._sync_vol_slider)

        def _on_recording_saved(self, saved):
            if saved:
                self._last_recorded = saved
                self.chosen_label.setText(f"{_t('rec.selected_prefix')}{saved.name}")
                self._result_path = None
            self._refresh_action_buttons()

        def _on_status_changed(self, s: str):
            self._current_status = s
            # Captions can be turned on/off mid-recording (set_captions_live);
            # only the brief "saving" window locks the switch, while the last
            # session's engine is still being torn down.
            self.caption_switch.setEnabled(s != "saving")
            # Can't start the next session while the last one is still being
            # written (see _RecorderState.stop_recording).
            self.rec_btn.setEnabled(s != "saving")
            # Same reasoning for the calendar chip: once the file is named,
            # offering to re-link it would be a lie.
            if hasattr(self, "cal_btn"):
                self._render_cal_chip()
            if s == "idle":
                self._apply_rec_btn_style("idle")
                self.title_label.setText(_t("rec.title.idle"))
                self.subtitle_label.setText(_t("rec.subtitle.idle"))
                self.timer_label.setText("00:00:00")
                for b in (self.transcribe_btn, self.notes_btn,
                          self.interview_btn):
                    b.setEnabled(True)
            elif s == "recording":
                self._apply_rec_btn_style("recording")
                self.title_label.setText(_t("rec.title.recording"))
                self.subtitle_label.setText(_t("rec.subtitle.recording"))
                for b in (self.transcribe_btn, self.notes_btn,
                          self.interview_btn):
                    b.setEnabled(False)
            elif s == "saving":
                self._apply_rec_btn_style("idle")
                self.title_label.setText(_t("rec.title.saving"))
                self.subtitle_label.setText(_t("rec.subtitle.saving"))
            elif s == "processing":
                pass  # buttons handled by pipeline-start

        def _apply_rec_btn_style(self, status: str) -> None:
            """Repaint the circular mic button for the current lifecycle
            state. idle = blue; recording = red. Pressed/hover variants are
            slightly darker. The icon (white mic) stays the same — only the
            disk colour swaps."""
            if status == "recording":
                bg, hover, pressed = "#ef4444", "#dc2626", "#b91c1c"
            else:
                bg, hover, pressed = _ACCENT, _ACCENT_HOVER, _ACCENT_PRESSED
            self.rec_btn.setStyleSheet(
                "QPushButton {"
                "  border: none;"
                "  border-radius: 66px;"
                f"  background-color: {bg};"
                "}"
                "QPushButton:hover {"
                f"  background-color: {hover};"
                "}"
                "QPushButton:pressed {"
                f"  background-color: {pressed};"
                "}"
            )

        def _on_elapsed_changed(self, secs: int):
            h, rem = divmod(secs, 3600)
            m, s = divmod(rem, 60)
            self.timer_label.setText(f"{h:02d}:{m:02d}:{s:02d}")

        def _on_warning(self, msg: str):
            self.log_view.setVisible(True)
            self._ui_log(_t("pipe.warn.prefix", msg=msg))

        # AudioDeviceMonitor → vol_device rebind on mid-recording hotplug.
        # Runs on the monitor thread; schedule UI work via QTimer.singleShot.
        def _on_plan_change(self, plan: "AudioPlan"):
            """Called from the AudioDeviceMonitor thread when the resolver's
            active output device changes (idle OR mid-recording hotplug).
            Marshals to the GUI thread for the actual slider transfer.
            """
            new_dev = plan.restore_output_name
            if not new_dev or new_dev == self._vol_device:
                return
            QTimer.singleShot(
                0, lambda nd=new_dev: self._transfer_slider_to_device(nd))

        def _transfer_slider_to_device(self, new_device: str):
            """Re-target the slider's volume + mute intent at `new_device`.

            Runs on the GUI thread. Splits cleanup of the old device based
            on lifecycle:

              • Idle: unmute the old device so the user isn't trapped in
                silence when they switch back (no recording-state
                reconcile to fix it for them).

              • Recording: leave the old device muted (reconcile wants
                inactive Multi-Output subs muted anyway), but register it
                in `_active_mutes` with original=False so
                `_restore_all_recording_mutes` brings it back at stop.
                Reconcile's `current == desired` skip would otherwise leave
                it untracked and permanently muted post-stop.

            On the new device: write the current slider value's volume +
            mute state, and add to `_slider_intent_muted` if at 0% so any
            subsequent reconcile honours the user's intent.
            """
            if not new_device or new_device == self._vol_device:
                return
            old_device = self._vol_device
            val = self.vol_slider.value()
            desired_mute = (val == 0)
            is_recording = _recording_active.is_set()

            with _mutes_lock:
                if old_device:
                    _slider_intent_muted.discard(old_device)
                    if is_recording and old_device not in _active_mutes:
                        _active_mutes[old_device] = False
                        _persist_mutes()
                self._vol_device = new_device
                if desired_mute:
                    _slider_intent_muted.add(new_device)
                else:
                    _slider_intent_muted.discard(new_device)
            self._slider_mute_active = desired_mute

            try:
                set_device_volume(new_device, val / 100.0)
            except Exception as e:
                _log("ERR", f"transfer set_vol new: {type(e).__name__}: {e}")
            try:
                ok = _ca_set_device_mute(new_device, desired_mute)
                _log(
                    "MUTE",
                    f"slider transfer from={old_device!r} to={new_device!r} "
                    f"val={val}% mute={desired_mute} ok={ok} "
                    f"recording={is_recording}",
                )
            except Exception as e:
                _log("ERR", f"transfer mute new: {type(e).__name__}: {e}")

            if old_device and not is_recording:
                try:
                    ok = _ca_set_device_mute(old_device, False)
                    _log("MUTE",
                         f"transfer: idle unmute old={old_device!r} ok={ok}")
                except Exception as e:
                    _log("ERR",
                         f"transfer idle unmute: {type(e).__name__}: {e}")

        # ── Pipeline
        def _start_pipeline(self, transcribe_only: bool = False,
                            mode: "str | None" = None,
                            goal: "dict | None" = None):
            target = self._last_recorded
            if not target or not Path(target).exists():
                self._on_warning(_t("pipe.warn.no_wav"))
                return
            chosen_mode = mode or getattr(args, "mode", None) or cfg.get("mode", "meeting")

            self.log_view.setVisible(True)
            self.log_view.clear()
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(0)
            self.cancel_btn.setVisible(True)
            for b in (self.rec_btn, self.transcribe_btn, self.notes_btn,
                      self.interview_btn, self.sharing_btn, self.goal_btn):
                b.setEnabled(False)
            self.state.set_status("processing")
            _show_download_notice(
                self, _pipeline_download_notice(Path(target)), self.log_view)

            thread = QThread(self)
            worker = _PipelineWorker(target, chosen_mode, cfg,
                                     transcribe_only=transcribe_only, goal=goal)
            worker.moveToThread(thread)
            thread.started.connect(worker.run)
            worker.progress.connect(self.progress_bar.setValue)
            worker.log.connect(self._ui_log)
            worker.done.connect(self._on_pipeline_done)
            worker.failed.connect(self._on_pipeline_failed)
            worker.cancelled.connect(self._on_pipeline_cancelled)
            worker.done.connect(thread.quit)
            worker.failed.connect(thread.quit)
            worker.cancelled.connect(thread.quit)
            thread.finished.connect(worker.deleteLater)
            thread.finished.connect(thread.deleteLater)
            self._pipeline_worker = worker
            self._pipeline_thread = thread
            thread.start()

        def _on_pipeline_done(self, path_str: str):
            self._reset_after_pipeline()
            self._result_path = Path(path_str)
            self._refresh_action_buttons()
            # The run log is transient: every line is already in the daily
            # log file, and the action button flipping to "Open …" is the
            # confirmation that matters. Leaving the pane parked on screen
            # after a successful run is just clutter.
            self._hide_pipeline_log()
            InfoBar.success(
                title=_t("pipe.info.done_title"),
                content=Path(path_str).name,
                isClosable=True, position=InfoBarPosition.TOP,
                duration=4000, parent=self,
            )

        def _on_pipeline_failed(self, msg: str):
            self._reset_after_pipeline()
            # Failures KEEP the log: it is the only place the traceback and
            # the step it died on are visible without opening the log file.
            self._ui_log(_t("pipe.log.failed", err=msg))

        def _on_pipeline_cancelled(self):
            self._reset_after_pipeline()
            self._hide_pipeline_log()

        def _hide_pipeline_log(self):
            self.log_view.clear()
            self.log_view.setVisible(False)

        def _reset_after_pipeline(self):
            self.progress_bar.setVisible(False)
            self.cancel_btn.setVisible(False)
            # Re-arm the cancel button in case `_on_cancel_pipeline` had
            # disabled it during the wrap-up window.
            self.cancel_btn.setEnabled(True)
            # The worker has finished, so a cancel it was asked for is fully
            # consumed. Left set, it would make the next LLM call outside a
            # pipeline (the goal dialog's 「AI 生成 Prompt」) fail as cancelled.
            _PIPELINE_CANCEL.clear()
            for b in (self.rec_btn, self.transcribe_btn, self.notes_btn,
                      self.interview_btn, self.sharing_btn, self.goal_btn):
                b.setEnabled(True)
            self.state.set_status("idle")

        def _on_cancel_pipeline(self):
            # Truly terminate the background pipeline: set the cancel event
            # and SIGKILL any registered subprocess (claude -p …) so the
            # worker thread escapes its blocking call and emits the
            # `cancelled` signal. We keep the cancel button visible but
            # disabled during the wrap-up window so the user sees that
            # termination is in progress; full UI reset happens in
            # `_on_pipeline_cancelled` when the worker confirms.
            worker = self._pipeline_worker
            if worker is None:
                # Worker may have already finished between the click and
                # this handler — fall back to a plain UI reset.
                self._reset_after_pipeline()
                return
            self._ui_log(_t("pipe.log.cancelling"))
            self.cancel_btn.setEnabled(False)
            worker.cancel()

        def _on_import_clicked(self):
            """Pick an external audio file (iPhone .m4a, .mp3, etc.) and
            transcode it into RECORDINGS_DIR. On success the imported file
            becomes the currently-selected recording so the user can run
            transcribe / notes / interview on it immediately.

            ffmpeg is invoked synchronously — typical iPhone Voice Memos
            transcode in <2 s on Apple Silicon, so blocking the UI thread
            with a busy cursor is acceptable. A pipeline already running
            disables the button via `_refresh_action_buttons` semantics,
            but we double-check here to be safe.
            """
            if self._pipeline_thread is not None:
                self._on_warning(_t("ctx.delete_blocked_msg"))
                return
            path_str, _filter = QFileDialog.getOpenFileName(
                self,
                _t("rec.import.dialog_title"),
                "",
                _t("rec.import.filter"),
            )
            if not path_str:
                return
            src = Path(path_str)
            # ffmpeg sanity check up-front so we show the install hint
            # before the user waits on a long transcode that's going to
            # fail anyway.
            if src.suffix.lower() != ".wav" and _ffmpeg_path() is None:
                _alert(self, _t("rec.import.failed_title"),
                       _t("rec.import.no_ffmpeg_msg"))
                return

            self.chosen_label.setText(_t("rec.import.progress"))
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                dst = _import_audio_to_recordings(src)
            except Exception as e:
                QApplication.restoreOverrideCursor()
                _log("ERR", f"import: {type(e).__name__}: {e}")
                self.chosen_label.setText(_t("rec.no_file"))
                _alert(self, _t("rec.import.failed_title"),
                       _t("rec.import.failed_msg_fmt").format(
                           err=f"{type(e).__name__}: {e}"), kind="error")
                return
            QApplication.restoreOverrideCursor()

            self._last_recorded = dst
            self._result_path = None
            self.chosen_label.setText(
                _t("rec.import.done_fmt").format(name=dst.name))
            self._refresh_action_buttons()

        # ── Action buttons — toggle between "generate" and "open" based on
        # whether the corresponding artifact already exists for _last_recorded.
        # When an artifact exists, the button also gets the accent-blue style
        # (#0a84ff — matches the idle mic button) so it reads as a primary
        # "open" affordance instead of a neutral "generate" button.
        def _refresh_action_buttons(self):
            audio = self._last_recorded
            if not audio:
                self.transcribe_btn.setText(_t("rec.btn.transcribe"))
                self.notes_btn.setText(_t("rec.btn.notes"))
                self.interview_btn.setText(_t("rec.btn.interview"))
                self.sharing_btn.setText(_t("rec.btn.sharing"))
                self.goal_btn.setText(_t("goal.btn"))
                for b in (self.transcribe_btn, self.notes_btn,
                          self.interview_btn, self.sharing_btn):
                    _apply_open_btn_style(b, is_open=False)
                return
            self.goal_btn.setText(_t("goal.btn"))
            polish = audio.with_name(audio.stem + ".polish.txt")
            meeting_md = audio.with_name(audio.stem + ".meeting.md")
            interview_md = audio.with_name(audio.stem + ".interview.md")
            sharing_md = audio.with_name(audio.stem + ".sharing.md")
            # Legacy single-`.md` artefact (pre-`.meeting.md`/`.interview.md`
            # split). When it exists and the new-format artefacts don't, the
            # notes button still flips to "open" mode so the user can read
            # the existing summary instead of generating a duplicate file.
            legacy_md = audio.with_name(audio.stem + ".md")
            for btn, exists, gen_key, open_key in (
                (self.transcribe_btn, polish.exists(),
                 "rec.btn.transcribe", "rec.btn.open_transcribe"),
                (self.notes_btn, meeting_md.exists() or legacy_md.exists(),
                 "rec.btn.notes", "rec.btn.open_notes"),
                (self.interview_btn, interview_md.exists(),
                 "rec.btn.interview", "rec.btn.open_interview"),
                (self.sharing_btn, sharing_md.exists(),
                 "rec.btn.sharing", "rec.btn.open_sharing"),
            ):
                btn.setText(_t(open_key if exists else gen_key))
                _apply_open_btn_style(btn, is_open=exists)

        def _on_transcribe_clicked(self):
            audio = self._last_recorded
            if not audio:
                self._on_warning(_t("pipe.warn.no_wav"))
                return
            polish = audio.with_name(audio.stem + ".polish.txt")
            if polish.exists():
                _open_path(polish)
            else:
                self._start_pipeline(transcribe_only=True)

        def _on_meeting_clicked(self):
            audio = self._last_recorded
            if not audio:
                self._on_warning(_t("pipe.warn.no_wav"))
                return
            meeting_md = audio.with_name(audio.stem + ".meeting.md")
            legacy_md = audio.with_name(audio.stem + ".md")
            if meeting_md.exists():
                _open_path(meeting_md)
            elif legacy_md.exists():
                _open_path(legacy_md)
            else:
                self._start_pipeline(mode="meeting")

        def _on_interview_clicked(self):
            audio = self._last_recorded
            if not audio:
                self._on_warning(_t("pipe.warn.no_wav"))
                return
            interview_md = audio.with_name(audio.stem + ".interview.md")
            if interview_md.exists():
                _open_path(interview_md)
            else:
                self._start_pipeline(mode="interview")

        def _on_sharing_clicked(self):
            audio = self._last_recorded
            if not audio:
                self._on_warning(_t("pipe.warn.no_wav"))
                return
            sharing_md = audio.with_name(audio.stem + ".sharing.md")
            if sharing_md.exists():
                _open_path(sharing_md)
            else:
                self._start_pipeline(mode="sharing")

        def _on_goal_clicked(self):
            audio = self._last_recorded
            if audio is not None and not Path(audio).exists():
                audio = None
            _popup_goal_menu(
                self, self.goal_btn, audio,
                # Not _pipeline_thread: this view never resets it after a run.
                can_run=self.state.status == "idle",
                goal_paths=_goal_outputs(audio),
                on_run=lambda g: self._start_pipeline(goal=g))

        # ── Log helper — prefix every UI log line with a wall-clock timestamp
        # so the log_view and the file log share the same time reference.
        def _ui_log(self, msg: str):
            ts = datetime.now().strftime("%H:%M:%S")
            self.log_view.append(f"[{ts}] {msg}")

    # ── History view ──────────────────────────────────────────────────────

    class HistoryInterface(QWidget):
        # `_current` (the meeting in the detail pane) is assigned in half a
        # dozen places; making it a property lets the setter show / hide the
        # empty state without touching any of them.
        @property
        def _current(self):
            return self.__dict__.get("_current_meeting")

        @_current.setter
        def _current(self, m):
            self.__dict__["_current_meeting"] = m
            empty = self.__dict__.get("_detail_empty")
            if empty is not None:
                empty.setVisible(m is None)

        # The calendar fetch for a rename runs off the Qt thread; results come
        # back queued (see RecordingInterface.cal_loaded for why a timer can't
        # do this job).
        cal_rename_ready = pyqtSignal(object, object, str)

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setObjectName("historyInterface")
            self._current: "dict | None" = None
            # One calendar-rename lookup at a time — the menu item disables
            # itself while one is in flight so a double right-click can't
            # queue two ~20 s calls.
            self._cal_rename_busy = False
            # Pipeline state — mirrors RecordingInterface so that the user
            # can re-run transcribe / polish / notes from the history view
            # against a previously-recorded meeting.
            self._pipeline_thread: "QThread | None" = None
            self._pipeline_worker: "_PipelineWorker | None" = None
            # i18n: per-widget setText callbacks + per-tab button refs
            # (SegmentedWidget doesn't expose `setItemText` everywhere, so
            # we capture the underlying button from `addItem`'s return).
            self._lang_callbacks: list = []
            self._tab_buttons: dict = {}
            self._build_ui()
            self._wire()
            self.refresh()

        def _i18n(self, widget, key, attr="setText"):
            def update():
                getattr(widget, attr)(_t(key))
            self._lang_callbacks.append(update)
            update()

        def apply_language(self):
            for cb in self._lang_callbacks:
                cb()
            for route_key, btn in self._tab_buttons.items():
                if btn is not None and hasattr(btn, "setText"):
                    btn.setText(_t(f"hist.tab.{route_key}"))
            self.refresh()
            if self._current is not None:
                self._show_detail(self._current)
            else:
                self.detail_title.setText(_t("hist.default_title"))
            # Action button labels depend on (current language) × (artifact
            # exists on disk) — refresh after _show_detail so the "open X"
            # override wins if a meeting is selected.
            self._refresh_h_action_buttons()

        def _build_ui(self):
            root = QHBoxLayout(self)
            root.setContentsMargins(_VIEW_MARGIN_H, _VIEW_MARGIN_V,
                                    _VIEW_MARGIN_H, _VIEW_MARGIN_V)
            root.setSpacing(_VIEW_COL_GAP)

            # Left: search + filter + list
            left = QFrame(self)
            left.setMinimumWidth(340)
            left.setMaximumWidth(440)
            lv = QVBoxLayout(left)
            lv.setSpacing(12)

            self.search = SearchLineEdit(self)
            self._i18n(self.search, "hist.search_placeholder", attr="setPlaceholderText")

            # Four filter tabs:
            #   all      — every recording (parity with the recording-view sidebar)
            #   done     — has .meeting.md or .interview.md → right pane shows
            #              both summaries concatenated
            #   stt_only — has .polish.txt (but not yet summarised) → right
            #              pane shows the polished transcript
            #   pending  — neither .polish.txt nor any .md → just-recorded
            #              audio waiting for transcribe/polish/notes pipeline
            #
            # We track the active mode in `self._filter_mode` and let each tab
            # update it via its own onClick callback. `SegmentedWidget`'s
            # `currentItemChanged` signal isn't reliably emitted across
            # qfluentwidgets versions, so we don't depend on it here.
            self._filter_mode = "all"
            self.filter = SegmentedWidget(self)

            def _make_tab_handler(key):
                def _handler():
                    self._filter_mode = key
                    self.refresh()
                return _handler

            # Capture each tab's button so apply_language can re-set the
            # label later. `addItem` returns the SegmentedItem button in
            # current qfluentwidgets versions; if it returns None we just
            # leave the tab text fixed in Chinese (graceful fallback).
            self._tab_buttons["all"] = self.filter.addItem(
                "all", _t("hist.tab.all"), _make_tab_handler("all"))
            self._tab_buttons["done"] = self.filter.addItem(
                "done", _t("hist.tab.done"), _make_tab_handler("done"))
            self._tab_buttons["stt_only"] = self.filter.addItem(
                "stt_only", _t("hist.tab.stt_only"), _make_tab_handler("stt_only"))
            self._tab_buttons["pending"] = self.filter.addItem(
                "pending", _t("hist.tab.pending"), _make_tab_handler("pending"))
            self.filter.setCurrentItem("all")

            self.list_w = ListWidget(self)
            self.list_w.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            # Long titles elide; a sideways scrollbar under a list of meetings
            # only ever showed half a title anyway.
            self.list_w.setHorizontalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.list_w.setTextElideMode(Qt.TextElideMode.ElideRight)
            self.list_w.setItemDelegate(_MeetingRowDelegate(self.list_w))
            self.list_w.setMouseTracking(True)
            self.list_w.setFrameShape(QFrame.Shape.NoFrame)
            self.list_w.setStyleSheet("QListWidget { background: transparent; border: none; outline: 0; }")
            self.count_label = _muted(CaptionLabel("", self))
            self.count_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

            lv.addWidget(self.search)
            lv.addWidget(self.filter)
            lv.addWidget(self.list_w, stretch=1)
            lv.addWidget(self.count_label)

            # Wrap the list column in a soft card (paired with the detail
            # card below). Padding deliberately a bit smaller than the
            # recording-view cards because this column is narrower.
            _style_as_card(left, padding=14, name="historyCardLeft")

            # Right: detail (scrollable, wrapped in a rounded card).
            #
            # Layout shape:
            #   right_card (QFrame, "historyCardRight")  ← rounded background
            #     └── scroll (ScrollArea, transparent)
            #           └── detail (QWidget, transparent)
            #
            # Earlier we styled `detail` itself as the card, but a
            # `QScrollArea` ships an opaque viewport that clipped the
            # rounded corners. Now the card lives on the outer QFrame and
            # both the scroll area and its viewport are explicitly painted
            # transparent so the wrapper's rounded background shows
            # through on every side.
            scroll = ScrollArea(self)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            # No stylesheet on the scroll area itself: any QSS there makes Qt
            # draw old-style scrollbars with arrow buttons instead of macOS's
            # native overlay ones. Transparency comes from the viewport's
            # autofill (below) and the inner widget's own style.
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            # Defensive: explicitly clear the viewport's auto-fill so a
            # system style can't slip an opaque background back in.
            scroll.viewport().setAutoFillBackground(False)

            detail = QWidget()
            detail.setObjectName("historyDetailInner")
            detail.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            detail.setStyleSheet("#historyDetailInner { background: transparent; }")
            dv = QVBoxLayout(detail)
            dv.setContentsMargins(16, 16, 16, 16)
            dv.setSpacing(14)

            # ── Action row (top-right) + progress + log view ───────────
            # Mirrors RecordingInterface's pipeline-launch UX so a user can
            # re-run transcribe / polish / notes on any previously-recorded
            # meeting from the history view directly.
            # Same treatment as the recording view's action row: plain
            # `PushButton`s (neutral surface colour) plus `addStretch` on
            # BOTH sides so the row centres in the detail pane instead of
            # right-aligning. Text + style are managed entirely by
            # `_refresh_h_action_buttons()` — mirrors RecordingInterface so
            # a meeting whose artifact already exists on disk renders the
            # corresponding button as a blue "open the result" affordance.
            self.h_transcribe_btn = PushButton("", self)
            self.h_notes_btn = PushButton("", self)
            self.h_interview_btn = PushButton("", self)
            self.h_sharing_btn = PushButton("", self)
            self.h_goal_btn = PushButton("", self)
            for b in (self.h_transcribe_btn, self.h_notes_btn,
                      self.h_interview_btn, self.h_sharing_btn,
                      self.h_goal_btn):
                b.setEnabled(False)  # no meeting selected at startup
            self._refresh_h_action_buttons()
            actions_row = QHBoxLayout()
            actions_row.addStretch(1)
            actions_row.addWidget(self.h_transcribe_btn)
            actions_row.addWidget(self.h_notes_btn)
            actions_row.addWidget(self.h_interview_btn)
            actions_row.addWidget(self.h_sharing_btn)
            actions_row.addWidget(self.h_goal_btn)
            actions_row.addStretch(1)
            dv.addLayout(actions_row)

            self.h_progress = ProgressBar(self)
            self.h_progress.setVisible(False)
            dv.addWidget(self.h_progress)

            self.h_cancel_btn = PushButton("", self)
            self._i18n(self.h_cancel_btn, "hist.btn.cancel")
            self.h_cancel_btn.setVisible(False)
            dv.addWidget(self.h_cancel_btn)

            self.h_log_view = TextEdit(self)
            self.h_log_view.setReadOnly(True)
            self.h_log_view.setMaximumHeight(160)
            self.h_log_view.setVisible(False)
            dv.addWidget(self.h_log_view)

            dv.addWidget(self._sep())

            # ── Detail content (title / meta / body / participants / todos)
            self.detail_title = SubtitleLabel(_t("hist.default_title"), self)
            self.detail_title.setWordWrap(True)
            dv.addWidget(self.detail_title)

            meta_row = QHBoxLayout()
            self.meta_date = _muted(CaptionLabel("", self))
            self.meta_dur = _muted(CaptionLabel("", self))
            self.meta_participants = _muted(CaptionLabel("", self))
            meta_row.addWidget(self.meta_date)
            meta_row.addSpacing(12)
            meta_row.addWidget(self.meta_dur)
            meta_row.addSpacing(12)
            meta_row.addWidget(self.meta_participants)
            meta_row.addStretch(1)
            dv.addLayout(meta_row)
            dv.addWidget(self._sep())

            self.body_title = _section_label(StrongBodyLabel("", self))
            self._i18n(self.body_title, "hist.body_title")
            self.body_browser = TextBrowser(self)
            self.body_browser.setMinimumHeight(320)
            _style_reading_pane(self.body_browser)
            dv.addWidget(self.body_title)
            dv.addWidget(self.body_browser)
            dv.addWidget(self._sep())

            _participants_title = _section_label(StrongBodyLabel("", self))
            self._i18n(_participants_title, "hist.participants")
            dv.addWidget(_participants_title)
            self.participants_label = BodyLabel(_placeholder_no_data(), self)
            dv.addWidget(self.participants_label)
            dv.addWidget(self._sep())

            _todos_title = _section_label(StrongBodyLabel("", self))
            self._i18n(_todos_title, "hist.todos")
            dv.addWidget(_todos_title)
            self.todos_label = BodyLabel(_placeholder_no_data(), self)
            dv.addWidget(self.todos_label)

            dv.addStretch(1)
            scroll.setWidget(detail)

            # Outer rounded-card wrapper around the scroll area. This is
            # what actually paints the soft-gray background and the 14-px
            # corner radius; `detail` itself stays transparent so we don't
            # double-paint the surface.
            right_card = QFrame(self)
            right_card.setObjectName("historyCardRight")
            right_card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            right_card.setStyleSheet(
                f"#historyCardRight {{ background-color: {_CARD_BG}; "
                f"border: 1px solid {_HAIRLINE}; border-radius: 12px; }}"
            )
            rcv = QVBoxLayout(right_card)
            rcv.setContentsMargins(0, 0, 0, 0)
            rcv.setSpacing(0)
            rcv.addWidget(scroll)
            self._detail_empty = _EmptyState(right_card, FluentIcon.DOCUMENT, opaque=True)
            _paint_empty = lambda: self._detail_empty.set_text(
                _t("hist.default_title"), _t("hist.empty_sub"))
            self._lang_callbacks.append(_paint_empty)
            _paint_empty()
            self._detail_empty.setVisible(self._current is None)

            root.addWidget(left)
            root.addWidget(right_card, stretch=1)

        def _sep(self) -> QFrame:
            # Hairline, not a sunken QFrame line: the 3D groove read as a
            # heavy rule between every section of the detail pane.
            s = QFrame(self)
            s.setObjectName("histDivider")
            s.setFixedHeight(1)
            s.setStyleSheet(f"#histDivider {{ background-color: {_HAIRLINE}; border: none; }}")
            return s

        def _wire(self):
            self.list_w.itemClicked.connect(self._on_pick)
            self.search.textChanged.connect(lambda _t: self.refresh())
            # Filter tabs already wire themselves via the onClick callbacks
            # registered in addItem(...) — no `currentItemChanged` signal
            # connection needed (and it isn't reliably emitted anyway).
            self.list_w.customContextMenuRequested.connect(self._on_context_menu)
            self.cal_rename_ready.connect(self._on_cal_rename_ready)

            self.h_transcribe_btn.clicked.connect(self._on_h_transcribe_clicked)
            self.h_notes_btn.clicked.connect(self._on_h_meeting_clicked)
            self.h_interview_btn.clicked.connect(self._on_h_interview_clicked)
            self.h_sharing_btn.clicked.connect(self._on_h_sharing_clicked)
            self.h_goal_btn.clicked.connect(self._on_h_goal_clicked)
            self.h_cancel_btn.clicked.connect(self._on_cancel_pipeline)

        # ── Action buttons — mirror RecordingInterface: each toggles
        # between "generate" / "open" based on whether the corresponding
        # output file already exists for the currently-selected meeting,
        # and switches to the accent-blue style when it's an "open"
        # affordance (matches the idle mic button colour).
        def _refresh_h_action_buttons(self):
            m = self._current
            if not m:
                self.h_transcribe_btn.setText(_t("hist.btn.transcribe"))
                self.h_notes_btn.setText(_t("hist.btn.notes"))
                self.h_interview_btn.setText(_t("hist.btn.interview"))
                self.h_sharing_btn.setText(_t("hist.btn.sharing"))
                self.h_goal_btn.setText(_t("goal.btn"))
                for b in (self.h_transcribe_btn, self.h_notes_btn,
                          self.h_interview_btn, self.h_sharing_btn,
                      self.h_goal_btn):
                    _apply_open_btn_style(b, is_open=False)
                return
            self.h_goal_btn.setText(_t("goal.btn"))
            _apply_open_btn_style(self.h_goal_btn, is_open=False)
            polish_p = m.get("polish_path")
            meeting_p = m.get("meeting_md_path")
            interview_p = m.get("interview_md_path")
            sharing_p = m.get("sharing_md_path")
            # Legacy single-`.md` artefact (`md_path` is set + `md_mode` is
            # None means a pre-split `.md` file). Counts as "meeting notes
            # exist" for the open-toggle so the user can read the existing
            # summary without re-running the pipeline.
            legacy_p = (
                m.get("md_path") if (meeting_p is None and interview_p is None
                                     and sharing_p is None
                                     and m.get("has_md")) else None
            )
            for btn, exists, gen_key, open_key in (
                (self.h_transcribe_btn, polish_p is not None,
                 "hist.btn.transcribe", "hist.btn.open_transcribe"),
                (self.h_notes_btn, meeting_p is not None or legacy_p is not None,
                 "hist.btn.notes", "hist.btn.open_notes"),
                (self.h_interview_btn, interview_p is not None,
                 "hist.btn.interview", "hist.btn.open_interview"),
                (self.h_sharing_btn, sharing_p is not None,
                 "hist.btn.sharing", "hist.btn.open_sharing"),
            ):
                btn.setText(_t(open_key if exists else gen_key))
                _apply_open_btn_style(btn, is_open=exists)

        # Open-or-generate click handlers. If the corresponding artifact
        # already exists for `self._current`, just open it; otherwise kick
        # off the pipeline (transcribe-only / meeting / interview).
        def _on_h_transcribe_clicked(self):
            m = self._current
            if not m:
                return
            polish_p = m.get("polish_path")
            if polish_p:
                _open_path(polish_p)
            else:
                self._start_pipeline(transcribe_only=True)

        def _on_h_meeting_clicked(self):
            m = self._current
            if not m:
                return
            meeting_p = m.get("meeting_md_path")
            interview_p = m.get("interview_md_path")
            legacy_p = (
                m.get("md_path") if (meeting_p is None and interview_p is None
                                     and m.get("has_md")) else None
            )
            if meeting_p:
                _open_path(meeting_p)
            elif legacy_p:
                _open_path(legacy_p)
            else:
                self._start_pipeline(mode="meeting")

        def _on_h_interview_clicked(self):
            m = self._current
            if not m:
                return
            interview_p = m.get("interview_md_path")
            if interview_p:
                _open_path(interview_p)
            else:
                self._start_pipeline(mode="interview")

        def _on_h_sharing_clicked(self):
            m = self._current
            if not m:
                return
            sharing_p = m.get("sharing_md_path")
            if sharing_p:
                _open_path(sharing_p)
            else:
                self._start_pipeline(mode="sharing")

        def _on_h_goal_clicked(self):
            m = self._current
            if not m:
                return
            audio = m["wav_path"] if m.get("audio_exists", True) else None
            # Outputs come from the scan, so they still open after the audio
            # itself was deleted; generating needs the audio.
            paths = {gid: p for gid, p in (m.get("goal_paths") or {}).items()}
            _popup_goal_menu(
                self, self.h_goal_btn, m["wav_path"],
                can_run=self._pipeline_thread is None and audio is not None,
                goal_paths=paths,
                on_run=lambda g: self._start_pipeline(goal=g))

        def refresh(self):
            self.list_w.clear()
            q = (self.search.text() or "").strip().lower()
            mode = self._filter_mode  # 'all' | 'done' | 'stt_only' | 'pending'
            shown = 0
            for m in _list_recordings():
                # Filter by tab
                if mode == "done":
                    if not (m["has_md"]):
                        continue
                elif mode == "stt_only":
                    if not m["has_polish"]:
                        continue
                elif mode == "pending":
                    # Neither a polished transcript nor any summary yet —
                    # raw audio waiting on the pipeline.
                    if m["has_md"] or m["has_polish"]:
                        continue
                # Substring filter (case-insensitive) on the full stem
                if q and q not in m["stem"].lower():
                    continue
                label = _format_timestamp_label(m["stem"])
                date_part, _, title = label.partition(" · ")
                dur = _audio_duration_secs(m["wav_path"])
                if not m["audio_exists"]:
                    tone = "audio_missing"
                elif m["has_md"]:
                    tone = "done"
                elif m["has_polish"]:
                    tone = "transcribed"
                else:
                    tone = "audio_only"
                badge = _t(f"hist.badge.{tone}")
                meta = date_part if not m["audio_exists"] else \
                    f"{date_part}  ·  {_format_duration(dur)}"
                item = QListWidgetItem(title or _t("hist.untitled"))
                item.setData(Qt.ItemDataRole.UserRole, m)
                item.setData(_ROW_ROLE, {"title": title or _t("hist.untitled"),
                                         "meta": meta, "badge": badge, "tone": tone})
                self.list_w.addItem(item)
                shown += 1
            self.count_label.setText(_t("hist.count_fmt", n=shown))

        def _on_pick(self, item: QListWidgetItem):
            data = item.data(Qt.ItemDataRole.UserRole)
            if not data:
                return
            self._show_detail(data)

        def _show_detail(self, m: dict):
            self._current = m
            label = _format_timestamp_label(m["stem"])
            date_part, _, name = label.partition(" · ")
            self.detail_title.setText(name or _t("hist.untitled"))
            self.meta_date.setText(date_part)
            dur = _audio_duration_secs(m["wav_path"])
            self.meta_dur.setText(_format_duration(dur))
            self.meta_participants.setText("")

            # Body content is tab-dependent:
            #   全部       → meeting.md > interview.md > polish.txt > raw.txt
            #   已总结     → meeting.md + interview.md concatenated (if both)
            #   已录音转文字 → polish.txt only
            #   待处理     → raw.txt or placeholder
            self._render_body_for_mode(m, self._filter_mode)

            # Until a `.meta.json` sidecar is introduced (Phase 2), we have
            # no source for participants / todos — show the placeholder
            # both fields user said to show.
            self.participants_label.setText(_placeholder_no_data())
            self.todos_label.setText(_placeholder_no_data())

            # Now that a meeting is selected, the pipeline buttons are
            # actionable (unless one is already running).
            running = self._pipeline_thread is not None
            audio_exists = m.get("audio_exists", True)
            for b in (self.h_transcribe_btn, self.h_notes_btn,
                      self.h_interview_btn, self.h_sharing_btn,
                      self.h_goal_btn):
                b.setEnabled(not running and (audio_exists or self._button_opens_existing(b, m)))
            # Refresh "generate / open" label + style for the new selection.
            self._refresh_h_action_buttons()

        def _button_opens_existing(self, button, m: dict) -> bool:
            """Allow opening surviving artifacts even when the audio is gone."""
            paths = {
                self.h_transcribe_btn: m.get("polish_path"),
                self.h_notes_btn: m.get("meeting_md_path") or m.get("md_path"),
                self.h_interview_btn: m.get("interview_md_path"),
                self.h_sharing_btn: m.get("sharing_md_path"),
                # The goal menu also hosts 新建 / 编辑, so it is always usable.
                self.h_goal_btn: m.get("wav_path"),
            }
            return paths.get(button) is not None

        def _set_body_markdown(self, md: str):
            self.body_browser.setMarkdown(md)
            _apply_callout_styles(self.body_browser.document())

        def _render_body_for_mode(self, m: dict, mode: str):
            meeting_p = m.get("meeting_md_path")
            interview_p = m.get("interview_md_path")
            sharing_p = m.get("sharing_md_path")
            polish_p = m.get("polish_path")
            raw_p = m.get("raw_path")
            # Legacy pre-split `.md` only fires when none of the new-format
            # artefacts exist; without this guard, a sharing-only recording
            # would render the legacy fallback alongside its real sharing.
            legacy_p = (
                m.get("md_path") if (m.get("md_mode") is None and m.get("has_md"))
                else None
            )

            def _read(p):
                try:
                    return Path(p).read_text(encoding="utf-8")
                except Exception as e:
                    return _t("hist.body.read_error", name=Path(p).name, err=str(e))

            # Custom-goal outputs, in the goals' own order (unknown ids —
            # goals deleted since — last). Each file already starts with its
            # goal's title, so it gets no extra heading here.
            order = {g["id"]: i for i, g in enumerate(_load_goals())}
            goal_files = sorted((m.get("goal_paths") or {}).items(),
                                key=lambda kv: (order.get(kv[0], len(order)), kv[0]))
            goal_parts = [_read(p) for _gid, p in goal_files]

            if mode == "done":
                parts: list[str] = []
                if meeting_p:
                    parts.append(f"# 📝 {_t('hist.body.notes_meeting')}\n\n{_read(meeting_p)}")
                if interview_p:
                    parts.append(f"# 🎤 {_t('hist.body.notes_interview')}\n\n{_read(interview_p)}")
                if sharing_p:
                    parts.append(f"# 🎓 {_t('hist.body.notes_sharing')}\n\n{_read(sharing_p)}")
                if legacy_p and not (meeting_p or interview_p or sharing_p):
                    parts.append(_read(legacy_p))
                parts.extend(goal_parts)
                if parts:
                    self._set_body_markdown("\n\n---\n\n".join(parts))
                    # Title: name the single artifact if there's only one, else
                    # "Multiple summaries". (Don't try to enumerate every
                    # combination — the body itself shows the contents.)
                    present = [p for p in (meeting_p, interview_p, sharing_p) if p]
                    if len(present) + len(goal_parts) == 1 and goal_parts:
                        self.body_title.setText(_t("hist.body.notes_goal"))
                    elif len(present) + len(goal_parts) == 1:
                        if meeting_p:
                            self.body_title.setText(_t("hist.body.notes_meeting"))
                        elif interview_p:
                            self.body_title.setText(_t("hist.body.notes_interview"))
                        else:
                            self.body_title.setText(_t("hist.body.notes_sharing"))
                    else:
                        # Pre-existing "notes_both" label still reads sensibly
                        # for any multi-artifact combination ("Meeting Notes +
                        # Interview Report"-style listing); the body content
                        # is unambiguous regardless.
                        self.body_title.setText(_t("hist.body.notes_both"))
                else:
                    self.body_browser.setPlainText(_t("hist.body.no_notes"))
                    self.body_title.setText(_t("hist.body.default"))
                return

            if mode == "stt_only":
                if polish_p:
                    self.body_browser.setPlainText(_read(polish_p))
                    self.body_title.setText(_t("hist.body.polish_only"))
                else:
                    self.body_browser.setPlainText(_t("hist.body.no_polish"))
                    self.body_title.setText(_t("hist.body.default"))
                return

            if mode == "pending":
                # 待处理 tab: no polish + no summary yet. Show the raw FunASR
                # transcript if it exists (e.g. transcribe finished but polish
                # didn't), otherwise a friendly placeholder.
                if raw_p:
                    self.body_browser.setPlainText(_read(raw_p))
                    self.body_title.setText(_t("hist.body.raw_pending"))
                else:
                    self.body_browser.setPlainText(_t("hist.body.pending_placeholder"))
                    self.body_title.setText(_t("hist.body.default"))
                return

            # mode == "all" (default): show the richest available artifact.
            # If multiple summary artifacts exist on the same recording,
            # concatenate them so the user doesn't have to flip tabs to see
            # "I have both a meeting summary AND a sharing summary on this
            # recording".
            summary_parts: list[str] = []
            if meeting_p:
                summary_parts.append(
                    f"# 📝 {_t('hist.body.notes_meeting')}\n\n{_read(meeting_p)}"
                )
            if interview_p:
                summary_parts.append(
                    f"# 🎤 {_t('hist.body.notes_interview')}\n\n{_read(interview_p)}"
                )
            if sharing_p:
                summary_parts.append(
                    f"# 🎓 {_t('hist.body.notes_sharing')}\n\n{_read(sharing_p)}"
                )
            summary_parts.extend(goal_parts)
            if len(summary_parts) >= 2:
                self._set_body_markdown("\n\n---\n\n".join(summary_parts))
                self.body_title.setText(_t("hist.body.notes_both"))
            elif meeting_p:
                self._set_body_markdown(_read(meeting_p))
                self.body_title.setText(_t("hist.body.notes_meeting_md"))
            elif interview_p:
                self._set_body_markdown(_read(interview_p))
                self.body_title.setText(_t("hist.body.notes_interview_md"))
            elif sharing_p:
                self._set_body_markdown(_read(sharing_p))
                self.body_title.setText(_t("hist.body.notes_sharing_md"))
            elif goal_parts:
                self._set_body_markdown(goal_parts[0])
                self.body_title.setText(_t("hist.body.notes_goal"))
            elif legacy_p:
                self._set_body_markdown(_read(legacy_p))
                self.body_title.setText(_t("hist.body.notes_legacy_md"))
            elif polish_p:
                self.body_browser.setPlainText(_read(polish_p))
                self.body_title.setText(_t("hist.body.polish_only"))
            elif raw_p:
                self.body_browser.setPlainText(_read(raw_p))
                self.body_title.setText(_t("hist.body.raw_only"))
            else:
                self.body_browser.setPlainText(_t("hist.body.none"))
                self.body_title.setText(_t("hist.body.default"))

        # Right-click → rename / open enclosing folder (mirrors the
        # recording-view sidebar). Renames cascade across every sibling
        # file via _rename_meeting_files.
        # ── Rename from the recording's own day on the calendar ───────────
        #
        # The recording's timestamp — not "today" — decides which day is
        # fetched, so a meeting recorded last Tuesday still resolves.

        def _start_cal_rename(self, data: dict):
            wav = data.get("wav_path")
            when = _recording_started_at(wav) if wav else None
            if when is None:
                _alert(self, _t("ctx.rename_failed_title"),
                                    _t("ctx.rename_failed_format"))
                return
            self._cal_rename_busy = True
            day = when.strftime("%Y-%m-%d")
            InfoBar.info(title=_t("ctx.cal_loading_title"),
                         content=_t("ctx.cal_loading_body", day=day),
                         parent=self.window(), position=InfoBarPosition.TOP,
                         duration=3000)

            def _work():
                try:
                    events, err = _calendar_events_cached(day, cfg)
                except Exception as e:                # pragma: no cover
                    _log("ERR", f"cal rename fetch: {type(e).__name__}: {e}")
                    events, err = [], "cal.err.unknown"
                self.cal_rename_ready.emit(data, events, err)

            threading.Thread(target=_work, name="cal-rename", daemon=True).start()

        def _on_cal_rename_ready(self, data, events, err):
            self._cal_rename_busy = False
            if err:
                InfoBar.warning(title=_t("cfg.title.calendar"), content=_t(err),
                                parent=self.window(),
                                position=InfoBarPosition.TOP, duration=8000)
                return
            wav = data.get("wav_path")
            when = _recording_started_at(wav)
            if when is None:
                return
            ranked = _rank_events_for_recording(events, when)
            if not ranked:
                InfoBar.info(title=_t("cfg.title.calendar"),
                             content=_t("ctx.cal_no_events",
                                        day=when.strftime("%Y-%m-%d")),
                             parent=self.window(),
                             position=InfoBarPosition.TOP, duration=5000)
                return
            labels = [f"{e.start}  {e.title}" if e.start else e.title
                      for e in ranked]
            choice, ok = QInputDialog.getItem(
                self, _t("ctx.cal_pick_title"),
                _t("ctx.cal_pick_prompt", ts=when.strftime("%H:%M")),
                labels, 0, False)
            if not ok or choice not in labels:
                return
            ev = ranked[labels.index(choice)]
            clean = _sanitize_meeting_custom_name(ev.title)
            if not clean:
                return
            new_wav = _rename_meeting_files(wav, clean)
            if new_wav is None:
                _alert(self, _t("ctx.rename_failed_title"),
                                    _t("ctx.rename_failed_collision"))
                return
            # Give the recording the sidecar it would have had if the event
            # had been linked before recording started.
            _write_meeting_meta(new_wav, _event_to_meta(ev))
            _log("CAL", f"history rename: {Path(wav).name} → {new_wav.name}")
            if self._current is not None and self._current.get("wav_path") == wav:
                self._current = None
            self.refresh()
            InfoBar.success(title=_t("cal.applied_title"), content=new_wav.name,
                            parent=self.window(),
                            position=InfoBarPosition.TOP, duration=4000)

        def _on_context_menu(self, pos: "QPoint"):
            item = self.list_w.itemAt(pos)
            if item is None:
                return
            data = item.data(Qt.ItemDataRole.UserRole)
            if not data:
                return
            menu = QMenu(self.list_w)
            act_rename = QAction(_t("ctx.rename"), menu)
            # Rename from that day's calendar. Separate from 重命名 rather
            # than folded into it because the fetch is a ~20 s LLM call — it
            # must be the user asking for it, not a side effect of wanting to
            # type a name.
            act_cal_rename = QAction(_t("ctx.rename_from_calendar"), menu)
            act_cal_rename.setEnabled(
                bool((cfg.get("calendar") or {}).get("enabled", False))
                and not self._cal_rename_busy)
            act_delete = QAction(_t("ctx.delete"), menu)
            act_reveal = QAction(_t("ctx.reveal"), menu)
            menu.addAction(act_rename)
            menu.addAction(act_cal_rename)
            menu.addAction(act_delete)
            menu.addAction(act_reveal)

            def _do_rename():
                ts, current_custom = _split_meeting_stem(data["stem"])
                if not ts:
                    _alert(self, _t("ctx.rename_failed_title"),
                                        _t("ctx.rename_failed_format"))
                    return
                new_name, ok = QInputDialog.getText(
                    self, _t("ctx.rename_dialog_title"),
                    _t("ctx.rename_dialog_prompt", ts=ts),
                    text=current_custom or "",
                )
                if not ok:
                    return
                clean = _sanitize_meeting_custom_name(new_name)
                if clean == (current_custom or ""):
                    return
                new_wav = _rename_meeting_files(data["wav_path"], clean)
                if new_wav is None:
                    _alert(self, _t("ctx.rename_failed_title"),
                                        _t("ctx.rename_failed_collision"))
                    return
                # If the renamed meeting is the one currently shown in the
                # right pane, follow it — without this `self._current` keeps
                # the OLD `wav_path` / `polish_path` / ... and the action
                # buttons act on the now-nonexistent old paths.
                was_current = (
                    self._current is not None
                    and self._current.get("wav_path") == data["wav_path"]
                )
                self.refresh()
                if was_current:
                    fresh = next(
                        (m for m in _list_recordings() if m["wav_path"] == new_wav),
                        None,
                    )
                    if fresh is not None:
                        self._show_detail(fresh)

            def _do_reveal():
                _open_path(data["wav_path"].parent)

            def _do_delete():
                wav = data["wav_path"]
                # Guard: a running pipeline owns the files. Same logic as
                # RecordingInterface — block delete and tell the user why.
                if self._pipeline_thread is not None:
                    _alert(
                        self, _t("ctx.delete_blocked_title"),
                        _t("ctx.delete_blocked_msg"),
                    )
                    return
                if not _confirm_dialog(
                    self,
                    _t("ctx.delete_title",
                       name=_format_timestamp_label(data["stem"]).partition(" · ")[2]
                       or _format_timestamp_label(data["stem"])),
                    _t("ctx.delete_confirm"),
                    confirm=_t("ctx.delete_btn"), destructive=True,
                ):
                    return
                _deleted, errors = _delete_meeting_files(wav)
                if errors:
                    _alert(self, _t("ctx.delete_failed_title"),
                           _t("ctx.delete_failed_msg", err="\n".join(errors)),
                           kind="error")
                # If the deleted file was the currently-displayed meeting,
                # clear the right-pane detail.
                if self._current is not None and \
                        self._current.get("wav_path") == wav:
                    self._current = None
                    self.detail_title.setText(_t("hist.default_title"))
                    self.body_browser.setPlainText("")
                    for b in (self.h_transcribe_btn, self.h_notes_btn,
                              self.h_interview_btn, self.h_sharing_btn,
                      self.h_goal_btn):
                        b.setEnabled(False)
                self.refresh()

            # Same async-popup pattern as RecordingInterface's history menu
            # (see the comment there): no nested exec() loop, handlers
            # deferred past the menu teardown, screen pinned explicitly.
            menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

            def _defer(fn):
                return lambda: QTimer.singleShot(0, fn)

            act_rename.triggered.connect(_defer(_do_rename))
            act_cal_rename.triggered.connect(
                _defer(lambda: self._start_cal_rename(data)))
            act_reveal.triggered.connect(_defer(_do_reveal))
            act_delete.triggered.connect(_defer(_do_delete))
            global_pos = self.list_w.mapToGlobal(pos)
            screen = QGuiApplication.screenAt(global_pos)
            if screen is not None:
                menu.setScreen(screen)
            self._ctx_menu = menu  # keep the wrapper alive while shown
            menu.popup(global_pos)

        # ── Pipeline (transcribe / meeting / interview) ────────────────
        # Re-runs the transcribe/polish/notes pipeline on a previously-
        # recorded meeting. Functionally identical to RecordingInterface's
        # pipeline flow, just driven from the currently-selected history
        # item instead of the freshly-recorded file.

        def _start_pipeline(self, transcribe_only: bool = False,
                            mode: "str | None" = None,
                            goal: "dict | None" = None):
            if not self._current:
                return
            target: Path = self._current["wav_path"]
            if not target.exists():
                _alert(
                    self, _t("pipe.warn.file_missing_title"),
                    _t("pipe.warn.file_missing_msg", name=target.name),
                )
                return
            chosen_mode = mode or getattr(args, "mode", None) or cfg.get("mode", "meeting")

            self.h_log_view.setVisible(True)
            self.h_log_view.clear()
            self.h_progress.setVisible(True)
            self.h_progress.setValue(0)
            self.h_cancel_btn.setVisible(True)
            for b in (self.h_transcribe_btn, self.h_notes_btn,
                      self.h_interview_btn, self.h_sharing_btn,
                      self.h_goal_btn):
                b.setEnabled(False)
            _show_download_notice(
                self, _pipeline_download_notice(target), self.h_log_view)

            thread = QThread(self)
            worker = _PipelineWorker(target, chosen_mode, cfg,
                                     transcribe_only=transcribe_only, goal=goal)
            worker.moveToThread(thread)
            thread.started.connect(worker.run)
            worker.progress.connect(self.h_progress.setValue)
            worker.log.connect(self.h_log_view.append)
            worker.done.connect(self._on_pipeline_done)
            worker.failed.connect(self._on_pipeline_failed)
            worker.cancelled.connect(self._on_pipeline_cancelled)
            worker.done.connect(thread.quit)
            worker.failed.connect(thread.quit)
            worker.cancelled.connect(thread.quit)
            thread.finished.connect(worker.deleteLater)
            thread.finished.connect(thread.deleteLater)
            self._pipeline_worker = worker
            self._pipeline_thread = thread
            thread.start()

        def _on_pipeline_done(self, path_str: str):
            self._reset_after_pipeline()
            # Same as the recording view: the run log is transient on success
            # (it all lives in the daily log file), a toast reports the result.
            self._hide_pipeline_log()
            InfoBar.success(
                title=_t("pipe.info.done_title"),
                content=Path(path_str).name,
                isClosable=True, position=InfoBarPosition.TOP,
                duration=4000, parent=self,
            )
            # Re-render: the .md / .polish.txt artifact list just changed.
            self.refresh()
            if self._current is not None:
                # Re-load the current meeting's detail so newly-produced
                # artifacts (.meeting.md / .interview.md / .polish.txt)
                # show up in the body pane immediately.
                fresh = next(
                    (m for m in _list_recordings()
                     if m["wav_path"] == self._current["wav_path"]),
                    None,
                )
                if fresh is not None:
                    self._show_detail(fresh)

        def _on_pipeline_failed(self, msg: str):
            self._reset_after_pipeline()
            self.h_log_view.append(_t("pipe.log.failed", err=msg))

        def _on_pipeline_cancelled(self):
            self._reset_after_pipeline()
            self._hide_pipeline_log()

        def _hide_pipeline_log(self):
            self.h_log_view.clear()
            self.h_log_view.setVisible(False)

        def _reset_after_pipeline(self):
            self.h_progress.setVisible(False)
            self.h_cancel_btn.setVisible(False)
            # Re-arm the cancel button in case `_on_cancel_pipeline` had
            # disabled it during the wrap-up window.
            self.h_cancel_btn.setEnabled(True)
            # See RecordingInterface._reset_after_pipeline.
            _PIPELINE_CANCEL.clear()
            self._pipeline_worker = None
            self._pipeline_thread = None
            # Re-enable action buttons iff a meeting is currently selected.
            has_selection = self._current is not None
            for b in (self.h_transcribe_btn, self.h_notes_btn,
                      self.h_interview_btn, self.h_sharing_btn,
                      self.h_goal_btn):
                b.setEnabled(has_selection)
            # A just-completed pipeline may have produced new artifacts —
            # re-render the "generate / open" toggle.
            self._refresh_h_action_buttons()

        def _on_cancel_pipeline(self):
            # Truly terminate the background pipeline: set the cancel event
            # and SIGKILL any registered subprocess (claude -p …) so the
            # worker thread escapes its blocking call and emits the
            # `cancelled` signal. We keep the cancel button visible but
            # disabled during the wrap-up window so the user sees that
            # termination is in progress; full UI reset happens in
            # `_on_pipeline_cancelled` when the worker confirms.
            worker = self._pipeline_worker
            if worker is None:
                self._reset_after_pipeline()
                return
            self.h_log_view.append(_t("pipe.log.cancelling"))
            self.h_cancel_btn.setEnabled(False)
            worker.cancel()

    # ── Config view ───────────────────────────────────────────────────────

    class ConfigInterface(QWidget):
        """Two stacked cards:

          1. **Background-task concurrency** — single SpinBox + Apply button.
             Bumps two keys at once (``polish_max_workers`` and
             ``stt.funasr.workers``) and persists via ``save_config`` so
             JSONC comments survive.

          2. **Raw editor for ``config.jsonc``** — the file's actual text
             (with ``//`` comments) in a PlainTextEdit. Save button writes
             back after a JSONC-strip → ``json.loads`` validation; an
             invalid edit shows an InfoBar.error and does NOT touch disk.
        """

        # Preflight runs off the Qt thread — same queued-signal requirement
        # as RecordingInterface.cal_loaded (see the comment there).
        cal_checked = pyqtSignal(object)
        # 「测试连接」 runs a real LLM call off the Qt thread.
        env_tested = pyqtSignal(bool, str)

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setObjectName("configInterface")
            self._lang_callbacks: list = []
            self._env_items: "list[EnvItem]" = []
            self._env_test: "tuple[str, str] | None" = None
            self._cal_last_status: "CalendarStatus | None" = None
            self._cal_then = None
            self._build_ui()
            self._wire()
            self._load_into_widgets()

        def _i18n(self, widget, key, attr="setText"):
            def update():
                getattr(widget, attr)(_t(key))
            self._lang_callbacks.append(update)
            update()

        def apply_language(self):
            for cb in self._lang_callbacks:
                cb()
            # Connector states and the hint line are state-dependent.
            self._cal_render_status(self._cal_last_status)
            self._env_render()

        def _build_ui(self):
            # macOS System Settings layout: a gray page, a small gray header
            # per group, and the group's rows in one white rounded card with
            # inset hairlines between them (`_GroupCard`). Scrollable — the
            # page is far taller than a 640 px window.
            outer = QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)
            scroll = ScrollArea(self)
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.viewport().setAutoFillBackground(False)
            inner = QWidget(scroll)
            inner.setObjectName("configInner")
            inner.setStyleSheet("#configInner { background: transparent; }")
            scroll.setWidget(inner)
            outer.addWidget(scroll)
            root = QVBoxLayout(inner)
            root.setContentsMargins(_VIEW_MARGIN_H + 12, _VIEW_MARGIN_V,
                                    _VIEW_MARGIN_H + 12, _VIEW_MARGIN_V)
            root.setSpacing(0)
            self._page = root

            # ── Environment ──
            card = self._section("cfg.title.env", "cfg.desc.env")
            self._env_rows: dict = {}
            for key in ("blackhole", "multi_output", "llm", "ffmpeg"):
                row = QHBoxLayout()
                row.setSpacing(12)
                name_label = BodyLabel("", self)
                self._i18n(name_label, f"cfg.env.svc.{key}")
                name_label.setMinimumWidth(150)
                name_label.setAlignment(Qt.AlignmentFlag.AlignTop)
                row.addWidget(name_label, alignment=Qt.AlignmentFlag.AlignTop)
                col = QVBoxLayout()
                col.setSpacing(2)
                state_label = BodyLabel("", self)
                state_label.setWordWrap(True)
                hint_label = _muted(CaptionLabel("", self))
                hint_label.setWordWrap(True)
                hint_label.setTextInteractionFlags(
                    Qt.TextInteractionFlag.TextSelectableByMouse)
                col.addWidget(state_label)
                col.addWidget(hint_label)
                row.addLayout(col, stretch=1)
                link = _guide_link("cfg.env.guide_link", key, self)
                self._lang_callbacks.append(link._paint)
                row.addWidget(link, alignment=Qt.AlignmentFlag.AlignVCenter)
                btn = PushButton("", self)
                btn.setVisible(False)
                row.addWidget(btn, alignment=Qt.AlignmentFlag.AlignVCenter)
                test_btn = None
                if key == "llm":
                    test_btn = PushButton("", self)
                    self._i18n(test_btn, "cfg.env.btn.test")
                    test_btn.setVisible(False)
                    row.addWidget(test_btn, alignment=Qt.AlignmentFlag.AlignVCenter)
                card.add(row)
                self._env_rows[key] = {"state": state_label, "hint": hint_label,
                                       "btn": btn, "test": test_btn,
                                       "name": name_label}
            env_foot = QHBoxLayout()
            full = _guide_link("cfg.env.full_guide", "install", self)
            self._lang_callbacks.append(full._paint)
            env_foot.addWidget(full)
            env_foot.addSpacing(12)
            self.env_extra_hint = _muted(CaptionLabel("", self))
            self.env_extra_hint.setWordWrap(True)
            env_foot.addWidget(self.env_extra_hint, stretch=1)
            self.env_brew_btn = PushButton("", self)
            self._i18n(self.env_brew_btn, "cfg.env.btn.brew")
            self.env_brew_btn.setVisible(False)
            env_foot.addWidget(self.env_brew_btn)
            self.env_recheck_btn = PushButton(FluentIcon.SYNC, "", self)
            self._i18n(self.env_recheck_btn, "cfg.env.btn.recheck")
            env_foot.addWidget(self.env_recheck_btn)
            card.add(env_foot)

            # ── Common settings (one card per group of _SETTINGS_SPEC) ──
            self._build_settings()

            # ── Calendar linkage ──
            # The toggle IS the preflight: flipping it on runs the check and
            # only commits if the connectors answer, so a broken setup shows
            # up while the user is deliberately enabling the feature rather
            # than one minute before a meeting starts.
            card = self._section("cfg.title.calendar", "cfg.desc.calendar")
            cal_toggle_row = QHBoxLayout()
            _t_cal_enable = BodyLabel("", self)
            self._i18n(_t_cal_enable, "cfg.cal.enable")
            cal_toggle_row.addWidget(_t_cal_enable)
            cal_toggle_row.addStretch(1)
            self.cal_recheck_btn = PushButton("", self)
            self._i18n(self.cal_recheck_btn, "cfg.cal.btn.recheck")
            cal_toggle_row.addWidget(self.cal_recheck_btn)
            self.cal_switch = SwitchButton(self)
            self._localize_switch(self.cal_switch)
            cal_toggle_row.addWidget(self.cal_switch)
            card.add(cal_toggle_row)
            # One row per service. Calendar and Notion are deliberately NOT
            # a single gate: no calendar means no event list at all, while
            # no Notion only costs the background-context extra.
            self._cal_state_labels: dict = {}
            for key in ("calendar", "notion"):
                row = QHBoxLayout()
                name_label = BodyLabel("", self)
                self._i18n(name_label, f"cfg.cal.svc.{key}")
                name_label.setMinimumWidth(150)
                row.addWidget(name_label)
                state_label = BodyLabel("", self)
                state_label.setWordWrap(True)
                row.addWidget(state_label, stretch=1)
                self._cal_state_labels[key] = state_label
                card.add(row)
            cal_hint_row = QHBoxLayout()
            self.cal_hint = _muted(CaptionLabel("", self))
            self.cal_hint.setWordWrap(True)
            cal_hint_row.addWidget(self.cal_hint, stretch=1)
            self.cal_open_btn = PushButton("", self)
            self._i18n(self.cal_open_btn, "cfg.cal.btn.open")
            self.cal_open_btn.setVisible(False)
            cal_hint_row.addWidget(self.cal_open_btn)
            card.add(cal_hint_row)

            # ── Concurrency ──
            card = self._section("cfg.title.concurrency", "cfg.desc.concurrency")
            concurrency_row = QHBoxLayout()
            _t_workers_label = BodyLabel("", self)
            self._i18n(_t_workers_label, "cfg.label.workers")
            concurrency_row.addWidget(_t_workers_label)
            concurrency_row.addStretch(1)
            self.concurrency_spin = SpinBox(self)
            self.concurrency_spin.setRange(0, 64)
            self.concurrency_spin.setMinimumWidth(120)
            concurrency_row.addWidget(self.concurrency_spin)
            self.concurrency_apply = PrimaryPushButton("", self)
            self._i18n(self.concurrency_apply, "cfg.btn.apply")
            concurrency_row.addWidget(self.concurrency_apply)
            card.add(concurrency_row)

            # ── Advanced: raw config.jsonc, collapsed by default ──
            card = self._section("cfg.title.editor")
            adv_head = QHBoxLayout()
            _t_editor_desc = _muted(CaptionLabel("", self))
            _t_editor_desc.setWordWrap(True)
            self._i18n(_t_editor_desc, "cfg.desc.editor")
            adv_head.addWidget(_t_editor_desc, stretch=1)
            self.adv_toggle = PushButton("", self)
            adv_head.addWidget(self.adv_toggle)
            card.add(adv_head)
            self.adv_box = QWidget(self)
            adv = QVBoxLayout(self.adv_box)
            adv.setContentsMargins(0, 0, 0, 0)
            adv.setSpacing(10)
            card.add(self.adv_box, divider=False)
            self.adv_box.setVisible(False)
            self._adv_label = lambda: self.adv_toggle.setText(
                _t("cfg.adv.hide" if self.adv_box.isVisible() else "cfg.adv.show"))
            self._lang_callbacks.append(self._adv_label)
            self._adv_label()
            self.editor = QPlainTextEdit(self)
            mono = QFont("Menlo")
            if not mono.exactMatch():
                mono = QFont("Monaco")
            if not mono.exactMatch():
                mono = QFont("Consolas")
            if not mono.exactMatch():
                mono = QFont()
            mono.setPointSize(12)
            self.editor.setFont(mono)
            self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            self.editor.setMinimumHeight(360)
            self.editor.setStyleSheet(
                "QPlainTextEdit {"
                f"  background-color: {_SURFACE_ALT};"
                f"  border: 1px solid {_HAIRLINE};"
                "  border-radius: 8px;"
                "  padding: 10px;"
                "  selection-background-color: #cfe1ff;"
                "}"
            )
            # JSONC syntax highlighting (light theme):
            #   keys  → blue   strings → green   numbers → red
            #   keywords (true/false/null) → purple   comments → grey-italic
            self._highlighter = _JSONCHighlighter(self.editor.document())
            adv.addWidget(self.editor, stretch=1)
            # Reload re-fills the editor from disk (discarding in-flight
            # edits). Save validates the text (JSONC strip → json.loads)
            # before writing it back; an invalid edit shows an InfoBar.error
            # and does NOT touch the file on disk.
            edit_row = QHBoxLayout()
            self.reload_btn = PushButton(FluentIcon.SYNC, "", self)
            self.save_btn = PrimaryPushButton(FluentIcon.SAVE, "", self)
            self._i18n(self.reload_btn, "cfg.btn.reload")
            self._i18n(self.save_btn, "cfg.btn.save")
            edit_row.addStretch(1)
            edit_row.addWidget(self.reload_btn)
            edit_row.addWidget(self.save_btn)
            adv.addLayout(edit_row)
            root.addStretch(1)

        def _section(self, title_key: str, desc_key: "str | None" = None) -> "_GroupCard":
            """Gray group header (+ optional one-line explanation) followed by
            a fresh white card; returns the card for rows to be added to."""
            root = self._page
            if root.count():
                root.addSpacing(22)
            head = _section_label(StrongBodyLabel("", self))
            self._i18n(head, title_key)
            root.addWidget(head)
            if desc_key:
                desc = _muted(CaptionLabel("", self))
                desc.setWordWrap(True)
                self._i18n(desc, desc_key)
                root.addSpacing(2)
                root.addWidget(desc)
            root.addSpacing(8)
            card = _GroupCard(self)
            root.addWidget(card)
            return card

        def _localize_switch(self, sw) -> None:
            cb = lambda: (sw.setOnText(_t("cfg.set.on")), sw.setOffText(_t("cfg.set.off")))
            self._lang_callbacks.append(cb)
            cb()

        def _wire(self):
            self.concurrency_apply.clicked.connect(self._on_apply_concurrency)
            self.reload_btn.clicked.connect(self._load_into_widgets)
            self.save_btn.clicked.connect(self._on_save_editor)
            self.cal_switch.checkedChanged.connect(self._on_cal_toggled)
            self.cal_recheck_btn.clicked.connect(
                lambda: self._cal_check(force=True))
            self.cal_open_btn.clicked.connect(self._on_cal_open_connectors)
            self.cal_checked.connect(self._on_cal_checked)
            self.env_recheck_btn.clicked.connect(self.env_refresh)
            self.adv_toggle.clicked.connect(self._on_adv_toggle)
            self.set_hotwords_btn.clicked.connect(self._on_edit_hotwords)
            self.set_data_btn.clicked.connect(lambda: _open_path(CONFIG_DIR))
            self.set_rec_btn.clicked.connect(self._on_open_recordings)
            self.env_brew_btn.clicked.connect(
                lambda: self._env_open_url("https://brew.sh"))
            for key, w in self._env_rows.items():
                w["btn"].clicked.connect(
                    lambda _c=False, k=key: self._env_action(k))
            self._env_rows["llm"]["test"].clicked.connect(self._env_run_test)
            self.env_tested.connect(self._on_env_tested)

        # ── Common settings form ──────────────────────────────────────────

        def _build_settings(self):
            # (kind, path, label id, values, widget) — `values` is a list
            # because a value the form does not offer (e.g. "openai" set in
            # the editor) is appended on load rather than lost.
            self._set_controls: list = []
            for sec, rows in _SETTINGS_SPEC:
                card = self._section(
                    f"cfg.set.sec.{sec}",
                    "cfg.set.sec.captions.desc" if sec == "captions" else None)
                if sec == "captions":
                    # What the caption engine will ACTUALLY run with: the
                    # language and translation target are chosen in the
                    # caption panel, so without this row the engine dropdown
                    # below reads as if it were always in use.
                    now_col = QVBoxLayout()
                    now_col.setSpacing(2)
                    now_name = BodyLabel("", self)
                    self._i18n(now_name, "cfg.set.capnow")
                    self._cap_now = BodyLabel("", self)
                    self._cap_now.setWordWrap(True)
                    now_hint = _muted(CaptionLabel("", self))
                    now_hint.setWordWrap(True)
                    self._i18n(now_hint, "cfg.set.capnow.hint")
                    now_col.addWidget(now_name)
                    now_col.addWidget(self._cap_now)
                    now_col.addWidget(now_hint)
                    card.add(now_col)
                for kind, path, lid, choices in rows:
                    row = QHBoxLayout()
                    row.setSpacing(16)
                    col = QVBoxLayout()
                    col.setSpacing(2)
                    name = BodyLabel("", self)
                    self._i18n(name, f"cfg.set.{lid}")
                    hint = _muted(CaptionLabel("", self))
                    hint.setWordWrap(True)
                    if lid == "mt":
                        # Painted by _settings_describe: it follows the
                        # selected engine.
                        self._mt_hint = hint
                    else:
                        self._i18n(hint, f"cfg.set.{lid}.desc")
                    col.addWidget(name)
                    col.addWidget(hint)
                    row.addLayout(col, stretch=1)
                    if kind in ("combo", "fallback"):
                        values = list(choices)
                        w = ComboBox(self)
                        w.setMinimumWidth(300)
                        for v in values:
                            w.addItem(self._opt_label(lid, v))
                        w.currentIndexChanged.connect(
                            lambda i, k=kind, pth=path, vals=values:
                            self._on_setting(k, pth, vals[i] if 0 <= i < len(vals) else None))
                    else:
                        values = []
                        w = SwitchButton(self)
                        self._localize_switch(w)
                        w.checkedChanged.connect(
                            lambda on, k=kind, pth=path: self._on_setting(k, pth, on))
                    row.addWidget(w, alignment=Qt.AlignmentFlag.AlignVCenter)
                    card.add(row)
                    self._set_controls.append((kind, path, lid, values, w))
                if sec == "hotwords":
                    hw_row = QHBoxLayout()
                    hw_note = _muted(CaptionLabel("", self))
                    self._i18n(hw_note, "cfg.set.hotwords_note")
                    hw_row.addWidget(hw_note, stretch=1)
                    self.set_hotwords_btn = PushButton(FluentIcon.EDIT, "", self)
                    self._i18n(self.set_hotwords_btn, "cfg.set.btn.hotwords")
                    hw_row.addWidget(self.set_hotwords_btn)
                    card.add(hw_row)
            card = self._section("cfg.set.sec.files")
            files_desc = _muted(CaptionLabel("", self))
            files_desc.setWordWrap(True)
            files_desc.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            # Spelled out per file: run as a script, config and hotwords sit
            # next to meetingscribe.py while goals and recordings do not.
            paint_files = lambda: files_desc.setText(_t(
                "cfg.set.files.desc", config=str(CONFIG_FILE),
                hotword=str(HOTWORD_FILE), goals=str(GOALS_FILE),
                recordings=str(RECORDINGS_DIR)))
            self._lang_callbacks.append(paint_files)
            paint_files()
            card.add(files_desc)
            f_row = QHBoxLayout()
            self.set_data_btn = PushButton(FluentIcon.FOLDER, "", self)
            self._i18n(self.set_data_btn, "cfg.set.btn.data_dir")
            self.set_rec_btn = PushButton(FluentIcon.FOLDER, "", self)
            self._i18n(self.set_rec_btn, "cfg.set.btn.recordings")
            f_row.addWidget(self.set_data_btn)
            f_row.addWidget(self.set_rec_btn)
            f_row.addStretch(1)
            card.add(f_row)
            # Option labels follow the 中文 / EN toggle too.
            self._lang_callbacks.append(self._settings_relabel)
            self._lang_callbacks.append(self._settings_describe)

        def _settings_describe(self):
            """Texts that depend on the current config, not just the language:
            the selected engine's trade-offs and the "current captions" line."""
            lc = _deep_merge(DEFAULT_CONFIG["live_captions"], cfg.get("live_captions") or {})
            engine = (lc.get("mt_provider") or "default").strip().lower()
            engine = {"default": "marian", "opus": "marian", "opus-mt": "marian",
                      "hy-mt": "hymt"}.get(engine, engine)
            about = _t(f"cfg.set.mt.about.{engine}")
            if about.startswith("cfg.set."):
                about = ""
            if getattr(self, "_mt_hint", None) is not None:
                sep = "" if _LANG["current"] == "zh" else " "   # no space between CJK sentences
                self._mt_hint.setText(sep.join(x for x in (_t("cfg.set.mt.desc"), about) if x))
            if getattr(self, "_cap_now", None) is not None:
                lang = _caption_language(lc)
                if _caption_mt_active(lc):
                    target = _caption_translate_to(lc)
                    mt = _t("cfg.set.capnow.mt.on",
                            target=_t(f"cfg.set.capnow.lang.{target}"),
                            engine=self._opt_label("mt", engine))
                else:
                    mt = _t("cfg.set.capnow.mt.off")
                self._cap_now.setText(_t(
                    "cfg.set.capnow.text", lang=_t(f"cfg.set.capnow.lang.{lang}"),
                    asr=_t(f"cfg.set.capnow.asr.{lang}"), mt=mt))

        def showEvent(self, ev):
            # Language / translation are changed from the caption panel on
            # another page, so repaint on every visit.
            self._settings_describe()
            super().showEvent(ev)

        def _opt_label(self, lid: str, value: str) -> str:
            group = "mt" if lid == "mt" else "p"
            key = f"cfg.set.opt.{group}.{value or 'none'}"
            text = _t(key)
            return value if text == key else text

        def _settings_relabel(self):
            for kind, _path, lid, values, w in self._set_controls:
                if kind in ("combo", "fallback"):
                    for i, v in enumerate(values):
                        w.setItemText(i, self._opt_label(lid, v))

        def _settings_load(self):
            """Paint the controls from the running config, without firing
            their change handlers."""
            for kind, path, lid, values, w in self._set_controls:
                cur: object = cfg
                for k in path:
                    cur = cur.get(k) if isinstance(cur, dict) else None
                w.blockSignals(True)
                try:
                    if kind in ("combo", "fallback"):
                        if kind == "fallback":
                            cur = cur[0] if isinstance(cur, list) and cur else ""
                        if lid != "mt":
                            cur = _LLM_PROVIDER_ALIASES.get(cur, cur)
                        cur = "" if cur is None else str(cur)
                        if cur not in values:
                            values.append(cur)
                            w.addItem(self._opt_label(lid, cur))
                        w.setCurrentIndex(values.index(cur))
                    elif kind == "spk":
                        w.setChecked(bool(str(cur or "").strip()))
                    else:
                        w.setChecked(bool(cur))
                finally:
                    w.blockSignals(False)

        def _on_setting(self, kind: str, path: tuple, value):
            if value is None:
                return
            if kind == "fallback":
                value = [value] if value else []
            elif kind == "spk":
                value = "cam++" if value else ""
            elif kind == "switch":
                value = bool(value)
            try:
                update_config_values(cfg, {path: value})
            except Exception as e:
                _log("ERR", f"settings save {'.'.join(path)}: {type(e).__name__}: {e}")
                InfoBar.error(title=_t("cfg.info.save_failed_title"), content=str(e),
                              isClosable=True, position=InfoBarPosition.TOP,
                              duration=6000, parent=self.window())
                self._settings_load()
                return
            self._reload_editor()
            self._settings_describe()
            if path[0] in ("polish_provider", "meeting_notes_provider", "llm_fallback"):
                self.env_refresh()
            InfoBar.success(title=_t("cfg.set.saved"), content="",
                            isClosable=False, position=InfoBarPosition.TOP,
                            duration=1500, parent=self.window())

        def _reload_editor(self):
            """Show the file as it now is — unless the user has unsaved edits
            in the editor, which a reload would silently throw away."""
            if self.editor.toPlainText() != getattr(self, "_editor_loaded", None):
                return
            try:
                text = CONFIG_FILE.read_text(encoding="utf-8")
            except Exception as e:
                _log("ERR", f"settings reload editor: {type(e).__name__}: {e}")
                return
            self.editor.setPlainText(text)
            self._editor_loaded = text

        def _on_adv_toggle(self):
            self.adv_box.setVisible(not self.adv_box.isVisible())
            self._adv_label()

        def _on_edit_hotwords(self):
            try:
                if not HOTWORD_FILE.exists():
                    _save_hotword_file("")
                if sys.platform == "darwin":
                    # .jsonc has no default app; -t opens it in TextEdit.
                    subprocess.run(["open", "-t", str(HOTWORD_FILE)])
                else:
                    _open_path(HOTWORD_FILE)
            except Exception as e:
                _log("ERR", f"edit hotwords: {type(e).__name__}: {e}")
                InfoBar.error(title=_t("cfg.set.btn.hotwords"), content=str(e),
                              isClosable=True, position=InfoBarPosition.TOP,
                              duration=6000, parent=self.window())

        def _on_open_recordings(self):
            RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
            _open_path(RECORDINGS_DIR)

        # ── Environment (external dependencies) ───────────────────────────

        def env_refresh(self) -> "list[EnvItem]":
            """Re-run the check and repaint. Cheap enough for the Qt thread
            (PATH lookups + a cached device resolve). Returns the items so
            the startup notice can reuse them."""
            try:
                self._env_items = _environment_check(cfg)
            except Exception as e:
                _log("ERR", f"env check: {type(e).__name__}: {e}")
                self._env_items = []
            self._env_test = None
            self._env_render()
            return self._env_items

        def _env_llm_cmd(self, item: "EnvItem") -> "tuple[str, str]":
            # Install the CLI the config actually uses first: if both are
            # missing, the first in the provider chain.
            cmd = item.missing_cmds[0] if item.missing_cmds else "claude"
            for n in _llm_check_chain(cfg):
                pcfg = _llm_provider_config(n, cfg) or {}
                c = {"claude-cli": "claude", "codex-cli": "codex"}.get(
                    pcfg.get("type", ""))
                if c in item.missing_cmds:
                    cmd = c
                    break
            return _ENV_INSTALL_CMDS[cmd], _ENV_LOGIN_CMDS[cmd]

        def _env_render(self):
            import shutil
            items = {i.key: i for i in self._env_items}
            need_brew = need_npm = False
            for key, w in self._env_rows.items():
                item = items.get(key)
                visible = item is not None
                for part in ("state", "hint", "btn", "name"):
                    w[part].setVisible(visible)
                if w["test"] is not None:
                    w["test"].setVisible(False)
                if item is None:
                    continue
                tone = ("ok" if item.ok else
                        "warn" if item.state == "no_physical" else
                        "idle" if not item.required else "bad")
                w["state"].setText(_status_html(
                    _t(f"cfg.env.state.{key}.{item.state}", detail=item.detail), tone))
                hint, btn_key = "", None
                if key == "blackhole" and not item.ok:
                    hint = _t("cfg.env.hint.blackhole", cmd=_ENV_INSTALL_CMDS["blackhole"])
                    btn_key, need_brew = "cfg.env.btn.copy", True
                elif key == "multi_output" and not item.ok:
                    hint = (_t("cfg.env.hint.multi_output.no_physical", detail=item.detail)
                            if item.state == "no_physical"
                            else _t("cfg.env.hint.multi_output"))
                    btn_key = "cfg.env.btn.open_midi"
                elif key == "llm":
                    if item.ok:
                        w["test"].setVisible(True)
                        if self._env_test is not None:
                            st, detail = self._env_test
                            w["state"].setText(_status_html(
                                _t(f"cfg.env.state.{st}", detail=detail),
                                {"test_ok": "ok", "test_fail": "bad"}.get(st, "idle")))
                    else:
                        cmd, login = self._env_llm_cmd(item)
                        hint = _t("cfg.env.hint.llm", cmd=cmd, login=login)
                        btn_key, need_npm = "cfg.env.btn.copy", True
                elif key == "ffmpeg" and not item.ok:
                    hint = _t("cfg.env.hint.ffmpeg", cmd=_ENV_INSTALL_CMDS["ffmpeg"])
                    btn_key, need_brew = "cfg.env.btn.copy", True
                w["hint"].setText(hint)
                w["hint"].setVisible(bool(hint))
                w["btn"].setVisible(btn_key is not None)
                if btn_key:
                    w["btn"].setText(_t(btn_key))
            extra = []
            show_brew = need_brew and shutil.which("brew") is None
            if show_brew:
                extra.append(_t("cfg.env.hint.no_brew"))
            if need_npm and shutil.which("npm") is None:
                extra.append(_t("cfg.env.hint.no_npm"))
            self.env_extra_hint.setText("\n".join(extra))
            self.env_brew_btn.setVisible(show_brew)

        def _env_action(self, key: str):
            item = next((i for i in self._env_items if i.key == key), None)
            if item is None:
                return
            if key == "multi_output":
                try:
                    subprocess.Popen(["open", "-a", "Audio MIDI Setup"])
                except Exception as e:
                    _log("ERR", f"open Audio MIDI Setup: {type(e).__name__}: {e}")
                return
            if key == "llm":
                cmd = self._env_llm_cmd(item)[0]
            else:
                cmd = _ENV_INSTALL_CMDS.get(key, "")
            if not cmd:
                return
            QGuiApplication.clipboard().setText(cmd)
            InfoBar.success(title=cmd, content=_t("cfg.env.copied"),
                            parent=self.window(), position=InfoBarPosition.TOP,
                            duration=4000)

        def _env_open_url(self, url: str):
            import webbrowser
            try:
                webbrowser.open(url)
            except Exception as e:
                _log("ERR", f"open {url}: {type(e).__name__}: {e}")

        def _env_run_test(self):
            self._env_test = ("testing", "")
            self._env_rows["llm"]["test"].setEnabled(False)
            self._env_render()

            def _work():
                try:
                    ok, msg = _llm_probe(cfg)
                except Exception as e:              # pragma: no cover
                    ok, msg = False, f"{type(e).__name__}: {e}"
                self.env_tested.emit(ok, msg)

            threading.Thread(target=_work, name="env-llm-test",
                             daemon=True).start()

        def _on_env_tested(self, ok: bool, msg: str):
            self._env_rows["llm"]["test"].setEnabled(True)
            self._env_test = ("test_ok" if ok else "test_fail", msg)
            self._env_render()

        # ── Calendar connection health ────────────────────────────────────

        def _cal_render_status(self, st: "CalendarStatus | None",
                               checking: bool = False):
            for key, label in self._cal_state_labels.items():
                if checking:
                    label.setText(_status_html(_t("cfg.cal.state.checking"), "idle"))
                    continue
                if st is None:
                    label.setText(_status_html(_t("cfg.cal.state.unknown"), "idle"))
                    continue
                state = st.services.get(key, _MCP_STATUS_MISSING)
                text = _t(f"cfg.cal.state.{state}")
                # Notion is optional — say so on the row itself so a warning
                # triangle there doesn't read as "the feature is broken".
                if key == "notion" and state != _MCP_STATUS_CONNECTED:
                    text += " " + _t("cfg.cal.optional_note")
                tone = ("ok" if state == _MCP_STATUS_CONNECTED else
                        "idle" if key == "notion" else "warn")
                label.setText(_status_html(text, tone))
            if checking:
                self.cal_hint.setText(_t("cfg.cal.checking"))
                self.cal_open_btn.setVisible(False)
                return
            if st is None:
                self.cal_hint.setText("")
                self.cal_open_btn.setVisible(False)
                return
            reason = st.reason_key()
            self.cal_hint.setText(_t(reason) if reason else _t("cfg.cal.ok"))
            # Only offer the connectors page for the states it actually fixes.
            self.cal_open_btn.setVisible(
                reason in ("cal.err.connector_missing", "cal.err.needs_auth"))

        def _cal_check(self, force: bool = False, then=None):
            """Run the preflight off the Qt thread and paint the verdict."""
            self._cal_render_status(None, checking=True)
            self.cal_recheck_btn.setEnabled(False)
            self.cal_switch.setEnabled(False)
            # Only one check can be in flight (both controls are disabled
            # above), so a single pending continuation is enough.
            self._cal_then = then

            def _work():
                try:
                    st = _calendar_preflight(force=force)
                except Exception as e:                # pragma: no cover
                    _log("ERR", f"cal preflight: {type(e).__name__}: {e}")
                    st = CalendarStatus(cli="error", detail=str(e))
                self.cal_checked.emit(st)

            threading.Thread(target=_work, name="cal-preflight",
                             daemon=True).start()

        def _on_cal_checked(self, st):
            self.cal_recheck_btn.setEnabled(True)
            self.cal_switch.setEnabled(True)
            self._cal_last_status = st
            self._cal_render_status(st)
            then, self._cal_then = self._cal_then, None
            if then is not None:
                then(st)
            # The recording view's chip keeps whatever its last fetch said.
            # Without this, a 重新检测 that turns the card green left the chip
            # on 「日程未连接」 from a failure at launch, until a restart.
            rec = getattr(self.window(), "recording_view", None)
            if rec is not None and hasattr(rec, "_on_calendar_status"):
                rec._on_calendar_status(st)

        def _on_cal_toggled(self, checked: bool):
            if not checked:
                self._cal_persist(False)
                self._cal_render_status(self._cal_last_status)
                return
            # Turning it ON normally checks Claude MCP. A configured fallback
            # is also a valid route, so a temporary Claude outage must not
            # prevent enabling the feature.
            def _after(st):
                has_fallback = any(
                    p != "claude-mcp" for p in _calendar_provider_chain(cfg))
                if st.usable or has_fallback:
                    self._cal_persist(True)
                    return
                self.cal_switch.blockSignals(True)
                self.cal_switch.setChecked(False)
                self.cal_switch.blockSignals(False)
                self._cal_persist(False)
                InfoBar.warning(
                    title=_t("cfg.title.calendar"), content=_t(st.reason_key()),
                    parent=self.window(), position=InfoBarPosition.TOP,
                    duration=8000,
                )
            self._cal_check(force=True, then=_after)

        def _cal_persist(self, enabled: bool):
            cfg.setdefault("calendar", {})["enabled"] = bool(enabled)
            try:
                save_config(cfg)
            except Exception as e:
                _log("ERR", f"Qt cal persist: {type(e).__name__}: {e}")
            _log("CAL", f"calendar.enabled = {enabled}")
            win = self.window()
            rec = getattr(win, "recording_view", None)
            if rec is not None and hasattr(rec, "_apply_calendar_enabled"):
                rec._apply_calendar_enabled(enabled)

        def _on_cal_open_connectors(self):
            import webbrowser
            try:
                webbrowser.open("https://claude.ai/settings/connectors")
            except Exception as e:
                _log("ERR", f"Qt cal open connectors: {type(e).__name__}: {e}")

        def _load_into_widgets(self):
            """Refresh both widgets from disk. Called at construct time and
            via the 「重新加载」 button so an external edit (or a recent
            ``--set`` from the CLI) is picked up without restarting."""
            current = cfg.get("polish_max_workers", 0) or 0
            try:
                self.concurrency_spin.setValue(int(current))
            except (TypeError, ValueError):
                self.concurrency_spin.setValue(0)
            # Reflect the stored preference without re-running the preflight —
            # `checkedChanged` would otherwise treat a plain reload as the
            # user deliberately enabling the feature.
            cal_enabled = bool((cfg.get("calendar") or {}).get("enabled", False))
            self.cal_switch.blockSignals(True)
            self.cal_switch.setChecked(cal_enabled)
            self.cal_switch.blockSignals(False)
            self._cal_render_status(self._cal_last_status)
            self._settings_load()
            self._settings_describe()
            if CONFIG_FILE.exists():
                try:
                    self.editor.setPlainText(CONFIG_FILE.read_text(encoding="utf-8"))
                except Exception as e:
                    self.editor.setPlainText(
                        f"// 无法读取 config.jsonc: {type(e).__name__}: {e}\n")
            else:
                self.editor.setPlainText("{\n}\n")
            self._editor_loaded = self.editor.toPlainText()

        def _on_apply_concurrency(self):
            """Apply the SpinBox value to the two concurrency keys and
            persist via ``save_config`` (JSONC-aware in-place writer that
            preserves comments). Editor edits are saved by the separate
            「保存配置文件」 button below the editor."""
            n = int(self.concurrency_spin.value())
            cfg["polish_max_workers"] = n
            cfg.setdefault("stt", {}).setdefault("funasr", {})["workers"] = n
            try:
                save_config(cfg)
            except Exception as e:
                _log("ERR", f"Qt apply concurrency: {type(e).__name__}: {e}")
                InfoBar.error(
                    title=_t("cfg.info.save_failed_title"),
                    content=f"{type(e).__name__}: {e}",
                    isClosable=True, position=InfoBarPosition.TOP,
                    duration=4000, parent=self,
                )
                return
            self._load_into_widgets()
            InfoBar.success(
                title=_t("cfg.info.applied_title"),
                content=_t("cfg.info.applied_body", n=n),
                isClosable=True, position=InfoBarPosition.TOP,
                duration=4000, parent=self,
            )

        def _on_save_editor(self):
            """Validate the editor text as JSONC and persist it verbatim to
            disk (preserving every // comment exactly as typed). Reload the
            in-memory cfg so the running process sees the change."""
            text = self.editor.toPlainText()
            try:
                json.loads(_strip_jsonc_comments(text))
            except (json.JSONDecodeError, ValueError) as e:
                InfoBar.error(
                    title=_t("cfg.info.json_error_title"),
                    content=str(e),
                    isClosable=True, position=InfoBarPosition.TOP,
                    duration=6000, parent=self,
                )
                return
            try:
                CONFIG_FILE.write_text(text, encoding="utf-8")
            except Exception as e:
                InfoBar.error(
                    title=_t("cfg.info.write_failed_title"),
                    content=f"{type(e).__name__}: {e}",
                    isClosable=True, position=InfoBarPosition.TOP,
                    duration=4000, parent=self,
                )
                return
            try:
                reloaded = load_config()
                cfg.clear()
                cfg.update(reloaded)
            except Exception as e:
                _log("ERR", f"Qt editor reload cfg: {type(e).__name__}: {e}")
            self._load_into_widgets()
            InfoBar.success(
                title=_t("cfg.info.saved_title"),
                content=_t("cfg.info.saved_body"),
                isClosable=True, position=InfoBarPosition.TOP,
                duration=4000, parent=self,
            )


    # ── Main window (QMainWindow + NavigationInterface) ──────────────────
    #
    # Replaces the earlier FluentWindow base class so that:
    #   * macOS provides native traffic lights on the LEFT with the
    #     standard ×/−/+ hover icons (no custom code needed).
    #   * The Fluent-styled left navigation panel is still shown, but as
    #     an embedded NavigationInterface widget rather than as part of
    #     the window frame itself.
    #   * Windows / Linux keep their respective native chrome.

    class MainWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("MeetingScribe")
            self.resize(1280, 800)
            self.setMinimumSize(1000, 640)

            self.nav = NavigationInterface(
                self, showMenuButton=False, showReturnButton=False)
            # Sidebar width: tuned so the longest English label
            # ("Recording" / "Settings") fits without truncation on macOS,
            # while leaving the recording / history / config panes plenty
            # of room to breathe. (Previously 96 px — too narrow for English.)
            self.nav.setFixedWidth(154)
            try:
                self.nav.setExpandWidth(154)
            except (AttributeError, TypeError):
                # Older qfluentwidgets versions don't expose setExpandWidth;
                # setFixedWidth alone is sufficient there.
                pass
            self.stack = QStackedWidget(self)

            # Track nav items by route key so apply_language() can re-set
            # their text. Each value is whatever NavigationInterface.addItem
            # returned — a NavigationTreeWidget exposing setText().
            self._nav_items: dict[str, object] = {}

            self.recording_view = RecordingInterface()
            self.history_view = HistoryInterface()
            self.config_view = ConfigInterface()

            self._register_view(self.recording_view, FluentIcon.MICROPHONE,
                                "nav.recording")
            self._register_view(self.history_view, FluentIcon.HISTORY,
                                "nav.history")
            self._register_view(self.config_view, FluentIcon.SETTING,
                                "nav.config")
            # 中文/EN toggle lives at the BOTTOM of the left nav (under 配置).
            # It's an action, not a view — hence selectable=False. Registered
            # in _nav_items so apply-language relabels it like the others.
            self._nav_items["topbar.lang_zh"] = self.nav.addItem(
                routeKey="langToggle",
                icon=FluentIcon.LANGUAGE,
                text=_t("topbar.lang_zh"),
                onClick=lambda _checked=False: self._toggle_language(),
                selectable=False,
                position=NavigationItemPosition.BOTTOM,
            )
            # Start on recording view.
            self.stack.setCurrentWidget(self.recording_view)
            self.nav.setCurrentItem(self.recording_view.objectName())
            self.stack.currentChanged.connect(self._on_view_changed)

            right_col = QWidget(self)
            rc = QVBoxLayout(right_col)
            rc.setContentsMargins(0, 0, 0, 0)
            rc.setSpacing(0)
            rc.addWidget(self.stack, stretch=1)

            # Thin light-gray vertical rule between the nav rail and the
            # right column — separates the navigation surface from the
            # active view's surface so they read as two distinct panels.
            nav_separator = QFrame(self)
            nav_separator.setObjectName("navSeparator")
            nav_separator.setFrameShape(QFrame.Shape.VLine)
            nav_separator.setFrameShadow(QFrame.Shadow.Plain)
            nav_separator.setFixedWidth(1)
            nav_separator.setStyleSheet(
                "#navSeparator { background-color: #e0e2e5; border: none; }"
            )

            central = QWidget(self)
            central.setObjectName("appCentral")
            central.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            central.setStyleSheet(f"#appCentral {{ background-color: {_WINDOW_BG}; }}")
            h = QHBoxLayout(central)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(0)
            h.addWidget(self.nav)
            h.addWidget(nav_separator)
            h.addWidget(right_col, stretch=1)
            self.setCentralWidget(central)
            # After the window is up, so the notice has somewhere to land.
            QTimer.singleShot(800, self._startup_env_check)
            # Help menu — on macOS this lands in the system menu bar (and
            # gets the native Help search field for free).
            self._help_menu = self.menuBar().addMenu(_t("menu.help"))
            self._help_guide = self._help_menu.addAction(_t("menu.help.guide"))
            self._help_guide.triggered.connect(lambda: _open_guide("install", self))
            self._help_faq = self._help_menu.addAction(_t("menu.help.faq"))
            self._help_faq.triggered.connect(lambda: _open_guide("faq", self))

        def _startup_env_check(self):
            """Every launch, but only speaks when a REQUIRED dependency is
            missing — a fully set-up machine never sees it."""
            items = self.config_view.env_refresh()
            missing = [i for i in items if i.required and not i.ok]
            if not missing:
                return
            names = "、".join(_t(f"cfg.env.svc.{i.key}") for i in missing) \
                if _LANG["current"] == "zh" else \
                ", ".join(_t(f"cfg.env.svc.{i.key}") for i in missing)
            bar = InfoBar.warning(
                title=_t("env.startup.title"),
                content=_t("env.startup.msg", items=names),
                isClosable=True, position=InfoBarPosition.TOP,
                duration=-1, parent=self.stack.currentWidget())
            go = PushButton(_t("env.startup.btn"), bar)
            go.clicked.connect(self.switch_to_config)
            go.clicked.connect(bar.close)
            bar.addWidget(go)
            guide = PushButton(_t("menu.help.guide"), bar)
            guide.clicked.connect(lambda: _open_guide("install", self))
            bar.addWidget(guide)

        def switch_to_config(self):
            """Jump to the config view — used by the calendar chip when the
            connectors aren't usable, so a dead chip leads straight to the
            card that says what to fix instead of opening an empty picker."""
            self.stack.setCurrentWidget(self.config_view)
            self.nav.setCurrentItem(self.config_view.objectName())

        def _register_view(self, widget: QWidget, icon, text_key: str):
            """`text_key` is a `_LABELS` key (e.g. ``nav.recording``) so the
            label flips on language switch via `apply_language()`."""
            key = widget.objectName() or text_key
            widget.setObjectName(key)
            self.stack.addWidget(widget)
            item = self.nav.addItem(
                routeKey=key,
                icon=icon,
                text=_t(text_key),
                onClick=lambda _checked=False, w=widget: self.stack.setCurrentWidget(w),
                position=NavigationItemPosition.TOP,
            )
            self._nav_items[text_key] = item

        def _toggle_language(self):
            """Flip between zh ↔ en on every click of the nav's bottom
            中文/EN item."""
            self._set_language("en" if _LANG["current"] == "zh" else "zh")

        def _set_language(self, lang: str):
            """Flip the process-wide language and re-render every label."""
            if lang not in ("zh", "en") or lang == _LANG["current"]:
                return
            _LANG["current"] = lang
            self._help_menu.setTitle(_t("menu.help"))
            self._help_guide.setText(_t("menu.help.guide"))
            self._help_faq.setText(_t("menu.help.faq"))
            # Update nav labels.
            for text_key, item in self._nav_items.items():
                if item is not None and hasattr(item, "setText"):
                    try:
                        item.setText(_t(text_key))
                    except Exception as e:
                        _log("ERR", f"Qt nav setText: {type(e).__name__}: {e}")
            # Notify each interface to re-render its own translatable
            # widgets. apply_language is best-effort: a view without one
            # just keeps its current labels.
            for view in (self.recording_view, self.history_view,
                         self.config_view):
                fn = getattr(view, "apply_language", None)
                if fn is None:
                    continue
                try:
                    fn()
                except Exception as e:
                    _log("ERR", f"Qt apply_language {view.objectName()}: "
                                f"{type(e).__name__}: {e}")

        def _on_view_changed(self, _idx):
            w = self.stack.currentWidget()
            if w is self.history_view:
                self.history_view.refresh()
            elif w is self.config_view:
                self.config_view._load_into_widgets()
            # The recording view has nothing to refresh on entry any more —
            # its meeting-history card moved out to the history view.
            # Keep the nav highlight in sync with programmatic stack changes.
            if w is not None:
                self.nav.setCurrentItem(w.objectName())

        def closeEvent(self, ev):
            # Best-effort cleanup so a quit during a
            # recording doesn't leave dOut/mutes in a bad state.
            try:
                rec = self.recording_view.state._recorder
                if rec is not None:
                    rec.stop()
            except Exception as e:
                _log("ERR", f"Qt closeEvent stop recorder: {type(e).__name__}: {e}")
            try:
                # A quit right after stopping must not truncate the WAV.
                self.recording_view.state.wait_for_save()
            except Exception as e:
                _log("ERR", f"Qt closeEvent wait save: {type(e).__name__}: {e}")
            try:
                _get_audio_monitor().stop()
            except Exception as e:
                _log("ERR", f"Qt closeEvent monitor.stop: {type(e).__name__}: {e}")
            try:
                _restore_all_recording_mutes()
            except Exception as e:
                _log("ERR", f"Qt closeEvent restore_mutes: {type(e).__name__}: {e}")
            try:
                _restore_output_if_needed(
                    resolve_audio_devices(query_fresh=False),
                    reason="post-recording",
                )
            except Exception as e:
                _log("ERR", f"Qt closeEvent restore output: {type(e).__name__}: {e}")
            try:
                _remove_device_listeners()
            except Exception as e:
                _log("ERR", f"Qt closeEvent remove_listeners: {type(e).__name__}: {e}")
            super().closeEvent(ev)
            # Closing the main window IS quitting — there is no tray icon or
            # background mode. Don't rely on Qt's "last window closed": any
            # other live top-level (a Fluent tooltip / flyout is its own
            # Tool window) keeps the app alive with no window, which the
            # Dock shows as "Running in Background".
            _log("PIPELINE", "main window closed; quitting app")
            QApplication.instance().quit()

    # ── Run ───────────────────────────────────────────────────────────────
    _install_device_listeners()
    _get_audio_monitor().start()

    app = QApplication.instance() or QApplication(sys.argv)
    setTheme(Theme.LIGHT)
    # System blue everywhere Fluent draws an accent (switches, sliders,
    # segmented tabs, progress), instead of Fluent's default teal.
    setThemeColor(_ACCENT)
    # The macOS UI font: SF for Latin, PingFang for CJK — the pairing native
    # apps get. Fluent widgets take their families from setFontFamilies;
    # everything else from the application font.
    _ui_fonts = [".AppleSystemUIFont", "PingFang SC", "Helvetica Neue"] \
        if sys.platform == "darwin" else ["Segoe UI", "Microsoft YaHei", "PingFang SC"]
    setFontFamilies(_ui_fonts)
    _app_font = QFont()
    _app_font.setFamilies(_ui_fonts)
    _app_font.setPointSize(13 if sys.platform == "darwin" else 10)
    app.setFont(_app_font)
    win = MainWindow()
    win.show()
    code = app.exec()
    # The window is gone, so any remaining shutdown work (atexit model
    # release, joining threads) is invisible to the user — a hang there
    # leaves a windowless process in the Dock. closeEvent already restored
    # audio devices and waited for the WAV save; the atexit LLM close waits
    # at most 10 s per backend. Past that budget, exit hard.
    _exit_watchdog = threading.Timer(_UI_EXIT_WATCHDOG_SEC,
                                     lambda: (_log("WARN", "shutdown exceeded "
                                                   f"{_UI_EXIT_WATCHDOG_SEC}s; forcing exit"),
                                              os._exit(code)))
    _exit_watchdog.daemon = True
    _exit_watchdog.start()
    sys.exit(code)


# ── 入口 ──────────────────────────────────────────────────────────────────────

def main():
    _prepare_frozen_runtime()
    parser = argparse.ArgumentParser(
        description="一行命令：录音 + 转写 + 纪要",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version",
                        version=f"MeetingScribe {__version__}")
    sub = parser.add_subparsers(dest="cmd", metavar="<命令>")

    stt_help = "可选：funasr（默认）/ openai / gemini，或 stt 配置中的任意 key"
    llm_help = "可选：codex_proxy（默认）/ claude / openai / gemini，或 llm 配置中的任意 key"

    mode_help = "运行模式：meeting（会议纪要，默认）| interview（面试总结）| sharing（分享总结）"

    # --mode / --debug 可放在子命令之前（全局）或之后（子命令级），两种写法均有效
    parser.add_argument("--mode", metavar="MODE", choices=MODES, help=mode_help)
    parser.add_argument("--debug", action="store_true", help="启用调试日志（每秒打印各路音频电平到 stderr）")

    p_rec = sub.add_parser("record", help="开始录音（Ctrl+C 停止）")
    p_rec.add_argument("--mode", metavar="MODE", choices=MODES, help=mode_help, default=argparse.SUPPRESS)
    p_rec.add_argument("--transcribe-provider", metavar="PROVIDER", help=f"语音转文字模型，{stt_help}")
    p_rec.add_argument("--polish-provider", metavar="PROVIDER", help=f"转写校对模型，{llm_help}")
    p_rec.add_argument("--meeting-notes-provider", metavar="PROVIDER", help=f"纪要/总结模型，{llm_help}")

    p_tr = sub.add_parser("transcribe", help="转写已有音频文件")
    p_tr.add_argument("file", help="音频文件路径")
    p_tr.add_argument("--mode", metavar="MODE", choices=MODES, help=mode_help, default=argparse.SUPPRESS)
    p_tr.add_argument("--transcribe-provider", metavar="PROVIDER", help=f"语音转文字模型，{stt_help}")
    p_tr.add_argument("--polish-provider", metavar="PROVIDER", help=f"转写校对模型，{llm_help}")
    p_tr.add_argument("--meeting-notes-provider", metavar="PROVIDER", help=f"纪要/总结模型，{llm_help}")

    sub.add_parser(
        "ui",
        help="打开桌面图形界面（PyQt6 + Fluent；需要 python3 -m pip install PyQt6 PyQt6-Fluent-Widgets）",
    )

    p_cap = sub.add_parser(
        "captions",
        help="把已有录音回放进实时字幕引擎（不经声卡，用于对比字幕改动）")
    p_cap.add_argument("file", help="录音文件路径（.wav）")
    p_cap.add_argument("--start", type=float, default=0,
                       metavar="SEC", help="从第几秒开始（默认 0）")
    p_cap.add_argument("--seconds", type=float, default=0,
                       metavar="SEC", help="只回放这么多秒（默认整段）")
    p_cap.add_argument("--fast", action="store_true",
                       help="超实时喂音频（快但断句会与实况不同，仅适合冒烟测试）")
    p_cap.add_argument("--review", action="store_true",
                       help="结束后强制跑一次大模型批量复核（会调用 LLM）")
    p_cap.add_argument("--trace", action="store_true",
                       help="额外打印事件轨迹")
    p_cap.add_argument("--quiet", action="store_true",
                       help="过程中不打字幕，只在结束时输出汇总（便于 diff）")
    p_cap.add_argument("--wait", type=float, default=60, metavar="SEC",
                       help="等待后台修正落地的上限（默认 60 秒）")
    # Endpoint overrides exist so one A/B is one command: the whole point of
    # this subcommand is judging a threshold change on identical audio.
    p_cap.add_argument("--rule1", type=float, metavar="SEC",
                       help="覆盖断句阈值 rule1（出字前的静音时长）")
    p_cap.add_argument("--rule2", type=float, metavar="SEC",
                       help="覆盖断句阈值 rule2（已出字后的静音时长，主要旋钮）")
    p_cap.add_argument("--rule3", type=float, metavar="SEC",
                       help="覆盖断句阈值 rule3（单行最长时长上限）")
    p_cap.add_argument("--language", choices=_CAPTION_LANGUAGES,
                       help="覆盖 live_captions.language（en=Nemotron，zh=zipformer）")
    p_cap.add_argument("--chunk-ms", type=int, choices=sorted(_SHERPA_NEMOTRON_URLS),
                       dest="chunk_ms",
                       help="覆盖 live_captions.en_chunk_ms（仅 en 生效）")
    p_cap.add_argument("--translate-to", choices=_CAPTION_TRANSLATE_TARGETS,
                       dest="translate_to",
                       help="覆盖 live_captions.translate_to（zh / en / off）")
    p_cap.add_argument("--mt", choices=("marian", "nllb", "qwen", "hymt"),
                       help="覆盖 live_captions.mt_provider（翻译模型 A/B）")

    p_dev = sub.add_parser("devices", help="列出可用音频设备")
    p_dev.add_argument(
        "--raw",
        action="store_true",
        help="打印每个设备的 ClassID / transport / sub-device UID 等原始诊断信息，并写入日志",
    )

    p_cfg = sub.add_parser("config", help="查看或修改配置")
    p_cfg.add_argument("--set", metavar="key=value", help="设置配置项")

    p_hw = sub.add_parser(
        "hotwords",
        help="扫描已有转写/纪要提取 ASR 热词，写入 config.jsonc 的 stt.funasr.hotword",
    )
    p_hw.add_argument("--no-llm", action="store_true", help="只用规则提取，不调用 LLM")
    p_hw.add_argument("--show", action="store_true", help="仅显示当前热词列表")
    p_hw.add_argument("--notion", action="store_true",
                      help="一次性从 Notion 导入成员名/项目名/术语"
                           "（需环境变量 NOTION_TOKEN）")
    p_hw.add_argument("--notion-limit", type=int, default=400, metavar="N",
                      help="Notion 候选词上限（默认 400）")
    p_hw.add_argument("--min-cjk", type=int, default=0, metavar="N",
                      help="剔除短于 N 字的纯中文候选（推荐 3，减少误替换）")
    p_hw.add_argument("--dry-run", action="store_true",
                      help="只预览将导入的词，不写入")
    p_hw.add_argument("--phrase", nargs="+", metavar="PHRASE",
                      help='加入多词术语，如 --phrase "Cloud SQL" "error budget"')
    p_hw.add_argument("--unphrase", nargs="+", metavar="PHRASE",
                      help="移除多词术语")
    p_hw.add_argument("--pin", nargs="+", metavar="TERM",
                      help="把这些词标记为永不淘汰（写入 hotword.jsonc 的 pinned）")
    p_hw.add_argument("--unpin", nargs="+", metavar="TERM",
                      help="取消这些词的永不淘汰标记")

    args = parser.parse_args()

    global _DEBUG, _LOG_TO_CONSOLE
    _DEBUG = getattr(args, "debug", False)
    _LOG_TO_CONSOLE = _DEBUG

    cfg = load_config()

    dispatch = {
        "record": cmd_record,
        "transcribe": cmd_transcribe,
        "ui": cmd_ui,
        "devices": cmd_devices,
        "config": cmd_config,
        "hotwords": cmd_hotwords,
        "captions": cmd_captions,
    }

    if args.cmd in dispatch:
        dispatch[args.cmd](args, cfg)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
