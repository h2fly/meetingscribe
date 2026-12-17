"""
Local SenseVoice transcription (transcribe_provider auto / sensevoice_mlx /
sensevoice): engine choice, model-download notice, audio decoding and the
segment → line → polish-chunk plumbing. The decoder and the VAD are faked, so
nothing loads a model or touches the network.
Run: pytest tests/
"""

import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import meetingscribe as ms


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path / "cfg")
    return tmp_path


def _wav(path, secs, sr=48000, nch=2, value=1000):
    x = np.full((int(secs * sr), nch), value, dtype=np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(nch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())
    return path


# ── engine choice ─────────────────────────────────────────────────────────────

def test_auto_picks_gpu_when_mlx_present(monkeypatch):
    monkeypatch.setattr(ms, "_mlx_available", lambda: True)
    assert ms._resolve_transcribe_provider("auto", {}) == "sensevoice_mlx"
    assert ms._resolve_transcribe_provider(None, {}) == "sensevoice_mlx"


def test_auto_picks_cpu_without_mlx(monkeypatch):
    monkeypatch.setattr(ms, "_mlx_available", lambda: False)
    assert ms._resolve_transcribe_provider("auto", {}) == "sensevoice"


def test_auto_stays_on_sensevoice_when_diarization_is_on(monkeypatch):
    monkeypatch.setattr(ms, "_mlx_available", lambda: True)
    cfg = {"stt": {"funasr": {"spk_model": "cam++"}}}
    assert ms._resolve_transcribe_provider("auto", cfg) == "sensevoice_mlx"
    assert ms._diarize_on(cfg) and not ms._diarize_on({})


def test_explicit_provider_is_kept(monkeypatch):
    monkeypatch.setattr(ms, "_mlx_available", lambda: True)
    for p in ("openai", "gemini", "sensevoice"):
        assert ms._resolve_transcribe_provider(p, {}) == p


def test_retired_funasr_provider_becomes_auto(monkeypatch):
    # FunASR was removed in 1.0.3; configs seeded by 1.0.0 carry it as their
    # default, and `--transcribe-provider funasr` may still be in scripts.
    monkeypatch.setattr(ms, "_mlx_available", lambda: True)
    assert ms._resolve_transcribe_provider("funasr", {}) == "sensevoice_mlx"
    assert ms._resolve_transcribe_provider("FunASR", {}) == "sensevoice_mlx"
    monkeypatch.setattr(ms, "_mlx_available", lambda: False)
    assert ms._resolve_transcribe_provider("funasr", {}) == "sensevoice"


def test_load_config_migrates_funasr_provider(monkeypatch, tmp_path):
    f = tmp_path / "config.jsonc"
    f.write_text('{"transcribe_provider": "funasr"}', encoding="utf-8")
    monkeypatch.setattr(ms, "CONFIG_FILE", f)
    monkeypatch.setattr(ms, "HOTWORD_FILE", tmp_path / "hotword.jsonc")
    assert ms.load_config()["transcribe_provider"] == "auto"


def test_settings_form_no_longer_offers_funasr():
    rows = dict(ms._SETTINGS_SPEC)["stt"]
    engine = [r for r in rows if r[2] == "engine"][0]
    assert "funasr" not in engine[3]


def test_default_config_is_auto():
    assert ms.DEFAULT_CONFIG["transcribe_provider"] == "auto"
    assert ms.DEFAULT_CONFIG["stt"]["sensevoice"]["mlx_cache_mb"] == 256


# ── first-use download notice ─────────────────────────────────────────────────

def test_gpu_engine_announces_vad_and_mlx_model(monkeypatch):
    monkeypatch.setattr(ms, "_mlx_available", lambda: True)
    names = [n for n, _ in ms._models_missing_for_transcription({})]
    assert names == ["Silero VAD", "SenseVoice Small（GPU 版）"]


def test_cpu_engine_announces_vad_and_int8_model(monkeypatch):
    monkeypatch.setattr(ms, "_mlx_available", lambda: False)
    names = [n for n, _ in ms._models_missing_for_transcription({})]
    assert names == ["Silero VAD", "SenseVoice Small"]


def test_nothing_announced_once_downloaded(monkeypatch):
    monkeypatch.setattr(ms, "_mlx_available", lambda: True)
    d = ms._sv_mlx_dir()
    d.mkdir(parents=True)
    for name in ms._SV_MLX_FILES:
        (d / name).write_bytes(b"x")
    ms._silero_vad_path().parent.mkdir(parents=True)
    ms._silero_vad_path().write_bytes(b"x")
    assert ms._models_missing_for_transcription({}) == []


def test_mlx_model_without_cmvn_is_not_ready(monkeypatch):
    # mlx_audio loads am.mvn / the BPE model only "if present": a dir with
    # just config + weights would load and silently decode without CMVN.
    d = ms._sv_mlx_dir()
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_bytes(b"x")
    assert ms._sv_mlx_ready() is False


# ── GPU model download: Hugging Face → ModelScope ─────────────────────────────

def _fake_download(fail_hosts, calls):
    def dl(url, dest):
        calls.append(url)
        if any(h in url for h in fail_hosts):
            raise OSError(f"unreachable: {url}")
        dest.write_bytes(b"data")
    return dl


def test_mlx_download_uses_hugging_face_when_reachable(monkeypatch):
    calls = []
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.setattr(ms, "_caption_download", _fake_download((), calls))
    d = ms._ensure_sv_mlx()
    assert ms._sv_mlx_ready()
    assert len(calls) == len(ms._SV_MLX_FILES)
    assert all(u.startswith("https://huggingface.co/mlx-community/SenseVoiceSmall/resolve/main/")
               for u in calls)
    assert not list(d.glob("*.part"))


def test_mlx_download_falls_back_to_modelscope(monkeypatch):
    calls = []
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.setattr(ms, "_caption_download",
                        _fake_download(("huggingface.co",), calls))
    d = ms._ensure_sv_mlx()
    assert ms._sv_mlx_ready()
    # The Hub is tried ONCE, then dropped: an unreachable source must cost one
    # timeout, not one per file.
    assert sum("huggingface.co" in u for u in calls) == 1
    ms_urls = [u for u in calls if "modelscope.cn" in u]
    assert len(ms_urls) == len(ms._SV_MLX_FILES)
    assert all(u.startswith("https://modelscope.cn/models/mlx-community/SenseVoiceSmall/resolve/master/")
               for u in ms_urls)
    assert not list(d.glob("*.part"))


def test_mlx_download_honours_hf_endpoint(monkeypatch):
    calls = []
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.example/")
    monkeypatch.setattr(ms, "_caption_download", _fake_download((), calls))
    ms._ensure_sv_mlx()
    assert calls[0].startswith("https://hf-mirror.example/mlx-community/")


def test_mlx_download_reports_every_source_when_all_fail(monkeypatch):
    calls = []
    monkeypatch.setattr(ms, "_caption_download",
                        _fake_download(("huggingface", "modelscope.cn", "hf-mirror"), calls))
    with pytest.raises(RuntimeError) as ei:
        ms._ensure_sv_mlx()
    msg = str(ei.value)
    assert "Hugging Face" in msg and "ModelScope" in msg
    assert not ms._sv_mlx_ready()
    assert not list(ms._sv_mlx_dir().glob("*.part"))


def test_mlx_download_keeps_files_already_on_disk(monkeypatch):
    d = ms._sv_mlx_dir()
    d.mkdir(parents=True)
    (d / "model.safetensors").write_bytes(b"weights")
    calls = []
    monkeypatch.setattr(ms, "_caption_download", _fake_download((), calls))
    ms._ensure_sv_mlx()
    assert not any(u.endswith("/model.safetensors") for u in calls)
    assert (d / "model.safetensors").read_bytes() == b"weights"


def test_caption_download_rejects_truncated_stream(monkeypatch, tmp_path):
    import io
    import urllib.request

    class _Resp(io.BytesIO):
        headers = {"Content-Length": "10"}
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: _Resp(b"12345"))
    with pytest.raises(OSError, match="truncated"):
        ms._caption_download("https://example.invalid/f", tmp_path / "f.part")


# ── audio decoding ────────────────────────────────────────────────────────────

def test_wav_blocks_downmix_and_resample(tmp_path):
    p = _wav(tmp_path / "a.wav", secs=65, sr=48000, nch=2, value=16384)
    blocks = list(ms._wav_blocks_16k(p, block_secs=30))
    assert [round(b.size / 16000) for b in blocks] == [30, 30, 5]
    assert all(b.dtype == np.float32 for b in blocks)
    assert abs(float(blocks[0].mean()) - 0.5) < 1e-3


def test_wav_blocks_reject_8bit(tmp_path):
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(16000)
        w.writeframes(b"\x80" * 16000)
    with pytest.raises(ValueError):
        list(ms._wav_blocks_16k(p))


# ── segments → lines → polish chunks ──────────────────────────────────────────

class _FakeFront:
    def __init__(self, start, n):
        self.start = start
        self.samples = [0.0] * n


class _FakeVad:
    """Emits one 1-second segment every `every` seconds of audio fed."""
    every = 100.0

    def __init__(self, cfg, buffer_size_in_seconds=0):
        self.fed = 0
        self.next = 0.0
        self.queue = []

    def accept_waveform(self, x):
        self.fed += len(x)
        while self.next * 16000 + 16000 <= self.fed:
            self.queue.append(_FakeFront(int(self.next * 16000), 16000))
            self.next += self.every

    def flush(self):
        pass

    def empty(self):
        return not self.queue

    @property
    def front(self):
        return self.queue[0]

    def pop(self):
        self.queue.pop(0)


@pytest.fixture
def fake_engine(monkeypatch, tmp_path):
    import sherpa_onnx
    monkeypatch.setattr(sherpa_onnx, "VoiceActivityDetector", _FakeVad)
    vad = tmp_path / "vad.onnx"
    vad.write_bytes(b"x")
    monkeypatch.setattr(ms, "_ensure_silero_vad", lambda: vad)
    monkeypatch.setattr(ms, "_models_missing_for_local_stt", lambda *a: [])
    calls = {"n": 0}

    def decode(seg):
        calls["n"] += 1
        return f"句子{calls['n']}"
    monkeypatch.setattr(ms, "_sv_cpu_decoder", lambda pcfg: (decode, None))
    return calls


def test_lines_and_chunks(tmp_path, fake_engine):
    p = _wav(tmp_path / "m.wav", secs=650, sr=16000, nch=1)
    chunks = []
    raw = ms._transcribe_sensevoice(
        p, "sensevoice", {"chunk_secs": 300},
        on_chunk_done=lambda text, i: chunks.append((i, text.splitlines())))
    lines = raw.splitlines()
    assert lines[0] == "[000.0s] 句子1"
    assert lines[1] == "[100.0s] 句子2"
    assert len(lines) == 7                       # 0,100,…,600 s
    # 300 s windows: [0,300) → 3 lines, [300,600) → 3, [600,…) → 1
    assert [(i, len(l)) for i, l in chunks] == [(0, 3), (1, 3), (2, 1)]
    assert sum(len(l) for _, l in chunks) == len(lines)


def test_gpu_failure_falls_back_to_cpu(tmp_path, fake_engine, monkeypatch):
    def boom(pcfg):
        raise ImportError("no mlx")
    monkeypatch.setattr(ms, "_sv_mlx_decoder", boom)
    p = _wav(tmp_path / "m.wav", secs=5, sr=16000, nch=1)
    assert ms._transcribe_sensevoice(p, "sensevoice_mlx", {}) == "[000.0s] 句子1"


def test_bad_segment_is_skipped(tmp_path, fake_engine, monkeypatch):
    n = {"i": 0}

    def flaky(seg):
        n["i"] += 1
        if n["i"] == 2:
            raise RuntimeError("decode failed")
        return "ok"
    monkeypatch.setattr(ms, "_sv_cpu_decoder", lambda pcfg: (flaky, None))
    p = _wav(tmp_path / "m.wav", secs=250, sr=16000, nch=1)
    assert ms._transcribe_sensevoice(p, "sensevoice", {}).splitlines() == [
        "[000.0s] ok", "[200.0s] ok"]


def test_transcribe_routes_local_engines(monkeypatch, tmp_path):
    seen = {}

    def fake(audio_path, engine, pcfg, on_progress=None, on_chunk_done=None,
             diarize=False):
        seen["engine"], seen["pcfg"], seen["diarize"] = engine, pcfg, diarize
        return "x"
    monkeypatch.setattr(ms, "_transcribe_sensevoice", fake)
    monkeypatch.setattr(ms, "_mlx_available", lambda: True)
    assert ms.transcribe(tmp_path / "a.wav", "auto", {}) == "x"
    assert seen["engine"] == "sensevoice_mlx"
    assert seen["pcfg"]["mlx_cache_mb"] == 256
    assert seen["diarize"] is False
    ms.transcribe(tmp_path / "a.wav", "auto", {"stt": {"funasr": {"spk_model": "cam++"}}})
    assert seen["diarize"] is True


def test_speaker_labels_keep_the_chosen_engine():
    cfg = {"stt": {"funasr": {"spk_model": "cam++"}}}
    for p in ("sensevoice", "sensevoice_mlx", "openai"):
        assert ms._resolve_transcribe_provider(p, cfg) == p


def test_settings_form_offers_engine_choice():
    rows = dict(ms._SETTINGS_SPEC)["stt"]
    engine = [r for r in rows if r[2] == "engine"][0]
    assert engine[1] == ("transcribe_provider",)
    assert engine[3][0] == "auto"
    # The label tables live inside the GUI code, so check the source: every
    # key needs a Chinese and an English entry.
    src = Path(ms.__file__).read_text(encoding="utf-8")
    keys = ["cfg.set.engine", "cfg.set.engine.desc"] + [
        f"cfg.set.opt.stt.{v}" for v in engine[3]]
    for key in keys:
        assert src.count(f'"{key}":') == 2, key


# ── speaker labels (cam++ voice prints, whole-meeting clustering) ────────────

def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def _voices(rng, n_speakers, dim=16):
    return [_unit(rng.normal(size=dim)) for _ in range(n_speakers)]


def _print_near(rng, centre, noise=0.08):
    return _unit(centre + rng.normal(scale=noise, size=centre.size))


def test_diarize_separates_voices_and_numbers_by_first_appearance():
    rng = np.random.default_rng(0)
    a, b, c = _voices(rng, 3)
    seq = [a] * 5 + [b] * 5 + [a] * 3 + [c] * 4 + [b] * 2
    items = [{"emb": _print_near(rng, v), "dur": 8.0} for v in seq]
    nums = ms._diarize_lines(items, distance=0.25, max_speakers=10)
    assert nums == [1] * 5 + [2] * 5 + [1] * 3 + [3] * 4 + [2] * 2


def test_diarize_folds_one_off_voice_and_short_lines():
    rng = np.random.default_rng(1)
    a, b, cough = _voices(rng, 3)
    items = ([{"emb": _print_near(rng, a), "dur": 8.0}] * 4
             + [{"emb": _print_near(rng, cough), "dur": 2.0}]      # one line only
             + [{"emb": None, "dur": 0.6}]                         # too short to print
             + [{"emb": _print_near(rng, b), "dur": 8.0} for _ in range(4)])
    nums = ms._diarize_lines(items, distance=0.25, max_speakers=10)
    assert set(nums) == {1, 2}
    assert nums[5] == nums[4]                 # short line follows the previous one


def test_diarize_respects_speaker_cap():
    rng = np.random.default_rng(2)
    voices = _voices(rng, 5)
    items = [{"emb": _print_near(rng, v), "dur": 8.0} for v in voices for _ in range(4)]
    nums = ms._diarize_lines(items, distance=0.25, max_speakers=3)
    assert len(set(nums)) <= 3


def test_speaker_cap_from_calendar(tmp_path):
    wav = tmp_path / "m.wav"
    ms._meta_path(wav).write_text(
        '{"calendar": {"attendees": ["A", "B", "C", "CN-HQ-3-(3A) Lisbon (8)"],'
        ' "location": "CN-HQ-3-(3A) Lisbon (8)"}}', encoding="utf-8")
    assert ms._meeting_speaker_cap(wav, 10) == 4          # 3 people + 1 guest
    assert ms._meeting_speaker_cap(tmp_path / "none.wav", 10) == 10


def test_join_sentences_spacing():
    assert ms._join_sentences(["Yeah.", "So we", "对。", "好的"]) == "Yeah. So we 对。好的"


def test_diarized_transcript_lines_and_chunks(tmp_path, fake_engine, monkeypatch):
    rng = np.random.default_rng(3)
    a, b = _voices(rng, 2, dim=8)
    seq = iter([a, a, a, b, b, b, a])

    class FakeVoice:
        def __init__(self, threads=1):
            pass

        def embed(self, seg):
            return _print_near(rng, next(seq), 0.02)
    monkeypatch.setattr(ms, "_VoicePrint", FakeVoice)
    p = _wav(tmp_path / "m.wav", secs=650, sr=16000, nch=1)
    chunks = []
    # The fake VAD's segments are 1 s long: lower the print threshold.
    pcfg = {"chunk_secs": 300, "diarize_min_secs": 0.5, "diarize_min_speaker_secs": 2}
    raw = ms._transcribe_sensevoice(
        p, "sensevoice", pcfg, diarize=True,
        on_chunk_done=lambda text, i: chunks.append(text.splitlines()))
    # lines at 0,100,200 | 300,400,500 | 600 s; voices a,a,a | b,b,b | a.
    # Consecutive lines of one speaker merge, as FunASR's _spk_lines does.
    assert raw.splitlines() == [
        "[000.0s] [说话人1] 句子1 句子2 句子3",
        "[300.0s] [说话人2] 句子4 句子5 句子6",
        "[600.0s] [说话人1] 句子7"]
    assert chunks == [[l] for l in raw.splitlines()]


# ── live captions: periodic re-clustering ─────────────────────────────────────

def test_recluster_fixes_an_early_merge_and_keeps_numbers():
    rng = np.random.default_rng(4)
    a, b = _voices(rng, 2)
    mid = _unit(a + b)                         # ambiguous first print
    c = ms._SpeakerClusterer(threshold=0.5, max_speakers=8, min_segments=2)
    sid = 0
    labels = {}

    def feed(v):
        nonlocal sid
        sid += 1
        idx = c.assign(_print_near(rng, v, 0.05), None, sid)
        labels[sid] = c.display_number(idx)

    for v in [mid, a, a, a, b, b, b, b, b]:
        feed(v)
    # what the pane shows now, after the engine's backfill of held lines
    labels = {s_: c.display_number(c._cluster_of[s_]) for s_ in labels}
    changed, pending = c.recluster()
    # every b line ends up with one number, every a line with another
    final = dict(labels)
    for s_, (n, _side) in changed.items():
        final[s_] = n
    a_ids, b_ids = [2, 3, 4], [5, 6, 7, 8, 9]
    assert len({final[i] for i in a_ids}) == 1
    assert len({final[i] for i in b_ids}) == 1
    assert final[2] != final[5]
    # numbers already shown for the majority are kept
    assert final[2] == labels[2]


def test_recluster_needs_some_history():
    c = ms._SpeakerClusterer()
    assert c.recluster() == ({}, {})


def test_in_place_save_ignores_defaults_the_file_lacks(tmp_path, monkeypatch):
    """A setting added after the user's config.jsonc was written (stt.sensevoice,
    speaker_id.recluster_*) must not knock caption-pref saves off the
    comment-preserving path: 2026-12 the panel's language switch stopped
    persisting because stt.sensevoice was missing from the file."""
    f = tmp_path / "config.jsonc"
    f.write_text('{\n  // keep me\n  "live_captions": {\n    "language": "zh"\n  },\n'
                 '  "stt": {\n    "funasr": {\n      "spk_model": ""\n    }\n  }\n}\n',
                 encoding="utf-8")
    monkeypatch.setattr(ms, "CONFIG_FILE", f)
    import copy
    cfg = ms._deep_merge(copy.deepcopy(ms.DEFAULT_CONFIG),
                         {"live_captions": {"language": "en"},
                          "stt": {"funasr": {"spk_model": ""}}})
    assert ms._save_config_preserving_comments(cfg) is True
    text = f.read_text(encoding="utf-8")
    assert "// keep me" in text and '"language": "en"' in text
    assert "sensevoice" not in text
    # a non-default value for a key the file lacks still can't be spliced in
    cfg["stt"]["sensevoice"]["diarize_threshold"] = 0.4
    assert ms._save_config_preserving_comments(cfg) is False
