"""
Tests for the first-use model download notice: which models a transcription
or caption session would still have to download, and the sentence that tells
the user about it. Nothing here touches the network or the real caches —
HF_HUB_CACHE / CONFIG_DIR are pointed into tmp_path.
Run: pytest tests/
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import meetingscribe as ms


@pytest.fixture(autouse=True)
def empty_caches(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf"))
    monkeypatch.setattr(ms, "CONFIG_DIR", tmp_path / "cfg")
    return tmp_path


def _labels(missing):
    return [name for name, _ in missing]


def test_diarization_adds_campplus():
    # Speaker labels on the SenseVoice path use the sherpa-onnx cam++ export.
    cfg = {"stt": {"funasr": {"spk_model": "cam++"}}}
    assert "cam++ 声纹" in _labels(ms._models_missing_for_transcription(cfg))


def test_cloud_transcription_needs_nothing():
    assert ms._models_missing_for_transcription({"transcribe_provider": "openai"}) == []


def test_captions_en_with_hymt(empty_caches):
    lc = {"language": "en", "translate_to": "zh", "mt_provider": "hymt",
          "speaker_id": {"enabled": False}}
    missing = ms._models_missing_for_captions({}, lc)
    assert _labels(missing) == ["Nemotron Speech EN 0.6B", "English punctuation",
                                "Hy-MT3 1.8B", "SenseVoice Small"]
    # English refines with SenseVoice only, so the FunASR stack is not announced.
    assert "paraformer-large" not in _labels(missing)


def test_captions_translation_off_skips_mt():
    lc = {"language": "zh", "translate_to": "off", "mt_provider": "hymt",
          "refine": False, "speaker_id": {"enabled": False}}
    assert _labels(ms._models_missing_for_captions({}, lc)) == [
        "Streaming Paraformer zh-en"]


def test_captions_zh_refine_uses_sensevoice_even_with_retired_engine_setting():
    # `refine_engine: "funasr"` from an old config is ignored (FunASR was
    # removed in 1.0.3): the zh refine downloads SenseVoice, nothing else.
    lc = {"language": "zh", "translate_to": "off", "refine": True,
          "refine_engine": "funasr"}
    labels = _labels(ms._models_missing_for_captions({}, lc))
    assert labels == ["Streaming Paraformer zh-en", "SenseVoice Small",
                      "cam++ 声纹"]


def test_captions_nothing_once_downloaded(empty_caches):
    lc = {"language": "en", "translate_to": "zh", "mt_provider": "hymt",
          "refine": False, "speaker_id": {"enabled": False}}
    models = empty_caches / "cfg" / "models"
    stem = "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25"
    (models / stem).mkdir(parents=True)
    (models / stem / "tokens.txt").write_text("a 0")
    (models / ms._EN_PUNCT_STEM).mkdir()
    (models / ms._EN_PUNCT_STEM / "model.int8.onnx").write_bytes(b"x")
    (models / "Hy-MT3-1.8B-Q4_K_M.gguf").write_bytes(b"x")
    assert ms._models_missing_for_captions({}, lc) == []


def test_retired_marian_setting_announces_hymt():
    # opus-mt went with torch / transformers in 1.0.3: an old config naming
    # it translates with Hy-MT, so Hy-MT is what gets downloaded.
    lc = {"language": "en", "translate_to": "zh", "mt_provider": "marian",
          "asr_model_dir": "/somewhere", "speaker_id": {"enabled": False},
          "en_punct": False, "refine": False}
    assert _labels(ms._models_missing_for_captions({}, lc)) == ["Hy-MT3 1.8B"]


# ── Hy-MT GGUF: download, mirror, re-download ───────────────────────────────

_GGUF = b"GGUF" + b"\0" * 60


def _fake_download(monkeypatch, fail=(), body=_GGUF):
    """`_caption_download` stand-in: records URLs, fails for hosts in `fail`."""
    urls = []

    def dl(url, dest):
        urls.append(url)
        if any(h in url for h in fail):
            raise OSError(f"unreachable: {url}")
        Path(dest).write_bytes(body)
    monkeypatch.setattr(ms, "_caption_download", dl)
    return urls


REPO, FILE = "tencent/Hy-MT3-1.8B-GGUF", "Hy-MT3-1.8B-Q4_K_M.gguf"


def test_gguf_missing_is_downloaded_from_hugging_face(empty_caches, monkeypatch):
    urls = _fake_download(monkeypatch)
    path = ms._ensure_mt_gguf(REPO, FILE)
    assert path.read_bytes() == _GGUF
    assert urls == [f"https://huggingface.co/{REPO}/resolve/main/{FILE}"]
    assert not (path.parent / (FILE + ".part")).exists()


def test_gguf_falls_back_to_modelscope(empty_caches, monkeypatch):
    urls = _fake_download(monkeypatch, fail=("huggingface.co",))
    path = ms._ensure_mt_gguf(REPO, FILE)
    assert path.read_bytes() == _GGUF
    assert urls[1] == ("https://modelscope.cn/models/Tencent-Hunyuan/"
                       f"Hy-MT3-1.8B-GGUF/resolve/master/{FILE}")


def test_gguf_both_sources_failing_names_both(empty_caches, monkeypatch):
    _fake_download(monkeypatch, fail=("huggingface.co", "modelscope.cn"))
    with pytest.raises(RuntimeError) as e:
        ms._ensure_mt_gguf(REPO, FILE)
    assert "Hugging Face" in str(e.value) and "ModelScope" in str(e.value)
    assert not list((empty_caches / "cfg" / "models").iterdir())


def test_gguf_present_and_valid_is_not_downloaded(empty_caches, monkeypatch):
    urls = _fake_download(monkeypatch)
    target = empty_caches / "cfg" / "models" / FILE
    target.parent.mkdir(parents=True)
    target.write_bytes(_GGUF)
    assert ms._ensure_mt_gguf(REPO, FILE) == target and urls == []


def test_gguf_that_is_not_a_gguf_is_downloaded_again(empty_caches, monkeypatch):
    urls = _fake_download(monkeypatch)
    target = empty_caches / "cfg" / "models" / FILE
    target.parent.mkdir(parents=True)
    target.write_bytes(b"<html>404</html>")
    assert ms._ensure_mt_gguf(REPO, FILE).read_bytes() == _GGUF
    assert len(urls) == 1


def test_gguf_refresh_replaces_a_file_that_would_not_load(empty_caches, monkeypatch):
    urls = _fake_download(monkeypatch)
    target = empty_caches / "cfg" / "models" / FILE
    target.parent.mkdir(parents=True)
    target.write_bytes(b"GGUF truncated")
    assert ms._ensure_mt_gguf(REPO, FILE, refresh=True).read_bytes() == _GGUF
    assert len(urls) == 1


def test_downloaded_non_gguf_is_rejected(empty_caches, monkeypatch):
    # A captive portal answering 200 with HTML must not become the model.
    urls = _fake_download(monkeypatch, body=b"<html>login</html>")
    with pytest.raises(RuntimeError, match="not a GGUF"):
        ms._ensure_mt_gguf(REPO, FILE)
    assert len(urls) == 2
    assert not (empty_caches / "cfg" / "models" / FILE).exists()


def test_explicit_gguf_path_is_not_announced():
    lc = {"language": "en", "translate_to": "zh", "mt_provider": "hymt",
          "asr_model_dir": "/x", "hymt": {"model_path": "/nope.gguf"},
          "speaker_id": {"enabled": False}, "en_punct": False,
          "refine": False}
    assert ms._models_missing_for_captions({}, lc) == []


def test_notice_wording_and_total():
    missing = [("paraformer-large", 950), ("CT-Punc", 1100), ("FSMN-VAD", 4)]
    zh = ms._model_download_notice(missing, "transcribe")
    assert zh.startswith("首次转写需要先下载模型，共约 2.0 GB")
    assert "CT-Punc（约 1.1 GB）" in zh and "FSMN-VAD（约 4 MB）" in zh
    en = ms._model_download_notice(missing, "captions", "en")
    assert en.startswith("First use of live captions") and "2.0 GB" in en
    assert ms._model_download_notice([], "transcribe") == ""


def test_download_hook_reports_progress(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ms, "_model_download_hook",
                        lambda *a: calls.append(a))

    class FakeResp:
        headers = {"Content-Length": str(4 * 1024 * 1024)}

        def __init__(self):
            self.left = 4

        def read(self, n):
            if not self.left:
                return b""
            self.left -= 1
            return b"\0" * (1024 * 1024)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: FakeResp())
    ms._caption_download("https://example.invalid/m.gguf", tmp_path / "m.gguf.part")
    assert calls and calls[-1] == ("m.gguf", 4, 4)


def test_captions_other_language_announces_nemotron35(empty_caches):
    lc = {"language": "ja", "translate_to": "zh", "mt_provider": "hymt",
          "speaker_id": {"enabled": False}}
    # No English punctuation model and no refine model for Japanese.
    assert _labels(ms._models_missing_for_captions({}, lc)) == [
        "Nemotron 3.5 ASR 0.6B", "Hy-MT3 1.8B"]
