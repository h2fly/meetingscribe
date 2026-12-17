# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for MeetingScribe.app — built by packaging/build_dmg.sh.
#
# Models are NOT bundled: SenseVoice / sherpa / HY-MT weights download on
# first use, exactly as when running the script, so the app stays ~1-2 GB
# instead of growing by every model.
#
# FunASR (and with it modelscope, jieba, torchaudio, kaldiio) and the opus-mt
# translator (torch, transformers, tokenizers) were removed in 1.0.3. They
# are excluded below so a build env that still has them installed does not
# drag them in through some optional import — torch alone was ~250 MB of
# the app and most of the build time.
import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, copy_metadata

ROOT = Path(SPECPATH).parent
VERSION = re.search(r'^__version__ = "([^"]+)"',
                    (ROOT / "meetingscribe.py").read_text(encoding="utf-8"),
                    re.M).group(1)

datas = [
    # Seeds ~/Documents/meetingscribe/config.jsonc on first launch.
    (str(ROOT / "config.jsonc"), "."),
    (str(ROOT / "hotword.jsonc.example"), "."),
    # Opened by Settings → Environment "查看步骤" and Help → 安装说明.
    (str(ROOT / "packaging" / "install-guide.html"), "."),
    (str(ROOT / "packaging" / "install-guide.en.html"), "."),
    # Loaded in preference to the frozen copy (launcher._load_meetingscribe),
    # so `build_dmg.sh --update` can refresh the code without a rebuild.
    (str(ROOT / "meetingscribe.py"), "."),
]
binaries = []
hiddenimports = ["meetingscribe"]

# Packages that import their own submodules by name at runtime or ship data
# files / dylibs that static analysis cannot see.
for pkg in ("qfluentwidgets",
            "sherpa_onnx", "llama_cpp", "sounddevice", "_sounddevice_data",
            "mlx",
            # Translate view OCR (macOS Vision through pyobjc).
            "Vision"):
    try:
        d, b, h = collect_all(pkg)
    except Exception as e:  # optional backend not installed
        print(f"[spec] skip {pkg}: {e}")
        continue
    datas += d
    binaries += b
    hiddenimports += h

# mlx-audio: only the speech-to-text side, and of its models only SenseVoice
# (transcribe_provider sensevoice_mlx). collect_all("mlx_audio") imports every
# submodule, and some TTS codecs download weights from Hugging Face at import
# time — the build hung there. stt.utils.load imports the model package by
# name, so it has to be listed explicitly.
try:
    from PyInstaller.utils.hooks import collect_submodules, collect_data_files

    def _mlx_audio_wanted(name):
        # stt.eval is the benchmark harness (tqdm / fsspec / pandas): not used.
        if name.startswith("mlx_audio.stt.eval"):
            return False
        if name.startswith("mlx_audio.stt.models."):
            return name.startswith("mlx_audio.stt.models.sensevoice")
        return name == "mlx_audio" or name.startswith(
            ("mlx_audio.stt", "mlx_audio.utils", "mlx_audio.audio_io",
             "mlx_audio.dsp", "mlx_audio.resample", "mlx_audio.base",
             "mlx_audio.version"))

    hiddenimports += collect_submodules("mlx_audio", filter=_mlx_audio_wanted)
    datas += collect_data_files("mlx_audio", includes=["stt/**/*"])
except Exception as e:  # optional: not installed on Intel build machines
    print(f"[spec] skip mlx_audio: {e}")

# Packages that look up their own (or a dependency's) version through
# importlib.metadata at import time; without the dist-info that raises
# PackageNotFoundError inside the app.
for pkg in ("huggingface-hub", "safetensors", "tqdm", "regex", "requests",
            "packaging", "filelock", "numpy", "pyyaml", "sentencepiece",
            "mlx", "mlx-metal", "mlx-audio"):
    try:
        datas += copy_metadata(pkg)
    except Exception as e:
        print(f"[spec] no metadata for {pkg}: {e}")

# collect_all() lists every submodule as a hidden import, including the ones
# excluded below on purpose; drop them here so the build log does not report
# them as "Hidden import … not found" errors.
_EXCLUDED_SUBPACKAGES = ("llama_cpp.server", "qfluentwidgets.multimedia")
hiddenimports = [h for h in hiddenimports
                 if not h.startswith(_EXCLUDED_SUBPACKAGES)]

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "pytest", "IPython", "notebook", "jupyter",
              "funasr", "modelscope", "jieba", "torchaudio", "kaldiio",
              "torch", "transformers", "tokenizers",
              # Optional imports nothing here uses, ~190 MB together:
              # diskcache (llama_cpp's cache) tries `import django` and
              # catches the failure; scipy.cluster.hierarchy -> matplotlib ->
              # pandas -> numba -> llvmlite is plotting/JIT never reached.
              "django", "psycopg", "psycopg_binary", "matplotlib",
              "mpl_toolkits", "pandas", "numba", "llvmlite",
              # Never imported at runtime, ~75 MB together (checked by running
              # transcription GPU + CPU, Hy-MT, captions zh/en, OCR and the GUI
              # inside the built app and listing sys.modules / loaded images):
              # llama_cpp.server (its OpenAI-style HTTP server) pulls fastapi /
              # uvicorn / starlette / pydantic / openai; huggingface_hub's
              # inference client, webhooks and tensorboard logger pull PIL /
              # aiohttp / tensorboardX; hf_xet is its optional download
              # backend (we download models ourselves); sherpa_onnx's keyword
              # spotter pulls pypinyin / soundfile; requests' optional
              # pyopenssl pulls cryptography; qfluentwidgets' acrylic label
              # pulls PIL / colorthief.
              "llama_cpp.server", "fastapi", "starlette", "uvicorn",
              "sse_starlette", "starlette_context", "pydantic",
              "pydantic_core", "pydantic_settings", "openai", "jiter",
              "uvloop", "watchfiles", "httptools", "websockets", "typer",
              "hf_xet", "PIL", "colorthief", "aiohttp", "tensorboardX",
              "google", "pypinyin", "soundfile", "_soundfile_data",
              "safetensors", "cryptography",
              # Qt modules the GUI never loads (QtPdf alone is 7 MB, and
              # QtMultimedia brings ~16 MB of FFmpeg).
              "PyQt6.QtMultimedia", "PyQt6.QtMultimediaWidgets",
              "PyQt6.QtNetwork", "PyQt6.QtPdf", "PyQt6.QtPdfWidgets",
              "qfluentwidgets.multimedia"],
    noarchive=False,
)

# Binaries the excludes above cannot reach, because they come from Qt plugin
# collection or collect_all rather than an import: the PDF image-format plugin
# (links QtPdf), the multimedia / FFmpeg / TLS / network plugins, and
# sherpa-onnx's C and C++ APIs (the Python binding links libonnxruntime only).
_DROP_BINARIES = ("QtPdf", "libqpdf", "QtMultimedia", "plugins/multimedia",
                  "Qt6/lib/libav", "Qt6/lib/libsw", "QtNetwork", "plugins/tls",
                  "plugins/networkinformation", "libsherpa-onnx-c-api",
                  "libsherpa-onnx-cxx-api")
a.binaries = [b for b in a.binaries
              if not any(p in b[0] for p in _DROP_BINARIES)]
a.datas = [d for d in a.datas
           if not any(p in d[0] for p in _DROP_BINARIES)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MeetingScribe",
    console=False,
    argv_emulation=False,
    target_arch="arm64",
    codesign_identity=None,
)

coll = COLLECT(exe, a.binaries, a.datas, name="MeetingScribe")

app = BUNDLE(
    coll,
    name="MeetingScribe.app",
    icon=str(ROOT / "packaging" / "MeetingScribe.icns")
    if (ROOT / "packaging" / "MeetingScribe.icns").exists() else None,
    bundle_identifier="app.meetingscribe.desktop",
    version=VERSION,
    info_plist={
        "CFBundleName": "MeetingScribe",
        "CFBundleDisplayName": "MeetingScribe",
        "CFBundleShortVersionString": VERSION,
        "CFBundleVersion": VERSION,
        "LSMinimumSystemVersion": "13.0",
        "NSHighResolutionCapable": True,
        # Without this key macOS denies microphone access outright — no
        # prompt is ever shown — and every recording is silent.
        "NSMicrophoneUsageDescription":
            "MeetingScribe 需要使用麦克风来录制会议音频。",
    },
)
