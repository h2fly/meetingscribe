"""Draw the MeetingScribe app icon and build packaging/MeetingScribe.icns.

    python3 packaging/make_icon.py

macOS style: a blue rounded tile (824 px on the 1024 grid, radius 185) with a
white microphone (recording) over two caption bars — the source line in solid
white, the translation shorter and translucent (live bilingual captions).
Drawn with QPainter so it needs nothing beyond PyQt6; `iconutil` (part of
macOS) packs the sizes into the .icns that MeetingScribe.spec picks up.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PyQt6.QtCore import Qt, QRectF, QPointF
from PyQt6.QtGui import (QGuiApplication, QImage, QPainter, QColor, QLinearGradient,
                         QPainterPath, QPen, QBrush, QRadialGradient)

HERE = Path(__file__).resolve().parent


def draw(out: Path) -> None:
    S = 1024
    img = QImage(S, S, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    
    # macOS icon grid: 824x824 squircle-ish rounded rect centred, radius ~185
    tile = QRectF(100, 100, 824, 824)
    R = 185
    # soft drop shadow
    for i, a in enumerate((10, 8, 6, 4, 3)):
        sh = QPainterPath(); sh.addRoundedRect(tile.adjusted(-i*2, i*3 + 4, i*2, i*5 + 10), R + i*2, R + i*2)
        p.fillPath(sh, QColor(0, 0, 0, a))
    path = QPainterPath(); path.addRoundedRect(tile, R, R)
    g = QLinearGradient(QPointF(0, 100), QPointF(0, 924))
    g.setColorAt(0.0, QColor("#3ea2ff"))
    g.setColorAt(1.0, QColor("#0a5fd8"))
    p.fillPath(path, QBrush(g))
    # top sheen
    p.save(); p.setClipPath(path)
    sheen = QRadialGradient(QPointF(512, 60), 700)
    sheen.setColorAt(0.0, QColor(255, 255, 255, 60)); sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
    p.fillRect(tile, QBrush(sheen)); p.restore()
    # hairline edge
    p.setPen(QPen(QColor(255, 255, 255, 40), 3)); p.setBrush(Qt.BrushStyle.NoBrush); p.drawPath(path)
    
    white = QColor(255, 255, 255)
    # --- microphone (upper centre) ---
    cx = 512
    cap = QRectF(cx - 78, 215, 156, 250)                       # capsule body
    capp = QPainterPath(); capp.addRoundedRect(cap, 78, 78)
    p.fillPath(capp, white)
    # grille slots on the capsule
    p.setPen(QPen(QColor("#1d78ea"), 14, cap=Qt.PenCapStyle.RoundCap))
    for y in (290, 330, 370):
        p.drawLine(QPointF(cx - 34, y), QPointF(cx + 34, y))
    # U-shaped holder
    pen = QPen(white, 30, cap=Qt.PenCapStyle.RoundCap, join=Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen); p.setBrush(Qt.BrushStyle.NoBrush)
    holder = QPainterPath()
    holder.moveTo(cx - 128, 360)
    holder.cubicTo(cx - 128, 535, cx + 128, 535, cx + 128, 360)
    p.drawPath(holder)
    p.drawLine(QPointF(cx, 492), QPointF(cx, 560))            # stem
    p.drawLine(QPointF(cx - 62, 560), QPointF(cx + 62, 560))  # base
    
    # --- two caption lines (source + translation) ---
    def bar(x, y, w, h, color):
        b = QPainterPath(); b.addRoundedRect(QRectF(x, y, w, h), h / 2, h / 2); p.fillPath(b, color)
    p.setPen(Qt.PenStyle.NoPen)
    bar(232, 650, 560, 64, white)                               # caption line 1
    bar(232, 750, 400, 64, QColor(255, 255, 255, 150))          # caption line 2 (translation)
    p.end()
    img.save(str(out))


def main() -> None:
    QGuiApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QGuiApplication(sys.argv[:1] + ["-platform", "offscreen"])  # noqa: F841
    with tempfile.TemporaryDirectory() as tmp:
        master = Path(tmp) / "icon-1024.png"
        draw(master)
        iconset = Path(tmp) / "MeetingScribe.iconset"
        iconset.mkdir()
        src = QImage(str(master))
        for size in (16, 32, 128, 256, 512):
            for scale in (1, 2):
                px = size * scale
                name = f"icon_{size}x{size}{'@2x' if scale == 2 else ''}.png"
                src.scaled(px, px, Qt.AspectRatioMode.KeepAspectRatio,
                           Qt.TransformationMode.SmoothTransformation).save(str(iconset / name))
        out = HERE / "MeetingScribe.icns"
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(out)], check=True)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
