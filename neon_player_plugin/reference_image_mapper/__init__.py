"""Reference Image Mapper 2D - Neon Player plugin (offline, flat reference images).

Thin adapter around the ``neon_rim`` processing engine (vendored next to this file by
``tools/install_plugin.py``). What it adds to Neon Player:

* settings: reference image (checked in the background when selected: a warning with advice
  appears above the buttons if the image is unlikely or risky to be found), which part of the
  recording to analyse (export window / between two events / whole recording), gaze/frame
  synchronisation, filling short gaps by tracking (export only), analysis
  resolution, validation video, heatmap palette / smoothing / opacity / background;
* two compact rows of buttons with a one-line status under them (start, stop and export as icons;
  "AOI" and "Review fixations" below them):
  - start ("Locate"): localizes the reference image in the selected part of the recording as a
    background job; progress is shown on the scene video (box hides ~15 s after the job
    ends; setting "Status on video"), the result (or the error) in a message when the
    job ends; partial results are kept;
  - stop: stops the running job (work done so far is kept and reused);
  - "AOI": the reference image with the mapped gaze of the current frame; AOIs are
    drawn and edited there (saved next to the image as ``<image name>.aois.json``) and the AOI
    statistics of the last export are shown in a table;
  - "Review fixations": a panel docked next to the video (tab beside the plugin settings; floats out and back in)
    lists doubtful frames and fixations of the export window; a reviewer accepts, rejects frame detections
    or places fixations by hand (logged next to the image in ``<image name>.corrections/``, applied by
    every export; plan item 5); timeline row "Review": one marker per item;
  - export (or Neon Player's "Export all"): mapped gaze/fixation CSVs, heatmaps, scanpath
    and validation images for the export window (frames not yet localized are localized
    first), honouring the gaze offset of the Gaze Data plugin;
* a "?" button next to every setting and a "Help" button in the plugin header; the texts
  are in ``neon_rim/help_texts.py`` (also ``docs/plugin_help.md``);
* scene overlay: projected outline of the reference image on localized frames, or the
  rejection reason;
* timeline row "Reference image localized".

No extra Python packages are required: numpy, pandas and OpenCV are part of Neon Player.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import textwrap
import threading
import time
import traceback
import typing as T
from dataclasses import replace
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QKeySequence, QPainter, QPalette, QPen, QPixmap, QPolygonF, QShortcut
from PySide6.QtWidgets import (QApplication, QColorDialog, QComboBox, QDockWidget, QFileDialog, QGridLayout, QHBoxLayout, QHeaderView,
                               QInputDialog, QLabel, QLineEdit, QMenu, QMessageBox, QProgressBar, QSizePolicy, QStyle,
                               QStyledItemDelegate, QStyleOptionViewItem, QTableWidget, QTableWidgetItem, QTextBrowser, QToolButton,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)
from qt_property_widgets.utilities import FilePath, property_params
from qt_property_widgets.widgets import DynamicComboWidget, PropertyWidget

from pupil_labs.neon_player import Plugin, ProgressUpdate

try:  # global (all recordings) settings; File > Global settings
    from pupil_labs.neon_player import GlobalPluginProperties
except ImportError:  # pragma: no cover - older Neon Player: the reviewer's name is asked once per session
    GlobalPluginProperties = None

try:  # vendored copy (installed plugin)
    from .neon_rim import pipeline as rim_pipeline
    from .neon_rim.aoi import COLORS, aoi_path, contains, grid_aois, load_aois, parse_grid, polygon_area, rectangle, save_aois, unique_name
    from .neon_rim.camera import CameraModel
    from .neon_rim.checker import GOOD, check_file
    from .neon_rim.config import HeatmapConfig, LocalizerConfig, MapperConfig, MappingConfig, TrackingConfig, config_hash
    from .neon_rim.config import HEATMAP_PALETTES, QUALITY_LEVELS
    from .neon_rim.help_texts import DOCS, HELP, help_markdown
    from .neon_rim.localization import LOCALIZED, REJECTED, TRACKED, FrameLocalizer, ReferenceModel
    from .neon_rim.mapping import MANUAL, MAPPED, NOT_PROCESSED, LocalizationTable, map_points
    from .neon_rim.review import REASONS, ReviewSession, corrections_path
except ImportError:  # development: neon_rim installed as a package
    from neon_rim import pipeline as rim_pipeline
    from neon_rim.aoi import COLORS, aoi_path, contains, grid_aois, load_aois, parse_grid, polygon_area, rectangle, save_aois, unique_name
    from neon_rim.camera import CameraModel
    from neon_rim.checker import GOOD, check_file
    from neon_rim.config import HeatmapConfig, LocalizerConfig, MapperConfig, MappingConfig, TrackingConfig, config_hash
    from neon_rim.config import HEATMAP_PALETTES, QUALITY_LEVELS
    from neon_rim.help_texts import DOCS, HELP, help_markdown
    from neon_rim.localization import LOCALIZED, REJECTED, TRACKED, FrameLocalizer, ReferenceModel
    from neon_rim.mapping import MANUAL, MAPPED, NOT_PROCESSED, LocalizationTable, map_points
    from neon_rim.review import REASONS, ReviewSession, corrections_path

logger = logging.getLogger(__name__)
TIMELINE_ROW = "Reference image localized"
REVIEW_COLOUR = "#8f4fd1"  # frames rejected and fixations placed in review (as in report.html and the validation views)
CROP_PX = 180  # review: scene square around the gaze (scene px, shown 1:1 over the picture's corner)
REVIEW_ROW = "Review"  # timeline row: one marker per review item
# review list and timeline row, as on the design canvas (tier 5 = corrected earlier, no longer doubtful)
TIER_COLOURS = {1: "#ff9a52", 2: "#ffd166", 3: "#5aa9ff", 4: "#c3a6ff", 5: "#9a9ca3"}
# review list: groups by what to do, in this order (key: tier, "re-check" or "done"): title, description, colour
GROUPS = {"re-check": ("Re-check", "the automatic result changed", "#ffb27a"),
          1: ("Place by hand", "not mapped, picture found nearby", TIER_COLOURS[1]),
          2: ("Check the outline", "weak detection", TIER_COLOURS[2]),
          3: ("Check the position", "hidden or spread out", TIER_COLOURS[3]),
          4: ("Check the frames", "doubtful frames", TIER_COLOURS[4]),
          5: ("Corrected earlier", "no longer doubtful", TIER_COLOURS[5]),
          "done": ("Done", "placed, accepted or rejected", "#9a9ca3")}
STATE_COLOURS = {"placed": "#b98cff", "accepted": "#7fa8ff", "cannot place": "#b5b7bd", "rejected": "#ff8f8f",
                 "frames rejected": "#ff8f8f", "re-check": "#ffb27a"}
STATUS_FILE = "job_status.json"
STATUS_SECONDS = 15  # the status box on the video hides this long after the last message (no job running)
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)"
# Long texts in the settings panel are wrapped at this many characters (fits the narrowest panel, 380 px),
# not by Qt's word wrap: Neon Player sizes the plugin form by its height at its preferred (wider) width, so
# Qt-wrapped text that needed one line more at the real width squeezed the whole form (checked offscreen).
WRAP_CHARS = 40


MAX_CORES = max(1, os.cpu_count() or 1)


class SyncMethod(Enum):
    Interpolate = "interpolate"
    Nearest = "nearest"
    Backward = "backward"


class AnalysisRange(Enum):
    ExportWindow = "export_window"  # Neon Player's trim marks
    BetweenEvents = "between_events"
    WholeRecording = "whole_recording"


# --------------------------------------------------------------------- helpers
def outline_segments(points: np.ndarray) -> list[np.ndarray]:
    """Split a polyline at non-finite points (parts outside the lens model)."""
    segs, cur = [], []
    for p in np.asarray(points, dtype=float):
        if np.isfinite(p).all():
            cur.append(p)
        else:
            if len(cur) > 1:
                segs.append(np.array(cur))
            cur = []
    if len(cur) > 1:
        segs.append(np.array(cur))
    return segs


def draw_overlay(painter: QPainter, status: str, outline: np.ndarray | None) -> None:
    """Scene overlay: outline of the localized reference, or the rejection reason."""
    if status == LOCALIZED and outline is not None:
        for seg in outline_segments(outline):
            poly = QPolygonF([QPointF(float(x), float(y)) for x, y in seg])
            painter.setPen(QPen(QColor(255, 255, 255, 220), 9))
            painter.drawPolyline(poly)
            painter.setPen(QPen(QColor("#0ca30c"), 5))
            painter.drawPolyline(poly)
        return
    if status in ("", NOT_PROCESSED):
        return
    font = QFont()
    font.setPointSize(26)
    font.setBold(True)
    painter.setFont(font)
    painter.setPen(QPen(QColor("#d03b3b"), 3))
    painter.drawText(QPointF(40, 80), f"✕ reference image not localized ({status})")


def draw_status(painter: QPainter, text: str, width: int, height: int) -> None:
    """Status box (job progress / last result) at the bottom of the scene video."""
    if not text:
        return
    font = QFont()
    font.setPointSize(20)
    painter.setFont(font)
    lines = text.splitlines()
    fm = painter.fontMetrics()
    h = fm.height() * len(lines) + 24
    w = min(width - 40, max(fm.horizontalAdvance(line) for line in lines) + 32)
    rect = QRectF(20, height - h - 20, w, h)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(255, 255, 255, 225))
    painter.drawRoundedRect(rect, 10, 10)
    painter.setPen(QPen(QColor("#0b0b0b"), 1))
    for k, line in enumerate(lines):
        painter.drawText(QPointF(rect.left() + 16, rect.top() + 12 + fm.ascent() + k * fm.height()), line)


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60} min {seconds % 60:02d} s" if seconds >= 60 else f"{seconds} s"


def summarize_table(table: LocalizationTable, frame_range: tuple[int, int]) -> dict:
    a, b = frame_range
    st = table.status[a:b]
    st = st[st != NOT_PROCESSED]
    reasons: dict[str, int] = {}
    for s in st:
        if s != LOCALIZED:
            reasons[str(s)] = reasons.get(str(s), 0) + 1
    n, n_loc = len(st), int((st == LOCALIZED).sum())
    inl = table.metrics["inliers"].to_numpy()[a:b]
    inl = inl[np.isfinite(inl)]
    return {"frames": n, "localized": n_loc, "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
            "max_inliers": int(inl.max()) if len(inl) else 0}


def summary_text(summary: dict, min_inliers: int) -> str:
    n, k = summary.get("frames", 0), summary.get("localized", 0)
    if n == 0:
        return "No frames were analysed."
    pct = 100.0 * k / n
    text = f"Reference image found in {k:,} of {n:,} analysed frames ({pct:.1f} %)."
    if summary.get("reasons"):
        top = ", ".join(f"{r} ({c:,})" for r, c in list(summary["reasons"].items())[:3])
        text += f"\nMost frequent reasons for rejection: {top}."
    if pct < 5:
        text += (
            f"\n\nThe best frame had {summary.get('max_inliers', 0)} consistent feature matches "
            f"(at least {min_inliers} are required). This usually means the reference image does not "
            "match what the scene camera sees as one flat surface: a 3D display or shelf, a reference "
            "photo taken from an angle, repeated identical products, or a low-resolution reference. "
            "See docs/method.md, section 'Limitations'."
        )
    return text


class AOICanvas(QWidget):
    """The reference image with its AOIs and the mapped gaze; AOIs are drawn and edited with the mouse.

    Modes: "" = pointer: click an AOI to select it, drag it to move it, drag a corner of the selected AOI to
    reshape it; "rectangle" = drag; "polygon" = click corners, close with a double-click, Enter or a click
    on the first corner (Esc cancels); "review" = a click places the fixation under review (signal ``placed``).
    Zoom: pinch or Cmd/Ctrl + scroll around the pointer; scrolling pans a zoomed image; ``fit`` shows all.
    """

    edited = Signal()  # AOIs changed (the view saves them)
    selection_changed = Signal(int)
    placed = Signal(float, float)  # review mode: clicked position, reference px

    def __init__(self, image: QImage, aois: list[dict]) -> None:
        super().__init__()
        self.image, self.aois = image, aois
        self.mode, self.selected = "", -1
        self.draft: list[list[float]] = []  # corners being drawn, reference px
        self.gaze = np.zeros((0, 2))
        self._drag: int | None = None  # corner of the selected AOI being moved
        self._move: list | None = None  # moving the selected AOI: [press position, its points at the press, moved?]
        self._mouse: QPointF | None = None
        self.zoom, self.center = 1.0, None  # center: reference px in the middle of the widget (None = image centre)
        self.marks: dict = {}  # review: "samples" (n x 2), "auto", "placed" ((x, y) or None), reference px
        self.avoid: list[QRectF] = []  # review: areas covered by overlays (zoom buttons, scene square), widget px
        self.drawn: dict[str, QPointF] = {}  # where the rings were drawn last ("auto", "placed", "gaze"), widget px
        self.setMinimumSize(320, 320)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def _fit(self) -> tuple[float, float, float]:  # scale, x/y offset of the image in the widget
        iw, ih = self.image.width(), self.image.height()
        s = min(self.width() / iw, self.height() / ih) * self.zoom
        cx, cy = self.center if self.center is not None else ((iw - 1) / 2, (ih - 1) / 2)
        return s, self.width() / 2 - (cx + 0.5) * s, self.height() / 2 - (cy + 0.5) * s

    def zoom_at(self, pos: QPointF, factor: float) -> None:
        """Zoom by ``factor``; the image point under ``pos`` stays where it is."""
        s, ox, oy = self._fit()
        x, y = (pos.x() - ox) / s - 0.5, (pos.y() - oy) / s - 0.5
        old, self.zoom = self.zoom, float(np.clip(self.zoom * factor, 1.0, 40.0))
        s2 = s / old * self.zoom
        self.center = None if self.zoom == 1.0 else (x - (pos.x() - self.width() / 2) / s2, y - (pos.y() - self.height() / 2) / s2)
        self.update()

    def look_at(self, x: float, y: float, zoom: float) -> None:
        self.zoom, self.center = max(1.0, float(zoom)), (float(x), float(y))
        self.update()

    def fit(self) -> None:
        self.zoom, self.center = 1.0, None
        self.update()

    def wheelEvent(self, event: object) -> None:
        d, px = event.angleDelta(), event.pixelDelta()
        if event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier):
            self.zoom_at(event.position(), 1.0015 ** (d.y() or px.y()))  # one wheel notch (120) = x1.2
        elif self.zoom > 1.0:  # pan
            dx, dy = (px.x(), px.y()) if not px.isNull() else (d.x() / 2, d.y() / 2)
            s, ox, oy = self._fit()
            cx, cy = self.center
            self.center = (cx - dx / s, cy - dy / s)
            self.update()

    def event(self, event: object) -> bool:
        if event.type() == QEvent.Type.NativeGesture and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
            self.zoom_at(event.position(), 1.0 + event.value())  # trackpad pinch
            return True
        return super().event(event)

    def to_ref(self, pos: QPointF) -> list[float]:  # clamped to the image area
        s, ox, oy = self._fit()
        w, h = self.image.width(), self.image.height()
        return [min(w - 0.5, max(-0.5, (pos.x() - ox) / s - 0.5)), min(h - 0.5, max(-0.5, (pos.y() - oy) / s - 0.5))]

    def to_widget(self, x: float, y: float) -> QPointF:
        s, ox, oy = self._fit()
        return QPointF(ox + (x + 0.5) * s, oy + (y + 0.5) * s)

    def select(self, i: int) -> None:
        if i != self.selected:
            self.selected = i
            self.selection_changed.emit(i)
        self.update()

    def add(self, aoi: dict) -> None:
        aoi.update(name=unique_name(f"AOI {len(self.aois) + 1}", [a["name"] for a in self.aois]), color=COLORS[len(self.aois) % len(COLORS)])
        self.aois.append(aoi)
        self.select(len(self.aois) - 1)
        self.edited.emit()

    def finish_polygon(self) -> None:
        pts, self.draft = self.draft, []
        if len(pts) >= 3 and polygon_area(pts) > 0:
            self.add({"shape": "polygon", "points": pts})
        self.update()

    def _corner_at(self, pos: QPointF) -> int | None:
        if 0 <= self.selected < len(self.aois):
            for k, (x, y) in enumerate(self.aois[self.selected]["points"]):
                q = self.to_widget(x, y)
                if abs(q.x() - pos.x()) <= 6 and abs(q.y() - pos.y()) <= 6:
                    return k
        return None

    def mousePressEvent(self, event: object) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        pt = self.to_ref(pos)
        if self.mode == "review":
            self.placed.emit(*pt)
            return
        if self.mode == "rectangle":
            self.draft = [pt, pt]
        elif self.mode == "polygon":
            first = self.to_widget(*self.draft[0]) if self.draft else None
            if len(self.draft) >= 3 and abs(first.x() - pos.x()) <= 8 and abs(first.y() - pos.y()) <= 8:
                self.finish_polygon()
                return
            self.draft.append(pt)
        else:
            self._drag = self._corner_at(pos)
            if self._drag is None:
                hits = [i for i, a in enumerate(self.aois) if contains(a["points"], [pt[0]], [pt[1]])[0]]
                # where AOIs overlap the selected one stays selected; otherwise the one drawn last (on top)
                self.select(self.selected if self.selected in hits else hits[-1] if hits else -1)
                if hits:
                    self._move = [pos, np.array(self.aois[self.selected]["points"], dtype=float), False]
        self.update()

    def mouseMoveEvent(self, event: object) -> None:
        self._mouse = event.position()
        pt = self.to_ref(self._mouse)
        if self.mode == "rectangle" and self.draft:
            self.draft[1] = pt
        elif self._drag is not None:
            a = self.aois[self.selected]
            if a["shape"] == "rectangle":  # the opposite corner stays where it is
                new = rectangle("", *a["points"][(self._drag + 2) % 4], *pt)["points"]
            else:
                new = [list(p) for p in a["points"]]
                new[self._drag] = pt
            if polygon_area(new) >= 1:  # never collapses to zero area
                a["points"] = new
                self._drag = int(np.argmin([np.hypot(x - pt[0], y - pt[1]) for x, y in new]))
        elif self._move is not None:
            start, orig, moved = self._move
            s = self._fit()[0]
            d = np.array([self._mouse.x() - start.x(), self._mouse.y() - start.y()]) / s
            if moved or np.abs(d).max() * s > 3:  # a click is not a move
                size = np.array([self.image.width(), self.image.height()])
                lo, hi = np.minimum(0, -0.5 - orig.min(axis=0)), np.maximum(0, size - 0.5 - orig.max(axis=0))  # stays on the image
                self.aois[self.selected]["points"] = (orig + np.clip(d, lo, hi)).tolist()
                self._move[2] = True
        self.update()

    def mouseReleaseEvent(self, event: object) -> None:
        if self._drag is not None or self._move is not None:
            self.mouseMoveEvent(event)  # the release position is the final one
        if self.mode == "rectangle" and len(self.draft) == 2:
            self.draft[1] = self.to_ref(event.position())
            (x0, y0), (x1, y1) = self.draft
            self.draft = []
            s = self._fit()[0]
            if abs(x1 - x0) * s >= 4 and abs(y1 - y0) * s >= 4:  # not a click
                self.add(rectangle("", x0, y0, x1, y1))
        elif self._drag is not None:
            self._drag = None
            self.edited.emit()
        elif self._move is not None:
            moved, self._move = self._move[2], None
            if moved:
                self.edited.emit()
        self.update()

    def mouseDoubleClickEvent(self, event: object) -> None:
        if self.mode == "polygon":
            last = self.to_widget(*self.draft[-1]) if self.draft else None
            pos = event.position()
            if last is None or abs(last.x() - pos.x()) + abs(last.y() - pos.y()) > 3:  # not already added by a press
                self.draft.append(self.to_ref(pos))
            self.finish_polygon()

    def keyPressEvent(self, event: object) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.draft = []
            self.update()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish_polygon()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event: object) -> None:  # noqa: ARG002
        s, ox, oy = self._fit()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(QRectF(ox, oy, self.image.width() * s, self.image.height() * s), self.image)
        for i, a in enumerate(self.aois):
            poly = QPolygonF([self.to_widget(x, y) for x, y in a["points"]])
            c, fill = QColor(a["color"]), QColor(a["color"])
            fill.setAlpha(70 if i == self.selected else 25)
            p.setBrush(fill)
            p.setPen(QPen(QColor("white"), 4))
            p.drawPolygon(poly)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(c, 3 if i == self.selected else 2))
            p.drawPolygon(poly)
            # name on a light label: readable on dark parts of the image (user screenshot)
            corner, fm = poly.boundingRect().topLeft(), p.fontMetrics()
            label = QRectF(corner.x() + 4, corner.y() + 4, fm.horizontalAdvance(a["name"]) + 10, fm.height() + 4)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 225))
            p.drawRoundedRect(label, 3, 3)
            p.setPen(QPen(QColor("#0b0b0b")))
            p.drawText(label, Qt.AlignmentFlag.AlignCenter, a["name"])
            if i == self.selected:
                for q in poly:
                    p.fillRect(QRectF(q.x() - 4, q.y() - 4, 8, 8), c)
        if self.draft:
            pts = [self.to_widget(x, y) for x, y in self.draft]
            p.setPen(QPen(QColor("#eb6834"), 2, Qt.PenStyle.DashLine))
            if self.mode == "rectangle":
                p.drawRect(QRectF(pts[0], pts[1]))
            else:
                p.drawPolyline(QPolygonF(pts + ([self._mouse] if self._mouse is not None else [])))
        self._paint_marks(p)
        p.end()

    def _ring(self, p: QPainter, x: float, y: float, colour: str, r: float = 16.0,
              dash: Qt.PenStyle = Qt.PenStyle.SolidLine) -> QPointF:
        """A ring at reference point (x, y). Outside the visible area it is drawn smaller at the edge with an arrow
        pointing to where it is (the picture stays where it is: no zooming out to far-away gaze). Returns its centre."""
        c, m = self.to_widget(x, y), r + 8
        e = QPointF(min(max(c.x(), m), self.width() - m), min(max(c.y(), m), self.height() - m))
        if e != c:
            d = np.array([c.x() - e.x(), c.y() - e.y()])
            d /= np.hypot(*d)
            r = 9.0
            for a in self.avoid:  # not under the zoom buttons or the scene square: the nearest free place beside them
                g = a.adjusted(-r - 14, -r - 14, r + 14, r + 14)
                if g.contains(e):
                    free = [q for q in (QPointF(e.x(), g.top()), QPointF(e.x(), g.bottom()), QPointF(g.left(), e.y()),
                                        QPointF(g.right(), e.y())) if m <= q.x() <= self.width() - m and m <= q.y() <= self.height() - m]
                    e = min(free, key=lambda q: abs(q.x() - e.x()) + abs(q.y() - e.y()), default=e)
            c = e
            base, n = c + QPointF(*(d * (r + 3))), QPointF(-d[1] * 5, d[0] * 5)
            p.setPen(QPen(QColor("white"), 1))
            p.setBrush(QColor(colour))
            p.drawPolygon(QPolygonF([c + QPointF(*(d * (r + 11))), base + n, base - n]))
            p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("white"), 6))
        p.drawEllipse(c, r, r)
        p.setPen(QPen(QColor(colour), 3, dash))
        p.drawEllipse(c, r, r)
        return c

    def _paint_marks(self, p: QPainter) -> None:
        """The current frame's gaze (orange ring) and, in review: the fixation's automatically mapped samples (dots), its
        automatic position (blue ring) and the position placed by hand (dashed violet ring)."""
        m, self.drawn = self.marks, {}
        if self.mode == "review":  # where the picture ends: gaze outside it is drawn around it
            s, ox, oy = self._fit()
            p.setPen(QPen(QColor(255, 255, 255, 90), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)  # the AOI labels leave a white brush: it whitened the whole picture
            p.drawRect(QRectF(ox, oy, self.image.width() * s, self.image.height() * s))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(42, 120, 214, 160))
        for x, y in np.asarray(m.get("samples", np.zeros((0, 2))), dtype=float).reshape(-1, 2):
            if np.isfinite(x) and np.isfinite(y):
                p.drawEllipse(self.to_widget(x, y), 2.5, 2.5)  # outside the widget: not drawn (the ring's arrow shows the way)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for key, colour, dash in (("auto", "#2a78d6", Qt.PenStyle.SolidLine), ("placed", REVIEW_COLOUR, Qt.PenStyle.DashLine)):
            if m.get(key) is not None:
                self.drawn[key] = self._ring(p, *m[key], colour, dash=dash)
        for x, y in np.asarray(self.gaze, dtype=float).reshape(-1, 2):
            if np.isfinite(x) and np.isfinite(y):
                self.drawn["gaze"] = self._ring(p, x, y, "#eb6834", 12.0)


class NameDelegate(QStyledItemDelegate):
    """AOI name editor that is readable in Neon Player's dark theme: its 20-px cell padding left the
    editor 0 px high, with grey text on a dark background (found by the user; reproduced offscreen)."""

    def createEditor(self, parent: QWidget, option: object, index: object) -> QWidget:
        editor = super().createEditor(parent, option, index)
        editor.setStyleSheet("background: #ffffff; color: #0b0b0b; border: 2px solid #2a78d6; padding: 0 4px;"
                             " selection-background-color: #2a78d6; selection-color: #ffffff;")
        return editor

    def updateEditorGeometry(self, editor: QWidget, option: object, index: object) -> None:  # noqa: ARG002
        editor.setGeometry(option.rect)  # the whole cell, not the padded text area


class ReferenceView(QWidget):
    """Reference image with the mapped gaze of the current frame, AOI editor and AOI statistics table.

    AOIs are saved at every change to ``aoi_file`` (``<image name>.aois.json`` next to the image). The review of the
    mapping has its own panel (:class:`ReviewPanel`).
    """

    COLUMNS = ("", "AOI", "Fixations", "First fix. [s]", "Fixation [s]", "Dwell [s]", "% exposure")  # "": colour
    STATS = ("fixations", "time to first fixation [ms]", "total fixation duration [ms]", "gaze dwell [ms]", "dwell share of exposure")

    def __init__(self, reference_bgr: np.ndarray, aoi_file: Path | None = None, sha256: str = "", image_file: str = "") -> None:
        super().__init__()
        self.setWindowTitle("Reference Image Mapper 2D - AOI")
        rgb = np.ascontiguousarray(reference_bgr[:, :, ::-1])
        h, w = rgb.shape[:2]
        self._ref = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.aoi_file, self._sha, self._image_file = aoi_file, sha256, image_file
        self.aois: list[dict] = []
        self._blocked = ""  # the AOI file could not be read: never overwrite it
        self._saved = ""
        self._stats: pd.DataFrame | None = None
        self._stats_note, self._edited_since_stats = "", False
        if aoi_file is not None and Path(aoi_file).is_file():
            try:
                self.aois = load_aois(aoi_file, w, h)[0]
            except ValueError as exc:
                self._blocked = f"{exc}. Fix or delete that file; until then AOI changes are not saved."
        self.canvas = AOICanvas(self._ref, self.aois)
        self.canvas.edited.connect(self._on_edited)
        self.canvas.selection_changed.connect(self._select_row)

        tools = QHBoxLayout()
        self.mode_buttons: dict[str, QToolButton] = {}
        for text, mode, tip in (("Pointer", "", "Select an AOI, drag it to move it, drag a corner to reshape it (key V)"),
                                ("Rectangle", "rectangle", "Drag on the image to draw a rectangle"),
                                ("Polygon", "polygon", "Click the corners; double-click, Enter or click the first corner to close; Esc cancels")):
            b = QToolButton()
            b.setText(text)
            b.setAccessibleName(text)
            if text == "Pointer":  # the mouse pointer as its icon (user, 2026-11-29)
                b.setIcon(button_icon("pointer"))
                b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            b.setCheckable(True)
            b.setStyleSheet("QToolButton:checked { background: #2a78d6; color: #ffffff; }")  # active tool, also in the dark theme
            b.setToolTip(tip)
            b.toggled.connect(lambda on, m=mode: self.set_mode(m if on else ""))
            tools.addWidget(b)
            self.mode_buttons[mode] = b
        self.buttons: dict[str, QToolButton] = {}
        for text, fn, tip in (("Grid", self._ask_grid, "Add rows x columns of equal cells"),
                              ("Import", self._ask_import, "Add the AOIs of another AOI file (same image size)"),
                              ("Colour", self._ask_color, "Colour of the selected AOI"),
                              ("Delete", self.delete_selected, "Delete the selected AOI (delete key)")):
            b = QToolButton()
            b.setText(text)
            b.setAccessibleName(text)
            if text == "Delete":  # a bin as its icon
                b.setIcon(button_icon("delete"))
                b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: f())
            tools.addWidget(b)
            self.buttons[text] = b
        tools.addStretch(1)
        tools.addWidget(help_button("aois"))
        # window shortcuts; while a name or a note is being typed the text field gets these keys instead
        for key, fn in (("V", lambda: self.set_mode("")), ("Delete", self.delete_selected), ("Backspace", self.delete_selected)):
            QShortcut(QKeySequence(key), self).activated.connect(fn)

        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setItemDelegateForColumn(1, NameDelegate(self.table))
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        self.table.cellClicked.connect(lambda row, col: col == 0 and (self.canvas.select(row), self._ask_color()))
        self.table.itemChanged.connect(self._renamed)
        self.table.itemSelectionChanged.connect(self._table_selected)
        self._status = QLabel("")
        self._note = QLabel("")
        self._note.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.addLayout(tools)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self._status)
        lay.addWidget(self.table)
        lay.addWidget(self._note)
        self.resize(640, 900)
        self.set_mode("")
        self._fill_table()

    # ---------------------------------------------------------- gaze display
    def update_view(self, points_ref: np.ndarray, status_text: str) -> None:
        self.canvas.gaze = points_ref
        self.canvas.update()
        self._status.setText(status_text)

    # ------------------------------------------------------------ AOI editing
    def set_mode(self, mode: str) -> None:
        self.canvas.mode, self.canvas.draft = mode, []
        for m, b in self.mode_buttons.items():
            b.blockSignals(True)
            b.setChecked(m == mode)
            b.blockSignals(False)
        self.canvas.setCursor(Qt.CursorShape.CrossCursor if mode else Qt.CursorShape.ArrowCursor)
        self.canvas.update()

    def delete_selected(self) -> None:
        i = self.canvas.selected
        if 0 <= i < len(self.aois):
            del self.aois[i]
            self.canvas.select(-1)
            self._on_edited()

    def add_grid(self, rows: int, cols: int) -> None:
        for a in grid_aois(self._ref.width(), self._ref.height(), rows, cols):
            a["name"] = unique_name(a["name"], [b["name"] for b in self.aois])
            self.aois.append(a)
        self._on_edited()

    def import_file(self, path: str | Path) -> int:
        """Add the AOIs of an AOI file made for an image of the same size (names made unique)."""
        new = load_aois(path, self._ref.width(), self._ref.height())[0]
        for a in new:
            a["name"] = unique_name(a["name"], [b["name"] for b in self.aois])
            self.aois.append(a)
        self._on_edited()
        return len(new)

    def set_color(self, i: int, color: str) -> None:
        self.aois[i]["color"] = QColor(color).name()
        self._on_edited()

    def _ask_grid(self) -> None:
        text, ok = QInputDialog.getText(self, "AOI grid", "Rows x columns, e.g. 3x3 (cells r1c1, r1c2, ...):", text="3x3")
        if ok:
            try:
                self.add_grid(*parse_grid(text))
            except ValueError as exc:
                QMessageBox.warning(self, "AOI grid", str(exc))

    def _ask_import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import AOIs", "", "AOI files (*.aois.json *.json)")
        if path:
            try:
                self.import_file(path)
            except ValueError as exc:
                QMessageBox.warning(self, "Import AOIs", str(exc))

    def _ask_color(self) -> None:
        i = self.canvas.selected
        if not 0 <= i < len(self.aois):
            QMessageBox.information(self, "AOI colour", "Select an AOI first (click it or its row in the table).")
            return
        c = QColorDialog.getColor(QColor(self.aois[i]["color"]), self, f"Colour of '{self.aois[i]['name']}'")
        if c.isValid():
            self.set_color(i, c.name())

    def row_menu(self, row: int) -> QMenu:
        """Right-click menu of a table row (the row's AOI gets selected)."""
        self.canvas.select(row)
        menu = QMenu(self)
        menu.addAction("Rename").triggered.connect(lambda *_: self.table.editItem(self.table.item(row, 1)))
        menu.addAction("Colour...").triggered.connect(lambda *_: self._ask_color())
        menu.addAction("Delete").triggered.connect(lambda *_: self.delete_selected())
        return menu

    def _table_menu(self, pos: object) -> None:
        row = self.table.rowAt(pos.y())
        if row >= 0:
            self.row_menu(row).exec(self.table.viewport().mapToGlobal(pos))

    def _renamed(self, item: QTableWidgetItem) -> None:
        i = item.row()
        if item.column() != 1 or not 0 <= i < len(self.aois):
            return
        others = [a["name"] for k, a in enumerate(self.aois) if k != i]
        self.aois[i]["name"] = unique_name(item.text(), others) if item.text().strip() else self.aois[i]["name"]
        self._on_edited()

    def _select_row(self, i: int) -> None:
        self.table.blockSignals(True)
        self.table.clearSelection()
        if i >= 0:
            self.table.selectRow(i)
        self.table.blockSignals(False)

    def _table_selected(self) -> None:
        rows = sorted({ix.row() for ix in self.table.selectedIndexes()})
        self.canvas.select(rows[0] if rows else -1)

    def _on_edited(self) -> None:
        self._edited_since_stats = self._stats is not None
        if self.aoi_file is not None and not self._blocked:
            try:
                save_aois(self.aoi_file, self.aois, self._ref.width(), self._ref.height(), self._sha, self._image_file)
                self._saved = f"AOIs saved to {Path(self.aoi_file).name} (next to the reference image)."
            except (OSError, ValueError) as exc:
                self._saved = f"AOIs NOT saved: {exc}"
        self._fill_table()
        self.canvas.update()

    # ------------------------------------------------------------- statistics
    def set_stats(self, metrics: pd.DataFrame | None, note: str = "") -> None:
        """Show ``aoi_metrics.csv`` of an export in the table (matched by AOI name)."""
        self._stats, self._stats_note, self._edited_since_stats = metrics, note, False
        self._fill_table()

    def _fill_table(self) -> None:
        stats = {} if self._stats is None else {r["aoi"]: r for r in self._stats.to_dict("records")}
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.aois))
        for i, a in enumerate(self.aois):
            swatch = QPixmap(14, 14)
            swatch.fill(QColor(a["color"]))
            colour = QTableWidgetItem(QIcon(swatch), "")
            colour.setFlags(colour.flags() & ~Qt.ItemFlag.ItemIsEditable)
            colour.setToolTip("Click to change the colour")
            self.table.setItem(i, 0, colour)
            self.table.setItem(i, 1, QTableWidgetItem(a["name"]))  # editable: double-click to rename
            r = stats.get(a["name"], {})
            for c, key in enumerate(self.STATS, start=2):
                v = r.get(key)
                text = "-" if v is None or pd.isna(v) else str(int(v)) if key == "fixations" else \
                    f"{100 * v:.1f}" if key.startswith("dwell share") else f"{v / 1000:.2f}"
                cell = QTableWidgetItem(text)
                cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, c, cell)
        self.table.blockSignals(False)
        self._select_row(self.canvas.selected)
        if self._blocked:
            note = f"AOI file not read: {self._blocked}"
        elif self._stats is None:
            note = "AOI statistics appear here after Export (export window). Draw AOIs with Rectangle / Polygon."
        else:
            note = self._stats_note + (" AOIs were edited since: export again to update the numbers." if self._edited_since_stats else "")
        self._note.setText("\n".join(x for x in (note, self._saved) if x))


# ---------------------------------------------------------------------- review
def dot_icon(colour: str) -> QIcon:
    """A coloured dot (review list: the group's colour, as on the timeline row)."""
    pm = QPixmap(12, 12)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(colour))
    p.drawEllipse(QRectF(2, 2, 8, 8))
    p.end()
    return QIcon(pm)


def plain_why(why: str) -> str:
    """The list's second line in words, e.g. 'not_localized, inside a 1.5 s gap between localized frames' ->
    'picture not found for 1.5 s around it' (other reasons are kept as they are)."""
    for pattern, text in ((r"(\w+), inside a ([\d.]+) s gap between localized frames$", "picture not found for {} s around it"),
                          (r"(\w+), reference localized ([\d.]+) s away$", "picture found {} s away")):
        m = re.match(pattern, why)
        if m:
            return ("partly mapped; " if m.group(1) == "partially_mapped" else "") + text.format(m.group(2))
    return why


class TwoLineDelegate(QStyledItemDelegate):
    """Review list: an item's name and time on the first line, its reason dimmer on the second; a group title in bold
    with its description dimmer after it ("title\\tdescription"). Long text is cut with "..." to fit."""

    def paint(self, painter: QPainter, option: object, index: object) -> None:
        text = str(index.data() or "")
        if "\n" not in text and "\t" not in text:
            super().paint(painter, option, index)
            return
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        style = opt.widget.style() if opt.widget is not None else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)  # background, selection, icon
        r = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, opt, opt.widget)
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        fg = index.data(Qt.ItemDataRole.ForegroundRole)
        colour = QColor(fg.color() if hasattr(fg, "color") else fg) if fg is not None and not selected else \
            opt.palette.color(QPalette.ColorRole.HighlightedText if selected else QPalette.ColorRole.Text)
        align = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        painter.save()
        if "\t" in text:  # group title
            title, desc = text.split("\t", 1)
            bold = QFont(opt.font)
            bold.setBold(True)
            painter.setFont(bold)
            painter.setPen(colour)
            width = min(r.width(), painter.fontMetrics().horizontalAdvance(title))
            painter.drawText(QRect(r.left(), r.top(), width, r.height()), align, title)
            painter.setFont(opt.font)
            dim = QColor(colour)
            dim.setAlpha(160)
            painter.setPen(dim)
            rest = QRect(r.left() + width + 10, r.top(), max(0, r.width() - width - 10), r.height())
            painter.drawText(rest, align, opt.fontMetrics.elidedText(desc, Qt.TextElideMode.ElideRight, rest.width()))
        else:
            lines = text.split("\n", 1)
            fm, h = opt.fontMetrics, opt.fontMetrics.height()
            top = r.top() + (r.height() - 2 * h) // 2
            for i, line in enumerate(lines):
                c = QColor(colour)
                c.setAlpha(255 if i == 0 else 160)
                painter.setPen(c)
                painter.drawText(QRect(r.left(), top + i * h, r.width(), h), align, fm.elidedText(line, Qt.TextElideMode.ElideRight, r.width()))
        painter.restore()


class ReviewPanel(QWidget):
    """Review of the export window (development plan 5), docked next to the scene video or floating.

    Layout: the user's own edit of "Idea 1" on the design canvas (2026-11-28): the item under review and the progress, one
    line that says what to do, the reference image (click = place the fixation) with a 1:1 square of the scene around
    the gaze, and the list grouped by what to do (only the current group open; finished items in "Done"). No buttons for
    the decisions: click, C, A, R / Shift+R, Cmd+Z and N / Shift+N, plus a check mark (accept) and, for frames, a cross
    (reject them) at the right end of the selected row; every item shows the whole picture (gaze outside it: drawn around it or as an
    arrow at the edge; user feedback 2026-11-28: zooming to each item jumped and hid the picture); the reasons written to the log are filled in
    (``reasons``). ``set_session`` gets a :class:`ReviewSession` from the plugin; the session logs every action at once.
    ``changed`` fires after every action or selection (the plugin redraws the timeline row *Review*).
    """

    changed = Signal()

    def __init__(self, reference_bgr: np.ndarray, image_file: str = "") -> None:
        super().__init__()
        self.setWindowTitle(f"Review fixations - {image_file}" if image_file else "Review fixations")
        self.setMinimumWidth(420)
        rgb = np.ascontiguousarray(reference_bgr[:, :, ::-1])
        h, w = rgb.shape[:2]
        self.session: ReviewSession | None = None
        self.k, self.adhoc = -1, None  # queue item shown; an item outside the queue ("fixation at the playhead")
        self.frame, self.ts = -1, None  # Neon Player's current scene frame / time (set by the plugin)
        self._t0, self._seek, self._step, self._reviewer, self._at_time = 0, None, None, None, None
        self.rows: dict[int, QTreeWidgetItem] = {}  # queue index -> list row
        self.order: list[int] = []  # queue indices in list order (N / Shift+N)
        self._user_open: set = set()  # groups the reviewer opened; the current item's group is always open
        self.decide: dict[str, QToolButton] = {}  # check mark / cross on the selected row (_row_buttons)

        # no AOIs here: they covered the picture the reviewer judges (user, 2026-11-29); they are edited in the AOI window
        self.canvas = AOICanvas(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy(), [])
        self.canvas.mode = "review"
        self.canvas.setCursor(Qt.CursorShape.CrossCursor)
        self.canvas.placed.connect(self.review_place)
        self.crop = QLabel("scene", self.canvas)  # floats over the picture's lower corner
        self.crop.setFixedSize(CROP_PX, CROP_PX)
        self.crop.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.crop.setStyleSheet("background: #202020; color: #9a9a9a; border: 1px solid #4a4c53;")
        self.crop.setToolTip("The scene video around the gaze (1:1). Click it to move it to the other side.")
        self.crop.installEventFilter(self)
        self._crop_right = False
        self.zoom_buttons: list[QToolButton] = []
        for text, fn, tip in (("-", lambda: self._zoom(1 / 1.25), "Zoom out"), ("Fit", self.canvas.fit, "Whole picture (F)"),
                              ("+", lambda: self._zoom(1.25), "Zoom in (also pinch or Cmd + scroll)")):
            b = QToolButton(self.canvas)
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: f())
            self.zoom_buttons.append(b)
        self.canvas.installEventFilter(self)  # after the overlays exist: it places them at every resize

        self.title = QLabel("")
        self.done_label = QLabel("")
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(4)
        self.progress.setStyleSheet("QProgressBar { border: 0; background: #3a3b41; border-radius: 2px; }"
                                    " QProgressBar::chunk { background: #4f7cff; border-radius: 2px; }")
        self.task = QLabel("")
        font = self.task.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.15)
        self.task.setFont(font)
        self.item_label = QLabel("")  # what to do; or why no review is possible
        self.item_label.setWordWrap(True)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setItemDelegateForColumn(0, TwoLineDelegate(self.tree))
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        # a click or the arrow keys; review_select's own setCurrentItem has k == self.k
        self.tree.currentItemChanged.connect(self._tree_current)
        self.tree.itemClicked.connect(lambda it, _c: it.childCount() and it.setExpanded(not it.isExpanded()))  # a group title
        self.tree.itemExpanded.connect(lambda it: self._user_open.add(it.data(0, Qt.ItemDataRole.UserRole + 1)))
        self.tree.itemCollapsed.connect(lambda it: self._user_open.discard(it.data(0, Qt.ItemDataRole.UserRole + 1)))
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(lambda pos: self.list_menu().exec(self.tree.viewport().mapToGlobal(pos)))

        head = QHBoxLayout()
        head.addWidget(self.title, 1)
        head.addWidget(self.done_label)
        task = QHBoxLayout()
        task.addWidget(self.task, 1)
        task.addWidget(help_button("review"))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addLayout(head)
        lay.addWidget(self.progress)
        lay.addLayout(task)
        lay.addWidget(self.item_label)
        lay.addWidget(self.canvas, 3)
        lay.addWidget(self.tree, 2)
        keys = (("A", self.review_accept), ("R", self.review_reject_frame), ("Shift+R", self.review_reject_item),
                ("C", self.review_cannot_place), ("N", lambda: self.review_step(1)), ("Shift+N", lambda: self.review_step(-1)),
                (",", lambda: self._step and self._step(-1)), (".", lambda: self._step and self._step(1)),
                (QKeySequence.StandardKey.Undo, self.review_undo), ("F", self.canvas.fit))
        for key, fn in keys:  # window shortcuts: docked, they work in the whole Neon Player window while the panel is shown
            QShortcut(QKeySequence(key), self).activated.connect(lambda f=fn: f())
        self.resize(520, 900)

    # ------------------------------------------------------------ picture
    def eventFilter(self, obj: object, event: object) -> bool:
        if obj is self.canvas and event.type() == QEvent.Type.Resize:
            self._place_overlays()
        elif obj is self.crop and event.type() == QEvent.Type.MouseButtonPress:
            self._crop_right = not self._crop_right
            self._place_overlays()
            return True
        return super().eventFilter(obj, event)

    def _place_overlays(self) -> None:
        w, h, m = self.canvas.width(), self.canvas.height(), 8
        self.crop.move(w - CROP_PX - m if self._crop_right else m, max(m, h - CROP_PX - m))
        x = w - m
        for b in reversed(self.zoom_buttons):
            x -= b.sizeHint().width()
            b.move(x, m)
            x -= 4
        buttons = QRectF(x + 4, m, w - m - x - 4, max(b.sizeHint().height() for b in self.zoom_buttons))
        self.canvas.avoid = [buttons, QRectF(self.crop.geometry())]

    def _zoom(self, factor: float) -> None:
        self.canvas.zoom_at(QPointF(self.canvas.width() / 2, self.canvas.height() / 2), factor)

    def set_crop(self, image: QImage | None) -> None:
        if image is None:
            self.crop.setText("scene frame\nnot available")
        else:
            self.crop.setPixmap(QPixmap.fromImage(image))

    def update_frame(self, idx: int, ts: int, gaze_ref: np.ndarray, crop: QImage | None) -> None:
        """Neon Player shows scene frame ``idx``: its mapped gaze and the square around the gaze."""
        self.frame, self.ts = idx, ts
        self.canvas.gaze = gaze_ref
        self.set_crop(crop)
        self.canvas.update()

    # ------------------------------------------------------------ session
    def set_session(self, session: ReviewSession | None, t0_ns: int = 0, seek=None, step=None, reviewer=None, at_time=None,  # noqa: ANN001
                    message: str = "") -> None:
        """``seek(ns)`` / ``step(frames)`` move Neon Player's playhead; ``reviewer()`` returns the reviewer's name ('' = cancel);
        ``at_time(ns)``: the fixation id at that time or None. ``message``: why no review is possible."""
        self.session, self._t0, self._seek, self._step, self._reviewer, self._at_time = session, t0_ns, seek, step, reviewer, at_time
        self.k, self.adhoc = -1, None
        self._user_open = set()
        self._fill_queue()
        if self.order:
            self.review_select(self.order[0])
            return
        self.canvas.marks = {}
        self.canvas.update()
        self.title.setText("")
        self.task.setText("Review")
        self.item_label.setText(message or "Nothing to review: no doubtful item in the export window. Right-click the list: "
                                "'Review the fixation at the playhead' reviews any fixation.")
        self.changed.emit()

    @property
    def item(self) -> dict | None:
        if self.adhoc is not None:
            return self.adhoc
        q = self.session.queue if self.session is not None else []
        return q[self.k] if 0 <= self.k < len(q) else None

    def _rel(self, ns: int) -> str:
        t = max(0.0, (int(ns) - self._t0) / 1e9)
        return f"{int(t // 60):02d}:{t % 60:04.1f}"

    def _name(self, it: dict) -> str:
        if it["kind"] == "fixation":
            return f"fixation {it['fixation id']}"
        return f"frame {it['frames'][0]}" if len(it["frames"]) == 1 else f"frames {it['frames'][0]}-{it['frames'][-1]}"

    def group(self, it: dict) -> object:
        """The list group of an item: 're-check', 'done' or its tier."""
        state = self.session.state(it)
        return "re-check" if state == "re-check" else "done" if state else it["tier"]

    def _fill_queue(self) -> None:
        s = self.session
        q = s.queue if s is not None else []
        members: dict = {}
        for k, it in enumerate(q):
            members.setdefault(self.group(it), []).append(k)
        keys = [g for g in GROUPS if g in members]
        self.order = [k for g in keys for k in members[g]]
        current = self.group(q[self.k]) if 0 <= self.k < len(q) else keys[0] if keys else None
        self.tree.blockSignals(True)
        self.tree.clear()
        self.rows = {}
        for g in keys:
            title, desc, colour = GROUPS[g]
            todo = len(members[g])
            head = QTreeWidgetItem(self.tree, [f"{title.upper()}\t{desc}", f"{todo}" if g == "done" else f"{todo} to do"])
            head.setFlags(Qt.ItemFlag.ItemIsEnabled)  # a group title, not an item
            head.setData(0, Qt.ItemDataRole.UserRole + 1, g)
            head.setIcon(0, dot_icon(colour))
            for c in (0, 1):
                head.setBackground(c, QColor("#2a2c30"))
                head.setForeground(c, QColor("#e7e8eb"))
            for k in members[g]:
                it = q[k]
                state = s.state(it)
                row = QTreeWidgetItem(head, [f"{self._name(it)}   {self._rel(it['start timestamp [ns]'])}\n{plain_why(it['why'])}",
                                             state if g in ("done", "re-check") else ""])
                row.setData(0, Qt.ItemDataRole.UserRole, k)
                row.setToolTip(0, it["why"])
                if state:
                    row.setForeground(1, QColor(STATE_COLOURS.get(state, "#c4c6cc")))
                self.rows[k] = row
            head.setExpanded(g == current or g in self._user_open)
        if self.adhoc is None and self.k in self.rows:
            self.tree.setCurrentItem(self.rows[self.k])
        self.tree.blockSignals(False)
        done = len(members.get("done", ()))
        self.done_label.setText(f"{done} of {len(q)} done" if q else "")
        self.progress.setMaximum(max(1, len(q)))
        self.progress.setValue(done)

    def _tree_current(self, current: QTreeWidgetItem | None, _previous: object) -> None:
        k = current.data(0, Qt.ItemDataRole.UserRole) if current is not None else None
        if k is not None and (k != self.k or self.adhoc is not None):
            self.review_select(int(k))

    def review_select(self, k: int) -> None:
        q = self.session.queue if self.session is not None else []
        if not q:
            return
        self.k, self.adhoc = int(np.clip(k, 0, len(q) - 1)), None
        row = self.rows[self.k]
        if not row.parent().isExpanded():  # opened for the item, not by the reviewer
            self.tree.blockSignals(True)
            row.parent().setExpanded(True)
            self.tree.blockSignals(False)
        self.tree.setCurrentItem(row)
        self.tree.scrollToItem(row)
        self._show_item(seek=True)

    def review_step(self, d: int) -> None:
        """N / Shift+N: the next / previous item in list order."""
        if not self.order:
            return
        i = self.order.index(self.k) + d if self.k in self.order else 0
        self.review_select(self.order[int(np.clip(i, 0, len(self.order) - 1))])

    def _show_header(self) -> None:
        it, s = self.item, self.session
        if it is None or s is None:
            return
        dur = (int(it["end timestamp [ns]"]) - int(it["start timestamp [ns]"])) / 1e6
        self.title.setText(f"<b>{self._name(it)}</b> &nbsp;{self._rel(it['start timestamp [ns]'])} · {dur:.0f} ms")
        if it["kind"] != "fixation":
            self.task.setText("Review frames")
            self.item_label.setText("Is the orange ring where the person looked (compare the video)? Click \u2713 in the "
                                    "list if yes, \u2717 if not. No ring: no gaze in this frame; judge the outline on the video.")
            return
        self.task.setText("Review fixations")
        auto = s.row(it["fixation id"], "automatic")
        if auto is not None and auto["mapping status"] == MAPPED:
            off = "" if bool(auto["fixation detected in reference image"]) else " It lies outside the picture."
            self.item_label.setText("Is the blue ring where the person looked (compare the video)? Click \u2713 in the list "
                                    "if yes, or click the right spot on the picture to move it." + off)
        else:
            self.item_label.setText("Click the picture to place it, or press C (Can't place) to leave it unmapped.")

    def _show_item(self, seek: bool = False) -> None:
        it, s = self.item, self.session
        if it is None or s is None:
            return
        marks: dict = {}
        if it["kind"] == "fixation":
            auto, cur = s.row(it["fixation id"], "automatic"), s.row(it["fixation id"])
            marks["samples"] = s.samples(it["fixation id"])
            if auto is not None and np.isfinite(auto["fixation x [px]"]):
                marks["auto"] = (float(auto["fixation x [px]"]), float(auto["fixation y [px]"]))
            if cur is not None and cur["mapping method"] == MANUAL:
                marks["placed"] = (float(cur["fixation x [px]"]), float(cur["fixation y [px]"]))
        self.canvas.marks = marks
        if seek:  # a new item: always the whole picture (zooming to each item made the view jump; user feedback)
            self.canvas.fit()
        self.canvas.update()
        self._show_header()
        self._row_buttons()
        if seek and self._seek is not None:
            self._seek(int(it["start timestamp [ns]"]))
        self.changed.emit()

    def _row_buttons(self) -> None:
        """A check mark (accept, = A) and for frames a cross (reject them, = Shift+R) at the right end of the selected row
        while it is to do. In the list, not on the picture: there they hid behind the zoom buttons and the scene square
        (user screenshot, 2026-11-29)."""
        self.decide = {}
        for row in self.rows.values():
            if (w := self.tree.itemWidget(row, 1)) is not None:
                w.hide()  # removeItemWidget deletes it only later (deleteLater): it stayed visible until then
                self.tree.removeItemWidget(row, 1)
        it, s = self.item, self.session
        if it is None or s is None or self.adhoc is not None or self.k not in self.rows or s.state(it) not in ("", "re-check"):
            return
        if it["kind"] == "fixation":
            auto = s.row(it["fixation id"], "automatic")
            if auto is None or auto["mapping status"] != MAPPED:
                return  # nothing to accept: placed by hand or C
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 4, 0)
        lay.setSpacing(2)
        lay.addStretch(1)
        names = ("accept",) if it["kind"] == "fixation" else ("accept", "reject")
        for name in names:
            b = QToolButton()
            b.setIcon(button_icon(name))
            b.setIconSize(QSize(18, 18))
            b.setAutoRaise(True)
            tip = {"accept": "Right: accept (A)", "reject": "Wrong: reject the detection in these frames (Shift+R)"}[name]
            b.setToolTip(tip)
            b.setAccessibleName(tip)
            # after the click returns: the action rebuilds the list, which deletes this button
            b.clicked.connect(lambda _=False, n=name: QTimer.singleShot(0, self.review_accept if n == "accept" else self.review_reject_item))
            lay.addWidget(b)
            self.decide[name] = b
        row = self.rows[self.k]
        row.setSizeHint(1, QSize(26 * len(names) + 8, 0))
        self.tree.setItemWidget(row, 1, box)

    # ------------------------------------------------------------ actions
    def _act(self, fn, need_item: bool = True, advance: bool = False) -> bool:  # noqa: ANN001
        """Run a review action with the reviewer's name. ``advance``: then show the next item still to do (list order),
        else the same item. False if nothing was done."""
        s, it = self.session, self.item
        if s is None or (need_item and it is None):
            return False
        name = self._reviewer() if self._reviewer is not None else s.reviewer
        if not name:
            return False
        s.reviewer = name
        key = None if it is None else (it["kind"], it["fixation id"], it["frames"])
        q = s.queue
        after = [(q[j]["kind"], q[j]["fixation id"], q[j]["frames"]) for j in self.order[self.order.index(self.k) + 1:]] \
            if self.adhoc is None and self.k in self.order else []
        try:
            fn(s, it)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Review", str(exc))
            return False
        where = {(x["kind"], x["fixation id"], x["frames"]): j for j, x in enumerate(s.queue)}  # re-sorted: re-check first
        if self.adhoc is None and key is not None:
            self.k = where.get(key, self.k)
            if advance:
                nxt = next((where[a] for a in after if a in where and not s.state(s.queue[where[a]])), None)
                self.k = nxt if nxt is not None else self.k
        self._fill_queue()
        if advance and self.adhoc is None:
            self.review_select(self.k)
        else:
            self._show_item()
        return True

    def reasons(self, action: str) -> str:
        """The reason written to the log for ``action`` on the item shown (no reason to choose in the panel): a fixation
        placed by hand was 'reference visible but not localized' if it had no automatic position, else its position was
        moved ('outline wrong'); 'cannot tell' for a fixation left unmapped; 'outline wrong' for a rejected detection."""
        if action == "place":
            it = self.item
            auto = self.session.row(it["fixation id"], "automatic") if it is not None and self.session is not None else None
            return REASONS["place"][1] if auto is not None and auto["mapping status"] == MAPPED else REASONS["place"][0]
        return {"cannot_place": REASONS["cannot_place"][2], "reject": REASONS["reject"][0]}[action]

    def review_accept(self) -> None:
        self._act(lambda s, it: s.accept(it), advance=True)

    def review_reject_frame(self) -> None:
        def go(s, it):  # noqa: ANN001, ANN202
            frames = [self.frame] if self.frame >= 0 else list(it["frames"][:1])
            if not s.reject(frames, self.reasons("reject")):
                raise ValueError(f"Frame {frames[0] if frames else '-'} has no detection to reject (or it is rejected already).")
        self._act(go)

    def review_reject_item(self) -> None:
        def go(s, it):  # noqa: ANN001, ANN202
            if not s.reject(it["frames"], self.reasons("reject")):
                raise ValueError("This item has no detection left to reject.")
        self._act(go, advance=self.item is not None and self.item["kind"] != "fixation")  # a fixation may still be placed

    def review_place(self, x: float, y: float) -> None:
        if self.item is None:
            self.item_label.setText("Select a fixation in the list (or N) to place it by clicking.")
            return
        if self.item["kind"] != "fixation":  # gaze between fixations moves within a frame: no single point to place
            self.item_label.setText("These frames hold no fixation, so nothing can be placed by hand. Click \u2713 in the "
                                    "list if the orange ring is where the person looked, \u2717 if not.")
            return
        self._act(lambda s, it: s.place(it["fixation id"], x, y, self.reasons("place")))

    def review_cannot_place(self) -> None:
        if self.item is not None and self.item["kind"] == "fixation":
            self._act(lambda s, it: s.cannot_place(it["fixation id"], self.reasons("cannot_place")), advance=True)

    def review_undo(self) -> None:
        def go(s, it):  # noqa: ANN001, ANN202, ARG001
            if not s.undo_last():
                raise ValueError("Nothing to undo.")
        self._act(go, need_item=False)

    def review_revert_all(self) -> None:
        if self.session is None or not self.session.eff:
            return
        ok = QMessageBox.question(self, "Revert all", f"Undo all {len(self.session.eff)} corrections of this recording? "
                                  "(The log keeps them as undone.)")
        if ok == QMessageBox.StandardButton.Yes:
            self._act(lambda s, it: s.revert_all(), need_item=False)

    def list_menu(self) -> QMenu:
        """Right-click on the list: the rarely needed actions."""
        menu = QMenu(self.tree)
        menu.addAction("Review the fixation at the playhead", self.review_current)
        menu.addAction("Revert all corrections...", self.review_revert_all)
        return menu

    def review_current(self) -> None:
        """Show the fixation at the playhead (from the list if it is there)."""
        s = self.session
        fid = self._at_time(self.ts) if self._at_time is not None and self.ts is not None and s is not None else None
        if fid is None:
            self.item_label.setText("No fixation at the playhead.")
            return
        k = next((j for j, x in enumerate(s.queue) if x["fixation id"] == fid), None)
        if k is not None:
            return self.review_select(k)
        r = s.row(fid, "automatic")
        g = s.gaze["scene frame index"][s.gaze["fixation id"].eq(fid).fillna(False).to_numpy(bool)].dropna()
        self.adhoc = {"tier": "-", "kind": "fixation", "fixation id": int(fid), "start timestamp [ns]": int(r["start timestamp [ns]"]),
                      "end timestamp [ns]": int(r["end timestamp [ns]"]), "why": f"{r['mapping status']} (not in the list)",
                      "frames": tuple(range(int(g.min()), int(g.max()) + 1)) if len(g) else ()}
        self.tree.blockSignals(True)
        self.tree.setCurrentItem(None)  # a click on the list's row k shows it again
        self.tree.blockSignals(False)
        self._show_item()


# ------------------------------------------------------------------------ help
def docs_dir() -> Path | None:
    """Markdown docs: copied next to the plugin by the installer, or the source tree's docs/."""
    here = Path(__file__).resolve().parent
    for d in (here / "docs", here.parents[1] / "docs"):
        if (d / "method.md").is_file():
            return d
    return None


class HelpWindow(QTextBrowser):
    """One window for all explanations (Help) or one of them ("?" buttons)."""

    instance: "HelpWindow | None" = None

    def __init__(self) -> None:
        super().__init__()
        self.setOpenExternalLinks(True)
        self.resize(640, 560)

    @classmethod
    def show_help(cls, key: str | None = None) -> "HelpWindow":
        if cls.instance is None:
            cls.instance = HelpWindow()
        w = cls.instance
        if key is None:
            d = docs_dir()
            w.setWindowTitle("Reference Image Mapper 2D - help")
            w.setMarkdown(help_markdown({n: QUrl.fromLocalFile(str(d / n)).toString() for n in DOCS} if d else None))
        else:
            title, text = HELP[key]
            w.setWindowTitle(f"Reference Image Mapper 2D - {title}")
            w.setMarkdown(f"## {title}\n\n{text}\n")
        w.show()
        w.raise_()
        return w


class HelpPopup(QTextBrowser):
    """One explanation in a bubble next to its "?" button; closes with its x, Esc or a click elsewhere."""

    instance: "HelpPopup | None" = None
    WIDTH, MAX_HEIGHT = 560, 520

    def __init__(self) -> None:
        super().__init__()
        # not Qt.Popup: that grabs all input; in Neon Player on macOS it never closed and stalled playback
        self.setWindowFlags(Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint)
        self.setOpenExternalLinks(True)
        self.close_button = QToolButton(self)
        self.close_button.setText("✕")
        self.close_button.setToolTip("Close (Esc)")
        self.close_button.setAccessibleName("Close help")
        self.close_button.clicked.connect(self.close)
        QApplication.instance().focusWindowChanged.connect(self._focus_changed)

    def _focus_changed(self, window: object) -> None:
        if self.isVisible() and window is not self.windowHandle():  # clicked elsewhere / other app
            self.close()

    def keyPressEvent(self, event: object) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        self.close_button.move(self.width() - self.close_button.width() - 6, 6)

    @classmethod
    def show_for(cls, key: str, button: QWidget) -> "HelpPopup":
        if cls.instance is None:
            cls.instance = HelpPopup()
        w = cls.instance
        title, text = HELP[key]
        w.setMarkdown(f"### {title}\n\n{text}\n")
        w.document().setTextWidth(cls.WIDTH - 2 * w.frameWidth())  # = viewport width (margins are inside)
        h = min(cls.MAX_HEIGHT, int(w.document().size().height()) + 2 * w.frameWidth() + 4)
        w.resize(cls.WIDTH, h)
        # a scroll bar left from a shorter text narrows the page so that it no longer fits
        w.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded if h == cls.MAX_HEIGHT else Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # right edge at the button's right edge, below it; above it / inside the screen when there is no room
        scr = button.screen().availableGeometry()
        corner = button.mapToGlobal(button.rect().bottomRight())
        x = max(scr.left(), min(corner.x() - cls.WIDTH, scr.right() - cls.WIDTH))
        y = corner.y() if corner.y() + h <= scr.bottom() else max(scr.top(), corner.y() - button.height() - h)
        w.move(x, y)
        w.show()
        w.raise_()
        w.activateWindow()  # gets Esc; a click elsewhere then moves the focus away and closes it
        return w


def help_button(key: str) -> QToolButton:
    b = QToolButton()
    b.setText("?")
    b.setToolTip(f"What is '{HELP[key][0]}'?")
    b.setAccessibleName(f"Help: {HELP[key][0]}")
    b.clicked.connect(lambda _=False: HelpPopup.show_for(key, b))
    return b


class Help:
    """Widget for ``property_params(widget=Help())``: the property's usual widget plus a "?" button."""

    def __init__(self, base: type | None = None) -> None:
        self.base = base

    def from_property_impl(self, prop: property) -> PropertyWidget:
        base = self.base or PropertyWidget.get_widget_class_from_value_class(T.get_type_hints(prop.fget)["return"])
        w = base.from_property_impl(prop)
        box = QWidget()  # not a direct child: Neon Player styles "BoolWidget>QToolButton" as a checkbox
        box.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(help_button(prop.fget.__name__))
        w.grid_layout.addWidget(box, 0, w.grid_layout.columnCount())
        return w


class HeaderAction:  # duck-typed like Neon Player's header actions: a button in the plugin's title bar
    name = "Help"

    @staticmethod
    def callback(*_: object) -> None:
        HelpWindow.show_help()


def button_icon(kind: str) -> QIcon:
    """Button icons, drawn in the button text colour: "start" (triangle), "stop" (square), "export" (arrow out of a tray),
    "pointer" (mouse pointer), "delete" (bin); "accept" / "reject": green check mark / red cross in a circle."""
    pm = QPixmap(32, 32)  # drawn at 2x: sharp on Retina screens
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    c = QApplication.palette().color(QPalette.ColorRole.ButtonText)
    line = QPen(c, 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    if kind in ("accept", "reject"):
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#2e9e57" if kind == "accept" else "#d64545"))
        p.drawEllipse(QRectF(2, 2, 28, 28))
        p.setPen(QPen(QColor("white"), 3.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        if kind == "accept":
            p.drawPolyline(QPolygonF([QPointF(9, 16.5), QPointF(14, 21.5), QPointF(23, 11)]))
        else:
            p.drawLine(QPointF(11, 11), QPointF(21, 21))
            p.drawLine(QPointF(11, 21), QPointF(21, 11))
    elif kind == "pointer":
        p.setPen(QPen(c, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(c)
        p.drawPolygon(QPolygonF([QPointF(9, 4), QPointF(9, 25), QPointF(14, 20), QPointF(18, 28), QPointF(21.5, 26.5),
                                 QPointF(17.5, 18.5), QPointF(24, 18.5)]))
    elif kind == "delete":
        p.setPen(line)
        p.drawLine(QPointF(7, 9), QPointF(25, 9))
        p.drawPolyline(QPolygonF([QPointF(13, 9), QPointF(13, 5.5), QPointF(19, 5.5), QPointF(19, 9)]))
        p.drawPolyline(QPolygonF([QPointF(9.5, 9), QPointF(11, 27), QPointF(21, 27), QPointF(22.5, 9)]))
        p.drawLine(QPointF(14, 13), QPointF(14.5, 23))
        p.drawLine(QPointF(18, 13), QPointF(17.5, 23))
    elif kind == "export":
        p.setPen(QPen(c, 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPolyline(QPolygonF([QPointF(7, 15), QPointF(7, 26), QPointF(25, 26), QPointF(25, 15)]))
        p.drawLine(QPointF(16, 5), QPointF(16, 19))
        p.drawPolyline(QPolygonF([QPointF(11, 10), QPointF(16, 5), QPointF(21, 10)]))
    else:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        if kind == "start":
            p.drawPolygon(QPolygonF([QPointF(10, 6), QPointF(26, 16), QPointF(10, 26)]))
        else:
            p.drawRoundedRect(QRectF(9, 9, 14, 14), 2, 2)
    p.end()
    pm.setDevicePixelRatio(2)
    return QIcon(pm)


class JobControls(PropertyWidget):
    """Two compact rows of buttons (start | stop | export as icons; AOI | Review fixations, equally wide) and a one-line status."""

    # (name, plugin method, icon or "", row, column, columns spanned) on a 6-column grid: three icons above two equal buttons
    # (five text buttons in one row made the narrowest panel scroll sideways; user's layout 2026-11-28)
    BUTTONS = (("Locate", "locate_reference_image", "start", 0, 0, 2), ("Stop", "stop", "stop", 0, 2, 2),
               ("Export", "export", "export", 0, 4, 2), ("AOI", "show_reference_view", "", 1, 0, 3),
               ("Review fixations", "show_review", "", 1, 3, 3))

    @staticmethod
    def from_property_impl(prop: property) -> "JobControls":  # noqa: ARG004
        return JobControls()

    def __init__(self) -> None:
        super().__init__()
        self._plugin = None
        self.buttons: dict[str, QToolButton] = {}
        row = QGridLayout()
        row.setContentsMargins(0, 0, 0, 0)
        for text, name, icon, r, c, span in self.BUTTONS:
            b = QToolButton()  # Neon Player's own (compact) action button
            b.setText(text)  # with an icon only the icon shows; the text names it for screen readers
            b.setAccessibleName(text)
            if icon:
                b.setIcon(button_icon(icon))
                b.setIconSize(QSize(16, 16))
                b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            b.setToolTip(f"<b>{text}</b>: " + (getattr(ReferenceImageMapperPlugin, name).__doc__ or "").strip())
            b.clicked.connect(lambda _=False, n=name: self._clicked(n))
            row.addWidget(b, r, c, 1, span)
            self.buttons[name] = b
        for c in range(6):
            row.setColumnStretch(c, 1)
        self.status = QLabel()  # long messages are wrapped by _set_text (WRAP_CHARS) instead of being cut off
        self.grid_layout.addLayout(row, 0, 0, 1, 2)
        self.grid_layout.setColumnStretch(0, 1)
        self.grid_layout.addWidget(self.status, 1, 0)
        # "?" under the row, not in it: one more button in the row made the panel scroll sideways
        self.grid_layout.addWidget(help_button("buttons"), 1, 1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)

    def _clicked(self, name: str) -> None:
        if self._plugin is None:
            return
        if name == "export":
            folder = QFileDialog.getExistingDirectory(self, "Export to folder (results go to <folder>/reference_image_mapper)")
            if folder:
                self._plugin.export(Path(folder))
            return
        getattr(self._plugin, name)()

    def on_bind(self, instance: T.Any) -> None:
        super().on_bind(instance)
        self._plugin = instance
        instance.status_changed.connect(self._set_text)

    def _set_text(self, text: str) -> None:
        line = text.split("\n", 1)[0]
        self.status.setText(textwrap.fill(line, WRAP_CHARS))
        self.status.setToolTip(text if text != line else "")
        self.status.setVisible(bool(line))

    def setReadOnly(self, read_only: bool) -> None:  # noqa: ARG002 - display-only property, buttons stay usable
        pass

    @property
    def value(self):  # noqa: ANN201 - no return type, so this never becomes the default widget for str
        return self.status.text()

    @value.setter
    def value(self, value) -> None:  # noqa: ANN001
        self._set_text(str(value or ""))


class CheckWarning(PropertyWidget):
    """Warning above the buttons when the reference check rates the image risky or unlikely (shown only then).

    In the full-width area of the buttons, not in the label/value grid: that grid cut wrapped text off.
    """

    @staticmethod
    def from_property_impl(prop: property) -> "CheckWarning":  # noqa: ARG004
        return CheckWarning()

    def __init__(self) -> None:
        super().__init__()
        self.text = QLabel()  # wrapped by _set_text, see WRAP_CHARS
        self.text.setStyleSheet("color: #e0a030")
        self.grid_layout.addWidget(self.text, 0, 0)
        self.grid_layout.setColumnStretch(0, 1)
        self.grid_layout.addWidget(help_button("reference_check"), 0, 1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)

    def on_bind(self, instance: T.Any) -> None:
        instance.check_changed.connect(self._set_text)  # before super(): new text first, then the visibility refresh
        super().on_bind(instance)

    def _set_text(self, text: str) -> None:
        lines = text.split("\n")
        short = lines[:3] + (["(hover for more advice)"] if len(lines) > 3 else [])  # keep the panel compact
        self.text.setText("\n".join(textwrap.fill(x, WRAP_CHARS, subsequent_indent="  " if x.startswith("- ") else "") for x in short))
        self.text.setToolTip(text if len(lines) > 3 else "")

    def setReadOnly(self, read_only: bool) -> None:  # noqa: ARG002 - display only
        pass

    @property
    def value(self):  # noqa: ANN201 - no return type, so this never becomes the default widget for str
        return self.text.text()

    @value.setter
    def value(self, value) -> None:  # noqa: ANN001
        self._set_text(str(value or ""))


# ---------------------------------------------------------------------- plugin
if GlobalPluginProperties is not None:
    class ReferenceImageMapperGlobalProps(GlobalPluginProperties):
        """Settings for all recordings (File > Global settings): the reviewer's name, written into every correction."""

        def __init__(self) -> None:
            super().__init__()
            self._reviewer = ""

        @property
        def reviewer(self) -> str:
            return self._reviewer

        @reviewer.setter
        def reviewer(self, value: str) -> None:
            self._reviewer = str(value).strip()


class ReferenceImageMapperPlugin(Plugin):
    label = "Reference Image Mapper 2D"
    global_properties = ReferenceImageMapperGlobalProps() if GlobalPluginProperties is not None else None
    status_changed = Signal(str)
    check_changed = Signal(str)  # warning text of the reference check ("" = no warning)
    reference_checked = Signal(object)  # (path, ReferenceCheck) from the checking thread

    def __init__(self) -> None:
        super().__init__()
        self.render_layer = 5
        self.header_action = HeaderAction()
        self._reference_image = FilePath("")
        self._check_text = ""
        self.reference_checked.connect(self._on_reference_checked)  # queued: runs in the GUI thread
        self._range = AnalysisRange.ExportWindow
        self._start_event = ""
        self._end_event = ""
        self._sync = SyncMethod.Interpolate
        self._fill_gaps = False  # tracking into short gaps (export only; off by default, development plan 6)
        self._quality = 5
        self._cores = max(1, MAX_CORES - 1)  # leave one core free so the Mac stays responsive
        self._show_outline = True
        self._validation_video = False
        self._heatmap = HeatmapConfig()  # palette, smoothing, opacity, background of exported heatmaps
        self._ref: ReferenceModel | None = None
        self._camera: CameraModel | None = None
        self._table: LocalizationTable | None = None
        self._localizer: FrameLocalizer | None = None
        self._job = None
        self._job_kind = ""
        self._status_text = ""
        self._status_time = 0.0
        self._show_status = True
        self._timer: QTimer | None = None
        self._view: ReferenceView | None = None
        self._panel: ReviewPanel | None = None  # Review, docked into Neon Player's window (or a window of its own)
        self._dock: QDockWidget | None = None
        self._aoi_stats: tuple[pd.DataFrame, str] | None = None  # aoi_metrics.csv of the last export, note

    # ----------------------------------------------------------------- settings
    @property
    @property_params(dialog_title="Select the reference image", file_filter=IMAGE_FILTER, widget=Help())
    def reference_image(self) -> FilePath:
        return self._reference_image

    @reference_image.setter
    def reference_image(self, value: FilePath) -> None:
        self._reference_image = FilePath(value)
        self._ref = None
        self._table = None
        self._aoi_stats = None
        if self._view is not None:  # it edits the AOIs of the previous image
            self._view.close()
            self._view = None
        self._close_review()  # it reviews the previous image
        self._load_cached()
        self._show_check("")
        try:
            gui = not self.headless
        except RuntimeError:  # no Neon Player app (scripts, tests)
            gui = False
        if gui and self._reference_ok():
            threading.Thread(target=self._check_reference, args=(str(self._reference_image),), daemon=True).start()
        self.changed.emit()

    @property
    @property_params(widget=CheckWarning, primary=True, dont_encode=True,
                     visibility_source=lambda self: bool(self._check_text), visibility_changed_signal="check_changed")
    def reference_check(self) -> str:  # display only: warning for a weak reference image
        return self._check_text

    def _show_check(self, text: str) -> None:
        self._check_text = text
        self.check_changed.emit(text)

    def _check_reference(self, path: str) -> None:  # worker thread; ~2-5 s
        try:
            result = check_file(path, LocalizerConfig(scene_scale=QUALITY_LEVELS[self._quality][1]))
        except Exception as exc:  # noqa: BLE001 - the check is advisory; never break image selection
            logger.warning("reference image check failed: %s", exc)
            return
        self.reference_checked.emit((path, result))

    def _on_reference_checked(self, payload: tuple) -> None:
        path, r = payload
        if path != str(self._reference_image):
            return  # another image was selected meanwhile
        self._set_status(f"Reference image check: {r.summary()}")
        self._show_check("" if r.rating == GOOD else "\n".join([f"Image check: {r.summary()}", *(f"- {a}" for a in r.advice)]))

    @property
    # short option texts: longer ones (e.g. "Export window (trim marks)") make the settings panel scroll sideways
    @property_params(widget=Help(DynamicComboWidget), options_source=[
        ("Export window", AnalysisRange.ExportWindow),
        ("Between two events", AnalysisRange.BetweenEvents),
        ("Whole recording", AnalysisRange.WholeRecording)])
    def analyse(self) -> AnalysisRange:
        """Part of the recording to localize: Export window = between Neon Player's trim marks."""
        return self._range

    @analyse.setter
    def analyse(self, value: AnalysisRange) -> None:
        self._range = value

    @property
    @property_params(visibility_source=lambda self: self._range == AnalysisRange.BetweenEvents, visibility_changed_signal="changed", widget=Help())
    def start_event(self) -> str:
        return self._start_event

    @start_event.setter
    def start_event(self, value: str) -> None:
        self._start_event = str(value).strip()

    @property
    @property_params(visibility_source=lambda self: self._range == AnalysisRange.BetweenEvents, visibility_changed_signal="changed", widget=Help())
    def end_event(self) -> str:
        return self._end_event

    @end_event.setter
    def end_event(self, value: str) -> None:
        self._end_event = str(value).strip()

    @property
    @property_params(widget=Help(DynamicComboWidget), options_source=[
        ("Interpolate", SyncMethod.Interpolate),
        ("Nearest frame", SyncMethod.Nearest),
        ("Previous frame", SyncMethod.Backward)])
    def sync(self) -> SyncMethod:
        return self._sync

    @sync.setter
    def sync(self, value: SyncMethod) -> None:
        self._sync = value

    @property
    @property_params(label="Fill gaps", widget=Help())
    def fill_gaps(self) -> bool:
        return self._fill_gaps

    @fill_gaps.setter
    def fill_gaps(self, value: bool) -> None:
        self._fill_gaps = bool(value)

    @property
    @property_params(min=1, max=5, widget=Help())
    def speed_vs_accuracy(self) -> int:
        """1 = fastest (screening) ... 5 = most accurate (default)."""
        return self._quality

    @speed_vs_accuracy.setter
    def speed_vs_accuracy(self, value: int) -> None:
        value = int(min(5, max(1, round(value))))
        old_scale = QUALITY_LEVELS[self._quality][1]
        self._quality = value
        if QUALITY_LEVELS[value][1] != old_scale:  # different resolution: cached frames are not comparable
            self._ref = None
            self._table = None
            self._load_cached()
        self._set_status(f"speed/accuracy {value} = {QUALITY_LEVELS[value][2]}")

    @property
    @property_params(min=1, max=MAX_CORES, label="CPU cores", widget=Help())
    def cpu_cores(self) -> int:
        """CPU cores used by jobs (fewer = slower, but the computer stays responsive)."""
        return self._cores

    @cpu_cores.setter
    def cpu_cores(self, value: int) -> None:
        self._cores = int(min(MAX_CORES, max(1, round(value))))
        self._set_status(f"jobs use {self._cores} of {MAX_CORES} CPU cores")

    @property
    @property_params(widget=JobControls, primary=True, dont_encode=True)
    def job_controls(self) -> str:  # display only: the button row and its status line
        return self._status_text

    def _set_status(self, text: str) -> None:
        self._status_text = text
        self._status_time = time.monotonic()
        self.status_changed.emit(text)
        self._safe_scene_update()
        QTimer.singleShot(int(STATUS_SECONDS * 1000) + 100, self._safe_scene_update)  # hide the video box

    def _safe_scene_update(self) -> None:
        try:
            if self.recording is not None and not self.headless:
                self.trigger_scene_update()
        except Exception:  # noqa: BLE001 - called while settings are restored, before the app is ready
            pass

    @property
    @property_params(widget=None, dont_encode=True)
    def frame_step(self) -> int:  # not a setting: derived from speed_vs_accuracy
        return QUALITY_LEVELS[self._quality][0]

    @property
    @property_params(widget=Help())
    def show_outline(self) -> bool:
        return self._show_outline

    @show_outline.setter
    def show_outline(self, value: bool) -> None:
        self._show_outline = value
        self.changed.emit()

    @property
    @property_params(label="Status on video", widget=Help())
    def show_status_on_video(self) -> bool:
        """Show job progress and results in a box on the scene video (hides ~15 s after a job ends)."""
        return self._show_status

    @show_status_on_video.setter
    def show_status_on_video(self, value: bool) -> None:
        self._show_status = bool(value)
        self._safe_scene_update()

    @property
    @property_params(label="Validation video", widget=Help())
    def export_validation_video(self) -> bool:
        return self._validation_video

    @export_validation_video.setter
    def export_validation_video(self, value: bool) -> None:
        self._validation_video = value

    # short labels for the next three ("Heatmap background" made the settings panel scroll sideways)
    @property
    @property_params(label="Heatmap colours", widget=Help(DynamicComboWidget), options_source=[
        (name.capitalize() + (" (default)" if name == "blue" else ""), name) for name in HEATMAP_PALETTES])
    def heatmap_palette(self) -> str:
        return self._heatmap.palette

    @heatmap_palette.setter
    def heatmap_palette(self, value: str) -> None:
        self._heatmap = replace(self._heatmap, palette=value if value in HEATMAP_PALETTES else "blue")

    @property
    @property_params(label="Smoothing", min=0.5, max=10.0, step=0.5, decimals=1, widget=Help())
    def heatmap_smoothing(self) -> float:
        """Gaussian sigma in % of the reference image's long side."""
        return round(self._heatmap.sigma_frac * 100, 2)

    @heatmap_smoothing.setter
    def heatmap_smoothing(self, value: float) -> None:
        self._heatmap = replace(self._heatmap, sigma_frac=min(10.0, max(0.5, float(value))) / 100)

    @property
    @property_params(label="Opacity", min=10, max=100, widget=Help())
    def heatmap_opacity(self) -> int:
        """Opacity of the heatmap at its maximum, in %."""
        return int(round(self._heatmap.max_alpha * 100))

    @heatmap_opacity.setter
    def heatmap_opacity(self, value: int) -> None:
        self._heatmap = replace(self._heatmap, max_alpha=min(100, max(10, int(round(value)))) / 100)

    @property
    @property_params(label="Background", widget=Help(DynamicComboWidget), options_source=[("Grey", "gray"), ("Colour", "color")])
    def heatmap_background(self) -> str:
        return self._heatmap.background

    @heatmap_background.setter
    def heatmap_background(self, value: str) -> None:
        self._heatmap = replace(self._heatmap, background="color" if value == "color" else "gray")

    # ------------------------------------------------------------------ helpers
    def _config(self) -> MapperConfig:
        offset = (0.0, 0.0)
        rec = self.recording if self.app is not None else None
        gaze_plugin = Plugin.get_instance_by_name("GazeDataPlugin") if rec is not None else None
        if gaze_plugin is not None and rec.scene.width:
            ox, oy = getattr(gaze_plugin, "offset", (0.0, 0.0))
            offset = (float(ox) * rec.scene.width, float(oy) * rec.scene.height)  # same convention as Neon Player
        cfg = MapperConfig(
            localizer=LocalizerConfig(scene_scale=QUALITY_LEVELS[self._quality][1]),
            mapping=MappingConfig(sync=self._sync.value, gaze_offset_px=offset),
            heatmap=self._heatmap,
            tracking=TrackingConfig(enabled=self._fill_gaps),
        )
        if rec is not None and self.frame_step > 1:
            cfg = rim_pipeline.mapping_config_for_step(cfg, self.frame_step, np.asarray(rec.scene.time, dtype=np.int64))
        return cfg

    def _reference_ok(self) -> bool:
        p = Path(self._reference_image)
        return str(p) not in ("", ".") and p.is_file()

    # Only Plugin APIs that exist in Neon Player 6.1.0 *and* later are used here
    # (6.1.1 added require_cache_path/require_recording; 6.1.0 does not have them).
    def _rec(self):  # noqa: ANN202
        rec = self.recording
        if rec is None:
            raise RuntimeError("no recording is loaded")
        return rec

    def _cache_root(self) -> Path:
        path = self.get_cache_path()
        if path is None:
            raise RuntimeError("no recording is loaded")
        return Path(path)

    def _cache_dir(self) -> Path:
        # one cache per analysis resolution, so that moving the speed/accuracy slider back and
        # forth never discards finished work (frames analysed at another step are reused)
        return self._cache_root() / f"localization_{int(round(QUALITY_LEVELS[self._quality][1] * 100))}"

    def _status_path(self) -> Path:
        return self._cache_root() / STATUS_FILE

    def _rec_dir(self) -> Path:
        return Path(str(self._rec()._rec_dir))

    def _prepare(self) -> bool:
        if not self._reference_ok() or self.recording is None:
            return False
        if self._ref is None:
            cfg = self._config()
            self._ref = ReferenceModel.from_file(Path(self._reference_image), cfg.localizer)
            rec = self.recording
            cal = rec.calibration
            w, h = int(rec.scene.width), int(rec.scene.height)
            if cal is not None:
                self._camera = CameraModel(w, h, np.asarray(cal.scene_camera_matrix), np.asarray(cal.scene_distortion_coefficients), "calibration.bin")
            else:
                logger.warning("Recording has no calibration.bin: using typical Neon intrinsics (approximate)")
                self._camera = CameraModel.neon_typical(w, h)
            self._localizer = FrameLocalizer(self._ref, self._camera, cfg.localizer)
        return True

    def analysis_window(self) -> tuple[int, int, str]:
        """(start ns, end ns, description) of the part of the recording to localize."""
        rec = self._rec()
        t = np.asarray(rec.scene.time, dtype=np.int64)
        if self._range == AnalysisRange.WholeRecording:
            return int(t[0]), int(t[-1]), "whole recording"
        if self._range == AnalysisRange.BetweenEvents:
            if not self._start_event or not self._end_event:
                raise ValueError("Enter a start event and an end event (event names as shown in the Events plugin).")
            ev = self._all_events()
            if self._start_event not in ev or self._end_event not in ev:
                raise ValueError(f"Event not found. Available events: {', '.join(sorted(ev)) or 'none'}")
            a = int(min(ev[self._start_event]))
            later = [x for x in ev[self._end_event] if x > a]
            if not later:
                raise ValueError(f"No '{self._end_event}' event after the first '{self._start_event}' event.")
            return a, int(min(later)), f"between events '{self._start_event}' and '{self._end_event}'"
        a, b = (int(v) for v in self.app.get_export_window())
        return a, b, "export window (trim marks)"

    def _all_events(self) -> dict[str, list[int]]:
        ev: dict[str, list[int]] = {}
        events_plugin = Plugin.get_instance_by_name("EventsPlugin")
        if events_plugin is not None:
            for k, v in getattr(events_plugin, "events", {}).items():
                ev.setdefault(str(k), []).extend(int(x) for x in v)
        try:  # events recorded on the phone
            e = self._rec().events
            for name, ts in zip(np.asarray(e.event), np.asarray(e.time)):
                ev.setdefault(str(name), []).append(int(ts))
        except Exception:  # noqa: BLE001
            pass
        return ev

    def _frame_range(self, window: tuple[int, int]) -> tuple[int, int]:
        t = np.asarray(self._rec().scene.time, dtype=np.int64)
        margin = int(self._config().mapping.max_frame_offset_ms * 1e6)
        return rim_pipeline.frame_range_for_window(t, window, margin)

    def _rel(self, ts: int) -> str:
        t0 = int(self._rec().start_time)
        s = max(0.0, (ts - t0) / 1e9)
        return f"{int(s // 60):02d}:{s % 60:04.1f}"

    def _write_status(self, **status: object) -> None:
        try:
            path = self._status_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(status, default=str))
            tmp.replace(path)
        except Exception:  # noqa: BLE001 - status reporting must never break the job
            logger.exception("Could not write job status")

    def _read_status(self) -> dict:
        try:
            return json.loads(self._status_path().read_text())
        except Exception:  # noqa: BLE001
            return {}

    def _load_cached(self) -> None:
        """Load a cached localization if it matches; never raises (must not stop the plugin from loading)."""
        try:
            self._load_cached_impl()
        except Exception:  # noqa: BLE001
            logger.exception("Reference Image Mapper: could not load cached results (ignored)")

    def _load_cached_impl(self) -> None:
        if self.recording is None or not self._prepare():
            return
        cache = self._cache_dir()
        if not (cache / "localization_meta.json").exists():
            return
        try:
            table = LocalizationTable.load(cache)
        except Exception:  # noqa: BLE001
            logger.exception("Could not read cached localization")
            return
        meta = table.meta
        if (
            meta.get("reference_sha256") != self._ref.sha256
            or meta.get("localizer_config_hash") != config_hash(self._config().localizer)
            or len(table) != len(self.recording.scene)
        ):
            logger.info("Cached localization belongs to another reference image or settings; run 'Locate'")
            return
        self._table = table
        self._add_timeline()
        if not self.headless:
            self.trigger_scene_update()

    # ---------------------------------------------------------------- lifecycle
    def on_recording_loaded(self, recording) -> None:  # noqa: ANN001
        self._ref = None
        self._table = None
        self._load_cached()
        last = self._read_status() if self.recording is not None else {}
        if last.get("state") in ("done", "failed", "stopped"):
            self._set_status(last.get("message", ""))
        if last.get("output"):  # AOI table of the last export
            self._load_aoi_stats(last["output"])

    def on_disabled(self) -> None:
        if self._timer is not None:
            self._timer.stop()
        try:
            self.get_timeline().remove_timeline_plot(TIMELINE_ROW)
        except Exception:  # noqa: BLE001
            pass
        if self._view is not None:
            self._view.close()
            self._view = None
        self._close_review()

    def _add_timeline(self) -> None:
        if self._table is None or self.headless:
            return
        pidx = np.flatnonzero(self._table.status != NOT_PROCESSED)  # analysed frames only
        if len(pidx) == 0:
            return
        loc = self._table.localized[pidx].astype(np.int8)
        t = self._table.frame_timestamps_ns[pidx]
        d = np.diff(np.concatenate([[0], loc, [0]]))
        starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
        frame_dt = int(np.median(np.diff(t))) if len(t) > 1 else 33_333_333
        bars = [(int(t[a]), int(t[b]) + frame_dt) for a, b in zip(starts, stops)]
        timeline = self.get_timeline()
        timeline.remove_timeline_plot(TIMELINE_ROW)
        if bars:
            timeline.add_timeline_broken_bar(TIMELINE_ROW, bars, color="#0ca30c")

    # -------------------------------------------------------------- job control
    def _start_job(self, kind: str, title: str, action_name: str, *args: object) -> None:
        if self._job is not None:
            QMessageBox.information(None, "Reference Image Mapper 2D", "A job is already running. Press the stop button (square) first.")
            return
        self._write_status(state="starting", message=f"{title}: starting ...")
        self._job_kind = kind
        self._set_status(f"{title}: starting ...")
        self._job = self.job_manager.run_background_action(title, action_name, *args)
        self._job.finished.connect(self._on_job_finished)
        self._job.canceled.connect(self._on_job_canceled)
        if self._timer is None:
            self._timer = QTimer()
            self._timer.setInterval(1000)
            self._timer.timeout.connect(self._poll_status)
        self._timer.start()
        self.trigger_scene_update()

    def _poll_status(self) -> None:
        st = self._read_status()
        if st.get("message"):
            self._set_status(st["message"])

    def _finish_job(self) -> dict:
        if self._timer is not None:
            self._timer.stop()
        self._job = None
        st = self._read_status()
        self._table = None
        self._load_cached()
        self._set_status(st.get("message", ""))
        return st

    def _on_job_finished(self) -> None:
        st = self._finish_job()
        state = st.get("state")
        if state == "done" and self._job_kind == "export":
            self._load_aoi_stats(st.get("output", ""))
        if state == "done":
            QMessageBox.information(None, "Reference Image Mapper 2D", st.get("message", "Finished."))
        elif state == "failed":
            QMessageBox.warning(None, "Reference Image Mapper - error",
                                f"{st.get('message', 'The job failed.')}\n\nDetails are in the Neon Player log "
                                "(~/Pupil Labs/Neon Player/logs/neon_player.log).")
        elif state != "stopped":
            msg = ("The background job ended without reporting a result. It probably could not start or "
                   "crashed. Details are in ~/Pupil Labs/Neon Player/logs/neon_player.log.")
            self._write_status(state="failed", message=msg)
            self._set_status(msg)
            QMessageBox.warning(None, "Reference Image Mapper - error", msg)

    def _on_job_canceled(self) -> None:
        st = self._read_status()
        done = st.get("done", 0)
        msg = (f"Stopped by user after {done:,} frames. Results are saved every 20 s and kept; "
               "the start button continues from there.")
        self._write_status(state="stopped", message=msg)
        self._finish_job()
        self._set_status(msg)

    def _run_with_status(self, title: str, work: T.Callable[[T.Callable[[dict], None]], dict]) -> T.Generator[ProgressUpdate, None, None]:
        """Run ``work`` in a thread, report its progress to Neon Player and to the status file."""
        state: dict = {"p": 0.0, "error": None, "done": False, "result": None}
        t_start = time.time()

        def on_status(s: dict) -> None:
            state["p"] = s["done"] / max(1, s["total"])
            eta = f", about {fmt_duration(s['eta_s'])} left" if s["done"] >= 20 else ""
            self._write_status(state="running", **s, message=(
                f"{title}: {100 * state['p']:.0f} % ({s['done']:,} / {s['total']:,} frames, "
                f"reference found in {s['localized']:,}){eta}"))

        def run() -> None:
            try:
                state["result"] = work(on_status)
            except BaseException as exc:  # noqa: BLE001
                state["error"] = exc
                state["tb"] = traceback.format_exc()
            finally:
                state["done"] = True

        th = threading.Thread(target=run, daemon=True)
        th.start()
        while not state["done"]:
            time.sleep(0.5)
            yield ProgressUpdate(min(state["p"], 0.999))
        th.join()
        if state["error"] is not None:
            logger.error("%s failed:\n%s", title, state.get("tb", ""))
            self._write_status(state="failed", message=f"{title} failed: {state['error']}", traceback=state.get("tb", ""))
            raise state["error"]
        result = state["result"] or {}
        self._write_status(state="done", **result, seconds=round(time.time() - t_start, 1))
        yield ProgressUpdate(1.0)

    # ------------------------------------------------------------------ actions
    def locate_reference_image(self) -> None:
        """Localize the reference image in the selected part of the recording (background job)."""
        if not self._reference_ok():
            if not self.headless:
                QMessageBox.warning(None, "Reference Image Mapper 2D", "Select a reference image first.")
            logger.error("Select a reference image first")
            return
        try:
            a, b, desc = self.analysis_window()
        except Exception as exc:  # noqa: BLE001
            if not self.headless:
                QMessageBox.warning(None, "Reference Image Mapper 2D", str(exc))
            logger.error(str(exc))
            return
        if self.headless:
            for _ in self.bg_localize():
                pass
            self._load_cached()
            return
        self._start_job("localize", f"Locate reference image ({self._rel(a)}-{self._rel(b)})",
                        "ReferenceImageMapperPlugin.bg_localize")

    def stop(self) -> None:
        """Stop the running localization or export job (results so far are kept)."""
        if self._job is None:
            self._set_status("No job is running.")
            return
        self._job.cancel()

    def bg_localize(self) -> T.Generator[ProgressUpdate, None, None]:
        title = "Locating reference image"
        try:
            if not self._prepare():
                raise RuntimeError("reference image or recording missing")
            a, b, desc = self.analysis_window()
            frame_range = self._frame_range((a, b))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Locate reference image: could not start")
            self._write_status(state="failed", message=f"Could not start: {exc}", traceback=traceback.format_exc())
            raise
        cfg = self._config()
        logger.info("Locate reference image: %s, frames %d-%d", desc, *frame_range)

        def work(on_status: T.Callable[[dict], None]) -> dict:
            rec = rim_pipeline.load_recording(self._rec_dir(), missing_calibration="typical")
            try:
                table, _, info = rim_pipeline.get_localization(
                    rec, self._ref, cfg, frame_range, self._cache_dir(), on_status=on_status,
                    workers=self._cores, frame_step=self.frame_step)
            finally:
                rec.close()
            summ = summarize_table(table, frame_range)
            secs = info.get("localization_seconds", 0.0)
            n_new = info.get("frames_localized_now", 0)
            speed = f"; {n_new / secs:.1f} frames/s" if secs > 0 and n_new else ""
            setting = f"\nSettings: speed/accuracy {self._quality} ({QUALITY_LEVELS[self._quality][2].split(':')[0]}), {self._cores} CPU cores{speed}."
            return {**summ, "range": desc, "message": summary_text(summ, cfg.localizer.min_inliers) + setting}

        yield from self._run_with_status(title, work)

    def show_reference_view(self) -> None:
        """Open a window with the reference image, the mapped gaze of the current frame, the AOI editor and AOI statistics."""
        if not self._prepare():
            QMessageBox.warning(None, "Reference Image Mapper 2D", "Select a reference image first.")
            return
        if self._view is not None:  # one editor per AOI file
            self._view.close()
        ref = Path(self._reference_image)
        self._view = ReferenceView(self._ref.image, aoi_path(ref), self._ref.sha256, ref.name)
        if self._aoi_stats is not None:
            self._view.set_stats(*self._aoi_stats)
        self._view.show()
        self.trigger_scene_update()

    # ------------------------------------------------------------------ review
    def reviewer_name(self) -> str:
        """The reviewer's name (File > Global settings); asked once if empty. '' = cancelled."""
        props = type(self).global_properties
        name = props.reviewer if props is not None else getattr(self, "_reviewer_name", "")
        if not name:
            name, ok = QInputDialog.getText(None, "Reviewer", "Your name or initials. It is written into every correction "
                                            "(change it in File > Global settings):")
            name = name.strip() if ok else ""
            if name and props is not None:
                props.reviewer = name
            self._reviewer_name = name
        return name

    def review_session(self) -> ReviewSession:
        """The review of the export window, computed exactly as Export computes its result (same window, settings, cache)."""
        if not self._prepare():
            raise RuntimeError("Select a reference image first.")
        window = tuple(int(v) for v in self.app.get_export_window())
        cfg = self._config()
        rec = rim_pipeline.load_recording(self._rec_dir(), missing_calibration="typical")
        try:
            frame_range = rim_pipeline.frame_range_for_window(rec.frame_timestamps_ns, window, int(cfg.mapping.max_frame_offset_ms * 1e6))
            table, _ = rim_pipeline.load_cached_table(rec, self._ref, cfg, self._cache_dir())
            todo = sum(table.status[i] == NOT_PROCESSED for i in range(*frame_range, self.frame_step))
            if todo:
                raise RuntimeError(f"{todo:,} frames of the export window are not analysed yet. Press the export button once (it "
                                   "analyses them first), then Review fixations again.")
            table, _, used, gaze, fix_in, fixations = rim_pipeline.map_recording(
                rec, FrameLocalizer(self._ref, rec.camera, cfg.localizer), table, cfg, window, frame_range, self.frame_step)
        finally:
            rec.close()
        settings = {"localizer_config_hash": config_hash(cfg.localizer), "sync": cfg.mapping.sync, "frame_step": self.frame_step,
                    "window_ns": list(window), "fill_gaps": cfg.tracking.enabled}
        return ReviewSession(rec, fix_in, table, used.mapping, window, frame_range, self._ref.sha256,
                             corrections_path(Path(self._reference_image), rec.recording_id), gaze, fixations, settings)

    def show_review(self) -> None:
        """Review the export window: check doubtful fixations and frames, place fixations by hand (a panel next to the video)."""
        if not self._prepare():
            QMessageBox.warning(None, "Reference Image Mapper 2D", "Select a reference image first.")
            return
        ref = Path(self._reference_image)
        if self._panel is None:
            self._panel = ReviewPanel(self._ref.image, ref.name)
            self._panel.changed.connect(self._review_timeline)
            self._dock = self._dock_panel(self._panel, f"Review fixations - {ref.name}")
        if self._dock is not None:
            self._dock.show()
            self._dock.raise_()
        else:
            self._panel.show()
            self._panel.raise_()
        # No WaitCursor: building it crashes Neon Player (PySide 6.11, macOS 27; SIGTRAP in QImage::toCGImage).
        self._panel.item_label.setText("Preparing the review list...")
        self._panel.item_label.repaint()
        try:  # again at every press: the export window may have moved
            session = self.review_session()
            message = ""
        except Exception as exc:  # noqa: BLE001 - shown in the panel; the plugin keeps working
            logger.exception("Review could not start")
            session, message = None, f"Review not possible: {exc}"
        self._panel.set_session(session, int(self._rec().start_time), self.app.seek_to, self.app.seek_by_frame, self.reviewer_name,
                                self._fixation_at, message)
        self.trigger_scene_update()

    def _dock_panel(self, panel: QWidget, title: str) -> QDockWidget | None:
        """Dock ``panel`` into Neon Player's window, as a tab next to the plugin settings; its title bar floats it out and
        back in (like the settings panel). None (own window) where there is no main window (scripted use)."""
        main = getattr(self.app, "main_window", None) if self.app is not None else None
        if main is None or not hasattr(main, "add_dock"):
            return None
        dock = main.add_dock(panel, title, Qt.DockWidgetArea.RightDockWidgetArea)
        dock.setFeatures(dock.features() | QDockWidget.DockWidgetFeature.DockWidgetClosable)
        settings = getattr(main, "settings_dock", None)
        if settings is not None:
            main.tabifyDockWidget(settings, dock)
            if not settings.windowTitle():  # Neon Player's settings dock has no title: its tab would have no name
                settings.setWindowTitle("Plugins")  # until the Review panel closes (_close_review)
        return dock

    def _close_review(self) -> None:
        if self._panel is None:
            return
        if self._dock is not None:
            main = self.app.main_window
            main.removeDockWidget(self._dock)
            self._dock.deleteLater()
            settings = getattr(main, "settings_dock", None)
            if settings is not None and settings.windowTitle() == "Plugins":
                settings.setWindowTitle("")  # as Neon Player made it
        else:
            self._panel.close()
        self._panel, self._dock = None, None
        if not self.headless:
            try:
                tl = self.get_timeline()
                tl.remove_timeline_plot(REVIEW_ROW)
                tl.unregister_data_point_action(REVIEW_ROW, "Review this item")
            except Exception:  # noqa: BLE001 - no timeline (scripted use)
                pass

    def _review_timeline(self) -> None:
        """Timeline row *Review*: a diamond per item in its tier's colour, filled when done; a ring around the item shown."""
        if self.headless or self._panel is None:
            return
        tl = self.get_timeline()
        tl.remove_timeline_plot(REVIEW_ROW)
        s = self._panel.session
        if s is None or not s.queue:
            return
        groups: dict[tuple, list] = {}
        for it in s.queue:
            groups.setdefault((it["tier"], bool(s.state(it))), []).append((int(it["start timestamp [ns]"]), 0.0))
        clear = QColor(0, 0, 0, 0)
        for n, ((tier, done), points) in enumerate(sorted(groups.items())):
            c = QColor(TIER_COLOURS.get(tier, "#9a9ca3"))
            tl.add_timeline_plot(REVIEW_ROW, points, pen=None, symbol="d", symbolSize=11, symbolPen=QPen(c, 2),
                                 symbolBrush=c if done else clear, tooltip=self._review_tooltip if n == 0 else None)
        it = self._panel.item
        if it is not None:
            tl.add_timeline_plot(REVIEW_ROW, [(int(it["start timestamp [ns]"]), 0.0)], pen=None, symbol="o", symbolSize=19,
                                 symbolPen=QPen(QColor("#ffffff"), 2), symbolBrush=clear)
        tl.register_data_point_action(REVIEW_ROW, "Review this item", self._review_point)

    def _review_item_near(self, ts: int) -> int | None:
        s = self._panel.session if self._panel is not None else None
        if s is None or not s.queue:
            return None
        return int(np.argmin([abs(int(it["start timestamp [ns]"]) - int(ts)) for it in s.queue]))

    def _review_tooltip(self, context: object) -> str:
        k = self._review_item_near(context.timestamp_ns)
        if k is None:
            return ""
        s, it = self._panel.session, self._panel.session.queue[k]
        return (f"<b>{self._panel._name(it)}</b> · tier {it['tier']} · {html.escape(s.state(it) or 'not reviewed')}<br>"
                f"{html.escape(it['why'])}<br>right-click: Review this item")

    def _review_point(self, point: tuple) -> None:
        k = self._review_item_near(int(point[0]))
        if k is not None:
            if self._dock is not None:
                self._dock.show()
                self._dock.raise_()
            self._panel.review_select(k)

    def _fixation_at(self, ts: int) -> int | None:
        f = self._panel.session.fixations if self._panel is not None and self._panel.session is not None else None
        if f is None:
            return None
        hit = f[(f["start timestamp [ns]"] <= ts) & (f["end timestamp [ns]"] >= ts)]
        return int(hit["fixation id"].iloc[0]) if len(hit) else None

    def _scene_crop(self, idx: int, gaze_px) -> QImage | None:
        """CROP_PX x CROP_PX of the scene frame around the gaze, with a cross at the gaze (review mode)."""
        try:
            img = np.asarray(self.recording.scene[idx].bgr)
        except Exception:  # noqa: BLE001 - display only
            return None
        h, w = img.shape[:2]
        cx, cy = (int(round(v)) for v in gaze_px) if gaze_px is not None else (w // 2, h // 2)
        x0, y0 = int(np.clip(cx - CROP_PX // 2, 0, max(0, w - CROP_PX))), int(np.clip(cy - CROP_PX // 2, 0, max(0, h - CROP_PX)))
        crop = np.ascontiguousarray(img[y0:y0 + CROP_PX, x0:x0 + CROP_PX, ::-1])
        q = QImage(crop.data, crop.shape[1], crop.shape[0], 3 * crop.shape[1], QImage.Format.Format_RGB888).copy()
        if gaze_px is not None:
            p = QPainter(q)
            p.setPen(QPen(QColor("#eb6834"), 2))
            gx, gy = cx - x0, cy - y0
            p.drawLine(gx - 12, gy, gx - 4, gy)
            p.drawLine(gx + 4, gy, gx + 12, gy)
            p.drawLine(gx, gy - 12, gx, gy - 4)
            p.drawLine(gx, gy + 4, gx, gy + 12)
            p.end()
        return q

    def _load_aoi_stats(self, export_dir: str) -> None:
        """AOI statistics of an export for the AOI window, if that export was made with the current image."""
        try:
            out = Path(export_dir)
            summary = json.loads((out / "summary.json").read_text())
            if self._ref is None or summary["reference_image"]["sha256"] != self._ref.sha256 or not (out / "aoi_metrics.csv").is_file():
                return
            metrics = pd.read_csv(out / "aoi_metrics.csv")
        except Exception:  # noqa: BLE001 - display only; a missing or old export is not an error
            return
        when = str(summary.get("created_utc", ""))[:16].replace("T", " ")
        self._aoi_stats = (metrics, f"Statistics of the export of {when} UTC (export window) in {out}.")
        if self._view is not None:
            self._view.set_stats(*self._aoi_stats)

    def export(self, destination: Path = Path()) -> None:
        """Write mapped data and figures for the export window to ``destination/reference_image_mapper``."""
        if not self._reference_ok():
            logger.warning("Reference Image Mapper: no reference image selected, nothing exported")
            return
        if self.headless:
            for _ in self.bg_export(str(destination)):
                pass
            return
        self._start_job("export", "Reference Image Mapper export", "ReferenceImageMapperPlugin.bg_export", str(destination))

    def bg_export(self, destination: str) -> T.Generator[ProgressUpdate, None, None]:
        title = "Exporting (frames not yet localized are localized first)"
        if not self._prepare():
            self._write_status(state="failed", message="Export: reference image or recording missing")
            raise RuntimeError("reference image or recording missing")
        out = Path(destination) / "reference_image_mapper"
        window = None
        try:
            window = tuple(int(v) for v in self.app.get_export_window())
        except Exception:  # noqa: BLE001 - no export window (e.g. scripted use)
            pass
        cfg = self._config()

        def work(on_status: T.Callable[[dict], None]) -> dict:
            res = rim_pipeline.run(
                self._rec_dir(), Path(self._reference_image), out, cfg, window=window,
                validation_video=self._validation_video, cache_dir=self._cache_dir(), missing_calibration="typical",
                on_status=on_status, workers=self._cores, frame_step=self.frame_step,
            )
            loc, gz = res.summary["localization"], res.summary["gaze"]
            msg = (f"Export written to {out}\nReference image found in {loc['frames_localized']:,} of "
                   f"{loc['frames_analysed']:,} analysed frames; {gz['mapped']:,} of {gz['samples_in_window']:,} gaze samples mapped "
                   f"(speed/accuracy {self._quality}).")
            if "frames_tracked" in loc:
                msg += (f"\nFill gaps: {loc['frames_tracked']:,} frames tracked, {gz['mapped_via_tracked_frame']:,} gaze samples "
                        "mapped via them (marked in the CSVs; amber in report.html and validation video).")
            if res.summary.get("aois"):
                msg += f"\nAOI statistics for {res.summary['aois']['count']} AOIs: aoi_metrics.csv (table in the AOI window)."
            return {"message": msg, "output": str(out)}

        yield from self._run_with_status(title, work)
        logger.info("Reference Image Mapper export written to %s", out)

    # ---------------------------------------------------------------- rendering
    def frame_state(self, scene_idx: int) -> tuple[str, np.ndarray | None]:
        if self._table is None or not (0 <= scene_idx < len(self._table)) or self._localizer is None:
            return "", None
        if self._table.status[scene_idx] == NOT_PROCESSED and self.frame_step > 1:
            # frames were skipped: show the nearest analysed frame (within one step)
            lo, hi = max(0, scene_idx - self.frame_step), min(len(self._table), scene_idx + self.frame_step + 1)
            cand = [i for i in range(lo, hi) if self._table.status[i] != NOT_PROCESSED]
            if cand:
                scene_idx = min(cand, key=lambda i: abs(i - scene_idx))
        status = str(self._table.status[scene_idx])
        if status != LOCALIZED:
            return status, None
        return status, self._localizer.project_outline(self._table.H[scene_idx])

    def status_on_video(self) -> str:
        """Text of the status box on the scene video ('' = hidden): while a job runs, then ~15 s."""
        recent = self._job is not None or time.monotonic() - self._status_time < STATUS_SECONDS
        return self._status_text if self._show_status and recent else ""

    def render(self, painter: QPainter, time_in_recording: int) -> None:
        rec = self.recording
        if rec is None:
            return
        if text := self.status_on_video():
            draw_status(painter, "Reference Image Mapper 2D: " + text, int(rec.scene.width), int(rec.scene.height))
        if self._table is None:
            return
        idx = self.get_scene_idx_for_time(time_in_recording)
        if idx < 0 or self.is_time_gray(time_in_recording):
            return
        status, outline = self.frame_state(idx)
        if self._show_outline:
            draw_overlay(painter, status, outline)
        view = self._view is not None and self._view.isVisible()
        panel = self._panel is not None and self._panel.isVisible()
        if view or panel:
            pts, text = self._mapped_gaze(idx, status)
            if view:
                self._view.update_view(pts, text)
            if panel:
                gaze_plugin = Plugin.get_instance_by_name("GazeDataPlugin")
                g = gaze_plugin.get_gazes_for_scene(idx) if gaze_plugin is not None else []
                crop = self._scene_crop(idx, np.asarray(g.point, dtype=float).mean(axis=0) if len(g) else None)
                self._panel.update_frame(idx, int(time_in_recording), pts, crop)

    def _mapped_gaze(self, idx: int, status: str) -> tuple[np.ndarray, str]:
        """Mean mapped gaze of scene frame ``idx`` (reference px; none if not localized) and a line about it."""
        pts = np.zeros((0, 2))
        text = f"frame {idx}: {status or 'not processed'}"
        gaze_plugin = Plugin.get_instance_by_name("GazeDataPlugin")
        if status == LOCALIZED and gaze_plugin is not None:
            g = gaze_plugin.get_gazes_for_scene(idx)
            if len(g):
                cfg = self._config()
                xy, t = np.asarray(g.point, dtype=float), np.asarray(g.time, dtype=np.int64)
                m = map_points(xy, t, self._table, self._camera, cfg.mapping)
                ok = m["status"] == "mapped"
                text += f" - {int(ok.sum())}/{len(m)} gaze samples mapped"
                if not ok.any():  # e.g. an isolated detection: Interpolate needs the frames on both sides of a sample.
                    # Shown through this frame's own detection (what Review judges); display only, the export is unchanged.
                    m = map_points(xy, t, self._table, self._camera, replace(cfg.mapping, sync="backward"))
                    ok = m["status"] == "mapped"
                    text += " (ring: through this frame alone, display only)" if ok.any() else ""
                pts = m.loc[ok, ["x", "y"]].to_numpy().mean(axis=0, keepdims=True) if ok.any() else pts
        return pts, text
