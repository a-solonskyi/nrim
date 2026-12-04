"""Neon Player plugin: source-level checks, Qt drawing, packaging and a headless run inside Neon Player.

These tests use the Neon Player *source* package (pupil-labs-neon-player) under Qt's offscreen
platform. They do not cover the packaged desktop application, a real display, or user interaction.
"""

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("pupil_labs.neon_player", reason="Neon Player not installed")
pytestmark = pytest.mark.neon_player
from nrim.pipeline import run as rim_run  # noqa: E402
from test_review import gap  # noqa: E402,F401 - fixture: a fixation in a gap of the e2e recording


@pytest.fixture(scope="module")
def plugin_module():
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    sys.path.insert(0, str(ROOT / "neon_player_plugin"))
    import nrim_plugin as mod

    yield mod
    sys.path.remove(str(ROOT / "neon_player_plugin"))


def test_plugin_class_is_registered(plugin_module):
    from pupil_labs.neon_player import Plugin

    cls = plugin_module.ReferenceImageMapperPlugin
    assert issubclass(cls, Plugin) and cls in Plugin.known_classes
    for prop in ("reference_image", "reference_check", "analyse", "start_event", "end_event", "speed_vs_accuracy", "cpu_cores", "sync",
                 "show_outline", "show_status_on_video", "export_validation_video", "job_controls",
                 "heatmap_palette", "heatmap_smoothing", "heatmap_opacity", "heatmap_background"):
        assert isinstance(getattr(cls, prop), property)
    for act in ("locate_reference_image", "stop", "show_reference_view", "show_review", "export"):  # buttons in JobControls
        assert callable(getattr(cls, act))
    assert not getattr(cls, "_actions", {})  # no large "title + button" action blocks
    assert callable(cls.bg_localize) and callable(cls.bg_export)


def test_plugin_instantiates_without_neon_player_app(plugin_module):
    p = plugin_module.ReferenceImageMapperPlugin()
    assert p.sync.value == "interpolate" and p.frame_state(0) == ("", None)


def test_speed_accuracy_levels(plugin_module):
    levels = plugin_module.QUALITY_LEVELS
    assert sorted(levels) == [1, 2, 3, 4, 5]
    steps = [levels[k][0] for k in range(1, 6)]
    scales = [levels[k][1] for k in range(1, 6)]
    assert steps == sorted(steps, reverse=True) and scales == sorted(scales) and levels[5][:2] == (1, 1.0)
    p = plugin_module.ReferenceImageMapperPlugin()
    assert p.speed_vs_accuracy == 5 and p.frame_step == 1 and 1 <= p.cpu_cores <= plugin_module.MAX_CORES
    p._quality = 2
    assert p.frame_step == 3
    state = p.to_dict(recursive=True)
    assert "frame_step" not in state and state["speed_vs_accuracy"] == 2 and "cpu_cores" in state


def test_settings_panel_layout(plugin_module):
    """Development plan 4d: compact button row, readable labels, event fields only for 'between events'."""
    import time

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QToolButton
    from qt_property_widgets.widgets import PropertyForm

    mod = plugin_module
    p = mod.ReferenceImageMapperPlugin()
    form = PropertyForm(p)
    form.resize(form.sizeHint())
    form.show()
    QApplication.processEvents()
    w, labels = form.property_widgets, {name: form._widget_labels[wd].text() for name, wd in form.property_widgets.items() if wd in form._widget_labels}

    ctl = w["job_controls"]
    assert [b.text() for b in ctl.buttons.values()] == ["Locate", "Stop", "Export", "AOI", "Review fixations"]
    assert all(b.toolTip() and b.accessibleName() == b.text() for b in ctl.buttons.values())
    b = list(ctl.buttons.values())
    assert all(not x.icon().isNull() and x.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly for x in b[:3])  # start/stop/export
    assert all(x.icon().isNull() for x in b[3:]) and b[3].width() == b[4].width()  # AOI and Review fixations: equally wide
    assert mod.ReferenceImageMapperPlugin.label == "NRIM 2D"
    assert labels["cpu_cores"] == "CPU cores" and labels["export_validation_video"] == "Validation video" and "job_controls" not in labels and "frame_step" not in w
    items = lambda name: [w[name].widget.itemText(i) for i in range(w[name].widget.count())]  # noqa: E731
    assert items("analyse") == ["Export window", "Between two events", "Whole recording"]
    assert items("sync") == ["Interpolate", "Nearest frame", "Previous frame"]
    assert w["reference_image"].filter == mod.IMAGE_FILTER and "*.png" in mod.IMAGE_FILTER

    # start/end event only for 'Between two events' (changed through the drop-down, as a user would)
    ev = [w["start_event"], w["end_event"], form._widget_labels[w["start_event"]]]
    assert not any(x.isVisible() for x in ev)
    w["analyse"].widget.setCurrentIndex(1)
    QApplication.processEvents()
    assert p.analyse == mod.AnalysisRange.BetweenEvents and all(x.isVisible() for x in ev)
    w["analyse"].widget.setCurrentIndex(2)
    assert p.analyse == mod.AnalysisRange.WholeRecording and not any(x.isVisible() for x in ev)
    assert p.to_dict()["analyse"] == mod.AnalysisRange.WholeRecording and "job_controls" not in p.to_dict()

    # nothing truncated at the panel's natural width
    QApplication.processEvents()
    for lbl in form.findChildren(QLabel):
        if lbl.isVisible() and not lbl.wordWrap():
            assert lbl.width() >= lbl.sizeHint().width(), lbl.text()
    for x in form.findChildren(QToolButton) + form.findChildren(QComboBox):
        if x.isVisible():
            assert x.width() >= x.sizeHint().width(), x

    # one-line status under the buttons; video box hides STATUS_SECONDS after the last message
    p._set_status("Locate: 40 % (400 / 1,000 frames)\nsecond line")
    assert ctl.status.text() == "Locate: 40 % (400 / 1,000 frames)" and "second line" in ctl.status.toolTip()
    assert p.status_on_video().startswith("Locate: 40 %")
    p._status_time = time.monotonic() - mod.STATUS_SECONDS - 1
    assert p.status_on_video() == ""
    p._job = object()  # a running job keeps it visible
    assert p.status_on_video() != ""
    p._job = None
    p._set_status("done")
    p.show_status_on_video = False
    assert p.status_on_video() == "" and ctl.status.text() == "done"
    form.close()


def test_help_buttons_explain_every_control(plugin_module):
    """Development plan 4a: a "?" next to every setting and the button row, a Help button in the header."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QToolButton
    from qt_property_widgets.widgets import PropertyForm

    mod = plugin_module
    p = mod.ReferenceImageMapperPlugin()
    p.analyse = mod.AnalysisRange.BetweenEvents  # show the event fields too
    p._check_text = "RISKY: ..."  # and the reference-check warning
    form = PropertyForm(p)
    form.show()
    QApplication.processEvents()
    shown = {name for name, wd in form.property_widgets.items() if wd.isVisible()}
    assert "start_event" in shown and "reference_check" in shown and "fill_gaps" in shown and len(shown) == 17
    keys = set()
    for name in shown:
        q = [b for b in form.property_widgets[name].findChildren(QToolButton) if b.text() == "?"]
        assert len(q) == 1, name
        q[0].click()
        pop = mod.HelpPopup.instance
        title, text = mod.HELP["buttons" if name == "job_controls" else name]
        assert pop.isVisible() and pop.isWindow() and pop.toPlainText().startswith(title) and text.split()[2] in pop.toPlainText()
        assert pop.screen().availableGeometry().contains(pop.frameGeometry())  # fully on screen
        assert not pop.verticalScrollBar().isVisible()  # every text fits without scrolling
        assert pop.windowType() == Qt.WindowType.Tool  # not Popup: a Qt popup grabs all input and stalled Neon Player
        # closes with its x, with Esc, and when the focus goes to another window (a click elsewhere)
        [lambda: pop.close_button.click(), lambda: QTest.keyClick(pop, Qt.Key.Key_Escape),
         lambda: (form.activateWindow(), QApplication.processEvents())][len(keys) % 3]()
        assert not pop.isVisible(), name
        keys.add("buttons" if name == "job_controls" else name)
    assert keys | {"aois", "review"} == set(mod.HELP)  # every text is used, every control has one (Reference view: test_aoi_editor,
    # Review panel: test_review_panel)
    assert p.header_action.name == "Help"
    p.header_action.callback()
    whole = mod.HelpWindow.instance.toPlainText()
    assert all(title in whole for title, _ in mod.HELP.values()) and "method.md" in whole
    assert mod.docs_dir() == ROOT / "docs"
    form.close()
    mod.HelpWindow.instance.close()


def test_reference_check_warning(plugin_module, tmp_path):
    """Development plan 7: selecting a weak image shows a warning with advice (and a "?") under the image."""
    import cv2
    from PySide6.QtWidgets import QApplication, QToolButton
    from qt_property_widgets.widgets import PropertyForm

    from nrim.checker import ReferenceCheck
    from nrim.synthetic import make_reference_image

    mod = plugin_module
    p = mod.ReferenceImageMapperPlugin()
    weak = tmp_path / "weak.png"
    cv2.imwrite(str(weak), make_reference_image(0, style="low_texture"))
    p.reference_image = str(weak)  # no Neon Player app: no background thread
    form = PropertyForm(p)
    form.show()
    QApplication.processEvents()
    w = form.property_widgets["reference_check"]
    assert not w.isVisible() and w not in form._widget_labels  # full-width row above the buttons, no label
    assert "reference_check" not in p.to_dict()

    p._check_reference(str(weak))  # the worker function, run here synchronously: real check of the file
    QApplication.processEvents()
    assert w.isVisible() and w.text.text().startswith("Image check: UNLIKELY") and "Not found in the simulation" in w.text.text()
    assert "Reference image check: UNLIKELY" in p.job_controls
    assert [b.text() for b in w.findChildren(QToolButton)] == ["?"]
    shown = w.text.text()
    assert shown.count("\n- ") <= 2 and "hover for more advice" in shown and "Photograph the target frontally" in w.text.toolTip()
    assert max(len(x) for x in shown.splitlines()) <= mod.WRAP_CHARS  # wrapped by characters: no sideways scrolling

    good = ReferenceCheck("x", rating="good", min_size=0.05, max_angle=60)
    p._on_reference_checked(("another_image.png", good))  # result for an image that is no longer selected
    assert w.isVisible()
    p._on_reference_checked((str(weak), good))
    QApplication.processEvents()
    assert not w.isVisible() and "GOOD" in p.job_controls
    p.reference_image = ""  # selecting another image clears the old warning at once
    assert p._check_text == ""
    form.close()


def test_heatmap_settings(plugin_module):
    """Development plan 4b: palette, smoothing, opacity and background reach the export config and are saved."""
    from nrim.config import HEATMAP_PALETTES

    p = plugin_module.ReferenceImageMapperPlugin()
    assert (p.heatmap_palette, p.heatmap_smoothing, p.heatmap_opacity, p.heatmap_background) == ("blue", 2.5, 90, "gray")
    p.heatmap_palette, p.heatmap_smoothing, p.heatmap_opacity, p.heatmap_background = "cividis", 4.0, 60, "color"
    hm = p._heatmap  # passed to MapperConfig(heatmap=...) by _config(), which needs the running app
    assert (hm.palette, hm.sigma_frac, hm.max_alpha, hm.background) == ("cividis", 0.04, 0.6, "color")
    state = p.to_dict()
    assert state["heatmap_palette"] == "cividis" and state["heatmap_smoothing"] == 4.0
    p.heatmap_palette, p.heatmap_smoothing, p.heatmap_opacity = "jet", 99, 0  # out of range (e.g. edited settings file)
    assert (p.heatmap_palette, p.heatmap_smoothing, p.heatmap_opacity) == ("blue", 10.0, 10)
    from qt_property_widgets.widgets import PropertyForm

    w = PropertyForm(p).property_widgets["heatmap_palette"].widget
    assert [w.itemData(i) for i in range(w.count())] == list(HEATMAP_PALETTES) and w.itemText(0) == "Blue (default)"


def test_outline_segments_split_at_nan(plugin_module):
    pts = np.array([[0, 0], [1, 1], [np.nan, np.nan], [2, 2], [3, 3], [4, 4], [np.nan, 1]])
    segs = plugin_module.outline_segments(pts)
    assert [len(s) for s in segs] == [2, 3]


def test_draw_overlay_paints_outline_and_rejection(plugin_module):
    from PySide6.QtGui import QImage, QPainter

    img = QImage(400, 300, QImage.Format.Format_RGB32)
    img.fill(0)
    p = QPainter(img)
    plugin_module.draw_overlay(p, "localized", np.array([[50, 50], [350, 50], [350, 250], [50, 250], [50, 50]], float))
    p.end()
    c = img.pixelColor(200, 50)
    assert c.green() > 120 and c.red() < 60  # green outline
    img2 = QImage(800, 200, QImage.Format.Format_RGB32)
    img2.fill(0)
    p = QPainter(img2)
    plugin_module.draw_overlay(p, "too_few_inliers", None)
    p.end()
    arr = np.frombuffer(img2.constBits(), np.uint8).reshape(200, 800, 4)
    assert (arr[..., 2] > 150).sum() > 50  # red rejection text drawn


def test_status_box_and_summary_text(plugin_module):
    from PySide6.QtGui import QImage, QPainter

    img = QImage(1600, 1200, QImage.Format.Format_RGB32)
    img.fill(0)
    p = QPainter(img)
    plugin_module.draw_status(p, "NRIM 2D: 40 % (400 / 1,000 frames)", 1600, 1200)
    p.end()
    arr = np.frombuffer(img.constBits(), np.uint8).reshape(1200, 1600, 4)
    assert (arr[1125:1178, 25:600, :3].min(axis=2) > 220).mean() > 0.5  # white box at the bottom left
    assert (arr[:1000, :, :3] == 0).all()  # nothing drawn elsewhere
    zero = plugin_module.summary_text({"frames": 1395, "localized": 0, "reasons": {"too_few_inliers": 1385}, "max_inliers": 11}, 25)
    assert "0 of 1,395" in zero and "too_few_inliers" in zero and "11 consistent" in zero and "3D display" in zero
    ok = plugin_module.summary_text({"frames": 100, "localized": 90, "reasons": {"too_few_matches": 10}, "max_inliers": 300}, 25)
    assert "90 of 100" in ok and "3D display" not in ok


def test_reference_view_renders(plugin_module):
    from nrim.synthetic import make_reference_image

    v = plugin_module.ReferenceView(make_reference_image(1, 300, 400))
    v.update_view(np.array([[150.0, 200.0]]), "frame 3: localized")
    assert not v.canvas.grab().isNull() and v._status.text() == "frame 3: localized"


def test_aoi_editor(plugin_module, tmp_path, monkeypatch):
    """Plan item 1: draw rectangles and polygons with the mouse, pointer (key V): select, move, reshape; rename, recolour
    (colour square, right-click menu), grid, import, delete (button, key, menu); every change is saved next to the image;
    statistics table; an unreadable AOI file is never overwritten."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QAbstractItemView, QApplication, QLineEdit, QToolButton

    from nrim.aoi import load_aois, rectangle, save_aois
    from nrim.synthetic import make_reference_image

    mod = plugin_module
    img = make_reference_image(1, 300, 400)
    f = tmp_path / "poster.aois.json"
    v = mod.ReferenceView(img, f, "abc", "poster.png")
    v.show()
    v.activateWindow()  # window shortcuts (V, delete) need the active window
    QApplication.processEvents()
    c = v.canvas
    at = lambda x, y: c.to_widget(x, y).toPoint()  # noqa: E731 - reference px -> widget px
    tol = 1.5 / c._fit()[0]  # one widget pixel, in reference px
    saved = lambda: load_aois(f, 300, 400)[0]  # noqa: E731
    left = Qt.MouseButton.LeftButton

    assert v.mode_buttons[""].isChecked() and c.mode == ""  # starts with the pointer
    assert list(v.buttons) == ["Grid", "Import", "Colour", "Delete"]  # no "..." (user, 2026-11-29)
    for b in (v.mode_buttons[""], v.buttons["Delete"]):  # icons: mouse pointer, bin; the name for screen readers
        assert not b.icon().isNull() and b.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly and b.accessibleName()
    v.mode_buttons["rectangle"].click()  # drag a rectangle
    QTest.mousePress(c, left, pos=at(20, 30))
    QTest.mouseMove(c, at(80, 90))
    QTest.mouseRelease(c, left, pos=at(120, 130))
    assert [a["name"] for a in saved()] == ["AOI 1"] and saved()[0]["shape"] == "rectangle"
    assert np.allclose(saved()[0]["points"], [[20, 30], [120, 30], [120, 130], [20, 130]], atol=tol)
    QTest.mouseClick(c, left, pos=at(50, 50))  # a click (no drag) draws nothing
    assert len(v.aois) == 1

    v.mode_buttons["polygon"].click()  # polygon: clicks, closed by a double-click
    assert c.mode == "polygon" and not v.mode_buttons["rectangle"].isChecked()
    for x, y in ((200, 50), (280, 60), (260, 200)):
        QTest.mouseClick(c, left, pos=at(x, y))
    QTest.mouseDClick(c, left, pos=at(190, 180))
    poly = saved()[1]
    assert poly["name"] == "AOI 2" and poly["shape"] == "polygon" and np.allclose(poly["points"], [[200, 50], [280, 60], [260, 200], [190, 180]], atol=tol)
    for x, y in ((10, 300), (60, 300)):  # Esc cancels a polygon being drawn
        QTest.mouseClick(c, left, pos=at(x, y))
    QTest.keyClick(c, Qt.Key.Key_Escape)
    assert c.draft == [] and len(v.aois) == 2

    v.mode_buttons["polygon"].click()
    QTest.keyClick(c, Qt.Key.Key_V)  # V: back to the pointer
    assert c.mode == "" and v.mode_buttons[""].isChecked() and not v.mode_buttons["polygon"].isChecked()
    QTest.mouseClick(c, left, pos=at(60, 60))
    assert c.selected == 0 and v.table.selectedIndexes()[0].row() == 0
    QTest.mousePress(c, left, pos=at(120, 130))  # drag a corner of the selected rectangle; the opposite one stays
    QTest.mouseMove(c, at(150, 170))
    QTest.mouseRelease(c, left, pos=at(150, 170))
    assert np.allclose(saved()[0]["points"], [[20, 30], [150, 30], [150, 170], [20, 170]], atol=tol)
    QTest.mousePress(c, left, pos=at(60, 60))  # drag the AOI itself: moved as a whole
    QTest.mouseMove(c, at(70, 65))
    QTest.mouseRelease(c, left, pos=at(80, 75))
    assert np.allclose(saved()[0]["points"], [[40, 45], [170, 45], [170, 185], [40, 185]], atol=2 * tol)
    QTest.mousePress(c, left, pos=at(250, 100))  # drag an unselected AOI: selects and moves it; never off the image
    QTest.mouseMove(c, at(400, 100))
    QTest.mouseRelease(c, left, pos=at(400, 100))
    assert c.selected == 1 and max(x for x, _ in saved()[1]["points"]) == pytest.approx(299.5, abs=tol)
    edits = []
    c.edited.connect(lambda: edits.append(1))
    QTest.mouseClick(c, left, pos=at(60, 60))  # a click selects; it does not move or save anything
    assert c.selected == 0 and not edits
    poly = saved()[1]

    v.table.item(0, 1).setText("logo")  # rename in the table; names stay unique; empty = unchanged
    v.table.item(1, 1).setText("logo")
    v.table.item(1, 1).setText("  ")
    v.set_color(0, "#123456")
    assert [(a["name"], a["color"]) for a in saved()][:2] == [("logo", "#123456"), ("logo (2)", poly["color"])]
    v.add_grid(2, 2)
    other = tmp_path / "other.aois.json"
    save_aois(other, [rectangle("logo", 1, 1, 9, 9)], 300, 400)
    assert v.import_file(other) == 1
    save_aois(other, [rectangle("x", 1, 1, 9, 9)], 600, 400)
    with pytest.raises(ValueError, match="600 x 400"):
        v.import_file(other)
    assert [a["name"] for a in saved()] == ["logo", "logo (2)", "r1c1", "r1c2", "r2c1", "r2c2", "logo (3)"]
    v.table.selectRow(2)
    assert c.selected == 2
    v.delete_selected()  # Delete button
    assert [a["name"] for a in saved()] == ["logo", "logo (2)", "r1c2", "r2c1", "r2c2", "logo (3)"] and c.selected == -1
    QTest.mouseClick(c, left, pos=at(260, 300))  # r2c2: select on the image, delete with the (Mac) delete key
    QTest.keyClick(c, Qt.Key.Key_Backspace)
    assert [a["name"] for a in saved()] == ["logo", "logo (2)", "r1c2", "r2c1", "logo (3)"]

    # table: click the colour square -> colour dialog; right-click menu: rename / colour / delete
    monkeypatch.setattr(mod.QColorDialog, "getColor", lambda *a, **k: QColor("#abcdef"))
    QTest.mouseClick(v.table.viewport(), left, pos=v.table.visualItemRect(v.table.item(1, 0)).center())
    assert c.selected == 1 and saved()[1]["color"] == "#abcdef"
    menu = v.row_menu(3)
    assert [a.text() for a in menu.actions()] == ["Rename", "Colour...", "Delete"] and c.selected == 3
    menu.actions()[2].trigger()
    assert [a["name"] for a in saved()] == ["logo", "logo (2)", "r1c2", "logo (3)"]
    v.set_mode("rectangle")
    v.row_menu(2).actions()[0].trigger()  # Rename opens the name editor; typing (also V / delete key) edits the text
    QApplication.processEvents()
    ed = [e for e in v.table.findChildren(QLineEdit) if e.isVisible()][0]
    assert v.table.state() == QAbstractItemView.State.EditingState and ed.height() >= v.table.rowHeight(2) - 2
    QTest.keyClicks(ed, "vv")
    QTest.keyClick(ed, Qt.Key.Key_Backspace)
    QTest.keyClick(ed, Qt.Key.Key_Return)
    QApplication.processEvents()  # Qt commits the edit in a queued call
    assert [a["name"] for a in saved()] == ["logo", "logo (2)", "v", "logo (3)"] and c.mode == "rectangle"  # no shortcut fired
    v.set_mode("")
    pix = c.grab().toImage()
    assert any(pix.pixelColor(x, y).name() == "#123456" for x in range(pix.width()) for y in range(0, pix.height(), 2))

    # statistics of an export, matched by name; editing afterwards says the numbers are outdated
    v.set_stats(pd.DataFrame({"aoi": ["logo"], "fixations": [3], "time to first fixation [ms]": [1250.0],
                              "total fixation duration [ms]": [900.0], "gaze dwell [ms]": [1000.0], "dwell share of exposure": [0.25]}), "Export X.")
    assert [v.table.item(0, k).text() for k in range(2, 7)] == ["3", "1.25", "0.90", "1.00", "25.0"]
    assert v.table.item(1, 2).text() == "-" and "Export X." in v._note.text() and "edited since" not in v._note.text()
    v.set_color(1, "#00ff00")
    assert "edited since" in v._note.text()

    # the "?" explains the AOI tools in a pop-up that fits without scrolling
    q = [b for b in v.findChildren(QToolButton) if b.text() == "?"]
    q[0].click()
    pop = mod.HelpPopup.instance
    assert len(q) == 1 and pop.toPlainText().startswith(mod.HELP["aois"][0]) and not pop.verticalScrollBar().isVisible()
    pop.close()

    # an AOI file that cannot be read is never overwritten
    broken = tmp_path / "broken.aois.json"
    broken.write_text('{"format": "neon-rim AOIs", "aois": [{"name": "a"}]}')
    before = broken.read_bytes()
    v2 = mod.ReferenceView(img, broken)
    v2.add_grid(1, 2)
    assert broken.read_bytes() == before and "not read" in v2._note.text() and len(v2.aois) == 2
    v.close()
    v2.close()


def test_aoi_labels_readable_on_dark_image(plugin_module):
    """User request: AOI names on a light background (black text on dark image parts was unreadable)."""
    from PySide6.QtWidgets import QApplication

    from nrim.aoi import rectangle

    v = plugin_module.ReferenceView(np.zeros((400, 300, 3), np.uint8))  # black image
    v.aois.append(rectangle("logo", 50, 50, 250, 350))
    v.show()
    QApplication.processEvents()
    c = v.canvas
    img = c.grab().toImage()
    corner = c.to_widget(50, 50)
    label = [img.pixelColor(int(corner.x()) + dx, int(corner.y()) + dy).lightness() for dx in (6, 8) for dy in (6, 8)]
    inside = img.pixelColor(int(c.to_widget(150, 300).x()), int(c.to_widget(150, 300).y())).lightness()
    assert min(label) > 200 and inside < 60  # light label at the AOI's corner, the image stays dark elsewhere
    v.close()


def test_aoi_name_editor_readable_in_neon_player_theme(plugin_module):
    """User report: renaming showed no visible field in Neon Player. Its theme (rules copied from Neon Player 6.1.1
    ui/main_window.py) pads table cells by 20 px, which left the name editor 0 px high, grey on dark."""
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtWidgets import QApplication, QLineEdit

    from nrim.aoi import rectangle
    from nrim.synthetic import make_reference_image

    app = QApplication.instance()
    old = (app.styleSheet(), app.palette())
    app.setPalette(QPalette(QColor("#1c2021")))
    app.setStyleSheet("""QWidget { font-family: arial; font-size: 11pt; color: #a09fa6; }
        QTableWidget, QHeaderView { background: transparent; border: none; }
        QTableWidget::item { border-bottom: 1px solid #292d2d; padding: 20px; padding-left: 0px; }
        QTableWidget::item:selected { background: #292d2d; }""")
    try:
        v = plugin_module.ReferenceView(make_reference_image(1, 300, 400))
        v.aois.append(rectangle("logo", 1, 1, 50, 50))
        v._fill_table()
        v.show()
        v.table.editItem(v.table.item(0, 1))
        QApplication.processEvents()
        ed = [e for e in v.table.findChildren(QLineEdit) if e.isVisible()][0]
        img = ed.grab().toImage()
        light = np.array([[QColor(img.pixel(x, y)).lightness() for x in range(img.width())] for y in range(img.height())])
        assert ed.height() >= v.table.visualItemRect(v.table.item(0, 1)).height() - 2 >= 20  # the whole cell
        assert np.median(light) > 230 and light.min() < 140  # light field with a contrasting border/selection
        v.close()
    finally:
        app.setStyleSheet(old[0])
        app.setPalette(old[1])


def test_aoi_statistics_from_export(plugin_module, tmp_path):
    """The Reference view shows aoi_metrics.csv of an export only if it was made with the selected image."""
    from types import SimpleNamespace

    p = plugin_module.ReferenceImageMapperPlugin()
    p._ref = SimpleNamespace(sha256="abc")
    (tmp_path / "summary.json").write_text(json.dumps({"reference_image": {"sha256": "abc"}, "created_utc": "2026-11-26T10:00:00+00:00"}))
    pd.DataFrame({"aoi": ["logo"], "fixations": [2]}).to_csv(tmp_path / "aoi_metrics.csv", index=False)
    p._load_aoi_stats(str(tmp_path))
    assert p._aoi_stats[0]["aoi"].tolist() == ["logo"] and "2026-11-26 10:00" in p._aoi_stats[1]
    p._aoi_stats = None
    p._ref = SimpleNamespace(sha256="other image")
    p._load_aoi_stats(str(tmp_path))
    p._load_aoi_stats(str(tmp_path / "missing"))
    assert p._aoi_stats is None


def test_review_panel(plugin_module, e2e_recording, gap, tmp_path):
    """Plan item 5, layout: the user's own edit of "Idea 1" - list grouped by what to do (only the current group open, finished
    items in Done), one line that says what to do, no decision buttons: click places, keys A, C, R, Shift+R, N, Shift+N, comma,
    period, Cmd+Z, F; the reasons are filled in. Zoom, the scene square, the right-click menu; everything is logged and an
    export applies it. Plus the timeline row "Review" (variant D) on a stand-in for Neon Player's timeline."""
    from types import MethodType, SimpleNamespace

    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QColor, QImage, QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QToolButton

    from nrim.review import effective, load_log
    from test_review import run_with, session

    mod = plugin_module
    log = tmp_path / "log.jsonl"
    s = session(e2e_recording.cloud_dir, e2e_recording.reference_path, gap["table"], log)
    s.reviewer = ""
    img = cv2.imread(str(e2e_recording.reference_path))
    mod.save_aois(tmp_path / "poster.aois.json", [mod.rectangle("whole", 0, 0, img.shape[1] - 1, img.shape[0] - 1)],
                  img.shape[1], img.shape[0], "")  # an AOI file next to the image: not shown in Review
    v = mod.ReviewPanel(img, "poster.png")
    seeks, steps, changed = [], [], []
    v.changed.connect(lambda: changed.append(1))
    t0 = int(s.table.frame_timestamps_ns[0])
    v.show()
    v.activateWindow()
    QApplication.processEvents()
    c = v.canvas
    key = lambda k, mods=Qt.KeyboardModifier.NoModifier: QTest.keyClick(c, k, mods)  # noqa: E731
    heads = lambda: [v.tree.topLevelItem(i) for i in range(v.tree.topLevelItemCount())]  # noqa: E731
    v.set_session(s, t0, seeks.append, steps.append, lambda: "tester", lambda ts: gap["fid"])
    assert len(v.rows) == len(s.queue) > 1 and v.k == v.order[0] == 0 and seeks == [s.queue[0]["start timestamp [ns]"]] and changed
    title, desc, _ = mod.GROUPS[s.queue[0]["tier"]]
    assert heads()[0].text(0) == f"{title.upper()}\t{desc}" and "\n" in v.rows[0].text(0)  # group title; two-line rows
    assert [h.isExpanded() for h in heads()] == [h is v.rows[0].parent() for h in heads()]  # only the current group open
    assert v.done_label.text() == f"0 of {len(s.queue)} done" and v.task.text() in ("Review fixations", "Review frames")
    assert c.zoom == 1.0 and c.center is None  # always the whole picture: no zooming to each item (it made the view jump)
    assert mod.plain_why("not_localized, inside a 1.5 s gap between localized frames") == "picture not found for 1.5 s around it"
    assert mod.plain_why("partially_mapped, reference localized 0.4 s away") == "partly mapped; picture found 0.4 s away"
    QTest.keyClick(v.tree, Qt.Key.Key_Down)  # arrow keys show the item, as a click does
    if v.k == 0:
        QTest.keyClick(v.tree, Qt.Key.Key_Down)  # the first press landed on a group title
    assert v.k == v.order[1] and seeks[-1] == s.queue[v.k]["start timestamp [ns]"]
    for _ in range(2):  # at most one group title in between
        if v.k != 0:
            QTest.keyClick(v.tree, Qt.Key.Key_Up)
    assert v.k == 0 and len(seeks) == 3

    k_gap = next(j for j, it in enumerate(s.queue) if it["fixation id"] == gap["fid"])
    v.review_select(k_gap)
    auto = s.row(gap["fid"], "automatic")["mapping status"]
    assert v.item_label.text().startswith("Is the blue ring" if auto == "mapped" else "Click the picture to place it")
    gx, gy = gap["gt"]
    c.look_at(gx, gy, 3.0)
    QTest.mouseClick(c, Qt.MouseButton.LeftButton, pos=c.to_widget(gx, gy).toPoint())  # click = place
    e = effective(load_log(log))[("fixation", gap["fid"])]
    assert e["action"] == "place" and e["reviewer"] == "tester" and e["note"] == ""
    assert e["reason"] == mod.REASONS["place"][1 if auto == "mapped" else 0]  # filled in: moved / not localized
    tol = 1.0 / c._fit()[0]
    assert abs(e["corrected"]["x"] - gx) <= tol and abs(e["corrected"]["y"] - gy) <= tol
    assert v.rows[v.k].parent().text(0).startswith("DONE\t") and v.rows[v.k].text(1) == "placed" and c.marks["placed"] is not None
    assert v.done_label.text().startswith("1 of") and v.k == k_gap  # placing keeps the item shown (to adjust it)

    v.update_frame(gap["hi"], int(s.table.frame_timestamps_ns[gap["hi"]]), np.zeros((0, 2)), None)  # Neon Player's frame
    key(Qt.Key.Key_R)  # reject the detection in this frame
    e = effective(load_log(log))[("frame", gap["hi"])]
    assert e["action"] == "reject" and e["reason"] == mod.REASONS["reject"][0]
    key(Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)  # undo (Cmd+Z on the Mac)
    assert ("frame", gap["hi"]) not in effective(load_log(log))

    other = next(j for j, it in enumerate(s.queue) if it["kind"] == "fixation" and it["fixation id"] != gap["fid"])
    v.review_select(other)
    fid = s.queue[v.k]["fixation id"]
    key(Qt.Key.Key_A)  # accept, then the next item still to do
    assert effective(load_log(log))[("fixation", fid)]["action"] == "accept"
    assert v.k != other and s.state(s.queue[v.k]) == "" and v.rows[other].parent().text(0).startswith("DONE\t")
    v.review_select(other)
    key(Qt.Key.Key_C)  # can't place: left unmapped, reason filled in
    assert effective(load_log(log))[("fixation", fid)]["reason"] == mod.REASONS["cannot_place"][2]
    i = v.order.index(v.k)
    key(Qt.Key.Key_N, Qt.KeyboardModifier.ShiftModifier)  # previous in list order
    assert v.k == v.order[max(0, i - 1)]
    key(Qt.Key.Key_Comma)
    key(Qt.Key.Key_Period)
    assert steps == [-1, 1]
    v.review_select(next(j for j, it in enumerate(s.queue) if it["fixation id"] == fid))
    frames = s.queue[v.k]["frames"]
    key(Qt.Key.Key_R, Qt.KeyboardModifier.ShiftModifier)  # reject all frames of the item that have a detection
    rej = {k for (kind, k), e in effective(load_log(log)).items() if kind == "frame" and e["action"] == "reject"}
    assert rej == set(s.rejectable(frames)) and rej
    assert s.queue[0]["fixation id"] == fid and v.rows[0].text(1) == "re-check"  # its verdict was on the old result
    assert heads()[0].text(0).startswith("RE-CHECK\t") and heads()[-1].text(0).startswith("DONE\t")
    done = heads()[-1]
    assert done.text(1) == str(done.childCount()) and not done.isExpanded()  # finished items: folded away

    z = c.zoom
    ev = QWheelEvent(QPointF(100, 100), c.mapToGlobal(QPointF(100, 100)), QPoint(), QPoint(0, 240), Qt.MouseButton.NoButton,
                     Qt.KeyboardModifier.ControlModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(c, ev)
    assert c.zoom > z
    key(Qt.Key.Key_F)
    assert c.zoom == 1.0 and c.center is None
    v.zoom_buttons[2].click()  # "+"
    assert c.zoom > 1.0
    v.zoom_buttons[1].click()  # "Fit"
    assert c.zoom == 1.0
    # the check mark at the right of the selected row accepts (as A); every new item shows the whole picture again
    j = next(j for j, it in enumerate(s.queue) if it["kind"] == "fixation" and not s.state(it)
             and s.row(it["fixation id"], "automatic")["mapping status"] == "mapped")
    c.zoom_at(QPointF(50, 50), 2.0)
    v.review_select(j)
    assert c.zoom == 1.0 and c.center is None and set(v.decide) == {"accept"}
    assert v.tree.itemWidget(v.rows[j], 1) is v.decide["accept"].parentWidget()  # on the selected row, not on the picture
    fj = s.queue[j]["fixation id"]
    v.decide["accept"].click()
    QTest.qWait(20)  # the action runs after the click returns (it rebuilds the list)
    assert effective(load_log(log))[("fixation", fj)]["action"] == "accept" and s.queue[v.k]["fixation id"] != fj  # next item
    v.review_select(j)
    v.review_select(v.order[0])  # another row: the marks of the previous one disappear at once
    assert [r for r in v.rows.values() if (w := v.tree.itemWidget(r, 1)) is not None and w.isVisible()] in ([], [v.rows[v.k]])
    # frames without a fixation (added to this queue): check mark and cross; the cross rejects the frames; a click on the
    # picture places nothing; gaze far outside the picture: a ring with an arrow at the edge, the picture stays
    f = next(i for i in range(*s.frame_range) if s.rejectable([i]) and ("frame", i) not in effective(load_log(log)))
    ts_f = int(s.table.frame_timestamps_ns[f])
    frames_item = {"tier": 4, "kind": "frames", "fixation id": None, "frames": (f,), "start timestamp [ns]": ts_f,
                   "end timestamp [ns]": ts_f, "why": f"frame {f}: isolated detection"}
    refresh = s.refresh
    s.refresh = lambda: (refresh(), s.queue.append(dict(frames_item)))
    s.refresh()
    v._fill_queue()
    v.review_select(len(s.queue) - 1)
    v.update_frame(f, ts_f, np.array([[-5000.0, -5000.0]]), None)
    shot = c.grab().toImage()
    assert set(v.decide) == {"accept", "reject"} and c.zoom == 1.0 and c.aois == []  # no AOIs in Review
    # the picture keeps its colours (a white fill had covered it): mean of the middle 40 x 40 px vs. the image there
    dpr, (cx, cy) = shot.devicePixelRatio(), (c.width() / 2, c.height() / 2)
    seen = np.mean([[(q := shot.pixelColor(int((cx + dx) * dpr), int((cy + dy) * dpr))).blue(), q.green(), q.red()]
                    for dx in range(-20, 21, 4) for dy in range(-20, 21, 4)], axis=0)
    (x0, y0), (x1, y1) = c.to_ref(QPointF(cx - 20, cy - 20)), c.to_ref(QPointF(cx + 20, cy + 20))
    assert np.abs(seen - img[int(y0):int(y1) + 1, int(x0):int(x1) + 1].reshape(-1, 3).mean(axis=0)).max() < 25
    for far in ((1e5, -1e5), (-1e5, 1e5), (1e5, 1e5)):  # gaze far away beside the zoom buttons / the scene square
        v.update_frame(f, ts_f, np.array([far]), None)
        c.grab()
        assert not any(a.contains(c.drawn["gaze"]) for a in c.avoid) and c.rect().contains(c.drawn["gaze"].toPoint()), far
    assert v.task.text() == "Review frames" and v.item_label.text().startswith("Is the orange ring")
    n = len(load_log(log))
    QTest.mouseClick(c, Qt.MouseButton.LeftButton, pos=c.rect().center())
    assert len(load_log(log)) == n and v.item_label.text().startswith("These frames hold no fixation")
    v.decide["reject"].click()
    QTest.qWait(20)
    assert effective(load_log(log))[("frame", f)]["action"] == "reject"
    key(Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    v.review_select(len(s.queue) - 1)
    v.decide["accept"].click()
    QTest.qWait(20)
    assert effective(load_log(log))[("frame", f)]["action"] == "accept"
    s.refresh = refresh
    s.refresh()
    v._fill_queue()

    v.set_crop(QImage(mod.CROP_PX, mod.CROP_PX, QImage.Format.Format_RGB888))
    x = v.crop.x()
    QTest.mouseClick(v.crop, Qt.MouseButton.LeftButton)  # the square moves to the other side
    assert v.crop.x() != x and v.crop.isVisible()

    q = [b for b in v.findChildren(QToolButton) if b.text() == "?"]
    assert len(q) == 1
    q[0].click()
    pop = mod.HelpPopup.instance
    assert pop.toPlainText().startswith(mod.HELP["review"][0]) and not pop.verticalScrollBar().isVisible()
    pop.close()

    # timeline row "Review" on a stand-in for Neon Player's timeline
    class Timeline:
        def __init__(self):
            self.plots, self.actions = [], {}

        def remove_timeline_plot(self, name):
            self.plots = [x for x in self.plots if x[0] != name]

        def add_timeline_plot(self, name, data, **kw):
            self.plots.append((name, list(data), kw))

        def register_data_point_action(self, row, name, cb):
            self.actions[(row, name)] = cb

    tl = Timeline()
    class Plug(SimpleNamespace):  # weak-referenceable: Qt's connect to its bound method needs that (failed on cocoa)
        pass

    plug = Plug(headless=False, _panel=v, _dock=None, get_timeline=lambda: tl)
    for name in ("_review_timeline", "_review_tooltip", "_review_point", "_review_item_near"):
        setattr(plug, name, MethodType(getattr(mod.ReferenceImageMapperPlugin, name), plug))
    v.changed.connect(plug._review_timeline)
    v.review_select(3)
    series = [x for x in tl.plots if x[2]["symbol"] == "d"]
    assert {x[0] for x in tl.plots} == {mod.REVIEW_ROW} and sum(len(x[1]) for x in series) == len(s.queue)
    done = {ts for x in series if x[2]["symbolBrush"].alpha() == 255 for ts, _ in x[1]}
    assert done == {int(it["start timestamp [ns]"]) for it in s.queue if s.state(it)} and done
    tier_at = {int(it["start timestamp [ns]"]): it["tier"] for it in s.queue}
    assert all(x[2]["symbolPen"].color() == QColor(mod.TIER_COLOURS[tier_at[ts]]) for x in series for ts, _ in x[1])
    ring = [x for x in tl.plots if x[2]["symbol"] == "o"]
    assert len(ring) == 1 and ring[0][1] == [(int(s.queue[3]["start timestamp [ns]"]), 0.0)]
    tip = series[0][2]["tooltip"](SimpleNamespace(timestamp_ns=int(s.queue[5]["start timestamp [ns]"])))
    assert v._name(s.queue[5]) in tip and "Review this item" in tip
    tl.actions[(mod.REVIEW_ROW, "Review this item")]((int(s.queue[5]["start timestamp [ns]"]), 0.0))  # right-click on a marker
    assert v.k == 5

    v.set_session(None, message="Review not possible: 12 frames of the export window are not analysed yet.")
    assert "not analysed" in v.item_label.text() and v.rows == {} and not [x for x in tl.plots if x[2]["symbol"] == "d"]
    key(Qt.Key.Key_A)  # nothing to do without a session
    v.set_session(s, t0, seeks.append, steps.append, lambda: "tester", lambda ts: gap["fid"])
    v.ts = int(s.row(gap["fid"])["start timestamp [ns]"])
    v.list_menu().actions()[0].trigger()  # right-click on the list > Review the fixation at the playhead
    assert v.item["fixation id"] == gap["fid"]
    v.close()
    n = len(load_log(log))
    key(Qt.Key.Key_A)  # keys do nothing while the panel is hidden
    assert len(load_log(log)) == n
    r = run_with(e2e_recording, gap, log, tmp_path / "out")
    row = r.fixations.set_index("fixation id").loc[gap["fid"]]
    assert row["mapping method"] == "manual" and r.summary["corrections"]["frames_rejected"] == len(rej)


def test_review_session_equals_export(plugin_module, e2e_recording, e2e_run, tmp_path):
    """The plugin's review is computed exactly as its Export (same window, settings and cache); it refuses to start while
    frames of the export window are not analysed (their results would change what the corrections were made on)."""
    from types import SimpleNamespace

    from nrim.config import MapperConfig
    from nrim.localization import ReferenceModel

    mod = plugin_module
    ref = tmp_path / "poster.png"
    shutil.copy(e2e_recording.reference_path, ref)
    ft = e2e_recording.frame_truth["timestamp [ns]"].to_numpy()
    window = (int(ft[10]), int(ft[80]))
    cfg = MapperConfig()
    cache = tmp_path / "cache"
    shutil.copytree(e2e_run.out_dir / ".cache", cache)
    stub = SimpleNamespace(_prepare=lambda: True, app=SimpleNamespace(get_export_window=lambda: window), _config=lambda: cfg,
                           _rec_dir=lambda: e2e_recording.cloud_dir, _ref=ReferenceModel.from_file(ref, cfg.localizer),
                           _cache_dir=lambda: cache, frame_step=1, _reference_image=str(ref))
    s = mod.ReferenceImageMapperPlugin.review_session(stub)
    exp = rim_run(e2e_recording.cloud_dir, ref, tmp_path / "export", cfg, window=window, validation_video=False, cache_dir=cache)
    assert s.gaze.equals(exp.gaze) and s.fixations.equals(exp.fixations) and s.window == window
    assert s.path == ref.with_suffix(".corrections") / f"{exp.summary['recording']['recording_id']}.jsonl" and not s.path.exists()
    assert s.settings["window_ns"] == list(window) and s.settings["frame_step"] == 1
    stub._cache_dir = lambda: tmp_path / "empty"
    with pytest.raises(RuntimeError, match="not analysed yet"):
        mod.ReferenceImageMapperPlugin.review_session(stub)


def test_review_button_opens_docked_panel(plugin_module, e2e_recording, tmp_path):
    """The Review button: a panel docked into Neon Player's window as a tab beside the plugin settings, floatable and closable;
    a message when no review is possible. It must not set a WaitCursor: that crashed Neon Player on macOS (PySide 6.11,
    SIGTRAP in QImage::toCGImage), which the offscreen tests cannot reproduce."""
    from types import MethodType, SimpleNamespace

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QDockWidget, QMainWindow, QWidget

    from nrim.config import MapperConfig
    from nrim.localization import ReferenceModel

    mod = plugin_module
    assert "CursorShape.WaitCursor" not in Path(mod.__file__).read_text()

    class Main(QMainWindow):  # Neon Player's main window: add_dock as in neon_player/ui/main_window.py
        def __init__(self):
            super().__init__()
            self.setCentralWidget(QWidget())
            self.settings_dock = self.add_dock(QWidget(), "", Qt.DockWidgetArea.RightDockWidgetArea)

        def add_dock(self, widget, title, area):
            dock = QDockWidget(title, self)
            dock.setWidget(widget)
            dock.setFeatures(dock.features() & ~QDockWidget.DockWidgetFeature.DockWidgetClosable)
            self.addDockWidget(area, dock)
            return dock

    def fail():
        raise RuntimeError("frames not analysed")

    main = Main()
    main.show()
    ref = tmp_path / "poster.png"
    shutil.copy(e2e_recording.reference_path, ref)
    p = SimpleNamespace(_prepare=lambda: True, _reference_image=str(ref), _ref=ReferenceModel.from_file(ref, MapperConfig().localizer),
                        _panel=None, _dock=None, headless=True, review_session=fail, _rec=lambda: SimpleNamespace(start_time=0),
                        reviewer_name=lambda: "t", _fixation_at=lambda ts: None, _config=MapperConfig, trigger_scene_update=lambda: None,
                        _review_timeline=lambda: None,
                        app=SimpleNamespace(main_window=main, seek_to=lambda ns: None, seek_by_frame=lambda n: None))
    for name in ("show_review", "_dock_panel", "_close_review"):
        setattr(p, name, MethodType(getattr(mod.ReferenceImageMapperPlugin, name), p))
    p.show_review()
    QApplication.processEvents()
    assert isinstance(p._panel, mod.ReviewPanel) and p._dock.widget() is p._panel and p._dock.windowTitle() == "Review fixations - poster.png"
    assert p._panel.item_label.text() == "Review not possible: frames not analysed" and p._panel.session is None
    f = p._dock.features()
    assert all(f & x for x in (QDockWidget.DockWidgetFeature.DockWidgetFloatable, QDockWidget.DockWidgetFeature.DockWidgetMovable,
                               QDockWidget.DockWidgetFeature.DockWidgetClosable))
    assert main.tabifiedDockWidgets(main.settings_dock) == [p._dock] and p._panel.isVisible()  # shown in front of the settings
    assert main.settings_dock.windowTitle() == "Plugins"  # Neon Player's settings dock has no title: its tab needs one
    panel = p._panel
    p.show_review()  # again: the same panel, the list rebuilt
    assert p._panel is panel
    p._close_review()
    assert p._panel is None and p._dock is None and main.dockWidgetArea(main.settings_dock) == Qt.DockWidgetArea.RightDockWidgetArea
    assert main.settings_dock.windowTitle() == ""  # as Neon Player made it
    p.app = SimpleNamespace(seek_to=lambda ns: None, seek_by_frame=lambda n: None)  # no main window: a window of its own
    p.show_review()
    assert p._dock is None and p._panel.isWindow() and p._panel.isVisible()
    p._close_review()
    main.close()


def test_install_script_vendors_engine(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "tools" / "install_plugin.py"), "--target", str(tmp_path)], check=True, capture_output=True)
    d = tmp_path / "nrim_plugin"
    assert (d / "__init__.py").exists() and (d / "nrim" / "pipeline.py").exists()
    assert (d / "docs" / "method.md").exists() and (d / "nrim" / "help_texts.py").exists()  # Help window links
    assert (d / "nrim" / "report_template.html").exists()  # report.html of every export
    subprocess.run([sys.executable, str(ROOT / "tools" / "install_plugin.py"), "--zip", str(tmp_path / "p.zip")], check=True, capture_output=True)
    names = zipfile.ZipFile(tmp_path / "p.zip").namelist()
    assert "nrim_plugin/__init__.py" in names and "nrim_plugin/nrim/localization.py" in names
    # the plugin declares no PEP 723 dependencies: everything it imports ships with Neon Player
    assert "# /// script" not in (d / "__init__.py").read_text()


@pytest.mark.slow
def test_render_screenshots_tool(tmp_path):
    """tools/render_screenshots.py writes both README screenshots, the video painted in (not left black)."""
    pytest.importorskip("pupil_labs.neon_recording")
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "render_screenshots.py"), "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    win = cv2.imread(str(tmp_path / "neon_player_window.png"))
    assert win.shape[:2] == (800, 1280) and win[100:500, 100:700].std() > 20  # scene video, not a flat area
    assert cv2.imread(str(tmp_path / "neon_player_settings_1x.png")).shape[1] >= 380


def _run_job(rec, env, tmp_path, *job, timeout=600):
    return subprocess.run([sys.executable, "-m", "pupil_labs.neon_player", str(rec), "--job", *job], env=env,
                          capture_output=True, text=True, timeout=timeout, cwd=tmp_path)


def _write_settings(rec, e2e_recording, export_window, plugin_state):
    settings = {
        "export_window": list(export_window),
        "enabled_plugins": {"GazeDataPlugin": True, "EventsPlugin": True, "ReferenceImageMapperPlugin": True},
        "plugin_states": {"ReferenceImageMapperPlugin": {"reference_image": str(e2e_recording.reference_path), **plugin_state},
                          "GazeDataPlugin": {"offset_x": 0.0, "offset_y": 0.0}},
    }
    (rec / ".neon_player").mkdir(exist_ok=True)
    (rec / ".neon_player" / "settings.json").write_text(json.dumps(settings))
    return settings


@pytest.mark.slow
def test_headless_neon_player_jobs(e2e_recording, tmp_path):
    """Install the plugin into a temporary Neon Player home and run its jobs with Neon Player's --job mode."""
    pytest.importorskip("pupil_labs.neon_recording")
    home = tmp_path / "home"
    plugins = home / "Pupil Labs" / "Neon Player" / "plugins"
    subprocess.run([sys.executable, str(ROOT / "tools" / "install_plugin.py"), "--target", str(plugins)], check=True, capture_output=True)
    rec = tmp_path / "rec"
    shutil.copytree(e2e_recording.native_dir, rec)
    before = {p.name: p.read_bytes() for p in rec.iterdir() if p.is_file()}
    env = dict(os.environ, HOME=str(home), QT_QPA_PLATFORM="offscreen")
    cache = rec / ".neon_player" / "cache" / "ReferenceImageMapperPlugin"
    ft = e2e_recording.frame_truth["timestamp [ns]"].to_numpy()
    n = len(ft)

    # 1. analyse only the export window (trim marks): middle third of the recording
    window = (int(ft[n // 3]), int(ft[2 * n // 3]))
    _write_settings(rec, e2e_recording, window, {"analyse": "export_window"})
    r = _run_job(rec, env, tmp_path, "ReferenceImageMapperPlugin.bg_localize")
    assert r.returncode == 0, r.stderr[-3000:]
    fl = pd.read_csv(cache / "localization_100" / "localization.csv")
    processed = fl["localization status"] != "not_processed"
    assert processed.iloc[n // 3 + 2 : 2 * n // 3 - 2].all()
    assert not processed.iloc[: n // 3 - 2].any() and not processed.iloc[2 * n // 3 + 3 :].any()
    st = json.loads((cache / "job_status.json").read_text())
    assert st["state"] == "done" and "Reference image found in" in st["message"] and st["frames"] == int(processed.sum())

    # 2. between two events (phone events 'recording.begin' / 'recording.end'): resumes, does not redo cached frames
    _write_settings(rec, e2e_recording, window, {"analyse": "between_events", "start_event": "recording.begin", "end_event": "recording.end"})
    r = _run_job(rec, env, tmp_path, "ReferenceImageMapperPlugin.bg_localize")
    assert r.returncode == 0, r.stderr[-3000:]
    fl2 = pd.read_csv(cache / "localization_100" / "localization.csv")
    assert (fl2["localization status"] != "not_processed").all()
    assert fl2.loc[processed, "localization status"].equals(fl.loc[processed, "localization status"])

    # 3. an unknown event name is reported in the status file instead of failing silently
    _write_settings(rec, e2e_recording, window, {"analyse": "between_events", "start_event": "nope", "end_event": "recording.end"})
    try:
        _run_job(rec, env, tmp_path, "ReferenceImageMapperPlugin.bg_localize", timeout=120)
    except subprocess.TimeoutExpired:
        pass  # Neon Player's --job mode may not exit after a failing job; the status file is what the GUI shows
    st = json.loads((cache / "job_status.json").read_text())
    assert st["state"] == "failed" and "Event not found" in st["message"]

    # 3b. speed/accuracy level 3 = every 2nd frame at 75 % resolution, 2 CPU cores
    _write_settings(rec, e2e_recording, window, {"analyse": "export_window", "speed_vs_accuracy": 3, "cpu_cores": 2})
    r = _run_job(rec, env, tmp_path, "ReferenceImageMapperPlugin.bg_localize")
    assert r.returncode == 0, r.stderr[-3000:]
    fl3 = pd.read_csv(cache / "localization_75" / "localization.csv")
    done = np.flatnonzero((fl3["localization status"] != "not_processed").to_numpy())
    assert len(done) > 10 and set(np.diff(done)) == {2}  # every 2nd frame, new cache (different resolution)
    st = json.loads((cache / "job_status.json").read_text())
    assert st["state"] == "done" and "speed/accuracy 3" in st["message"] and "2 CPU cores" in st["message"]

    # 4. export for the export window, reusing the cache; AOIs next to the reference image are used (plan item 1)
    from nrim.aoi import aoi_path, grid_aois, save_aois

    ref = tmp_path / "poster.png"  # a copy: an AOI file next to the shared test reference would change other tests
    shutil.copy(e2e_recording.reference_path, ref)
    save_aois(aoi_path(ref), grid_aois(1200, 1600, 2, 2), 1200, 1600)
    settings = _write_settings(rec, e2e_recording, (int(ft[0]), int(ft[-1])), {"analyse": "export_window", "reference_image": str(ref)})
    dest = tmp_path / "export"
    dest.mkdir()
    r = _run_job(rec, env, tmp_path, "ReferenceImageMapperPlugin.bg_export", str(dest))
    assert r.returncode == 0, r.stderr[-3000:]
    out = dest / "nrim"
    s = json.loads((out / "summary.json").read_text())
    assert s["localization"]["cache"]["used"] and s["localization"]["cache"]["frames_localized_now"] == 0
    assert (out / "report.html").exists() and s["outputs"]["report"]["bytes"] > 0  # plan 4c: also from the plugin
    assert s["analysis_window_ns"] == settings["export_window"]
    g = pd.read_csv(out / "gaze_mapped.csv")
    gt = e2e_recording.ground_truth
    m = (g["mapping status"] == "mapped").to_numpy() & gt["gt on reference"].to_numpy()
    err = np.hypot(g["gaze position in reference image x [px]"] - gt["gt reference x [px]"], g["gaze position in reference image y [px]"] - gt["gt reference y [px]"])[m]
    assert m.sum() > 0.4 * len(g) and np.median(err) <= 1.0
    st = json.loads((cache / "job_status.json").read_text())
    assert st["state"] == "done" and "AOI statistics for 4 AOIs" in st["message"]
    assert pd.read_csv(out / "aoi_metrics.csv")["aoi"].tolist() == ["r1c1", "r1c2", "r2c1", "r2c2"] and s["aois"]["count"] == 4
    # 5. 'Fill gaps' on (plan item 6): the export marks tracked frames; the plugin's localization cache is not changed
    cached = (cache / "localization_100" / "localization.csv").read_bytes()
    _write_settings(rec, e2e_recording, (int(ft[0]), int(ft[-1])), {"analyse": "export_window", "fill_gaps": True})
    dest2 = tmp_path / "export_tracking"
    dest2.mkdir()
    r = _run_job(rec, env, tmp_path, "ReferenceImageMapperPlugin.bg_export", str(dest2))
    assert r.returncode == 0, r.stderr[-3000:]
    out2 = dest2 / "nrim"
    s2 = json.loads((out2 / "summary.json").read_text())
    assert s2["config"]["tracking"]["enabled"] and "frames_tracked" in s2["localization"]
    assert "mapped via tracked frame" in pd.read_csv(out2 / "gaze_mapped.csv").columns
    assert "Fill gaps:" in json.loads((cache / "job_status.json").read_text())["message"]
    assert (cache / "localization_100" / "localization.csv").read_bytes() == cached
    # 6. corrections (plan item 5): a log next to the reference image is applied by Export exactly as by nrim map
    from nrim.localization import LOCALIZED
    from nrim.pipeline import run
    from nrim.review import append_event, corrections_path, fixation_value, frame_value, make_event

    _write_settings(rec, e2e_recording, (int(ft[0]), int(ft[-1])), {"analyse": "export_window", "reference_image": str(ref)})
    shutil.copytree(cache / "localization_100", tmp_path / "cli_cache")
    window = tuple(settings["export_window"])
    auto = run(rec, ref, tmp_path / "cli_auto", window=window, validation_video=False, cache_dir=tmp_path / "cli_cache",
               missing_calibration="typical", corrections=None)
    rid = auto.summary["recording"]["recording_id"]
    f = auto.fixations[auto.fixations["mapping status"] == "mapped"]
    a, b = f.iloc[0], f.iloc[3]
    k = int(auto.gaze.loc[auto.gaze["fixation id"].eq(b["fixation id"]).fillna(False).to_numpy(bool), "scene frame index"].median())
    assert auto.table.status[k] == LOCALIZED
    log = corrections_path(ref, rid)
    kw = dict(recording_id=rid, reference_sha256=auto.summary["reference_image"]["sha256"], reviewer="tester")
    append_event(log, make_event("place", "fixation", int(a["fixation id"]), timestamp_ns=int(a["start timestamp [ns]"]),
                                 original=fixation_value(a), corrected={"x": 100.0, "y": 200.0}, **kw))
    append_event(log, make_event("reject", "frame", k, timestamp_ns=int(auto.table.frame_timestamps_ns[k]),
                                 original=frame_value(auto.table, k), **kw))
    dest3 = tmp_path / "export_corrected"
    dest3.mkdir()
    r = _run_job(rec, env, tmp_path, "ReferenceImageMapperPlugin.bg_export", str(dest3))
    assert r.returncode == 0, r.stderr[-3000:]
    out3 = dest3 / "nrim"
    cli = run(rec, ref, tmp_path / "cli_corrected", window=window, validation_video=False, cache_dir=tmp_path / "cli_cache",
              missing_calibration="typical")
    assert cli.summary["corrections"]["fixations_placed"] == 1 and cli.summary["corrections"]["frames_rejected"] == 1
    for name in ("gaze_mapped.csv", "fixations_mapped.csv", "frame_localizations.csv", "aoi_metrics.csv", "corrections.csv"):
        assert (out3 / name).read_bytes() == (tmp_path / "cli_corrected" / name).read_bytes(), name
    assert (cache / "localization_100" / "localization.csv").read_bytes() == cached  # the automatic result is kept
    after = {p.name: p.read_bytes() for p in rec.iterdir() if p.is_file()}
    assert after == before  # only .neon_player/ (Neon Player's own folder) was written


def test_isolated_frame_gaze_shown_through_its_own_detection(plugin_module, e2e_recording, e2e_run, monkeypatch):
    """Review 'Check the frames': an isolated detection has no mapped gaze with Sync = Interpolate (it needs the frames on
    both sides); the ring is then shown through that frame's own detection, marked as display only (user screenshot,
    frame 4623 of cat_study had no ring)."""
    from pupil_labs.neon_player import Plugin

    from nrim.config import MapperConfig
    from nrim.mapping import LocalizationTable
    from nrim.recording import load_recording

    mod = plugin_module
    t = LocalizationTable.load(e2e_run.out_dir / ".cache")
    i = next(k for k in range(1, len(t) - 1) if t.status[k] == "localized")
    t.status[[i - 1, i + 1]] = "too_few_inliers"
    t.H[[i - 1, i + 1]] = np.nan
    rec = load_recording(e2e_recording.cloud_dir)
    ts = t.frame_timestamps_ns

    class Gazes:  # Neon Player's gaze of one scene frame: samples from its start to the next frame
        time = np.linspace(ts[i], ts[i + 1] - 1, 6).astype(np.int64)
        point = np.tile([[500.0, 400.0]], (6, 1))

        def __len__(self):
            return 6

    gaze_plugin = SimpleNamespace(get_gazes_for_scene=lambda idx: Gazes())
    monkeypatch.setattr(Plugin, "get_instance_by_name", staticmethod(lambda name: gaze_plugin))
    p = mod.ReferenceImageMapperPlugin()
    p._table, p._camera = t, rec.camera
    p._config = MapperConfig  # Sync = Interpolate (default); no Neon Player app here
    pts, text = p._mapped_gaze(i, "localized")
    assert pts.shape == (1, 2) and np.isfinite(pts).all() and "0/6 gaze samples mapped" in text and "display only" in text
    t.status[i + 1], t.H[i + 1] = "localized", t.H[i]  # not isolated: mapped as configured, no note
    pts, text = p._mapped_gaze(i, "localized")
    assert pts.shape == (1, 2) and "0/6" not in text and "display only" not in text
    rec.close()
