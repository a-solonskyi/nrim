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

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("pupil_labs.neon_player", reason="Neon Player not installed")
pytestmark = pytest.mark.neon_player


@pytest.fixture(scope="module")
def plugin_module():
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    sys.path.insert(0, str(ROOT / "neon_player_plugin"))
    import reference_image_mapper as mod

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
    for act in ("locate_reference_image", "stop", "show_reference_view", "export"):  # buttons in JobControls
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
    assert [b.text() for b in ctl.buttons.values()] == ["Locate", "Stop", "Reference view", "Export"]
    assert all(b.toolTip() for b in ctl.buttons.values())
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
    assert "start_event" in shown and "reference_check" in shown and len(shown) == 16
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
    assert keys == set(mod.HELP)  # every text is used, every control has one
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

    from neon_rim.checker import ReferenceCheck
    from neon_rim.synthetic import make_reference_image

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
    from neon_rim.config import HEATMAP_PALETTES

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
    plugin_module.draw_status(p, "Reference Image Mapper: 40 % (400 / 1,000 frames)", 1600, 1200)
    p.end()
    arr = np.frombuffer(img.constBits(), np.uint8).reshape(1200, 1600, 4)
    assert (arr[1125:1178, 25:600, :3].min(axis=2) > 220).mean() > 0.5  # white box at the bottom left
    assert (arr[:1000, :, :3] == 0).all()  # nothing drawn elsewhere
    zero = plugin_module.summary_text({"frames": 1395, "localized": 0, "reasons": {"too_few_inliers": 1385}, "max_inliers": 11}, 25)
    assert "0 of 1,395" in zero and "too_few_inliers" in zero and "11 consistent" in zero and "3D display" in zero
    ok = plugin_module.summary_text({"frames": 100, "localized": 90, "reasons": {"too_few_matches": 10}, "max_inliers": 300}, 25)
    assert "90 of 100" in ok and "3D display" not in ok


def test_reference_view_renders(plugin_module):
    from neon_rim.synthetic import make_reference_image

    v = plugin_module.ReferenceView(make_reference_image(1, 300, 400))
    v.update_view(np.array([[150.0, 200.0]]), "frame 3: localized")
    assert not v._label.pixmap().isNull()


def test_install_script_vendors_engine(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "tools" / "install_plugin.py"), "--target", str(tmp_path)], check=True, capture_output=True)
    d = tmp_path / "reference_image_mapper"
    assert (d / "__init__.py").exists() and (d / "neon_rim" / "pipeline.py").exists()
    assert (d / "docs" / "method.md").exists() and (d / "neon_rim" / "help_texts.py").exists()  # Help window links
    assert (d / "neon_rim" / "report_template.html").exists()  # report.html of every export
    subprocess.run([sys.executable, str(ROOT / "tools" / "install_plugin.py"), "--zip", str(tmp_path / "p.zip")], check=True, capture_output=True)
    names = zipfile.ZipFile(tmp_path / "p.zip").namelist()
    assert "reference_image_mapper/__init__.py" in names and "reference_image_mapper/neon_rim/localization.py" in names
    # the plugin declares no PEP 723 dependencies: everything it imports ships with Neon Player
    assert "# /// script" not in (d / "__init__.py").read_text()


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

    # 4. export for the export window, reusing the cache
    settings = _write_settings(rec, e2e_recording, (int(ft[0]), int(ft[-1])), {"analyse": "export_window"})
    dest = tmp_path / "export"
    dest.mkdir()
    r = _run_job(rec, env, tmp_path, "ReferenceImageMapperPlugin.bg_export", str(dest))
    assert r.returncode == 0, r.stderr[-3000:]
    out = dest / "reference_image_mapper"
    s = json.loads((out / "summary.json").read_text())
    assert s["localization"]["cache"]["used"] and s["localization"]["cache"]["frames_localized_now"] == 0
    assert (out / "report.html").exists() and s["outputs"]["report"]["bytes"] > 0  # plan 4c: also from the plugin
    assert s["analysis_window_ns"] == settings["export_window"]
    g = pd.read_csv(out / "gaze_mapped.csv")
    gt = e2e_recording.ground_truth
    m = (g["mapping status"] == "mapped").to_numpy() & gt["gt on reference"].to_numpy()
    err = np.hypot(g["gaze position in reference image x [px]"] - gt["gt reference x [px]"], g["gaze position in reference image y [px]"] - gt["gt reference y [px]"])[m]
    assert m.sum() > 0.4 * len(g) and np.median(err) <= 1.0
    assert json.loads((cache / "job_status.json").read_text())["state"] == "done"
    after = {p.name: p.read_bytes() for p in rec.iterdir() if p.is_file()}
    assert after == before  # only .neon_player/ (Neon Player's own folder) was written
