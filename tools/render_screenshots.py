"""Re-render the README screenshots of Neon Player with the plugin:
docs/images/neon_player_window.png (1280 x 800) and docs/images/neon_player_settings_1x.png.

Needs the Neon Player test environment (docs/testing.md, section 1b); run from the repository folder:

    ../neon-player-6.1.1/.venv/bin/python tools/render_screenshots.py            # -> docs/images
    ../neon-player-6.1.1/.venv/bin/python tools/render_screenshots.py --out DIR

Steps: synthetic native recording (`nrim synth --occluder`), plugin installed into a temporary HOME (your
own Neon Player settings and plugins are not touched), frames localized with the plugin's `bg_localize`
job, then the real Neon Player window is rendered offscreen at 1x. Takes about a minute.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = "ReferenceImageMapperPlugin"


def prepare(tmp: Path) -> tuple[Path, dict, int]:
    """Temporary HOME with the plugin, a localized synthetic recording; returns (recording, env, seek time)."""
    import pandas as pd

    home = tmp / "home"
    env = dict(os.environ, HOME=str(home), QT_QPA_PLATFORM="offscreen")
    run = lambda *cmd: subprocess.run(cmd, check=True, capture_output=True, env=env)  # noqa: E731
    run(sys.executable, str(ROOT / "tools" / "install_plugin.py"), "--target", str(home / "Pupil Labs" / "Neon Player" / "plugins"))
    run(sys.executable, "-m", "nrim", "synth", str(tmp / "syn"), "--occluder", "--formats", "native")
    rec = (tmp / "syn" / "native").resolve()  # absolute: Neon Player changes into the recording folder
    ts = pd.read_csv(tmp / "syn" / "ground_truth_frames.csv")["timestamp [ns]"]
    settings = {"export_window": [int(ts.iloc[0]), int(ts.iloc[-1])],
                "enabled_plugins": {k: True for k in ("SceneRendererPlugin", "EventsPlugin", "ExportAllPlugin",
                                                      "FixationsPlugin", "GazeDataPlugin", PLUGIN)},
                "plugin_states": {PLUGIN: {"reference_image": str(tmp / "syn" / "reference.png"), "analyse": "whole_recording"},
                                  "GazeDataPlugin": {"offset_x": 0.0, "offset_y": 0.0}}}
    (rec / ".neon_player").mkdir()
    (rec / ".neon_player" / "settings.json").write_text(json.dumps(settings))
    run(sys.executable, "-m", "pupil_labs.neon_player", str(rec), "--job", f"{PLUGIN}.bg_localize")
    status = json.loads((rec / ".neon_player" / "cache" / PLUGIN / "job_status.json").read_text())
    if status["state"] != "done":
        raise SystemExit(f"localization failed: {status.get('message')}")
    return rec, env, int(ts.iloc[len(ts) // 2])


def render(rec: Path, out: Path, seek_ns: int) -> None:
    """Runs inside the temporary HOME: open the recording, expand the plugin, save both screenshots."""
    from PySide6.QtCore import QPoint, QTimer
    from PySide6.QtGui import QColor, QImage, QPainter
    from PySide6.QtOpenGLWidgets import QOpenGLWidget

    from pupil_labs.neon_player.app import NeonPlayerApp

    sys.argv = [sys.argv[0], str(rec)]  # Neon Player parses sys.argv itself
    app = NeonPlayerApp(sys.argv)
    mw = app.main_window
    panel = mw.settings_panel

    def grab_window():
        # grab() leaves the OpenGL scene video black offscreen: paint it as its paintEvent does
        pix = mw.grab()
        p = QPainter(pix)
        for w in mw.findChildren(QOpenGLWidget):
            if w.isVisible() and hasattr(w, "transform_painter"):
                img = QImage(w.size(), QImage.Format.Format_ARGB32)
                img.fill(QColor("black"))
                q = QPainter(img)
                w.transform_painter(q)
                app.render_to(q)
                q.end()
                p.drawImage(w.mapTo(mw, QPoint(0, 0)), img)
        p.end()
        return pix

    def start():
        for name, exp in panel.plugin_class_expanders.items():
            exp.expanded = name == PLUGIN
        mw.resize(1280, 800)
        app.seek_to(seek_ns)
        QTimer.singleShot(3000, window_shot)

    def window_shot():
        panel.ensureWidgetVisible(panel.plugin_class_expanders[PLUGIN], 0, 0)
        mw.status_label.setText("")  # log line of the background job
        grab_window().save(str(out / "neon_player_window.png"))
        panel.verticalScrollBar().setValue(0)
        mw.resize(1280, 1100)  # tall enough for the whole settings panel
        QTimer.singleShot(1500, settings_shot)

    def settings_shot():
        panel.widget().grab().save(str(out / "neon_player_settings_1x.png"))
        app.quit()

    QTimer.singleShot(8000, start)  # loading the recording and the plugins
    app.run()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "images")
    ap.add_argument("--render", nargs=2, metavar=("RECORDING", "SEEK_NS"), help=argparse.SUPPRESS)  # internal
    args = ap.parse_args()
    out = args.out.resolve()
    if args.render:
        render(Path(args.render[0]), out, int(args.render[1]))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        rec, env, seek_ns = prepare(Path(tmp))
        shots = Path(tmp) / "shots"  # rendered here first: a failed run leaves the old screenshots in place
        shots.mkdir()
        r = subprocess.run([sys.executable, __file__, "--out", str(shots), "--render", str(rec), str(seek_ns)],
                           env=env, timeout=300, capture_output=True, text=True)  # Neon Player logs a lot
        if r.returncode:
            raise SystemExit(f"rendering failed:\n{r.stderr[-3000:]}")
        for name in ("neon_player_window.png", "neon_player_settings_1x.png"):
            if not (shots / name).exists():
                raise SystemExit(f"{name} was not written")
            shutil.copy2(shots / name, out / name)
            print(f"written {out / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
