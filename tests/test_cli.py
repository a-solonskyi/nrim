"""Command-line interface."""

import json
import subprocess
import sys

from neon_rim.cli import main
from neon_rim.config import MapperConfig


def test_config_command_roundtrip(capsys):
    assert main(["config"]) == 0
    cfg = MapperConfig.from_dict(json.loads(capsys.readouterr().out))
    assert cfg == MapperConfig()


def test_map_and_frame_commands(e2e_recording, tmp_path, capsys):
    out = tmp_path / "out"
    rc = main(["map", str(e2e_recording.cloud_dir), str(e2e_recording.reference_path), "-o", str(out), "--no-video", "-q", "--scene-scale", "0.5",
               "--heatmap-palette", "viridis", "--heatmap-sigma-px", "12"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "frames localized" in text and "gaze samples mapped" in text
    s = json.loads((out / "summary.json").read_text())
    assert s["config"]["localizer"]["scene_scale"] == 0.5 and s["config"]["heatmap"]["palette"] == "viridis"
    assert s["outputs"]["heatmaps"]["gaze"]["palette"] == "viridis" and s["outputs"]["heatmaps"]["gaze"]["sigma_px"] == 12
    assert main(["frame", str(out), "--frames", "5", "--time-s", "1.0", "-o", str(tmp_path / "png")]) == 0
    assert len(list((tmp_path / "png").glob("validation_frame_*.png"))) == 2


def test_map_errors_return_code_2(e2e_recording, tmp_path):
    r = subprocess.run([sys.executable, "-m", "neon_rim", "map", str(tmp_path), str(e2e_recording.reference_path), "-o", str(tmp_path / "o")],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "error:" in r.stderr
