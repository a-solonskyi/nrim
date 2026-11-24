"""Screening many reference images at once (neon-rim screen)."""

import json
import shutil

import cv2
import numpy as np
import pandas as pd

from neon_rim.batch import screen
from neon_rim.synthetic import make_reference_image


def test_screen_finds_present_reference_only(e2e_recording, tmp_path):
    refs = tmp_path / "refs"
    refs.mkdir()
    shutil.copy(e2e_recording.reference_path, refs / "present.png")
    cv2.imwrite(str(refs / "absent_1.jpg"), make_reference_image(901, 800, 1000))
    cv2.imwrite(str(refs / "absent_2.jpg"), make_reference_image(902, 1000, 800))
    (refs / "broken.jpg").write_text("not an image")
    (refs / "notes.txt").write_text("ignored")
    out = tmp_path / "out"
    meta = screen(e2e_recording.native_dir, refs, out, step=3, scene_scale=0.5)
    assert meta["n_references"] == 4 and meta["frames_analysed"] == len(range(0, len(e2e_recording.frame_truth), 3))
    s = pd.read_csv(out / "screening_summary.csv").set_index("reference")
    assert s.loc["present", "frames found"] > 0.5 * meta["frames_analysed"]
    assert s.loc["absent_1", "frames found"] == 0 and s.loc["absent_2", "frames found"] == 0
    assert "could not read" in s.loc["broken", "note"]
    # screening gaze is approximate but must be on the right image region
    g = pd.read_csv(out / "screening_gaze.csv")
    g = g[g.reference == "present"].set_index("timestamp [ns]")
    gt = e2e_recording.ground_truth.set_index("timestamp [ns]")
    j = g.join(gt, how="inner")
    j = j[j["gt on reference"]]
    err = np.hypot(j["gaze position in reference image x [px]"] - j["gt reference x [px]"],
                   j["gaze position in reference image y [px]"] - j["gt reference y [px]"])
    assert len(err) > 100 and err.median() < 25
    html = (out / "report.html").read_text()
    assert "<img" in html and "present" in html and "Not found" in html and "http" not in html.replace("http-equiv", "")
    assert json.loads((out / "screening_meta.json").read_text())["recording_id"]
