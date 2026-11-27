"""Screening many reference images at once (neon-rim screen): exhaustive and fast (coarse-to-fine) modes."""

import json
import re
import shutil
from html import unescape
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from neon_rim.batch import EXHAUSTIVE, _coarse_to_fine, screen
from neon_rim.cli import main
from neon_rim.synthetic import make_reference_image

# CSVs written by neon-rim 0.4.0 (commit f24c70f, before the speed-ups) for the refs4 folder, `screen(native_dir, refs4, out)`,
# one set per OpenCV version (the synthetic video and the SIFT results differ between versions)
GOLDEN = Path(__file__).parent / "data" / "screen_v040" / f"opencv-{'.'.join(cv2.__version__.split('.')[:2])}"
CSVS = ("screening_summary.csv", "screening_found_frames.csv", "screening_gaze.csv")


@pytest.fixture(scope="module")
def refs4(e2e_recording, tmp_path_factory):
    refs = tmp_path_factory.mktemp("refs4")
    shutil.copy(e2e_recording.reference_path, refs / "present.png")
    cv2.imwrite(str(refs / "absent_1.jpg"), make_reference_image(901, 800, 1000))
    cv2.imwrite(str(refs / "absent_2.jpg"), make_reference_image(902, 1000, 800))
    (refs / "broken.jpg").write_text("not an image")
    (refs / "notes.txt").write_text("ignored")
    return refs


@pytest.fixture(scope="module")
def refs40(e2e_recording, tmp_path_factory):
    """The reference shown in the recording and 39 synthetic images that do not occur in it."""
    refs = tmp_path_factory.mktemp("refs40")
    shutil.copy(e2e_recording.reference_path, refs / "present.png")
    for i in range(39):
        cv2.imwrite(str(refs / f"absent_{i:02d}.jpg"), make_reference_image(901 + i, *((800, 1000) if i % 2 else (1000, 800))))
    return refs


@pytest.fixture(scope="module")
def exhaustive_out(e2e_recording, refs4, tmp_path_factory):
    out = tmp_path_factory.mktemp("screen_exhaustive")
    assert main(["screen", str(e2e_recording.native_dir), str(refs4), "-o", str(out), "--exhaustive", "-q"]) == 0
    return out


@pytest.fixture(scope="module")
def fast_out(e2e_recording, refs4, tmp_path_factory):
    out = tmp_path_factory.mktemp("screen_fast")
    return out, screen(e2e_recording.native_dir, refs4, out)


def gaze_error(out: Path, e2e_recording) -> pd.Series:
    """Screening gaze position on 'present' vs. ground truth [reference px], samples on the reference."""
    g = pd.read_csv(out / "screening_gaze.csv")
    g = g[g.reference == "present"].set_index("timestamp [ns]")
    j = g.join(e2e_recording.ground_truth.set_index("timestamp [ns]"), how="inner")
    j = j[j["gt on reference"]]
    return np.hypot(j["gaze position in reference image x [px]"] - j["gt reference x [px]"],
                    j["gaze position in reference image y [px]"] - j["gt reference y [px]"])


def test_screen_finds_present_reference_only(e2e_recording, fast_out):
    out, meta = fast_out
    assert meta["n_references"] == 4 and meta["grid_frames"] == len(range(0, len(e2e_recording.frame_truth), 3))
    s = pd.read_csv(out / "screening_summary.csv").set_index("reference")
    assert s.loc["present", "frames found"] > 0.5 * meta["grid_frames"]
    assert s.loc["absent_1", "frames found"] == 0 and s.loc["absent_2", "frames found"] == 0
    assert "could not read" in s.loc["broken", "note"]
    err = gaze_error(out, e2e_recording)  # screening gaze is approximate but must be on the right image region
    assert len(err) > 100 and err.median() < 25
    html = (out / "report.html").read_text()
    assert "<img" in html and "present" in html and "Not found" in html and "http" not in html.replace("http-equiv", "")
    assert json.loads((out / "screening_meta.json").read_text())["recording_id"]


def visible_text(html: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", html))).strip()


def facts_table(out: Path) -> str:
    m = re.search(r"<table class='facts'>(.*?)</table>", (out / "report.html").read_text(), re.S)
    assert m, "no table of facts at the top of the report"
    return visible_text(m.group(1))


def test_report_header_is_a_table_of_facts(fast_out, exhaustive_out):
    out, meta = fast_out
    facts = facts_table(out)
    assert "Reference images found 1 of 4" in facts
    assert f"Frames analysed {meta['frames_analysed']:,} of {meta['frames_in_window']:,}" in facts
    assert "Method coarse-to-fine: every 12th frame, then every 3rd frame around detections, at 50 % resolution" in facts
    assert "Screening time" in facts and "Recording" in facts and "Duration" in facts
    assert "Method every 3rd frame at 50 % resolution" in facts_table(exhaustive_out)


def test_report_sections_can_be_collapsed(fast_out):
    html = (fast_out[0] / "report.html").read_text()
    for title in ("Overview", "Found images (1)", "Not found (3)", "Settings"):
        assert f"<details open class='sec'><summary><h2>{title}</h2></summary>" in html, title
    assert "<details open class='note'><summary>How to read this</summary>" in html


def test_report_settings_explain_terminal_commands(fast_out, exhaustive_out):
    out, meta = fast_out
    settings = visible_text((out / "report.html").read_text().split("<h2>Settings</h2>")[-1])
    rec, refs = meta["recording"], meta["references"]
    assert f'neon-rim screen "{rec}" "{refs}" -o "{out}_exhaustive" --exhaustive' in settings
    for text in ("Terminal", "neon-rim screen --help", "neon-rim map", "--full", "--skip-unworn", "--start-event", "--start-ns",
                 "--workers", "neon-rim check-references", "screening_summary.csv"):
        assert text in settings, text
    assert "--exhaustive" not in visible_text((exhaustive_out / "report.html").read_text().split("<h2>Settings</h2>")[-1])


def test_report_suggests_the_exhaustive_run_on_the_same_frames(e2e_recording, refs4, tmp_path):
    t = e2e_recording.ground_truth["timestamp [ns]"]
    window = (int(t.iloc[100]), int(t.iloc[500]))
    meta = screen(e2e_recording.native_dir, refs4, tmp_path / "w", step=6, window=window)
    settings = visible_text((tmp_path / "w" / "report.html").read_text().split("<h2>Settings</h2>")[-1])
    assert f'-o "{tmp_path / "w"}_exhaustive" --step 6 --start-ns {window[0]} --end-ns {window[1]} --exhaustive' in settings
    assert meta["window_ns"] == list(window)


def test_exhaustive_output_equals_v040(exhaustive_out, refs4):
    """`--exhaustive` (every speed-up off) writes exactly the CSVs of neon-rim 0.4.0."""
    if not GOLDEN.exists():
        pytest.skip(f"no neon-rim 0.4.0 output stored for OpenCV {cv2.__version__}")
    for name in CSVS:  # the note of the unreadable image contains its path: stored as REFS/broken.jpg
        assert (exhaustive_out / name).read_bytes().replace(str(refs4).encode(), b"REFS") == (GOLDEN / name).read_bytes(), name
    meta = json.loads((exhaustive_out / "screening_meta.json").read_text())
    assert meta["mode"] == "exhaustive" and meta["frames_analysed"] == meta["grid_frames"] == 40
    assert "every 3rd frame at 50 % resolution" in (exhaustive_out / "report.html").read_text()


def test_coarse_to_fine_finds_short_visibility_via_near_hit():
    """A reference found in only 2 grid frames between two coarse frames is found when the coarse frame next
    to it is a near-hit; refinement grows around every (near) detection, for that reference only."""
    n, m = 40, 4  # 40 grid frames, coarse pass on every 4th (e.g. every 3rd frame, coarse step 12)
    seed = np.zeros((3, n), bool)
    seed[0, [8, 9, 10]] = True  # reference 0: near-hit at coarse frame 8, found at 9 and 10
    seed[1, [13, 14]] = True  # reference 1: found at 13 and 14 only; coarse frames 12 and 16 see nothing
    rounds = []

    def analyse(todo):
        rounds.append(todo)
        return [(k, r, bool(seed[r, k])) for k, refs in todo.items() for r in refs]

    _coarse_to_fine(n, 3, m, np.zeros(n, bool), analyse)
    done = [(k, r) for t in rounds for k, refs in t.items() for r in refs]
    coarse = set(range(0, n, m))
    assert len(done) == len(set(done))  # no pair analysed twice
    assert {k for k, r in done if r == 0} == coarse | {5, 6, 7, 9, 10, 11, 13}
    assert {k for k, r in done if r == 1} == coarse == {k for k, r in done if r == 2}  # 13, 14 never analysed: missed
    assert len(rounds) == 3


def test_unanalysed_frames_are_not_counted_as_not_found(fast_out, exhaustive_out):
    out, meta = fast_out
    s = pd.read_csv(out / "screening_summary.csv").set_index("reference").drop(index="broken")
    grid = meta["grid_frames"]
    assert meta["mode"] == "fast" and meta["coarse_step"] == 12 and "found [% of analysed frames]" not in s
    assert (s["grid frames"] == grid).all() and (s["frames analysed"] + s["frames not analysed"] == grid).all()
    assert (s["frames found"] <= s["frames analysed"]).all()
    assert np.allclose(s["found [% of grid frames]"], (100 * s["frames found"] / grid).round(2))
    assert (s.loc[["absent_1", "absent_2"], "frames not analysed"] > 0).all()  # coarse pass only: the rest is not analysed
    # what was analysed has the exhaustive answer, and nothing was lost here (the reference is in view for seconds)
    e = pd.read_csv(exhaustive_out / "screening_summary.csv").set_index("reference")
    cols = ["frames found", "first seen [mm:ss]", "last seen [mm:ss]", "visible time approx [s]", "gaze samples on image",
            "fixations on image", "max inliers", "median inliers when found"]
    assert s.loc["present", cols].tolist() == e.loc["present", cols].tolist()
    for name in CSVS[1:]:
        assert (out / name).read_bytes() == (exhaustive_out / name).read_bytes(), name
    html = (out / "report.html").read_text()
    assert "every 3rd frame at" not in html and "every 12th frame" in html and "not analysed" in html


def test_default_mode_with_40_references(e2e_recording, refs40, tmp_path):
    """Plan item 3, acceptance 7: the present reference is found among 40, and the screening gaze error is no worse
    than before the speed-ups by more than 10 %. 'Before' = the exhaustive mode (= v0.4, test above) on the same data:
    the documented v0.3.0 figure (median 8.9 px, p95 28 px; other machine) is not reproduced by v0.4.0 here
    (13.5 / 39.9 px with OpenCV 5.1, 13.4 / 38.1 px with 4.13; docs/testing.md 1k)."""
    meta = screen(e2e_recording.native_dir, refs40, tmp_path / "fast")
    screen(e2e_recording.native_dir, refs40, tmp_path / "exhaustive", **EXHAUSTIVE)
    s = pd.read_csv(tmp_path / "fast" / "screening_summary.csv").set_index("reference")
    assert s.loc["present", "frames found"] > 0.5 * meta["grid_frames"] and s.drop(index="present")["frames found"].sum() == 0
    err, before = gaze_error(tmp_path / "fast", e2e_recording), gaze_error(tmp_path / "exhaustive", e2e_recording)
    assert len(err) > 100 and err.median() <= 1.1 * before.median() and err.quantile(0.95) <= 1.1 * before.quantile(0.95)


def test_skip_unworn_skips_only_unworn_frames(e2e_recording, refs4, tmp_path):
    rec = tmp_path / "rec"
    shutil.copytree(e2e_recording.cloud_dir, rec)  # a synthetic test recording, edited only in this copy
    ft = pd.read_csv(rec / "world_timestamps.csv")["timestamp [ns]"].to_numpy()
    g = pd.read_csv(rec / "gaze.csv")
    t = (g["timestamp [ns]"] - ft[0]) / 1e9
    g.loc[(t >= 1.0) & (t < 2.0), "worn"] = 0.0  # headset off for one second
    g.to_csv(rec / "gaze.csv", index=False)
    every = screen(rec, refs4, tmp_path / "all", coarse_step=None)
    skip = screen(rec, refs4, tmp_path / "skip", coarse_step=None, skip_unworn=True)
    grid_t = (ft[::3] - ft[0]) / 1e9
    n = skip["frames_skipped_not_worn"]
    assert ((grid_t >= 1.05) & (grid_t <= 1.95)).sum() <= n <= ((grid_t >= 0.95) & (grid_t <= 2.05)).sum()
    s = pd.read_csv(tmp_path / "skip" / "screening_summary.csv").set_index("reference").drop(index="broken")
    assert (s["frames skipped (not worn)"] == n).all() and (s["frames not analysed"] == 0).all()
    assert (s["frames analysed"] == skip["grid_frames"] - n).all()  # skipped frames are neither 'analysed' nor 'not found'
    f0 = pd.read_csv(tmp_path / "all" / "screening_found_frames.csv")
    f1 = pd.read_csv(tmp_path / "skip" / "screening_found_frames.csv")
    lost = f0.merge(f1, how="left", indicator=True).query("_merge == 'left_only'")
    lost_t = (lost["timestamp [ns]"] - ft[0]) / 1e9
    # only frames inside the unworn second are missing (the look-away hides the reference there until 1.7 s)
    assert 0 < len(lost) <= n and lost_t.between(0.95, 2.05).all() and len(f1) + len(lost) == len(f0)
    assert "headset not worn" in (tmp_path / "skip" / "report.html").read_text()


def test_coarse_step_must_be_a_multiple_of_step(e2e_recording, refs4, tmp_path):
    assert main(["screen", str(e2e_recording.native_dir), str(refs4), "-o", str(tmp_path / "o"), "--coarse-step", "10", "-q"]) == 2
    assert not (tmp_path / "o").exists()
