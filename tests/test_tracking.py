"""Filling gaps by optical-flow tracking (development plan 6): checks, outputs, and "off" = neon-rim 0.4.0.

Gaps are made on purpose in the e2e recording: frames 45-48 (reference in full view; no look-away, no occluder)
are marked as failed in a copy of its localization cache, so the tracked homographies can be compared with the
exact ground truth and with the localizations that were removed. The synthetic benchmark with real failures
(head turns, blur, occluder, look-away) is ``benchmarks/run_benchmarks.py --tracking`` (docs/testing.md 1l).

Declared tolerance for tracked frames (as for localized ones): reference px error median <= 1.0, max <= 20.
"""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from conftest import output_digest
from neon_rim.camera import CameraModel
from neon_rim.cli import main
from neon_rim.config import MapperConfig, MappingConfig, TrackingConfig
from neon_rim.localization import LOCALIZED, TRACKED, FrameLocalizer, ReferenceModel, apply_homography
from neon_rim.mapping import LocalizationTable, map_gaze
from neon_rim.pipeline import run
from neon_rim.recording import load_recording
from neon_rim.report import TRACKING_PAGE
from neon_rim.schema import data_dictionary
from neon_rim.synthetic import Scenario, generate_recording
from neon_rim.tracking import TRACKING_REJECTION_REASONS, find_gaps, track_gaps

GOLDEN = Path(__file__).parent / "data" / "tracking_off_v040" / f"opencv-{'.'.join(cv2.__version__.split('.')[:2])}.json"
GAP = (45, 48)
TRK = MapperConfig(tracking=TrackingConfig(enabled=True))
AMBER_BGR = (21, 179, 251)  # "#fbb315"


def versions() -> dict:
    try:
        import av

        a = av.__version__
    except ImportError:
        a = None
    return {"opencv": cv2.__version__, "numpy": np.__version__, "pandas": pd.__version__, "av": a}


def ref_errors(H_s2r: np.ndarray, H_true: np.ndarray, w: int, h: int, cam: CameraModel) -> np.ndarray:
    """Reference-px error over the visible reference: true scene positions mapped through the estimate."""
    gx, gy = np.meshgrid(np.linspace(0, w - 1, 25), np.linspace(0, h - 1, 25))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    und, _ = apply_homography(H_true, grid)
    px = cam.distort_points(und)
    vis = np.isfinite(px).all(1) & (px[:, 0] >= 0) & (px[:, 0] < cam.width) & (px[:, 1] >= 0) & (px[:, 1] < cam.height)
    return np.linalg.norm(apply_homography(H_s2r, und[vis])[0] - grid[vis], axis=1)


def gaze_errors(gaze: pd.DataFrame, gt: pd.DataFrame) -> np.ndarray:
    return np.hypot(gaze["gaze position in reference image x [px]"] - gt["gt reference x [px]"],
                    gaze["gaze position in reference image y [px]"] - gt["gt reference y [px]"]).to_numpy()


@pytest.fixture(scope="module")
def gap_cache(e2e_run, tmp_path_factory):
    """The e2e localizations with frames GAP marked as failed (as in a head movement); everything else unchanged."""
    d = tmp_path_factory.mktemp("gap_cache")
    t = LocalizationTable.load(e2e_run.out_dir / ".cache")
    a, b = GAP
    assert (t.status[a - 1:b + 2] == LOCALIZED).all()
    t.status[a:b + 1] = "too_few_inliers"
    t.H[a:b + 1] = np.nan
    t.save(d, e2e_run.summary["recording"]["recording_id"])
    return d


@pytest.fixture(scope="module")
def tracked_run(e2e_recording, gap_cache, tmp_path_factory):
    out = tmp_path_factory.mktemp("tracked_out")
    shutil.copytree(gap_cache, out / ".cache")
    return run(e2e_recording.cloud_dir, e2e_recording.reference_path, out, TRK, validation_video=True, cache_dir=out / ".cache")


def test_outputs_without_tracking_equal_v040(e2e_recording, e2e_run, tmp_path):
    """Acceptance 3: tracking off (the default) -> every file of an export is byte-identical to neon-rim 0.4.0 before
    tracking existed (commit 6c0cc32); summary.json and report.html apart from creation time, run times and absolute
    paths. Digests per OpenCV version in tests/data/tracking_off_v040 (synthetic video, SIFT and encoders differ)."""
    if not GOLDEN.exists():
        pytest.skip(f"no neon-rim 0.4.0 digests stored for OpenCV {cv2.__version__}")
    gold = json.loads(GOLDEN.read_text())
    if gold["versions"] != versions():
        pytest.skip(f"digests made with {gold['versions']}; this environment has {versions()}")
    from neon_rim.aoi import grid_aois

    root = e2e_recording.reference_path.parent
    assert output_digest(e2e_run.out_dir, root, e2e_run.out_dir) == gold["runs"]["default"]
    out = tmp_path / "grid_step2"  # also AOI files and skipped frames
    run(e2e_recording.cloud_dir, e2e_recording.reference_path, out, validation_video=False, cache_dir=None, frame_step=2,
        aois=grid_aois(1200, 1600, 2, 3))
    assert output_digest(out, root, out) == gold["runs"]["aoi_grid_step2"]


def test_config_off_by_default():
    assert not MapperConfig().tracking.enabled
    assert "tracking" not in MapperConfig().to_dict()  # summaries without tracking stay as before
    assert MapperConfig().to_dict(all_sections=True)["tracking"]["max_gap_frames"] == 10  # 'neon-rim config' shows it
    assert TRK.to_dict()["tracking"]["enabled"] and MapperConfig.from_dict(TRK.to_dict()) == TRK
    with pytest.raises(ValueError):
        TrackingConfig(max_gap_frames=0)


def test_find_gaps():
    L, F, S = LOCALIZED, "too_few_inliers", "not_processed"
    st = np.array([F, L, F, F, L, S, L, S, F, S, L, F, F], dtype=object)
    assert find_gaps(st, 0, len(st)) == [(2, 3), (7, 9)]  # a run of skipped frames only is no gap; no gap at the edges
    assert find_gaps(st, 0, len(st), fill_skipped=True) == [(2, 3), (5, 5), (7, 9)]
    assert find_gaps(st, 3, len(st)) == [(7, 9)]  # localized frames outside the range are not used


def test_gap_filled_as_accurately_as_localized(e2e_recording, e2e_run, gap_cache):
    rec = load_recording(e2e_recording.cloud_dir)
    loc = FrameLocalizer(ReferenceModel.from_file(e2e_recording.reference_path), rec.camera)
    table = LocalizationTable.load(gap_cache)
    out, info = track_gaps(rec, loc, table, (0, len(table)), TrackingConfig(enabled=True))
    rec.close()
    a, b = GAP
    assert (out.status[a:b + 1] == TRACKED).all() and (table.status[a:b + 1] == "too_few_inliers").all()  # input unchanged
    assert (out.tracking["detection status"].to_numpy() == table.status).all() and info["frames_tracked"] >= 4
    tr = out.tracking.iloc[a:b + 1]
    assert tr["tracked from frame"].tolist() == [a - 1, a - 1, b + 1, b + 1]  # the nearer side
    assert (tr["tracking points"] >= 25).all() and (tr["tracking side disagreement [px]"] <= 2.0).all()
    assert (tr["tracking photometric score"] >= 0.35).all() and (out.grids[a:b + 1] != -128).any()
    cam, Hgt = rec.camera, e2e_recording.homographies
    for i in range(a, b + 1):
        e = ref_errors(out.H[i], Hgt[i], 1200, 1600, cam)
        e_det = ref_errors(e2e_run.table.H[i], Hgt[i], 1200, 1600, cam)  # the localization that was removed
        assert np.median(e) <= 1.0 and e.max() <= 20, i
        assert np.median(e) <= np.median(e_det) + 0.5, i  # as good as the frame's own localization
    # never during the look-away (1.0-1.7 s) or without the reference in view
    ft = e2e_recording.frame_truth
    away = (ft["t [s]"] >= 1.0) & (ft["t [s]"] <= 1.7) | (ft["gt visible fraction"] == 0)
    assert not (out.status == TRACKED)[away.to_numpy()].any()
    assert set(out.status[np.char.startswith(out.status.astype(str), "tracking_")]) <= set(TRACKING_REJECTION_REASONS)


def test_inconsistent_or_long_gaps_are_rejected_with_reasons(e2e_recording, gap_cache):
    rec = load_recording(e2e_recording.cloud_dir)
    loc = FrameLocalizer(ReferenceModel.from_file(e2e_recording.reference_path), rec.camera)
    table = LocalizationTable.load(gap_cache)
    a, b = GAP
    bad = LocalizationTable.load(gap_cache)
    bad.H[b + 1] = bad.H[b + 1] @ np.array([[1, 0, -3.0], [0, 1, 0], [0, 0, 1]])  # right side's localization 3 px off
    out, _ = track_gaps(rec, loc, bad, (0, len(table)), TrackingConfig(enabled=True))
    assert (out.status[a:b + 1] == "tracking_sides_disagree").all()
    assert (out.tracking["tracking side disagreement [px]"].iloc[a:b + 1] > 2.0).all() and np.isnan(out.H[a:b + 1]).all()
    out, info = track_gaps(rec, loc, table, (0, len(table)), TrackingConfig(enabled=True, max_gap_frames=3))
    rec.close()
    assert (out.status[a:b + 1] == "tracking_gap_too_long").all() and info["gaps_longer_than_max"] >= 1
    assert out.tracking.iloc[a:b + 1, 1:].isna().all().all()  # not tried: no tracking values
    assert info["rejected"]["tracking_gap_too_long"] == int((out.status == "tracking_gap_too_long").sum())


def test_tracked_frames_are_mapped_and_marked():
    """Mapping through tracked frames: like localized ones, every mapped row says whether a tracked frame was used."""
    cam = CameraModel.pinhole(400, 300, focal=300.0)
    ts = 1_760_000_000_000_000_000 + np.array([0, 33, 66, 100]) * 1_000_000
    t = LocalizationTable.empty(ts, 200, 100, (4, 4))
    t.status[:] = [LOCALIZED, TRACKED, LOCALIZED, LOCALIZED]
    t.H[:] = np.eye(3)
    t.tracking = pd.DataFrame({"detection status": ["localized", "too_few_inliers", "localized", "localized"]})
    gaze = pd.DataFrame({"timestamp [ns]": ts[0] + np.array([10, 40, 70, 90]) * 1_000_000, "gaze x [px]": 50.0, "gaze y [px]": 40.0})
    for sync, want in (("interpolate", [True, True, False, False]), ("nearest", [False, True, False, False])):
        g = map_gaze(gaze, t, cam, MappingConfig(sync=sync))
        assert (g["mapping status"] == "mapped").all(), sync
        assert g["mapped via tracked frame"].tolist() == want, sync
    t.tracking = None  # without tracking: no extra column
    assert "mapped via tracked frame" not in map_gaze(gaze, t, cam)


def test_export_with_tracking(tracked_run, e2e_run, e2e_recording, gap_cache):
    out, s = tracked_run.out_dir, tracked_run.summary
    a, b = GAP
    fl = pd.read_csv(out / "frame_localizations.csv")
    assert (fl.loc[a:b, "localization status"] == "tracked").all() and (fl.loc[a:b, "detection status"] == "too_few_inliers").all()
    assert not fl.loc[a:b, "reference image localized"].any() and fl.loc[a:b, "h11"].notna().all()
    for name in ("gaze_mapped.csv", "fixations_mapped.csv", "frame_localizations.csv"):  # every column documented
        header = set((out / name).read_text().splitlines()[0].split(",")) - {f"h{r}{c}" for r in (1, 2, 3) for c in (1, 2, 3)}
        assert header <= set(data_dictionary(tracking=True)["column"]), name  # h11 .. h33: one row
    dd = pd.read_csv(out / "data_dictionary.csv")
    assert len(dd) == len(data_dictionary(tracking=True)) and "mapped via tracked frame" in set(dd["column"])

    rec = load_recording(e2e_recording.cloud_dir)  # the same localizations mapped without tracking
    g0 = map_gaze(rec.gaze, LocalizationTable.load(gap_cache), rec.camera, MappingConfig(), rec.recording_id)
    rec.close()
    g, gt = tracked_run.gaze, e2e_recording.ground_truth
    mapped = (g["mapping status"] == "mapped").to_numpy()
    via = g["mapped via tracked frame"].fillna(False).to_numpy(dtype=bool)
    assert g.loc[~mapped, "mapped via tracked frame"].isna().all() and via.sum() == s["gaze"]["mapped_via_tracked_frame"] > 20
    assert set(g.loc[via, "scene frame index"]) <= set(range(a - 1, b + 2))
    same = mapped & ~via  # rows not using a tracked frame are mapped exactly as without tracking
    cols = ["gaze position in reference image x [px]", "gaze position in reference image y [px]"]
    assert np.array_equal(g.loc[same, cols].to_numpy(), g0.loc[same, cols].to_numpy())
    on = gt["gt on reference"].to_numpy()
    e = gaze_errors(g, gt)[via & on]
    assert len(e) > 10 and np.median(e) <= 1.0 and e.max() <= 20  # the declared tolerance

    f = pd.read_csv(out / "fixations_mapped.csv")
    cols = list(f.columns)
    assert cols.index("tracked gaze samples") == cols.index("mapped gaze samples") + 1
    fid = g["fixation id"]
    sel = mapped & fid.notna().to_numpy()
    per_fix = pd.Series(via[sel]).groupby(fid[sel].astype(int).to_numpy()).sum()
    got = f.set_index("fixation id")["tracked gaze samples"]
    assert (got.loc[per_fix.index] == per_fix).all() and got.sum() > 0

    loc = s["localization"]
    assert loc["frames_tracked"] >= 4 and loc["coverage_with_tracking"] > loc["localization_coverage"]
    assert loc["tracking"]["frames_tracked"] == loc["frames_tracked"] == loc["status_counts"]["tracked"]
    assert s["config"]["tracking"]["enabled"] and "tracking" in s["method"] and "coverage_with_tracking" in s["definitions"]
    assert loc["frames_localized"] == e2e_run.summary["localization"]["frames_localized"] - 4  # tracked are not localized
    assert s["outputs"]["validation"]["validation_video"]["frame_step"] == 1  # every tracked frame is in the video


def test_report_shows_tracked_frames(tracked_run):
    html = (tracked_run.out_dir / "report.html").read_text(encoding="utf-8")
    assert "__TRACKED" not in html and all(code in html for code in TRACKING_PAGE.values())
    from test_report import embedded_data

    d = embedded_data(html)
    assert d["frames"]["c"].count(3) == tracked_run.summary["localization"]["frames_tracked"]
    assert sum(d["gaze"]["tr"]) == tracked_run.summary["gaze"]["mapped_via_tracked_frame"]


def test_report_tracked_numbers_equal_csv(tracked_run, tmp_path):
    from test_report import CHROME, chrome, embedded_data, page_numbers

    if CHROME is None:
        pytest.skip("Google Chrome / Chromium not installed")
    out = tracked_run.out_dir
    page = page_numbers(chrome(tmp_path, (out / "report.html").as_uri(), "--dump-dom"))
    assert embedded_data((out / "report.html").read_text(encoding="utf-8"))["gaze"]["tr"]
    s = tracked_run.summary
    assert page["frames-tracked"] == s["localization"]["frames_tracked"]
    assert page["gaze-tracked"] == s["gaze"]["mapped_via_tracked_frame"]
    assert page["frames-localized"] == s["localization"]["frames_localized"]


def test_cli_tracking_and_frame_command(e2e_recording, gap_cache, tmp_path, capsys):
    out = tmp_path / "out"
    shutil.copytree(gap_cache, out / ".cache")  # 'auto' cache of the run
    assert main(["map", str(e2e_recording.cloud_dir), str(e2e_recording.reference_path), "-o", str(out), "--tracking", "--no-video"]) == 0
    assert "frames tracked (gaps filled)" in capsys.readouterr().out
    fl = pd.read_csv(out / "frame_localizations.csv")
    assert (fl.loc[GAP[0]:GAP[1], "localization status"] == "tracked").all()
    assert main(["frame", str(out), "--frames", "46", "-o", str(tmp_path / "png")]) == 0  # shown as exported: tracked
    img = cv2.imread(str(tmp_path / "png" / "validation_frame_000046.png"))
    assert (np.abs(img.astype(int) - AMBER_BGR).sum(axis=2) < 30).sum() > 100  # amber outline and badge
    capsys.readouterr()
    assert main(["config"]) == 0 and json.loads(capsys.readouterr().out)["tracking"]["enabled"] is False


def test_negative_control_has_no_tracked_frames(tmp_path):
    rec = generate_recording(tmp_path / "neg", Scenario(name="neg", seed=31, duration_s=1.5, with_reference=False))
    r = run(rec.cloud_dir, rec.reference_path, tmp_path / "out", TRK, validation_video=False, cache_dir=None)
    assert r.summary["localization"]["frames_tracked"] == 0 and r.summary["gaze"]["mapped"] == 0
    assert r.summary["localization"]["tracking"]["gaps"] == 0


def test_batch_tracking_flag(monkeypatch, tmp_path):
    """`neon-rim batch --tracking` hands the tracking setting to the study (which maps every recording with it)."""
    import neon_rim.study as study

    seen = {}

    def fake_run_study(*args, **kwargs):
        seen["cfg"] = args[4]
        return {"counts": {"processed": 0, "skipped": 0, "failed": 0, "missing": 0, "excluded rows (of ok)": 0}, "warnings": []}

    monkeypatch.setattr(study, "run_study", fake_run_study)
    assert main(["batch", str(tmp_path), str(tmp_path), "-o", str(tmp_path / "out"), "--tracking", "-q"]) == 0
    assert seen["cfg"].tracking.enabled and seen["cfg"].localizer == MapperConfig().localizer
