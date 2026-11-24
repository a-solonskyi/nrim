"""Input contracts of the Cloud CSV loader and agreement with the native-format loader."""

import json
import shutil

import cv2
import numpy as np
import pandas as pd
import pytest

from neon_rim.recording import RecordingError, detect_format, load_cloud_recording, load_recording

T0 = 1_760_000_000_000_000_000
MS = 1_000_000


def write_video(path, n, size=(64, 48)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), (i * 7) % 255, np.uint8))
    w.release()


def make_cloud(tmp_path, n_frames=10, n_ts=None, sections=1, calibration=True, gaze_order=None):
    d = tmp_path / "rec"
    d.mkdir()
    n_ts = n_frames if n_ts is None else n_ts
    rows = []
    for s in range(sections):
        sid = f"{s:08d}-aaaa-bbbb"
        write_video(d / f"{sid[:8]}_{s}.0-{s + 1}.0.mp4", n_frames)
        rows += [(sid, "r1", T0 + s * 10_000 * MS + i * 33 * MS) for i in range(n_ts)]
    pd.DataFrame(rows, columns=["section id", "recording id", "timestamp [ns]"]).to_csv(d / "world_timestamps.csv", index=False)
    ts = T0 + np.arange(0, 300, 5) * MS
    g = pd.DataFrame({"section id": rows[0][0], "recording id": "r1", "timestamp [ns]": ts, "gaze x [px]": 30.0, "gaze y [px]": 20.0,
                      "worn": 1.0, "fixation id": pd.array([None] * len(ts), dtype="Int64"), "blink id": pd.array([None] * len(ts), dtype="Int64")})
    if gaze_order is not None:
        g = g.iloc[gaze_order]
    g.to_csv(d / "gaze.csv", index=False)
    if calibration:
        (d / "scene_camera.json").write_text(json.dumps({"camera_matrix": [[60, 0, 32], [0, 60, 24], [0, 0, 1]], "dist_coefs": [[0.0] * 8]}))
    (d / "info.json").write_text(json.dumps({"recording_id": "r1", "start_time": T0, "duration": 10**9}))
    return d


def test_valid_cloud_folder(tmp_path):
    rec = load_cloud_recording(make_cloud(tmp_path))
    assert rec.format == "cloud" and rec.n_frames == 10 and rec.camera.source == "scene_camera.json"
    assert [i for i, _ in rec.frames()] == list(range(10))
    assert rec.gaze["timestamp [ns]"].dtype == np.int64
    assert "fixations.csv not found" in " ".join(rec.warnings)


def test_frame_count_mismatch_is_an_error_unless_allowed(tmp_path):
    d = make_cloud(tmp_path, n_frames=10, n_ts=12)
    with pytest.raises(RecordingError, match="refusing to guess"):
        load_cloud_recording(d)
    rec = load_cloud_recording(d, allow_frame_count_mismatch=True)
    assert rec.n_frames == 10 and any("paired in order" in w for w in rec.warnings)


def test_multiple_sections_are_assigned_by_section_id(tmp_path):
    rec = load_cloud_recording(make_cloud(tmp_path, n_frames=5, sections=2))
    assert rec.n_frames == 10 and np.all(np.diff(rec.frame_timestamps_ns) > 0)
    assert len(list(rec.frames())) == 10


def test_missing_calibration_policy(tmp_path):
    d = make_cloud(tmp_path, calibration=False)
    with pytest.raises(RecordingError, match="calibration"):
        load_recording(d)
    assert load_recording(d, missing_calibration="typical").camera.source == "neon_typical"
    assert load_recording(d, missing_calibration="none").camera.source == "none"


def test_unsorted_gaze_is_sorted_with_source_rows(tmp_path):
    order = np.r_[5:60, 0:5]
    rec = load_cloud_recording(make_cloud(tmp_path, gaze_order=order))
    assert rec.gaze["timestamp [ns]"].is_monotonic_increasing
    assert rec.gaze["source row"].iloc[0] == 55 and any("sorted" in w for w in rec.warnings)


def test_missing_columns_and_float_timestamps(tmp_path):
    d = make_cloud(tmp_path)
    g = pd.read_csv(d / "gaze.csv")
    g.drop(columns=["gaze y [px]"]).to_csv(d / "gaze.csv", index=False)
    with pytest.raises(RecordingError, match="missing column"):
        load_cloud_recording(d)
    g["timestamp [ns]"] = g["timestamp [ns]"].astype(float)
    g.to_csv(d / "gaze.csv", index=False)
    with pytest.raises(RecordingError, match="integer"):
        load_cloud_recording(d)


def test_detect_format_errors(tmp_path):
    with pytest.raises(RecordingError):
        detect_format(tmp_path)
    (tmp_path / "info.json").write_text("{}")
    (tmp_path / "gaze ps1.raw").write_bytes(b"")
    with pytest.raises(RecordingError, match="no scene video"):
        detect_format(tmp_path)


def test_video_shorter_than_timestamps_detected_while_reading(tmp_path):
    d = make_cloud(tmp_path, n_frames=10)
    rec = load_cloud_recording(d)
    shutil.copy(next(d.glob("*.mp4")), tmp_path / "v.mp4")
    write_video(next(d.glob("*.mp4")), 7)  # truncated after loading
    with pytest.raises(RecordingError, match="ended after 7"):
        list(rec.frames())


def test_native_and_cloud_loaders_agree(e2e_recording):
    pytest.importorskip("pupil_labs.neon_recording")
    c = load_recording(e2e_recording.cloud_dir)
    n = load_recording(e2e_recording.native_dir)
    assert n.format == "native" and n.camera.source == "calibration.bin"
    assert np.array_equal(c.frame_timestamps_ns, n.frame_timestamps_ns)
    assert np.array_equal(c.gaze["timestamp [ns]"].to_numpy(), n.gaze["timestamp [ns]"].to_numpy())
    assert np.allclose(c.gaze[["gaze x [px]", "gaze y [px]"]].to_numpy(), n.gaze[["gaze x [px]", "gaze y [px]"]].to_numpy(), atol=1e-3)  # float32 on disk
    assert np.allclose(c.camera.K, n.camera.K) and np.allclose(c.camera.D, n.camera.D)
    assert (c.fixations["start timestamp [ns]"].to_numpy() == n.fixations["start timestamp [ns]"].to_numpy()).all()
    fc, fn = next(c.frames())[1], next(n.frames())[1]
    assert fc.shape == fn.shape and np.abs(fc.astype(int) - fn.astype(int)).mean() < 1.0
