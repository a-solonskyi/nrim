"""Timestamp alignment, per-sample status codes and fixation aggregation (no image processing)."""

import numpy as np
import pandas as pd
import pytest

from neon_rim.camera import CameraModel
from neon_rim.config import MappingConfig
from neon_rim.localization import LOCALIZED, FrameLocalization
from neon_rim.mapping import (
    INVALID_GAZE,
    MAPPED,
    NO_SCENE_FRAME,
    NOT_LOCALIZED,
    OFF_PLANE,
    OUTSIDE_WINDOW,
    LocalizationTable,
    fixation_table,
    map_fixations,
    map_gaze,
    match_frames,
)

MS = 1_000_000
T0 = 1_760_000_000_000_000_000  # realistic epoch magnitude (exceeds float64 integer precision)


def test_match_frames_nearest_backward_and_tolerance():
    frames = T0 + np.array([0, 33, 66, 100]) * MS
    samples = T0 + np.array([-60, -10, 16, 17, 50, 99, 140]) * MS
    idx, off = match_frames(samples, frames, "nearest", 50 * MS)
    assert idx.tolist() == [-1, 0, 0, 1, 2, 3, 3]  # 50 ms: 16 ms to frame 2 vs 17 ms to frame 1
    assert off[1] == -10 * MS and off[3] == -16 * MS
    tie, _ = match_frames(np.array([T0 + 50 * MS]), T0 + np.array([0, 100]) * MS, "nearest")
    assert tie[0] == 0  # exact ties go to the earlier frame
    idx, _ = match_frames(samples, frames, "backward", 50 * MS)
    assert idx.tolist() == [-1, -1, 0, 0, 1, 2, 3]
    idx, _ = match_frames(samples, frames, "nearest", 30 * MS)
    assert idx[-1] == -1  # 40 ms after the last frame


def test_match_frames_gap_in_video():
    frames = T0 + np.array([0, 33, 1000, 1033]) * MS  # ~1 s without frames
    idx, _ = match_frames(T0 + np.array([500]) * MS, frames, "nearest", 50 * MS)
    assert idx[0] == -1


def test_timestamps_survive_int64_exactly():
    ts = np.array([T0 + 1, T0 + 3, T0 + 7], dtype=np.int64)
    assert float(T0 + 1) == float(T0 + 3)  # why timestamps must never pass through float64
    idx, off = match_frames(ts, ts, "nearest")
    assert idx.tolist() == [0, 1, 2] and off.tolist() == [0, 0, 0]


def make_table(frame_ts, Hs, statuses=None, ref_size=(200, 100)):
    t = LocalizationTable.empty(np.asarray(frame_ts), ref_size[0], ref_size[1], (4, 4))
    for i, H in enumerate(Hs):
        st = LOCALIZED if statuses is None else statuses[i]
        t.set(i, FrameLocalization(status=st, H_scene_to_ref=H if st == LOCALIZED else None, n_keypoints=50, n_matches=40, n_inliers=30,
                                   similarity_grid=np.full((4, 4), 90, np.int8)))
    return t


def translation(dx, dy=0.0):
    return np.array([[1.0, 0, dx], [0, 1.0, dy], [0, 0, 1.0]])


CAM = CameraModel.pinhole(400, 300)


def gaze_df(ts, xy, fid=None):
    xy = np.asarray(xy, dtype=float)
    d = pd.DataFrame({"timestamp [ns]": np.asarray(ts, dtype=np.int64), "gaze x [px]": xy[:, 0], "gaze y [px]": xy[:, 1]})
    if fid is not None:
        d["fixation id"] = pd.array(fid, dtype="Int64")
    return d


def test_interpolation_is_exact_for_linear_motion():
    frames = T0 + np.array([0, 40]) * MS
    t = make_table(frames, [translation(0), translation(-40)])  # mapping shifts by -1 px per ms
    g = gaze_df(T0 + np.array([10, 20, 30]) * MS, [[100, 50]] * 3)
    out = map_gaze(g, t, CAM, MappingConfig(sync="interpolate"))
    assert np.allclose(out["gaze position in reference image x [px]"], [90, 80, 70])
    assert (out["frame sync"] == "interpolated").all()
    near = map_gaze(g, t, CAM, MappingConfig(sync="nearest"))
    assert np.allclose(near["gaze position in reference image x [px]"], [100, 100, 60])


def test_interpolation_requires_both_bracketing_frames():
    frames = T0 + np.array([0, 40]) * MS
    t = make_table(frames, [translation(0), None], [LOCALIZED, "too_few_inliers"])
    g = gaze_df(T0 + np.array([10, 30, -5]) * MS, [[100, 50]] * 3)
    out = map_gaze(g, t, CAM, MappingConfig(sync="interpolate"))
    assert out["mapping status"].tolist() == ["bracket_not_localized", NOT_LOCALIZED, NO_SCENE_FRAME]
    assert out["frame sync"].isna().all()
    out = map_gaze(g, t, CAM, MappingConfig(sync="interpolate", interpolation_fallback=True))
    assert out["mapping status"].tolist() == [MAPPED, NOT_LOCALIZED, MAPPED]
    assert out["frame sync"].iloc[0] == "nearest_fallback"
    assert out["frame localization status"].iloc[1] == "too_few_inliers"
    assert np.isnan(out["gaze position in reference image x [px]"].iloc[1])


def test_status_codes_and_inside_flag():
    frames = T0 + np.array([0, 33, 66]) * MS
    flip = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, -0.01, 1.0]])  # points with y > 100 lie behind the plane's horizon
    t = make_table(frames, [translation(0), None, flip], [LOCALIZED, "too_few_matches", LOCALIZED])
    g = gaze_df(T0 + np.array([0, 2, 33, 66, 500]) * MS, [[50, 50], [300, 50], [50, 50], [50, 150], [50, 50]])
    g.loc[1, "gaze x [px]"] = np.nan
    out = map_gaze(g, t, CAM, MappingConfig(sync="nearest"))
    assert out["mapping status"].tolist() == [MAPPED, INVALID_GAZE, NOT_LOCALIZED, OFF_PLANE, NO_SCENE_FRAME]
    assert out["gaze detected in reference image"].iloc[0] == True  # noqa: E712
    assert pd.isna(out["gaze detected in reference image"].iloc[2])
    out2 = map_gaze(gaze_df([T0], [[350, 50]]), t, CAM, MappingConfig(sync="nearest"))
    assert out2["mapping status"].iloc[0] == MAPPED and out2["gaze detected in reference image"].iloc[0] == False  # noqa: E712


def test_window_and_row_preservation():
    frames = T0 + np.arange(10) * 33 * MS
    t = make_table(frames, [translation(0)] * 10)
    ts = T0 + np.arange(0, 300, 5) * MS
    g = gaze_df(ts, np.full((len(ts), 2), 20.0))
    out = map_gaze(g, t, CAM, MappingConfig(), window=(int(T0 + 100 * MS), int(T0 + 200 * MS)))
    assert len(out) == len(g) and (out["timestamp [ns]"].to_numpy() == g["timestamp [ns]"].to_numpy()).all()
    inside = (ts >= T0 + 100 * MS) & (ts <= T0 + 200 * MS)
    assert (out.loc[~inside, "mapping status"] == OUTSIDE_WINDOW).all()
    assert (out.loc[inside, "mapping status"] == MAPPED).all()


def test_gaze_offset_is_applied():
    t = make_table(T0 + np.array([0]), [translation(0)])
    out = map_gaze(gaze_df([T0], [[10, 10]]), t, CAM, MappingConfig(sync="nearest", gaze_offset_px=(5.0, -2.0)))
    assert np.allclose(out[["gaze position in reference image x [px]", "gaze position in reference image y [px]"]].iloc[0], [15, 8])
    assert out["gaze x [px]"].iloc[0] == 10  # original value is preserved


def test_fixation_mapped_through_its_samples_while_head_moves():
    """Scene centroid through one homography is wrong when the head moves; per-sample mapping is right."""
    frames = T0 + np.arange(0, 400, 33) * MS
    Hs = [translation(-0.5 * k * 33) for k in range(len(frames))]  # target drifts in the scene
    t = make_table(frames, Hs, ref_size=(400, 300))
    ts = T0 + np.arange(0, 330, 5) * MS
    xy = np.column_stack([100 + 0.5 * (ts - T0) / MS, np.full(len(ts), 50.0)])  # eye follows the target: fixed reference point x=100
    g = gaze_df(ts, xy, fid=[1] * len(ts))
    mg = map_gaze(g, t, CAM, MappingConfig(sync="interpolate"))
    fix = fixation_table(g, None)
    mf = map_fixations(fix, mg, t, CAM, MappingConfig())
    assert mf["mapping status"].iloc[0] == MAPPED and mf["mapping method"].iloc[0] == "gaze_samples"
    assert abs(mf["fixation x [px]"].iloc[0] - 100) < 1.0
    assert mf["dispersion x [px]"].iloc[0] < 1.0
    # naive alternative for comparison: scene centroid mapped through the frame at the fixation midpoint
    naive = xy[:, 0].mean() + Hs[len(Hs) // 2][0, 2]
    assert abs(naive - 100) > 5


def test_fixation_partial_and_unmapped_and_duration_unchanged():
    frames = T0 + np.array([0, 33, 66, 100]) * MS
    t = make_table(frames, [translation(0), translation(0), None, None], [LOCALIZED, LOCALIZED, "too_few_inliers", "too_few_inliers"])
    ts = T0 + np.arange(0, 100, 10) * MS
    g = gaze_df(ts, np.full((len(ts), 2), 30.0), fid=[1, 1, 1, 1, 1, 1, 1, 2, 2, 2])
    fix = pd.DataFrame({"fixation id": [1, 2], "start timestamp [ns]": [ts[0], ts[7]], "end timestamp [ns]": [ts[6], ts[9]],
                        "duration [ms]": [61.5, 22.5], "fixation x [px]": [30.0, 30.0], "fixation y [px]": [30.0, 30.0]})
    mg = map_gaze(g, t, CAM, MappingConfig(sync="nearest"))
    mf = map_fixations(fix, mg, t, CAM, MappingConfig(min_fixation_mapped_fraction=0.9))
    assert mf["duration [ms]"].tolist() == [61.5, 22.5]
    assert mf["mapping status"].tolist() == ["partially_mapped", NOT_LOCALIZED]
    assert mf["gaze samples"].tolist() == [7, 3]
    assert mf["mapped gaze samples"].iloc[0] == 5 and np.isnan(mf["fixation x [px]"].iloc[1])


def test_fixation_without_gaze_samples_uses_centroid():
    t = make_table(T0 + np.array([0, 33]) * MS, [translation(0), translation(0)])
    fix = pd.DataFrame({"fixation id": [9], "start timestamp [ns]": [T0 + 5 * MS], "end timestamp [ns]": [T0 + 25 * MS],
                        "duration [ms]": [20.0], "fixation x [px]": [12.0], "fixation y [px]": [34.0]})
    mg = map_gaze(gaze_df([T0 + 300 * MS], [[1, 1]]), t, CAM, MappingConfig())
    mf = map_fixations(fix, mg, t, CAM, MappingConfig())
    assert mf["mapping method"].iloc[0] == "centroid" and mf["fixation x [px]"].iloc[0] == pytest.approx(12.0)


def test_localization_table_roundtrip(tmp_path):
    t = make_table(T0 + np.array([0, 33]) * MS, [translation(3, 4), None], [LOCALIZED, "too_few_matches"])
    t.save(tmp_path)
    u = LocalizationTable.load(tmp_path)
    assert np.allclose(t.H, u.H, equal_nan=True) and (t.status == u.status).all() and (t.grids == u.grids).all()
    assert (u.frame_timestamps_ns == t.frame_timestamps_ns).all()


def test_mapping_uses_analysed_frames_only_when_frames_are_skipped():
    """With every 2nd frame analysed, samples are interpolated between analysed frames (exact for linear motion)."""
    frames = T0 + np.arange(0, 200, 20) * MS  # 10 frames, 20 ms apart
    Hs = [translation(-k * 20.0) for k in range(10)]  # mapping shifts by -1 px per ms
    statuses = [LOCALIZED if k % 2 == 0 else "not_processed" for k in range(10)]
    t = make_table(frames, [H if st == LOCALIZED else None for H, st in zip(Hs, statuses)], statuses)
    ts = T0 + np.array([5, 25, 47, 130, 155]) * MS
    g = gaze_df(ts, [[100, 50]] * len(ts))
    out = map_gaze(g, t, CAM, MappingConfig(sync="interpolate", max_frame_offset_ms=50))
    assert (out["mapping status"] == MAPPED).all()
    assert np.allclose(out["gaze position in reference image x [px]"], 100 - (ts - T0) / MS)
    assert (out["scene frame index"].to_numpy() % 2 == 0).all()  # assigned to analysed frames only
    # after the last analysed frame (160 ms) there is no second frame to interpolate with
    late = map_gaze(gaze_df([T0 + 170 * MS, T0 + 400 * MS], [[1, 1]] * 2), t, CAM, MappingConfig(max_frame_offset_ms=50))
    assert (late["mapping status"] == "outside_window").all()
