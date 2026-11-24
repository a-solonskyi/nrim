"""End-to-end pipeline on a synthetic Neon recording with exact ground truth.

Declared tolerances (reference image 1200x1600 px, i.e. ~2.9 px per mm of a 42 cm poster):
    gaze mapping error, mapped samples on the reference: median <= 1.0 px, 95th pct <= 3.0 px
    no mapped sample where the reference is not in view; no localization in frames without it
"""

import json

import numpy as np
import pandas as pd
import pytest

from conftest import tree_digest
from neon_rim.pipeline import run
from neon_rim.schema import data_dictionary
from neon_rim.synthetic import Scenario, generate_recording
from neon_rim.viz import compute_density


@pytest.fixture(scope="module")
def outputs(e2e_run):
    d = e2e_run.out_dir
    return {
        "dir": d,
        "gaze": pd.read_csv(d / "gaze_mapped.csv"),
        "fix": pd.read_csv(d / "fixations_mapped.csv"),
        "frames": pd.read_csv(d / "frame_localizations.csv"),
        "summary": json.loads((d / "summary.json").read_text()),
    }


def test_all_outputs_written(outputs):
    names = {p.name for p in outputs["dir"].iterdir()}
    for f in ["gaze_mapped.csv", "fixations_mapped.csv", "frame_localizations.csv", "summary.json", "data_dictionary.csv",
              "reference_image.png", "heatmap_fixation_duration.png", "heatmap_fixation_count.png", "heatmap_gaze.png",
              "heatmap_gaze_density.npy", "fixations.png", "scanpath.png", "validation_frames.png", "validation.mp4"]:
        assert f in names, f


def test_one_row_per_input_sample_and_frame(outputs, e2e_recording):
    gt = e2e_recording.ground_truth
    assert len(outputs["gaze"]) == len(gt)
    assert (outputs["gaze"]["timestamp [ns]"].to_numpy() == gt["timestamp [ns]"].to_numpy()).all()
    assert len(outputs["frames"]) == len(e2e_recording.frame_truth)
    assert set(outputs["fix"]["fixation id"]) == set(e2e_recording.fixations["fixation id"])


def test_gaze_accuracy_against_ground_truth(outputs, e2e_recording):
    g, gt = outputs["gaze"], e2e_recording.ground_truth
    m = (g["mapping status"] == "mapped").to_numpy() & gt["gt on reference"].to_numpy()
    err = np.hypot(g["gaze position in reference image x [px]"] - gt["gt reference x [px]"],
                   g["gaze position in reference image y [px]"] - gt["gt reference y [px]"])[m]
    assert m.sum() > 0.5 * len(g)
    assert np.median(err) <= 1.0
    assert np.percentile(err, 95) <= 3.0


def test_no_mapping_without_reference_in_view(outputs, e2e_recording):
    ft = e2e_recording.frame_truth
    loc = outputs["frames"]["reference image localized"].astype(str).str.upper().eq("TRUE").to_numpy()
    assert not (loc & (ft["gt visible fraction"].to_numpy() == 0)).any()
    g, gt = outputs["gaze"], e2e_recording.ground_truth
    no_target = ~np.isfinite(gt["gt reference x [px]"].to_numpy())
    assert not ((g["mapping status"] == "mapped").to_numpy() & no_target).any()


def test_inside_flag_matches_ground_truth(outputs, e2e_recording):
    g, gt = outputs["gaze"], e2e_recording.ground_truth
    m = (g["mapping status"] == "mapped").to_numpy()
    inside = g["gaze detected in reference image"].astype(str).str.upper().eq("TRUE").to_numpy()
    assert (inside[m] == gt["gt on reference"].to_numpy()[m]).mean() > 0.99  # disagreements only within ~1 px of the border


def test_unmapped_rows_have_reason_and_empty_coordinates(outputs):
    g = outputs["gaze"]
    un = g["mapping status"] != "mapped"
    assert un.any() and g.loc[un, "mapping status"].notna().all()
    assert g.loc[un, ["gaze position in reference image x [px]", "gaze position in reference image y [px]"]].isna().all().all()
    nl = g["mapping status"] == "not_localized"
    assert (g.loc[nl, "frame localization status"] != "localized").all()


def test_occlusion_flag(outputs, e2e_recording):
    """Flag is evaluated where it is defined (textured reference cells); elsewhere it must be NA, never FALSE."""
    g, gt = outputs["gaze"], e2e_recording.ground_truth
    sel = (g["mapping status"] == "mapped").to_numpy() & gt["gt on reference"].to_numpy()
    defined = g["local image similarity"].notna().to_numpy()
    po = g["possibly occluded"].astype(str).str.upper().eq("TRUE").to_numpy()
    occ = gt["gt occluded"].to_numpy()
    assert (occ & sel & defined).sum() >= 10
    assert (po & occ & sel & defined).sum() / (occ & sel & defined).sum() >= 0.6
    assert (po & ~occ & sel).sum() / max(1, (~occ & sel).sum()) <= 0.02
    assert g.loc[~defined, "possibly occluded"].isna().all()


def test_fixations_mapped_from_samples(outputs, e2e_recording):
    f = outputs["fix"].set_index("fixation id")
    gtf = e2e_recording.fixations.set_index("fixation id")
    ok = (f["mapping status"] == "mapped") & (f["mapped sample fraction"] == 1.0)
    assert ok.sum() >= 3
    err = np.hypot(f.loc[ok, "fixation x [px]"] - gtf.loc[ok[ok].index, "gt reference x [px]"],
                   f.loc[ok, "fixation y [px]"] - gtf.loc[ok[ok].index, "gt reference y [px]"])
    assert err.max() <= 3.0
    assert np.allclose(f["duration [ms]"], gtf.loc[f.index, "duration [ms]"])


def test_csv_conventions_for_r(outputs):
    text = (outputs["dir"] / "gaze_mapped.csv").read_text()
    assert ",nan," not in text and ",NaN," not in text and ",True," not in text
    assert set(outputs["gaze"]["gaze detected in reference image"].dropna().astype(str).str.upper()) <= {"TRUE", "FALSE"}
    header = text.splitlines()[0].split(",")
    documented = set(data_dictionary()["column"])
    assert set(header) <= documented
    ts = pd.read_csv(outputs["dir"] / "gaze_mapped.csv", dtype={"timestamp [ns]": "int64"})["timestamp [ns]"]
    assert ts.iloc[0] > 1e18


def test_summary_provenance(outputs, e2e_recording):
    s = outputs["summary"]
    assert len(s["reference_image"]["sha256"]) == 64
    assert s["camera"]["calibration_status"] == "present"
    assert s["config"]["mapping"]["sync"] == "interpolate"
    assert s["gaze"]["samples_in_window"] == len(e2e_recording.ground_truth)
    assert sum(s["gaze"]["status_counts"].values()) == len(e2e_recording.ground_truth)
    assert s["localization"]["frames_in_window"] == len(e2e_recording.frame_truth)
    assert any(f["file"] == "gaze.csv" and "sha256" in f for f in s["recording"]["input_files"])


def test_recording_folder_unchanged_and_cache_reuse_is_identical(e2e_recording, tmp_path):
    before = tree_digest(e2e_recording.cloud_dir)
    a = run(e2e_recording.cloud_dir, e2e_recording.reference_path, tmp_path / "a", validation_video=False, cache_dir=tmp_path / "cache")
    b = run(e2e_recording.cloud_dir, e2e_recording.reference_path, tmp_path / "b", validation_video=False, cache_dir=tmp_path / "cache")
    assert not a.summary["localization"]["cache"]["used"] and b.summary["localization"]["cache"]["used"]
    assert (tmp_path / "a" / "gaze_mapped.csv").read_bytes() == (tmp_path / "b" / "gaze_mapped.csv").read_bytes()
    assert tree_digest(e2e_recording.cloud_dir) == before


def test_event_window(e2e_recording, e2e_run, tmp_path):
    ts = e2e_recording.ground_truth["timestamp [ns]"].to_numpy()
    w = (int(ts[200]), int(ts[400]))
    r = run(e2e_recording.cloud_dir, e2e_recording.reference_path, tmp_path / "w", window=w, validation_video=False,
            cache_dir=e2e_run.out_dir / ".cache")
    st = r.gaze["mapping status"].to_numpy()
    assert (st[:200] == "outside_window").all() and (st[401:] == "outside_window").all()
    assert r.summary["gaze"]["samples_in_window"] == 201
    full = e2e_run.gaze.set_index("timestamp [ns]")
    sub = r.gaze.set_index("timestamp [ns]").iloc[200:401]
    assert np.allclose(sub["gaze position in reference image x [px]"], full.loc[sub.index, "gaze position in reference image x [px]"], equal_nan=True)


def test_output_inside_recording_is_refused(e2e_recording):
    with pytest.raises(ValueError, match="inside the recording"):
        run(e2e_recording.cloud_dir, e2e_recording.reference_path, e2e_recording.cloud_dir / "out", validation_video=False)


def test_negative_control_recording_without_reference(tmp_path):
    rec = generate_recording(tmp_path / "neg", Scenario(name="neg", seed=31, duration_s=1.5, with_reference=False))
    r = run(rec.cloud_dir, rec.reference_path, tmp_path / "out", validation_video=False, cache_dir=None)
    assert r.summary["localization"]["frames_localized"] == 0
    assert r.summary["gaze"]["mapped"] == 0
    assert (tmp_path / "out" / "heatmap_gaze.png").exists()  # empty heatmap is still written, with n = 0 in its title


def test_heatmap_orientation_and_weighting():
    # one long fixation top-left, one short bottom-right: duration weighting must favour top-left, count must not
    x, y = np.array([100.0, 900.0]), np.array([200.0, 1400.0])
    d_dur, s = compute_density(x, y, np.array([900.0, 100.0]), 1200, 1600, sigma_px=30)
    d_cnt, _ = compute_density(x, y, np.ones(2), 1200, 1600, sigma_px=30)
    r, c = np.unravel_index(np.argmax(d_dur), d_dur.shape)
    assert abs(c / s - 100) < 5 and abs(r / s - 200) < 5  # no flip / transpose
    a = d_dur[int(200 * s), int(100 * s)] / d_dur[int(1400 * s), int(900 * s)]
    assert a == pytest.approx(9.0, rel=0.05)
    assert d_cnt[int(200 * s), int(100 * s)] == pytest.approx(d_cnt[int(1400 * s), int(900 * s)], rel=0.05)
    assert d_dur.sum() / (s * s) == pytest.approx(1000.0, rel=0.02)  # total weight preserved (ms)


def _lightness(bgr_lut: np.ndarray, cvd: np.ndarray) -> np.ndarray:
    """CIE L* of 8-bit colours after a linear-RGB colour-vision-deficiency simulation."""
    rgb = bgr_lut[:, ::-1] / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = np.clip(lin @ cvd.T, 0, 1) @ [0.2126, 0.7152, 0.0722]
    return np.where(y > 0.008856, 116 * np.cbrt(y) - 16, 903.3 * y)


def test_heatmap_palettes():
    """Development plan 4b: only colours change; every palette has a legend and is ordered in lightness."""
    from neon_rim.config import HEATMAP_PALETTES, HeatmapConfig
    from neon_rim.viz import _lut, make_heatmap

    rng = np.random.default_rng(3)
    fix = pd.DataFrame({"fixation detected in reference image": True, "fixation x [px]": rng.uniform(0, 400, 30),
                        "fixation y [px]": rng.uniform(0, 300, 30), "duration [ms]": rng.uniform(80, 900, 30)})
    ref = np.full((300, 400, 3), 128, np.uint8)
    base_density, figs = None, {}
    for name in HEATMAP_PALETTES:
        fig, density, info = make_heatmap(ref, None, fix, HeatmapConfig(palette=name))
        if base_density is None:
            base_density = density
        assert np.array_equal(density, base_density) and info["palette"] == name  # identical numbers
        legend = fig[:, -int(190 * 0.9):]  # 400 px reference -> 900 px figure: legend 190 px * 0.9
        lut = _lut(name)
        for k in (5, 128, 250):  # the colour bar shows this palette
            assert np.all(legend == lut[k], axis=2).any(), (name, k)
        figs[name] = fig
    assert all(not np.array_equal(figs["blue"], figs[n]) for n in HEATMAP_PALETTES if n != "blue")
    # colour-blind safe: lightness monotonic for normal vision and simulated protan-/deutan-/tritanopia
    # (Machado et al. 2009, severity 1); rainbow maps fail this
    cvd = [np.eye(3),
           np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
           np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
           np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]])]
    import cv2
    jet = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0]
    for lut in [_lut(n) for n in HEATMAP_PALETTES] + [jet]:
        for m in cvd:
            L = _lightness(lut.astype(float), m)
            steps = np.diff(L) * np.sign(L[-1] - L[0])
            ok = steps.min() > -0.5 and abs(L[-1] - L[0]) > 60
            assert ok == (lut is not jet)
    with pytest.raises(ValueError):
        HeatmapConfig(palette="jet")


def test_stopped_localization_is_kept_and_resumed(e2e_recording, tmp_path):
    from neon_rim.config import MapperConfig
    from neon_rim.localization import ReferenceModel
    from neon_rim.pipeline import Cancelled, get_localization
    from neon_rim.recording import load_recording

    rec = load_recording(e2e_recording.cloud_dir)
    ref = ReferenceModel.from_file(e2e_recording.reference_path)
    calls = {"n": 0}

    def cancel_after_some():
        calls["n"] += 1
        return calls["n"] > 30

    with pytest.raises(Cancelled):
        get_localization(rec, ref, MapperConfig(), (40, 100), tmp_path, workers=2, should_cancel=cancel_after_some)
    t, _, info = get_localization(rec, ref, MapperConfig(), (40, 100), tmp_path, workers=2)
    assert info["used"] and 0 < info["frames_localized_now"] < 60  # resumed, not restarted
    st = t.status
    assert (st[40:100] != "not_processed").all() and (st[:40] == "not_processed").all() and (st[100:] == "not_processed").all()


def test_frames_start_mid_video_match_sequential(e2e_recording):
    from neon_rim.recording import load_recording

    for d in (e2e_recording.cloud_dir, e2e_recording.native_dir):
        rec = load_recording(d)
        seq = {i: f for i, f in rec.frames(0, 60) if i >= 50}
        jumped = dict(rec.frames(50, 60))
        assert list(jumped) == list(range(50, 60))
        assert all(np.array_equal(seq[i], jumped[i]) for i in range(50, 60))


def test_frame_step_trades_accuracy_for_speed(e2e_recording, tmp_path):
    """Declared tolerance with every 2nd frame analysed: median <= 2.0 px, p95 <= 6.0 px."""
    r = run(e2e_recording.cloud_dir, e2e_recording.reference_path, tmp_path / "s2", validation_video=False, cache_dir=None, frame_step=2)
    assert r.summary["frame_step"] == 2
    assert r.summary["localization"]["frames_analysed"] == len(range(0, len(e2e_recording.frame_truth), 2))
    assert r.summary["config"]["mapping"]["max_frame_offset_ms"] > 50  # widened for skipped frames
    g, gt = r.gaze, e2e_recording.ground_truth
    m = (g["mapping status"] == "mapped").to_numpy() & gt["gt on reference"].to_numpy()
    err = np.hypot(g["gaze position in reference image x [px]"] - gt["gt reference x [px]"],
                   g["gaze position in reference image y [px]"] - gt["gt reference y [px]"])[m]
    assert m.sum() > 0.5 * len(g) and np.median(err) <= 2.0 and np.percentile(err, 95) <= 6.0
    assert (tmp_path / "s2" / "validation_frames.png").exists()
