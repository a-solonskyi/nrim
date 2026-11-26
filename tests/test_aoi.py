"""AOIs and AOI statistics (development plan item 1).

1. Definitions on hand-made data where every metric is known exactly.
2. Acceptance: the synthetic e2e recording with AOIs; metrics vs. ground truth (true positions and timings).
3. Outputs: files, documented columns, figures, report.html, CLI, and the R snippet of docs/output_format.md.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from neon_rim.aoi import aoi_path, aoi_tables, contains, grid_aois, load_aois, parse_grid, rectangle, resolve, save_aois, unique_name
from neon_rim.config import AOIConfig, MapperConfig
from neon_rim.pipeline import run
from neon_rim.schema import data_dictionary

ROOT = Path(__file__).resolve().parents[1]
MS = 1_000_000
WS = 10**18  # window start [ns]


# ------------------------------------------------------------------ definitions
def test_aoi_file_roundtrip_and_validation(tmp_path):
    assert aoi_path("/x/cat.jpg") == Path("/x/cat.aois.json") and aoi_path("a.b.png").name == "a.b.aois.json"
    aois = [rectangle("logo", 10, 20, 5, 2), {"name": "tri", "points": [[0, 0], [9, 0], [0, 9]], "color": "red"}]
    p = save_aois(tmp_path / "x.aois.json", aois, 100, 80, "abc", "x.png")
    got, image = load_aois(p, 100, 80)
    assert [a["name"] for a in got] == ["logo", "tri"] and got[0]["points"] == [[5, 2], [10, 2], [10, 20], [5, 20]]
    assert got[0]["shape"] == "rectangle" and got[1]["shape"] == "polygon" and image == {"file": "x.png", "width": 100, "height": 80, "sha256": "abc"}
    assert got[1]["color"].startswith("#")  # invalid colour replaced by a default
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(ValueError, match="made for a 100 x 80 px image"):
        load_aois(p, 200, 80)
    for bad, msg in [([{"name": "a", "points": [[0, 0], [1, 1]]}], "at least 3"), ([{"name": " ", "points": [[0, 0], [1, 0], [0, 1]]}], "no name"),
                     ([rectangle("a", 0, 0, 1, 1), rectangle("a", 2, 2, 3, 3)], "more than once"),
                     ([{"name": "a", "points": [[0, 0], [1, 1], [2, 2]]}], "zero area"), ([{"name": "a", "points": [[0, 0], [1, "x"], [0, 1]]}], "3 points")]:
        with pytest.raises(ValueError, match=msg):
            save_aois(tmp_path / "bad.aois.json", bad, 10, 10)
    (tmp_path / "junk.json").write_text('{"aois": []}')
    with pytest.raises(ValueError, match="not a neon-rim AOI file"):
        load_aois(tmp_path / "junk.json")
    (tmp_path / "broken.json").write_text("{")
    with pytest.raises(ValueError, match="cannot read"):
        load_aois(tmp_path / "broken.json")
    # 'auto': no file -> no AOIs; another image version (same size) is accepted with a warning flag
    assert resolve("auto", tmp_path / "nothing.png", 10, 10, "") == ([], None)
    shutil.copy(p, aoi_path(tmp_path / "img.png"))
    items, info = resolve("auto", tmp_path / "img.png", 100, 80, "other")
    assert len(items) == 2 and info["image_sha256_matches"] is False and info["source"].endswith("img.aois.json")
    assert unique_name("logo", ["logo", "logo (2)"]) == "logo (3)" and unique_name("", []) == "AOI"


def test_grid_covers_the_image_once():
    g = grid_aois(90, 60, *parse_grid("2x3"))
    assert [a["name"] for a in g] == ["r1c1", "r1c2", "r1c3", "r2c1", "r2c2", "r2c3"]
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-0.5, 89.5, 5000), rng.uniform(-0.5, 59.5, 5000)
    n = sum(contains(a["points"], x, y).astype(int) for a in g)
    assert (n == 1).all()  # random points: in exactly one cell (shared edges have zero area)
    for bad in ("3", "0x2", "2x99", "axb"):
        with pytest.raises(ValueError):
            parse_grid(bad)


def test_contains_matches_opencv_and_handles_margin():
    L = [[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]]  # concave
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-3, 13, 20000), rng.uniform(-3, 13, 20000)
    poly = np.array(L, np.float32)
    d = np.array([cv2.pointPolygonTest(poly, (float(a), float(b)), True) for a, b in zip(x, y)])
    assert (contains(L, x, y) == (d >= 0)).all()
    assert (contains(L, x, y, 1.5) == (d >= -1.5)).all()
    assert contains(L, [10, 4, 7, np.nan], [2, 7, 7, 1]).tolist() == [True, True, False, False]  # outline included; NaN never inside


def _handmade():
    """Image 100 x 100; AOI A and B overlap in 30..40; C is never fixated. Expected values in the test."""
    aois = [rectangle("A", 0, 0, 40, 40), rectangle("B", 30, 30, 70, 70), rectangle("C", 80, 80, 95, 95)]
    # (id, start [ms after WS], duration [ms], status, x, y); samples only for fixation 10 (others: no samples)
    fx = [(1, -20, 100, "mapped", 10, 10), (2, 200, 150, "mapped", 35, 35), (3, 400, 120, "mapped", 50, 50),
          (4, 600, 90, "not_localized", np.nan, np.nan), (5, 800, 150, "mapped", 60, 60), (6, 1000, 90, "partially_mapped", 20, 20),
          (7, 1200, 80, "mapped", 20, 20), (8, 1400, 90, "mapped", 120, 50), (9, 1600, 60, "mapped", 41, 20),
          (10, 1800, 10, "mapped", 37.67, 20)]
    fix = pd.DataFrame([{"recording id": "r", "fixation id": i, "start timestamp [ns]": WS + s * MS, "end timestamp [ns]": WS + (s + d) * MS,
                         "duration [ms]": float(d), "mapping status": st, "fixation x [px]": x, "fixation y [px]": y} for i, s, d, st, x, y in fx])
    pts = [(30, 20, 10), (41, 20, 10), (42, 20, 10)] + [(10, 10, None)] * 4 + [(35, 35, None)] * 2 + [(50, 50, None)] * 3 + \
          [(120, 50, None)] * 2 + [(np.nan, np.nan, None)] * 5 + [(np.nan, np.nan, None)] * 2
    status = ["mapped"] * 14 + ["not_localized"] * 5 + ["outside_window"] * 2
    gaze = pd.DataFrame({
        "timestamp [ns]": WS + (1800 + 5 * np.arange(len(pts))) * MS, "mapping status": status,
        "gaze position in reference image x [px]": [p[0] for p in pts], "gaze position in reference image y [px]": [p[1] for p in pts],
        "gaze detected in reference image": pd.array([(not np.isnan(p[0]) and p[0] < 100) if s == "mapped" else None
                                                      for p, s in zip(pts, status)], dtype="boolean"),
        "fixation id": pd.array([p[2] for p in pts], dtype="Int64"),
    })
    return aois, gaze, fix


def test_metrics_on_handmade_data():
    aois, gaze, fix = _handmade()
    m, fa = aoi_tables(gaze, fix, aois, AOIConfig(), (WS, WS + 2000 * MS), "r")
    m = m.set_index("aoi")
    assert (m["window start [ns]"] == WS).all() and (m["window duration [ms]"] == 2000).all() and (m["exposure [ms]"] == 70).all()
    # A: fixations 1, 2, 7, 10 (6 is partially mapped = unknown; 9 lies 1 px outside); 1 began before the window -> TTFF 0
    a = m.loc["A"]
    assert (a["fixations"], a["total fixation duration [ms]"], a["time to first fixation [ms]"], a["first fixation duration [ms]"]) == (4, 340, 0, 100)
    assert (a["visits"], a["revisits"], a["aoi hit"], a["ttff censored"]) == (3, 2, True, False)  # runs (1,2) (7) (10): unknown 6 and 9 end visits
    # B: 2 (overlap: counted for A and B), 3, 5; the unknown fixation 4 ends the first visit
    b = m.loc["B"]
    assert (b["fixations"], b["total fixation duration [ms]"], b["time to first fixation [ms]"], b["first fixation duration [ms]"]) == (3, 420, 200, 150)
    assert (b["visits"], b["revisits"]) == (2, 1)
    c = m.loc["C"]
    assert (c["fixations"], c["visits"], c["revisits"], c["aoi hit"], c["ttff censored"]) == (0, 0, 0, False, True)
    assert np.isnan(c["time to first fixation [ms]"]) and np.isnan(c["first fixation duration [ms]"]) and c["total fixation duration [ms]"] == 0
    # gaze: 14 mapped samples (12 on the image); A has 1 + 4 + 2, B has 2 + 3
    assert (a["gaze samples"], a["gaze dwell [ms]"], b["gaze samples"], b["gaze dwell [ms]"], c["gaze samples"]) == (7, 35, 5, 25, 0)
    assert a["dwell share of reference"] == pytest.approx(7 / 12) and a["dwell share of exposure"] == pytest.approx(0.5)
    assert b["dwell share of exposure"] == pytest.approx(5 / 14)
    # fixation level: one row per fixation and AOI; unknown fixations are NA, never FALSE
    assert len(fa) == 30 and set(fa["aoi"]) == {"A", "B", "C"}
    fa_a = fa[fa["aoi"] == "A"].set_index("fixation id")
    assert fa_a["in aoi"].isna().tolist() == [i in (4, 6) for i in range(1, 11)]
    assert fa_a.loc[10, "aoi sample fraction"] == pytest.approx(1 / 3) and fa_a["aoi sample fraction"].drop(10).isna().all()


def test_metric_options_and_missing_fixations():
    aois, gaze, fix = _handmade()
    # samples rule: fixation 10 has only 1 of 3 samples in A (its mean is inside); fixations without samples use the position
    m = aoi_tables(gaze, fix, aois, AOIConfig(fixation_rule="samples"), (WS, WS + 2000 * MS))[0].set_index("aoi")
    assert m.loc["A", "fixations"] == 3 and m.loc["A", "visits"] == 2
    # margin 2 px: fixation 9 (1 px outside) and the samples at x = 41, 42 count for A
    m = aoi_tables(gaze, fix, aois, AOIConfig(margin_px=2), (WS, WS + 2000 * MS))[0].set_index("aoi")
    assert m.loc["A", "fixations"] == 5 and m.loc["A", "visits"] == 3 and m.loc["A", "gaze samples"] == 9  # runs (1,2) (7) (9,10)
    # no fixation data: fixation metrics NA, gaze metrics computed
    m, fa = aoi_tables(gaze, None, aois, None, (WS, WS + 2000 * MS))
    assert fa is None and m["aoi hit"].isna().all() and m["fixations"].isna().all() and m["gaze samples"].tolist() == [7, 5, 0]
    # nothing mapped: shares are undefined, not 0
    none = gaze.assign(**{"mapping status": "not_localized"})
    m = aoi_tables(none, fix.assign(**{"mapping status": "not_localized"}), aois, None, (WS, WS + 2000 * MS))[0]
    assert (m["exposure [ms]"] == 0).all() and m["dwell share of exposure"].isna().all() and (m["fixations"] == 0).all()
    assert m["ttff censored"].all()
    with pytest.raises(ValueError):
        AOIConfig(fixation_rule="centre")
    assert MapperConfig.from_dict({"aoi": {"margin_px": 3}}).aoi.margin_px == 3


# ------------------------------------------------------------- acceptance (e2e)
AOIS = grid_aois(1200, 1600, 2, 2) + [
    rectangle("centre", 300, 500, 900, 1200, "#cc79a7"),  # not y = 400: a fixation on the occluder lies 1 px from it
    {"name": "triangle", "shape": "polygon", "color": "#d55e00", "points": [[100, 1500], [600, 900], [1100, 1500]]},
    rectangle("corner", 1150, 10, 1190, 50, "#000000"),  # (almost) never looked at: censored
    rectangle("lower left", -650, 1450, 150, 1900, "#0072b2"),  # reaches off the image (gaze on the wall)
]


@pytest.fixture(scope="module")
def aoi_run(e2e_recording, e2e_run, tmp_path_factory):
    d = tmp_path_factory.mktemp("aoi")
    ref = d / "poster.png"  # a copy: an AOI file next to the shared test reference would change other tests' runs
    shutil.copy(e2e_recording.reference_path, ref)
    save_aois(aoi_path(ref), AOIS, 1200, 1600, "", ref.name)
    return run(e2e_recording.cloud_dir, ref, d / "out", validation_video=False, cache_dir=e2e_run.out_dir / ".cache")  # AOI file found automatically


def _signed_dist(points, x, y):
    poly = np.array(points, np.float32)
    return np.array([cv2.pointPolygonTest(poly, (float(a), float(b)), True) for a, b in zip(x, y)])


def test_aoi_metrics_match_ground_truth(aoi_run, e2e_recording):
    """Acceptance: metrics computed from true positions/timings match within one gaze sample interval.

    True values use the ground truth (exact reference positions, fixation start/duration) and OpenCV's
    point-in-polygon test (independent of neon_rim.aoi). The set of observed data is that of the run:
    mapped samples and mapped fixations (the rest is unknown by design). A sample/fixation can only be
    assigned differently if its mapping error exceeds its distance to the AOI outline ("ambiguous").
    """
    m = pd.read_csv(aoi_run.out_dir / "aoi_metrics.csv").set_index("aoi")
    assert list(m.index) == [a["name"] for a in AOIS]
    gt, g = e2e_recording.ground_truth, aoi_run.gaze
    dt = float(np.median(np.diff(gt["timestamp [ns]"]))) / 1e6
    ws = int(min(gt["timestamp [ns]"].iloc[0], e2e_recording.frame_truth["timestamp [ns]"].iloc[0]))
    mapped = (g["mapping status"] == "mapped").to_numpy()
    tx, ty = gt["gt reference x [px]"].to_numpy()[mapped], gt["gt reference y [px]"].to_numpy()[mapped]
    err = np.hypot(g["gaze position in reference image x [px]"].to_numpy()[mapped] - tx, g["gaze position in reference image y [px]"].to_numpy()[mapped] - ty)
    assert np.allclose(m["exposure [ms]"], mapped.sum() * dt) and (m["window start [ns]"] == ws).all()

    f = aoi_run.fixations.sort_values("start timestamp [ns]")
    gtf = e2e_recording.fixations.set_index("fixation id").loc[f["fixation id"]]
    fm = (f["mapping status"] == "mapped").to_numpy()
    ferr = np.hypot(f["fixation x [px]"].to_numpy() - gtf["gt reference x [px]"].to_numpy(), f["fixation y [px]"].to_numpy() - gtf["gt reference y [px]"].to_numpy())
    report = {}
    for a in AOIS:
        r = m.loc[a["name"]]
        # gaze samples
        d = _signed_dist(a["points"], tx, ty)
        ambiguous = int((np.abs(d) <= err).sum())
        assert ambiguous <= 3, a["name"]
        assert abs(r["gaze samples"] - (d >= 0).sum()) <= ambiguous
        assert abs(r["gaze dwell [ms]"] - (d >= 0).sum() * dt) <= dt * max(1, ambiguous)
        # fixations: none is ambiguous, so the assignment must equal the truth exactly
        df = _signed_dist(a["points"], gtf["gt reference x [px]"], gtf["gt reference y [px]"])
        assert not (fm & (np.abs(df) <= ferr)).any(), a["name"]
        hit = fm & (df >= 0)
        starts, durs = gtf["start timestamp [ns]"].to_numpy(), gtf["duration [ms]"].to_numpy()
        visits, prev = 0, False
        for h in hit:  # any other fixation (other AOI, off the image, unknown) ends a visit
            visits += int(h and not prev)
            prev = h
        assert r["fixations"] == hit.sum() and r["total fixation duration [ms]"] == pytest.approx(durs[hit].sum(), abs=1e-6)
        assert (r["visits"], r["revisits"]) == (visits, max(0, visits - 1))
        if hit.any():
            first = np.flatnonzero(hit)[0]
            assert abs(r["time to first fixation [ms]"] - max(0, starts[first] - ws) / 1e6) <= dt
            assert r["first fixation duration [ms]"] == pytest.approx(durs[first]) and not r["ttff censored"] and r["aoi hit"]
        else:
            assert np.isnan(r["time to first fixation [ms]"]) and r["ttff censored"] and not r["aoi hit"]
        report[a["name"]] = (int(hit.sum()), visits, int((d >= 0).sum()), ambiguous)
    # the test data exercise every case: fixated and censored AOIs, revisits, gaze off the image in an AOI
    assert report["corner"][0] == 0 and any(v[1] >= 2 for v in report.values()) and report["lower left"][2] > 0
    print("AOI: (fixations, visits, gaze samples, ambiguous samples)", report)


def test_aoi_outputs(aoi_run, e2e_run):
    out = aoi_run.out_dir
    s = json.loads((out / "summary.json").read_text())
    assert s["aois"]["count"] == len(AOIS) and s["aois"]["source"].endswith("poster.aois.json") and s["config"]["aoi"]["fixation_rule"] == "position"
    assert s["outputs"]["files"]["aoi_metrics.csv"] == len(AOIS) and s["outputs"]["files"]["aoi_fixations.csv"] == len(AOIS) * len(aoi_run.fixations)
    assert [a["name"] for a in load_aois(out / "aois.json", 1200, 1600)[0]] == [a["name"] for a in AOIS]  # used AOIs kept with the results
    documented = data_dictionary()
    for name in ("aoi_metrics.csv", "aoi_fixations.csv"):
        text = (out / name).read_text()
        assert set(text.splitlines()[0].split(",")) == set(documented.loc[documented["file"] == name, "column"]), name
        assert ",nan," not in text and ",True," not in text and ",<NA>," not in text
    fa = pd.read_csv(out / "aoi_fixations.csv")
    assert fa["in aoi"].isna().sum() == len(AOIS) * (aoi_run.fixations["mapping status"] != "mapped").sum()
    # figures carry the AOI outlines (Okabe-Ito orange of r1c1), the run without AOIs does not
    orange = np.array([0x00, 0x9F, 0xE6])
    for fig in ("scanpath.png", "heatmap_fixation_duration.png"):
        with_aoi, without = cv2.imread(str(out / fig)), cv2.imread(str(e2e_run.out_dir / fig))
        assert (np.abs(with_aoi.astype(int) - orange).sum(axis=2) < 30).sum() > 500, fig
        assert (np.abs(without.astype(int) - orange).sum(axis=2) < 30).sum() < 50, fig
    assert e2e_run.summary["aois"] is None and not (e2e_run.out_dir / "aoi_metrics.csv").exists()


def test_report_shows_aois(aoi_run, tmp_path):
    from test_report import CHROME, chrome, embedded_data, page_numbers

    d = embedded_data((aoi_run.out_dir / "report.html").read_text(encoding="utf-8"))
    assert [a["name"] for a in d["aois"]] == [a["name"] for a in AOIS] and "aoi_metrics.csv" in d["files"]
    if CHROME is None:
        pytest.skip("Google Chrome / Chromium not installed")
    page = page_numbers(chrome(tmp_path, (aoi_run.out_dir / "report.html").as_uri(), "--dump-dom"))
    m = pd.read_csv(aoi_run.out_dir / "aoi_metrics.csv")
    for k, r in m.iterrows():
        for key, col in (("fixations", "fixations"), ("ttff-ms", "time to first fixation [ms]"), ("fix-ms", "total fixation duration [ms]"),
                         ("dwell-ms", "gaze dwell [ms]"), ("share", "dwell share of exposure")):
            got, want = page[f"aoi-{k}-{key}"], float(r[col])
            assert (np.isnan(got) and np.isnan(want)) or got == pytest.approx(want, rel=1e-5), (k, key)  # CSV: 6 significant digits


def test_cli_aoi_grid_and_bad_aoi_file(e2e_recording, e2e_run, tmp_path):
    from neon_rim.cli import main

    out = tmp_path / "grid"
    common = [str(e2e_recording.cloud_dir), str(e2e_recording.reference_path), "--no-video", "-q"]
    shutil.copytree(e2e_run.out_dir / ".cache", out / ".cache")  # reuse the localization
    assert main(["map", *common, "-o", str(out), "--aoi-grid", "3x3", "--aoi-margin-px", "4", "--aoi-rule", "samples"]) == 0
    m = pd.read_csv(out / "aoi_metrics.csv")
    s = json.loads((out / "summary.json").read_text())
    assert len(m) == 9 and m["aoi"].iloc[0] == "r1c1" and s["config"]["aoi"] == {"fixation_rule": "samples", "min_sample_fraction": 0.5, "margin_px": 4.0}
    assert main(["map", *common, "-o", str(out)]) == 0  # same folder, no AOIs: no stale AOI results are left behind
    assert not any((out / n).exists() for n in ("aoi_metrics.csv", "aoi_fixations.csv", "aois.json"))
    bad = tmp_path / "bad.aois.json"
    save_aois(bad, AOIS, 600, 800)
    assert main(["map", *common, "-o", str(tmp_path / "bad"), "--aois", str(bad)]) == 2  # made for another image size
    with pytest.raises(SystemExit):
        main(["map", *common, "-o", str(tmp_path / "x"), "--aois", str(bad), "--aoi-grid", "2x2"])


def test_r_snippet_reads_metrics_and_fits_model(aoi_run, tmp_path):
    """The R code in docs/output_format.md runs on real output (two copies as two recordings) and fits its models."""
    rscript = shutil.which("Rscript")
    if rscript is None:
        pytest.skip("R not installed")
    doc = (ROOT / "docs" / "output_format.md").read_text()
    code = next(b for b in re.findall(r"```r\n(.*?)```", doc, re.S) if "aoi_metrics.csv" in b)
    m = pd.read_csv(aoi_run.out_dir / "aoi_metrics.csv", dtype={"window start [ns]": str})
    for k in (1, 2):
        (tmp_path / "exports" / f"rec{k}").mkdir(parents=True)
        shutil.copy(aoi_run.out_dir / "aoi_metrics.csv", tmp_path / "exports" / f"rec{k}" / "aoi_metrics.csv")
    text = (tmp_path / "exports" / "rec2" / "aoi_metrics.csv").read_text().replace(m["recording id"].iloc[0], "second-recording")
    (tmp_path / "exports" / "rec2" / "aoi_metrics.csv").write_text(text)
    r = subprocess.run([rscript, "-e", code], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "coef" in r.stdout and "Random effects" in r.stdout, r.stdout[-3000:]
