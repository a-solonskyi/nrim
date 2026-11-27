"""Batch processing of a whole study (development plan item 2, ``neon-rim batch``).

Acceptance: a synthetic study of 6 recordings x 2 conditions with a known effect (condition 'left': every
fixation on the poster lands in its left part, 'right': in its right part), 3 participants each recorded in
both conditions, native and Pupil Cloud formats in nested folders, plus a corrupt recording (video missing)
and a participants.csv row without recording. The first run is interrupted in the middle of the 3rd
recording's localization; the second run (command line) must skip the finished recordings, continue the
interrupted one from its cache, report the corrupt and the missing recording and complete the rest.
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
from conftest import tree_digest

from neon_rim.aoi import aoi_path, grid_aois, save_aois
from neon_rim.cli import main
from neon_rim.config import HeatmapConfig, MapperConfig
from neon_rim.mapping import NOT_PROCESSED
from neon_rim.schema import data_dictionary
from neon_rim.study import QualityRules, _recording_density, find_recordings, load_participants, pool_maps, run_study
from neon_rim.synthetic import Scenario, generate_recording, make_reference_image
from neon_rim.viz import compute_density

LEFT, RIGHT = (0.04, 0.04, 0.40, 0.96), (0.60, 0.04, 0.96, 0.96)  # target regions [fractions]; 0.40..0.60: 240 px = 6 sigma gap
DESIGN = [  # folder, participant, condition, format, seed
    ("site_a/P1_left", "P1", "left", "native", 11), ("site_a/P1_right", "P1", "right", "cloud", 12),
    ("site_a/P2_left", "P2", "left", "cloud", 13), ("site_b/P2_right", "P2", "right", "native", 14),
    ("site_b/P3_left", "P3", "left", "native", 15), ("site_b/P3_right", "P3", "right", "cloud", 16),
]
BROKEN, MISSING = "synthetic-broken-0009", "synthetic-missing-0099"
W, H = 1200, 1600  # poster size


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("study")
    poster = make_reference_image(5, W, H)
    refs = root / "references"
    refs.mkdir()
    cv2.imwrite(str(refs / "poster.png"), poster)
    halves = grid_aois(W, H, 1, 2)
    halves[0]["name"], halves[1]["name"] = "left", "right"
    save_aois(aoi_path(refs / "poster.png"), halves, W, H, "", "poster.png")
    cv2.imwrite(str(refs / "absent.png"), make_reference_image(901, 800, 1000))  # never in view
    rows = []
    for folder, pid, cond, fmt, seed in DESIGN:
        sc = Scenario(name=f"{pid}{cond}", seed=seed, duration_s=2.0, frame_size=(800, 600), target_region=LEFT if cond == "left" else RIGHT)
        rec = generate_recording(root / "gen" / folder, sc, formats=(fmt,), reference=poster)
        (root / "study" / folder).parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(rec.native_dir or rec.cloud_dir, root / "study" / folder)
        rows.append({"recording id": f"synthetic-{sc.name}-{seed:04d}", "participant": pid, "condition": cond, "age": 20 + seed})
    broken = root / "study" / "site_b" / "P9_broken"  # a Cloud recording whose scene video is missing
    shutil.copytree(root / "study" / "site_a" / "P1_right", broken)
    next(broken.glob("*.mp4")).unlink()
    info = json.loads((broken / "info.json").read_text())
    (broken / "info.json").write_text(json.dumps(info | {"recording_id": BROKEN}))
    (root / "study" / "notes").mkdir()  # not a recording: ignored
    (root / "study" / "notes" / "readme.txt").write_text("x")
    rows += [{"recording id": BROKEN, "participant": "P4", "condition": "left", "age": 40},
             {"recording id": MISSING, "participant": "P5", "condition": "right", "age": 41}]
    pd.DataFrame(rows).to_csv(root / "participants.csv", index=False)
    return {"root": root, "study": root / "study", "refs": refs, "participants": root / "participants.csv", "design": rows[:6]}


@pytest.fixture(scope="module")
def study_run(study):
    out = study["root"] / "out"
    before = tree_digest(study["study"])
    state = {"k": 0}

    def echo(msg):
        if msg.endswith(": processing"):
            state["k"] = int(msg[1:msg.index("/")])

    def progress(stage, frac):
        if state["k"] == 3 and stage == "localizing reference image" and frac >= 0.5:
            raise KeyboardInterrupt  # as Ctrl+C in the middle of the 3rd recording's localization

    with pytest.raises(KeyboardInterrupt):
        run_study(study["study"], study["refs"], out, study["participants"], validation_video=False, progress=progress, echo=echo)
    third = out / "recordings" / "site_a__P2_left"
    first = {
        "done": {p.parent.name: p.read_bytes() for p in (out / "recordings").glob("*/done.json")},
        "partial": [int((pd.read_csv(third / r / ".cache" / "localization.csv")["localization status"] != NOT_PROCESSED).sum())
                    for r in ("absent", "poster")],
        "frames": len(pd.read_csv(third / "poster" / ".cache" / "localization.csv")),
    }
    code = main(["batch", str(study["study"]), str(study["refs"]), "-o", str(out), "--participants", str(study["participants"]),
                 "--no-video", "-q"])
    assert tree_digest(study["study"]) == before  # recordings never modified
    return {"out": out, "first": first, "code": code, "meta": json.loads((out / "study_summary.json").read_text()),
            "dq": pd.read_csv(out / "data_quality.csv", dtype={"recording id": str})}


# ------------------------------------------------------------------ acceptance
def test_interrupted_run_resumes(study_run):
    first, meta = study_run["first"], study_run["meta"]
    assert sorted(first["done"]) == ["site_a__P1_left", "site_a__P1_right"]  # finished before the interruption
    assert all(0 < n < first["frames"] for n in first["partial"])  # the interrupted localization kept its work
    status = {r["recording folder"]: r for r in meta["recordings"]}
    assert [status[f]["status"] for f, *_ in DESIGN] == ["skipped", "skipped"] + ["processed"] * 4
    loc = status["site_a/P2_left"]["localization"]
    assert loc["frame results from cache"] == sum(first["partial"]) and loc["frame results new"] == 2 * first["frames"] - sum(first["partial"])
    for name, data in first["done"].items():  # finished work untouched
        assert (study_run["out"] / "recordings" / name / "done.json").read_bytes() == data
    log = (study_run["out"] / "recordings" / "site_a__P2_left" / "log.txt").read_text()
    assert "INTERRUPTED" in log and log.count("=== neon-rim") == 2 and "done in" in log


def test_corrupt_and_missing_recordings_reported(study_run):
    dq, meta = study_run["dq"], study_run["meta"]
    assert study_run["code"] == 1  # some recording failed
    assert meta["counts"] == {"processed": 4, "skipped": 2, "failed": 1, "missing": 1, "excluded rows (of ok)": 0}
    bad = dq.set_index("recording id").loc[BROKEN]
    assert bad["status"] == "failed" and "video" in bad["error"] and bad["excluded"] and bad["participant"] == "P4"
    miss = dq.set_index("recording id").loc[MISSING]
    assert miss["status"] == "missing" and miss["participant"] == "P5" and miss["exclusion reasons"] == "recording not found"
    ok = dq[dq["status"] == "ok"]
    assert len(ok) == 12 and set(ok["reference"]) == {"poster", "absent"} and not ok["excluded"].any()  # 6 recordings x 2 references
    assert "notes" not in set(dq["recording folder"])
    assert any("P9_broken" in w and "failed" in w for w in meta["warnings"]) and any(MISSING in w for w in meta["warnings"])
    assert "FAILED" in (study_run["out"] / "recordings" / "site_b__P9_broken" / "log.txt").read_text()
    # data quality numbers are those of the runs
    for r in ok.to_dict("records"):
        s = json.loads((study_run["out"] / "recordings" / r["recording folder"].replace("/", "__") / r["reference"] / "summary.json").read_text())
        assert r["mapping coverage [%]"] == pytest.approx(100 * s["gaze"]["mapping_coverage"], rel=1e-5)
        assert r["localization coverage [%]"] == pytest.approx(100 * s["localization"]["localization_coverage"], rel=1e-5)
        assert r["worn [%]"] == 100 and r["calibration status"] == "present"
        assert (r["localization coverage [%]"] > 95) == (r["reference"] == "poster")


def test_combined_tables(study_run, study):
    out, dq = study_run["out"], study_run["dq"]
    g = pd.read_csv(out / "gaze_mapped.csv", dtype={"recording id": str, "participant": str})
    design = pd.DataFrame(study["design"]).set_index("recording id")
    total = 0
    for r in dq[dq["status"] == "ok"].to_dict("records"):
        run_dir = out / "recordings" / r["recording folder"].replace("/", "__") / r["reference"]
        own = pd.read_csv(run_dir / "gaze_mapped.csv", dtype=str, keep_default_na=False)
        part = g[(g["recording folder"] == r["recording folder"]) & (g["reference"] == r["reference"])]
        total += len(own)
        assert len(part) == len(own) and (part["recording id"] == r["recording id"]).all()
        assert (part["participant"] == design.loc[r["recording id"], "participant"]).all()
        assert (part["condition"] == design.loc[r["recording id"], "condition"]).all() and (part["age"] == design.loc[r["recording id"], "age"]).all()
        assert (part["timestamp [ns]"].to_numpy() == own["timestamp [ns]"].astype("int64").to_numpy()).all()
    assert len(g) == total == study_run["meta"]["files"]["gaze_mapped.csv"]
    # columns: documented study columns + participants.csv columns; R conventions as the single runs
    documented = set(data_dictionary()["column"]) | {"participant", "condition", "age"}
    for name in ("gaze_mapped.csv", "fixations_mapped.csv", "aoi_metrics.csv", "data_quality.csv"):
        text = (out / name).read_text()
        header = text.splitlines()[0].split(",")
        assert set(header) <= documented, (name, set(header) - documented)
        assert ",nan," not in text and ",True," not in text and ",<NA>," not in text
    assert (out / "data_dictionary.csv").is_file()
    assert pd.read_csv(out / "gaze_mapped.csv", nrows=0).columns[:5].tolist() == ["reference", "recording folder", "participant", "condition", "age"]


def test_known_condition_effect(study_run, study):
    """AOI metrics and pooled maps show the effect built into the recordings."""
    out = study_run["out"]
    a = pd.read_csv(out / "aoi_metrics.csv")
    a = a[a["reference"] == "poster"]
    assert len(a) == 12  # 6 recordings x 2 AOIs; the absent image has no AOI file
    hit =a.pivot_table(index="condition", columns="aoi", values="aoi hit", aggfunc="mean")
    assert hit.loc["left", "left"] == 1 and hit.loc["left", "right"] == 0 and hit.loc["right", "right"] == 1 and hit.loc["right", "left"] == 0
    for cond in ("left", "right"):
        d = np.load(out / "heatmaps" / "poster" / f"heatmap_fixation_duration_condition_{cond}_density.npy").astype(float)
        half = d.shape[1] // 2
        share = (d[:, :half] if cond == "left" else d[:, half:]).sum() / d.sum()
        assert share > 0.99, (cond, share)
    hm = study_run["meta"]["heatmaps"]
    assert hm["poster"]["all"]["participants"] == 3 and hm["poster"]["all"]["recordings"] == 6
    assert hm["poster"]["condition_left"]["recordings"] == 3 and hm["absent"]["all"]["recordings"] == 0  # nothing on the absent image
    assert not (out / "heatmaps" / "absent").exists()


def _densities(out, cfg_sigma=0.025 * 1600):
    """Per-recording fixation-duration densities from the combined fixations_mapped.csv (independent of the study code)."""
    f = pd.read_csv(out / "fixations_mapped.csv", dtype={"participant": str})
    f = f[(f["reference"] == "poster") & (f["mapping status"] == "mapped") & f["fixation detected in reference image"].fillna(False).astype(bool)]
    res = {}
    for folder, grp in f.groupby("recording folder"):
        d, _ = compute_density(grp["fixation x [px]"], grp["fixation y [px]"], grp["duration [ms]"], W, H, cfg_sigma)
        res[folder] = (grp["participant"].iloc[0], grp["condition"].iloc[0], d.astype(float), grp["duration [ms]"].sum())
    return res


def test_pooled_maps_verified_numerically(study_run):
    out = study_run["out"]
    per = _densities(out)
    assert len(per) == 6
    for folder, (*_, d, _w) in per.items():  # the run's own heatmap density (float32) is the same map
        own = np.load(out / "recordings" / folder.replace("/", "__") / "poster" / "heatmap_fixation_duration_density.npy")
        assert np.allclose(own, d, rtol=1e-5, atol=1e-9 * d.max())
    run_dir = out / "recordings" / "site_a__P1_left" / "poster"  # gaze weighting (--config): same map as the run's gaze heatmap
    d, w, *_ = _recording_density(run_dir, cv2.imread(str(run_dir / "reference_image.png")), MapperConfig(heatmap=HeatmapConfig(weighting="gaze")))
    own = np.load(run_dir / "heatmap_gaze_density.npy")
    assert w > 0 and np.allclose(own, d, rtol=1e-5, atol=1e-9 * d.max())
    # equal weight per participant: mean over participants of (their summed map / their total duration)
    by_p = {}
    for p, _c, d, w in per.values():
        acc = by_p.setdefault(p, [0, 0.0])
        acc[0] = acc[0] + d
        acc[1] += w
    expect = sum(m / w for m, w in by_p.values()) / len(by_p)
    got = np.load(out / "heatmaps" / "poster" / "heatmap_fixation_duration_all_density.npy")
    assert np.allclose(got, expect, rtol=1e-5, atol=1e-6 * expect.max())
    # its integral: 1 per participant, averaged = 1 (minus the Gaussian tails beyond the image border)
    scale = got.shape[1] / W  # working px per reference px
    assert 0.97 < got.sum() / scale**2 <= 1.0
    for cond in ("left", "right"):
        sub = {p: [0, 0.0] for p, c, *_ in per.values() if c == cond}
        for p, c, d, w in per.values():
            if c == cond:
                sub[p][0] = sub[p][0] + d
                sub[p][1] += w
        e = sum(m / w for m, w in sub.values()) / len(sub)
        assert np.allclose(np.load(out / "heatmaps" / "poster" / f"heatmap_fixation_duration_condition_{cond}_density.npy"), e,
                           rtol=1e-5, atol=1e-6 * e.max())


def test_rerun_with_rules_and_observation_pooling(study_run, tmp_path):
    """Rules and pooling apply without processing again; flagged rows stay in the CSVs and leave the maps."""
    out = tmp_path / "out"
    shutil.copytree(study_run["out"], out)
    stale = out / "heatmaps" / "poster" / "heatmap_fixation_duration_condition_old.png"  # e.g. a condition renamed since
    stale.write_bytes(b"x")
    study = Path(study_run["meta"]["study"])
    code = main(["batch", str(study), str(study.parent / "references"), "-o", str(out), "--participants", str(study.parent / "participants.csv"),
                 "--no-video", "-q", "--pooling", "observation", "--min-localization", "50", "--min-worn", "90"])
    meta = json.loads((out / "study_summary.json").read_text())
    assert code == 1 and meta["counts"]["skipped"] == 6 and meta["counts"]["processed"] == 0 and meta["pooling"] == "observation"
    dq = pd.read_csv(out / "data_quality.csv")
    ok = dq[dq["status"] == "ok"]
    assert (ok["excluded"] == (ok["reference"] == "absent")).all()
    assert ok.loc[ok["excluded"], "exclusion reasons"].str.startswith("localization coverage 0.0 % < 50 %").all()
    g = pd.read_csv(out / "gaze_mapped.csv", usecols=["reference", "excluded"])
    assert (g["excluded"] == (g["reference"] == "absent")).all() and (g["reference"] == "absent").any()  # kept, flagged
    per = _densities(out)
    got = np.load(out / "heatmaps" / "poster" / "heatmap_fixation_duration_all_density.npy")
    expect = sum(d for *_, d, _w in per.values())  # per observation: plain sum = density of all fixations together
    assert np.allclose(got, expect, rtol=1e-5, atol=1e-6 * expect.max())
    f = pd.read_csv(out / "fixations_mapped.csv")
    f = f[(f["reference"] == "poster") & (f["mapping status"] == "mapped") & f["fixation detected in reference image"].fillna(False).astype(bool)]
    pooled, _ = compute_density(f["fixation x [px]"], f["fixation y [px]"], f["duration [ms]"], W, H, 40.0)
    assert np.allclose(got, pooled, rtol=1e-5, atol=1e-6 * pooled.max())
    assert meta["heatmaps"]["absent"]["all"]["recordings"] == 0 and not stale.exists()


def test_study_report(study_run):
    text = (study_run["out"] / "report.html").read_text()
    for s in ("Study report", "P9_broken", MISSING, "Data quality", "Pooled heatmaps", "condition_left", "equal weight per participant",
              "recordings/site_a__P1_left/poster/report.html", "AOIs (included recordings)"):
        assert s in text, s
    assert text.count("<img") == 3 and "http" not in text  # all + 2 conditions for the poster; nothing external


def test_level_and_changed_settings(study, tmp_path):
    s = tmp_path / "one"
    shutil.copytree(study["study"] / "site_a" / "P1_right", s / "rec")
    out = tmp_path / "out"
    args = ["batch", str(s), str(study["refs"] / "poster.png"), "-o", str(out), "--no-video", "-q"]
    assert main(args + ["--level", "1"]) == 0
    run = json.loads((out / "recordings" / "rec" / "poster" / "summary.json").read_text())
    assert run["frame_step"] == 6 and run["config"]["localizer"]["scene_scale"] == 0.5 and run["aois"]["count"] == 2
    assert main(args + ["--level", "1"]) == 0 and json.loads((out / "study_summary.json").read_text())["counts"]["skipped"] == 1
    assert main(args + ["--level", "2"]) == 0 and json.loads((out / "study_summary.json").read_text())["counts"]["processed"] == 1
    run = json.loads((out / "recordings" / "rec" / "poster" / "summary.json").read_text())
    assert run["frame_step"] == 3 and run["config"]["localizer"]["scene_scale"] == 0.75
    assert main(args + ["--level", "1", "--start-event", "recording.begin", "--end-event", "recording.end"]) == 0  # window from events
    run = json.loads((out / "recordings" / "rec" / "poster" / "summary.json").read_text())
    assert run["analysis_window_ns"][0] == json.loads((s / "rec" / "info.json").read_text())["start_time"]
    assert main(args + ["--level", "1", "--end-event", "no.such.event"]) == 1  # this recording lacks the event: failed, with the reason
    assert "no.such.event" in pd.read_csv(out / "data_quality.csv").loc[0, "error"]
    assert main(["batch", str(s), str(study["refs"]), "-o", str(s)]) == 2  # output = study folder: refused
    assert main(["batch", str(s), str(study["refs"]), "-o", str(s / "rec" / "out")]) == 2 and not (s / "rec" / "out").exists()  # inside a recording


def test_r_snippet_reads_study_metrics(study_run):
    """The R code of docs/output_format.md (section Study) runs on the combined aoi_metrics.csv."""
    rscript = shutil.which("Rscript")
    if rscript is None:
        pytest.skip("R not installed")
    doc = (Path(__file__).resolve().parents[1] / "docs" / "output_format.md").read_text()
    code = next(b for b in re.findall(r"```r\n(.*?)```", doc, re.S) if "OUT/aoi_metrics.csv" in b)
    code = code.replace("OUT/", str(study_run["out"]) + "/") + "\nprint(as.data.frame(a |> group_by(aoi, condition) |> summarise(fixated = mean(`aoi hit`))))"
    r = subprocess.run([rscript, "-e", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    rows = re.findall(r"^\d+\s+(left|right)\s+(left|right)\s+([01])\s*$", r.stdout, re.M)
    assert sorted(rows) == [("left", "left", "1"), ("left", "right", "0"), ("right", "left", "0"), ("right", "right", "1")], r.stdout


# ------------------------------------------------------------------ building blocks
def test_pool_maps_handmade():
    one = np.zeros((2, 2))
    a1, a2, b = one.copy(), one.copy(), one.copy()
    a1[0, 0], a2[1, 1], b[0, 1] = 100.0, 300.0, 10.0  # participant A: 2 recordings (400 ms), B: 1 recording (10 ms)
    items = [("A", a1, 100.0), ("A", a2, 300.0), ("B", b, 10.0), ("C", one, 0.0)]
    d, info = pool_maps(items, "participant")
    assert np.allclose(d, [[0.125, 0.5], [0, 0.375]])  # A and B weigh 0.5 each; within A by duration
    assert info["participants"] == 2 and info["recordings"] == 3 and info["without data"] == ["C"]
    d, info = pool_maps(items, "observation")
    assert np.allclose(d, [[100, 10], [0, 300]]) and info["total weight"] == 410
    assert pool_maps([("C", one, 0.0)], "participant")[0] is None
    with pytest.raises(ValueError):
        pool_maps(items, "recording")


def test_quality_rules():
    r = {"worn [%]": 70.0, "localization coverage [%]": float("nan"), "mapping coverage [%]": 55.0, "calibration status": "missing_used_typical"}
    assert QualityRules().reasons(r) == []
    assert QualityRules(80, 50, 50, True).reasons(r) == ["worn 70.0 % < 80 %", "localization coverage unknown",
                                                         "camera calibration missing_used_typical"]


def test_participants_csv_validation(tmp_path):
    p = tmp_path / "p.csv"
    p.write_text("recording id , participant,condition, group \n a1 ,P1,x, 007\n")
    df = load_participants(p)
    assert df.columns.tolist() == ["recording id", "participant", "condition", "group"] and df.iloc[0].tolist() == ["a1", "P1", "x", "007"]
    for text, msg in [("participant\nP1\n", "needs a column 'recording id'"), ("recording id\na\na\n", "unique"),
                      ("recording id,mapping status\na,1\n", "already used")]:
        p.write_text(text)
        with pytest.raises(ValueError, match=msg):
            load_participants(p)


def test_find_recordings(tmp_path):
    for d, f in [("a/r1", "gaze.csv"), ("a/r1/inner", "gaze.csv"), ("b/c/r2", "info.json"), ("b/.hidden/r3", "info.json"),
                 ("out/recordings/x", "validation.mp4"), ("empty", None)]:
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
        if f:
            (tmp_path / d / f).write_text("")
    assert [p.relative_to(tmp_path).as_posix() for p in find_recordings(tmp_path, skip=tmp_path / "out")] == ["a/r1", "b/c/r2"]
