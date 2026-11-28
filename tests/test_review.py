"""Review and correction (development plan 5): log, applying, queue, outputs, CLI and batch.

The plugin's Review mode (Qt) is tested in tests/test_plugin.py; everything it does goes through
neon_rim.review.ReviewSession, tested here.
"""

from __future__ import annotations

import json
import shutil

import cv2
import numpy as np
import pandas as pd
import pytest

from conftest import output_digest, tree_digest
from neon_rim.aoi import grid_aois
from neon_rim.cli import main
from neon_rim.config import MapperConfig
from neon_rim.localization import LOCALIZED, REJECTED, FrameLocalizer, ReferenceModel
from neon_rim.mapping import MAPPED, LocalizationTable
from neon_rim.pipeline import frame_range_for_window, map_recording, run
from neon_rim.recording import load_recording
from neon_rim.review import (REASONS, ReviewSession, append_event, apply_corrections, corrections_path, effective, load_log,
                             make_event, review_queue)
from neon_rim.schema import data_dictionary

GRID = grid_aois(1200, 1600, 2, 3)
VIOLET_BGR = (209, 79, 143)  # "#8f4fd1"
FIX_METRICS = ["aoi", "aoi hit", "time to first fixation [ms]", "ttff censored", "first fixation duration [ms]", "fixations",
               "total fixation duration [ms]", "visits", "revisits"]


def session(rec_dir, reference, table: LocalizationTable, path, window=None) -> ReviewSession:
    """A review exactly as the plugin builds it (pipeline.map_recording on the cached table)."""
    cfg = MapperConfig()
    rec = load_recording(rec_dir)
    ref = ReferenceModel.from_file(reference, cfg.localizer)
    fr = frame_range_for_window(rec.frame_timestamps_ns, window, int(cfg.mapping.max_frame_offset_ms * 1e6))
    t, _, used, gaze, fix_in, fix = map_recording(rec, FrameLocalizer(ref, rec.camera, cfg.localizer), table, cfg, window, fr)
    s = ReviewSession(rec, fix_in, t, used.mapping, window, fr, ref.sha256, path, gaze, fix, {"test": True})
    s.reviewer = "tester"
    return s


@pytest.fixture(scope="module")
def gap(e2e_recording, e2e_run, tmp_path_factory):
    """A fixation on the reference whose inner frames are marked as failed (as in a short occlusion): it is not mapped."""
    g, f = e2e_run.gaze, e2e_run.fixations
    mapped = (f["mapping status"] == MAPPED).to_numpy()
    ok = mapped & f["fixation detected in reference image"].fillna(False).astype(bool).to_numpy() & (f["duration [ms]"] >= 300).to_numpy()
    ok &= np.r_[False, mapped[:-1]] & np.r_[mapped[1:], False]  # both neighbours mapped (they must stay unchanged)
    fid = int(f.loc[ok, "fixation id"].iloc[0])
    frames = g.loc[g["fixation id"] == fid, "scene frame index"].dropna().astype(int)
    lo, hi = int(frames.min()), int(frames.max())
    assert hi - lo >= 3
    d = tmp_path_factory.mktemp("review_gap")
    t = LocalizationTable.load(e2e_run.out_dir / ".cache")
    assert (t.status[lo:hi + 1] == LOCALIZED).all()
    t.status[lo + 1:hi] = "too_few_inliers"
    t.H[lo + 1:hi] = np.nan
    t.save(d / "cache", e2e_run.summary["recording"]["recording_id"])
    gt = e2e_recording.ground_truth.loc[g["fixation id"].eq(fid).fillna(False).to_numpy(bool), ["gt reference x [px]", "gt reference y [px]"]].mean()
    auto = run(e2e_recording.cloud_dir, e2e_recording.reference_path, d / "auto", validation_video=False, cache_dir=d / "cache",
               aois=GRID, corrections=None)
    full = run(e2e_recording.cloud_dir, e2e_recording.reference_path, d / "full", validation_video=False,
               cache_dir=e2e_run.out_dir / ".cache", aois=GRID, corrections=None)
    return {"fid": fid, "lo": lo, "hi": hi, "dir": d, "gt": (float(gt.iloc[0]), float(gt.iloc[1])), "auto": auto, "full": full,
            "table": LocalizationTable.load(d / "cache")}


def run_with(e2e_recording, gap, log, out, video=False):
    return run(e2e_recording.cloud_dir, e2e_recording.reference_path, out, validation_video=video, cache_dir=gap["dir"] / "cache",
               aois=GRID, corrections=log)


# --------------------------------------------------------------------------- log
def test_log_effective_undo_and_validation(tmp_path):
    p = tmp_path / "x.corrections" / "rec.jsonl"
    kw = dict(recording_id="rec", reference_sha256="abc", reviewer="A. B.", timestamp_ns=5)
    a = make_event("place", "fixation", 3, original={"status": "not_localized"}, corrected={"x": 1.0, "y": 2.0}, **kw)
    b = make_event("place", "fixation", 3, original={"status": "not_localized"}, corrected={"x": 4.0, "y": 5.0}, **kw)
    c = make_event("reject", "frame", 7, original={"status": "localized"}, **kw)
    for e in (a, b, c):
        append_event(p, e)
    assert [e["id"] for e in load_log(p)] == [a["id"], b["id"], c["id"]]
    assert effective(load_log(p))[("fixation", 3)]["corrected"]["x"] == 4.0  # the latest action of an item is in effect
    append_event(p, make_event("undo", "fixation", 3, undoes=b["id"], **kw))
    eff = effective(load_log(p))
    assert eff[("fixation", 3)]["id"] == a["id"] and ("frame", 7) in eff  # undoing b brings a back
    with pytest.raises(ValueError, match="reviewer"):
        make_event("accept", "frame", 1, recording_id="rec", reference_sha256="abc", reviewer=" ", timestamp_ns=1)
    p.write_text(p.read_text() + '{"format": "neon-rim corrections 1", "id": "zz", "action": "place", "item": "fixation"}\n')
    with pytest.raises(ValueError, match="line 5"):  # never applies part of an unreadable log
        load_log(p)
    assert corrections_path(tmp_path / "cat.jpg", "a/b c").name == "a_b_c.jsonl"
    assert corrections_path(tmp_path / "cat.jpg", "id").parent == tmp_path / "cat.corrections"


# ---------------------------------------------------------------------- applying
def test_place_fixation_in_gap_gives_ground_truth_aoi_metrics(e2e_recording, gap, tmp_path):
    """A fixation in a gap placed at its true position: the fixation-based AOI metrics equal those of the fully localized
    recording; the placement is marked, its automatic values kept, its gaze samples never get the clicked point."""
    fid, (gx, gy) = gap["fid"], gap["gt"]
    log = tmp_path / "log.jsonl"
    s = session(e2e_recording.cloud_dir, e2e_recording.reference_path, gap["table"], log)
    item = next(it for it in s.queue if it["fixation id"] == fid)
    assert item["tier"] == 1 and "gap between localized frames" in item["why"]
    auto_row = s.row(fid, "automatic")
    assert auto_row["mapping status"] != MAPPED
    s.place(fid, gx, gy, REASONS["place"][0], "behind a hand")
    assert s.state(item) == "placed"
    r = run_with(e2e_recording, gap, log, tmp_path / "out")
    f = r.fixations.set_index("fixation id")
    row = f.loc[fid]
    assert row["mapping status"] == MAPPED and row["mapping method"] == "manual" and bool(row["corrected"])
    assert abs(row["fixation x [px]"] - round(gx, 2)) < 1e-9 and abs(row["fixation y [px]"] - round(gy, 2)) < 1e-9
    assert row["automatic mapping status"] == auto_row["mapping status"] and row["mapped gaze samples"] == 0
    assert not f.drop(index=fid)["corrected"].any()  # nothing else changed
    a = gap["auto"].gaze  # its samples never get the clicked point; those mapped automatically become rejected_in_review
    mine = (a["fixation id"].eq(fid).fillna(False) & (a["mapping status"] == MAPPED)).to_numpy()
    assert (r.gaze["corrected"].to_numpy() == mine).all() and (r.gaze.loc[mine, "mapping status"] == REJECTED).all()
    assert r.gaze.loc[~mine].drop(columns="corrected").equals(a.loc[~mine])
    assert r.summary["corrections"]["gaze_samples_unmapped"] == mine.sum()
    m = pd.read_csv(tmp_path / "out" / "aoi_metrics.csv")
    full = pd.read_csv(gap["full"].out_dir / "aoi_metrics.csv")
    pd.testing.assert_frame_equal(m[FIX_METRICS], full[FIX_METRICS])  # = the fully localized recording (= ground truth)
    assert not pd.read_csv(gap["auto"].out_dir / "aoi_metrics.csv")[FIX_METRICS].equals(full[FIX_METRICS])
    assert m["corrected fixations"].sum() == 1
    af = pd.read_csv(tmp_path / "out" / "aoi_fixations.csv")
    assert af.loc[af["fixation id"] == fid, "corrected"].all() and af.loc[(af["fixation id"] == fid) & af["in aoi"].eq(True), "aoi"].size == 1
    c = r.summary["corrections"]
    assert c["fixations_placed"] == 1 and c["fixations_moved"] == 0 and c["in_effect"]["place"] == 1 and c["reviewers"] == ["tester"]
    log_csv = pd.read_csv(tmp_path / "out" / "corrections.csv")
    assert log_csv["action"].tolist() == ["place"] and log_csv["in effect"].tolist() == [True] and log_csv["note"][0] == "behind a hand"
    for name in ("gaze_mapped.csv", "fixations_mapped.csv", "frame_localizations.csv", "aoi_metrics.csv", "aoi_fixations.csv",
                 "corrections.csv"):  # every column documented
        header = set(pd.read_csv(tmp_path / "out" / name, nrows=0).columns) - {f"h{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3)}
        assert header <= set(data_dictionary(review=True)["column"]), name
    assert "corrections.csv" in set(pd.read_csv(tmp_path / "out" / "data_dictionary.csv")["file"])


def test_reject_frame_unmaps_exactly_its_samples(e2e_recording, e2e_run, gap, tmp_path):
    """Rejecting a correct frame: exactly the samples mapped through it become unmapped; its homography is kept."""
    log = tmp_path / "log.jsonl"
    table = LocalizationTable.load(e2e_run.out_dir / ".cache")
    s = session(e2e_recording.cloud_dir, e2e_recording.reference_path, table, log)
    k = 60
    assert s.table.status[k] == LOCALIZED and s.reject([k, k + 400], REASONS["reject"][0]) == 1  # 400+: no frame
    r = run(e2e_recording.cloud_dir, e2e_recording.reference_path, tmp_path / "out", validation_video=False,
            cache_dir=e2e_run.out_dir / ".cache", corrections=log)
    auto = run(e2e_recording.cloud_dir, e2e_recording.reference_path, tmp_path / "auto", validation_video=False,
               cache_dir=e2e_run.out_dir / ".cache", corrections=None)  # same cache (its CSV round trip can differ by 1 ulp)
    a, g = auto.gaze, r.gaze
    t = table.frame_timestamps_ns
    ts = a["timestamp [ns]"].to_numpy()
    near = (ts > t[k - 1]) & (ts < t[k + 1]) & (a["mapping status"] == MAPPED).to_numpy()
    assert near.sum() > 5
    assert (g["corrected"].to_numpy() == near).all()
    assert set(g.loc[near, "mapping status"]) <= {"not_localized", "bracket_not_localized"}
    assert g.loc[near, "gaze position in reference image x [px]"].isna().all()
    assert g.loc[~near].drop(columns="corrected").equals(a.loc[~near])
    assert (g.loc[g["scene frame index"] == k, "frame localization status"] == REJECTED).all()
    fl = pd.read_csv(tmp_path / "out" / "frame_localizations.csv")
    assert fl.loc[k, "localization status"] == REJECTED and fl.loc[k, "review"] == "rejected" and not fl.loc[k, "reference image localized"]
    assert np.allclose(fl.loc[k, [f"h{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3)]].to_numpy(float), table.H[k].ravel())
    assert fl["review"].notna().sum() == 1
    assert r.summary["corrections"]["frames_rejected"] == 1 and r.summary["corrections"]["gaze_samples_unmapped"] == near.sum()
    assert r.summary["localization"]["frames_localized"] == e2e_run.summary["localization"]["frames_localized"] - 1
    assert LocalizationTable.load(e2e_run.out_dir / ".cache").status[k] == LOCALIZED  # the cache keeps the automatic result
    # neon-rim frame shows the frame as exported: violet badge and dashed outline
    assert main(["frame", str(tmp_path / "out"), "--frames", str(k), "-o", str(tmp_path / "png")]) == 0
    img = cv2.imread(str(tmp_path / "png" / f"validation_frame_{k:06d}.png"))
    assert (np.abs(img.astype(int) - VIOLET_BGR).sum(axis=2) < 30).sum() > 100


def test_move_fixation_rejects_its_samples(e2e_recording, e2e_run, tmp_path):
    """Moving a mapped fixation: its own samples get 'rejected_in_review' (no automatic positions the reviewer called wrong
    remain in gaze dwell); the automatic position stays in the fixation row."""
    log = tmp_path / "log.jsonl"
    s = session(e2e_recording.cloud_dir, e2e_recording.reference_path, LocalizationTable.load(e2e_run.out_dir / ".cache"), log)
    f = s.fixations
    fid = int(f.loc[f["mapping status"] == MAPPED, "fixation id"].iloc[2])
    old = s.row(fid, "automatic")
    s.place(fid, 100.0, 200.0, "outline wrong")
    r = run(e2e_recording.cloud_dir, e2e_recording.reference_path, tmp_path / "out", validation_video=True,
            cache_dir=e2e_run.out_dir / ".cache", corrections=log)
    row = r.fixations.set_index("fixation id").loc[fid]
    assert (row["fixation x [px]"], row["fixation y [px]"]) == (100.0, 200.0) and row["automatic fixation x [px]"] == old["fixation x [px]"]
    assert np.isnan(row["dispersion x [px]"]) and row["mapped gaze samples"] == 0
    mine = (e2e_run.gaze["fixation id"] == fid) & (e2e_run.gaze["mapping status"] == MAPPED)
    assert (r.gaze.loc[mine, "mapping status"] == REJECTED).all() and r.gaze.loc[mine, "corrected"].all()
    assert r.gaze["corrected"].sum() == mine.sum() and r.summary["corrections"]["fixations_moved"] == 1
    assert r.summary["gaze"]["mapped"] == e2e_run.summary["gaze"]["mapped"] - mine.sum()
    val = r.summary["outputs"]["validation"]["validation_video"]
    assert val["frames"] > 0  # the video renders frames with the placed fixation (marker tested via neon-rim frame below)
    k = int(e2e_run.gaze.loc[mine, "scene frame index"].iloc[0])
    assert main(["frame", str(tmp_path / "out"), "--frames", str(k), "-o", str(tmp_path / "png")]) == 0
    img = cv2.imread(str(tmp_path / "png" / f"validation_frame_{k:06d}.png"))
    assert (np.abs(img[:, 728:].astype(int) - VIOLET_BGR).sum(axis=2) < 30).sum() > 30  # dashed ring on the reference panel


def test_undo_restores_automatic_outputs(e2e_recording, gap, tmp_path):
    """After undoing every correction the data files and figures are byte-identical to the automatic export; the audit
    trail (corrections.csv, summary.json 'corrections') stays."""
    log = tmp_path / "log.jsonl"
    s = session(e2e_recording.cloud_dir, e2e_recording.reference_path, gap["table"], log)
    s.place(gap["fid"], *gap["gt"])
    s.reject([gap["hi"]])
    s.accept(next(it for it in s.queue if it["kind"] == "fixation" and it["fixation id"] != gap["fid"]))
    corrected = run_with(e2e_recording, gap, log, tmp_path / "corrected", video=True)
    assert corrected.summary["corrections"]["in_effect"] == {"accept": 1, "reject": 1, "place": 1, "cannot_place": 0}
    assert s.undo_last() == 1 and s.revert_all() == 2 and s.revert_all() == 0
    assert not effective(load_log(log)) and len(load_log(log)) == 6
    undone = run_with(e2e_recording, gap, log, tmp_path / "undone", video=True)
    auto = run_with(e2e_recording, gap, None, tmp_path / "auto", video=True)
    roots = (e2e_recording.reference_path.parent, tmp_path / "undone", tmp_path / "auto", gap["dir"])
    d_undone, d_auto = output_digest(tmp_path / "undone", *roots), output_digest(tmp_path / "auto", *roots)
    assert d_undone.pop("corrections.csv") and d_undone.pop("summary.json") != d_auto.pop("summary.json")
    assert d_undone == d_auto  # every other file byte-identical, incl. report.html, figures and validation.mp4
    su, sa = json.loads((tmp_path / "undone" / "summary.json").read_text()), json.loads((tmp_path / "auto" / "summary.json").read_text())
    assert su.pop("corrections")["in_effect"] == {"accept": 0, "reject": 0, "place": 0, "cannot_place": 0}
    su["outputs"]["files"].pop("corrections.csv")
    for x in (su, sa):
        for k in ("created_utc", "timing_seconds"):
            x.pop(k)
        x["localization"]["cache"].pop("localization_seconds")
    assert json.dumps(su, sort_keys=True).replace(str(tmp_path / "undone"), "OUT") == \
        json.dumps(sa, sort_keys=True).replace(str(tmp_path / "auto"), "OUT")
    c = pd.read_csv(tmp_path / "undone" / "corrections.csv")
    assert c["action"].tolist() == ["place", "reject", "accept", "undo", "undo", "undo"]
    assert c["not applied because"].fillna("").tolist()[:3] == ["undone"] * 3 and c["in effect"].tolist()[3:] == [True] * 3


def test_stale_corrections_are_not_applied(e2e_recording, e2e_run, gap, tmp_path):
    """A correction made on another automatic result or another reference image is reported, not applied, and its item
    is back in the queue as 're-check'."""
    log = tmp_path / "log.jsonl"
    s = session(e2e_recording.cloud_dir, e2e_recording.reference_path, gap["table"], log)
    s.place(gap["fid"], *gap["gt"])
    # the same log on the fully localized recording: the fixation is mapped there, so its automatic result changed
    full = session(e2e_recording.cloud_dir, e2e_recording.reference_path, LocalizationTable.load(e2e_run.out_dir / ".cache"), log)
    item = next(it for it in full.queue if it["fixation id"] == gap["fid"])
    assert full.state(item) == "re-check" and full.queue[0] is item
    assert full.result.info["not_applied"] == {"automatic result changed": 1} and not full.result.changed
    r = run(e2e_recording.cloud_dir, e2e_recording.reference_path, tmp_path / "out", validation_video=False,
            cache_dir=e2e_run.out_dir / ".cache", corrections=log)
    auto = run(e2e_recording.cloud_dir, e2e_recording.reference_path, tmp_path / "auto", validation_video=False,
               cache_dir=e2e_run.out_dir / ".cache", corrections=None)
    assert "corrected" not in r.gaze.columns and r.fixations.equals(auto.fixations) and r.gaze.equals(auto.gaze)
    assert pd.read_csv(tmp_path / "out" / "corrections.csv")["not applied because"].tolist() == ["automatic result changed"]
    # another reference image (other pixels)
    e = load_log(log)[0] | {"reference_sha256": "0" * 64}
    log.write_text(json.dumps(e) + "\n")
    s.refresh()
    assert s.result.info["not_applied"] == {"reference image changed": 1} and not s.result.changed


def test_review_queue_tiers(e2e_recording, e2e_run, gap):
    s = session(e2e_recording.cloud_dir, e2e_recording.reference_path, gap["table"], gap["dir"] / "unused.jsonl")
    tiers = {it["fixation id"]: it for it in s.queue if it["kind"] == "fixation"}
    assert tiers[gap["fid"]]["tier"] == 1
    assert [it["tier"] for it in s.queue] == sorted(it["tier"] for it in s.queue)
    # borderline frame (<= 30 inliers) under a mapped fixation -> tier 2; high dispersion -> tier 3
    t, g, f = s.table, s.gaze, s.fixations.copy()
    m = f[f["mapping status"] == MAPPED]
    free = m[~m["fixation id"].isin(list(tiers))]  # in no tier yet
    fid = int(free["fixation id"].iloc[1])
    k = next(int(i) for i in g.loc[g["fixation id"] == fid, "scene frame index"].dropna() if t.status[int(i)] == LOCALIZED)
    t2 = LocalizationTable(t.frame_timestamps_ns, t.status, t.H, t.metrics.copy(), t.grids, t.ref_width, t.ref_height, t.meta)
    t2.metrics.loc[k, "inliers"] = 27
    other = int(free["fixation id"].iloc[4])
    f.loc[f["fixation id"] == other, "dispersion x [px]"] = 0.05 * max(t.ref_width, t.ref_height)  # 80 px: above both limits
    third = int(free["fixation id"].iloc[2])  # most of its gaze possibly occluded -> tier 3
    g2 = g.copy()
    g2.loc[g2["fixation id"].eq(third).fillna(False), "possibly occluded"] = True
    q = {it["fixation id"]: it for it in review_queue(t2, g2, f, s.frame_range)}
    assert q[fid]["tier"] == 2 and f"frame {k}: 27 inliers" in q[fid]["why"]
    assert q[other]["tier"] == 3 and "dispersion" in q[other]["why"]
    assert q[third]["tier"] == 3 and "100 % of its gaze possibly occluded" in q[third]["why"]
    assert not any("dispersion" in it["why"] for it in s.queue)  # synthetic dispersions (~1 px) stay below the floor
    # the same frame without fixation samples on it -> a frame item (tier 4)
    covering = g.loc[g["scene frame index"] == k, "fixation id"].dropna().unique()
    q4 = review_queue(t2, g, f[~f["fixation id"].isin(covering)], s.frame_range)
    assert any(it["kind"] == "frames" and k in it["frames"] and it["tier"] == 4 for it in q4)


def test_session_accept_frames_and_cannot_place(e2e_recording, gap, tmp_path):
    log = tmp_path / "log.jsonl"
    s = session(e2e_recording.cloud_dir, e2e_recording.reference_path, gap["table"], log)
    frames = {"tier": 4, "kind": "frames", "fixation id": None, "frames": (gap["lo"], gap["hi"]), "start timestamp [ns]": 0}
    s.accept(frames)
    assert s.state(frames) == "accepted" and s.result.info["in_effect"]["accept"] == 2 and not s.result.changed
    s.cannot_place(gap["fid"], "cannot tell", "blurred")
    item = next(it for it in s.queue if it["fixation id"] == gap["fid"])
    assert s.state(item) == "cannot place" and s.result.fixations is s.fixations  # verdicts only: data unchanged
    assert s.undo_item(item) == 3 and s.state(item) == ""  # the verdict and the accepts of its frames
    s.reviewer = ""
    with pytest.raises(ValueError, match="reviewer"):
        s.cannot_place(gap["fid"])


# ------------------------------------------------------------------- CLI, batch
def test_map_and_batch_use_the_same_corrections(e2e_recording, e2e_run, gap, tmp_path, capsys):
    """The log next to the reference image is found by `neon-rim map` and `neon-rim batch` (same outputs);
    --no-corrections gives the automatic result; batch re-runs a recording only when its log changes."""
    ref = tmp_path / "refs" / "poster.png"
    ref.parent.mkdir()
    shutil.copy(e2e_recording.reference_path, ref)
    study = tmp_path / "study"
    shutil.copytree(e2e_recording.cloud_dir, study / "p01")
    before = tree_digest(study)
    rid = e2e_run.summary["recording"]["recording_id"]
    log = corrections_path(ref, rid)
    s = session(study / "p01", ref, LocalizationTable.load(e2e_run.out_dir / ".cache"), log)
    fid = int(s.fixations.loc[s.fixations["mapping status"] == MAPPED, "fixation id"].iloc[0])
    s.place(fid, 300.0, 400.0)
    s.reject([gap["lo"]])
    out = tmp_path / "map"
    shutil.copytree(e2e_run.out_dir / ".cache", out / ".cache")
    assert main(["map", str(study / "p01"), str(ref), "-o", str(out), "--no-video"]) == 0
    assert "1 frame detections rejected, 1 fixations placed by hand" in capsys.readouterr().out
    shutil.copytree(e2e_run.out_dir / ".cache", tmp_path / "plain" / ".cache")
    assert main(["map", str(study / "p01"), str(ref), "-o", str(tmp_path / "plain"), "--no-video", "--no-corrections"]) == 0
    assert "corrected" not in pd.read_csv(tmp_path / "plain" / "gaze_mapped.csv", nrows=0).columns
    assert not (tmp_path / "plain" / "corrections.csv").exists()

    bout = tmp_path / "batch"
    shutil.copytree(e2e_run.out_dir / ".cache", bout / "recordings" / "p01" / "poster" / ".cache")
    argv = ["batch", str(study), str(ref.parent), "-o", str(bout), "--no-video", "-q"]
    assert main(argv) == 0
    rdir = bout / "recordings" / "p01" / "poster"
    for name in ("gaze_mapped.csv", "fixations_mapped.csv", "frame_localizations.csv", "corrections.csv"):
        assert (rdir / name).read_bytes() == (out / name).read_bytes(), name
    assert "corrected" in pd.read_csv(bout / "fixations_mapped.csv", nrows=0).columns
    capsys.readouterr()
    assert main(argv) == 0 and "finished before, skipped" in capsys.readouterr().out
    s.undo_last()  # the log changed: this recording is processed again
    assert main(argv) == 0 and "p01: processing" in capsys.readouterr().out
    assert pd.read_csv(rdir / "frame_localizations.csv")["review"].isna().all()
    s.revert_all()
    assert main(argv) == 0
    assert "corrected" not in pd.read_csv(rdir / "gaze_mapped.csv", nrows=0).columns
    assert main(argv + ["--no-corrections"]) == 0 and not (rdir / "corrections.csv").exists()
    assert tree_digest(study) == before  # recordings are only read


def test_report_marks_corrections(e2e_recording, gap, tmp_path):
    from test_report import CHROME, chrome, embedded_data, page_numbers

    log = tmp_path / "log.jsonl"
    s = session(e2e_recording.cloud_dir, e2e_recording.reference_path, gap["table"], log)
    s.place(gap["fid"], *gap["gt"])
    s.reject([gap["hi"]])
    r = run_with(e2e_recording, gap, log, tmp_path / "out")
    html = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    d = embedded_data(html)
    assert sum(d["fixations"]["man"]) == 1 and d["frames"]["c"].count(4) == 1 and "corrections.csv" in d["files"]
    assert "violet = detection rejected in review" in html and "__REVIEW" not in html
    auto_html = (gap["auto"].out_dir / "report.html").read_text(encoding="utf-8")
    assert "__REVIEW" not in auto_html and "placed by hand" not in auto_html and "man" not in embedded_data(auto_html)["fixations"]
    if CHROME is None:
        pytest.skip("Google Chrome / Chromium not installed (page numbers not checked)")
    page = page_numbers(chrome(tmp_path, (tmp_path / "out" / "report.html").as_uri(), "--dump-dom"))
    assert page["frames-rejected"] == r.summary["corrections"]["frames_rejected"] == 1
    assert page["fix-hand"] == 1 and page["fix-mapped"] == r.summary["fixations"]["mapped"]
    assert page["frames-localized"] == r.summary["localization"]["frames_localized"]
