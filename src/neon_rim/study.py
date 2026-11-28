"""Batch processing of a whole study (development plan item 2): ``neon-rim batch``.

One recording at a time: every scene frame is decoded and its SIFT features are detected once for all
reference images (as in ``neon-rim screen``); then each reference is mapped exactly as by ``neon-rim map``
into ``OUT/recordings/<recording folder>/<reference>/``. A recording is finished when its ``done.json``
is written; later runs with the same settings skip it, and an interrupted localization continues from
its cache. The combined tables, the data-quality table, the pooled heatmaps and the study report are
rebuilt from all finished recordings at the end of every run (cheap), so participants.csv, exclusion
rules and pooling can be changed without processing again.

Definitions of every output: ``docs/output_format.md``, section "Study (neon-rim batch)".
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import re
import time
import traceback
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from . import __version__
from .aoi import aoi_path, resolve as resolve_aois
from .batch import _CSS, IMAGE_SUFFIXES, _thumb
from .config import QUALITY_LEVELS, MapperConfig
from .localization import FrameLocalizer, ReferenceModel
from .mapping import MAPPED, NOT_PROCESSED, OUTSIDE_WINDOW
from .pipeline import (_imwrite, _write_csv, check_output_location, frame_range_for_window, load_cached_table, localize_frames,
                       resolve_window, run)
from .recording import load_recording
from .review import corrections_path
from .schema import data_dictionary
from .viz import compute_density, heatmap_points, render_heatmap

log = logging.getLogger(__name__)
COMBINED = ("gaze_mapped.csv", "fixations_mapped.csv", "aoi_metrics.csv")
_MARKERS = ("gaze.csv", "world_timestamps.csv", "info.json")
POOLING = ("participant", "observation")


# ------------------------------------------------------------------------- inputs
def find_recordings(study_dir: str | Path, skip: str | Path | None = None) -> list[Path]:
    """Recording folders below ``study_dir``: every folder with gaze.csv, world_timestamps.csv, info.json or an
    .mp4 file (incomplete ones too, so that they are reported instead of skipped). Hidden folders and ``skip``
    (the output folder) are not searched; nothing below a recording folder is searched."""
    skip = Path(skip).resolve() if skip else None
    found = []
    for d, dirs, files in os.walk(study_dir):
        if any(f in _MARKERS or f.lower().endswith(".mp4") for f in files):
            found.append(Path(d))
            dirs[:] = []
        else:
            dirs[:] = sorted(x for x in dirs if not x.startswith(".") and (Path(d) / x).resolve() != skip)
    return sorted(found)


def reference_files(path: str | Path) -> list[Path]:
    """A reference image, or all images in a folder (outputs are named after the file name without extension)."""
    p = Path(path)
    files = [p] if p.is_file() else sorted(
        f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES and not f.name.startswith(".")) if p.is_dir() else []
    if not files:
        raise ValueError(f"no reference image found: {p}")
    stems = [f.stem for f in files]
    if len(set(stems)) < len(stems):
        raise ValueError(f"reference images with the same name: {sorted({s for s in stems if stems.count(s) > 1})}")
    return files


def load_participants(path: str | Path) -> pd.DataFrame:
    """participants.csv: column 'recording id' (unique) plus any of 'participant', 'condition' and covariates.

    Values are kept as written (text), so that they reach the output CSVs unchanged."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.apply(lambda s: s.str.strip())
    if "recording id" not in df.columns:
        raise ValueError(f"{path} needs a column 'recording id' (found: {list(df.columns)})")
    ids = df["recording id"]
    if (ids == "").any() or ids.duplicated().any():
        raise ValueError(f"{path}: 'recording id' must be filled and unique (duplicates: {sorted(set(ids[ids.duplicated()]))})")
    dd = data_dictionary(tracking=True, review=True)
    taken = (set(dd.loc[dd["file"] != "corrections.csv", "column"]) | {"reference", "recording folder", "excluded"}) - {"recording id"}
    clash = [c for c in df.columns if c in taken]
    if clash:
        raise ValueError(f"{path}: column name(s) {clash} are already used in the outputs; rename them")
    return df


@dataclass(frozen=True)
class QualityRules:
    """Exclusion rules (all off by default). They flag rows of data_quality.csv; flagged recordings are left out of
    the pooled heatmaps and the report's AOI summary, never out of the combined CSVs (column 'excluded')."""

    min_worn_pct: float | None = None
    min_localization_pct: float | None = None
    min_mapping_pct: float | None = None
    require_calibration: bool = False

    def reasons(self, row) -> list[str]:
        out = []
        for col, lim, label in (("worn [%]", self.min_worn_pct, "worn"), ("localization coverage [%]", self.min_localization_pct,
                                "localization coverage"), ("mapping coverage [%]", self.min_mapping_pct, "mapping coverage")):
            v = row.get(col)
            if lim is None:
                continue
            if v is None or not np.isfinite(v):
                out.append(f"{label} unknown")
            elif v < lim:
                out.append(f"{label} {v:.1f} % < {lim:g} %")
        if self.require_calibration and row.get("calibration status") != "present":
            out.append(f"camera calibration {row.get('calibration status')}")
        return out


def _rel(path: Path, study: Path) -> str:
    rel = path.relative_to(study).as_posix()
    return path.name if rel == "." else rel


def _id_hint(path: Path) -> str:
    """Recording id from info.json, for recordings that cannot be loaded (to match participants.csv)."""
    try:
        return str(json.loads((path / "info.json").read_text()).get("recording_id", ""))
    except Exception:  # noqa: BLE001
        return ""


def _num(v) -> float | None:
    return None if v is None or not np.isfinite(v) else float(v)


# --------------------------------------------------------------------- processing
def _quality(res) -> dict:
    s, g = res.summary, res.gaze
    w = g.loc[g["mapping status"] != OUTSIDE_WINDOW, "worn"].dropna() if "worn" in g.columns else pd.Series(dtype=float)
    loc, gz = s["localization"], s["gaze"]
    return {
        "recording id": s["recording"]["recording_id"], "format": s["recording"]["format"], "status": "ok", "error": "",
        "calibration status": s["camera"]["calibration_status"], "gaze samples in window": gz["samples_in_window"],
        "worn [%]": _num(100 * float((w >= 0.5).mean())) if len(w) else None, "frames analysed": loc["frames_analysed"],
        "localization coverage [%]": _num(100 * loc["localization_coverage"]) if loc["localization_coverage"] is not None else None,
        "mapping coverage [%]": _num(100 * gz["mapping_coverage"]) if gz["mapping_coverage"] is not None else None,
    }


def _process(path: Path, rec_out: Path, refs: list[Path], models: list[ReferenceModel], cfg: MapperConfig, step: int,
             fingerprint: str, opts: dict, progress) -> dict:
    """Localize all references in one pass, map each, write done.json. Raises on failure (logged)."""
    t0 = time.time()
    rec_out.mkdir(parents=True, exist_ok=True)
    dirs = [rec_out / r.stem for r in refs]
    logfile = (rec_out / "log.txt").open("a", encoding="utf-8")
    handler = logging.FileHandler(rec_out / "log.txt", encoding="utf-8")  # warnings of the processing code
    handler.setLevel(logging.WARNING)
    logging.getLogger("neon_rim").addHandler(handler)

    def note(msg: str) -> None:
        logfile.write(f"{datetime.now().isoformat(timespec='seconds')}  {msg}\n")
        logfile.flush()

    try:
        note(f"=== neon-rim {__version__} batch: {path}")
        rec = load_recording(path, missing_calibration=opts["missing_calibration"])
        try:
            check_output_location(rec_out, rec.path)
            window = resolve_window(rec, start_event=opts["start_event"], end_event=opts["end_event"])
            frame_range = frame_range_for_window(rec.frame_timestamps_ns, window, int(cfg.mapping.max_frame_offset_ms * 1e6))
            note(f"recording {rec.recording_id} ({rec.format}), {rec.n_frames} frames; analysis window [ns]: "
                 f"{window or 'whole recording'}, scene frames {frame_range[0]}-{frame_range[1] - 1}")
            tables = [load_cached_table(rec, m, cfg, d / ".cache")[0] for m, d in zip(models, dirs)]
            done_before = sum(int((t.status != NOT_PROCESSED).sum()) for t in tables)

            def save() -> None:
                for t, d in zip(tables, dirs):
                    t.save(d / ".cache", rec.recording_id)

            t_loc = time.time()
            try:
                localize_frames(rec, [FrameLocalizer(m, rec.camera, cfg.localizer) for m in models], tables, *frame_range,
                                workers=opts["workers"], progress=progress, checkpoint=save, frame_step=step)
            finally:
                done_now = sum(int((t.status != NOT_PROCESSED).sum()) for t in tables)
                if done_now > done_before:
                    save()  # keep the work done so far, also when interrupted
                note(f"localization: {done_now - done_before} frame results new, {done_before} from the cache, "
                     f"{time.time() - t_loc:.1f} s, {len(models)} reference image(s) in one pass")
        finally:
            rec.close()
        quality = []
        for r, d in zip(refs, dirs):
            res = run(path, r, d, cfg, window=window, validation_video=opts["validation_video"], cache_dir=d / ".cache",
                      workers=opts["workers"], missing_calibration=opts["missing_calibration"], progress=progress, frame_step=step,
                      corrections="auto" if opts["corrections"] else None)
            q = _quality(res)
            quality.append(q | {"reference": r.stem})
            note(f"{r.name}: localization coverage {q['localization coverage [%]'] or 0:.1f} %, mapping coverage {q['mapping coverage [%]'] or 0:.1f} %")
            for w in res.summary["recording"]["warnings"]:
                note(f"WARNING {w}")
        done = {"fingerprint": fingerprint, "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "recording id": quality[0]["recording id"], "seconds": round(time.time() - t0, 1),
                "localization": {"frame results new": done_now - done_before, "frame results from cache": done_before},
                "quality": quality}
        tmp = rec_out / "done.json.tmp"
        tmp.write_text(json.dumps(done, indent=1))
        tmp.replace(rec_out / "done.json")  # the recording counts as finished only once this file exists
        note(f"done in {time.time() - t0:.1f} s")
        return done
    except BaseException as exc:
        note(f"{'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED'}: {exc!r}\n{traceback.format_exc()}")
        raise
    finally:
        logging.getLogger("neon_rim").removeHandler(handler)
        handler.close()
        logfile.close()


def _fingerprint(refs: list[Path], cfg: MapperConfig, step: int, opts: dict) -> str:
    h = hashlib.sha256(json.dumps({"neon_rim": __version__, "config": cfg.to_dict(), "frame_step": step,
                                   **{k: opts[k] for k in ("start_event", "end_event", "missing_calibration", "validation_video")}},
                                  sort_keys=True, default=str).encode())
    for r in refs:  # a changed image or AOI file means processing again
        h.update(r.name.encode() + r.read_bytes())
        h.update(aoi_path(r).read_bytes() if aoi_path(r).is_file() else b"")
    return h.hexdigest()


def _recording_fingerprint(fp: str, refs: list[Path], recording_id: str, corrections: bool) -> str:
    """``fp`` plus the recording's correction logs: a changed log processes only this recording again (localizations
    from its cache)."""
    if not corrections:
        return fp
    logs = [corrections_path(r, recording_id) for r in refs]
    if not any(f.is_file() for f in logs):
        return fp  # unchanged for recordings without corrections (and for studies processed before item 5)
    h = hashlib.sha256(fp.encode())
    for f in logs:
        h.update(f.read_bytes() if f.is_file() else b"-")
    return h.hexdigest()


# ---------------------------------------------------------------------- pooling
def pool_maps(items: list[tuple[str, np.ndarray, float]], how: str) -> tuple[np.ndarray | None, dict]:
    """Pool per-recording densities ``(participant, density, total weight)``.

    ``observation``: sum of all maps - every fixation (or sample) counts once, so participants with more data
    weigh more; unit as the per-recording maps. ``participant``: each participant's maps are summed and divided
    by that participant's total weight, then averaged - equal weight per participant; unit: share of a
    participant's total per reference px^2. Participants with no data (weight 0) cannot be normalised and are
    left out (listed in the info). Returns (None, info) if nothing is left.
    """
    if how not in POOLING:
        raise ValueError(f"pooling must be one of {POOLING}")
    by: dict[str, list] = {}
    for p, d, w in items:
        acc = by.setdefault(p, [np.zeros_like(d, dtype=np.float64), 0.0, 0])
        acc[0] += d
        acc[1] += float(w)
        acc[2] += 1
    with_data = {p: a for p, a in by.items() if a[1] > 0}
    info = {"pooling": how, "recordings": sum(a[2] for a in with_data.values()), "participants": len(with_data),
            "without data": sorted(set(by) - set(with_data)), "total weight": float(sum(a[1] for a in with_data.values()))}
    if not with_data:
        return None, info
    if how == "observation":
        return sum(a[0] for a in with_data.values()), info
    return sum(a[0] / a[1] for a in with_data.values()) / len(with_data), info


def _recording_density(run_dir: Path, reference: np.ndarray, cfg: MapperConfig):
    """(density, total weight, label, unit, sigma) of one run, recomputed from its CSVs as the run's own heatmap;
    None if the run has no fixation data (fixation weightings)."""
    w = cfg.heatmap.weighting
    h, wd = reference.shape[:2]
    if w == "gaze":
        g = pd.read_csv(run_dir / "gaze_mapped.csv", usecols=["timestamp [ns]", "gaze detected in reference image",
                                                                 "gaze position in reference image x [px]", "gaze position in reference image y [px]"])
        x, y, wts, unit, label, _ = heatmap_points(g, None, w)
    else:
        f = run_dir / "fixations_mapped.csv"
        if not f.is_file():
            return None
        f = pd.read_csv(f)
        x, y, wts, unit, label, _ = heatmap_points(None, f[f["mapping status"] == MAPPED], w)
    sigma = cfg.heatmap.sigma_px if cfg.heatmap.sigma_px else cfg.heatmap.sigma_frac * max(wd, h)
    return compute_density(x, y, wts, wd, h, sigma)[0].astype(np.float64), float(np.nansum(wts)), label, unit, sigma


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "_"


# ------------------------------------------------------------------------ study
def run_study(
    study_dir: str | Path, references: str | Path, out_dir: str | Path, participants: str | Path | None = None,
    cfg: MapperConfig | None = None, level: int | None = None, workers: int | None = None, start_event: str | None = None,
    end_event: str | None = None, missing_calibration: str = "error", pooling: str = "participant",
    rules: QualityRules | None = None, validation_video: bool = True, progress: Callable[[str, float], None] | None = None,
    echo: Callable[[str], None] | None = None, corrections: bool = True,
) -> dict:
    """Process every recording of ``study_dir`` for every image in ``references``; write the study outputs to
    ``out_dir`` and return the content of ``study_summary.json``. A recording that fails is reported (status
    'failed', reason in data_quality.csv and its log.txt) and the others are processed."""
    t0 = time.time()
    study, out = Path(study_dir), Path(out_dir)
    echo = echo or (lambda _msg: None)
    rules = rules or QualityRules()
    if pooling not in POOLING:
        raise ValueError(f"pooling must be one of {POOLING}")
    if not study.is_dir():
        raise ValueError(f"study folder not found: {study}")
    if out.resolve() == study.resolve():
        raise ValueError("the output folder must not be the study folder")
    cfg = cfg or MapperConfig()
    step = 1
    if level is not None:
        if level not in QUALITY_LEVELS:
            raise ValueError(f"level must be one of {sorted(QUALITY_LEVELS)}")
        step, scale = QUALITY_LEVELS[level][:2]
        cfg = replace(cfg, localizer=replace(cfg.localizer, scene_scale=scale))
    refs = reference_files(references)
    models, aois = [], {}
    for r in refs:  # checked before any recording: a bad reference or AOI file would fail them all
        m = ReferenceModel.from_file(r, cfg.localizer)
        if m.n_features < cfg.localizer.min_inliers:
            raise ValueError(f"reference image {r.name} has only {m.n_features} SIFT features: too little texture")
        models.append(m)
        aois[r.stem] = resolve_aois("auto", r, m.width, m.height, m.sha256)[0]
    parts = load_participants(participants) if participants else None
    found = find_recordings(study, skip=out)
    if not found and parts is None:
        raise ValueError(f"no recordings found in {study}")
    opts = {"start_event": start_event, "end_event": end_event, "missing_calibration": missing_calibration,
            "workers": workers, "validation_video": validation_video, "corrections": corrections}
    fp = _fingerprint(refs, cfg, step, opts)
    for path in found:  # before anything is written: recordings are never modified
        check_output_location(out, path)
    out.mkdir(parents=True, exist_ok=True)

    entries = []
    for k, path in enumerate(found, 1):
        folder = _rel(path, study)
        rec_out = out / "recordings" / folder.replace("/", "__")
        e = {"recording folder": folder, "dir": rec_out, "recording id": _id_hint(path)}
        done_file = rec_out / "done.json"
        prev = json.loads(done_file.read_text()) if done_file.is_file() else {}
        fp_rec = _recording_fingerprint(fp, refs, e["recording id"], corrections)
        if prev.get("fingerprint") == fp_rec and all((rec_out / r.stem / "summary.json").is_file() for r in refs):
            entries.append(e | prev | {"status": "skipped"})
            echo(f"[{k}/{len(found)}] {folder}: finished before, skipped")
            continue
        done_file.unlink(missing_ok=True)  # other settings: not finished until processed again
        echo(f"[{k}/{len(found)}] {folder}: processing")
        try:
            entries.append(e | _process(path, rec_out, refs, models, cfg, step, fp_rec, opts, progress) | {"status": "processed"})
            echo(f"[{k}/{len(found)}] {folder}: done in {entries[-1]['seconds']:.0f} s")
        except Exception as exc:  # noqa: BLE001 - reported; the other recordings are processed
            entries.append(e | {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            echo(f"[{k}/{len(found)}] {folder}: FAILED - {exc} (see {rec_out / 'log.txt'})")

    # ---- data quality (one row per recording x reference; one row per failed / missing recording)
    rows = []
    for e in entries:
        if e["status"] == "failed":
            rows.append({"recording folder": e["recording folder"], "recording id": e["recording id"], "reference": "",
                         "status": "failed", "error": e["error"]})
        else:
            rows += [{"recording folder": e["recording folder"]} | q for q in e["quality"]]
    ids = [e["recording id"] for e in entries]
    warnings = [f"{e['recording folder']}: processing failed: {e['error']}" for e in entries if e["status"] == "failed"]
    warnings += [f"recording id {i} occurs in {ids.count(i)} folders (counted more than once)" for i in sorted({i for i in ids if i and ids.count(i) > 1})]
    if parts is not None:
        for i in parts.loc[~parts["recording id"].isin(ids), "recording id"]:
            rows.append({"recording folder": "", "recording id": i, "reference": "", "status": "missing",
                         "error": f"listed in participants.csv, not found in {study}"})
            warnings.append(f"recording id {i}: listed in participants.csv, not found in the study folder")
        warnings += [f"{e['recording folder']} ({e['recording id'] or 'id unknown'}): no row in participants.csv"
                     for e in entries if e["recording id"] not in set(parts["recording id"])]
    cols = ["recording folder", "recording id", "format", "reference", "status", "error", "calibration status", "gaze samples in window",
            "worn [%]", "frames analysed", "localization coverage [%]", "mapping coverage [%]"]
    dq = pd.DataFrame(rows, columns=cols)
    for c in ("gaze samples in window", "frames analysed"):
        dq[c] = dq[c].astype("Int64")
    for c in ("worn [%]", "localization coverage [%]", "mapping coverage [%]"):
        dq[c] = dq[c].astype(float)
    pcols = [c for c in parts.columns if c != "recording id"] if parts is not None else []
    if parts is not None:
        dq = dq.merge(parts, on="recording id", how="left")
        dq[pcols] = dq[pcols].fillna("")
    reasons = [("processing failed" if r["status"] == "failed" else "recording not found") if r["status"] != "ok" else
               "; ".join(rules.reasons(r)) for r in dq.to_dict("records")]
    dq["excluded"] = pd.array([bool(x) for x in reasons], dtype="boolean")
    dq["exclusion reasons"] = reasons
    dq = dq[cols[:2] + pcols + cols[2:] + ["excluded", "exclusion reasons"]]
    _write_csv(dq, out / "data_quality.csv")
    ok = dq[dq["status"] == "ok"]

    # ---- combined tables (all ok rows incl. excluded ones; streamed, values copied as text)
    def prefix(r) -> dict:
        return {"reference": r["reference"], "recording folder": r["recording folder"], **{c: r[c] for c in pcols},
                "excluded": "TRUE" if r["excluded"] else "FALSE"}

    folder_dir = {e["recording folder"]: e["dir"] for e in entries}
    files = {}
    for name in COMBINED:
        parts_ = [(folder_dir[r["recording folder"]] / r["reference"] / name, prefix(r)) for r in ok.to_dict("records")]
        files[name] = _concat(out / name, parts_)

    # ---- pooled heatmaps (included rows only)
    heatmaps: dict = {}
    hm_dir = out / "heatmaps"
    for f in hm_dir.glob("*/heatmap_*"):  # never leave maps of an earlier run (other conditions, pooling, references)
        f.unlink()
    for r, m in zip(refs, models):
        heatmaps[r.stem] = {}
        items, no_fix = [], []
        for row in ok[(ok["reference"] == r.stem) & ~ok["excluded"].astype(bool)].to_dict("records"):
            dens = _recording_density(folder_dir[row["recording folder"]] / r.stem, m.image, cfg)
            if dens is None:
                no_fix.append(row["recording folder"])
                continue
            p = row.get("participant") or row["recording id"]  # without a participant column: one participant per recording
            items.append((row.get("condition", ""), p, *dens))
        groups = [("all", "all recordings", items)]
        conds = sorted({c for c, *_ in items if c})
        if len({_safe(c) for c in conds}) < len(conds):
            raise ValueError(f"condition names {conds} give the same file name; rename them in participants.csv")
        groups += [(f"condition_{_safe(c)}", f"condition {c}", [it for it in items if it[0] == c]) for c in conds]
        for key, title, its in groups:
            dens, info = pool_maps([(p, d, w) for _, p, d, w, *_ in its], pooling)
            info |= {"recordings without fixation data": no_fix}
            heatmaps[r.stem][key] = info
            if dens is None:
                continue
            _, _, _, _, label, unit, sigma = its[0]
            unit = "share" if pooling == "participant" else unit
            how = (f"{info['participants']} participants, equal weight (mean of per-participant maps normalised to 1)"
                   if pooling == "participant" else f"{info['participants']} participants, every observation counts once (sum)")
            fig = render_heatmap(m.image, dens, cfg.heatmap, f"{label} heatmap: {title}",
                                 f"{info['recordings']} recordings, {how}; sigma = {sigma:.0f} px", unit, aois=aois[r.stem])
            (hm_dir / r.stem).mkdir(parents=True, exist_ok=True)
            stem = hm_dir / r.stem / f"heatmap_{cfg.heatmap.weighting}_{key}"
            _imwrite(stem.with_suffix(".png"), fig)
            np.save(stem.parent / f"{stem.name}_density.npy", dens.astype(np.float32))
            info |= {"files": [f"{stem.name}.png", f"{stem.name}_density.npy"], "density_max": float(dens.max()),
                     "unit": ("share of a participant's total" if pooling == "participant" else unit) + " per reference px^2",
                     "sigma_px": float(sigma)}

    _write_csv(data_dictionary(tracking=cfg.tracking.enabled), out / "data_dictionary.csv")
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "neon_rim": __version__,
        "study": str(study), "references": [{"file": str(r), "aois": len(aois[r.stem])} for r in refs],
        "participants": str(participants) if participants else None, "level": level, "frame_step": step,
        "config": cfg.to_dict(), "options": opts, "pooling": pooling,
        "heatmap_weighting": cfg.heatmap.weighting, "rules": asdict(rules),
        "counts": {s: int(sum(e["status"] == s for e in entries)) for s in ("processed", "skipped", "failed")}
        | {"missing": int((dq["status"] == "missing").sum()), "excluded rows (of ok)": int(ok["excluded"].sum())},
        "recordings": [{k: e.get(k) for k in ("recording folder", "recording id", "status", "error", "seconds", "localization")}
                       for e in entries],
        "files": files, "heatmaps": heatmaps, "warnings": warnings, "total_seconds": round(time.time() - t0, 1),
    }
    (out / "study_summary.json").write_text(json.dumps(meta, indent=1, default=str))
    (out / "report.html").write_text(_html(meta, dq, out, refs, models, pcols), encoding="utf-8")
    return meta


def _concat(target: Path, parts: list[tuple[Path, dict]]) -> int:
    """Concatenate CSVs (union of their columns) with constant prefix columns; returns the number of rows."""
    parts = [(p, pre) for p, pre in parts if p.is_file()]
    target.unlink(missing_ok=True)
    cols: list[str] = []
    for p, _ in parts:
        cols += [c for c in pd.read_csv(p, nrows=0).columns if c not in cols]
    n, header = 0, True
    for p, pre in parts:
        for chunk in pd.read_csv(p, dtype=str, keep_default_na=False, chunksize=200_000):  # bounded memory
            chunk = chunk.reindex(columns=cols, fill_value="")
            for i, (c, v) in enumerate(pre.items()):
                chunk.insert(i, c, v)
            chunk.to_csv(target, mode="a", header=header, index=False, lineterminator="\n")
            n, header = n + len(chunk), False
    return n


# --------------------------------------------------------------------------- HTML
def _html(meta: dict, dq: pd.DataFrame, out: Path, refs, models, pcols) -> str:
    e = html.escape
    c = meta["counts"]
    head = (f"<h1>Study report</h1><p class='sub'>{e(Path(meta['study']).resolve().name)} &middot; {len(meta['recordings'])} recording folders "
            f"({c['processed']} processed now, {c['skipped']} finished before, <b>{c['failed']} failed</b>, {c['missing']} missing) &middot; "
            f"{len(refs)} reference image(s) &middot; created {e(meta['created_utc'])}</p>")
    pool = ("equal weight per participant: each participant's map is normalised to 1, then the maps are averaged"
            if meta["pooling"] == "participant" else "per observation: all fixations (or samples) summed; participants with more data weigh more")
    note = (f"<div class='note'><b>How to read this.</b> Pooled heatmaps: {e(pool)}. Rows flagged by the exclusion rules are left out of "
            "the heatmaps and the AOI summary below, but kept in the combined CSV files (column <code>excluded</code>) - decide in "
            "the analysis. Unmapped time is unknown, not 'not looked at': compare coverage before comparing groups. "
            "Check each recording's validation views (link 'report' in the table) before using its data.</div>")
    warn = "".join(f"<li>{e(w)}</li>" for w in meta["warnings"])
    warn = f"<h2>Warnings ({len(meta['warnings'])})</h2><ul class='stats'>{warn}</ul>" if warn else ""
    show = ["recording folder", "recording id", *pcols, "reference", "status", "calibration status", "worn [%]",
            "localization coverage [%]", "mapping coverage [%]", "exclusion reasons"]
    trs = []
    for r in dq.to_dict("records"):
        cells = []
        for k in show:
            v = r.get(k)
            v = "" if v is None or (isinstance(v, float) and not np.isfinite(v)) or v is pd.NA else (f"{v:.1f}" if isinstance(v, float) else str(v))
            if k == "status" and r["status"] == "ok":
                link = f"recordings/{r['recording folder'].replace('/', '__')}/{r['reference']}/report.html"
                v = f"ok (<a href='{e(link)}'>report</a>)"
            elif k == "status" and r.get("error"):
                v = f"{e(v)} (see warnings)"  # the full reason is in the warnings list; it would widen the table
            else:
                v = e(v)
            cells.append(f"<td>{v}</td>")
        trs.append(f"<tr{' class=none' if r['excluded'] else ''}>{''.join(cells)}</tr>")
    table = (f"<h2>Data quality</h2><div class='wrap'><table><thead><tr>{''.join(f'<th>{e(k)}</th>' for k in show)}</tr></thead>"
             f"<tbody>{''.join(trs)}</tbody></table></div><p class='stats'>Grey rows: excluded (not processed, or by the rules: "
             f"{e(', '.join(f'{k} = {v}' for k, v in meta['rules'].items() if v) or 'none set')}).</p>")
    cards = []
    aoi = None
    if (out / "aoi_metrics.csv").is_file():
        aoi = pd.read_csv(out / "aoi_metrics.csv", dtype={c: str for c in ("reference", "aoi", "recording id", *pcols)}, keep_default_na=False,
                          na_values={"aoi hit": [""], "total fixation duration [ms]": [""], "dwell share of exposure": [""]})
        aoi["aoi hit"] = aoi["aoi hit"].map({"TRUE": 1.0, "FALSE": 0.0, True: 1.0, False: 0.0})
    for r, m in zip(refs, models):
        figs = []
        for key, info in meta["heatmaps"][r.stem].items():
            if "files" not in info:
                figs.append(f"<p class='stats'>{e(key)}: no data on this image.</p>")
                continue
            img = cv2.imread(str(out / "heatmaps" / r.stem / info["files"][0]))
            figs.append(f"<figure><img alt='pooled heatmap {e(key)}' src='{_thumb(img, 900)}'><figcaption>{e(key)}: "
                        f"{info['participants']} participants, {info['recordings']} recordings</figcaption></figure>")
        summ = ""
        if aoi is not None and "aoi" in aoi.columns:
            a = aoi[(aoi["reference"] == r.stem) & ~aoi["excluded"].astype(str).str.upper().eq("TRUE")]
            if len(a):
                by = ["aoi"] + (["condition"] if "condition" in a.columns else [])
                g = a.groupby(by, sort=False, dropna=False).agg(recordings=("recording id", "size"), fixated=("aoi hit", "mean"),
                                                                 fix_ms=("total fixation duration [ms]", "mean"),
                                                                 share=("dwell share of exposure", "mean")).reset_index()
                hdr = by + ["recordings", "fixated [% of recordings]", "mean total fixation duration [ms]", "mean dwell share of exposure [%]"]
                body = "".join("<tr>" + "".join(f"<td>{e('' if pd.isna(x) else str(x))}</td>" for x in (
                    *[row[b] for b in by], row["recordings"], round(100 * row["fixated"], 1) if pd.notna(row["fixated"]) else "",
                    round(row["fix_ms"], 1) if pd.notna(row["fix_ms"]) else "", round(100 * row["share"], 2) if pd.notna(row["share"]) else "")) + "</tr>"
                    for _, row in g.iterrows())
                summ = (f"<h3 style='margin-top:16px'>AOIs (included recordings)</h3><div class='wrap'><table><thead><tr>"
                        f"{''.join(f'<th>{e(h)}</th>' for h in hdr)}</tr></thead><tbody>{body}</tbody></table></div>")
        cards.append(f"<div class='card'><h3>{e(r.name)}</h3><div class='imgs'>{''.join(figs)}</div>{summ}</div>")
    files = ", ".join(f"<code>{e(f)}</code> ({n:,} rows)" for f, n in meta["files"].items())
    level = f"level {meta['level']}: " if meta["level"] else ""
    footer = (f"<h2>Settings and files</h2><p class='stats'>neon-rim {e(meta['neon_rim'])}; {level}frame step {meta['frame_step']}, "
              f"scene scale {meta['config']['localizer']['scene_scale']}; heatmap weighting "
              f"{e(meta['heatmap_weighting'])}; pooling {e(meta['pooling'])}. Files: <code>data_quality.csv</code>, {files}, "
              f"<code>heatmaps/</code>, <code>study_summary.json</code>, <code>data_dictionary.csv</code>; per recording "
              f"<code>recordings/&lt;folder&gt;/</code> (outputs of <code>neon-rim map</code> per reference image, <code>log.txt</code>).</p>")
    body = head + note + warn + table + "<h2>Pooled heatmaps</h2>" + "".join(cards) + footer
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Study report</title><style>{_CSS}a{{color:var(--accent)}}</style></head><body><main>{body}</main></body></html>")
