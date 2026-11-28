"""End-to-end processing: recording + reference image -> localization -> mapped data -> outputs.

All outputs are written to a separate output directory; the recording folder is only
read. Localization results can be cached (keyed by reference-image hash, localizer
settings, camera model and recording) because they are by far the most expensive step;
mapping, aggregation and plotting are recomputed on every run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from . import __version__
from .aoi import aoi_tables, resolve as resolve_aois, save_aois
from .config import MapperConfig, config_hash
from .localization import LOCALIZED, REJECTION_REASONS, TRACKED, FrameLocalizer, ReferenceModel, sift_keypoint_offset
from .mapping import (
    MAPPED,
    NOT_PROCESSED,
    LocalizationTable,
    fixation_table,
    map_fixations,
    map_gaze,
)
from .recording import TS, Recording, RecordingError, load_recording
from .review import apply_corrections, corrections_path, load_log
from .schema import data_dictionary
from .tracking import track_gaps
from .validation import write_validation_outputs
from .report import write_report
from .viz import density_to_png16, make_heatmap, render_fixations

log = logging.getLogger(__name__)

Progress = Callable[[str, float], None]  # (stage, fraction 0..1)


class Cancelled(Exception):
    pass


@dataclass
class RunResult:
    out_dir: Path
    table: LocalizationTable
    gaze: pd.DataFrame
    fixations: pd.DataFrame | None
    summary: dict


# ------------------------------------------------------------------ localization
def frame_range_for_window(frame_ts: np.ndarray, window: tuple[int, int] | None, margin_ns: int) -> tuple[int, int]:
    """[first, last+1) frame indices needed to map samples inside ``window``."""
    if window is None or len(frame_ts) == 0:
        return 0, len(frame_ts)
    a = int(np.searchsorted(frame_ts, window[0] - margin_ns, "left"))
    b = int(np.searchsorted(frame_ts, window[1] + margin_ns, "right"))
    return a, b


def localize_frames(
    recording: Recording, localizer: FrameLocalizer | list[FrameLocalizer], table: LocalizationTable | list[LocalizationTable],
    start: int, stop: int, workers: int | None = None, progress: Progress | None = None,
    should_cancel: Callable[[], bool] | None = None, on_status: Callable[[dict], None] | None = None,
    checkpoint: Callable[[], None] | None = None, checkpoint_interval_s: float = 20.0, frame_step: int = 1,
) -> None:
    """Localize frames [start, stop) into ``table``.

    Decoding starts at the first frame needed (no decoding of earlier frames when the
    reader supports seeking) and is sequential; matching runs in a thread pool.
    ``on_status`` receives a dict (done, total, localized, elapsed_s, eta_s) about every
    10 frames; ``checkpoint`` is called every ``checkpoint_interval_s`` seconds so that
    work is kept if the job is stopped.

    Lists of localizers and tables (same localizer settings, one table per reference image)
    localize several references in one pass: each frame is decoded and its SIFT features are
    detected once (as in ``neon-rim screen``); a frame already in a table is not redone for it.
    """
    locs = localizer if isinstance(localizer, list) else [localizer]
    tables = table if isinstance(table, list) else [table]
    todo = [i for i in range(start, stop, max(1, int(frame_step))) if any(t.status[i] == NOT_PROCESSED for t in tables)]
    if not todo:
        return
    todo_set = set(todo)

    def work(gray: np.ndarray, need: list[int]) -> list:
        if len(locs) == 1:
            return [locs[0].localize(gray)]
        feats = locs[need[0]].detect(gray)
        return [locs[k].localize_features(gray, feats) for k in need]

    workers = workers or max(1, min(8, (os.cpu_count() or 2)))
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1 if workers > 1 else old_threads)  # parallelise over frames, not inside OpenCV
    n_done, n_total, n_loc = 0, len(todo), 0
    t0 = last_save = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending: deque = deque()

            def drain(limit: int) -> None:
                nonlocal n_done, n_loc, last_save
                while len(pending) > limit:
                    i, need, fut = pending.popleft()
                    results = fut.result()
                    for k, r in zip(need, results):
                        tables[k].set(i, r)
                    n_done += 1
                    n_loc += int(any(r.localized for r in results))
                    if n_done % 10 == 0 or n_done == n_total:
                        if progress:
                            progress("localizing reference image", n_done / n_total)
                        if on_status:
                            el = time.perf_counter() - t0
                            on_status({"done": n_done, "total": n_total, "localized": n_loc, "elapsed_s": round(el, 1),
                                       "eta_s": round(el / n_done * (n_total - n_done), 1)})
                    if checkpoint and time.perf_counter() - last_save > checkpoint_interval_s:
                        checkpoint()
                        last_save = time.perf_counter()

            first, last = min(todo), max(todo)
            for i, frame in recording.frames(first, last + 1):
                if should_cancel is not None and should_cancel():
                    raise Cancelled()
                if i not in todo_set:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                need = [k for k, t in enumerate(tables) if t.status[i] == NOT_PROCESSED]
                pending.append((i, need, pool.submit(work, gray, need)))
                drain(2 * workers)
            drain(0)
    finally:
        cv2.setNumThreads(old_threads)


def _cache_key(reference: ReferenceModel, localizer_cfg, recording: Recording) -> dict:
    cam = recording.camera
    cam_hash = hashlib.sha256(np.concatenate([cam.K.ravel(), cam.D.ravel(), [cam.width, cam.height]]).tobytes()).hexdigest()[:16]
    frames_hash = hashlib.sha256(recording.frame_timestamps_ns.tobytes()).hexdigest()[:16]
    return {
        "reference_sha256": reference.sha256, "localizer_config_hash": config_hash(localizer_cfg),
        "camera_hash": cam_hash, "frame_timestamps_hash": frames_hash, "neon_rim_version": __version__,
        "opencv_version": cv2.__version__,
    }


def load_cached_table(recording: Recording, reference: ReferenceModel, cfg: MapperConfig,
                      cache_dir: Path | None) -> tuple[LocalizationTable, bool]:
    """(table, cache used): the cached table if it matches reference, settings and recording, else an empty one."""
    key = _cache_key(reference, cfg.localizer, recording)
    if cache_dir is not None and (Path(cache_dir) / "localization_meta.json").exists():
        try:
            cached = LocalizationTable.load(cache_dir)
            if all(cached.meta.get(k) == v for k, v in key.items()) and len(cached) == recording.n_frames:
                return cached, True
        except Exception as exc:  # noqa: BLE001 - a corrupt cache is ignored, not fatal
            log.warning("ignoring unreadable localization cache: %s", exc)
    return LocalizationTable.empty(
        recording.frame_timestamps_ns, reference.width, reference.height, (reference.grid_rows, reference.grid_cols), key
    ), False


def get_localization(
    recording: Recording, reference: ReferenceModel, cfg: MapperConfig, frame_range: tuple[int, int],
    cache_dir: Path | None = None, workers: int | None = None, progress: Progress | None = None,
    should_cancel: Callable[[], bool] | None = None, on_status: Callable[[dict], None] | None = None,
    frame_step: int = 1,
) -> tuple[LocalizationTable, FrameLocalizer, dict]:
    """Localization table for ``frame_range``, reusing a matching cache if present.

    Frames already in the cache are not processed again, so an interrupted run resumes
    where its last checkpoint left off.
    """
    localizer = FrameLocalizer(reference, recording.camera, cfg.localizer)
    table, used = load_cached_table(recording, reference, cfg, cache_dir)
    cache_info = {"used": used, "dir": str(cache_dir) if cache_dir else None}
    before = int((table.status != NOT_PROCESSED).sum())
    t0 = time.perf_counter()
    save = (lambda: table.save(cache_dir, recording.recording_id)) if cache_dir is not None else None
    try:
        localize_frames(recording, localizer, table, frame_range[0], frame_range[1], workers, progress, should_cancel,
                        on_status=on_status, checkpoint=save, frame_step=frame_step)
    except BaseException:
        if save is not None and int((table.status != NOT_PROCESSED).sum()) > before:
            save()  # keep the work done so far
        raise
    n_new = int((table.status != NOT_PROCESSED).sum()) - before
    cache_info.update({"frames_localized_now": n_new, "localization_seconds": round(time.perf_counter() - t0, 2)})
    if cache_dir is not None and n_new > 0:
        table.save(cache_dir, recording.recording_id)
    return table, localizer, cache_info


# ----------------------------------------------------------------------- summary
def _sha256_file(path: Path, limit_bytes: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        read = 0
        while chunk := fh.read(1 << 20):
            h.update(chunk)
            read += len(chunk)
            if limit_bytes and read >= limit_bytes:
                break
    return h.hexdigest()


def _input_fingerprints(rec: Recording) -> list[dict]:
    out = []
    for f in sorted(rec.path.iterdir()):
        if not f.is_file() or f.name.startswith("."):
            continue
        entry = {"file": f.name, "bytes": f.stat().st_size}
        if f.suffix.lower() in (".mp4", ".mov"):
            entry["sha256_first_16MiB"] = _sha256_file(f, 16 << 20)
        elif f.stat().st_size < 512 << 20:
            entry["sha256"] = _sha256_file(f)
        out.append(entry)
    return out


def _counts(values) -> dict:
    s = pd.Series(values).astype("string").fillna("NA")
    return {str(k): int(v) for k, v in s.value_counts().items()}


def _versions() -> dict:
    v = {"neon_rim": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
         "opencv": cv2.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    try:
        import importlib.metadata as md  # noqa: PLC0415

        for pkg in ("pupil-labs-neon-recording", "pupil-labs-neon-player", "av"):
            try:
                v[pkg] = md.version(pkg)
            except md.PackageNotFoundError:
                pass
    except Exception:  # noqa: BLE001
        pass
    return v


def build_summary(rec: Recording, reference: ReferenceModel, reference_path: Path | None, cfg: MapperConfig,
                  table: LocalizationTable, frame_range: tuple[int, int], window: tuple[int, int] | None,
                  gaze: pd.DataFrame, fixations: pd.DataFrame | None, cache_info: dict, extra: dict,
                  tracking_info: dict | None = None) -> dict:
    a, b = frame_range
    processed = table.status[a:b]
    n_window = len(processed)
    processed = processed[processed != NOT_PROCESSED]
    n_proc = len(processed)
    n_loc = int((processed == LOCALIZED).sum())
    in_window = gaze["mapping status"] != "outside_window"
    gw = gaze[in_window]
    mapped = gw["mapping status"] == MAPPED
    inside = gw["gaze detected in reference image"].fillna(False).astype(bool)
    offsets = gw.loc[mapped, "frame time offset [ms]"].abs()
    m = table.metrics.iloc[a:b][table.localized[a:b]]
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "software": _versions(),
        "sift_keypoint_offset_correction_px": sift_keypoint_offset(),
        "method": "planar homography from SIFT matches (MAGSAC++), estimated on lens-undistorted coordinates; "
                  "per-frame, no temporal smoothing or interpolation across non-localized frames",
        "config": cfg.to_dict(),
        "localizer_config_hash": config_hash(cfg.localizer),
        "reference_image": {
            "file": str(reference_path) if reference_path else reference.name, "sha256": reference.sha256,
            "width_px": reference.width, "height_px": reference.height, "sift_features": reference.n_features,
        },
        "recording": {
            "path": str(rec.path), "format": rec.format, "recording_id": rec.recording_id,
            "scene_frames": rec.n_frames, "gaze_samples": len(rec.gaze),
            "fixations": None if rec.fixations is None else len(rec.fixations),
            "gaze_stream": rec.info.get("_gaze_stream", "gaze.csv" if rec.format == "cloud" else None),
            "warnings": rec.warnings, "input_files": _input_fingerprints(rec),
        },
        "camera": rec.camera.to_dict() | {"calibration_status": {
            "scene_camera.json": "present", "calibration.bin": "present", "neon_typical": "missing_used_typical",
            "none": "missing_not_corrected"}.get(rec.camera.source, rec.camera.source)},
        "analysis_window_ns": list(window) if window else None,
        "localization": {
            "frames_in_window": n_window,
            "frames_analysed": n_proc,
            "frames_localized": n_loc,
            "localization_coverage": (n_loc / n_proc) if n_proc else None,
            "status_counts": _counts(processed),
            "inliers_median": float(m["inliers"].median()) if len(m) else None,
            "reprojection_rmse_px_median": float(m["reprojection rmse [px]"].median()) if len(m) else None,
            "photometric_score_median": float(m["photometric score"].median()) if len(m) else None,
            "cache": cache_info,
        },
        "gaze": {
            "samples_in_window": int(in_window.sum()),
            "status_counts": _counts(gw["mapping status"]),
            "mapped": int(mapped.sum()),
            "mapping_coverage": float(mapped.mean()) if len(gw) else None,
            "mapped_inside_reference": int(inside.sum()),
            "inside_fraction_of_mapped": float(inside[mapped].mean()) if mapped.any() else None,
            "possibly_occluded": int(gw["possibly occluded"].fillna(False).astype(bool).sum()),
            "frame_time_offset_abs_ms": {"median": float(offsets.median()), "max": float(offsets.max())} if len(offsets) else None,
        },
        "fixations": None,
        "definitions": {
            "localization_coverage": "localized frames / analysed frames in the analysis window",
            "mapping_coverage": "gaze samples with status 'mapped' / gaze samples in the analysis window",
            "inside_fraction_of_mapped": "mapped samples inside the reference image / mapped samples",
            "note": "coverage is not accuracy; reprojection error is internal consistency of the feature matches, "
                    "not eye-tracking accuracy. Unmapped time is unknown, not 'no attention'.",
        },
    }
    if fixations is not None and len(fixations):
        fm = fixations["mapping status"] == MAPPED
        fin = fixations["fixation detected in reference image"].fillna(False).astype(bool)
        summary["fixations"] = {
            "fixations_in_window": len(fixations),
            "status_counts": _counts(fixations["mapping status"]),
            "mapped": int(fm.sum()),
            "mapped_inside_reference": int((fm & fin).sum()),
            "duration_ms_mapped_inside": float(fixations.loc[fm & fin, "duration [ms]"].sum()),
        }
    if table.tracking is not None:  # only with tracking, so that exports without it stay as before
        n_trk = int((processed == TRACKED).sum())
        summary["localization"].update(frames_tracked=n_trk, coverage_with_tracking=(n_loc + n_trk) / n_proc if n_proc else None,
                                       tracking=tracking_info)
        summary["gaze"]["mapped_via_tracked_frame"] = int(gw.loc[mapped, "mapped via tracked frame"].sum())
        summary["definitions"]["coverage_with_tracking"] = "(localized + tracked frames) / analysed frames in the analysis window"
        summary["method"] += ("; with tracking: short gaps between localized frames filled by optical-flow tracking where every "
                              "check passed (frame status 'tracked', gaze column 'mapped via tracked frame')")
    summary.update(extra)
    return summary


# ---------------------------------------------------------------------- outputs
def _write_csv(df: pd.DataFrame, path: Path) -> None:
    # '.' decimal separator, empty cells for missing values, booleans as TRUE/FALSE (R-readable)
    out = df.copy()
    for c in out.columns:
        if str(out[c].dtype) == "boolean":
            out[c] = out[c].map({True: "TRUE", False: "FALSE"}).astype("string")
    out.to_csv(path, index=False, na_rep="", float_format="%.6g", lineterminator="\n")


def _imwrite(path: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise RuntimeError(f"could not encode {path}")
    path.write_bytes(buf.tobytes())


def write_outputs(out_dir: Path, rec: Recording, reference_bgr: np.ndarray, reference_path: Path | None,
                  cfg: MapperConfig, table: LocalizationTable, localizer: FrameLocalizer, gaze: pd.DataFrame,
                  fixations: pd.DataFrame | None, validation_video: bool, progress: Progress | None = None,
                  aois: list[dict] | None = None, aoi_metrics: pd.DataFrame | None = None,
                  aoi_fixations: pd.DataFrame | None = None, corrections: pd.DataFrame | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict = {}
    (out_dir / "corrections.csv").unlink(missing_ok=True)  # never leave the log of an earlier export
    if corrections is not None:
        _write_csv(corrections, out_dir / "corrections.csv")
        files["corrections.csv"] = len(corrections)
    review = "corrected" in gaze.columns  # a correction changes the data (not only accepts, undone or not applied ones)
    _write_csv(gaze, out_dir / "gaze_mapped.csv")
    files["gaze_mapped.csv"] = len(gaze)
    if fixations is not None:
        _write_csv(fixations, out_dir / "fixations_mapped.csv")
        files["fixations_mapped.csv"] = len(fixations)
    fl = table.to_frame(rec.recording_id)
    _write_csv(fl, out_dir / "frame_localizations.csv")
    files["frame_localizations.csv"] = len(fl)
    for name in ("aoi_metrics.csv", "aoi_fixations.csv", "aois.json"):  # never leave AOI results of an earlier export
        (out_dir / name).unlink(missing_ok=True)
    for name, df in (("aoi_metrics.csv", aoi_metrics), ("aoi_fixations.csv", aoi_fixations)):
        if df is not None:
            _write_csv(df, out_dir / name)
            files[name] = len(df)
    _write_csv(data_dictionary(tracking=table.tracking is not None, review=review), out_dir / "data_dictionary.csv")
    ext = reference_path.suffix.lower() if reference_path and reference_path.suffix.lower() in (".png", ".jpg", ".jpeg") else ".png"
    if reference_path and reference_path.suffix.lower() == ext:
        shutil.copyfile(reference_path, out_dir / f"reference_image{ext}")
    else:
        _imwrite(out_dir / f"reference_image{ext}", reference_bgr)

    heatmaps = {}
    fix_ok = None
    if fixations is not None and len(fixations):
        fix_ok = fixations[fixations["mapping status"] == MAPPED]  # partially mapped fixations are excluded from plots
    for weighting in ("fixation_duration", "fixation_count", "gaze"):
        if weighting != "gaze" and fix_ok is None:
            continue
        try:
            fig, density, info = make_heatmap(reference_bgr, gaze, fix_ok, cfg.heatmap, weighting, aois=aois)
        except ValueError as exc:
            heatmaps[weighting] = {"skipped": str(exc)}
            continue
        _imwrite(out_dir / f"heatmap_{weighting}.png", fig)
        np.save(out_dir / f"heatmap_{weighting}_density.npy", density.astype(np.float32))
        _imwrite(out_dir / f"heatmap_{weighting}_density16.png", density_to_png16(density))
        heatmaps[weighting] = info | {"files": [f"heatmap_{weighting}.png", f"heatmap_{weighting}_density.npy", f"heatmap_{weighting}_density16.png"]}
    if fix_ok is not None:
        _imwrite(out_dir / "fixations.png", render_fixations(reference_bgr, fix_ok, scanpath=False, aois=aois))
        _imwrite(out_dir / "scanpath.png", render_fixations(reference_bgr, fix_ok, scanpath=True, aois=aois))
        files["fixations.png"] = files["scanpath.png"] = int(len(fix_ok))
    vprog = (lambda k, n: progress("rendering validation views", k / n)) if progress else None
    val = write_validation_outputs(rec, reference_bgr, localizer, table, gaze, out_dir, video=validation_video, progress=vprog,
                                   fixations=fixations if review else None)
    return {"files": files, "heatmaps": heatmaps, "validation": val}


def resolve_window(rec: Recording, start_ns: int | None = None, end_ns: int | None = None,
                   start_event: str | None = None, end_event: str | None = None) -> tuple[int, int] | None:
    if start_event:
        start_ns = rec.event_time(start_event)
    if end_event:
        end_ns = rec.event_time(end_event)
    if start_ns is None and end_ns is None:
        return None
    lo = int(start_ns) if start_ns is not None else int(min(rec.frame_timestamps_ns[0], rec.gaze[TS].min()))
    hi = int(end_ns) if end_ns is not None else int(max(rec.frame_timestamps_ns[-1], rec.gaze[TS].max()))
    if hi < lo:
        raise RecordingError("analysis window ends before it starts")
    return lo, hi


def mapping_config_for_step(cfg: MapperConfig, frame_step: int, frame_timestamps_ns: np.ndarray) -> MapperConfig:
    """Widen the frame-time tolerance so that gaze can be mapped between analysed frames ``frame_step`` apart."""
    if frame_step <= 1 or len(frame_timestamps_ns) < 2:
        return cfg
    dt_ms = float(np.median(np.diff(frame_timestamps_ns))) / 1e6
    need = frame_step * dt_ms + 10.0
    if cfg.mapping.max_frame_offset_ms >= need:
        return cfg
    return replace(cfg, mapping=replace(cfg.mapping, max_frame_offset_ms=round(need, 1)))


def map_recording(rec: Recording, localizer: FrameLocalizer, table: LocalizationTable, cfg: MapperConfig,
                  window: tuple[int, int] | None, frame_range: tuple[int, int], frame_step: int = 1,
                  should_cancel: Callable[[], bool] | None = None, progress: Progress | None = None):
    """Gap filling (if on), then gaze and fixations mapped through ``table``: the automatic result of an export, also used
    by the plugin's review so that both compute exactly the same. Returns (table, tracking info, config used, gaze,
    fixation input, fixations)."""
    tracking_info = None
    if cfg.tracking.enabled:  # a copy of the table: the cache keeps the frames' own localizations
        table, tracking_info = track_gaps(rec, localizer, table, frame_range, cfg.tracking, should_cancel=should_cancel, progress=progress)
    cfg = mapping_config_for_step(cfg, frame_step, rec.frame_timestamps_ns)
    if progress:
        progress("mapping gaze", 0.0)
    gaze = map_gaze(rec.gaze, table, rec.camera, cfg.mapping, rec.recording_id, window)
    fix_in = fixation_table(rec.gaze, rec.fixations)
    fixations = map_fixations(fix_in, gaze, table, rec.camera, cfg.mapping, rec.recording_id, window)
    return table, tracking_info, cfg, gaze, fix_in, fixations


def check_output_location(out_dir: Path, recording_dir: Path) -> None:
    """Refuse output folders inside the recording, except Neon Player's own ``.neon_player`` folder."""
    o, r = Path(out_dir).resolve(), Path(recording_dir).resolve()
    if o == r or (r in o.parents and (r / ".neon_player") not in [o, *o.parents]):
        raise ValueError(f"output folder {o} is inside the recording folder; choose another location (recordings are never modified)")


def run(
    recording: str | Path | Recording, reference: str | Path, out_dir: str | Path, cfg: MapperConfig | None = None,
    window: tuple[int, int] | None = None, start_event: str | None = None, end_event: str | None = None,
    validation_video: bool = True, cache_dir: str | Path | None = "auto", workers: int | None = None,
    missing_calibration: str = "error", allow_frame_count_mismatch: bool = False,
    progress: Progress | None = None, should_cancel: Callable[[], bool] | None = None,
    on_status: Callable[[dict], None] | None = None, frame_step: int = 1, aois: str | Path | list | None = "auto",
    corrections: str | Path | None = "auto",
) -> RunResult:
    """Map a recording onto a reference image and write all outputs to ``out_dir``.

    ``cache_dir='auto'`` caches localizations in ``<out_dir>/.cache``; ``None`` disables caching.
    ``aois='auto'`` uses the reference image's AOI file (``<image name>.aois.json``) if it exists;
    or give an AOI file, a list of AOIs (e.g. ``aoi.grid_aois``), or ``None`` for no AOI statistics.
    ``corrections='auto'`` applies the reviewer's log ``<image name>.corrections/<recording id>.jsonl`` if it exists
    (``neon_rim.review``); or give a log file, or ``None`` for the automatic result.
    """
    t_start = time.perf_counter()
    cfg = cfg or MapperConfig()
    out_dir = Path(out_dir)
    rec = recording if isinstance(recording, Recording) else load_recording(
        recording, missing_calibration=missing_calibration, allow_frame_count_mismatch=allow_frame_count_mismatch)
    check_output_location(out_dir, rec.path)
    reference_path = Path(reference)
    ref_model = ReferenceModel.from_file(reference_path, cfg.localizer)
    if ref_model.n_features < cfg.localizer.min_inliers:
        raise ValueError(
            f"reference image has only {ref_model.n_features} SIFT features; it lacks the texture needed for "
            "feature-based localization (use a higher-resolution or more detailed image)"
        )
    aoi_list, aoi_info = resolve_aois(aois, reference_path, ref_model.width, ref_model.height, ref_model.sha256)
    window = window or resolve_window(rec, start_event=start_event, end_event=end_event)
    margin = int(cfg.mapping.max_frame_offset_ms * 1e6)
    frame_range = frame_range_for_window(rec.frame_timestamps_ns, window, margin)
    if cache_dir == "auto":
        cache_dir = out_dir / ".cache"
    table, localizer, cache_info = get_localization(
        rec, ref_model, cfg, frame_range, Path(cache_dir) if cache_dir else None, workers, progress, should_cancel, on_status,
        frame_step)
    table, tracking_info, cfg, gaze, fix_in, fixations = map_recording(rec, localizer, table, cfg, window, frame_range, frame_step,
                                                                        should_cancel, progress)
    review = None
    cpath = corrections_path(reference_path, rec.recording_id) if corrections == "auto" else Path(corrections) if corrections else None
    events = load_log(cpath) if cpath is not None else []
    if events:  # development plan 5; without a log (or with --no-corrections) the outputs are exactly as before
        review = apply_corrections(events, rec, fix_in, table, cfg.mapping, window, ref_model.sha256, gaze, fixations)
        if review.changed:
            table, gaze, fixations = review.table, review.gaze, review.fixations
    aoi_metrics = aoi_fix = None
    if aoi_info is not None:
        lo = int(min(rec.frame_timestamps_ns[0], rec.gaze[TS].min()))
        hi = int(max(rec.frame_timestamps_ns[-1], rec.gaze[TS].max()))
        span = (max(lo, window[0]), min(hi, window[1])) if window else (lo, hi)
        aoi_info.update(count=len(aoi_list), names=[a["name"] for a in aoi_list], window_ns=list(span))
        if aoi_list:
            aoi_metrics, aoi_fix = aoi_tables(gaze, fixations, aoi_list, cfg.aoi, span, rec.recording_id)
    if progress:
        progress("writing outputs", 0.0)
    t_out = time.perf_counter()
    outputs = write_outputs(out_dir, rec, ref_model.image, reference_path, cfg, table, localizer, gaze, fixations, validation_video, progress,
                            aoi_list, aoi_metrics, aoi_fix, None if review is None else review.log)
    if aoi_list:  # the AOIs used, kept with the results
        save_aois(out_dir / "aois.json", aoi_list, ref_model.width, ref_model.height, ref_model.sha256, reference_path.name)
    extra = {"frame_step": int(frame_step), "aois": aoi_info, "outputs": outputs}
    if review is not None:
        extra["corrections"] = {"file": str(cpath)} | review.info
    extra["timing_seconds"] = {"total": round(time.perf_counter() - t_start, 2), "outputs": round(time.perf_counter() - t_out, 2)}
    summary = build_summary(rec, ref_model, reference_path, cfg, table, frame_range, window, gaze, fixations, cache_info, extra,
                            tracking_info)
    if review is not None and review.changed:
        summary["method"] += ("; with corrections by a reviewer: frames 'rejected_in_review' and fixations placed by hand "
                              "(mapping method 'manual'), marked in column 'corrected' and listed in corrections.csv")
    summary["outputs"]["report"] = write_report(out_dir, ref_model.image, gaze, fixations, table.to_frame(rec.recording_id),
                                                frame_range, summary, cfg.heatmap, aoi_list, aoi_metrics)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    rec.close()
    if progress:
        progress("done", 1.0)
    return RunResult(out_dir, table, gaze, fixations, summary)


__all__ = ["run", "RunResult", "get_localization", "localize_frames", "map_recording", "resolve_window", "Cancelled",
           "REJECTION_REASONS"]
