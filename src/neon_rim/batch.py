"""Screening a recording for many reference images at once, with a single-file HTML report.

Purpose: find out *which* of many reference images (e.g. 40 packshots, posters, shelf
labels) appear in a recording, *when*, and roughly how much gaze lands on them - before
running the full, analysis-grade mapping (`neon-rim map`) on the ones that matter.

Speed-ups compared with running `neon-rim map` once per image (all configurable):
* each analysed scene frame is processed once (SIFT detection) and compared with all
  reference images;
* only every ``step``-th frame is analysed (default 3, i.e. ~8-10 frames per second): the *grid*;
* frames are analysed at ``scene_scale`` (default 0.5) resolution;
* since v0.5 (development plan item 3, measurements in docs/testing.md 1k): coarse-to-fine in time,
  matching by matrix product, optional skipping of unworn frames (see :func:`screen`).
  ``EXHAUSTIVE`` (``neon-rim screen --exhaustive``) turns them off: every grid frame is compared
  with every image, with the results of v0.4.

Consequences (stated in the report): gaze is mapped through the *nearest grid* frame
(no interpolation), small or distant targets are found less often than at full resolution,
and the numbers are screening estimates, not final results.
"""

from __future__ import annotations

import base64
import html
import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from . import __version__
from .config import HeatmapConfig, LocalizerConfig, MapperConfig
from .localization import FrameLocalizer, ReferenceModel
from .mapping import match_frames
from .pipeline import frame_range_for_window, resolve_window, run
from .recording import GX, GY, TS, Recording, load_recording
from .viz import INK, SERIES_2, STATUS_GOOD, bgr, compute_density, render_heatmap

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
EXHAUSTIVE = {"coarse_step": None, "matching": "bf", "skip_unworn": False}  # every speed-up off (v0.4)
# "nearly found": fewer than 1 % of the not-found image x frame pairs of the p004 slice reach 8 inliers (99th percentile 7;
# 8 or more: 0.18 %), docs/testing.md 1k
NEAR_HIT_INLIERS = 8


@dataclass
class RefResult:
    name: str
    path: Path
    model: ReferenceModel | None
    error: str = ""
    status: list = field(default_factory=list)
    inliers: list = field(default_factory=list)
    H: dict = field(default_factory=dict)  # analysed-frame position -> homography (localized only)


def _thumb(img: np.ndarray, max_side: int = 480, quality: int = 82) -> str:
    s = min(1.0, max_side / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def _merge_intervals(times_s: np.ndarray, gap_s: float, step_s: float) -> list[tuple[float, float]]:
    if len(times_s) == 0:
        return []
    out = [[times_s[0], times_s[0]]]
    for t in times_s[1:]:
        if t - out[-1][1] <= gap_s:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a, b + step_s) for a, b in out]


def _ordinal(n: int) -> str:
    return "" if n == 1 else f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _fmt_t(s: float) -> str:
    s = max(0.0, s)
    return f"{int(s // 60):02d}:{s % 60:04.1f}"


def load_references(folder: Path, cfg: LocalizerConfig) -> list[RefResult]:
    files = sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith("."))
    if not files:
        raise ValueError(f"no images ({', '.join(sorted(IMAGE_SUFFIXES))}) found in {folder}")
    refs = []
    for f in files:
        try:
            m = ReferenceModel.from_file(f, cfg)
            err = "" if m.n_features >= cfg.min_inliers else f"only {m.n_features} SIFT features: too little texture"
            refs.append(RefResult(f.stem, f, m if not err else None, err))
        except Exception as exc:  # noqa: BLE001
            refs.append(RefResult(f.stem, f, None, f"could not read: {exc}"))
    return refs


def _coarse_to_fine(n_grid: int, n_refs: int, m: int, skipped: np.ndarray, analyse: Callable) -> None:
    """Order in which grid frames (0..n_grid-1) are compared with references (0..n_refs-1).

    First every ``m``-th grid frame with every reference; then, around each pair that ``analyse``
    returns as a seed (found or nearly found), the grid frames less than ``m`` away, for that
    reference only; repeated until there are no new seeds. ``m`` = 1: every grid frame once.
    ``analyse({grid frame: [references]})`` compares them and returns ``[(grid frame, reference, seed)]``.
    Skipped grid frames are never compared.
    """
    done = np.zeros((n_refs, n_grid), bool)
    todo = {k: list(range(n_refs)) for k in range(0, n_grid, m) if not skipped[k]}
    while todo:
        results = analyse(todo)
        for k, r, _ in results:
            done[r, k] = True
        new: dict[int, set] = {}
        for k, r, seed in results:
            for j in range(max(0, k - m + 1), min(n_grid, k + m)) if seed else ():
                if not (done[r, j] or skipped[j]):
                    new.setdefault(j, set()).add(r)
        todo = {k: sorted(v) for k, v in sorted(new.items())}


def screen(
    recording: str | Path | Recording, reference_dir: str | Path, out_dir: str | Path, step: int = 3,
    scene_scale: float = 0.5, max_ref_features: int = 3000, window: tuple[int, int] | None = None,
    start_event: str | None = None, end_event: str | None = None, workers: int | None = None,
    full_min_frames: int | None = None, missing_calibration: str = "error",
    progress: Callable[[str, float], None] | None = None, coarse_step: int | None = 12,
    near_hit: int = NEAR_HIT_INLIERS, matching: str = "blas", skip_unworn: bool = False,
) -> dict:
    """Screen ``recording`` for every image in ``reference_dir``; write ``report.html`` and CSVs to ``out_dir``.

    Every ``step``-th frame of the window is a *grid frame*; gaze is mapped through the nearest grid frame
    if that frame was analysed and the image found in it. Speed-ups (``EXHAUSTIVE`` = all off = v0.4):

    * ``coarse_step`` (frames, multiple of ``step``): coarse-to-fine. First every ``coarse_step``-th frame
      with every image; then the grid frames less than ``coarse_step`` frames from each frame in which an
      image was found or nearly found (>= ``near_hit`` inliers), for that image, until no new ones. Any
      visibility of at least ``coarse_step`` consecutive frames contains a coarse frame; shorter ones can
      be missed. Grid frames not compared with an image are "not analysed" for it, never "not found".
    * ``matching``: ``"blas"`` finds the matches of OpenCV's brute force (``"bf"``) by matrix product, ~10x
      faster; floating-point rounding can flip a ratio test right at its threshold (0.014 % of the pairs
      on the p004 slice differed by a few inliers, none of them found or nearly found).
    * ``skip_unworn`` (opt-in, changes the results): skip grid frames whose gaze samples are all "not worn";
      reported as skipped.

    ``full_min_frames``: if set, run the full mapping (`neon-rim map` equivalent) for every
    reference found in at least this many analysed frames, restricted to the time span in
    which it was found (+- 2 s), into ``out_dir/full/<name>/``.
    """
    t_start = time.time()
    if matching not in ("bf", "blas"):
        raise ValueError("matching must be 'bf' or 'blas'")
    if coarse_step and (coarse_step % step or coarse_step <= step):
        raise ValueError(f"the coarse step ({coarse_step}) must be a multiple of the step ({step}) and larger than it")
    m = coarse_step // step if coarse_step else 1
    exhaustive = m == 1 and matching == "bf" and not skip_unworn
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = recording if isinstance(recording, Recording) else load_recording(recording, missing_calibration=missing_calibration)
    cfg = LocalizerConfig(scene_scale=scene_scale, max_ref_features=max_ref_features)
    refs = load_references(Path(reference_dir), cfg)
    active = [r for r in refs if r.model is not None]
    locs = [FrameLocalizer(r.model, rec.camera, cfg, blas=matching == "blas") for r in active]
    window = window or resolve_window(rec, start_event=start_event, end_event=end_event)
    a, b = frame_range_for_window(rec.frame_timestamps_ns, window, 0)
    analysed = np.arange(a, b, max(1, int(step)))  # the grid
    pos_of = {int(i): k for k, i in enumerate(analysed)}
    for r in active:
        r.status = [""] * len(analysed)  # "" = not analysed
        r.inliers = [0] * len(analysed)

    # ---- gaze -> nearest grid frame (the tolerance follows the grid, not the coarse step)
    ft = rec.frame_timestamps_ns[analysed] if len(analysed) else np.zeros(0, np.int64)
    frame_dt = float(np.median(np.diff(rec.frame_timestamps_ns))) if rec.n_frames > 1 else 33e6
    tol = int(0.5 * step * frame_dt + 20e6)
    g = rec.gaze
    if window is not None:
        g = g[(g[TS] >= window[0]) & (g[TS] <= window[1])]
    gts = g[TS].to_numpy(np.int64)
    gidx, _ = match_frames(gts, ft, "nearest", tol)
    skipped = np.zeros(len(analysed), bool)
    if skip_unworn and "worn" in g.columns:
        ok = gidx >= 0
        useful = ~(g["worn"].to_numpy(float)[ok] < 0.5)  # worn, or unknown
        skipped = (np.bincount(gidx[ok], minlength=len(analysed)) > 0) & (
            np.bincount(gidx[ok], weights=useful.astype(float), minlength=len(analysed)) == 0)
    elif skip_unworn:
        rec.warnings.append("skip_unworn: the recording has no 'worn' data, no frame was skipped")

    def work(gray: np.ndarray, need: list[int]):
        feats = locs[0].detect(gray)
        return [locs[n].localize_features(gray, feats) for n in need]

    workers = workers or max(1, min(8, os.cpu_count() or 2))
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    rounds: list[dict] = []
    t0 = time.time()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:

            def analyse(todo: dict[int, list[int]]) -> list[tuple[int, int, bool]]:
                t_round, out = time.time(), []
                stage = "screening frames" if not rounds else f"screening: refining around detections (round {len(rounds) + 1})"
                pending: deque = deque()
                n_done = 0

                def drain(limit: int) -> None:
                    nonlocal n_done
                    while len(pending) > limit:
                        k, fut = pending.popleft()
                        for n, res in zip(todo[k], fut.result()):
                            r = active[n]
                            r.status[k] = res.status
                            r.inliers[k] = res.n_inliers
                            if res.localized:
                                r.H[k] = res.H_scene_to_ref
                            out.append((k, n, res.localized or res.n_inliers >= near_hit))
                        n_done += 1
                        if progress and (n_done % 25 == 0 or n_done == len(todo)):
                            progress(stage, n_done / len(todo))

                # shortcut: each round decodes from its first to its last frame (~13 s per round on a 21-min recording,
                # 55 of 332 s on p004); decode only around the needed frames if refinement rounds come to dominate
                for i, frame in rec.frames(int(analysed[min(todo)]), int(analysed[max(todo)]) + 1):
                    if pos_of.get(i) not in todo:
                        continue
                    k = pos_of[i]
                    pending.append((k, pool.submit(work, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), todo[k])))
                    drain(2 * workers)
                drain(0)
                rounds.append({"grid frames": len(todo), "comparisons": len(out), "seconds": round(time.time() - t_round, 1)})
                return out

            if len(analysed) and active:
                _coarse_to_fine(len(analysed), len(active), m, skipped, analyse)
    finally:
        cv2.setNumThreads(old_threads)
    t_screen = time.time() - t0
    done = np.array([[s != "" for s in r.status] for r in active]).reshape(len(active), len(analysed))

    # ---- gaze through the nearest grid frame
    und = rec.camera.undistort_points(g[[GX, GY]].to_numpy(float))
    gaze_dt_s = float(np.median(np.diff(gts))) / 1e9 if len(gts) > 1 else 0.005
    fid = g["fixation id"].to_numpy(dtype=float, na_value=np.nan) if "fixation id" in g.columns else np.full(len(g), np.nan)
    fix_dur = {}
    if rec.fixations is not None:
        fix_dur = dict(zip(rec.fixations["fixation id"].astype(int), rec.fixations["duration [ms]"].astype(float)))
    t_rec0 = int(rec.frame_timestamps_ns[0])
    step_s = step * frame_dt / 1e9

    rows, frame_rows, gaze_rows, cards = [], [], [], []
    best_frames: dict[int, list[RefResult]] = {}
    for r in refs:
        row = {"reference": r.name, "file": r.path.name, "note": r.error}
        if r.model is None:
            rows.append(row)
            continue
        st = np.array(r.status, dtype=object)
        inl = np.array(r.inliers)
        loc_k = np.array(sorted(r.H))
        times = (ft[loc_k] - t_rec0) / 1e9 if len(loc_k) else np.zeros(0)
        intervals = _merge_intervals(times, gap_s=1.0, step_s=step_s)
        # gaze
        sel = np.flatnonzero((gidx >= 0) & np.isin(gidx, loc_k) & np.isfinite(und).all(axis=1))
        xy = np.full((len(sel), 2), np.nan)
        if len(sel):
            Hs = np.stack([r.H[int(k)] for k in gidx[sel]])
            q = np.einsum("nij,nj->ni", Hs, np.column_stack([und[sel], np.ones(len(sel))]))
            ok = q[:, 2] > 1e-12
            xy[ok] = q[ok, :2] / q[ok, 2:3]
        inside = r.model.contains(xy) & np.isfinite(xy).all(axis=1)
        n_in = int(inside.sum())
        fix_on = []
        if len(sel):
            f = pd.DataFrame({"fid": fid[sel], "inside": inside}).dropna()
            for k_fid, grp in f.groupby("fid"):
                if grp["inside"].mean() >= 0.5:
                    fix_on.append(int(k_fid))
        if exhaustive:  # the columns of v0.4: every grid frame analysed for every image
            counts = {"frames analysed": len(analysed), "frames found": len(loc_k),
                      "found [% of analysed frames]": round(100 * len(loc_k) / max(1, len(analysed)), 2)}
        else:  # frames not compared with this image are 'not analysed' (or skipped), never 'not found'
            n_an = sum(s != "" for s in r.status)
            counts = {"grid frames": len(analysed), "frames analysed": n_an,
                      "frames not analysed": len(analysed) - n_an - int(skipped.sum()),
                      **({"frames skipped (not worn)": int(skipped.sum())} if skip_unworn else {}),
                      "frames found": len(loc_k), "found [% of grid frames]": round(100 * len(loc_k) / max(1, len(analysed)), 2)}
        row.update({
            **counts,
            "first seen [mm:ss]": _fmt_t(intervals[0][0]) if intervals else "",
            "last seen [mm:ss]": _fmt_t(intervals[-1][1]) if intervals else "",
            "visible time approx [s]": round(sum(b2 - a2 for a2, b2 in intervals), 1),
            "gaze samples on image": n_in, "gaze dwell approx [s]": round(n_in * gaze_dt_s, 2),
            "fixations on image": len(fix_on),
            "fixation time on image [s]": round(sum(fix_dur.get(k, 0.0) for k in fix_on) / 1000, 2) if fix_dur else "",
            "max inliers": int(inl.max()) if len(inl) else 0,
            "median inliers when found": float(np.median(inl[loc_k])) if len(loc_k) else "",
            "reference features": r.model.n_features,
        })
        rows.append(row)
        for k in loc_k:
            frame_rows.append((r.name, int(analysed[k]), int(ft[k]), int(inl[k])))
        for (t_ns, (x, y), ins) in zip(gts[sel], xy, inside):
            if np.isfinite(x):
                gaze_rows.append((r.name, int(t_ns), float(x), float(y), bool(ins)))
        r._xy_inside = xy[inside]  # type: ignore[attr-defined]
        r._intervals = intervals  # type: ignore[attr-defined]
        r._fix_on = fix_on  # type: ignore[attr-defined]
        if len(loc_k):
            kbest = int(loc_k[np.argmax(inl[loc_k])])
            r._best = kbest  # type: ignore[attr-defined]
            best_frames.setdefault(int(analysed[kbest]), []).append(r)

    # ---- best-match frames (decoded once more, only those frames)
    best_imgs: dict[str, str] = {}
    for fi in sorted(best_frames):
        for i, frame in rec.frames(fi, fi + 1):
            for r in best_frames[fi]:
                img = frame.copy()
                loc = FrameLocalizer(r.model, rec.camera, cfg)
                outline = loc.project_outline(r.H[r._best])  # type: ignore[attr-defined]
                seg = [p for p in outline if np.isfinite(p).all()]
                if len(seg) > 1:
                    pts = np.round(np.array(seg)).astype(np.int32)
                    cv2.polylines(img, [pts], False, (255, 255, 255), 9, cv2.LINE_AA)
                    cv2.polylines(img, [pts], False, bgr(STATUS_GOOD), 5, cv2.LINE_AA)
                gsel = np.flatnonzero(gidx == r._best)  # type: ignore[attr-defined]
                if len(gsel):
                    p = g[[GX, GY]].to_numpy(float)[gsel].mean(axis=0)
                    if np.isfinite(p).all():
                        cv2.circle(img, (int(p[0]), int(p[1])), 26, (255, 255, 255), 6, cv2.LINE_AA)
                        cv2.circle(img, (int(p[0]), int(p[1])), 26, bgr(SERIES_2), 4, cv2.LINE_AA)
                t_s = (int(rec.frame_timestamps_ns[i]) - t_rec0) / 1e9
                cv2.putText(img, f"frame {i}  t = {_fmt_t(t_s)}  inliers {r.inliers[r._best]}", (24, 56),  # type: ignore[attr-defined]
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 6, cv2.LINE_AA)
                cv2.putText(img, f"frame {i}  t = {_fmt_t(t_s)}  inliers {r.inliers[r._best]}", (24, 56),  # type: ignore[attr-defined]
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, bgr(INK), 2, cv2.LINE_AA)
                best_imgs[r.name] = _thumb(img, 560)

    # ---- optional full mapping for found references
    full_links: dict[str, str] = {}
    if full_min_frames:
        for r in refs:
            if r.model is None or len(r.H) < full_min_frames:
                continue
            ks = sorted(r.H)
            w = (int(ft[ks[0]]) - 2_000_000_000, int(ft[ks[-1]]) + 2_000_000_000)
            target = out_dir / "full" / r.name
            policy = {"neon_typical": "typical", "none": "none"}.get(rec.camera.source, "error")
            run(rec.path, r.path, target, MapperConfig(), window=w, validation_video=True, cache_dir=target / ".cache",
                missing_calibration=policy)
            full_links[r.name] = f"full/{r.name}/"

    # ---- files
    summary = pd.DataFrame(rows)
    pct = "found [% of analysed frames]" if exhaustive else "found [% of grid frames]"
    sort_key = summary[pct] if pct in summary else None
    if sort_key is not None:
        summary = summary.assign(_k=sort_key.fillna(-1)).sort_values(["_k", "reference"], ascending=[False, True]).drop(columns="_k")
    for c in ("grid frames", "frames analysed", "frames not analysed", "frames skipped (not worn)", "frames found",
              "gaze samples on image", "fixations on image", "max inliers", "reference features"):
        if c in summary:
            summary[c] = summary[c].astype("Int64")
    summary.to_csv(out_dir / "screening_summary.csv", index=False)
    pd.DataFrame(frame_rows, columns=["reference", "scene frame index", TS, "inliers"]).to_csv(out_dir / "screening_found_frames.csv", index=False)
    pd.DataFrame(gaze_rows, columns=["reference", TS, "gaze position in reference image x [px]",
                                     "gaze position in reference image y [px]", "gaze detected in reference image"]).to_csv(out_dir / "screening_gaze.csv", index=False)
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "neon_rim": __version__,
        "recording": str(rec.path), "recording_id": rec.recording_id, "format": rec.format,
        "camera_calibration": rec.camera.source, "references": str(reference_dir), "n_references": len(refs),
        "step": step, "scene_scale": scene_scale, "max_ref_features": max_ref_features,
        "window_ns": list(window) if window else None, "frames_in_window": int(b - a), "frames_analysed": int(done.any(axis=0).sum()),
        "screening_seconds": round(t_screen, 1), "total_seconds": round(time.time() - t_start, 1),
        "gaze_sync": f"nearest analysed frame within {tol / 1e6:.0f} ms" if exhaustive else
                     f"nearest grid frame within {tol / 1e6:.0f} ms; not mapped if that frame was not analysed", "warnings": rec.warnings,
        "mode": "exhaustive" if exhaustive else "fast", "grid_frames": int(len(analysed)), "frame_interval_ms": round(frame_dt / 1e6, 2),
        "coarse_step": coarse_step or None,
        "near_hit_inliers": near_hit if m > 1 else None, "matching": matching, "skip_unworn": skip_unworn, "frames_skipped_not_worn": int(skipped.sum()), "comparisons": int(done.sum()), "rounds": rounds,
    }
    (out_dir / "screening_meta.json").write_text(json.dumps(meta, indent=1, default=str))

    rec_dur_s = (int(rec.frame_timestamps_ns[-1]) - t_rec0) / 1e9
    win_s = ((window[0] - t_rec0) / 1e9, (window[1] - t_rec0) / 1e9) if window else (0.0, rec_dur_s)
    (out_dir / "report.html").write_text(_html(rec, refs, summary, meta, best_imgs, full_links, rec_dur_s, win_s, out_dir), encoding="utf-8")
    rec.close()
    return meta


# --------------------------------------------------------------------------- HTML
_CSS = """
:root{--surface:#fcfcfb;--page:#f9f9f7;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;--line:#c3c2b7;--found:#0ca30c;--accent:#2a78d6}
@media (prefers-color-scheme: dark){:root{--surface:#1a1a19;--page:#0d0d0d;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--line:#383835;--found:#0ca30c;--accent:#3987e5}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 8px}
.note{background:var(--surface);border:1px solid var(--grid);border-radius:10px;padding:12px 16px;color:var(--ink2)}
.note>summary{font-weight:600;color:var(--ink)}.note ul{margin:6px 0 0;padding-left:20px}.note li{margin:3px 0}
summary{cursor:pointer}summary>h2{display:inline;margin:0}details.sec{margin-top:28px}details.sec>summary{margin-bottom:8px}
table{border-collapse:collapse;width:100%;background:var(--surface);border:1px solid var(--grid);border-radius:10px;overflow:hidden;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid var(--grid);text-align:right}td{white-space:nowrap}th{color:var(--ink2);font-weight:600;font-size:13px;vertical-align:bottom}
td:first-child,th:first-child,td:last-child{white-space:normal}td:first-child,th:first-child{text-align:left}tr:last-child td{border-bottom:none}
.facts{width:auto;margin:12px 0 20px}.facts th{font-size:14px;vertical-align:top;padding-right:28px}.facts td{text-align:left}
.faq dt{font-weight:600;margin-top:12px}.faq dd{margin:2px 0 0;color:var(--ink2);font-size:14px}
.wrap{overflow-x:auto}.wide{margin-inline:calc((100% - min(1600px, 100vw - 32px)) / 2)}.card{background:var(--surface);border:1px solid var(--grid);border-radius:12px;padding:16px;margin:16px 0}
.card h3{margin:0 0 4px;font-size:17px}.imgs{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin-top:12px}
.imgs figure{margin:0}.imgs img{width:100%;height:auto;border-radius:8px;border:1px solid var(--grid);background:#fff}
figcaption{color:var(--muted);font-size:12px;margin-top:4px}.tl{width:100%;height:22px;display:block;margin-top:6px}
.stats{color:var(--ink2);font-size:14px}.chip{display:inline-block;padding:1px 8px;border-radius:999px;border:1px solid var(--line);font-size:12px;color:var(--ink2)}
code{font-size:12.5px;background:var(--page);padding:2px 4px;border-radius:4px;overflow-wrap:anywhere}.cmd{display:block;margin:4px 0 6px;padding:6px 8px;background:var(--surface);border:1px solid var(--grid)}
.none td{color:var(--muted)}
"""


def _timeline_svg(intervals, dur_s, win_s) -> str:
    dur = max(dur_s, 1e-6)
    bars = "".join(
        f'<rect x="{100 * a / dur:.3f}%" y="4" width="{max(0.15, 100 * (b - a) / dur):.3f}%" height="14" rx="2" fill="var(--found)"/>'
        for a, b in intervals)
    w0, w1 = 100 * win_s[0] / dur, 100 * max(win_s[1] - win_s[0], 0) / dur
    return (f'<svg class="tl" role="img" aria-label="times when the image was found">'
            f'<rect x="0" y="9" width="100%" height="4" fill="var(--grid)"/>'
            f'<rect x="{w0:.3f}%" y="9" width="{w1:.3f}%" height="4" fill="var(--line)"/>{bars}</svg>')


def _html(rec, refs, summary, meta, best_imgs, full_links, dur_s, win_s, out_dir) -> str:
    e = html.escape
    found = summary[summary["frames found"].fillna(0) > 0] if "frames found" in summary else summary.iloc[0:0]
    n_found = len(found)
    fast = meta["mode"] != "exhaustive"
    pct = "found [% of grid frames]" if fast else "found [% of analysed frames]"
    how = f"every {_ordinal(meta['step'])} frame"
    if meta["coarse_step"]:
        how = f"coarse-to-fine: every {_ordinal(meta['coarse_step'])} frame, then every {_ordinal(meta['step'])} frame around detections,"
    facts = [("Recording", f"<b>{e(Path(meta['recording']).name)}</b> ({e(meta['format'])})"),
             ("Duration", f"{_fmt_t(dur_s)} min:s"),
             ("Reference images found", f"<b>{n_found}</b> of {meta['n_references']}"),
             ("Frames analysed", f"{meta['frames_analysed']:,} of {meta['frames_in_window']:,}"),
             ("Method", f"{how} at {int(meta['scene_scale'] * 100)} % resolution")]
    if meta["skip_unworn"]:
        facts.append(("Frames skipped (headset not worn)", f"{meta['frames_skipped_not_worn']:,}"))
    facts.append(("Screening time", f"{meta['screening_seconds'] / 60:.1f} min"))
    head = ("<h1>Reference image screening</h1><table class='facts'>"
            + "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in facts) + "</table>")
    short_s = (meta["coarse_step"] or 0) * meta["frame_interval_ms"] / 1000  # shorter views can fall between two coarse frames
    points = ["This is a <i>screening</i>: it shows where each image was detected as a flat surface and roughly how much gaze fell on it.",
              f"Gaze is mapped through the nearest {'grid' if fast else 'analysed'} frame (no interpolation), so positions are "
              "approximate; dwell and fixation figures are estimates.",
              "Check each detection in the example frame (green outline must lie on the object).",
              "Images of 3D objects (bottles, shelves) or with repeated identical elements are usually <i>not</i> detected - "
              "'not found' means 'not detectable', not 'not looked at'.",
              "For final data run <code>neon-rim map</code> on the found images (commands below each card)."]
    if meta["coarse_step"]:
        points.append(f"<b>Coarse-to-fine:</b> every {_ordinal(meta['coarse_step'])} frame was compared with every image, and every "
                      f"{_ordinal(meta['step'])} frame only near frames where an image was found or nearly found (&ge; "
                      f"{meta['near_hit_inliers']} consistent matches). Frames not compared with an image are counted as "
                      f"<i>not analysed</i> for it, not as 'not found'; an image in view for less than {short_s:.1f} s can fall "
                      "between two coarse frames and be missed.")
    if meta["skip_unworn"]:
        points.append("Frames in which the headset was not worn were skipped (counted separately, not as 'not found').")
    if meta["coarse_step"] or meta["skip_unworn"]:
        points.append("Run with <code>--exhaustive</code> to compare every grid frame with every image.")
    note = "<details open class='note'><summary>How to read this</summary><ul>" + "".join(f"<li>{p}</li>" for p in points) + "</ul></details>"

    def section(title: str, body: str) -> str:
        return f"<details open class='sec'><summary><h2>{title}</h2></summary>{body}</details>"

    cols = ["reference", pct, "frames found", "first seen [mm:ss]", "last seen [mm:ss]",
            "visible time approx [s]", "gaze dwell approx [s]", "fixations on image", "fixation time on image [s]", "max inliers", "note"]
    cols = [c for c in cols if c in summary.columns]
    trs = []
    for _, r in summary.iterrows():
        cls = "" if (r.get("frames found", 0) or 0) > 0 else " class='none'"
        tds = "".join(f"<td>{e('' if pd.isna(r[c]) else str(r[c]))}</td>" for c in cols)
        trs.append(f"<tr{cls}>{tds}</tr>")
    table = section("Overview", f"<div class='wrap wide'><table><thead><tr>{''.join(f'<th>{e(c)}</th>' for c in cols)}</tr></thead>"
                                f"<tbody>{''.join(trs)}</tbody></table></div>")
    cards = []
    by_name = {r.name: r for r in refs}
    for _, row in found.iterrows():
        r = by_name[row["reference"]]
        ref_img = _thumb(r.model.image, 420)
        hm = ""
        if len(r._xy_inside):
            dens, _ = compute_density(r._xy_inside[:, 0], r._xy_inside[:, 1], np.ones(len(r._xy_inside)), r.model.width, r.model.height,
                                      0.04 * max(r.model.width, r.model.height))
            fig = render_heatmap(r.model.image, dens, HeatmapConfig(), "Gaze on image (screening)",
                                 f"{len(r._xy_inside):,} gaze samples", "samples", long_side=700)
            hm = f"<figure><img alt='gaze heatmap' src='{_thumb(fig, 560)}'><figcaption>Gaze heatmap (screening estimate)</figcaption></figure>"
        ivs = ", ".join(f"{_fmt_t(a)}&ndash;{_fmt_t(b)}" for a, b in r._intervals[:12]) + (" ..." if len(r._intervals) > 12 else "")
        t_first = int(rec.frame_timestamps_ns[0])
        ks = r._intervals
        cmd_win = ""
        if ks:
            s_ns = t_first + int((ks[0][0] - 2) * 1e9)
            e_ns = t_first + int((ks[-1][1] + 2) * 1e9)
            cmd_win = f" --start-ns {s_ns} --end-ns {e_ns}"
        cmd = f'neon-rim map "{rec.path}" "{r.path}" -o "results/{r.name}"{cmd_win}'
        link = f" &middot; <a href='{e(full_links[r.name])}'>full results</a>" if r.name in full_links else ""
        cards.append(
            f"<div class='card'><h3>{e(r.name)} <span class='chip'>{row[pct]} % of {'grid ' if fast else ''}frames</span></h3>"
            f"<div class='stats'>found in {int(row['frames found']):,} "
            + (f"of {int(row['frames analysed']):,} analysed frames ({int(row['frames not analysed']):,} not analysed)" if fast else "analysed frames")
            + f" &middot; visible approx. {row['visible time approx [s]']} s "
            f"&middot; gaze approx. {row['gaze dwell approx [s]']} s &middot; fixations on image: {row['fixations on image']}"
            f" &middot; median inliers {row['median inliers when found']}{link}</div>"
            f"{_timeline_svg(r._intervals, dur_s, win_s)}<div class='stats' style='font-size:12px'>found: {ivs}</div>"
            f"<div class='imgs'><figure><img alt='reference image' src='{ref_img}'><figcaption>Reference image</figcaption></figure>"
            f"<figure><img alt='best matching scene frame' src='{best_imgs.get(r.name, '')}'><figcaption>Best match: green = detected outline, "
            f"orange = gaze</figcaption></figure>{hm}</div>"
            f"<p class='stats'>Full mapping for this image: <code>{e(cmd)}</code></p></div>")
    not_found = [r for r in refs if r.model is None or not r.H]
    nf = ""
    if not_found:
        def why(r) -> str:
            if r.error:
                return e(r.error)
            best = f"{max(r.inliers) if r.inliers else 0} consistent matches, 25 needed"
            if not fast:
                return f"not detected (best frame: {best})"
            n_an = sum(s != "" for s in r.status)
            return f"not detected in {n_an:,} analysed frames (best: {best}); {meta['grid_frames'] - n_an - meta['frames_skipped_not_worn']:,} not analysed"

        items = "".join(f"<li>{e(r.name)} &ndash; {why(r)}</li>" for r in not_found)
        nf = section(f"Not found ({len(not_found)})", f"<ul class='stats'>{items}</ul>")
    near = f", near hit &ge; {meta['near_hit_inliers']} inliers" if meta["coarse_step"] else ""
    matching = "matrix product" if meta["matching"] == "blas" else "brute force"
    mode = "exhaustive" if not fast else (f"fast (coarse step {meta['coarse_step'] or 'off'}{near}, matching by {matching}, "
                                          f"skip unworn {'on' if meta['skip_unworn'] else 'off'})")
    check_cmd = f'neon-rim check-references "{meta["references"]}" -o reference_check.html'
    missed = f"Images of 3D objects or with repeated identical elements are hard to detect in any mode; test them with:<code class='cmd'>{e(check_cmd)}</code>"
    if meta["coarse_step"]:
        same = "".join(f" --{k} {v}" for k, v, default in (("step", meta["step"], 3), ("scene-scale", meta["scene_scale"], 0.5)) if v != default)
        if meta["window_ns"]:
            same += f" --start-ns {meta['window_ns'][0]} --end-ns {meta['window_ns'][1]}"
        exhaustive_cmd = f'neon-rim screen "{meta["recording"]}" "{meta["references"]}" -o "{out_dir}_exhaustive"{same} --exhaustive'
        missed = (f"Yes, if it was in view for less than {short_s:.1f} s. To compare every grid frame with every image (same frames "
                  f"and window as here, slower):<code class='cmd'>{e(exhaustive_cmd)}</code>" + missed)
    faq = [("How do I run these commands?",
            "In Terminal (Windows: Command Prompt) where <code>neon-rim</code> is available, e.g. after "
            "<code>source .venv/bin/activate</code> in the neon-rim folder (Windows: <code>.venv\\Scripts\\activate</code>). Paths are "
            "as given for this screening: if they are relative, run the commands from the same folder. "
            "<code>neon-rim screen --help</code> lists every option."),
           ("How do I get exact gaze data for a found image?",
            "Run the <code>neon-rim map</code> command under its card: every frame at full resolution, with CSVs and an interactive "
            "<code>report.html</code> for that image. To map all found images in one go, add <code>--full N</code> to the screening "
            "command: it maps every image found in at least N analysed frames."),
           ("Could the screening have missed an image?", missed),
           ("How do I screen only part of the recording?",
            "Add <code>--start-event NAME --end-event NAME</code> (events of the recording) or <code>--start-ns NS --end-ns NS</code> "
            "(timestamps in nanoseconds, as in the commands under the cards)."),
           ("How do I leave out time when the headset was not worn?",
            "Add <code>--skip-unworn</code>: those frames are skipped and counted separately, not as 'not found'."),
           ("How do I make it faster?",
            "<code>--workers N</code> analyses N frames in parallel (default: the number of cores, at most 8). A larger "
            "<code>--step</code> (default 3) or <code>--coarse-step</code> (default 12) is faster but can miss short glances."),
           ("Where are the numbers?",
            "In the CSV files next to this report (Excel, R, Python); every column is explained in neon-rim's "
            "<code>docs/output_format.md</code>.")]
    footer = section("Settings", (
        f"<p class='stats'>neon-rim {e(meta['neon_rim'])}; mode: {mode}; camera calibration: {e(str(meta['camera_calibration']))}; "
        f"gaze sync: {e(meta['gaze_sync'])}; created {e(meta['created_utc'])}. Files next to this report: "
        f"<code>screening_summary.csv</code>, <code>screening_found_frames.csv</code>, <code>screening_gaze.csv</code>, "
        f"<code>screening_meta.json</code>.</p><h3>Commands you can run (FAQ)</h3><dl class='faq'>"
        + "".join(f"<dt>{q}</dt><dd>{a}</dd>" for q, a in faq) + "</dl>"))
    body = head + note + table + (section(f"Found images ({n_found})", "".join(cards)) if cards else "") + nf + footer
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Reference image screening</title><style>{_CSS}</style></head><body><main>{body}</main></body></html>")
