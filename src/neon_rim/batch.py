"""Screening a recording for many reference images at once, with a single-file HTML report.

Purpose: find out *which* of many reference images (e.g. 40 packshots, posters, shelf
labels) appear in a recording, *when*, and roughly how much gaze lands on them - before
running the full, analysis-grade mapping (`neon-rim map`) on the ones that matter.

Speed-ups compared with running `neon-rim map` once per image (all configurable):
* each analysed scene frame is processed once (SIFT detection) and compared with all
  reference images;
* only every ``step``-th frame is analysed (default 3, i.e. ~8-10 frames per second);
* frames are analysed at ``scene_scale`` (default 0.5) resolution.

Consequences (stated in the report): gaze is mapped through the *nearest analysed* frame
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
from .localization import LOCALIZED, FrameLocalizer, ReferenceModel, apply_homography
from .mapping import match_frames
from .pipeline import frame_range_for_window, resolve_window, run
from .recording import GX, GY, TS, Recording, load_recording
from .viz import INK, SERIES_2, STATUS_GOOD, bgr, compute_density, render_heatmap

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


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


def screen(
    recording: str | Path | Recording, reference_dir: str | Path, out_dir: str | Path, step: int = 3,
    scene_scale: float = 0.5, max_ref_features: int = 3000, window: tuple[int, int] | None = None,
    start_event: str | None = None, end_event: str | None = None, workers: int | None = None,
    full_min_frames: int | None = None, missing_calibration: str = "error",
    progress: Callable[[str, float], None] | None = None,
) -> dict:
    """Screen ``recording`` for every image in ``reference_dir``; write ``report.html`` and CSVs to ``out_dir``.

    ``full_min_frames``: if set, run the full mapping (`neon-rim map` equivalent) for every
    reference found in at least this many analysed frames, restricted to the time span in
    which it was found (+- 2 s), into ``out_dir/full/<name>/``.
    """
    t_start = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = recording if isinstance(recording, Recording) else load_recording(recording, missing_calibration=missing_calibration)
    cfg = LocalizerConfig(scene_scale=scene_scale, max_ref_features=max_ref_features)
    refs = load_references(Path(reference_dir), cfg)
    active = [r for r in refs if r.model is not None]
    locs = [FrameLocalizer(r.model, rec.camera, cfg) for r in active]
    window = window or resolve_window(rec, start_event=start_event, end_event=end_event)
    a, b = frame_range_for_window(rec.frame_timestamps_ns, window, 0)
    analysed = np.arange(a, b, max(1, int(step)))
    pos_of = {int(i): k for k, i in enumerate(analysed)}
    for r in active:
        r.status = [""] * len(analysed)
        r.inliers = [0] * len(analysed)

    def work(gray: np.ndarray):
        feats = locs[0].detect(gray)
        return [loc.localize_features(gray, feats) for loc in locs]

    workers = workers or max(1, min(8, os.cpu_count() or 2))
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    t0 = time.time()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending: deque = deque()
            n_done = 0

            def drain(limit: int) -> None:
                nonlocal n_done
                while len(pending) > limit:
                    k, fut = pending.popleft()
                    for r, res in zip(active, fut.result()):
                        r.status[k] = res.status
                        r.inliers[k] = res.n_inliers
                        if res.localized:
                            r.H[k] = res.H_scene_to_ref
                    n_done += 1
                    if progress and (n_done % 25 == 0 or n_done == len(analysed)):
                        progress("screening frames", n_done / len(analysed))

            if len(analysed) and active:
                for i, frame in rec.frames(int(analysed[0]), int(analysed[-1]) + 1):
                    if i not in pos_of:
                        continue
                    pending.append((pos_of[i], pool.submit(work, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))))
                    drain(2 * workers)
                drain(0)
    finally:
        cv2.setNumThreads(old_threads)
    t_screen = time.time() - t0

    # ---- gaze through the nearest analysed frame
    ft = rec.frame_timestamps_ns[analysed] if len(analysed) else np.zeros(0, np.int64)
    frame_dt = float(np.median(np.diff(rec.frame_timestamps_ns))) if rec.n_frames > 1 else 33e6
    tol = int(0.5 * step * frame_dt + 20e6)
    g = rec.gaze
    if window is not None:
        g = g[(g[TS] >= window[0]) & (g[TS] <= window[1])]
    gts = g[TS].to_numpy(np.int64)
    gidx, _ = match_frames(gts, ft, "nearest", tol)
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
        row.update({
            "frames analysed": len(analysed), "frames found": len(loc_k),
            "found [% of analysed frames]": round(100 * len(loc_k) / max(1, len(analysed)), 2),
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
    sort_key = summary["found [% of analysed frames]"] if "found [% of analysed frames]" in summary else None
    if sort_key is not None:
        summary = summary.assign(_k=sort_key.fillna(-1)).sort_values(["_k", "reference"], ascending=[False, True]).drop(columns="_k")
    for c in ("frames analysed", "frames found", "gaze samples on image", "fixations on image", "max inliers", "reference features"):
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
        "window_ns": list(window) if window else None, "frames_in_window": int(b - a), "frames_analysed": int(len(analysed)),
        "screening_seconds": round(t_screen, 1), "total_seconds": round(time.time() - t_start, 1),
        "gaze_sync": f"nearest analysed frame within {tol / 1e6:.0f} ms", "warnings": rec.warnings,
    }
    (out_dir / "screening_meta.json").write_text(json.dumps(meta, indent=1, default=str))

    rec_dur_s = (int(rec.frame_timestamps_ns[-1]) - t_rec0) / 1e9
    win_s = ((window[0] - t_rec0) / 1e9, (window[1] - t_rec0) / 1e9) if window else (0.0, rec_dur_s)
    (out_dir / "report.html").write_text(_html(rec, refs, summary, meta, best_imgs, full_links, rec_dur_s, win_s), encoding="utf-8")
    rec.close()
    return meta


# --------------------------------------------------------------------------- HTML
_CSS = """
:root{--surface:#fcfcfb;--page:#f9f9f7;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;--line:#c3c2b7;--found:#0ca30c;--accent:#2a78d6}
@media (prefers-color-scheme: dark){:root{--surface:#1a1a19;--page:#0d0d0d;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--line:#383835;--found:#0ca30c;--accent:#3987e5}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 8px}
.sub{color:var(--ink2);margin:0 0 16px}.note{background:var(--surface);border:1px solid var(--grid);border-radius:10px;padding:12px 16px;color:var(--ink2)}
table{border-collapse:collapse;width:100%;background:var(--surface);border:1px solid var(--grid);border-radius:10px;overflow:hidden;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}th{color:var(--ink2);font-weight:600;font-size:13px}
td:first-child,th:first-child{text-align:left;white-space:normal}tr:last-child td{border-bottom:none}
.wrap{overflow-x:auto}.card{background:var(--surface);border:1px solid var(--grid);border-radius:12px;padding:16px;margin:16px 0}
.card h3{margin:0 0 4px;font-size:17px}.imgs{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin-top:12px}
.imgs figure{margin:0}.imgs img{width:100%;height:auto;border-radius:8px;border:1px solid var(--grid);background:#fff}
figcaption{color:var(--muted);font-size:12px;margin-top:4px}.tl{width:100%;height:22px;display:block;margin-top:6px}
.stats{color:var(--ink2);font-size:14px}.chip{display:inline-block;padding:1px 8px;border-radius:999px;border:1px solid var(--line);font-size:12px;color:var(--ink2)}
code{font-size:12.5px;background:var(--page);padding:2px 4px;border-radius:4px;word-break:break-all}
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


def _html(rec, refs, summary, meta, best_imgs, full_links, dur_s, win_s) -> str:
    e = html.escape
    found = summary[summary["frames found"].fillna(0) > 0] if "frames found" in summary else summary.iloc[0:0]
    n_found = len(found)
    head = (f"<h1>Reference image screening</h1><p class='sub'>Recording <b>{e(Path(meta['recording']).name)}</b> "
            f"({e(meta['format'])}, {_fmt_t(dur_s)} min:s) &middot; {meta['n_references']} reference images &middot; "
            f"found: <b>{n_found}</b> &middot; analysed {meta['frames_analysed']:,} of {meta['frames_in_window']:,} frames "
            f"(every {_ordinal(meta['step'])} frame at {int(meta['scene_scale'] * 100)} % resolution) in {meta['screening_seconds'] / 60:.1f} min</p>")
    note = ("<div class='note'><b>How to read this.</b> This is a <i>screening</i>: it shows where each image was detected "
            "as a flat surface and roughly how much gaze fell on it. Gaze is mapped through the nearest analysed frame "
            "(no interpolation), so positions are approximate; dwell and fixation figures are estimates. "
            "Check each detection in the example frame (green outline must lie on the object). "
            "Images of 3D objects (bottles, shelves) or with repeated identical elements are usually <i>not</i> detected - "
            "'not found' means 'not detectable', not 'not looked at'. For final data run "
            "<code>neon-rim map</code> on the found images (commands below each card).</div>")
    cols = ["reference", "found [% of analysed frames]", "frames found", "first seen [mm:ss]", "last seen [mm:ss]",
            "visible time approx [s]", "gaze dwell approx [s]", "fixations on image", "fixation time on image [s]", "max inliers", "note"]
    cols = [c for c in cols if c in summary.columns]
    trs = []
    for _, r in summary.iterrows():
        cls = "" if (r.get("frames found", 0) or 0) > 0 else " class='none'"
        tds = "".join(f"<td>{e('' if pd.isna(r[c]) else str(r[c]))}</td>" for c in cols)
        trs.append(f"<tr{cls}>{tds}</tr>")
    table = (f"<h2>Overview</h2><div class='wrap'><table><thead><tr>{''.join(f'<th>{e(c)}</th>' for c in cols)}</tr></thead>"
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
            f"<div class='card'><h3>{e(r.name)} <span class='chip'>{row['found [% of analysed frames]']} % of frames</span></h3>"
            f"<div class='stats'>found in {int(row['frames found']):,} analysed frames &middot; visible approx. {row['visible time approx [s]']} s "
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
        items = "".join(
            f"<li>{e(r.name)} &ndash; {e(r.error) if r.error else f'not detected (best frame: {max(r.inliers) if r.inliers else 0} consistent matches, 25 needed)'}</li>"
            for r in not_found)
        nf = f"<h2>Not found ({len(not_found)})</h2><ul class='stats'>{items}</ul>"
    footer = (f"<h2>Settings</h2><p class='stats'>neon-rim {e(meta['neon_rim'])}; camera calibration: {e(str(meta['camera_calibration']))}; "
              f"gaze sync: {e(meta['gaze_sync'])}; created {e(meta['created_utc'])}. Files next to this report: "
              f"<code>screening_summary.csv</code>, <code>screening_found_frames.csv</code>, <code>screening_gaze.csv</code>, "
              f"<code>screening_meta.json</code>.</p>")
    body = head + note + table + (f"<h2>Found images ({n_found})</h2>" + "".join(cards) if cards else "") + nf + footer
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Reference image screening</title><style>{_CSS}</style></head><body><main>{body}</main></body></html>")
