"""Interactive, self-contained HTML report (``report.html``) of one export.

The page works offline: the reference image (JPEG) and the data (JSON) are embedded, all drawing is
inline JavaScript (canvas + SVG). The page computes the heatmaps, the scanpath and the summary numbers
itself from the embedded data, so that its time-range filter applies to everything.
Development plan 4c; numbers are checked against the CSV files in ``tests/test_report.py``.
"""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import HEATMAP_PALETTES, HeatmapConfig
from .localization import LOCALIZED, REJECTED, TRACKED
from .mapping import MANUAL, MAPPED, NOT_PROCESSED
from .viz import _lut

logger = logging.getLogger(__name__)
TEMPLATE = Path(__file__).with_name("report_template.html")
SIZE_TARGET = 15e6  # bytes (development plan 4c)
MAX_IMAGE_SIDE = 2000  # embedded reference image (display only; coordinates stay in original reference px)
LINKED_FILES = ("gaze_mapped.csv", "fixations_mapped.csv", "frame_localizations.csv", "summary.json", "data_dictionary.csv",
                "aoi_metrics.csv", "aoi_fixations.csv", "aois.json", "corrections.csv",
                "heatmap_fixation_duration.png", "heatmap_fixation_count.png", "heatmap_gaze.png", "scanpath.png",
                "validation_frames.png", "validation.mp4")
# Tracked frames in the page (development plan 6): filled in only for exports with tracking, so that the page of an
# export without tracking stays byte-identical to the one before tracking existed (amber = the "warning" status colour)
TRACKING_PAGE = {
    "<!--__TRACKED_NOTE__-->": ", amber = tracked: gap filled by tracking, not counted as localized",
    "/*__TRACKED_COUNTS__*/": "\n  let nt = 0, nv = 0;\n  for (let i = 0; i < FR.t.length; i++) if (inRange(FR.t[i]) && FR.c[i] === 3) nt++;"
                              "\n  for (let i = 0; i < G.t.length; i++) if (inRange(G.t[i]) && G.tr[i]) nv++;",
    "/*__TRACKED_FRAMES_ROW__*/": '\n    row("&nbsp;&nbsp;tracked (gaps filled)", "frames-tracked", nt, fmt(nt) + pct(nt, na)) +',
    "/*__TRACKED_GAZE_ROW__*/": '\n    row("&nbsp;&nbsp;&nbsp;&nbsp;via tracked frames", "gaze-tracked", nv, fmt(nv) + pct(nv, nm)) +',
    "/*__TRACKED_COLOUR__*/": ', "#fbb315"',
}
# Corrections by a reviewer (development plan 5): filled in only when a correction is in effect (frame code 4 = rejected
# in review; violet as in the validation views); without one the page stays byte-identical
REVIEW_PAGE = {
    "<!--__REVIEW_NOTE__-->": ", violet = detection rejected in review",
    "<!--__REVIEW_FOOT__-->": " Dashed violet rings: fixations placed by hand by a reviewer (<code>corrections.csv</code>).",
    "/*__REVIEW_MARK__*/": '\n    if (F.man[i]) { c.setAttribute("stroke", "#8f4fd1"); c.setAttribute("stroke-dasharray", 5 * u + " " + 4 * u); }',
    "/*__REVIEW_INFO__*/": '\n  if (F.man[i]) $("info").innerHTML += "<br><b>placed by hand</b> by a reviewer (see corrections.csv)";',
    "/*__REVIEW_COUNTS__*/": "\n  let nr = 0;\n  for (let i = 0; i < FR.t.length; i++) if (inRange(FR.t[i]) && FR.c[i] === 4) nr++;",
    "/*__REVIEW_FRAMES_ROW__*/": '\n    row("&nbsp;&nbsp;rejected in review", "frames-rejected", nr, fmt(nr) + pct(nr, na)) +',
    "/*__REVIEW_FIX_VAR__*/": ", nh = 0",
    "/*__REVIEW_FIX_COUNT__*/": " if (F.man[i]) nh++;",
    "/*__REVIEW_FIX_ROW__*/": ' +\n      row("&nbsp;&nbsp;placed by hand (of mapped)", "fix-hand", nh, fmt(nh) + pct(nh, m))',
}


def _col(values, digits: int | None = None) -> list:
    """JSON-ready list: NaN -> None, optional rounding."""
    a = pd.Series(values, dtype="float64")
    if digits is not None:
        a = a.round(digits)
    return [None if not np.isfinite(v) else (int(v) if digits == 0 else float(v)) for v in a.to_numpy()]


def _bool(values) -> list:  # 0/1: shorter than true/false in the embedded JSON
    return [int(v) for v in pd.Series(values).fillna(False).astype(bool)]


def gaze_dt_ms(gaze: pd.DataFrame) -> float:
    """Duration represented by one gaze sample (same rule as the gaze heatmap in ``viz``)."""
    ts = gaze["timestamp [ns]"].to_numpy()
    return float(np.median(np.diff(ts))) / 1e6 if len(ts) > 1 else 5.0


def report_data(reference_bgr: np.ndarray, gaze: pd.DataFrame, fixations: pd.DataFrame | None, frames: pd.DataFrame,
                frame_range: tuple[int, int], summary: dict, heatmap: HeatmapConfig, out_dir: Path,
                aois: list[dict] | None = None, aoi_metrics: pd.DataFrame | None = None) -> dict:
    """Everything the page needs. Times are integer ms relative to ``t0_ns`` (first frame of the window)."""
    a, b = frame_range
    fr = frames.iloc[a:b]
    t0 = int(fr["timestamp [ns]"].iloc[0]) if len(fr) else int(gaze["timestamp [ns]"].iloc[0])

    def rel_ms(ns) -> list:  # integer ns -> integer ms, exact before conversion to float
        return [int(v) for v in np.round((np.asarray(ns, dtype=np.int64) - t0) / 1e6)]

    review = "corrected" in gaze.columns  # a correction is in effect
    gw = gaze[gaze["mapping status"] != "outside_window"]
    statuses = sorted(gw["mapping status"].unique().tolist(), key=lambda s: (s != MAPPED, s))
    mapped = (gw["mapping status"] == MAPPED).to_numpy()
    fst = fr["localization status"].to_numpy()
    h, w = reference_bgr.shape[:2]
    s = min(1.0, MAX_IMAGE_SIDE / max(h, w))
    img = cv2.resize(reference_bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else reference_bgr
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("could not encode the reference image")
    data = {
        "recording_id": summary.get("recording", {}).get("recording_id", ""),
        "created_utc": summary.get("created_utc", ""),
        "window_ns": summary.get("analysis_window_ns"),
        "t0_ns": str(t0),
        "image": {"width": int(w), "height": int(h), "src": "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()},
        "gaze": {
            "dt_ms": gaze_dt_ms(gaze),
            "statuses": statuses,
            "t": rel_ms(gw["timestamp [ns]"]),
            "s": [statuses.index(v) for v in gw["mapping status"]],
            "x": _col(np.where(mapped, gw["gaze position in reference image x [px]"], np.nan), 1),
            "y": _col(np.where(mapped, gw["gaze position in reference image y [px]"], np.nan), 1),
            "in": _bool(gw["gaze detected in reference image"]),
        },
        "fixations": None,
        "frames": {"t": rel_ms(fr["timestamp [ns]"]),  # 0 not analysed, 1 localized, 2 rejected, 3 tracked, 4 rejected in review
                   "c": [0 if v == NOT_PROCESSED else 1 if v == LOCALIZED else 3 if v == TRACKED else 4 if v == REJECTED else 2
                         for v in fst]},
        "heatmap": {
            "palette": heatmap.palette, "opacity": heatmap.max_alpha, "background": heatmap.background,
            "sigma_px": float(heatmap.sigma_px if heatmap.sigma_px else heatmap.sigma_frac * max(w, h)),
            "palettes": {p: ["#%02x%02x%02x" % tuple(int(c) for c in bgr[::-1]) for bgr in _lut(p)] for p in HEATMAP_PALETTES},
        },
        "aois": [{k: a[k] for k in ("name", "color", "points")} for a in aois] if aois else None,
        # whole analysis window (aoi_metrics.csv); the page's time-range filter does not apply to it
        "aoi_metrics": None if aoi_metrics is None else {
            "aoi": aoi_metrics["aoi"].tolist(),
            "fixations": _col(aoi_metrics["fixations"].astype("float64")),
            "ttff_ms": _col(aoi_metrics["time to first fixation [ms]"]),
            "fix_ms": _col(aoi_metrics["total fixation duration [ms]"]),
            "dwell_ms": _col(aoi_metrics["gaze dwell [ms]"]),
            "share_exposure": _col(aoi_metrics["dwell share of exposure"]),
            "exposure_ms": _col(aoi_metrics["exposure [ms]"].iloc[:1])[0] if len(aoi_metrics) else None,
        },
        # summary.json is written after the report; corrections.csv only if a correction is in effect (so that a page after
        # undoing every correction equals the one without corrections)
        "files": [f for f in LINKED_FILES if ((out_dir / f).exists() and (f != "corrections.csv" or review)) or f == "summary.json"],
    }
    if "mapped via tracked frame" in gw:
        data["gaze"]["tr"] = _bool(gw["mapped via tracked frame"])
    if fixations is not None and len(fixations):
        f = fixations
        data["fixations"] = {
            "id": [int(v) for v in f["fixation id"]],
            "t": rel_ms(f["start timestamp [ns]"]),
            "dur": _col(f["duration [ms]"], 1),
            "mapped": [int(v == MAPPED) for v in f["mapping status"]],
            "in": _bool(f["fixation detected in reference image"]),
            "x": _col(f["fixation x [px]"], 1),
            "y": _col(f["fixation y [px]"], 1),
            "n": [int(v) for v in f["gaze samples"].fillna(0)],
            "nm": [int(v) for v in f["mapped gaze samples"].fillna(0)],
        }
        if review:
            data["fixations"]["man"] = [int(v == MANUAL) for v in f["mapping method"]]
    return data


def write_report(out_dir: Path, reference_bgr: np.ndarray, gaze: pd.DataFrame, fixations: pd.DataFrame | None,
                 frames: pd.DataFrame, frame_range: tuple[int, int], summary: dict, heatmap: HeatmapConfig,
                 aois: list[dict] | None = None, aoi_metrics: pd.DataFrame | None = None) -> dict:
    """Write ``out_dir/report.html``; returns its entry for ``summary.json``."""
    data = report_data(reference_bgr, gaze, fixations, frames, frame_range, summary, heatmap, out_dir, aois, aoi_metrics)
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")  # cannot close the <script>
    html = TEMPLATE.read_text(encoding="utf-8")
    for key, code in TRACKING_PAGE.items():
        html = html.replace(key, code if "tr" in data["gaze"] else "", 1)
    review = "corrected" in gaze.columns
    for key, code in REVIEW_PAGE.items():
        html = html.replace(key, code if review else "", 1)
    colour = ("" if "tr" in data["gaze"] else ', "#fbb315"') + ', "#8f4fd1"'  # frame code 4 (code 3 = tracked, if absent)
    html = html.replace("/*__REVIEW_COLOUR__*/", colour if review else "", 1)
    html = html.replace("/*__DATA__*/null", payload, 1)
    path = out_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    size = path.stat().st_size
    if size > SIZE_TARGET:
        # shortcut: every gaze sample is embedded (~25 bytes each, i.e. > ~45 min at 200 Hz exceeds the target);
        # downsample the gaze arrays if such windows become common
        logger.warning("report.html is %.0f MB (target < 15 MB); it may open slowly", size / 1e6)
    return {"file": path.name, "bytes": size}
