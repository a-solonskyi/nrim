"""Areas of interest (AOIs) on the reference image and AOI statistics (development plan item 1).

An AOI is a named polygon (a rectangle is a polygon with 4 corners) in reference-image pixels at the
image's original resolution - the coordinates of ``gaze_mapped.csv`` (origin top-left, integer values
at pixel centres). AOIs are stored next to the reference image as ``<image name>.aois.json`` so that
the Neon Player plugin, the command line and batch runs use the same AOIs.

Every metric is defined in ``docs/output_format.md`` (section "AOI metrics"); summary:

* A gaze sample or fixation is *in* an AOI if its mapped position lies inside the polygon (even-odd
  rule) or on/within ``margin_px`` of its outline. Overlapping AOIs: a point counts for every AOI it
  lies in (no priority).
* Only what was mapped is counted. Unmapped gaze and fixations are unknown, never "outside";
  ``exposure`` (time with mapped gaze) is the denominator that says how much was observed.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AOIConfig
from .mapping import MAPPED, fixation_sample_indices
from .report import gaze_dt_ms  # same sample duration as the gaze heatmap and report.html

log = logging.getLogger(__name__)
FORMAT = "neon-rim AOIs"  # file tag from before the rename to NRIM; kept so saved AOI files stay readable
# Okabe-Ito colours: distinguishable with colour-vision deficiencies
COLORS = ("#e69f00", "#56b4e9", "#009e73", "#f0e442", "#0072b2", "#d55e00", "#cc79a7", "#000000")
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


# ------------------------------------------------------------------ definitions
def aoi_path(reference: str | Path) -> Path:
    """AOI file of a reference image: ``cat.jpg`` -> ``cat.aois.json`` in the same folder."""
    return Path(reference).with_suffix(".aois.json")


def rectangle(name: str, x0: float, y0: float, x1: float, y1: float, color: str = COLORS[0]) -> dict:
    (x0, x1), (y0, y1) = sorted((float(x0), float(x1))), sorted((float(y0), float(y1)))
    return {"name": name, "shape": "rectangle", "color": color, "points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


def parse_grid(text: str) -> tuple[int, int]:
    """'3x3' -> (3, 3) (rows, columns)."""
    m = re.fullmatch(r"\s*(\d+)\s*[xX*]\s*(\d+)\s*", str(text))
    if not m or not (1 <= int(m[1]) <= 50 and 1 <= int(m[2]) <= 50):
        raise ValueError(f"AOI grid must look like '3x3' (rows x columns, 1-50 each), got '{text}'")
    return int(m[1]), int(m[2])


def grid_aois(width: int, height: int, rows: int, cols: int) -> list[dict]:
    """rows x cols equal cells covering the whole image (outer edges on the image border), named r1c1, r1c2, ..."""
    xs, ys = np.linspace(-0.5, width - 0.5, cols + 1), np.linspace(-0.5, height - 0.5, rows + 1)
    return [rectangle(f"r{r + 1}c{c + 1}", xs[c], ys[r], xs[c + 1], ys[r + 1], COLORS[(r * cols + c) % len(COLORS)])
            for r in range(rows) for c in range(cols)]


def unique_name(name: str, taken) -> str:
    name, taken = str(name).strip() or "AOI", set(taken)
    if name not in taken:
        return name
    k = 2
    while f"{name} ({k})" in taken:
        k += 1
    return f"{name} ({k})"


def validate(aois) -> list[dict]:
    """Checked copies: non-empty unique names, >= 3 finite points, non-zero area, '#rrggbb' colour."""
    out: list[dict] = []
    for i, a in enumerate(aois):
        name = str(a.get("name", "")).strip() if isinstance(a, dict) else ""
        if not name:
            raise ValueError(f"AOI {i + 1} has no name")
        if name in {o["name"] for o in out}:
            raise ValueError(f"AOI name '{name}' is used more than once")
        try:
            pts = np.asarray(a.get("points"), dtype=float)
        except (TypeError, ValueError):
            pts = np.zeros((0, 2))
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all():
            raise ValueError(f"AOI '{name}' needs at least 3 points [x, y]")
        if polygon_area(pts) == 0:
            raise ValueError(f"AOI '{name}' has zero area")
        color = a.get("color") if _HEX.match(str(a.get("color", ""))) else COLORS[i % len(COLORS)]
        out.append({"name": name, "shape": "rectangle" if a.get("shape") == "rectangle" else "polygon",
                    "color": color, "points": pts.tolist()})
    return out


def polygon_area(points) -> float:
    p = np.asarray(points, dtype=float)
    return float(abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2)


def save_aois(path: str | Path, aois, width: int, height: int, sha256: str = "", image_file: str = "") -> Path:
    doc = {
        "format": FORMAT, "version": 1,
        "image": {"file": image_file, "width": int(width), "height": int(height), "sha256": sha256},
        "coordinates": "reference image px at original resolution; origin top-left; integer values at pixel centres",
        "aois": validate(aois),
    }
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    tmp.replace(path)  # never leaves a half-written file
    return path


def load_aois(path: str | Path, width: int | None = None, height: int | None = None) -> tuple[list[dict], dict]:
    """(AOIs, image info) of an AOI file; refuses files made for an image of another size."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read AOI file {path}: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("format") != FORMAT or not isinstance(doc.get("aois"), list):
        raise ValueError(f"{path} is not a nrim AOI file (expected \"format\": \"{FORMAT}\" and a list \"aois\")")
    image = doc.get("image") or {}
    if width is not None and (image.get("width"), image.get("height")) != (width, height):
        raise ValueError(f"AOI file {path} was made for a {image.get('width')} x {image.get('height')} px image; "
                         f"the reference image is {width} x {height} px")
    return validate(doc["aois"]), image


def resolve(aois, reference_path: Path, width: int, height: int, sha256: str) -> tuple[list[dict], dict | None]:
    """AOIs for a run: ``"auto"`` = the reference image's AOI file if it exists, a path, a list, or None."""
    if aois is None or (aois == "auto" and not aoi_path(reference_path).is_file()):
        return [], None
    if isinstance(aois, (list, tuple)):
        return validate(aois), {"source": "given (e.g. --aoi-grid)", "image_sha256_matches": None}
    path = aoi_path(reference_path) if aois == "auto" else Path(aois)
    items, image = load_aois(path, width, height)
    match = None if not image.get("sha256") else image["sha256"] == sha256
    if match is False:
        log.warning("AOI file %s was saved for another version of the reference image (same size, other pixels)", path)
    return items, {"source": str(path), "image_sha256_matches": match}


def contains(points, x, y, margin_px: float = 0.0) -> np.ndarray:
    """True for points inside the polygon (even-odd rule) or within ``margin_px`` of its outline (outline
    included); False for NaN."""
    x, y = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    if len(x) > 50_000:  # bounded memory: (points x vertices) arrays
        return np.concatenate([contains(points, x[i:i + 50_000], y[i:i + 50_000], margin_px) for i in range(0, len(x), 50_000)])
    p = np.asarray(points, dtype=float)
    ax, ay = p[:, 0], p[:, 1]
    bx, by = np.roll(ax, -1), np.roll(ay, -1)
    X, Y = x[:, None], y[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = ax + (Y - ay) * (bx - ax) / (by - ay)
    inside = (((ay > Y) != (by > Y)) & (X < x_cross)).sum(axis=1) % 2 == 1
    dx, dy = bx - ax, by - ay
    seg2 = dx * dx + dy * dy
    t = np.clip(((X - ax) * dx + (Y - ay) * dy) / np.where(seg2 > 0, seg2, 1.0), 0.0, 1.0)
    dist = np.hypot(X - (ax + t * dx), Y - (ay + t * dy)).min(axis=1)
    return (inside | (dist <= max(float(margin_px), 1e-9))) & np.isfinite(x) & np.isfinite(y)


# ---------------------------------------------------------------------- metrics
def aoi_tables(gaze: pd.DataFrame, fixations: pd.DataFrame | None, aois: list[dict], cfg: AOIConfig | None,
               span_ns: tuple[int, int], recording_id: str = "") -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """``aoi_metrics.csv`` (one row per AOI) and ``aoi_fixations.csv`` (one row per fixation x AOI).

    ``gaze`` / ``fixations``: outputs of ``map_gaze`` / ``map_fixations``; ``span_ns``: start and end of the
    analysis window, clipped to the data (time to first fixation is measured from its start).
    """
    cfg = cfg or AOIConfig()
    ws, we = int(span_ns[0]), int(span_ns[1])
    dt = gaze_dt_ms(gaze)
    gm = (gaze["mapping status"] == MAPPED).to_numpy()
    gx = gaze["gaze position in reference image x [px]"].to_numpy(dtype=float)
    gy = gaze["gaze position in reference image y [px]"].to_numpy(dtype=float)
    n_mapped = int(gm.sum())
    n_on_ref = int((gm & gaze["gaze detected in reference image"].fillna(False).astype(bool).to_numpy()).sum())

    have_fix = fixations is not None and len(fixations) > 0
    if have_fix:
        f = fixations.sort_values("start timestamp [ns]", kind="stable").reset_index(drop=True)
        fmapped = (f["mapping status"] == MAPPED).to_numpy()
        fx, fy = f["fixation x [px]"].to_numpy(dtype=float), f["fixation y [px]"].to_numpy(dtype=float)
        start, dur = f["start timestamp [ns]"].to_numpy(dtype=np.int64), f["duration [ms]"].to_numpy(dtype=float)
        samples = [s[gm[s]] for s in fixation_sample_indices(f, gaze)]  # mapped samples of each fixation
        corrected = f["corrected"].fillna(False).to_numpy(dtype=bool) if "corrected" in f.columns else None  # exports with corrections

    rows, fix_parts = [], []
    for a in aois:
        g_in = gm & contains(a["points"], gx, gy, cfg.margin_px)
        k = int(g_in.sum())
        row = {
            "recording id": recording_id, "aoi": a["name"], "window start [ns]": ws, "window duration [ms]": (we - ws) / 1e6,
            "exposure [ms]": n_mapped * dt,
            "aoi hit": pd.NA, "time to first fixation [ms]": np.nan, "ttff censored": pd.NA,
            "first fixation duration [ms]": np.nan, "fixations": pd.NA, "total fixation duration [ms]": np.nan,
            "visits": pd.NA, "revisits": pd.NA,
            "gaze samples": k, "gaze dwell [ms]": k * dt,
            "dwell share of reference": k / n_on_ref if n_on_ref else np.nan,
            "dwell share of exposure": k / n_mapped if n_mapped else np.nan,
        }
        if have_fix:
            frac = np.array([g_in[s].mean() if len(s) else np.nan for s in samples])
            by_pos = contains(a["points"], fx, fy, cfg.margin_px)
            rule = np.where(np.isfinite(frac), frac >= cfg.min_sample_fraction, by_pos) if cfg.fixation_rule == "samples" else by_pos
            hit = fmapped & rule  # only fully mapped fixations count (as in the figures); the rest are unknown
            idx = np.flatnonzero(hit)
            visits = int((np.diff(np.concatenate([[0], hit.astype(np.int8)])) == 1).sum())  # runs of consecutive hits
            row.update({"aoi hit": len(idx) > 0, "fixations": len(idx), "total fixation duration [ms]": float(dur[idx].sum()),
                        "ttff censored": len(idx) == 0, "visits": visits, "revisits": max(0, visits - 1)})
            if len(idx):
                row["time to first fixation [ms]"] = max(0, int(start[idx[0]]) - ws) / 1e6  # 0: already in progress at the start
                row["first fixation duration [ms]"] = float(dur[idx[0]])
            if corrected is not None:
                row["corrected fixations"] = int(corrected[idx].sum())
            fix_parts.append(pd.DataFrame({
                "recording id": f["recording id"].to_numpy() if "recording id" in f.columns else recording_id,
                "fixation id": f["fixation id"].to_numpy(), "start timestamp [ns]": start, "duration [ms]": dur,
                "mapping status": f["mapping status"].to_numpy(), "aoi": a["name"],
                "in aoi": pd.array(rule, dtype="boolean").copy(), "aoi sample fraction": frac,
            }))
            fix_parts[-1].loc[~fmapped, "in aoi"] = pd.NA
            if corrected is not None:
                fix_parts[-1]["corrected"] = pd.array(corrected, dtype="boolean")
        rows.append(row)
    metrics = pd.DataFrame(rows)
    for c in ("aoi hit", "ttff censored"):
        metrics[c] = metrics[c].astype("boolean")
    for c in ("fixations", "visits", "revisits", "gaze samples") + (("corrected fixations",) if "corrected fixations" in metrics else ()):
        metrics[c] = metrics[c].astype("Int64")
    metrics["window start [ns]"] = metrics["window start [ns]"].astype("int64")
    return metrics, (pd.concat(fix_parts, ignore_index=True) if fix_parts else None)
