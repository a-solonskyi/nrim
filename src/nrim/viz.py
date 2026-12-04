"""Static visualisations on the reference image: heatmaps, fixation plots, scanpaths.

Design choices (kept deliberately plain):

* Heatmaps use a single-hue sequential ramp (light = little, dark = much; blue by
  default) or a perceptually uniform multi-hue map (viridis, magma, inferno, cividis)
  over a muted greyscale copy of the reference image. Rainbow maps such as "jet" are
  not offered: they are not perceptually ordered and create artificial bands. All
  offered palettes are ordered in lightness, also under simulated colour-vision
  deficiency (tested), so they are colour-blind safe.
* Every figure carries a title stating what is shown, the weighting, the amount of
  data and the smoothing width, plus a legend with units - a heatmap without these
  cannot be interpreted or compared between participants.
* Drawing uses OpenCV only, so the figures can be produced inside Neon Player
  without additional packages.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .config import HEATMAP_PALETTES, HeatmapConfig

# sequential ramp (one hue, light -> dark), surface and ink colours; hex RGB
_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
SERIES_1 = "#2a78d6"  # fixations
SERIES_1_DARK = "#184f95"
SERIES_2 = "#eb6834"  # raw gaze
STATUS_GOOD = "#0ca30c"
STATUS_CRITICAL = "#d03b3b"


def bgr(hex_rgb: str) -> tuple[int, int, int]:
    h = hex_rgb.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


_SINGLE_HUE = {
    "blue": _RAMP,
    "orange": ["#fde8d4", "#f9b27a", "#ec7a2c", "#b85009", "#6e2e03"],
    "green": ["#dcf2dc", "#98d598", "#4aa94f", "#22722c", "#0c4015"],
    "purple": ["#ece3f7", "#c0a8e2", "#9068c9", "#5f3899", "#351b5c"],
    "grey": ["#e6e6e6", "#b0b0b0", "#767676", "#3e3e3e", "#111111"],
}
_MULTI_HUE = {"viridis": cv2.COLORMAP_VIRIDIS, "magma": cv2.COLORMAP_MAGMA, "inferno": cv2.COLORMAP_INFERNO, "cividis": cv2.COLORMAP_CIVIDIS}
assert set(_SINGLE_HUE) | set(_MULTI_HUE) == set(HEATMAP_PALETTES)


def _lut(palette: str = "blue") -> np.ndarray:
    """256 BGR colours of a palette: index 0 = no data ... 255 = maximum."""
    if palette in _MULTI_HUE:
        return cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], _MULTI_HUE[palette])[:, 0]
    stops = np.array([bgr(c) for c in _SINGLE_HUE[palette]], dtype=np.float32)
    x = np.linspace(0, 255, len(stops))
    idx = np.arange(256)
    return np.stack([np.interp(idx, x, stops[:, k]) for k in range(3)], axis=1).astype(np.uint8)


def _text(img, text, org, scale, color=INK, thickness=1):
    cv2.putText(img, text, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, scale, bgr(color), thickness, cv2.LINE_AA)


def _figure_base(reference: np.ndarray, long_side: int, muted: str):
    """Scaled reference (optionally muted) and the scale factor reference px -> figure px."""
    h, w = reference.shape[:2]
    s = long_side / max(h, w)
    size = (max(1, int(round(w * s))), max(1, int(round(h * s))))
    img = cv2.resize(reference, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if muted == "gray":
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = 0.45 * g + 0.55 * 255  # low-contrast, light: the data layer carries the colour
        img = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    elif muted == "soft":
        img = (0.4 * img.astype(np.float32) + 0.6 * 255).astype(np.uint8)
    return img, size[0] / w, size[1] / h


def _compose(body: np.ndarray, title: str, subtitle: str, legend_w: int):
    """Place the image on a light surface with room for title (top) and legend (right)."""
    h, w = body.shape[:2]
    u = max(h, w) / 1000.0
    top, pad = int(86 * u), int(24 * u)
    canvas = np.full((h + top + pad, w + 2 * pad + legend_w, 3), bgr(SURFACE), np.uint8)
    canvas[top:top + h, pad:pad + w] = body
    cv2.rectangle(canvas, (pad - 1, top - 1), (pad + w, top + h), bgr("#c3c2b7"), 1)
    _text(canvas, title, (pad, int(38 * u)), 0.9 * u, INK, max(1, int(round(2 * u))))
    _text(canvas, subtitle, (pad, int(68 * u)), 0.58 * u, INK_SECONDARY, max(1, int(round(1 * u))))
    return canvas, (pad, top), u


def draw_aois(img: np.ndarray, aois, sx: float, sy: float) -> None:
    """AOI outlines with names (in place). ``sx``/``sy``: figure px per reference px."""
    u = max(img.shape[:2]) / 1000.0
    for a in aois or []:
        p = np.round((np.asarray(a["points"], dtype=float) + 0.5) * [sx, sy] - 0.5).astype(np.int32)
        cv2.polylines(img, [p], True, (255, 255, 255), max(3, int(round(5 * u))), cv2.LINE_AA)
        cv2.polylines(img, [p], True, bgr(a["color"]), max(1, int(round(2.5 * u))), cv2.LINE_AA)
        # shortcut: OpenCV's Hershey font has ASCII only (other letters become '?'); report.html shows any name
        org = (int(p[:, 0].min() + 6 * u), int(p[:, 1].min() + 22 * u))
        cv2.putText(img, a["name"], org, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * u, (255, 255, 255), max(3, int(round(4 * u))), cv2.LINE_AA)
        cv2.putText(img, a["name"], org, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * u, bgr(INK), max(1, int(round(1.2 * u))), cv2.LINE_AA)


# ---------------------------------------------------------------------- heatmap
def compute_density(x, y, weights, ref_w: int, ref_h: int, sigma_px: float, max_side: int = 1000):
    """Gaussian-smoothed weighted point density on the reference image.

    Returns ``(density, scale)``: ``density`` is a float32 array at a working
    resolution (long side <= ``max_side``) in units of *weight per reference pixel^2*;
    ``scale`` is working px per reference px. Points outside the image are ignored.
    """
    x, y, weights = (np.asarray(v, dtype=np.float64) for v in (x, y, weights))
    s = min(1.0, max_side / max(ref_w, ref_h))
    w, h = max(1, int(round(ref_w * s))), max(1, int(round(ref_h * s)))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (x >= -0.5) & (x <= ref_w - 0.5) & (y >= -0.5) & (y <= ref_h - 0.5)
    hist, _, _ = np.histogram2d(
        (y[ok] + 0.5) * h / ref_h, (x[ok] + 0.5) * w / ref_w, bins=[h, w], range=[[0, h], [0, w]], weights=weights[ok]
    )
    sig = max(sigma_px * s, 0.3)
    dens = cv2.GaussianBlur(hist.astype(np.float32), (0, 0), sigmaX=sig * w / (ref_w * s), sigmaY=sig * h / (ref_h * s), borderType=cv2.BORDER_CONSTANT)
    dens *= (w * h) / float(ref_w * ref_h)  # per working px -> per reference px
    return dens, s


def heatmap_points(mapped_gaze: pd.DataFrame | None, mapped_fixations: pd.DataFrame | None, weighting: str):
    """Points, weights and labels for a heatmap of the given weighting."""
    if weighting == "gaze":
        if mapped_gaze is None:
            raise ValueError("gaze-weighted heatmap needs mapped gaze data")
        g = mapped_gaze[mapped_gaze["gaze detected in reference image"].fillna(False).astype(bool)]
        ts = mapped_gaze["timestamp [ns]"].to_numpy()
        dt_ms = float(np.median(np.diff(ts))) / 1e6 if len(ts) > 1 else 5.0
        x, y = g["gaze position in reference image x [px]"].to_numpy(), g["gaze position in reference image y [px]"].to_numpy()
        return x, y, np.full(len(g), dt_ms), "ms", "Gaze dwell time", f"{len(g)} gaze samples, {len(g) * dt_ms / 1000:.1f} s on reference"
    if mapped_fixations is None:
        raise ValueError("fixation-weighted heatmap needs fixation data")
    f = mapped_fixations[mapped_fixations["fixation detected in reference image"].fillna(False).astype(bool)]
    x, y = f["fixation x [px]"].to_numpy(), f["fixation y [px]"].to_numpy()
    n_hand = int((f["mapping method"] == "manual").sum()) if "mapping method" in f.columns else 0
    hand = f" ({n_hand} placed by hand)" if n_hand else ""  # corrections (development plan 5)
    if weighting == "fixation_count":
        return x, y, np.ones(len(f)), "fixations", "Fixation count", f"{len(f)} fixations on reference{hand}"
    dur = f["duration [ms]"].to_numpy(dtype=float)
    return x, y, dur, "ms", "Fixation duration", f"{len(f)} fixations{hand}, {dur.sum() / 1000:.1f} s on reference"


def render_heatmap(reference: np.ndarray, density: np.ndarray, cfg: HeatmapConfig, title: str, subtitle: str, unit: str,
                   long_side: int | None = None, aois=None) -> np.ndarray:
    """Annotated heatmap figure (BGR)."""
    ref_h, ref_w = reference.shape[:2]
    long_side = long_side or int(np.clip(max(ref_h, ref_w), 900, 1800))
    base, sx, sy = _figure_base(reference, long_side, "gray" if cfg.background == "gray" else "soft")
    h, w = base.shape[:2]
    d = cv2.resize(density, (w, h), interpolation=cv2.INTER_LINEAR)
    vmax = float(density.max()) if density.size else 0.0
    if vmax > 0:
        v = np.clip(d / vmax, 0, 1)
        colour = _lut(cfg.palette)[np.round(v * 255).astype(np.uint8)]
        alpha = (cfg.max_alpha * np.clip(v / 0.12, 0, 1))[..., None]  # fade in below 12 % of the maximum
        base = (base * (1 - alpha) + colour * alpha).astype(np.uint8)
    draw_aois(base, aois, sx, sy)
    u0 = max(h, w) / 1000.0
    legend_w = int(190 * u0)
    canvas, (ox, oy), u = _compose(base, title, subtitle, legend_w)
    # colour bar
    bx, bw = ox + w + int(28 * u), int(22 * u)
    bt, bb = oy + int(30 * u), oy + min(h - int(30 * u), int(430 * u))
    ramp = _lut(cfg.palette)[np.linspace(255, 0, max(2, bb - bt)).astype(np.uint8)]
    canvas[bt:bb, bx:bx + bw] = ramp[:, None, :]
    cv2.rectangle(canvas, (bx, bt), (bx + bw, bb), bgr("#c3c2b7"), 1)
    peak = vmax * 1e4  # per 100 x 100 px patch of the reference: easier to read than per px^2
    _text(canvas, f"{peak:.3g}", (bx + bw + int(8 * u), bt + int(12 * u)), 0.5 * u, INK)
    _text(canvas, "0", (bx + bw + int(8 * u), bb), 0.5 * u, INK)
    _text(canvas, unit, (bx, bt - int(26 * u)), 0.5 * u, INK_SECONDARY)
    _text(canvas, "per 100x100 px", (bx, bt - int(8 * u)), 0.42 * u, INK_SECONDARY)
    _text(canvas, f"palette: {cfg.palette}", (bx, bb + int(24 * u)), 0.42 * u, INK_SECONDARY)
    _text(canvas, "colour-blind safe", (bx, bb + int(42 * u)), 0.42 * u, INK_SECONDARY)
    return canvas


def make_heatmap(reference: np.ndarray, mapped_gaze: pd.DataFrame | None, mapped_fixations: pd.DataFrame | None,
                 cfg: HeatmapConfig | None = None, weighting: str | None = None, aois=None):
    """Compute and render a heatmap. Returns ``(figure_bgr, density, info)``."""
    cfg = cfg or HeatmapConfig()
    weighting = weighting or cfg.weighting
    ref_h, ref_w = reference.shape[:2]
    sigma = cfg.sigma_px if cfg.sigma_px else cfg.sigma_frac * max(ref_w, ref_h)
    x, y, wts, unit, label, amount = heatmap_points(mapped_gaze, mapped_fixations, weighting)
    density, scale = compute_density(x, y, wts, ref_w, ref_h, sigma)
    fig = render_heatmap(reference, density, cfg, f"{label} heatmap", f"{amount}; Gaussian sigma = {sigma:.0f} px", unit, aois=aois)
    info = {
        "weighting": weighting, "unit": f"{unit} per reference px^2", "sigma_px": float(sigma), "palette": cfg.palette, "n_points": int(len(x)),
        "total_weight": float(np.nansum(wts)), "density_max": float(density.max()) if density.size else 0.0,
        "density_scale_px_per_reference_px": float(scale),
    }
    return fig, density, info


def density_to_png16(density: np.ndarray) -> np.ndarray:
    """Density scaled to the full 16-bit range (0 = zero, 65535 = ``density_max``)."""
    vmax = float(density.max()) if density.size else 0.0
    if vmax <= 0:
        return np.zeros(density.shape, np.uint16)
    return np.round(density / vmax * 65535).astype(np.uint16)


# ------------------------------------------------------------ fixations/scanpath
def render_fixations(reference: np.ndarray, mapped_fixations: pd.DataFrame, scanpath: bool = True,
                     long_side: int | None = None, max_labels: int = 40, aois=None) -> np.ndarray:
    """Fixations on the reference image; circle area is proportional to duration.

    With ``scanpath=True`` consecutive fixations are connected in temporal order.
    A solid line joins fixations with consecutive ids; a dashed line marks a jump
    over fixations that are not shown (off the reference image or not mapped).
    """
    ref_h, ref_w = reference.shape[:2]
    long_side = long_side or int(np.clip(max(ref_h, ref_w), 900, 1800))
    base, sx, sy = _figure_base(reference, long_side, "soft")
    draw_aois(base, aois, sx, sy)  # under the fixations
    h, w = base.shape[:2]
    u0 = max(h, w) / 1000.0
    f = mapped_fixations[mapped_fixations["fixation detected in reference image"].fillna(False).astype(bool)].sort_values("start timestamp [ns]")
    px = ((f["fixation x [px]"].to_numpy() + 0.5) * sx - 0.5)
    py = ((f["fixation y [px]"].to_numpy() + 0.5) * sy - 0.5)
    dur = f["duration [ms]"].to_numpy(dtype=float)
    ids = f["fixation id"].to_numpy()
    k = 0.72 * u0  # radius [px] = k * sqrt(duration [ms]); 250 ms -> ~11 px per 1000 px of figure
    rad = np.clip(k * np.sqrt(np.maximum(dur, 1.0)), 4 * u0, 45 * u0)
    lw = max(1, int(round(2 * u0)))

    if scanpath and len(f) > 1:
        for i in range(len(f) - 1):
            p0, p1 = (int(round(px[i])), int(round(py[i]))), (int(round(px[i + 1])), int(round(py[i + 1])))
            if ids[i + 1] - ids[i] == 1:
                cv2.line(base, p0, p1, bgr(SERIES_1_DARK), lw, cv2.LINE_AA)
            else:  # dashed
                n = max(2, int(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) / (14 * u0)))
                for j in range(0, n, 2):
                    a = (int(p0[0] + (p1[0] - p0[0]) * j / n), int(p0[1] + (p1[1] - p0[1]) * j / n))
                    b = (int(p0[0] + (p1[0] - p0[0]) * (j + 1) / n), int(p0[1] + (p1[1] - p0[1]) * (j + 1) / n))
                    cv2.line(base, a, b, bgr(SERIES_1_DARK), max(1, lw - 1), cv2.LINE_AA)
    fill = base.copy()
    for i in range(len(f)):
        cv2.circle(fill, (int(round(px[i])), int(round(py[i]))), int(round(rad[i])), bgr(SERIES_1), -1, cv2.LINE_AA)
    base = cv2.addWeighted(fill, 0.6, base, 0.4, 0)
    hand = (f["mapping method"] == "manual").to_numpy() if "mapping method" in f.columns else np.zeros(len(f), bool)
    for i in range(len(f)):  # light ring separates overlapping marks
        cv2.circle(base, (int(round(px[i])), int(round(py[i]))), int(round(rad[i])), (255, 255, 255), max(1, lw), cv2.LINE_AA)
        if hand[i]:  # placed by hand by a reviewer: dashed dark ring
            _dashed_circle(base, (int(round(px[i])), int(round(py[i]))), int(round(rad[i])), bgr(INK), max(1, lw))
    if scanpath and len(f):
        step = max(1, int(np.ceil(len(f) / max_labels)))
        for i in list(range(0, len(f), step)) + [len(f) - 1]:
            label = str(int(ids[i]))
            fs = 0.42 * u0
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            org = (int(px[i] - tw / 2), int(py[i] + th / 2))
            cv2.putText(base, label, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(2, int(3 * u0)), cv2.LINE_AA)
            cv2.putText(base, label, org, cv2.FONT_HERSHEY_SIMPLEX, fs, bgr(INK), 1, cv2.LINE_AA)

    n_all = len(mapped_fixations)
    title = "Scanpath" if scanpath else "Fixations"
    sub = f"{len(f)} of {n_all} fixations on the reference image, {dur.sum() / 1000:.1f} s total"
    canvas, (ox, oy), u = _compose(base, title, sub, int(200 * u0))
    lx, ly = ox + w + int(28 * u), oy + int(30 * u)
    _text(canvas, "Fixation duration", (lx, ly), 0.5 * u, INK_SECONDARY)
    ly += int(20 * u)
    for d_ms in (100, 300, 900):
        r = int(round(np.clip(k * np.sqrt(d_ms), 4 * u0, 45 * u0)))
        cy = ly + r + int(8 * u)
        cv2.circle(canvas, (lx + int(30 * u), cy), r, bgr(SERIES_1), -1, cv2.LINE_AA)
        _text(canvas, f"{d_ms} ms", (lx + int(66 * u), cy + int(5 * u)), 0.5 * u, INK)
        ly = cy + r + int(6 * u)
    if scanpath:
        ly += int(26 * u)
        cv2.line(canvas, (lx, ly), (lx + int(40 * u), ly), bgr(SERIES_1_DARK), lw, cv2.LINE_AA)
        _text(canvas, "next fixation", (lx + int(48 * u), ly + int(5 * u)), 0.45 * u, INK)
        ly += int(26 * u)
        for j in range(0, 4, 2):
            cv2.line(canvas, (lx + int(10 * u * j), ly), (lx + int(10 * u * (j + 1)), ly), bgr(SERIES_1_DARK), max(1, lw - 1), cv2.LINE_AA)
        _text(canvas, "fixations between", (lx + int(48 * u), ly + int(5 * u)), 0.45 * u, INK)
        _text(canvas, "not on reference", (lx + int(48 * u), ly + int(23 * u)), 0.45 * u, INK)
        ly += int(50 * u)
        _text(canvas, "labels: fixation id", (lx, ly), 0.45 * u, INK_SECONDARY)
    if hand.any():
        ly += int(36 * u)
        r = int(round(12 * u))
        _dashed_circle(canvas, (lx + int(30 * u), ly), r, bgr(INK), max(1, lw))
        _text(canvas, "placed by hand", (lx + int(66 * u), ly - int(4 * u)), 0.45 * u, INK)
        _text(canvas, f"({int(hand.sum())}, see corrections.csv)", (lx + int(66 * u), ly + int(14 * u)), 0.42 * u, INK_SECONDARY)
    return canvas


def _dashed_circle(img: np.ndarray, centre: tuple[int, int], r: int, colour, thickness: int) -> None:
    for a in range(0, 360, 30):
        cv2.ellipse(img, centre, (r, r), 0, a, a + 18, colour, thickness, cv2.LINE_AA)
