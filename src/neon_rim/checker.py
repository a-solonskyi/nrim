"""Reference image checker: can this image be found in Neon scene video, and if not, why?

Per image (development plan item 7):

* resolution;
* SIFT features (the mapper's own :class:`ReferenceModel`) and their spread: a texture map marks
  areas with almost no features, which cannot be detected;
* sharpness: variance of the Laplacian on the textured areas;
* repetitiveness: share of details whose correct match is lost to the ratio test because another
  place in the same image looks almost the same (rows of identical products);
* empty or transparent border;
* simulated detectability: the synthetic Neon renderer (:mod:`neon_rim.synthetic`) places the image
  at several sizes and viewing angles into a Neon-like scene (lens distortion, noise, cluttered
  background) and the mapper's localizer must find it there.

Result: traffic light ``good`` / ``risky`` / ``unlikely`` with concrete advice. The thresholds are
fixed a priori (constants below, see ``docs/testing.md`` 1h); they were not fitted to real outcomes.
The simulation is optimistic: flat, evenly lit target, no reflections, no motion blur.
"""

from __future__ import annotations

import html
import math
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import __version__
from .config import LocalizerConfig
from .localization import FrameLocalizer, ReferenceModel, _root_sift, apply_homography

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}  # same as batch.py (screening)
GOOD, RISKY, UNLIKELY = "good", "risky", "unlikely"

# simulated views: long side of the image as a share of the scene frame width (frontal), and
# viewing angles (degrees from frontal, horizontal) at ANGLE_SIZE
SIZES = (0.5, 0.3, 0.2, 0.12, 0.08, 0.05)
ANGLES = (30, 45, 60, 70)
ANGLE_SIZE = 0.3
# traffic-light thresholds (a priori; see module docstring)
GOOD_MAX_SIZE = 0.12  # good: found down to 12 % of the frame width ...
GOOD_MIN_ANGLE = 45  # ... and up to 45 deg
RISKY_MAX_SIZE = 0.3  # found only at sizes > 30 %, or never: unlikely
MIN_LONG_SIDE = 800  # px
MIN_FEATURES = 100  # 4x the 25 inliers a frame needs
PLAIN_CELL_FEATURES = 3  # a texture-map cell with fewer features counts as plain
MAX_PLAIN_SHARE = 0.5
MIN_SHARPNESS = 100.0  # variance of the Laplacian (textured areas, working size); synthetic poster: >1000 sharp
MAX_REPEATED_SHARE = 0.2  # risky above
UNLIKELY_REPEATED_SHARE = 0.5
MAX_BORDER_SHARE = 0.1

_SIM_LOCK = threading.Lock()


@dataclass
class ReferenceCheck:
    name: str
    path: Path | None = None
    rating: str = UNLIKELY
    width: int = 0
    height: int = 0
    n_features: int = 0
    plain_share: float = math.nan  # share of texture-map cells with < PLAIN_CELL_FEATURES features
    sharpness: float = math.nan  # variance of the Laplacian on textured areas (working size)
    repeated_share: float = math.nan
    border_share: float = math.nan  # empty (uniform) or transparent border, share of the image area
    min_size: float | None = None  # smallest simulated size (share of frame width) found frontally; None: never
    max_angle: int | None = None  # largest simulated viewing angle found at ANGLE_SIZE; None: not even frontally
    views: list = field(default_factory=list)  # (size, angle_deg, found)
    advice: list = field(default_factory=list)
    error: str = ""
    texture_map: np.ndarray | None = None  # BGR, plain areas tinted red

    def detectability(self) -> str:
        if self.error:
            return self.error
        if self.min_size is None:
            return "not found in any simulated view (even large and frontal)"
        angle = f"{self.max_angle} deg" if self.max_angle else "frontal views only"
        return f"detectable down to {100 * self.min_size:.0f} % of frame width and {angle} viewing angle"

    def summary(self) -> str:
        return f"{self.rating.upper()}: {self.detectability()}"


# ------------------------------------------------------------------ single checks
def _cells(h: int, w: int, n_long: int = 12) -> tuple[int, int]:
    s = n_long / max(h, w)
    return max(1, round(h * s)), max(1, round(w * s))


def _texture(model: ReferenceModel) -> tuple[float, np.ndarray]:
    """Share of plain cells and a texture map (reference image, plain cells red)."""
    h, w = model.height, model.width
    rows, cols = _cells(h, w)
    pts = model.points
    counts = np.histogram2d(pts[:, 1], pts[:, 0], bins=(rows, cols), range=((-0.5, h - 0.5), (-0.5, w - 0.5)))[0] if len(pts) else np.zeros((rows, cols))
    plain = counts < PLAIN_CELL_FEATURES
    s = min(1.0, 480 / max(h, w))
    img = cv2.resize(model.image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else model.image.copy()
    mh, mw = img.shape[:2]
    mask = cv2.resize(plain.astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST).astype(bool)
    grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    out = cv2.addWeighted(img, 0.5, grey, 0.5, 40)
    out[mask] = (0.45 * out[mask] + 0.55 * np.array([40, 40, 220])).astype(np.uint8)
    for x, y in pts * s:
        cv2.circle(out, (int(x), int(y)), 1, (40, 140, 20), -1)
    return float(plain.mean()), out


def _working_gray(model: ReferenceModel) -> np.ndarray:
    gray = cv2.cvtColor(model.image, cv2.COLOR_BGR2GRAY)
    if model.scale < 1:
        gray = cv2.resize(gray, None, fx=model.scale, fy=model.scale, interpolation=cv2.INTER_AREA)
    return gray


def _sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian over 16-px blocks with texture (grey SD > 6), so plain areas do not count."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    b = 16
    h, w = (gray.shape[0] // b) * b, (gray.shape[1] // b) * b
    if h == 0 or w == 0:
        return math.nan
    blocks = gray[:h, :w].astype(np.float64).reshape(h // b, b, w // b, b)
    textured = blocks.std(axis=(1, 3)) > 6
    if not textured.any():
        return math.nan
    lb = lap[:h, :w].reshape(h // b, b, w // b, b).transpose(0, 2, 1, 3)[textured]
    return float(lb.var())


def _repeated_share(model: ReferenceModel, gray: np.ndarray) -> float:
    """Share of details whose correct match loses the ratio test to a look-alike elsewhere in the image.

    A test view is made from the image itself (60 % size, rotated 8 deg, noise), so the correct
    reference position of every test feature is known.
    """
    if model.n_features < 20:
        return math.nan
    h, w = gray.shape
    A = cv2.getRotationMatrix2D((w / 2, h / 2), 8, 0.6)
    view = cv2.warpAffine(gray, A, (w, h), flags=cv2.INTER_AREA, borderValue=128)
    view = np.clip(view + np.random.default_rng(0).normal(0, 2.0, view.shape), 0, 255).astype(np.uint8)
    kps, desc = cv2.SIFT_create(nfeatures=model.cfg.max_scene_features).detectAndCompute(view, None)
    if desc is None or len(kps) < 20:
        return math.nan
    desc = _root_sift(desc) if model.cfg.root_sift else desc
    pts = cv2.KeyPoint_convert(kps).astype(np.float64)
    true = apply_homography(np.linalg.inv(np.vstack([A, [0, 0, 1]])), pts)[0] / model.scale  # original ref px
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc.astype(np.float32), model.desc.astype(np.float32), k=2)
    tol = 4.0 / model.scale  # 4 working px
    apart = 0.02 * max(model.width, model.height)
    n_true = n_lost = 0
    for i, m in enumerate(knn):
        if len(m) < 2:
            continue
        p1, p2 = model.points[m[0].trainIdx], model.points[m[1].trainIdx]
        if np.hypot(*(p1 - true[i])) > tol:  # best candidate is not the correct place: not counted
            continue
        n_true += 1
        if m[0].distance > model.cfg.ratio_test * m[1].distance and np.hypot(*(p1 - p2)) > apart:
            n_lost += 1
    return n_lost / n_true if n_true >= 20 else math.nan


def _border_share(gray: np.ndarray, alpha: np.ndarray | None) -> float:
    """Share of the image covered by a uniform frame (rows/columns from the edges with grey SD < 3) or transparency."""
    h, w = gray.shape
    g = gray.astype(np.float32)
    row_flat, col_flat = g.std(axis=1) < 3, g.std(axis=0) < 3

    def run(flags: np.ndarray) -> int:
        nz = np.flatnonzero(~flags)
        return len(flags) if len(nz) == 0 else int(nz[0])

    top, bottom = run(row_flat), run(row_flat[::-1])
    left, right = run(col_flat), run(col_flat[::-1])
    inner = max(0, h - top - bottom) * max(0, w - left - right)
    share = 1 - inner / (h * w)
    if alpha is not None:
        share = max(share, float((alpha < 128).mean()))
    return float(share)


@lru_cache(maxsize=1)
def _scene():
    from .synthetic import Scenario, SyntheticScene, make_background_image  # noqa: PLC0415

    # static views: no motion blur, constant exposure; sensor noise and vignetting as in the test recordings
    sc = Scenario(name="reference_check", exposure_ms=0.0, gain_variation=0.0)
    return SyntheticScene(sc, reference=np.zeros((8, 8, 3), np.uint8), background=make_background_image(seed=1))


def _simulate(image: np.ndarray, cfg: LocalizerConfig) -> list[tuple[float, int, bool]]:
    """Render the image into Neon-like views and localize it with the mapper's localizer."""
    views = [(s, 0) for s in SIZES] + [(ANGLE_SIZE, a) for a in ANGLES]
    out = []
    with _SIM_LOCK:  # one shared renderer (its camera set-up takes ~2 s)
        scene = _scene()
        scene.set_reference(image)
        scene._rng = np.random.default_rng(0)  # same noise for every image, independent of the order
        model = ReferenceModel(image, cfg)
        loc = FrameLocalizer(model, scene.cam, cfg)
        fx, frame_w = scene.cam.K[0, 0], scene.cam.width
        long_m = scene.sc.ref_width_m * max(image.shape[:2]) / image.shape[1]
        corners = model.corners()
        for size, angle in views:
            scene.set_static_view(fx * long_m / (size * frame_w), angle)
            res = loc.localize(scene.render(0.0))
            found = False
            if res.localized:
                est = apply_homography(np.linalg.inv(res.H_scene_to_ref), corners)[0]
                truth = apply_homography(scene.H_ref_to_undistorted(0.0), corners)[0]
                found = bool(np.nanmax(np.linalg.norm(est - truth, axis=1)) < 0.05 * size * frame_w)
            out.append((size, angle, found))
    return out


# ------------------------------------------------------------------ rating
def _rate(r: ReferenceCheck) -> None:
    risky, unlikely, adv = False, False, []
    r.min_size = None
    for s, a, f in r.views:  # frontal views, largest first: smallest size before the first miss
        if a == 0 and s in SIZES:
            if not f:
                break
            r.min_size = s
    angled = [(a, f) for s, a, f in r.views if s == ANGLE_SIZE]  # includes the frontal view at ANGLE_SIZE
    r.max_angle = None
    for a, f in sorted(angled):
        if not f:
            break
        r.max_angle = a
    if r.min_size is None or r.min_size > RISKY_MAX_SIZE:
        unlikely = True
        adv.append("Not found in the simulation even when large and seen from the front." if r.min_size is None else
                   f"Found in the simulation only when it fills {100 * r.min_size:.0f} % of the frame width or more.")
    elif r.min_size > GOOD_MAX_SIZE:
        risky = True
        adv.append(f"Found in the simulation only down to {100 * r.min_size:.0f} % of the frame width: it will be found only "
                   "when the participant is close to the target.")
    if r.max_angle is not None and r.max_angle < GOOD_MIN_ANGLE:
        risky = True
        adv.append(f"Found in the simulation only up to {r.max_angle} deg viewing angle: views from the side will be missed.")
    if r.n_features < MIN_FEATURES:
        unlikely = True
        adv.append(f"Only {r.n_features} image features (at least {MIN_FEATURES} needed): the image has too little detail.")
    if max(r.width, r.height) < MIN_LONG_SIDE:
        risky = True
        adv.append(f"Low resolution ({r.width} x {r.height} px): use at least 1000 px on the long side "
                   "(the print file, or a closer photo).")
    if r.plain_share > MAX_PLAIN_SHARE:
        risky = True
        adv.append(f"{100 * r.plain_share:.0f} % of the image is too plain to detect (red in the texture map): crop to the "
                   "part with print detail (label, logo, text), or choose a more detailed target.")
    if r.sharpness < MIN_SHARPNESS:
        risky = True
        adv.append(f"The image looks blurred (sharpness {r.sharpness:.0f}, below {MIN_SHARPNESS:.0f}): photograph it again in focus, "
                   "or use the print file.")
    if r.repeated_share > MAX_REPEATED_SHARE:
        unlikely |= r.repeated_share > UNLIKELY_REPEATED_SHARE
        risky = True
        adv.append(f"{100 * r.repeated_share:.0f} % of the details repeat elsewhere in the image (e.g. a row of identical products): "
                   "crop to a unique part, such as one product with its price label.")
    if r.border_share > MAX_BORDER_SHARE:
        risky = True
        adv.append(f"{100 * r.border_share:.0f} % of the image is an empty or transparent border: crop it away so that the image "
                   "shows only the target.")
    if risky or unlikely:
        adv.append("Photograph the target frontally, flat and whole, in the same lighting as in the store (no flash reflections).")
    r.rating = UNLIKELY if unlikely else RISKY if risky else GOOD
    r.advice = adv


def check_image(image: np.ndarray, name: str = "reference", cfg: LocalizerConfig | None = None,
                alpha: np.ndarray | None = None, path: Path | None = None) -> ReferenceCheck:
    """Check one reference image (BGR uint8). ``alpha``: transparency channel, if the file had one."""
    cfg = cfg or LocalizerConfig()
    model = ReferenceModel(image, cfg, name=name)
    gray = _working_gray(model)
    r = ReferenceCheck(name=name, path=path, width=model.width, height=model.height, n_features=model.n_features)
    r.plain_share, r.texture_map = _texture(model)
    r.sharpness = _sharpness(gray)
    r.repeated_share = _repeated_share(model, gray)
    r.border_share = _border_share(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image, alpha)
    r.views = _simulate(model.image, cfg)
    _rate(r)
    return r


def check_file(path: str | Path, cfg: LocalizerConfig | None = None) -> ReferenceCheck:
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)  # robust to non-ASCII paths on Windows
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)  # what the mapper sees (ReferenceModel.from_file)
    if img is None:
        return ReferenceCheck(name=path.name, path=path, error="could not read the image file", advice=["Use a PNG or JPEG file."])
    raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    alpha = raw[:, :, 3] if raw is not None and raw.ndim == 3 and raw.shape[2] == 4 else None
    if alpha is not None and alpha.dtype != np.uint8:
        alpha = (alpha / 257).astype(np.uint8)
    return check_image(img, path.name, cfg, alpha, path)


def check_folder(folder: str | Path, cfg: LocalizerConfig | None = None,
                 progress: Callable[[str, float], None] | None = None) -> list[ReferenceCheck]:
    files = sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith("."))
    if not files:
        raise ValueError(f"no images ({', '.join(sorted(IMAGE_SUFFIXES))}) found in {folder}")
    out = []
    for i, f in enumerate(files):
        if progress:
            progress("checking reference images", i / len(files))
        out.append(check_file(f, cfg))
    if progress:
        progress("checking reference images", 1.0)
    return out


# ------------------------------------------------------------------ HTML report
_EXTRA_CSS = """
.light{display:inline-block;padding:1px 10px;border-radius:999px;font-size:12px;font-weight:600;color:#fff}
.good{background:#0b7a0b}.risky{background:#9a6200}.unlikely{background:#c02626}
.card ul{margin:8px 0 0;padding-left:20px;color:var(--ink2)}
"""


def write_html(results: list[ReferenceCheck], out_path: str | Path, folder: str | Path | None = None,
               cfg: LocalizerConfig | None = None) -> Path:
    """One self-contained HTML page for all checked images."""
    from .batch import _CSS, _thumb  # noqa: PLC0415 - same look as the screening report

    cfg = cfg or LocalizerConfig()
    e = html.escape
    n = {k: sum(r.rating == k for r in results) for k in (GOOD, RISKY, UNLIKELY)}

    def pct(x: float) -> str:
        return "" if x != x else f"{100 * x:.0f}"

    head = (f"<h1>Reference image check</h1><p class='sub'>{e(str(folder or ''))} &middot; {len(results)} images &middot; "
            f"<span class='light good'>good</span> {n[GOOD]} &middot; <span class='light risky'>risky</span> {n[RISKY]} &middot; "
            f"<span class='light unlikely'>unlikely</span> {n[UNLIKELY]}</p>")
    note = ("<div class='note'><b>How to read this.</b> Each image was rendered into simulated Neon scene frames "
            f"(long side {', '.join(f'{100 * s:.0f}' for s in SIZES)} % of the frame width, frontal; and "
            f"{', '.join(str(a) for a in ANGLES)} deg from the side at {100 * ANGLE_SIZE:.0f} %) and searched with the mapper's "
            "own localizer. <b>good</b>: found down to "
            f"{100 * GOOD_MAX_SIZE:.0f} % and up to {GOOD_MIN_ANGLE} deg, and no other problem; <b>unlikely</b>: not found below "
            f"{100 * RISKY_MAX_SIZE:.0f} %, too little detail, or mostly repeated detail; <b>risky</b>: everything in between. "
            "The simulation is optimistic (flat, evenly lit, no reflections or motion blur): a good image can still fail in a "
            "real store, and 3D objects (bottles, packs seen from the side) are not detected reliably. A photo of a whole "
            "shelf, display or fridge is judged as if it were a flat poster: it can be rated good and still not be found "
            "(real study, 40 such photos: all rated good, 9 found; docs/testing.md 1h). The texture map shows "
            "image features as green dots and areas too plain to detect in red.</div>")
    cols = ("image", "traffic light", "smallest size found [% of frame width]", "max. angle found [deg]", "features",
            "plain area [%]", "sharpness", "repeated detail [%]", "empty border [%]", "size [px]")
    rows = []
    for r in results:
        cells = (e(r.name), f"<span class='light {r.rating}'>{r.rating}</span>",
                 "-" if r.min_size is None else f"{100 * r.min_size:.0f}", "-" if r.max_angle is None else str(r.max_angle),
                 str(r.n_features), pct(r.plain_share), "" if r.sharpness != r.sharpness else f"{r.sharpness:.0f}",
                 pct(r.repeated_share), pct(r.border_share), f"{r.width} x {r.height}")
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    table = (f"<h2>Overview</h2><div class='wrap'><table><thead><tr>{''.join(f'<th>{c}</th>' for c in cols)}</tr></thead>"
             f"<tbody>{''.join(rows)}</tbody></table></div>")
    cards = []
    for r in results:
        imgs = ""
        if r.texture_map is not None:
            src = cv2.imdecode(np.fromfile(str(r.path), np.uint8), cv2.IMREAD_COLOR) if r.path else None
            imgs = ("<div class='imgs'>" + (f"<figure><img alt='reference image' src='{_thumb(src, 420)}'><figcaption>Reference image"
                    "</figcaption></figure>" if src is not None else "") +
                    f"<figure><img alt='texture map' src='{_thumb(r.texture_map, 420)}'><figcaption>Texture map: green = features, "
                    "red = too plain to detect</figcaption></figure></div>")
        advice = "".join(f"<li>{e(a)}</li>" for a in r.advice) or "<li>No problems found.</li>"
        cards.append(f"<div class='card'><h3>{e(r.name)} <span class='light {r.rating}'>{r.rating}</span></h3>"
                     f"<div class='stats'>{e(r.detectability())}</div><ul>{advice}</ul>{imgs}</div>")
    footer = (f"<h2>Settings</h2><p class='stats'>neon-rim {e(__version__)}; analysis resolution of the simulated frames "
              f"{100 * cfg.scene_scale:.0f} %; created {datetime.now(timezone.utc).isoformat(timespec='seconds')}.</p>")
    page = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Reference image check</title><style>{_CSS}{_EXTRA_CSS}</style></head><body><main>"
            f"{head}{note}{table}<h2>Images</h2>{''.join(cards)}{footer}</main></body></html>")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return out_path
