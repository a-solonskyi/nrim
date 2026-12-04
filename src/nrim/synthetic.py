"""Synthetic Neon recordings with exact ground truth.

No physical Neon recording with a known reference image and independently measured
gaze targets is available for automated testing, so the test-suite and the
benchmarks use recordings rendered from a known geometric model:

* a planar reference image of known physical size is viewed by a moving pinhole
  camera with Neon-like intrinsics and the full 8-coefficient lens distortion;
* the camera pose is a continuous function of time, so gaze samples (200 Hz) that
  fall *between* scene frames (30 Hz) are generated from the pose at their own
  timestamp. The frame/gaze synchronisation error of a real recording is therefore
  present in the data and can be measured;
* for every gaze sample the exact reference-image coordinate is stored, together
  with whether the sample lies on the reference image and whether it is covered by
  an occluding object.

The recordings are written in the same on-disk formats as real data: the Pupil
Cloud "Timeseries Data + Scene Video" CSV format and, optionally, the native
recording format read by ``pupil-labs-neon-recording`` / Neon Player.

Rendering includes background clutter, optional parallax (background behind the
reference plane), an occluder, exposure changes, motion blur, vignetting, sensor
noise and video compression. It does *not* model rolling shutter, auto-exposure
dynamics, specular reflections, or non-planar/deformable targets.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .camera import CameraModel

EPOCH_NS = 1_760_000_000_000_000_000  # arbitrary UTC start (ns), similar magnitude to real data

_WORDS = (
    "FRESH NATURAL ORGANIC CRISP ROAST PREMIUM CLASSIC ORIGINAL GOLD SELECT "
    "ARABICA BLEND SMOOTH RICH DAILY CHOICE VALUE PACK NEW BEST TASTE PURE "
    "HARVEST MORNING ENERGY ZERO LIGHT EXTRA SUPER DELUXE FAMILY SIZE"
).split()


# --------------------------------------------------------------------------- images
def _rand_color(rng: np.random.Generator, lo: int = 30, hi: int = 235) -> tuple[int, int, int]:
    return tuple(int(v) for v in rng.integers(lo, hi, size=3))


def _noise_texture(rng: np.random.Generator, h: int, w: int, octaves: int = 5) -> np.ndarray:
    """Multi-scale value noise in [0, 1] (stand-in for photographic texture)."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        n = 4 * 2**o
        coarse = rng.random((max(2, n * h // max(h, w)), max(2, n * w // max(h, w)))).astype(np.float32)
        out += amp * cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= 0.55
    out /= total
    return np.clip(out, 0, 1)


def make_reference_image(
    seed: int = 0, width: int = 1200, height: int = 1600, style: str = "poster"
) -> np.ndarray:
    """Procedurally generated advertisement/packaging-like image (BGR, uint8).

    Styles:
        ``poster``: text blocks, logo shapes, a textured "product photo", a barcode.
        ``low_texture``: nearly uniform colour with one small logo (hard case).
        ``repetitive``: a grid of identical elements (ambiguous case).
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), np.uint8)

    if style == "low_texture":
        img[:] = _rand_color(rng, 150, 220)
        c = (width // 2, height // 3)
        cv2.circle(img, c, width // 10, _rand_color(rng, 20, 120), -1, cv2.LINE_AA)
        cv2.putText(img, "BRAND", (width // 2 - width // 8, height // 3 + width // 5),
                    cv2.FONT_HERSHEY_DUPLEX, width / 600, (40, 40, 40), 2, cv2.LINE_AA)
        return img

    if style == "repetitive":
        img[:] = (235, 235, 230)
        tile = make_reference_image(seed + 1000, 200, 200, "poster")
        for y in range(0, height - 199, 200):
            for x in range(0, width - 199, 200):
                img[y:y + 200, x:x + 200] = tile
        return img

    # --- poster / packaging
    base1, base2 = np.array(_rand_color(rng, 60, 230)), np.array(_rand_color(rng, 60, 230))
    ramp = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
    img[:] = (base1 * (1 - ramp) + base2 * ramp).astype(np.uint8)

    # header band with brand name
    band_h = height // 6
    cv2.rectangle(img, (0, 0), (width, band_h), _rand_color(rng, 10, 90), -1)
    brand = "".join(rng.choice(list("ABCDEFGHKLMNPRSTVXZ"), size=5))
    fs = width / 260
    (tw, th), _ = cv2.getTextSize(brand, cv2.FONT_HERSHEY_TRIPLEX, fs, 6)
    cv2.putText(img, brand, ((width - tw) // 2, (band_h + th) // 2), cv2.FONT_HERSHEY_TRIPLEX,
                fs, (245, 245, 245), 6, cv2.LINE_AA)

    # textured "product photo"
    ph, pw = int(height * 0.36), int(width * 0.8)
    py, px = int(height * 0.2), (width - pw) // 2
    tex = np.dstack([_noise_texture(rng, ph, pw) for _ in range(3)])
    tint = np.array(_rand_color(rng, 80, 255), np.float32) / 255
    photo = (255 * np.clip(tex * tint * 1.4, 0, 1)).astype(np.uint8)
    for _ in range(14):  # blobs / "objects" in the photo
        c = (int(rng.integers(0, pw)), int(rng.integers(0, ph)))
        ax = (int(rng.integers(pw // 30, pw // 8)), int(rng.integers(ph // 30, ph // 8)))
        cv2.ellipse(photo, c, ax, float(rng.uniform(0, 180)), 0, 360, _rand_color(rng), -1, cv2.LINE_AA)
        cv2.ellipse(photo, c, ax, float(rng.uniform(0, 180)), 0, 360, _rand_color(rng, 0, 80), 2, cv2.LINE_AA)
    img[py:py + ph, px:px + pw] = photo
    cv2.rectangle(img, (px, py), (px + pw, py + ph), (250, 250, 250), 5)

    # claim lines
    y = py + ph + height // 14
    fonts = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX,
             cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_SCRIPT_COMPLEX]
    for i in range(4):
        text = " ".join(rng.choice(_WORDS, size=int(rng.integers(2, 4))))
        fs = width / rng.uniform(520, 900)
        font = fonts[int(rng.integers(0, len(fonts)))]
        (tw, th), _ = cv2.getTextSize(text, font, fs, 2)
        x = int(rng.integers(width // 20, max(width // 20 + 1, width - tw - width // 20)))
        cv2.putText(img, text, (x, y), font, fs, _rand_color(rng, 0, 70), 3 if i == 0 else 2, cv2.LINE_AA)
        y += int(th * 1.9)

    # logo shapes
    for _ in range(6):
        c = (int(rng.integers(width // 10, width * 9 // 10)), int(rng.integers(int(height * 0.62), int(height * 0.9))))
        r = int(rng.integers(width // 40, width // 14))
        kind = int(rng.integers(0, 3))
        col = _rand_color(rng)
        if kind == 0:
            cv2.circle(img, c, r, col, -1, cv2.LINE_AA)
            cv2.circle(img, c, r // 2, _rand_color(rng), -1, cv2.LINE_AA)
        elif kind == 1:
            n = int(rng.integers(3, 8))
            ang = rng.uniform(0, 2 * np.pi) + np.arange(n) * 2 * np.pi / n
            pts = np.stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)], 1).astype(np.int32)
            cv2.fillPoly(img, [pts], col, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (c[0] - r, c[1] - r // 2), (c[0] + r, c[1] + r // 2), col, -1)
            cv2.putText(img, str(int(rng.integers(10, 99))) + "%", (c[0] - r + 4, c[1] + r // 4),
                        cv2.FONT_HERSHEY_DUPLEX, r / 45, (255, 255, 255), 2, cv2.LINE_AA)

    # barcode
    bx, by, bw, bh = int(width * 0.62), int(height * 0.9), int(width * 0.3), int(height * 0.07)
    cv2.rectangle(img, (bx - 8, by - 8), (bx + bw + 8, by + bh + 8), (255, 255, 255), -1)
    x = bx
    while x < bx + bw:
        w_bar = int(rng.integers(2, 7))
        if rng.random() < 0.55:
            cv2.rectangle(img, (x, by), (min(x + w_bar, bx + bw), by + bh), (0, 0, 0), -1)
        x += w_bar
    # fine print
    fp = " ".join(rng.choice(_WORDS, size=7)).lower()
    cv2.putText(img, fp, (width // 20, int(height * 0.97)), cv2.FONT_HERSHEY_SIMPLEX, width / 1700,
                (30, 30, 30), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (width - 1, height - 1), (20, 20, 20), 6)
    return img


def make_background_image(seed: int = 1, width: int = 3200, height: int = 2400, n_distractors: int = 10) -> np.ndarray:
    """Cluttered wall: texture, shelves lines, and distractor posters (never the reference)."""
    rng = np.random.default_rng(seed)
    tex = _noise_texture(rng, height, width, octaves=6)
    img = (np.dstack([tex * 70 + 120, tex * 60 + 125, tex * 55 + 130])).astype(np.uint8)
    for y in range(height // 6, height, height // 5):  # shelf edges
        cv2.rectangle(img, (0, y), (width, y + 18), (70, 80, 95), -1)
    for i in range(n_distractors):
        w = int(rng.integers(width // 14, width // 7))
        h = int(w * rng.uniform(0.9, 1.6))
        x = int(rng.integers(0, width - w))
        y = int(rng.integers(0, height - h))
        poster = make_reference_image(seed * 7919 + 13 * i + 5, 300, int(300 * h / w), "poster")
        img[y:y + h, x:x + w] = cv2.resize(poster, (w, h), interpolation=cv2.INTER_AREA)
    return img


# -------------------------------------------------------------------------- scenario
@dataclass
class Scenario:
    """Parameters of one synthetic recording. All randomness derives from ``seed``."""

    name: str = "default"
    seed: int = 0
    duration_s: float = 8.0
    fps: float = 30.0
    gaze_rate_hz: float = 200.0
    frame_size: tuple[int, int] = (1600, 1200)
    ref_style: str = "poster"
    ref_size: tuple[int, int] = (1200, 1600)  # (width, height) px
    ref_width_m: float = 0.42  # physical width of the reference (A2-like poster)
    # camera trajectory (smooth pseudo-random motion around a nominal view)
    distance_m: tuple[float, float] = (0.7, 1.4)
    azimuth_deg: float = 30.0  # amplitude of horizontal viewpoint change
    elevation_deg: float = 15.0
    roll_deg: float = 8.0
    lookat_jitter_m: float = 0.12  # how far the optical axis wanders from the poster centre
    motion_speed: float = 1.0  # multiplies all trajectory frequencies
    look_away: list[tuple[float, float]] = field(default_factory=list)  # [(t_start, t_end)] seconds
    # quick head turns [(t_start s, duration s, yaw deg)]: the view turns by yaw with a smooth (cosine) profile and
    # stays turned (peak speed pi/2 * yaw / duration); motion blur during the turn makes detection fail briefly
    head_turns: list[tuple[float, float, float]] = field(default_factory=list)
    # scene content
    background_depth_m: float = 0.0  # >0: wall behind the reference plane (parallax)
    with_reference: bool = True  # False: reference never appears (negative control)
    occluder: list[tuple[float, float]] = field(default_factory=list)  # intervals with an occluding object
    occluder_radius_frac: float = 0.3  # occluder radius relative to the reference's apparent width
    gaze_on_occluder: bool = True  # fixations starting while the occluder is present target it
    # image formation
    exposure_ms: float = 6.0  # motion blur integration time
    noise_sigma: float = 2.5
    gain_variation: float = 0.25  # +/- relative exposure change over time
    vignetting: float = 0.25
    # gaze behaviour
    gaze_noise_px: float = 0.0  # measurement noise added to scene gaze (0 = exact geometry)
    p_fixation_on_reference: float = 0.8
    target_region: tuple[float, float, float, float] = (0.04, 0.04, 0.96, 0.96)  # (x0, y0, x1, y1) fractions of the reference: where fixations on it land
    timestamp_jitter_ms: float = 0.2
    camera: CameraModel | None = None  # default: typical Neon intrinsics

    def camera_model(self) -> CameraModel:
        return self.camera or CameraModel.neon_typical(*self.frame_size)


class _Trajectory:
    """Continuous-time camera pose (world->camera) as smooth sums of sinusoids."""

    def __init__(self, sc: Scenario):
        rng = np.random.default_rng(sc.seed + 101)
        self.sc = sc

        def wave(n: int = 3, f_lo: float = 0.08, f_hi: float = 0.45):
            return (rng.uniform(f_lo, f_hi, n) * sc.motion_speed, rng.uniform(0, 2 * np.pi, n), rng.dirichlet(np.ones(n)))

        self._w = {k: wave() for k in ("az", "el", "roll", "dist", "lx", "ly")}

    def _s(self, key: str, t: np.ndarray | float) -> np.ndarray:
        f, p, a = self._w[key]
        t = np.asarray(t, dtype=np.float64)[..., None]
        return np.sum(a * np.sin(2 * np.pi * f * t + p), axis=-1)  # in [-1, 1]

    def _away(self, t: float) -> float:
        """Smooth 0..1 weight of 'looking away' at time t."""
        w = 0.0
        for a, b in self.sc.look_away:
            ramp = 0.35
            w = max(w, float(np.clip(min((t - a) / ramp, (b - t) / ramp), 0, 1)))
        return w

    def pose(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (R, tvec): X_cam = R @ X_world + tvec. World: x right, y down, z into the wall."""
        sc = self.sc
        az = math.radians(sc.azimuth_deg) * float(self._s("az", t))
        el = math.radians(sc.elevation_deg) * float(self._s("el", t))
        roll = math.radians(sc.roll_deg) * float(self._s("roll", t))
        d = sc.distance_m[0] + (sc.distance_m[1] - sc.distance_m[0]) * 0.5 * (1 + float(self._s("dist", t)))
        C = np.array([d * math.sin(az) * math.cos(el), d * math.sin(el), -d * math.cos(az) * math.cos(el)])
        L = np.array([sc.lookat_jitter_m * float(self._s("lx", t)), sc.lookat_jitter_m * float(self._s("ly", t)), 0.0])
        away = self._away(t)
        if away > 0:  # turn the head far to the side
            L = L + away * np.array([2.2 * d, 0.3 * d, 0.0])
        R, tv = look_at_pose(C, L, roll)
        yaw = sum(math.radians(deg) * (0.5 - 0.5 * math.cos(math.pi * min(1.0, (t - a) / dur)))
                  for a, dur, deg in sc.head_turns if t > a)
        if yaw:  # rotation about the camera's vertical axis; the camera centre stays where it is
            c, s = math.cos(yaw), math.sin(yaw)
            R = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]) @ R
            tv = -R @ C
        return R, tv


def look_at_pose(C: np.ndarray, L: np.ndarray, roll: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Camera at C looking at L (world coordinates, see _Trajectory.pose), rolled by ``roll`` rad: (R, tvec)."""
    z = L - C
    z /= np.linalg.norm(z)
    x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    cr, sr = math.cos(roll), math.sin(roll)
    x, y = cr * x + sr * y, -sr * x + cr * y
    R = np.stack([x, y, z])
    return R, -R @ C


class _StaticPose:
    def __init__(self, R: np.ndarray, tv: np.ndarray):
        self._pose = (R, tv)

    def pose(self, t: float) -> tuple[np.ndarray, np.ndarray]:  # noqa: ARG002
        return self._pose


class SyntheticScene:
    """Geometry + renderer for one scenario."""

    def __init__(self, sc: Scenario, reference: np.ndarray | None = None, background: np.ndarray | None = None):
        self.sc = sc
        self.cam = sc.camera_model()
        self.traj = _Trajectory(sc)
        self.set_reference(reference if reference is not None else make_reference_image(sc.seed, *sc.ref_size, sc.ref_style))
        self.background = background if background is not None else make_background_image(sc.seed + 1)
        bg_w_m = 4.5
        sb = bg_w_m / self.background.shape[1]
        self.A_bg = np.array([[sb, 0, -sb * self.background.shape[1] / 2], [0, sb, -sb * self.background.shape[0] / 2], [0, 0, 1.0]])
        # normalised undistorted ray for every pixel of the (distorted) output frame
        W, H = self.cam.width, self.cam.height
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        und = self.cam.undistort_points(np.column_stack([gx.ravel(), gy.ravel()]))
        Kinv = np.linalg.inv(self.cam.K)
        rays = np.column_stack([und, np.ones(len(und))]) @ Kinv.T  # (N,3), z=1; NaN where not invertible
        self._ray_ok = np.isfinite(rays).all(axis=1)
        rays[~self._ray_ok] = 0.0
        self._rays = rays.astype(np.float32)
        rr = ((gx - W / 2) ** 2 + (gy - H / 2) ** 2) / ((W / 2) ** 2 + (H / 2) ** 2)
        self._vignette = (1 - sc.vignetting * rr).astype(np.float32)[..., None]
        self._rng = np.random.default_rng(sc.seed + 202)

    def set_reference(self, reference: np.ndarray) -> None:
        """(Re)place the reference image (``sc.ref_width_m`` wide); the camera set-up is reused."""
        self.reference = reference
        self.ref_h, self.ref_w = reference.shape[:2]
        s = self.sc.ref_width_m / self.ref_w  # metres per reference pixel
        self.A_ref = np.array([[s, 0, -s * self.ref_w / 2], [0, s, -s * self.ref_h / 2], [0, 0, 1.0]])
        # Area-averaged image pyramid for anti-aliased minification. INTER_AREA keeps the
        # pixel-area alignment x_level = (x + 0.5) * s - 0.5 that _warp_plane assumes
        # (cv2.pyrDown aligns pixel centres instead and would shift the texture).
        self._ref_pyr = [reference]
        for lvl in range(1, 5):
            size = (max(1, self.ref_w >> lvl), max(1, self.ref_h >> lvl))
            self._ref_pyr.append(cv2.resize(reference, size, interpolation=cv2.INTER_AREA))

    def set_static_view(self, distance_m: float, azimuth_deg: float = 0.0, elevation_deg: float = 0.0) -> None:
        """Replace the trajectory by a fixed camera aimed at the reference centre (no motion, no blur)."""
        az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
        C = distance_m * np.array([math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el)])
        self.traj = _StaticPose(*look_at_pose(C, np.zeros(3)))

    # ---- geometry
    def H_ref_to_undistorted(self, t: float) -> np.ndarray:
        """Exact homography: reference pixel -> undistorted scene pixel at time t."""
        R, tv = self.traj.pose(t)
        Hn = np.column_stack([R[:, 0], R[:, 1], tv])
        return self.cam.K @ Hn @ self.A_ref

    def project_ref_points(self, pts_ref: np.ndarray, t: float) -> np.ndarray:
        """Reference pixels -> distorted scene pixels via the full camera model."""
        R, tv = self.traj.pose(t)
        pts = np.asarray(pts_ref, dtype=np.float64).reshape(-1, 2)
        XY = (np.column_stack([pts, np.ones(len(pts))]) @ self.A_ref.T)[:, :2]
        X = np.column_stack([XY, np.zeros(len(pts))])
        Xc = X @ R.T + tv
        with np.errstate(divide="ignore", invalid="ignore"):
            und = np.column_stack([Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]]) * [self.cam.K[0, 0], self.cam.K[1, 1]] + self.cam.K[:2, 2]
        und[~(Xc[:, 2] > 1e-9)] = np.nan
        return self.cam.distort_points(und)

    def scene_to_ref(self, pts_scene: np.ndarray, t: float) -> np.ndarray:
        """Exact ground truth: distorted scene pixels -> reference pixels at time t.

        NaN where the viewing ray does not hit the reference plane in front of the camera.
        """
        pts = np.asarray(pts_scene, dtype=np.float64).reshape(-1, 2)
        und = self.cam.undistort_points(pts)
        Hinv = np.linalg.inv(self.H_ref_to_undistorted(t))
        q = np.column_stack([und, np.ones(len(und))]) @ Hinv.T
        ref = q[:, :2] / q[:, 2:3]
        # in-front test: depth of the plane point in the camera frame
        R, tv = self.traj.pose(t)
        XY = (np.column_stack([ref, np.ones(len(ref))]) @ self.A_ref.T)[:, :2]
        depth = XY @ R[2, :2] + tv[2]
        ref[~(depth > 0)] = np.nan
        return ref

    def occluder_centre_ref(self, t: float) -> np.ndarray:
        """Reference-plane point behind the occluder's centre at time t (reference px)."""
        return np.array([self.ref_w * (0.5 + 0.22 * math.sin(1.7 * t)), self.ref_h * (0.45 + 0.2 * math.cos(1.1 * t))])

    def occluder_active(self, t: float) -> bool:
        return any(a <= t <= b for a, b in self.sc.occluder)

    def occluder_state(self, t: float) -> tuple[np.ndarray, float] | None:
        """Image-space occluder (centre in distorted scene px, radius px) or None."""
        for a, b in self.sc.occluder:
            if a <= t <= b:
                centre_ref = self.occluder_centre_ref(t)[None]
                c = self.project_ref_points(centre_ref, t)[0]
                edge = self.project_ref_points(np.array([[0, self.ref_h / 2], [self.ref_w, self.ref_h / 2]]), t)
                radius = self.sc.occluder_radius_frac * float(np.linalg.norm(edge[1] - edge[0]))
                return c, radius
        return None

    def visible_fraction(self, t: float) -> float:
        """Fraction of the reference area that lies inside the camera frame at time t."""
        if not self.sc.with_reference:
            return 0.0
        gx, gy = np.meshgrid(np.linspace(0, self.ref_w, 25), np.linspace(0, self.ref_h, 25))
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        R, tv = self.traj.pose(t)
        XY = (np.column_stack([pts, np.ones(len(pts))]) @ self.A_ref.T)[:, :2]
        depth = XY @ R[2, :2] + tv[2]
        px = self.project_ref_points(pts, t)
        # reject points far outside the valid range of the distortion model
        ray = (np.column_stack([XY, np.zeros(len(XY))]) @ R.T + tv)
        ang = np.degrees(np.arctan2(np.linalg.norm(ray[:, :2], axis=1), ray[:, 2]))
        ok = (depth > 0) & (ang < 70) & (px[:, 0] >= 0) & (px[:, 0] < self.cam.width) & (px[:, 1] >= 0) & (px[:, 1] < self.cam.height)
        return float(ok.mean())

    # ---- rendering
    def _warp_plane(self, pyramid_or_img, A: np.ndarray, R: np.ndarray, tv: np.ndarray, z0: float):
        """Sample a textured plane z=z0 for every output pixel. Returns (image, mask)."""
        W, H = self.cam.width, self.cam.height
        Hn = np.column_stack([R[:, 0], R[:, 1], R[:, 2] * z0 + tv])  # plane coords (X,Y,1) -> camera ray
        M = np.linalg.inv(Hn @ A)  # camera ray -> texture px
        q = self._rays @ M.T.astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = q[:, 0] / q[:, 2]
            v = q[:, 1] / q[:, 2]
        # The plane point must lie in front of the camera. With q = (Hn A)^-1 ray and
        # (X, Y, 1) ~ A (u, v, 1), the depth along the optical axis has the sign of
        # q_z * (third row of Hn A) . q, evaluated here directly.
        HA = (Hn @ A).astype(np.float32)
        depth_sign = q[:, 2] * (q @ HA[2])
        if isinstance(pyramid_or_img, list):
            # choose a pyramid level from the local minification at the frame centre
            c = (H // 2) * W + W // 2
            step = math.hypot(u[c + 1] - u[c], v[c + 1] - v[c]) if np.isfinite(u[c]) and np.isfinite(u[c + 1]) else 1.0
            level = int(np.clip(round(math.log2(max(step, 1.0))), 0, len(pyramid_or_img) - 1))
            tex = pyramid_or_img[level]
            full = pyramid_or_img[0]
        else:
            tex = full = pyramid_or_img
        th, tw = tex.shape[:2]
        mapx = ((u + 0.5) * (tw / full.shape[1]) - 0.5).reshape(H, W)
        mapy = ((v + 0.5) * (th / full.shape[0]) - 0.5).reshape(H, W)
        valid = (depth_sign > 0).reshape(H, W) & self._ray_ok.reshape(H, W) & np.isfinite(mapx) & np.isfinite(mapy)
        mapx[~valid] = -10
        mapy[~valid] = -10
        img = cv2.remap(tex, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        mask = valid & (mapx >= 0) & (mapx <= tw - 1) & (mapy >= 0) & (mapy <= th - 1)
        return img, mask

    def render(self, t: float) -> np.ndarray:
        """Render the distorted scene frame (BGR uint8) at time t."""
        sc = self.sc
        R, tv = self.traj.pose(t)
        frame = np.full((self.cam.height, self.cam.width, 3), (96, 104, 110), np.uint8)
        bg, bmask = self._warp_plane(self.background, self.A_bg, R, tv, sc.background_depth_m)
        frame[bmask] = bg[bmask]
        if sc.with_reference:
            ref, rmask = self._warp_plane(self._ref_pyr, self.A_ref, R, tv, 0.0)
            frame[rmask] = ref[rmask]
        occ = self.occluder_state(t)
        if occ is not None:  # textured, skin-toned "hand/arm"
            (cx, cy), r = occ
            ov = frame.copy()
            cv2.circle(ov, (int(cx), int(cy)), int(r), (120, 150, 205), -1, cv2.LINE_AA)
            cv2.rectangle(ov, (int(cx - 0.55 * r), int(cy)), (int(cx + 0.55 * r), self.cam.height), (120, 150, 205), -1)
            for k in range(5):
                cv2.line(ov, (int(cx - 0.4 * r + 0.2 * r * k), int(cy - 0.2 * r)), (int(cx - 0.5 * r + 0.25 * r * k), int(cy - 0.95 * r)), (95, 120, 170), 3, cv2.LINE_AA)
            frame = ov
        # motion blur along the image motion of the reference centre during the exposure
        if sc.exposure_ms > 0:
            dt = sc.exposure_ms / 1000.0
            c = np.array([[self.ref_w / 2, self.ref_h / 2]])
            p0, p1 = self.project_ref_points(c, t - dt / 2)[0], self.project_ref_points(c, t + dt / 2)[0]
            v = p1 - p0
            L = float(np.linalg.norm(v))
            if np.isfinite(L) and L > 1.2:
                n = int(min(max(3, round(L)), 61)) | 1
                k = np.zeros((n, n), np.float32)
                d = v / L * (n - 1) / 2
                cv2.line(k, (int(round(n // 2 - d[0])), int(round(n // 2 - d[1]))), (int(round(n // 2 + d[0])), int(round(n // 2 + d[1]))), 1.0, 1)
                frame = cv2.filter2D(frame, -1, k / k.sum())
        gain = 1.0 + sc.gain_variation * math.sin(2 * math.pi * 0.21 * t + 0.7)
        out = frame.astype(np.float32)
        out *= gain * self._vignette
        if sc.noise_sigma > 0:
            out += sc.noise_sigma * self._rng.standard_normal(out.shape, dtype=np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------- gaze model
def _simulate_gaze(scene: SyntheticScene, t_gaze: np.ndarray) -> pd.DataFrame:
    """Fixation/saccade sequence in world coordinates, sampled at the gaze timestamps."""
    sc = scene.sc
    rng = np.random.default_rng(sc.seed + 303)
    n = len(t_gaze)
    target = np.full((n, 2), np.nan)  # fixated point in reference px (on the reference plane)
    fix_id = np.zeros(n, dtype=np.int64)
    t_end = t_gaze[-1]
    t = float(t_gaze[0]) + rng.uniform(0.02, 0.1)
    fid = 0
    prev = None
    events = []
    while t < t_end:
        dur = float(np.clip(rng.lognormal(math.log(0.28), 0.45), 0.1, 0.9))
        if sc.gaze_on_occluder and scene.occluder_active(t):
            p = scene.occluder_centre_ref(t)  # looking at the hand that covers the reference
        elif rng.random() < sc.p_fixation_on_reference:
            x0, y0, x1, y1 = sc.target_region
            p = np.array([rng.uniform(x0, x1) * scene.ref_w, rng.uniform(y0, y1) * scene.ref_h])
        else:  # on the wall next to the reference (same plane, outside the image bounds)
            side = rng.choice([-1, 1])
            p = np.array([scene.ref_w * (0.5 + side * rng.uniform(0.62, 1.2)), scene.ref_h * rng.uniform(-0.2, 1.2)])
        fid += 1
        m = (t_gaze >= t) & (t_gaze <= min(t + dur, t_end))
        target[m] = p
        fix_id[m] = fid
        events.append((fid, t, min(t + dur, t_end), p))
        sacc = rng.uniform(0.025, 0.06)
        if prev is not None:
            pass
        # saccade: linear transit to be filled once the next target is known
        prev = (t + dur, sacc, p)
        t = t + dur + sacc
    # fill saccade samples by linear interpolation between neighbouring fixation targets
    for i in range(len(events) - 1):
        _, _, e0, p0 = events[i]
        _, s1, _, p1 = events[i + 1]
        m = (t_gaze > e0) & (t_gaze < s1)
        if m.any():
            a = ((t_gaze[m] - e0) / max(s1 - e0, 1e-9))[:, None]
            target[m] = (1 - a) * p0 + a * p1
    df = pd.DataFrame({"t": t_gaze, "target_x": target[:, 0], "target_y": target[:, 1], "fixation_id": fix_id})
    return df


# ------------------------------------------------------------------------ recording
@dataclass
class SyntheticRecording:
    """Paths and ground truth of a generated recording."""

    scenario: Scenario
    cloud_dir: Path | None
    native_dir: Path | None
    reference_path: Path
    ground_truth: pd.DataFrame  # one row per gaze sample
    frame_truth: pd.DataFrame  # one row per scene frame
    homographies: np.ndarray  # (n_frames, 3, 3) exact reference px -> undistorted scene px
    fixations: pd.DataFrame


def generate_recording(
    out_dir: str | Path,
    scenario: Scenario | None = None,
    formats: tuple[str, ...] = ("cloud",),
    reference: np.ndarray | None = None,
    background: np.ndarray | None = None,
    video_codec: str = "mp4v",
) -> SyntheticRecording:
    """Render a synthetic recording and write it to ``out_dir``.

    Args:
        out_dir: target directory (created). Sub-folders ``cloud/`` and/or ``native/``
            hold the recording; ``reference.png`` and ``ground_truth*.csv`` sit next
            to them.
        scenario: scene parameters (default: 8 s poster viewing).
        formats: any of ``"cloud"`` (Timeseries Data + Scene Video) and ``"native"``.
        reference: optional BGR image to use instead of the procedural reference.
        background: optional BGR backdrop image.
    """
    sc = scenario or Scenario()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = SyntheticScene(sc, reference, background)
    cam = scene.cam
    rng = np.random.default_rng(sc.seed + 404)

    n_frames = int(round(sc.duration_s * sc.fps))
    jitter = rng.normal(0, sc.timestamp_jitter_ms / 1000.0, n_frames) if sc.timestamp_jitter_ms > 0 else np.zeros(n_frames)
    t_frames = 0.5 + np.arange(n_frames) / sc.fps + jitter  # scene video starts 0.5 s into the recording
    t_frames = np.maximum.accumulate(t_frames)
    n_gaze = int(round((sc.duration_s + 0.4) * sc.gaze_rate_hz))
    t_gaze = 0.3 + 0.0013 + np.arange(n_gaze) / sc.gaze_rate_hz  # starts before the first frame, ends after the last

    gaze = _simulate_gaze(scene, t_gaze)
    scene_px = np.full((n_gaze, 2), np.nan)
    gt_ref = np.full((n_gaze, 2), np.nan)
    occluded = np.zeros(n_gaze, dtype=bool)
    look_away = np.zeros(n_gaze, dtype=bool)
    for i, t in enumerate(t_gaze):
        away = scene.traj._away(float(t)) > 0.5
        look_away[i] = away
        tgt = gaze.loc[i, ["target_x", "target_y"]].to_numpy(dtype=float)
        if away or not np.isfinite(tgt).all():
            # head-fixed gaze near the image centre while looking away / before the first fixation
            px = np.array([cam.width * 0.5 + 60 * math.sin(3.1 * t), cam.height * 0.52 + 40 * math.cos(2.3 * t)])
        else:
            px = scene.project_ref_points(tgt[None], float(t))[0]
        scene_px[i] = px
        gt_ref[i] = scene.scene_to_ref(px[None], float(t))[0]
        occ = scene.occluder_state(float(t))
        if occ is not None:
            (cx, cy), r = occ
            occluded[i] = (px[0] - cx) ** 2 + (px[1] - cy) ** 2 <= r**2 or (abs(px[0] - cx) <= 0.55 * r and px[1] >= cy)
    if sc.gaze_noise_px > 0:
        noisy = scene_px + rng.normal(0, sc.gaze_noise_px, scene_px.shape)
    else:
        noisy = scene_px.copy()
    if not sc.with_reference:
        gt_ref[:] = np.nan
    on_ref = (
        np.isfinite(gt_ref).all(axis=1)
        & (gt_ref[:, 0] >= 0) & (gt_ref[:, 0] <= scene.ref_w)
        & (gt_ref[:, 1] >= 0) & (gt_ref[:, 1] <= scene.ref_h)
    )
    ts_gaze_ns = EPOCH_NS + np.round(t_gaze * 1e9).astype(np.int64)
    ts_frames_ns = EPOCH_NS + np.round(t_frames * 1e9).astype(np.int64)

    ground_truth = pd.DataFrame(
        {
            "timestamp [ns]": ts_gaze_ns,
            "t [s]": t_gaze,
            "gaze x [px]": noisy[:, 0],
            "gaze y [px]": noisy[:, 1],
            "gt reference x [px]": gt_ref[:, 0],
            "gt reference y [px]": gt_ref[:, 1],
            "gt on reference": on_ref,
            "gt occluded": occluded,
            "gt look away": look_away,
            "fixation id": gaze["fixation_id"].to_numpy(),
        }
    )

    # fixation table (as a fixation detector would report it): scene-space centroid
    fix_rows = []
    for fid, grp in ground_truth[ground_truth["fixation id"] > 0].groupby("fixation id"):
        fix_rows.append(
            {
                "fixation id": int(fid),
                "start timestamp [ns]": int(grp["timestamp [ns]"].iloc[0]),
                "end timestamp [ns]": int(grp["timestamp [ns]"].iloc[-1]),
                "duration [ms]": (grp["timestamp [ns]"].iloc[-1] - grp["timestamp [ns]"].iloc[0]) / 1e6,
                "fixation x [px]": grp["gaze x [px]"].mean(),
                "fixation y [px]": grp["gaze y [px]"].mean(),
                "gt reference x [px]": grp["gt reference x [px]"].mean(),
                "gt reference y [px]": grp["gt reference y [px]"].mean(),
                "gt on reference": bool(grp["gt on reference"].mean() > 0.5),
            }
        )
    fixations = pd.DataFrame(fix_rows)

    # ---- render video
    frames_H = np.zeros((n_frames, 3, 3))
    vis = np.zeros(n_frames)
    occ_flag = np.zeros(n_frames, dtype=bool)
    tmp_video = out_dir / "_scene_tmp.mp4"
    writer = cv2.VideoWriter(str(tmp_video), cv2.VideoWriter_fourcc(*video_codec), sc.fps, (cam.width, cam.height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open a video writer for the synthetic scene video")
    for i, t in enumerate(t_frames):
        writer.write(scene.render(float(t)))
        frames_H[i] = scene.H_ref_to_undistorted(float(t))
        vis[i] = scene.visible_fraction(float(t))
        occ_flag[i] = scene.occluder_state(float(t)) is not None
    writer.release()
    frame_truth = pd.DataFrame(
        {"frame index": np.arange(n_frames), "timestamp [ns]": ts_frames_ns, "t [s]": t_frames,
         "gt visible fraction": vis, "gt occluder present": occ_flag}
    )

    ref_path = out_dir / "reference.png"
    cv2.imwrite(str(ref_path), scene.reference)
    ground_truth.to_csv(out_dir / "ground_truth_gaze.csv", index=False)
    frame_truth.to_csv(out_dir / "ground_truth_frames.csv", index=False)
    fixations.to_csv(out_dir / "ground_truth_fixations.csv", index=False)
    np.save(out_dir / "ground_truth_homographies.npy", frames_H)

    rec_id = f"synthetic-{sc.name}-{sc.seed:04d}"
    start_ns = int(EPOCH_NS)
    duration_ns = int((sc.duration_s + 1.0) * 1e9)
    cloud_dir = native_dir = None
    if "cloud" in formats:
        cloud_dir = out_dir / "cloud"
        _write_cloud(cloud_dir, rec_id, start_ns, duration_ns, cam, tmp_video, ts_frames_ns, ground_truth, fixations)
    if "native" in formats:
        native_dir = out_dir / "native"
        _write_native(native_dir, rec_id, start_ns, duration_ns, cam, tmp_video, ts_frames_ns, ground_truth, fixations)
    tmp_video.unlink(missing_ok=True)
    return SyntheticRecording(sc, cloud_dir, native_dir, ref_path, ground_truth, frame_truth, frames_H, fixations)


def _write_cloud(d: Path, rec_id: str, start_ns: int, duration_ns: int, cam: CameraModel, video: Path,
                 ts_frames: np.ndarray, gt: pd.DataFrame, fixations: pd.DataFrame) -> None:
    """Pupil Cloud "Timeseries Data + Scene Video" layout (column names per the data-format docs)."""
    import shutil

    d.mkdir(parents=True, exist_ok=True)
    section = "sec-" + rec_id
    (d / "info.json").write_text(json.dumps({
        "recording_id": rec_id, "start_time": start_ns, "duration": duration_ns,
        "app_version": "synthetic", "data_format_version": "synthetic", "gaze_offset": [0.0, 0.0],
        "module_serial_number": "000000", "wearer_name": "synthetic",
    }, indent=1))
    (d / "scene_camera.json").write_text(json.dumps({
        "camera_matrix": cam.K.tolist(), "dist_coefs": [cam.D.tolist()], "serial_number": "000000", "version": "1.0",
    }))
    shutil.copyfile(video, d / f"{section[:8]}_0.0-{duration_ns / 1e9:.3f}.mp4")
    pd.DataFrame({"section id": section, "recording id": rec_id, "timestamp [ns]": ts_frames}).to_csv(d / "world_timestamps.csv", index=False)
    fid = gt["fixation id"].astype("Int64").where(gt["fixation id"] > 0)
    pd.DataFrame({
        "section id": section, "recording id": rec_id, "timestamp [ns]": gt["timestamp [ns]"],
        "gaze x [px]": gt["gaze x [px]"], "gaze y [px]": gt["gaze y [px]"], "worn": 1.0,
        "fixation id": fid, "blink id": pd.array([pd.NA] * len(gt), dtype="Int64"),
        "azimuth [deg]": 0.0, "elevation [deg]": 0.0,
    }).to_csv(d / "gaze.csv", index=False)
    f = fixations[["fixation id", "start timestamp [ns]", "end timestamp [ns]", "duration [ms]", "fixation x [px]", "fixation y [px]"]].copy()
    f.insert(0, "recording id", rec_id)
    f.insert(0, "section id", section)
    f["azimuth [deg]"] = 0.0
    f["elevation [deg]"] = 0.0
    f.to_csv(d / "fixations.csv", index=False)
    pd.DataFrame({"recording id": rec_id, "timestamp [ns]": [start_ns, start_ns + duration_ns],
                  "name": ["recording.begin", "recording.end"], "type": ["recording", "recording"]}).to_csv(d / "events.csv", index=False)


def _write_native(d: Path, rec_id: str, start_ns: int, duration_ns: int, cam: CameraModel, video: Path,
                  ts_frames: np.ndarray, gt: pd.DataFrame, fixations: pd.DataFrame) -> None:
    """Neon native recording layout as read by pupil-labs-neon-recording 2.x.

    Only the files needed for gaze mapping are written (scene video, gaze, worn,
    fixations, events, calibration, info, wearer). Binary layouts follow the dtypes
    in the library source (gaze: 2x float32; fixations: 13-field event record;
    calibration.bin: packed version/serial/intrinsics/extrinsics/crc record).
    """
    import shutil

    d.mkdir(parents=True, exist_ok=True)
    (d / "info.json").write_text(json.dumps({
        "recording_id": rec_id, "start_time": start_ns, "duration": duration_ns,
        "app_version": "2.9.31-synthetic", "data_format_version": "2.5", "gaze_offset": [0.0, 0.0],
        "module_serial_number": "000000", "gaze_frequency": 200, "pipeline_version": "synthetic",
        "android_device_name": "synthetic", "template_data": {"recording_name": rec_id},
    }))
    (d / "wearer.json").write_text(json.dumps({"uuid": "00000000-0000-0000-0000-000000000000", "name": "synthetic"}))
    shutil.copyfile(video, d / "Neon Scene Camera v1 ps1.mp4")
    ts_frames.astype("<i8").tofile(d / "Neon Scene Camera v1 ps1.time")
    gt["timestamp [ns]"].to_numpy().astype("<i8").tofile(d / "gaze ps1.time")
    gt[["gaze x [px]", "gaze y [px]"]].to_numpy().astype("<f4").tofile(d / "gaze ps1.raw")
    (d / "gaze.dtype").write_text('[\n("x", "float32"),\n("y", "float32"),\n]\n')
    np.full(len(gt), 255, dtype="u1").tofile(d / "worn ps1.raw")
    (d / "worn.dtype").write_text('[\n("worn", "uint8"),\n]\n')
    fix_dtype = np.dtype([
        ("event_type", "<i4"), ("start_timestamp_ns", "<i8"), ("end_timestamp_ns", "<i8"),
        ("start_gaze_x", "<f4"), ("start_gaze_y", "<f4"), ("end_gaze_x", "<f4"), ("end_gaze_y", "<f4"),
        ("mean_gaze_x", "<f4"), ("mean_gaze_y", "<f4"), ("amplitude_pixels", "<f4"),
        ("amplitude_angle_deg", "<f4"), ("mean_velocity", "<f4"), ("max_velocity", "<f4"),
    ])
    rec = np.zeros(len(fixations), dtype=fix_dtype)
    rec["event_type"] = 1  # 1 = fixation (0 = saccade)
    rec["start_timestamp_ns"] = fixations["start timestamp [ns]"].to_numpy()
    rec["end_timestamp_ns"] = fixations["end timestamp [ns]"].to_numpy()
    for k in ("start_gaze_x", "end_gaze_x", "mean_gaze_x"):
        rec[k] = fixations["fixation x [px]"].to_numpy()
    for k in ("start_gaze_y", "end_gaze_y", "mean_gaze_y"):
        rec[k] = fixations["fixation y [px]"].to_numpy()
    rec.tofile(d / "fixations ps1.raw")
    fixations["end timestamp [ns]"].to_numpy().astype("<i8").tofile(d / "fixations ps1.time")
    (d / "fixations.dtype").write_text(
        "[\n" + "".join(f'("{n}", "{np.dtype(t).name}"),\n' for n, t in fix_dtype.descr) + "]\n"
    )
    np.array([start_ns, start_ns + duration_ns], dtype="<i8").tofile(d / "event.time")
    (d / "event.txt").write_text("recording.begin\nrecording.end\n")
    cal_dtype = np.dtype([
        ("version", "u1"), ("serial", "6S"), ("scene_camera_matrix", "(3,3)d"),
        ("scene_distortion_coefficients", "8d"), ("scene_extrinsics_affine_matrix", "(4,4)d"),
        ("right_camera_matrix", "(3,3)d"), ("right_distortion_coefficients", "8d"),
        ("right_extrinsics_affine_matrix", "(4,4)d"), ("left_camera_matrix", "(3,3)d"),
        ("left_distortion_coefficients", "8d"), ("left_extrinsics_affine_matrix", "(4,4)d"), ("crc", "u4"),
    ])
    cal = np.zeros(1, dtype=cal_dtype)
    cal["version"] = 1
    cal["serial"] = b"000000"
    cal["scene_camera_matrix"] = cam.K
    cal["scene_distortion_coefficients"] = np.pad(cam.D, (0, max(0, 8 - len(cam.D))))[:8]
    for k in ("scene_extrinsics_affine_matrix", "right_extrinsics_affine_matrix", "left_extrinsics_affine_matrix"):
        cal[k] = np.eye(4)
    for k in ("right_camera_matrix", "left_camera_matrix"):
        cal[k] = np.eye(3)
    cal.tofile(d / "calibration.bin")
