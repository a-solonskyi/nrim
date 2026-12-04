"""Scene-camera model: lens distortion handling for Neon's wide-angle scene camera.

Why this matters
----------------
A homography relates two *pinhole* views of a plane. Neon's scene camera has a
103 x 77 degree field of view with pronounced radial distortion, and both the scene
video and the gaze coordinates (``gaze x [px]`` / ``gaze y [px]``) live in that
*distorted* pixel space. Keypoints and gaze points are therefore undistorted before
any homography is estimated or applied.

Neon uses OpenCV's rational distortion model with eight coefficients
``(k1, k2, p1, p2, k3, k4, k5, k6)``. The intrinsics are factory-calibrated per
module and stored in ``scene_camera.json`` (Pupil Cloud downloads) or
``calibration.bin`` (native recordings).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

# Typical Neon scene-camera intrinsics. These are the fallback values that Neon
# Player itself uses when a recording has no calibration
# (pupil_labs/neon_player/utilities.py::get_scene_intrinsics). They are NOT the
# calibration of any specific module: using them instead of the per-module
# calibration adds an (unquantified) error and is flagged in all outputs.
NEON_TYPICAL_CAMERA_MATRIX = np.array(
    [
        [892.1746128870618, 0.0, 829.7903330088201],
        [0.0, 891.4721112020742, 606.9965952706247],
        [0.0, 0.0, 1.0],
    ]
)
NEON_TYPICAL_DISTORTION = np.array(
    [
        -0.13199101574152391,
        0.11064108837365579,
        0.00010404274838141136,
        -0.00019483441697480834,
        -0.002837744957163781,
        0.17125797998042083,
        0.05167573834059702,
        0.021300346544012465,
    ]
)
NEON_SCENE_SIZE = (1600, 1200)


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera with OpenCV distortion coefficients.

    Attributes:
        width, height: image size in pixels the intrinsics refer to.
        K: 3x3 camera matrix.
        D: distortion coefficients (4, 5, 8, ... values; may be all zeros).
        source: where the intrinsics came from (``scene_camera.json``,
            ``calibration.bin``, ``neon_typical`` or ``none``). Written to the
            run summary so that analyses using fallback intrinsics can be identified.
    """

    width: int
    height: int
    K: np.ndarray
    D: np.ndarray
    source: str = "unknown"

    def __post_init__(self) -> None:
        K = np.asarray(self.K, dtype=np.float64).reshape(3, 3)
        D = np.asarray(self.D, dtype=np.float64).ravel()
        object.__setattr__(self, "K", K)
        object.__setattr__(self, "D", D)

    # ------------------------------------------------------------------ factories
    @classmethod
    def neon_typical(cls, width: int = 1600, height: int = 1200) -> "CameraModel":
        """Typical (not module-specific) Neon intrinsics, scaled to the frame size."""
        K = NEON_TYPICAL_CAMERA_MATRIX.copy()
        sx, sy = width / NEON_SCENE_SIZE[0], height / NEON_SCENE_SIZE[1]
        K[0, :] *= sx
        K[1, :] *= sy
        return cls(width, height, K, NEON_TYPICAL_DISTORTION.copy(), "neon_typical")

    @classmethod
    def pinhole(cls, width: int, height: int, focal: float | None = None) -> "CameraModel":
        """Distortion-free camera (use only for footage that is already undistorted)."""
        f = float(focal) if focal else float(max(width, height))
        K = np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])
        return cls(width, height, K, np.zeros(8), "none")

    @classmethod
    def from_scene_camera_json(cls, path: str | Path, width: int, height: int) -> "CameraModel":
        """Load ``scene_camera.json`` from a Pupil Cloud "Timeseries Data" download."""
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if "camera_matrix" not in data:
            raise ValueError(f"{path}: missing 'camera_matrix'")
        dist = data.get("dist_coefs", data.get("distortion_coefficients"))
        if dist is None:
            raise ValueError(f"{path}: missing 'dist_coefs'")
        return cls(width, height, np.asarray(data["camera_matrix"]), np.asarray(dist), "scene_camera.json")

    def scaled(self, scale: float) -> "CameraModel":
        """Intrinsics for the same camera with the image resized by ``scale``."""
        K = self.K.copy()
        K[0, 0] *= scale
        K[1, 1] *= scale
        K[0, 1] *= scale
        K[:2, 2] = (K[:2, 2] + 0.5) * scale - 0.5  # pixel-area convention of an image resize
        return CameraModel(
            int(round(self.width * scale)), int(round(self.height * scale)), K, self.D, self.source
        )

    # --------------------------------------------------------------- point mapping
    @property
    def has_distortion(self) -> bool:
        return bool(np.any(self.D != 0))

    @cached_property
    def max_valid_radius(self) -> float:
        """Largest normalised image radius (tan of the field angle) the model can represent.

        Polynomial/rational distortion models are only meaningful where the mapping
        "undistorted radius -> distorted radius" is increasing. Beyond that radius the
        model folds back on itself (for typical Neon intrinsics this happens just
        outside the image corners), and projected coordinates are meaningless. Points
        beyond this limit are reported as NaN by :meth:`distort_points`.
        """
        if not self.has_distortion:
            return float("inf")
        radii = np.linspace(0.0, 6.0, 1201)
        limit = float("inf")
        for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            rays = np.column_stack((radii * np.cos(ang), radii * np.sin(ang), np.ones_like(radii)))
            px, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), self.K, self.D)
            px = px.reshape(-1, 2) - self.K[:2, 2]
            rd = np.hypot(px[:, 0] / self.K[0, 0], px[:, 1] / self.K[1, 1])
            fold = np.flatnonzero(np.diff(rd) <= 0)
            if len(fold):
                limit = min(limit, float(radii[fold[0]]))
        return 0.98 * limit

    def _project_rays(self, xn: np.ndarray, yn: np.ndarray) -> np.ndarray:
        rays = np.column_stack((xn, yn, np.ones(len(xn))))
        out, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), self.K, self.D)
        return out.reshape(-1, 2)

    def distort_points(self, points_undistorted: np.ndarray) -> np.ndarray:
        """Undistorted pixel coordinates -> pixel coordinates in the recorded image.

        Points outside the valid range of the distortion model (see
        :attr:`max_valid_radius`) and non-finite inputs yield NaN.
        """
        pts = np.asarray(points_undistorted, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0 or not self.has_distortion:
            return pts.copy()
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        xn, yn = (pts[:, 0] - cx) / fx, (pts[:, 1] - cy) / fy
        ok = np.isfinite(xn) & np.isfinite(yn) & (np.hypot(xn, yn) <= self.max_valid_radius)
        out = np.full_like(pts, np.nan)
        if ok.any():
            out[ok] = self._project_rays(xn[ok], yn[ok])
        return out

    def undistort_points(self, points_distorted: np.ndarray, max_iter: int = 30, tol: float = 1e-7) -> np.ndarray:
        """Pixel coordinates in the recorded image -> undistorted pixel coordinates.

        ``cv2.undistortPoints`` only provides the starting value: with its default
        fixed number of iterations the result is off by several pixels at the edge of
        Neon's wide-angle image (and by tens of pixels in the extreme corners). The
        estimate is therefore refined with Newton iterations against the exact forward
        model until the reprojection residual is below ``tol`` pixels.

        Returns NaN for non-finite inputs and for points that have no valid pre-image
        (outside the range in which the distortion model is invertible).
        """
        pts = np.asarray(points_distorted, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0 or not self.has_distortion:
            return pts.copy()
        out = np.full_like(pts, np.nan)
        finite = np.isfinite(pts).all(axis=1)
        if not finite.any():
            return out
        target = pts[finite]
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        init = cv2.undistortPoints(target.reshape(-1, 1, 2), self.K, self.D).reshape(-1, 2)  # normalised
        init[~np.isfinite(init).all(axis=1)] = 0.0
        x = init.copy()  # normalised undistorted coordinates
        r_max = self.max_valid_radius
        h = 1e-6
        active = np.arange(len(x))
        converged = np.zeros(len(x), dtype=bool)
        for _ in range(max_iter):
            xa = x[active]
            f0 = self._project_rays(xa[:, 0], xa[:, 1])
            res = target[active] - f0
            done = np.abs(res).max(axis=1) < tol
            converged[active[done]] = True
            active, xa, f0, res = active[~done], xa[~done], f0[~done], res[~done]
            if len(active) == 0:
                break
            jx = (self._project_rays(xa[:, 0] + h, xa[:, 1]) - f0) / h
            jy = (self._project_rays(xa[:, 0], xa[:, 1] + h) - f0) / h
            det = jx[:, 0] * jy[:, 1] - jy[:, 0] * jx[:, 1]
            det = np.where(np.abs(det) < 1e-9, np.nan, det)
            step = np.column_stack(
                ((jy[:, 1] * res[:, 0] - jy[:, 0] * res[:, 1]) / det, (-jx[:, 1] * res[:, 0] + jx[:, 0] * res[:, 1]) / det)
            )
            norm = np.linalg.norm(step, axis=1)
            step *= np.minimum(1.0, 0.5 / np.maximum(norm, 1e-12))[:, None]  # damped: at most 0.5 per step
            xa = xa + step
            x[active] = xa
            keep = np.isfinite(xa).all(axis=1)
            active = active[keep]
        valid = converged & (np.hypot(x[:, 0], x[:, 1]) <= r_max)
        und = np.column_stack((x[:, 0] * fx + cx, x[:, 1] * fy + cy))
        und[~valid] = np.nan
        out[finite] = und
        return out

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "camera_matrix": self.K.tolist(),
            "distortion_coefficients": self.D.tolist(),
            "source": self.source,
        }
