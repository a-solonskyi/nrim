"""Localization of a planar reference image in individual scene frames.

Method (per frame, independent of all other frames):

1. Detect SIFT features in the scene frame and match them to the
   reference image's features (ratio test + mutual nearest neighbours).
2. Undistort the matched scene keypoints with the scene-camera model.
3. Estimate the homography reference -> undistorted scene with MAGSAC++ and refine
   it on its inliers.
4. Accept the frame only if all acceptance criteria hold: number and ratio of
   inliers, reprojection error, spatial coverage of the inliers on the reference,
   geometric plausibility of the projected outline, and a dense photometric
   comparison between the rectified frame and the reference that is independent of
   the sparse features.

Frames that fail any criterion are reported as *not localized* together with the
reason; no homography is carried over, interpolated or extrapolated from other
frames.

The dense comparison additionally yields a coarse grid of local image similarity
(zero-normalised cross-correlation, ZNCC) per frame. Gaze samples that fall on cells
with low similarity are likely to lie on something that covers the reference
(a hand, another shopper) and can be flagged downstream.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .camera import CameraModel
from .config import LocalizerConfig

LOCALIZED = "localized"
TRACKED = "tracked"  # homography from optical-flow tracking that passed every check (neon_rim.tracking); never "localized"
REJECTED = "rejected_in_review"  # a reviewer rejected the frame's detection (neon_rim.review); its homography is kept, not used
#: Reasons for rejecting a frame, in the order in which they are tested.
REJECTION_REASONS = (
    "too_few_keypoints",
    "too_few_matches",
    "no_homography",
    "too_few_inliers",
    "low_inlier_ratio",
    "high_reprojection_error",
    "implausible_geometry",
    "low_inlier_coverage",
    "photometric_mismatch",
)
GRID_UNDEFINED = -128  # int8 code for "no similarity value" (cell not visible or reference cell untextured)


@dataclass
class SceneFeatures:
    """SIFT features of one scene frame (points in full-resolution recorded pixels)."""

    points: np.ndarray
    descriptors: np.ndarray
    detect_ms: float = 0.0


@dataclass
class FrameLocalization:
    """Result for one scene frame."""

    status: str = "too_few_keypoints"
    H_scene_to_ref: np.ndarray | None = None  # undistorted scene px -> reference px (3x3), None if not localized
    n_keypoints: int = 0
    n_matches: int = 0
    n_inliers: int = 0
    inlier_ratio: float = float("nan")
    reproj_rmse_px: float = float("nan")
    inlier_coverage: float = float("nan")
    visible_fraction: float = float("nan")
    photometric_score: float = float("nan")
    photometric_cells: int = 0
    similarity_grid: np.ndarray | None = None  # int8 (rows, cols), ZNCC*100, GRID_UNDEFINED where undefined
    timings_ms: dict = field(default_factory=dict)

    @property
    def localized(self) -> bool:
        return self.status == LOCALIZED


def _make_detector(n_features: int):
    return cv2.SIFT_create(nfeatures=int(n_features))


@lru_cache(maxsize=1)
def sift_keypoint_offset() -> float:
    """Systematic sub-pixel offset of OpenCV's SIFT keypoints, measured once per process.

    OpenCV's SIFT doubles the image before building the scale space and converts
    keypoint coordinates back by a plain division by two, which ignores the
    half-pixel shift of the up-sampling. Keypoints are therefore reported about
    +0.25 px too far right/down (verified for OpenCV 4.11 and 5.0). The bias does not
    cancel in the mapping because reference and scene are analysed at different
    scales, so it is measured here on synthetic blobs with exactly known centres and
    subtracted from all SIFT keypoints. Measuring instead of hard-coding keeps the
    correction valid should a future OpenCV release change this behaviour.
    """
    rng = np.random.default_rng(0)
    size = 400
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    img = np.full((size, size), 60.0)
    centres = []
    for i in range(5):
        for j in range(5):
            cx, cy = 50 + 75 * i + rng.uniform(-0.5, 0.5), 50 + 75 * j + rng.uniform(-0.5, 0.5)
            sd = rng.uniform(3.0, 9.0)
            img += 150 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sd * sd))
            centres.append((cx, cy))
    kps = cv2.SIFT_create().detect(np.clip(img, 0, 255).astype(np.uint8), None)
    if not kps:
        return 0.0
    pts = cv2.KeyPoint_convert(kps)
    offsets = []
    for cx, cy in centres:
        d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        k = int(np.argmin(d))
        if d[k] < 1.5:
            offsets.extend([pts[k, 0] - cx, pts[k, 1] - cy])
    if len(offsets) < 20 or np.std(offsets) > 0.15:
        return 0.0  # measurement not trustworthy: apply no correction
    return float(np.mean(offsets))


def _keypoint_coordinates(kps) -> np.ndarray:
    return cv2.KeyPoint_convert(kps).astype(np.float64) - sift_keypoint_offset()


def _root_sift(desc: np.ndarray) -> np.ndarray:
    desc = desc.astype(np.float32)
    desc /= desc.sum(axis=1, keepdims=True) + 1e-7
    return np.sqrt(desc, out=desc)


def apply_homography(H: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply a 3x3 homography. Returns (points, w): ``w`` is the homogeneous scale.

    Points with ``w <= 0`` lie on or beyond the vanishing line of the plane and have no
    valid image; their coordinates are returned as NaN.
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    q = np.column_stack((pts, np.ones(len(pts)))) @ np.asarray(H, dtype=np.float64).T
    w = q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = q[:, :2] / w[:, None]
    out[~(w > 1e-12)] = np.nan
    return out, w


class ReferenceModel:
    """Features and low-resolution appearance model of the reference image."""

    def __init__(self, image_bgr: np.ndarray, cfg: LocalizerConfig | None = None, name: str = "reference"):
        if image_bgr is None or image_bgr.ndim not in (2, 3):
            raise ValueError("reference image could not be read")
        self.cfg = cfg or LocalizerConfig()
        self.name = name
        self.image = image_bgr if image_bgr.ndim == 3 else cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
        self.height, self.width = self.image.shape[:2]
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.sha256 = hashlib.sha256(np.ascontiguousarray(self.image).tobytes()).hexdigest()

        # --- features at working resolution, coordinates stored in ORIGINAL reference pixels
        self.scale = min(1.0, self.cfg.ref_max_side / max(self.width, self.height))
        work = gray
        if self.scale < 1.0:
            work = cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        kps, desc = _make_detector(self.cfg.max_ref_features).detectAndCompute(work, None)
        if desc is None or len(kps) == 0:
            self.points = np.zeros((0, 2))
            self.desc = np.zeros((0, 128), np.float32)
        else:
            pts = _keypoint_coordinates(kps)
            sx, sy = work.shape[1] / self.width, work.shape[0] / self.height
            self.points = np.column_stack(((pts[:, 0] + 0.5) / sx - 0.5, (pts[:, 1] + 0.5) / sy - 0.5))
            self.desc = _root_sift(desc) if self.cfg.root_sift else desc

        # --- low-resolution image for the dense photometric comparison
        cell = self.cfg.similarity_cell
        g = self.cfg.similarity_grid_side / max(self.width, self.height)
        self.grid_cols = max(2, int(round(self.width * g / cell)))
        self.grid_rows = max(2, int(round(self.height * g / cell)))
        gw, gh = self.grid_cols * cell, self.grid_rows * cell
        self.grid_img = cv2.resize(gray, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32)
        xs = (np.arange(gw) + 0.5) * self.width / gw - 0.5
        ys = (np.arange(gh) + 0.5) * self.height / gh - 0.5
        gx, gy = np.meshgrid(xs, ys)
        self.grid_pts = np.column_stack((gx.ravel(), gy.ravel()))
        m = self._cell_mean(self.grid_img)
        self._grid_mean = m
        self._grid_var = self._cell_mean(self.grid_img**2) - m**2
        # Cells used for the local similarity: enough texture for a meaningful ZNCC
        # (grey-level SD > 6), and not on the outer ring of the grid, where the content
        # is often just the image border and rectification samples the scene beyond it.
        border = np.zeros_like(self._grid_var, dtype=bool)
        border[[0, -1], :] = True
        border[:, [0, -1]] = True
        self.grid_textured = (self._grid_var > 6.0**2) & ~border

    @classmethod
    def from_file(cls, path: str | Path, cfg: LocalizerConfig | None = None) -> "ReferenceModel":
        data = np.fromfile(str(path), dtype=np.uint8)  # robust to non-ASCII paths on Windows
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"could not read reference image: {path}")
        return cls(img, cfg, name=Path(path).name)

    @property
    def n_features(self) -> int:
        return len(self.points)

    def _cell_mean(self, img: np.ndarray) -> np.ndarray:
        c = self.cfg.similarity_cell
        return img.reshape(self.grid_rows, c, self.grid_cols, c).mean(axis=(1, 3))

    def corners(self) -> np.ndarray:
        """Outline of the reference image area (TL, TR, BR, BL) in reference px."""
        w, h = self.width, self.height
        return np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])

    def contains(self, pts: np.ndarray) -> np.ndarray:
        """True for reference coordinates inside the image area."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        return (pts[:, 0] >= -0.5) & (pts[:, 0] <= self.width - 0.5) & (pts[:, 1] >= -0.5) & (pts[:, 1] <= self.height - 0.5)

    def grid_cell_of(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Similarity-grid cell (row, col, inside) for reference coordinates."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        col = np.floor((pts[:, 0] + 0.5) / self.width * self.grid_cols)
        row = np.floor((pts[:, 1] + 0.5) / self.height * self.grid_rows)
        inside = np.isfinite(col) & np.isfinite(row) & (col >= 0) & (col < self.grid_cols) & (row >= 0) & (row < self.grid_rows)
        col = np.where(inside, col, 0).astype(np.int64)
        row = np.where(inside, row, 0).astype(np.int64)
        return row, col, inside


class FrameLocalizer:
    """Localizes a :class:`ReferenceModel` in scene frames of a given camera.

    Instances are safe to use from several threads (OpenCV detectors/matchers are
    created per thread). ``blas=True``: match with one matrix product instead of OpenCV's
    brute force (~10x faster with 40 references; needs RootSIFT). The pairs are the same up to
    floating-point rounding, which can flip a ratio test right at its threshold.
    """

    def __init__(self, reference: ReferenceModel, camera: CameraModel, cfg: LocalizerConfig | None = None, blas: bool = False):
        self.ref = reference
        self.camera = camera
        self.cfg = cfg or reference.cfg
        self.blas = blas and self.cfg.root_sift  # 2 - 2 x dot product is the squared distance only for unit-length descriptors
        self._tls = threading.local()
        self._ref_area = float(reference.width * reference.height)

    # ------------------------------------------------------------------ helpers
    def _tools(self):
        if not hasattr(self._tls, "detector"):
            self._tls.detector = _make_detector(self.cfg.max_scene_features)
            self._tls.matcher = cv2.BFMatcher(cv2.NORM_L2)
        return self._tls.detector, self._tls.matcher

    def _match(self, matcher, scene_desc: np.ndarray) -> np.ndarray:
        """Return (n, 2) index pairs (reference feature, scene feature)."""
        ref_desc = self.ref.desc
        if len(ref_desc) < 2 or len(scene_desc) < 2:
            return np.zeros((0, 2), dtype=np.int64)
        knn = matcher.knnMatch(ref_desc, scene_desc, k=2)
        ratio = self.cfg.ratio_test
        pairs = [(m[0].queryIdx, m[0].trainIdx) for m in knn if len(m) == 2 and m[0].distance < ratio * m[1].distance]
        if not pairs:
            return np.zeros((0, 2), dtype=np.int64)
        pairs = np.asarray(pairs, dtype=np.int64)
        if self.cfg.mutual_check:
            back = matcher.match(scene_desc, ref_desc)
            best_ref = np.full(len(scene_desc), -1, dtype=np.int64)
            for m in back:
                best_ref[m.queryIdx] = m.trainIdx
            pairs = pairs[best_ref[pairs[:, 1]] == pairs[:, 0]]
        else:  # enforce one-to-one matches: keep the first reference feature per scene feature
            _, first = np.unique(pairs[:, 1], return_index=True)
            pairs = pairs[np.sort(first)]
        return pairs

    def _match_blas(self, scene_desc: np.ndarray) -> np.ndarray:
        """The pairs of :meth:`_match` (ratio test, mutual check) from one matrix product (BLAS)."""
        if len(self.ref.desc) < 2 or len(scene_desc) < 2:
            return np.zeros((0, 2), dtype=np.int64)
        sim = self.ref.desc @ scene_desc.T  # cosine similarity of unit-length (RootSIFT) descriptors
        rows = np.arange(len(sim))
        best = sim.argmax(axis=1)  # nearest and second-nearest scene feature per reference feature
        s1 = sim[rows, best]
        sim[rows, best] = -np.inf
        s2 = sim.max(axis=1)
        sim[rows, best] = s1
        d1, d2 = np.maximum(2 - 2 * s1, 0), np.maximum(2 - 2 * s2, 0)  # squared distances
        keep = np.flatnonzero(d1 < self.cfg.ratio_test**2 * d2)  # Lowe's ratio test on squared distances
        pairs = np.column_stack((keep, best[keep])).astype(np.int64)
        if len(pairs) and self.cfg.mutual_check:  # the scene feature's own nearest reference feature must be this one
            pairs = pairs[sim[:, pairs[:, 1]].argmax(axis=0) == pairs[:, 0]]
        elif len(pairs):
            _, first = np.unique(pairs[:, 1], return_index=True)
            pairs = pairs[np.sort(first)]
        return pairs

    def _geometry_ok(self, H_ref2scene: np.ndarray, centre_ref: np.ndarray) -> bool:
        """Plausibility of the projected reference outline (in undistorted scene px)."""
        corners, w = apply_homography(H_ref2scene, self.ref.corners())
        if not np.isfinite(corners).all() or np.any(w <= 0):
            return False  # part of the reference would lie behind the camera
        e = np.roll(corners, -1, axis=0) - corners
        cross = e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
        if not np.all(cross > 0):
            return False  # not convex, or mirrored (TL,TR,BR,BL must stay clockwise in image coordinates)
        if np.min(np.linalg.norm(e, axis=1)) < self.cfg.min_apparent_side_px:
            return False
        # local stretch of the mapping at the centre of the supporting matches
        x, y = centre_ref
        h = H_ref2scene
        den = h[2, 0] * x + h[2, 1] * y + h[2, 2]
        u = (h[0, 0] * x + h[0, 1] * y + h[0, 2]) / den
        v = (h[1, 0] * x + h[1, 1] * y + h[1, 2]) / den
        J = np.array([[h[0, 0] - u * h[2, 0], h[0, 1] - u * h[2, 1]], [h[1, 0] - v * h[2, 0], h[1, 1] - v * h[2, 1]]]) / den
        s = np.linalg.svd(J, compute_uv=False)
        return bool(s[1] > 1e-9 and s[0] / s[1] <= self.cfg.max_anisotropy)

    def rectify(self, gray: np.ndarray, H_ref2scene: np.ndarray, pts_ref: np.ndarray, shape: tuple[int, int]):
        """Sample the scene frame at reference positions ``pts_ref`` (row-major grid of ``shape``).

        Returns (image float32, valid mask). Used for the photometric check and for
        the validation views.
        """
        und, w = apply_homography(H_ref2scene, pts_ref)
        px = self.camera.distort_points(und)
        H_img, W_img = gray.shape[:2]
        valid = np.isfinite(px).all(axis=1) & (px[:, 0] >= 0) & (px[:, 0] <= W_img - 1) & (px[:, 1] >= 0) & (px[:, 1] <= H_img - 1)
        rows, cols = shape
        # anti-aliasing: shrink the frame if one grid step spans several scene pixels
        step = np.nan
        if valid.sum() > 4:
            grid = px.reshape(rows, cols, 2)
            d = np.linalg.norm(np.diff(grid, axis=1), axis=2)
            step = float(np.nanmedian(d)) if np.isfinite(d).any() else np.nan
        k = int(np.clip(np.floor(step), 1, 8)) if np.isfinite(step) else 1
        src = gray
        if k > 1:
            src = cv2.resize(gray, (W_img // k, H_img // k), interpolation=cv2.INTER_AREA)
        sx, sy = src.shape[1] / W_img, src.shape[0] / H_img
        mapx = np.where(valid, (px[:, 0] + 0.5) * sx - 0.5, -10).astype(np.float32).reshape(rows, cols)
        mapy = np.where(valid, (px[:, 1] + 0.5) * sy - 0.5, -10).astype(np.float32).reshape(rows, cols)
        out = cv2.remap(src, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out.astype(np.float32), valid.reshape(rows, cols)

    def _photometric(self, gray: np.ndarray, H_ref2scene: np.ndarray):
        ref = self.ref
        gh, gw = ref.grid_img.shape
        rect, valid = self.rectify(gray, H_ref2scene, ref.grid_pts, (gh, gw))
        cm = ref._cell_mean
        cell_valid = cm(valid.astype(np.float32)) >= 0.9
        mb = cm(rect)
        vb = cm(rect * rect) - mb * mb
        cov = cm(rect * ref.grid_img) - mb * ref._grid_mean
        with np.errstate(divide="ignore", invalid="ignore"):
            zncc = cov / np.sqrt(ref._grid_var * vb)
        zncc[~(vb > 1.0)] = 0.0  # frame patch without structure where the reference has some: mismatch
        defined = cell_valid & ref.grid_textured
        grid = np.full(zncc.shape, GRID_UNDEFINED, dtype=np.int8)
        grid[defined] = np.clip(np.round(100 * zncc[defined]), -100, 100).astype(np.int8)
        n_def = int(defined.sum())
        score = float(np.percentile(zncc[defined], 75)) if n_def else float("nan")
        return score, n_def, float(valid.mean()), grid

    # --------------------------------------------------------------------- main
    def detect(self, gray: np.ndarray) -> SceneFeatures:
        """SIFT features of a scene frame (keypoints in recorded/distorted full-resolution pixels).

        The result can be passed to :meth:`localize_features` of several localizers that
        share the same scene settings (``scene_scale``, ``max_scene_features``, ``root_sift``),
        so that a frame is analysed only once when searching for many reference images.
        """
        cfg = self.cfg
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        detector, _ = self._tools()
        t0 = time.perf_counter()
        work = gray
        if cfg.scene_scale < 1.0:
            work = cv2.resize(gray, None, fx=cfg.scene_scale, fy=cfg.scene_scale, interpolation=cv2.INTER_AREA)
        kps, desc = detector.detectAndCompute(work, None)
        t_ms = 1e3 * (time.perf_counter() - t0)
        if desc is None or len(kps) == 0:
            return SceneFeatures(np.zeros((0, 2)), np.zeros((0, 128), np.float32), t_ms)
        pts = _keypoint_coordinates(kps)
        sx, sy = work.shape[1] / gray.shape[1], work.shape[0] / gray.shape[0]
        pts = np.column_stack(((pts[:, 0] + 0.5) / sx - 0.5, (pts[:, 1] + 0.5) / sy - 0.5))
        if cfg.root_sift:
            desc = _root_sift(desc)
        return SceneFeatures(pts, desc, t_ms)

    def localize(self, gray: np.ndarray) -> FrameLocalization:
        """Localize the reference in one scene frame (grayscale, recorded/distorted pixels)."""
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        return self.localize_features(gray, self.detect(gray))

    def localize_features(self, gray: np.ndarray, feats: SceneFeatures) -> FrameLocalization:
        """Localize the reference given precomputed scene features (see :meth:`detect`)."""
        cfg = self.cfg
        res = FrameLocalization()
        _, matcher = self._tools()
        res.timings_ms["detect"] = feats.detect_ms
        res.n_keypoints = len(feats.points)
        if res.n_keypoints < cfg.min_matches:
            res.status = "too_few_keypoints"
            return res
        pts, desc = feats.points, feats.descriptors
        t1 = time.perf_counter()
        pairs = self._match_blas(desc) if self.blas else self._match(matcher, desc)
        t2 = time.perf_counter()
        res.timings_ms["match"] = 1e3 * (t2 - t1)
        if len(pairs):
            und = self.camera.undistort_points(pts[pairs[:, 1]])
            ok = np.isfinite(und).all(axis=1)
            pairs, und = pairs[ok], und[ok]
        res.n_matches = len(pairs)
        if len(pairs) < max(cfg.min_matches, 4):
            res.status = "too_few_matches"
            return res
        src = self.ref.points[pairs[:, 0]]
        dst = und

        H, _ = cv2.findHomography(
            src, dst, cv2.USAC_MAGSAC, cfg.ransac_threshold_px, maxIters=cfg.ransac_max_iters, confidence=cfg.ransac_confidence
        )
        if H is None or not np.isfinite(H).all():
            res.status = "no_homography"
            res.timings_ms["estimate"] = 1e3 * (time.perf_counter() - t2)
            return res

        def errors(Hm):
            proj, w = apply_homography(Hm, src)
            e = np.linalg.norm(proj - dst, axis=1)
            e[~np.isfinite(e)] = np.inf
            return e

        err = errors(H)
        for _ in range(2):  # local optimisation: least-squares refit on the current inlier set
            inl = err < cfg.ransac_threshold_px
            if inl.sum() < 8:
                break
            H2, _ = cv2.findHomography(src[inl], dst[inl], 0)
            if H2 is None or not np.isfinite(H2).all():
                break
            err2 = errors(H2)
            if (err2 < cfg.ransac_threshold_px).sum() < inl.sum():
                break
            H, err = H2, err2
        inl = err < cfg.ransac_threshold_px
        t3 = time.perf_counter()
        res.timings_ms["estimate"] = 1e3 * (t3 - t2)
        res.n_inliers = int(inl.sum())
        res.inlier_ratio = res.n_inliers / len(pairs)
        if res.n_inliers:
            res.reproj_rmse_px = float(np.sqrt(np.mean(err[inl] ** 2)))
        if res.n_inliers < cfg.min_inliers:
            res.status = "too_few_inliers"
            return res
        if res.inlier_ratio < cfg.min_inlier_ratio:
            res.status = "low_inlier_ratio"
            return res
        if res.reproj_rmse_px > cfg.max_reproj_rmse_px:
            res.status = "high_reprojection_error"
            return res
        centre = src[inl].mean(axis=0)
        if not self._geometry_ok(H, centre):
            res.status = "implausible_geometry"
            return res
        hull = cv2.convexHull(src[inl].astype(np.float32))
        res.inlier_coverage = float(cv2.contourArea(hull)) / self._ref_area
        if res.inlier_coverage < cfg.min_inlier_coverage:
            res.status = "low_inlier_coverage"
            return res

        score, n_cells, visible, grid = self._photometric(gray, H)
        res.timings_ms["photometric"] = 1e3 * (time.perf_counter() - t3)
        res.photometric_score, res.photometric_cells, res.visible_fraction = score, n_cells, visible
        res.similarity_grid = grid
        if cfg.photometric_check and n_cells >= cfg.min_photometric_cells and not score >= cfg.min_photometric_score:
            res.status = "photometric_mismatch"
            return res

        H_s2r = np.linalg.inv(H)
        # normalise so that points on the visible side of the plane have positive w
        _, w = apply_homography(H_s2r, dst[inl].mean(axis=0)[None])
        H_s2r = H_s2r / np.linalg.norm(H_s2r) * (1.0 if w[0] > 0 else -1.0)
        res.H_scene_to_ref = H_s2r
        res.status = LOCALIZED
        return res

    def project_outline(self, H_scene_to_ref: np.ndarray, n_per_side: int = 12) -> np.ndarray:
        """Reference outline as a polyline in recorded (distorted) scene pixels (NaN where not representable)."""
        c = self.ref.corners()
        pts = []
        for i in range(4):
            a, b = c[i], c[(i + 1) % 4]
            t = np.linspace(0, 1, n_per_side, endpoint=False)[:, None]
            pts.append(a + t * (b - a))
        pts = np.vstack(pts + [c[:1]])
        und, _ = apply_homography(np.linalg.inv(H_scene_to_ref), pts)
        return self.camera.distort_points(und)
