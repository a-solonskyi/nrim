"""Configuration of the mapper. Every threshold that decides whether data are kept or
rejected lives here, is written to ``summary.json`` with each run, and can be changed
from the command line or the Neon Player plugin."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class LocalizerConfig:
    """Reference-image localization in a single scene frame."""

    # --- features (SIFT)
    ref_max_side: int = 1280  # reference is analysed at this working size (long side, px)
    max_ref_features: int = 6000
    max_scene_features: int = 8000
    scene_scale: float = 1.0  # <1 analyses down-scaled frames (faster; small/distant targets are lost)
    root_sift: bool = True  # Hellinger-normalised descriptors (Arandjelovic & Zisserman, 2012)
    # --- matching
    ratio_test: float = 0.8  # Lowe's ratio; lower = stricter
    mutual_check: bool = True  # keep only mutually nearest neighbours
    # --- robust estimation
    ransac_threshold_px: float = 3.0  # max reprojection error of an inlier (undistorted scene px)
    ransac_max_iters: int = 5000
    ransac_confidence: float = 0.999
    # --- acceptance criteria (a frame is "localized" only if ALL are met)
    min_matches: int = 12
    min_inliers: int = 25  # 15 accepted frames with up to 30 px scene error in the synthetic benchmark; 25 removed them (0.2 % accurate frames lost)
    min_inlier_ratio: float = 0.15
    max_reproj_rmse_px: float = 2.5
    min_inlier_coverage: float = 0.04  # convex hull of inliers / reference area
    min_apparent_side_px: float = 40.0  # shortest projected side of the reference in the frame
    max_anisotropy: float = 8.0  # max local stretch ratio of the mapping (rejects grazing views)
    # --- dense photometric verification (independent of the sparse features)
    photometric_check: bool = True
    min_photometric_score: float = 0.35  # upper-quartile local ZNCC between rectified frame and reference
    min_photometric_cells: int = 6  # below this many textured cells the check is skipped
    similarity_grid_side: int = 128  # long side (px) of the low-resolution comparison image
    similarity_cell: int = 8  # cell size (px) of the local similarity grid

    def __post_init__(self) -> None:
        if not 0 < self.ratio_test <= 1:
            raise ValueError("ratio_test must be in (0, 1]")
        if not 0 < self.scene_scale <= 1:
            raise ValueError("scene_scale must be in (0, 1]")
        if self.min_inliers < 8:
            raise ValueError("min_inliers below 8 is not supported (4 points define a homography exactly)")


@dataclass(frozen=True)
class MappingConfig:
    """Gaze/fixation mapping and synchronisation."""

    # How a gaze sample is assigned to scene frames:
    #   "interpolate" (default): the sample is mapped through the two scene frames that
    #                  bracket it in time (both must be localized) and the two results are
    #                  blended linearly by time. This compensates head motion between
    #                  frames; on synthetic data it reduced the median error ~8-fold.
    #                  Samples without two localized bracketing frames stay unmapped
    #                  (status bracket_not_localized) unless interpolation_fallback=True.
    #   "nearest":     frame closest in time (max. timing error half a frame interval)
    #   "backward":    most recent frame at or before the sample (Neon Player's convention)
    sync: str = "interpolate"
    # With "interpolate": map samples whose bracketing frames are not both localized
    # through the nearest localized frame instead of leaving them unmapped. Off by
    # default: such samples occur mainly during fast head motion and carried gross
    # errors (median 11-30 px, up to ~280 px) in the synthetic benchmarks.
    interpolation_fallback: bool = False
    max_frame_offset_ms: float = 50.0  # samples further away from any frame are not mapped
    min_fixation_mapped_fraction: float = 0.5  # below: fixation is "partially_mapped"
    occlusion_similarity_threshold: float = 0.3  # local similarity below this flags "possibly occluded"
    gaze_offset_px: tuple[float, float] = (0.0, 0.0)  # optional constant offset added to scene gaze

    def __post_init__(self) -> None:
        if self.sync not in ("nearest", "backward", "interpolate"):
            raise ValueError("sync must be 'nearest', 'backward' or 'interpolate'")


# single-hue ramps (light = little, dark = much), then perceptually uniform multi-hue maps;
# rainbow/jet are deliberately not offered (not perceptually ordered, create false boundaries)
HEATMAP_PALETTES = ("blue", "orange", "green", "purple", "grey", "viridis", "magma", "inferno", "cividis")


# Speed/accuracy levels of the plugin and `neon-rim batch --level`: (analyse every n-th frame,
# analysis resolution, description). Measured on synthetic recordings (docs/testing.md): relative to
# level 5, the time per recording frame was ~0.6x (4), ~0.3x (3), ~0.22x (2), ~0.07x (1). With fast
# head motion the median gaze error grew from 0.6 px (5) to ~1.8 px (3), ~3.3 px (2) and ~14 px (1);
# at 50 % resolution (1) small/distant targets were mostly lost.
QUALITY_LEVELS = {
    1: (6, 0.50, "fastest, screening only: every 6th frame at 50 % resolution (~14x faster; imprecise with head movement, misses small/distant targets)"),
    2: (3, 0.75, "fast: every 3rd frame at 75 % resolution (~4.5x faster; less precise with fast head movement)"),
    3: (2, 0.75, "balanced: every 2nd frame at 75 % resolution (~3x faster)"),
    4: (1, 0.75, "accurate: every frame at 75 % resolution (~1.6x faster; some small/distant targets lost)"),
    5: (1, 1.00, "most accurate: every frame at full resolution (recommended for final data)"),
}


@dataclass(frozen=True)
class HeatmapConfig:
    weighting: str = "fixation_duration"  # "gaze", "fixation_count" or "fixation_duration"
    sigma_frac: float = 0.025  # Gaussian sigma as a fraction of the reference image's long side
    sigma_px: float | None = None  # absolute sigma in reference px (overrides sigma_frac)
    background: str = "gray"  # "gray" (muted reference, default) or "color"
    max_alpha: float = 0.9  # opacity of the heatmap at its maximum
    palette: str = "blue"  # one of HEATMAP_PALETTES; changes colours only, never the density

    def __post_init__(self) -> None:
        if self.weighting not in ("gaze", "fixation_count", "fixation_duration"):
            raise ValueError("weighting must be 'gaze', 'fixation_count' or 'fixation_duration'")
        if self.palette not in HEATMAP_PALETTES:
            raise ValueError(f"palette must be one of {', '.join(HEATMAP_PALETTES)}")
        if self.background not in ("gray", "color"):
            raise ValueError("background must be 'gray' or 'color'")
        if not 0 < self.max_alpha <= 1:
            raise ValueError("max_alpha must be in (0, 1]")


@dataclass(frozen=True)
class AOIConfig:
    """Assignment to areas of interest (definitions: docs/output_format.md, 'AOI metrics')."""

    # "position" (default): a fixation is in an AOI if its mapped position (fixation x/y [px]) lies inside;
    # "samples": if at least min_sample_fraction of its mapped gaze samples lie inside
    fixation_rule: str = "position"
    min_sample_fraction: float = 0.5
    margin_px: float = 0.0  # every AOI is enlarged by this many reference px (fixations and gaze samples)

    def __post_init__(self) -> None:
        if self.fixation_rule not in ("position", "samples"):
            raise ValueError("fixation_rule must be 'position' or 'samples'")
        if not 0 < self.min_sample_fraction <= 1:
            raise ValueError("min_sample_fraction must be in (0, 1]")
        if not self.margin_px >= 0:
            raise ValueError("margin_px must be >= 0")


@dataclass(frozen=True)
class TrackingConfig:
    """Filling short gaps of the localization by optical-flow tracking (docs/method.md, section 2b). Off by default.

    A frame gets status "tracked" only if every check passes; otherwise it stays unlocalized with the reason."""

    enabled: bool = False
    max_gap_frames: int = 10  # longer runs of non-localized frames between two localized frames are not tracked
    min_points: int = 25  # tracked points needed in every frame of the gap (as min_inliers for detection)
    max_fb_error_px: float = 1.0  # forward-backward error of a point (recorded px); a larger one drops the point
    # both directions, and each at the other side's localized frame, must agree within this many REFERENCE px (the unit of
    # gaze errors; in scene px a far target got through with 2.6 px error: docs/testing.md 1l)
    max_disagreement_px: float = 2.0
    min_photometric_score: float = 0.35  # dense similarity to the reference (as for detection, never skipped)

    def __post_init__(self) -> None:
        if self.max_gap_frames < 1 or self.min_points < 8:
            raise ValueError("tracking needs max_gap_frames >= 1 and min_points >= 8")


@dataclass(frozen=True)
class MapperConfig:
    localizer: LocalizerConfig = LocalizerConfig()
    mapping: MappingConfig = MappingConfig()
    heatmap: HeatmapConfig = HeatmapConfig()
    aoi: AOIConfig = AOIConfig()
    tracking: TrackingConfig = TrackingConfig()

    def to_dict(self, all_sections: bool = False) -> dict:
        d = asdict(self)
        if not (all_sections or self.tracking.enabled):  # without tracking, summaries stay as before it existed
            del d["tracking"]
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "MapperConfig":
        def build(kls, d):
            known = {f.name for f in fields(kls)}
            unknown = set(d) - known
            if unknown:
                raise ValueError(f"unknown {kls.__name__} option(s): {sorted(unknown)}")
            return kls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()})

        return cls(
            localizer=build(LocalizerConfig, data.get("localizer", {})),
            mapping=build(MappingConfig, data.get("mapping", {})),
            heatmap=build(HeatmapConfig, data.get("heatmap", {})),
            aoi=build(AOIConfig, data.get("aoi", {})),
            tracking=build(TrackingConfig, data.get("tracking", {})),
        )


def config_hash(cfg: LocalizerConfig) -> str:
    """Stable hash of the localizer settings (used to validate cached localizations)."""
    return hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:16]
