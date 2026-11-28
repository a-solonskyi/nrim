"""Mapping gaze samples and fixations from scene-camera pixels to reference-image pixels.

Coordinate systems
------------------
* scene: pixels of the recorded (distorted) scene video, origin top-left - the space
  of ``gaze x [px]`` / ``gaze y [px]``.
* reference: pixels of the reference image file at its original resolution, origin
  top-left, integer coordinates at pixel centres. ``[normalized]`` columns divide by
  the image width/height (0..1 inside the image).

A gaze sample is mapped only if the reference image was localized in the scene
frame(s) it is assigned to. Otherwise its coordinates stay empty and
``mapping status`` states why. Nothing is interpolated across non-localized frames.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .camera import CameraModel
from .config import MappingConfig
from .localization import GRID_UNDEFINED, LOCALIZED, TRACKED, FrameLocalization
from .recording import GX, GY, TS

HAS_HOMOGRAPHY = (LOCALIZED, TRACKED)  # frame statuses through which gaze is mapped

# gaze-sample status codes
MAPPED = "mapped"
NOT_LOCALIZED = "not_localized"  # reference image not found in the assigned scene frame
NO_SCENE_FRAME = "no_scene_frame"  # no scene frame close enough in time
INVALID_GAZE = "invalid_gaze"  # missing gaze, or outside the calibrated range of the scene camera
OFF_PLANE = "off_plane"  # gaze ray does not intersect the reference plane in front of the camera
OUTSIDE_WINDOW = "outside_window"  # scene frame lies outside the analysed time window
BRACKET_NOT_LOCALIZED = "bracket_not_localized"  # interpolation: one of the two bracketing frames not localized

NOT_PROCESSED = "not_processed"  # frame status: outside the analysed window / not decoded
MANUAL = "manual"  # fixation mapping method: position placed by a reviewer (neon_rim.review)


@dataclass
class LocalizationTable:
    """Per-frame localization results for one recording and one reference image."""

    frame_timestamps_ns: np.ndarray  # (n,)
    status: np.ndarray  # (n,) str
    H: np.ndarray  # (n, 3, 3) undistorted scene px -> reference px; NaN if not localized
    metrics: pd.DataFrame  # (n rows) quality metrics
    grids: np.ndarray  # (n, rows, cols) int8 local similarity (ZNCC*100), GRID_UNDEFINED if undefined
    ref_width: int
    ref_height: int
    meta: dict
    tracking: pd.DataFrame | None = None  # TRACKING_COLUMNS per frame once neon_rim.tracking has run (never cached)
    review: np.ndarray | None = None  # per frame "", "accepted" or "rejected" once corrections are applied (never cached)

    METRIC_COLUMNS = (
        "keypoints", "matches", "inliers", "inlier ratio", "reprojection rmse [px]",
        "inlier coverage", "visible fraction", "photometric score", "photometric cells",
    )
    # "detection status": result of the per-frame localization (what "localization status" is without tracking)
    TRACKING_COLUMNS = ("detection status", "tracked from frame", "tracking points", "tracking forward-backward error [px]",
                        "tracking side disagreement [px]", "tracking photometric score")

    @classmethod
    def empty(cls, frame_timestamps_ns: np.ndarray, ref_width: int, ref_height: int, grid_shape: tuple[int, int], meta: dict | None = None):
        n = len(frame_timestamps_ns)
        metrics = pd.DataFrame({c: np.full(n, np.nan) for c in cls.METRIC_COLUMNS})
        return cls(
            frame_timestamps_ns=np.asarray(frame_timestamps_ns, dtype=np.int64),
            status=np.full(n, NOT_PROCESSED, dtype=object),
            H=np.full((n, 3, 3), np.nan),
            metrics=metrics,
            grids=np.full((n, *grid_shape), GRID_UNDEFINED, dtype=np.int8),
            ref_width=int(ref_width), ref_height=int(ref_height), meta=dict(meta or {}),
        )

    def set(self, i: int, r: FrameLocalization) -> None:
        self.status[i] = r.status
        if r.localized:
            self.H[i] = r.H_scene_to_ref
        row = (r.n_keypoints, r.n_matches, r.n_inliers, r.inlier_ratio, r.reproj_rmse_px, r.inlier_coverage,
               r.visible_fraction, r.photometric_score, r.photometric_cells)
        self.metrics.iloc[i] = row
        if r.similarity_grid is not None:
            self.grids[i] = r.similarity_grid

    def subset(self, idx: np.ndarray) -> "LocalizationTable":
        """Table restricted to the frames ``idx`` (e.g. only the analysed frames)."""
        idx = np.asarray(idx, dtype=np.int64)
        return LocalizationTable(self.frame_timestamps_ns[idx], self.status[idx], self.H[idx],
                                 self.metrics.iloc[idx].reset_index(drop=True), self.grids[idx],
                                 self.ref_width, self.ref_height, self.meta,
                                 None if self.tracking is None else self.tracking.iloc[idx].reset_index(drop=True),
                                 None if self.review is None else self.review[idx])

    @property
    def localized(self) -> np.ndarray:
        return self.status == LOCALIZED

    def __len__(self) -> int:
        return len(self.frame_timestamps_ns)

    # ---------------------------------------------------------------- persistence
    def to_frame(self, recording_id: str = "") -> pd.DataFrame:
        df = pd.DataFrame({"recording id": recording_id, "scene frame index": np.arange(len(self)), TS: self.frame_timestamps_ns})
        df["localization status"] = self.status
        tr = self.tracking
        if tr is not None:
            df["detection status"] = tr["detection status"].to_numpy()
        df["reference image localized"] = self.localized
        if self.review is not None:  # only in exports with corrections
            df["review"] = pd.Series(self.review, dtype="string").replace("", pd.NA)
        for c in self.METRIC_COLUMNS:
            df[c] = self.metrics[c].to_numpy()
        if tr is not None:
            for c in self.TRACKING_COLUMNS[1:]:
                df[c] = tr[c].to_numpy(dtype=float)
        for c in ("keypoints", "matches", "inliers", "photometric cells") + (("tracked from frame", "tracking points") if tr is not None else ()):
            v = df[c].to_numpy(dtype=float)  # integer counts
            df[c] = pd.Series(np.where(np.isfinite(v), v, 0).astype(np.int64), dtype="Int64").mask(~np.isfinite(v)).to_numpy(dtype=object, na_value=pd.NA)
            df[c] = df[c].astype("Int64")
        for r in range(3):
            for c in range(3):
                df[f"h{r + 1}{c + 1}"] = self.H[:, r, c]
        return df

    def save(self, directory: str | Path, recording_id: str = "") -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.to_frame(recording_id).to_csv(directory / "localization.csv", index=False)
        np.savez_compressed(directory / "similarity_grids.npz", grids=self.grids)
        meta = dict(self.meta, ref_width=self.ref_width, ref_height=self.ref_height, n_frames=len(self))
        (directory / "localization_meta.json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def load(cls, directory: str | Path) -> "LocalizationTable":
        directory = Path(directory)
        df = pd.read_csv(directory / "localization.csv")
        meta = json.loads((directory / "localization_meta.json").read_text())
        grids = np.load(directory / "similarity_grids.npz")["grids"]
        H = np.stack([np.stack([df[f"h{r + 1}{c + 1}"].to_numpy(dtype=float) for c in range(3)], axis=1) for r in range(3)], axis=1)
        metrics = pd.DataFrame({c: df[c].to_numpy(dtype=float) for c in cls.METRIC_COLUMNS})
        return cls(df[TS].to_numpy(dtype=np.int64), df["localization status"].to_numpy(dtype=object), H, metrics, grids,
                   int(meta["ref_width"]), int(meta["ref_height"]), meta)


# --------------------------------------------------------------- synchronisation
def match_frames(sample_ts: np.ndarray, frame_ts: np.ndarray, method: str = "nearest", max_offset_ns: int | None = None):
    """Assign each sample timestamp to a scene frame.

    Returns ``(index, offset_ns)``: ``index`` is -1 where no frame qualifies and
    ``offset_ns = sample time - frame time``.

    ``nearest``: frame closest in time. ``backward``: latest frame at or before the
    sample (the frame on screen at that moment; Neon Player's convention).
    """
    sample_ts = np.asarray(sample_ts, dtype=np.int64)
    frame_ts = np.asarray(frame_ts, dtype=np.int64)
    n = len(frame_ts)
    if n == 0:
        return np.full(len(sample_ts), -1, dtype=np.int64), np.zeros(len(sample_ts), dtype=np.int64)
    right = np.searchsorted(frame_ts, sample_ts, side="right")  # frames with t <= sample
    back = right - 1
    if method == "backward":
        idx = back
    elif method == "nearest":
        fwd = np.minimum(right, n - 1)
        back_c = np.maximum(back, 0)
        d_back = np.abs(sample_ts - frame_ts[back_c])
        d_fwd = np.abs(frame_ts[fwd] - sample_ts)
        idx = np.where((back < 0) | (d_fwd < d_back), fwd, back_c)
    else:
        raise ValueError(f"unknown sync method: {method}")
    valid = idx >= 0
    offset = np.zeros(len(sample_ts), dtype=np.int64)
    offset[valid] = sample_ts[valid] - frame_ts[idx[valid]]
    if max_offset_ns is not None:
        valid &= np.abs(offset) <= max_offset_ns
    idx = np.where(valid, idx, -1)
    return idx, offset


def _apply_h_rows(H: np.ndarray, pts: np.ndarray):
    """Row-wise homography: H (n,3,3), pts (n,2) -> (mapped (n,2), w (n,))."""
    q = np.einsum("nij,nj->ni", H, np.column_stack((pts, np.ones(len(pts)))))
    w = q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = q[:, :2] / w[:, None]
    return out, w


def map_points(
    points_scene: np.ndarray, timestamps_ns: np.ndarray, table: LocalizationTable, camera: CameraModel,
    cfg: MappingConfig | None = None, window: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Map scene points with timestamps to reference coordinates, using the analysed frames only.

    If only every n-th frame was analysed (``frame_step`` > 1), samples are mapped through
    the analysed frames around them (interpolation then spans n frame intervals; the
    tolerance ``max_frame_offset_ms`` must be large enough, see
    :func:`neon_rim.pipeline.mapping_config_for_step`). Samples outside the analysed span get
    status ``outside_window``.
    """
    cfg = cfg or MappingConfig()
    processed = table.status != NOT_PROCESSED
    if processed.all() or not processed.any():
        return _map_points(points_scene, timestamps_ns, table, camera, cfg, window)
    pidx = np.flatnonzero(processed)
    out = _map_points(points_scene, timestamps_ns, table.subset(pidx), camera, cfg, window)
    f = out["frame"].to_numpy()
    out["frame"] = np.where(f >= 0, pidx[np.maximum(f, 0)], -1)
    ts = np.asarray(timestamps_ns, dtype=np.int64)
    t_first, t_last = table.frame_timestamps_ns[pidx[0]], table.frame_timestamps_ns[pidx[-1]]
    beyond = (ts < t_first) | (ts > t_last)
    out.loc[(out["status"] == NO_SCENE_FRAME).to_numpy() & beyond, "status"] = OUTSIDE_WINDOW
    return out


def _map_points(
    points_scene: np.ndarray, timestamps_ns: np.ndarray, table: LocalizationTable, camera: CameraModel,
    cfg: MappingConfig | None = None, window: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Map scene points with timestamps to reference coordinates.

    ``window`` (start, end) in ns restricts mapping to samples inside it; the others
    get status ``outside_window``.

    Returns a frame with columns ``status``, ``frame``, ``offset_ms``, ``x``, ``y``
    (reference px, NaN unless status is ``mapped``), ``similarity`` (local image
    similarity at the mapped position, NaN if undefined) and ``tracked`` (mapped through
    a frame with status ``tracked``).
    """
    cfg = cfg or MappingConfig()
    pts = np.asarray(points_scene, dtype=np.float64).reshape(-1, 2) + np.asarray(cfg.gaze_offset_px, dtype=np.float64)
    ts = np.asarray(timestamps_ns, dtype=np.int64)
    n = len(ts)
    tol = int(cfg.max_frame_offset_ms * 1e6)
    status = np.full(n, NOT_LOCALIZED, dtype=object)
    sync_used = np.full(n, "", dtype=object)
    xy = np.full((n, 2), np.nan)
    sim = np.full(n, np.nan)

    base_method = "backward" if cfg.sync == "backward" else "nearest"
    idx, offset = match_frames(ts, table.frame_timestamps_ns, base_method, tol)
    has_frame = idx >= 0
    status[~has_frame] = NO_SCENE_FRAME
    fstat = np.full(n, "", dtype=object)
    fstat[has_frame] = table.status[idx[has_frame]]
    status[has_frame & (fstat == NOT_PROCESSED)] = OUTSIDE_WINDOW

    und = camera.undistort_points(pts)
    gaze_ok = np.isfinite(und).all(axis=1)
    loc = has_frame & np.isin(fstat, HAS_HOMOGRAPHY)
    tracked = has_frame & (fstat == TRACKED)

    def project(frame_idx: np.ndarray, sel: np.ndarray):
        mapped, w = _apply_h_rows(table.H[frame_idx], und[sel])
        return mapped, w

    sel = np.flatnonzero(loc & gaze_ok)
    if len(sel):
        mapped, w = project(idx[sel], sel)
        good = w > 1e-12
        xy[sel[good]] = mapped[good]
        status[sel[good]] = MAPPED
        status[sel[~good]] = OFF_PLANE
        sync_used[sel[good]] = base_method if cfg.sync != "interpolate" else "nearest_fallback"

    if cfg.sync == "interpolate" and len(table) > 1:
        # blend the mappings through the two frames bracketing the sample
        b, _ = match_frames(ts, table.frame_timestamps_ns, "backward", None)
        f = b + 1
        ok = (b >= 0) & (f < len(table))
        bb, ff = np.where(ok, b, 0), np.where(ok, f, 0)
        tb, tf = table.frame_timestamps_ns[bb], table.frame_timestamps_ns[ff]
        ok &= (ts - tb <= tol) & (tf - ts <= tol) & (tf > tb)
        ok &= np.isin(table.status[bb], HAS_HOMOGRAPHY) & np.isin(table.status[ff], HAS_HOMOGRAPHY) & gaze_ok
        sel = np.flatnonzero(ok)
        if len(sel):
            p0, w0 = project(bb[sel], sel)
            p1, w1 = project(ff[sel], sel)
            a = ((ts[sel] - tb[sel]) / (tf[sel] - tb[sel]))[:, None]
            good = (w0 > 1e-12) & (w1 > 1e-12)
            xy[sel[good]] = ((1 - a) * p0 + a * p1)[good]
            status[sel[good]] = MAPPED
            sync_used[sel[good]] = "interpolated"
            tracked[sel[good]] = ((table.status[bb[sel]] == TRACKED) | (table.status[ff[sel]] == TRACKED))[good]

    if cfg.sync == "interpolate" and not cfg.interpolation_fallback:
        # Without both bracketing frames the sample is not mapped: nearest-frame mapping
        # next to a failed frame (typically fast head motion) produced gross errors in
        # the synthetic benchmarks.
        fb = np.flatnonzero(sync_used == "nearest_fallback")
        if len(fb):
            b, _ = match_frames(ts[fb], table.frame_timestamps_ns, "backward", None)
            bracket = (b >= 0) & (b + 1 < len(table))
            bb = np.where(bracket, b, 0)
            ff = np.where(bracket, b + 1, 0)
            bracket &= (ts[fb] - table.frame_timestamps_ns[bb] <= tol) & (table.frame_timestamps_ns[ff] - ts[fb] <= tol)
            status[fb] = np.where(bracket, BRACKET_NOT_LOCALIZED, NO_SCENE_FRAME)
            sync_used[fb] = ""
    status[(has_frame) & (fstat != NOT_PROCESSED) & ~gaze_ok] = INVALID_GAZE
    if window is not None:
        status[(ts < window[0]) | (ts > window[1])] = OUTSIDE_WINDOW
    xy[status != MAPPED] = np.nan
    sync_used[status != MAPPED] = ""
    tracked &= status == MAPPED

    # local image similarity at the mapped position (from the assigned frame's grid)
    m = np.flatnonzero(status == MAPPED)
    if len(m) and table.grids.size:
        rows_n, cols_n = table.grids.shape[1:]
        col = np.floor((xy[m, 0] + 0.5) / table.ref_width * cols_n)
        row = np.floor((xy[m, 1] + 0.5) / table.ref_height * rows_n)
        inside = (col >= 0) & (col < cols_n) & (row >= 0) & (row < rows_n)
        mi = m[inside]
        g = table.grids[idx[mi], row[inside].astype(int), col[inside].astype(int)].astype(np.float64)
        g[g == GRID_UNDEFINED] = np.nan
        sim[mi] = g / 100.0

    return pd.DataFrame({
        "status": status, "frame": idx, "offset_ms": np.where(has_frame, offset / 1e6, np.nan),
        "x": xy[:, 0], "y": xy[:, 1], "similarity": sim, "sync": sync_used, "tracked": tracked,
    })


def _inside(x: np.ndarray, y: np.ndarray, w: int, h: int) -> np.ndarray:
    return (x >= -0.5) & (x <= w - 0.5) & (y >= -0.5) & (y <= h - 0.5)


def map_gaze(gaze: pd.DataFrame, table: LocalizationTable, camera: CameraModel, cfg: MappingConfig | None = None,
             recording_id: str = "", window: tuple[int, int] | None = None) -> pd.DataFrame:
    """Map all gaze samples. One output row per input row (see docs/output_format.md)."""
    cfg = cfg or MappingConfig()
    m = map_points(gaze[[GX, GY]].to_numpy(dtype=float), gaze[TS].to_numpy(), table, camera, cfg, window)
    mapped = (m["status"] == MAPPED).to_numpy()
    x, y = m["x"].to_numpy(), m["y"].to_numpy()
    inside = _inside(x, y, table.ref_width, table.ref_height)
    out = pd.DataFrame()
    if "source row" in gaze.columns:
        out["source row"] = gaze["source row"].to_numpy()
    if "section id" in gaze.columns:
        out["section id"] = gaze["section id"].to_numpy()
    out["recording id"] = gaze["recording id"].to_numpy() if "recording id" in gaze.columns else recording_id
    out[TS] = gaze[TS].to_numpy()
    out["mapping status"] = m["status"].to_numpy()
    # boolean with missing values (empty in the CSV) where the sample was not mapped
    out["gaze detected in reference image"] = pd.Series(inside, dtype="boolean").where(mapped).to_numpy(dtype=object, na_value=pd.NA)
    out["gaze detected in reference image"] = out["gaze detected in reference image"].astype("boolean")
    out["gaze position in reference image x [px]"] = x
    out["gaze position in reference image y [px]"] = y
    out["gaze position in reference image x [normalized]"] = (x + 0.5) / table.ref_width
    out["gaze position in reference image y [normalized]"] = (y + 0.5) / table.ref_height
    sim = m["similarity"].to_numpy()
    out["local image similarity"] = sim
    occl = pd.Series(sim < cfg.occlusion_similarity_threshold, dtype="boolean").where(mapped & inside & np.isfinite(sim))
    out["possibly occluded"] = occl.to_numpy(dtype=object, na_value=pd.NA)
    out["possibly occluded"] = out["possibly occluded"].astype("boolean")
    frame = m["frame"].to_numpy()
    out["scene frame index"] = pd.Series(frame, dtype="Int64").mask(frame < 0).to_numpy(dtype=object, na_value=pd.NA)
    out["scene frame index"] = out["scene frame index"].astype("Int64")
    fi = np.where(frame >= 0, frame, 0)
    out["scene frame timestamp [ns]"] = pd.array(np.where(frame >= 0, table.frame_timestamps_ns[fi], 0), dtype="Int64")
    out.loc[frame < 0, "scene frame timestamp [ns]"] = pd.NA
    out["frame time offset [ms]"] = m["offset_ms"].to_numpy()
    out["frame sync"] = pd.Series(m["sync"].to_numpy(), dtype="string").replace("", pd.NA)
    fstat = pd.Series(np.where(frame >= 0, table.status[fi], ""), dtype="string")
    out["frame localization status"] = fstat.mask(frame < 0)
    if table.tracking is not None:  # only in exports with tracking
        out["mapped via tracked frame"] = pd.array(m["tracked"].to_numpy(), dtype="boolean")
        out.loc[~mapped, "mapped via tracked frame"] = pd.NA
    for c in ("fixation id", "blink id"):
        if c in gaze.columns:
            out[c] = pd.array(gaze[c], dtype="Int64")
    if "worn" in gaze.columns:
        out["worn"] = gaze["worn"].to_numpy()
    out[GX] = gaze[GX].to_numpy()
    out[GY] = gaze[GY].to_numpy()
    return out


def fixation_table(gaze: pd.DataFrame, fixations: pd.DataFrame | None) -> pd.DataFrame | None:
    """Fixation list to map: the recording's fixation table, or one derived from gaze 'fixation id'."""
    if fixations is not None and len(fixations):
        return fixations
    if "fixation id" in gaze.columns and gaze["fixation id"].notna().any():
        g = gaze[gaze["fixation id"].notna()]
        grp = g.groupby(g["fixation id"].astype(np.int64))
        f = pd.DataFrame({
            "fixation id": grp[TS].min().index.to_numpy(),
            "start timestamp [ns]": grp[TS].min().to_numpy(),
            "end timestamp [ns]": grp[TS].max().to_numpy(),
            "fixation x [px]": grp[GX].mean().to_numpy(),
            "fixation y [px]": grp[GY].mean().to_numpy(),
        })
        f["duration [ms]"] = (f["end timestamp [ns]"] - f["start timestamp [ns]"]) / 1e6
        return f.sort_values("start timestamp [ns]").reset_index(drop=True)
    return None


def fixation_sample_indices(fixations: pd.DataFrame, gaze: pd.DataFrame) -> list[np.ndarray]:
    """Row positions in ``gaze`` of each fixation's samples: same ``fixation id`` or, failing that,
    timestamp within [start, end] (``gaze`` sorted by time)."""
    ts = gaze[TS].to_numpy()
    by_id = None
    if "fixation id" in gaze.columns and gaze["fixation id"].notna().any():
        fid_col = gaze["fixation id"].to_numpy(dtype=float, na_value=np.nan)
        order = np.argsort(fid_col, kind="stable")
        by_id = (order, fid_col[order])
    out = []
    for fid, t0, t1 in zip(fixations["fixation id"], fixations["start timestamp [ns]"], fixations["end timestamp [ns]"]):
        sel = np.zeros(0, dtype=np.int64)
        if by_id is not None:
            order, sorted_ids = by_id
            sel = order[np.searchsorted(sorted_ids, fid, "left"):np.searchsorted(sorted_ids, fid, "right")]
        if len(sel) == 0:
            sel = np.arange(np.searchsorted(ts, int(t0), "left"), np.searchsorted(ts, int(t1), "right"))
        out.append(sel)
    return out


def map_fixations(
    fixations: pd.DataFrame | None, mapped_gaze: pd.DataFrame, table: LocalizationTable, camera: CameraModel,
    cfg: MappingConfig | None = None, recording_id: str = "", window: tuple[int, int] | None = None,
) -> pd.DataFrame | None:
    """Map fixations through their constituent gaze samples.

    The reference position of a fixation is the mean of its *mapped* gaze samples
    (the convention of Pupil Cloud's Reference Image Mapper); the median, the number
    and fraction of mapped samples and the dispersion are reported alongside.
    Samples belong to a fixation if they carry its ``fixation id`` or, failing that,
    if their timestamp lies within [start, end].

    If a fixation has no gaze samples at all (e.g. gaze data were trimmed), its
    scene-space centroid is mapped through the frame nearest to its midpoint and
    ``mapping method`` is set to ``centroid``.
    """
    if fixations is None:
        return None
    cfg = cfg or MappingConfig()
    W, Hh = table.ref_width, table.ref_height
    gx = mapped_gaze["gaze position in reference image x [px]"].to_numpy()
    gy = mapped_gaze["gaze position in reference image y [px]"].to_numpy()
    gstat = mapped_gaze["mapping status"].to_numpy()
    gsim = mapped_gaze["local image similarity"].to_numpy()
    gtrk = mapped_gaze["mapped via tracked frame"].fillna(False).to_numpy(dtype=bool) if "mapped via tracked frame" in mapped_gaze else None

    if window is not None:  # fixations that overlap the analysis window
        keep = (fixations["end timestamp [ns]"] >= window[0]) & (fixations["start timestamp [ns]"] <= window[1])
        fixations = fixations[keep]
    rows = []
    for f, sel in zip(fixations.itertuples(index=False), fixation_sample_indices(fixations, mapped_gaze)):
        rec = dict(zip(fixations.columns, f))
        fid = int(rec["fixation id"])
        t0, t1 = int(rec["start timestamp [ns]"]), int(rec["end timestamp [ns]"])
        n = len(sel)
        row = {
            "recording id": rec.get("recording id", recording_id),
            "fixation id": fid,
            "start timestamp [ns]": t0,
            "end timestamp [ns]": t1,
            "duration [ms]": float(rec.get("duration [ms]", (t1 - t0) / 1e6)),
            "mapping status": NOT_LOCALIZED, "mapping method": "gaze_samples",
            "fixation detected in reference image": None,
            "fixation x [px]": np.nan, "fixation y [px]": np.nan,
            "fixation x [normalized]": np.nan, "fixation y [normalized]": np.nan,
            "fixation median x [px]": np.nan, "fixation median y [px]": np.nan,
            "dispersion x [px]": np.nan, "dispersion y [px]": np.nan,
            "gaze samples": n, "mapped gaze samples": 0, "mapped sample fraction": np.nan,
            "samples in reference image fraction": np.nan, "mean local image similarity": np.nan,
        }
        if "section id" in rec:
            row = {"section id": rec["section id"], **row}
        if n == 0:
            row["mapping method"] = "centroid"
            cx, cy = rec.get("fixation x [px]", np.nan), rec.get("fixation y [px]", np.nan)
            m = map_points(np.array([[cx, cy]], dtype=float), np.array([(t0 + t1) // 2]), table, camera, cfg, window)
            st = m["status"].iloc[0]
            row["mapping status"] = st
            if st == MAPPED:
                x, y = float(m["x"].iloc[0]), float(m["y"].iloc[0])
                row.update({"fixation x [px]": x, "fixation y [px]": y, "fixation median x [px]": x, "fixation median y [px]": y,
                            "fixation x [normalized]": (x + 0.5) / W, "fixation y [normalized]": (y + 0.5) / Hh,
                            "fixation detected in reference image": bool(_inside(np.array([x]), np.array([y]), W, Hh)[0]),
                            "mean local image similarity": float(m["similarity"].iloc[0])})
            if gtrk is not None:
                row["tracked gaze samples"] = int(st == MAPPED and bool(m["tracked"].iloc[0]))
            rows.append(row)
            continue
        ok = gstat[sel] == MAPPED
        k = int(ok.sum())
        row["mapped gaze samples"] = k
        row["mapped sample fraction"] = k / n
        if gtrk is not None:
            row["tracked gaze samples"] = int(gtrk[sel][ok].sum())
        if k == 0:
            # most frequent reason among the fixation's samples
            vals, counts = np.unique(gstat[sel].astype(str), return_counts=True)
            row["mapping status"] = str(vals[np.argmax(counts)])
            rows.append(row)
            continue
        x, y = gx[sel][ok], gy[sel][ok]
        mx, my = float(x.mean()), float(y.mean())
        row.update({
            "mapping status": MAPPED if k / n >= cfg.min_fixation_mapped_fraction else "partially_mapped",
            "fixation x [px]": mx, "fixation y [px]": my,
            "fixation x [normalized]": (mx + 0.5) / W, "fixation y [normalized]": (my + 0.5) / Hh,
            "fixation median x [px]": float(np.median(x)), "fixation median y [px]": float(np.median(y)),
            "dispersion x [px]": float(x.std(ddof=0)), "dispersion y [px]": float(y.std(ddof=0)),
            "fixation detected in reference image": bool(_inside(np.array([mx]), np.array([my]), W, Hh)[0]),
            "samples in reference image fraction": float(_inside(x, y, W, Hh).mean()),
        })
        s = gsim[sel][ok]
        if np.isfinite(s).any():
            row["mean local image similarity"] = float(np.nanmean(s))
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out["fixation detected in reference image"] = pd.array(out["fixation detected in reference image"], dtype="boolean")
        if gtrk is not None:  # next to the other sample counts
            out.insert(out.columns.get_loc("mapped gaze samples") + 1, "tracked gaze samples", out.pop("tracked gaze samples"))
    return out
