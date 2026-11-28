"""Filling short gaps of the localization by optical-flow tracking (development plan item 6; off by default).

Frames are localized independently (``neon_rim.localization``); during fast head movement some of them fail,
mostly because of motion blur. A *gap* is a run of frames that are not localized with a localized frame on
both sides. For a gap of at most ``max_gap_frames`` frames, points of the reference in both localized frames
(corners found on the reference, with their reference positions from the frame's homography) are tracked into
it, frame by frame, with pyramidal Lucas-Kanade optical flow in the recorded image, and in every frame a
homography is estimated from the tracked points and their reference positions (MAGSAC++ and a least-squares
refit, on lens-undistorted coordinates as for localization). A frame of the gap gets status
``tracked`` - never ``localized`` - only if every check passes; otherwise it stays unlocalized and its status
names the check that failed:

* ``tracking_gap_too_long``: the gap has more than ``max_gap_frames`` frames (it is not tracked);
* ``tracking_too_few_points``: in some frame of the gap fewer than ``min_points`` points were left in one of
  the two directions (lost, outside the image, or not consistent with one homography); the gap is rejected;
* ``tracking_forward_backward_error``: as before, but mostly because points tracked back to the previous frame
  missed their start by more than ``max_fb_error_px``;
* ``tracking_sides_disagree``: the two directions differ by more than ``max_disagreement_px`` reference px in
  this frame (largest difference at the reference positions of the points tracked into it), or a direction
  tracked across the whole gap does not match the localized frame on the other side there (then the whole gap
  is rejected);
* ``tracking_implausible_geometry``: as for localization (convex, not mirrored, not too small or stretched);
* ``tracking_photometric_mismatch``: the dense similarity between the rectified frame and the reference is
  below ``min_photometric_score``, or too little of it is visible to compare (never skipped, unlike for
  localization).

Corners rather than the frames' SIFT inliers are tracked, and the directions are compared where they have points
(not over the whole image) and in reference px (not scene px): measured in docs/testing.md, section 1l. The
homography of a tracked frame is the estimate from the nearer side. Frames before the first and after the
last localized frame of the analysed range have no localized frame on both sides and keep their status. The
result is a copy of the table: cached localizations are never changed, and ``detection status`` keeps the
result of the frame's own localization.
"""

from __future__ import annotations

import time
from typing import Callable, Iterator

import cv2
import numpy as np
import pandas as pd

from .config import TrackingConfig
from .localization import LOCALIZED, TRACKED, FrameLocalizer, apply_homography
from .mapping import NOT_PROCESSED, LocalizationTable

TRACKING_REJECTION_REASONS = (
    "tracking_gap_too_long",
    "tracking_too_few_points",
    "tracking_forward_backward_error",
    "tracking_sides_disagree",
    "tracking_implausible_geometry",
    "tracking_photometric_mismatch",
)
# pyramidal Lucas-Kanade: 21-px window, 4 pyramid levels (follows ~100 px of motion between two frames)
LK = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def corner_points(localizer: FrameLocalizer, gray: np.ndarray, H_scene_to_ref: np.ndarray, n: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Points to track from a localized frame: Shi-Tomasi corners at least 10 px inside the projected outline of the
    reference (recorded px) and their reference positions through the frame's homography."""
    outline = localizer.project_outline(H_scene_to_ref, 24)
    ok = np.isfinite(outline).all(axis=1)
    mask = np.zeros(gray.shape[:2], np.uint8)
    if ok.sum() >= 3:
        cv2.fillPoly(mask, [np.round(outline[ok]).astype(np.int32)], 255)
        mask = cv2.erode(mask, np.ones((21, 21), np.uint8))  # the 21-px LK window stays on the reference
    c = cv2.goodFeaturesToTrack(gray, n, 0.01, 7, mask=mask)
    if c is None:
        return np.zeros((0, 2)), np.zeros((0, 2))
    c = c.reshape(-1, 2).astype(np.float64)
    r, _ = apply_homography(H_scene_to_ref, localizer.camera.undistort_points(c))
    keep = np.isfinite(r).all(axis=1) & localizer.ref.contains(r)
    return c[keep], r[keep]


def find_gaps(status: np.ndarray, start: int, stop: int, fill_skipped: bool = False) -> list[tuple[int, int]]:
    """(first, last) frame of every run of non-localized frames in [start, stop) with a localized frame on both
    sides that contains a frame that failed localization (``fill_skipped``: also runs of frames not analysed)."""
    loc = np.flatnonzero(status[start:stop] == LOCALIZED) + start
    return [(int(p) + 1, int(q) - 1) for p, q in zip(loc[:-1], loc[1:])
            if q - p > 1 and (fill_skipped or (status[p + 1:q] != NOT_PROCESSED).any())]


def _fit(src: np.ndarray, dst: np.ndarray, thr: float):
    """Homography src -> dst (MAGSAC++ and a least-squares refit on its inliers) and the inlier mask."""
    def err(H):
        p, _ = apply_homography(H, src)
        e = np.linalg.norm(p - dst, axis=1)
        return np.where(np.isfinite(e), e, np.inf)

    H, _ = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, thr, maxIters=2000, confidence=0.999)
    if H is None or not np.isfinite(H).all():
        return None, None
    inl = err(H) < thr
    if inl.sum() >= 8:
        H2, _ = cv2.findHomography(src[inl], dst[inl], 0)
        if H2 is not None and np.isfinite(H2).all() and (err(H2) < thr).sum() >= inl.sum():
            H, inl = H2, err(H2) < thr
    return H, inl


def _chain(grays: list[np.ndarray], start_pts: np.ndarray, ref_pts: np.ndarray, localizer: FrameLocalizer,
           cfg: TrackingConfig) -> list[dict]:
    """Track ``start_pts`` (recorded px in ``grays[0]``) frame by frame; one entry per frame of ``grays[1:]`` with
    ``H`` (reference -> undistorted scene px), or ``reason`` from the first frame that failed on."""
    pts, ref = start_pts.astype(np.float32).reshape(-1, 1, 2), ref_pts
    h, w = grays[0].shape[:2]
    out: list[dict] = []
    failed = None
    for k in range(1, len(grays)):
        if failed:
            out.append({"reason": failed})
            continue
        entry: dict = {"points": 0, "fb": np.nan, "reason": None}
        if len(pts):
            nxt, s1, _ = cv2.calcOpticalFlowPyrLK(grays[k - 1], grays[k], pts, None, **LK)
            back, s2, _ = cv2.calcOpticalFlowPyrLK(grays[k], grays[k - 1], nxt, None, **LK)
            p = nxt.reshape(-1, 2).astype(np.float64)
            fb = np.linalg.norm((back - pts).reshape(-1, 2), axis=1)
            flow = (s1.ravel() == 1) & (s2.ravel() == 1) & (p[:, 0] >= 0) & (p[:, 0] <= w - 1) & (p[:, 1] >= 0) & (p[:, 1] <= h - 1)
            fb_ok = fb <= cfg.max_fb_error_px
            und = localizer.camera.undistort_points(p)
            ok = flow & fb_ok & np.isfinite(und).all(axis=1)
            entry.update(points=int(ok.sum()), fb=float(np.median(fb[flow])) if flow.any() else np.nan)
            H, inl = _fit(ref[ok], und[ok], localizer.cfg.ransac_threshold_px) if ok.sum() >= cfg.min_points else (None, None)
        if not len(pts) or H is None or inl.sum() < cfg.min_points:
            fb_lost = len(pts) and ok.sum() < cfg.min_points and (flow & ~fb_ok).sum() > (~flow).sum()
            failed = "tracking_forward_backward_error" if fb_lost else "tracking_too_few_points"
            out.append(entry | {"reason": failed})
            continue
        keep = np.flatnonzero(ok)[inl]  # points off the homography (e.g. on an occluder) are not tracked further
        pts, ref = nxt[keep], ref[keep]
        out.append(entry | {"H": H, "points": len(keep), "ref": ref})
    return out


def _disagreement(H1: np.ndarray, H2: np.ndarray, *ref_pts: np.ndarray) -> float:
    """Largest disagreement of two homographies (reference -> undistorted scene) in reference px - the unit of gaze
    errors: the scene point one of them puts at a reference point is mapped back with the other, in both directions.
    Evaluated at ``ref_pts``, where tracked points constrain them (elsewhere every estimate extrapolates)."""
    p = np.vstack(ref_pts)
    d = np.maximum(np.linalg.norm(apply_homography(np.linalg.inv(H2), apply_homography(H1, p)[0])[0] - p, axis=1),
                   np.linalg.norm(apply_homography(np.linalg.inv(H1), apply_homography(H2, p)[0])[0] - p, axis=1))
    return float(d.max()) if len(d) and np.isfinite(d).all() else np.inf


def track_gap(localizer: FrameLocalizer, grays: list[np.ndarray], H_a: np.ndarray, H_b: np.ndarray,
              pts_a: tuple[np.ndarray, np.ndarray], pts_b: tuple[np.ndarray, np.ndarray], cfg: TrackingConfig) -> list[dict]:
    """Track one gap. ``grays``: frames A..B, where A and B are localized (``H_a``, ``H_b``: scene -> reference;
    ``pts_*``: their points to track, see :func:`corner_points`). One result per frame A+1..B-1: ``status``, ``H`` (scene -> reference) and
    ``grid`` if tracked, and the values of the checks (``from`` = 0 for A, -1 for B)."""
    n_gap = len(grays) - 2
    fwd = _chain(grays, *pts_a, localizer, cfg)  # frames A+1 .. B
    bwd = _chain(grays[::-1], *pts_b, localizer, cfg)  # frames B-1 .. A
    reason = next((e["reason"] for e in fwd + bwd if e["reason"]), None)
    closure = np.nan
    if reason is None:  # each direction, tracked across the whole gap, must meet the other side's localization
        closure = max(_disagreement(fwd[-1]["H"], np.linalg.inv(H_b), fwd[-1]["ref"], pts_b[1]),
                      _disagreement(bwd[-1]["H"], np.linalg.inv(H_a), bwd[-1]["ref"], pts_a[1]))
        if not closure <= cfg.max_disagreement_px:
            reason = "tracking_sides_disagree"
    out = []
    for j in range(1, n_gap + 1):  # frame A + j
        e_l, e_r = fwd[j - 1], bwd[n_gap - j]
        left = j <= n_gap + 1 - j  # nearer to A
        e = e_l if left else e_r
        r = {"status": reason, "from": 0 if left else -1, "points": e.get("points", np.nan), "fb": e.get("fb", np.nan),
             "disagreement": closure, "photometric": np.nan}
        if reason is None:
            r["disagreement"] = max(closure, _disagreement(e_l["H"], e_r["H"], e_l["ref"], e_r["ref"]))
            H = e["H"]
            score, cells, _, grid = localizer._photometric(grays[j], H)
            r["photometric"] = score
            if not r["disagreement"] <= cfg.max_disagreement_px:
                r["status"] = "tracking_sides_disagree"
            elif not localizer._geometry_ok(H, e["ref"].mean(axis=0)):
                r["status"] = "tracking_implausible_geometry"
            elif cells < localizer.cfg.min_photometric_cells or not score >= cfg.min_photometric_score:
                r["status"] = "tracking_photometric_mismatch"
            else:
                H_s2r = np.linalg.inv(H)  # normalised as for localization: positive w on the visible side
                c, _ = apply_homography(H, e["ref"].mean(axis=0)[None])
                _, wv = apply_homography(H_s2r, c)
                r.update(status=TRACKED, H=H_s2r / np.linalg.norm(H_s2r) * (1.0 if wv[0] > 0 else -1.0), grid=grid)
        out.append(r)
    return out


def _gap_frames(recording, gaps: list[tuple[int, int]], should_cancel: Callable[[], bool] | None,
                slack: int = 30) -> Iterator[tuple[tuple[int, int], dict[int, np.ndarray]]]:
    """Yield (gap, grey frames gap start - 1 .. gap end + 1); gaps less than ``slack`` frames apart share one
    sequential decoding pass, others are reached by seeking."""
    spans: list[list] = []
    for g0, g1 in gaps:
        if spans and g0 - 1 <= spans[-1][1] + slack:
            spans[-1][1] = g1 + 1
            spans[-1][2].append((g0, g1))
        else:
            spans.append([g0 - 1, g1 + 1, [(g0, g1)]])
    for lo, hi, members in spans:
        need = {i for g0, g1 in members for i in range(g0 - 1, g1 + 2)}
        buf: dict[int, np.ndarray] = {}
        for i, frame in recording.frames(lo, hi + 1):
            if should_cancel is not None and should_cancel():
                from .pipeline import Cancelled  # noqa: PLC0415 - pipeline imports this module

                raise Cancelled()
            if i in need:
                buf[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            while members and members[0][1] + 1 == i:
                g0, g1 = members.pop(0)
                yield (g0, g1), {k: buf[k] for k in range(g0 - 1, g1 + 2)}
                buf = {k: v for k, v in buf.items() if not members or k >= members[0][0] - 1}


def track_gaps(recording, localizer: FrameLocalizer, table: LocalizationTable, frame_range: tuple[int, int],
               cfg: TrackingConfig, fill_skipped: bool = False, should_cancel: Callable[[], bool] | None = None,
               progress: Callable[[str, float], None] | None = None) -> tuple[LocalizationTable, dict]:
    """Copy of ``table`` with the gaps in ``frame_range`` tracked (see the module docstring) and a summary.

    ``fill_skipped`` (measurements only): also track frames that were not analysed (``frame_step`` > 1); a
    rejected one stays ``not_processed``, so that gaze is mapped across it as without tracking."""
    t0 = time.perf_counter()
    st = table.status
    n = len(table)
    trk = pd.DataFrame({"detection status": st.copy(), **{c: np.full(n, np.nan) for c in LocalizationTable.TRACKING_COLUMNS[1:]}})
    out = LocalizationTable(table.frame_timestamps_ns, st.copy(), table.H.copy(), table.metrics, table.grids.copy(),
                            table.ref_width, table.ref_height, table.meta, trk)
    gaps = find_gaps(st, *frame_range, fill_skipped)
    short = [g for g in gaps if g[1] - g[0] + 1 <= cfg.max_gap_frames]
    for g0, g1 in gaps:
        if g1 - g0 + 1 > cfg.max_gap_frames:
            failed = np.flatnonzero(st[g0:g1 + 1] != NOT_PROCESSED) + g0
            out.status[failed] = "tracking_gap_too_long"
    anchors: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k, ((g0, g1), grays) in enumerate(_gap_frames(recording, short, should_cancel)):
        a, b = g0 - 1, g1 + 1
        for i in (a, b):
            if i not in anchors:
                anchors[i] = corner_points(localizer, grays[i], table.H[i])
        results = track_gap(localizer, [grays[i] for i in range(a, b + 1)], table.H[a], table.H[b], anchors[a], anchors[b], cfg)
        for i, r in zip(range(g0, g1 + 1), results):
            if st[i] == NOT_PROCESSED and not (fill_skipped and r["status"] == TRACKED):
                continue  # skipped frames are only passed through
            out.status[i] = r["status"]
            trk.loc[i, list(LocalizationTable.TRACKING_COLUMNS[1:])] = [
                a if r["from"] == 0 else b, r["points"], r["fb"], r["disagreement"], r["photometric"]]
            if r["status"] == TRACKED:
                out.H[i], out.grids[i] = r["H"], r["grid"]
        anchors = {i: v for i, v in anchors.items() if i >= b}
        if progress:
            progress("tracking gaps", (k + 1) / len(short))
    reasons = pd.Series(out.status[np.isin(out.status, TRACKING_REJECTION_REASONS)]).value_counts()
    info = {"gaps": len(gaps), "gaps_longer_than_max": len(gaps) - len(short), "frames_tracked": int((out.status == TRACKED).sum()),
            "rejected": {str(k): int(v) for k, v in reasons.items()}, "seconds": round(time.perf_counter() - t0, 2)}
    return out, info
