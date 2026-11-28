"""Visual validation: scene frame and reference image side by side.

The purpose is to let a researcher *see* whether the mapping is right before using
the numbers: the projected outline of the reference image is drawn on the scene
frame, the gaze point is drawn in the scene and at its mapped position on the
reference image, and every frame states its localization status.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .localization import LOCALIZED, REJECTED, TRACKED, FrameLocalizer
from .mapping import MANUAL, MAPPED, NOT_PROCESSED, LocalizationTable
from .recording import GX, GY, Recording
from .viz import INK, STATUS_CRITICAL, STATUS_GOOD, SERIES_2, SURFACE, bgr

PANEL_H = 540
TRACKED_COLOUR = "#fbb315"  # the report's colour for tracked frames (status 'warning')
REVIEW_COLOUR = "#8f4fd1"  # the report's colour for frames rejected in review and fixations placed by hand
SCENE_W = 720
REF_W = 480


def _fit(img: np.ndarray, w: int, h: int, fill=(40, 40, 40)):
    """Resize ``img`` to fit in (w, h); returns canvas, scale and offset."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    canvas = np.full((h, w, 3), fill, np.uint8)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, s, (ox, oy)


def _badge(img, text: str, good: bool, colour: str | None = None):
    """Status badge: icon + label (never colour alone)."""
    col = bgr(colour or (STATUS_GOOD if good else STATUS_CRITICAL))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(img, (8, 8), (44 + tw, 36), (255, 255, 255), -1)
    cv2.rectangle(img, (8, 8), (44 + tw, 36), col, 2)
    if good:  # check mark
        cv2.polylines(img, [np.array([[16, 22], [22, 28], [32, 15]], np.int32)], False, col, 2, cv2.LINE_AA)
    else:  # cross
        cv2.line(img, (17, 15), (31, 29), col, 2, cv2.LINE_AA)
        cv2.line(img, (31, 15), (17, 29), col, 2, cv2.LINE_AA)
    cv2.putText(img, text, (38, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr(INK), 1, cv2.LINE_AA)


def _marker(img, p, r=13):
    c = (int(round(p[0])), int(round(p[1])))
    cv2.circle(img, c, r + 2, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(img, c, r, bgr(SERIES_2), 3, cv2.LINE_AA)
    cv2.circle(img, c, 2, bgr(SERIES_2), -1, cv2.LINE_AA)


class ValidationRenderer:
    """Renders side-by-side validation frames for one mapping run."""

    def __init__(self, reference_bgr: np.ndarray, localizer: FrameLocalizer, table: LocalizationTable, mapped_gaze: pd.DataFrame,
                 fixations: pd.DataFrame | None = None):
        self.loc = localizer
        hand = fixations[fixations["mapping method"] == MANUAL] if fixations is not None and len(fixations) else None
        self._hand = None if hand is None or not len(hand) else hand[  # fixations placed by hand (corrections)
            ["start timestamp [ns]", "end timestamp [ns]", "fixation x [px]", "fixation y [px]"]].to_numpy(dtype=float)
        self.table = table
        self.ref_panel, self.ref_scale, self.ref_off = _fit(reference_bgr, REF_W, PANEL_H, bgr(SURFACE))
        self.ref_shape = reference_bgr.shape[:2]
        g = mapped_gaze[mapped_gaze["scene frame index"].notna()]
        frame_idx = g["scene frame index"].to_numpy(dtype=np.int64)
        order = np.argsort(frame_idx, kind="stable")
        self._fi = frame_idx[order]
        self._scene = g[[GX, GY]].to_numpy(dtype=float)[order]
        self._ref = g[["gaze position in reference image x [px]", "gaze position in reference image y [px]"]].to_numpy(dtype=float)[order]
        self._status = g["mapping status"].to_numpy()[order]
        self._occl = g["possibly occluded"].astype("string").str.upper().eq("TRUE").fillna(False).to_numpy(dtype=bool)[order]
        self._t0 = int(table.frame_timestamps_ns[0]) if len(table) else 0
        self._trail: list[tuple[int, np.ndarray]] = []

    def _samples(self, i: int):
        a, b = np.searchsorted(self._fi, i, "left"), np.searchsorted(self._fi, i, "right")
        return self._scene[a:b], self._ref[a:b], self._status[a:b], self._occl[a:b]

    def render(self, i: int, frame_bgr: np.ndarray) -> np.ndarray:
        """Compose the validation image for scene frame ``i``."""
        tbl = self.table
        H_img, W_img = frame_bgr.shape[:2]
        scene = cv2.resize(frame_bgr, (SCENE_W, PANEL_H), interpolation=cv2.INTER_AREA)
        sx, sy = SCENE_W / W_img, PANEL_H / H_img
        status = tbl.status[i]
        localized = status in (LOCALIZED, TRACKED)  # has a homography; gaze is mapped
        line = bgr(STATUS_GOOD if status == LOCALIZED else TRACKED_COLOUR)
        if localized:
            outline = self.loc.project_outline(tbl.H[i])
            pts = np.column_stack(((outline[:, 0] + 0.5) * sx - 0.5, (outline[:, 1] + 0.5) * sy - 0.5))
            seg = []
            for p in pts:  # split the polyline where the outline is not representable (outside the lens model)
                if np.isfinite(p).all():
                    seg.append(p)
                elif len(seg) > 1:
                    cv2.polylines(scene, [np.round(seg).astype(np.int32)], False, (255, 255, 255), 4, cv2.LINE_AA)
                    cv2.polylines(scene, [np.round(seg).astype(np.int32)], False, line, 2, cv2.LINE_AA)
                    seg = []
                else:
                    seg = []
            if len(seg) > 1:
                cv2.polylines(scene, [np.round(seg).astype(np.int32)], False, (255, 255, 255), 4, cv2.LINE_AA)
                cv2.polylines(scene, [np.round(seg).astype(np.int32)], False, line, 2, cv2.LINE_AA)
            if status == TRACKED:
                t = tbl.tracking.iloc[i]
                _badge(scene, f"TRACKED from frame {int(t['tracked from frame'])}  points {int(t['tracking points'])}  "
                              f"sides differ {t['tracking side disagreement [px]']:.1f} ref px", True, TRACKED_COLOUR)
            else:
                n_inl = tbl.metrics["inliers"].iloc[i]
                _badge(scene, f"LOCALIZED  inliers {int(n_inl)}  rmse {tbl.metrics['reprojection rmse [px]'].iloc[i]:.1f} px", True)
        elif status == NOT_PROCESSED:
            _badge(scene, "NOT PROCESSED", False)
        elif status == REJECTED:  # the automatic detection, dashed, with the reviewer's verdict
            outline = self.loc.project_outline(tbl.H[i])
            pts = np.column_stack(((outline[:, 0] + 0.5) * sx - 0.5, (outline[:, 1] + 0.5) * sy - 0.5))
            for p0, p1 in zip(pts[:-1:2], pts[1::2]):
                if np.isfinite(p0).all() and np.isfinite(p1).all():
                    cv2.line(scene, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), bgr(REVIEW_COLOUR), 2, cv2.LINE_AA)
            _badge(scene, f"REJECTED IN REVIEW  (inliers {int(tbl.metrics['inliers'].iloc[i])})", False, REVIEW_COLOUR)
        else:
            _badge(scene, f"NOT LOCALIZED  ({status})", False)

        g_scene, g_ref, g_status, g_occl = self._samples(i)
        ref = self.ref_panel.copy()
        note = ""
        if len(g_scene):
            fin = np.isfinite(g_scene).all(axis=1)
            if fin.any():
                m = g_scene[fin].mean(axis=0)
                _marker(scene, ((m[0] + 0.5) * sx - 0.5, (m[1] + 0.5) * sy - 0.5))
            ok = g_status == MAPPED
            if ok.any():
                mr = g_ref[ok].mean(axis=0)
                self._trail.append((i, mr))
                h, w = self.ref_shape
                inside = -0.5 <= mr[0] <= w - 0.5 and -0.5 <= mr[1] <= h - 0.5
                note = "" if inside else "gaze mapped outside the reference image"
                if g_occl[ok].mean() > 0.5:
                    note = "possibly occluded (object in front of reference)"
        else:
            note = "no gaze sample for this frame"
        # trail of the last ~0.5 s of mapped gaze, then the current position
        self._trail = [(j, p) for j, p in self._trail if 0 <= i - j <= 15]
        s, (ox, oy) = self.ref_scale, self.ref_off
        to_panel = lambda p: (int(round((p[0] + 0.5) * s - 0.5 + ox)), int(round((p[1] + 0.5) * s - 0.5 + oy)))  # noqa: E731
        trail = self._trail if localized else []
        for (j0, p0), (j1, p1) in zip(trail[:-1], trail[1:]):
            if j1 - j0 <= 3:
                cv2.line(ref, to_panel(p0), to_panel(p1), bgr(SERIES_2), 1, cv2.LINE_AA)
        if localized and self._trail and self._trail[-1][0] == i:
            p = to_panel(self._trail[-1][1])
            if 0 <= p[0] < REF_W and 0 <= p[1] < PANEL_H:
                _marker(ref, p, 9)
        if not localized:
            ref = (0.5 * ref + 0.5 * 235).astype(np.uint8)
            note = note or "not localized: gaze not mapped"
        if self._hand is not None:
            t = float(tbl.frame_timestamps_ns[i])
            for t0, t1, hx, hy in self._hand[(self._hand[:, 0] <= t) & (self._hand[:, 1] >= t)]:
                c = to_panel((hx, hy))
                for a in range(0, 360, 30):  # dashed ring: fixation placed by hand by a reviewer
                    cv2.ellipse(ref, c, (12, 12), 0, a, a + 18, bgr(REVIEW_COLOUR), 3, cv2.LINE_AA)
                note = "fixation placed by hand (reviewer)"
        if note:
            (tw, th), _ = cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(ref, (4, PANEL_H - th - 18), (min(REF_W - 4, tw + 16), PANEL_H - 4), (255, 255, 255), -1)
            cv2.putText(ref, note, (10, PANEL_H - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr(INK), 1, cv2.LINE_AA)

        bar = np.full((34, SCENE_W + REF_W + 8, 3), bgr(SURFACE), np.uint8)
        t = (int(tbl.frame_timestamps_ns[i]) - self._t0) / 1e9
        cv2.putText(bar, f"scene frame {i}   t = {t:8.3f} s   |   left: scene video with gaze and projected reference outline   |   right: reference image with mapped gaze",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, bgr(INK), 1, cv2.LINE_AA)
        body = np.hstack([scene, np.full((PANEL_H, 8, 3), bgr(SURFACE), np.uint8), ref])
        return np.vstack([body, bar])


class _VideoSink:
    """H.264 via PyAV when available (plays in browsers), else MPEG-4 via OpenCV."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        self.path, self.size = path, size
        self.codec = "mp4v (OpenCV)"
        self._av = None
        try:
            import av  # noqa: PLC0415

            self._container = av.open(str(path), mode="w")
            self._stream = self._container.add_stream("libx264", rate=int(round(fps)))
            self._stream.width, self._stream.height = size
            self._stream.pix_fmt = "yuv420p"
            self._stream.options = {"crf": "24", "preset": "veryfast"}
            self._av = av
            self.codec = "h264 (PyAV)"
        except Exception:  # noqa: BLE001 - optional dependency or codec unavailable
            self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if not self._writer.isOpened():
                raise RuntimeError(f"could not open a video writer for {path}") from None

    def write(self, img: np.ndarray) -> None:
        if self._av is not None:
            frame = self._av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="bgr24")
            for packet in self._stream.encode(frame):
                self._container.mux(packet)
        else:
            self._writer.write(img)

    def close(self) -> None:
        if self._av is not None:
            for packet in self._stream.encode():
                self._container.mux(packet)
            self._container.close()
        else:
            self._writer.release()


def write_validation_outputs(
    recording: Recording, reference_bgr: np.ndarray, localizer: FrameLocalizer, table: LocalizationTable,
    mapped_gaze: pd.DataFrame, out_dir: Path, video: bool = True, step: int = 2, n_sheet: int = 8, progress=None,
    fixations: pd.DataFrame | None = None,
) -> dict:
    """Write ``validation.mp4`` (optional) and ``validation_frames.png`` (contact sheet); ``fixations``: to mark the
    fixations placed by hand (exports with corrections)."""
    out_dir = Path(out_dir)
    renderer = ValidationRenderer(reference_bgr, localizer, table, mapped_gaze, fixations)
    processed = np.flatnonzero(table.status != NOT_PROCESSED)
    info: dict = {}
    if len(processed) == 0:
        return info
    first, last = int(processed[0]), int(processed[-1])
    analysed = set(processed.tolist())
    sheet_idx = set(processed[np.unique(np.linspace(0, len(processed) - 1, n_sheet).round().astype(int))].tolist())
    if len(processed) > 1 and np.median(np.diff(processed)) > 1 or table.tracking is not None:
        step = 1  # frames were already subsampled, or tracking: show every analysed frame (every tracked frame)
    sheet: dict[int, np.ndarray] = {}
    sink = None
    fps = 30.0
    if len(table) > 1:
        dt = np.median(np.diff(table.frame_timestamps_ns[processed])) / 1e9 if len(processed) > 1 else 1 / 30
        fps = float(np.clip(1.0 / max(dt, 1e-6) / step, 1, 60))
    n_written = 0
    k_analysed = -1
    for i, frame in recording.frames(first, last + 1):
        if i not in analysed:
            continue
        k_analysed += 1
        want_video = video and k_analysed % step == 0
        if not want_video and i not in sheet_idx:
            continue
        img = renderer.render(i, frame)
        if i in sheet_idx:
            sheet[i] = img
        if want_video:
            if sink is None:
                size = (img.shape[1] - img.shape[1] % 2, img.shape[0] - img.shape[0] % 2)
                sink = _VideoSink(out_dir / "validation.mp4", fps, size)
            sink.write(img[: sink.size[1], : sink.size[0]])
            n_written += 1
        if progress is not None:
            progress(i - first + 1, last - first + 1)
    if sink is not None:
        sink.close()
        info["validation_video"] = {"file": "validation.mp4", "codec": sink.codec, "frames": n_written, "fps": fps, "frame_step": step}
    if sheet:
        tiles = [cv2.resize(sheet[k], None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA) for k in sorted(sheet)]
        if len(tiles) % 2:
            tiles.append(np.full_like(tiles[0], 255))
        rows = [np.hstack(tiles[j:j + 2]) for j in range(0, len(tiles), 2)]
        cv2.imwrite(str(out_dir / "validation_frames.png"), np.vstack(rows))
        info["validation_frames"] = {"file": "validation_frames.png", "frames": sorted(int(k) for k in sheet)}
    return info
