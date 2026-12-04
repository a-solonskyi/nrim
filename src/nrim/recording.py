"""Reading Neon recordings.

Two on-disk formats are supported:

``cloud``
    A recording folder from a Pupil Cloud "Timeseries Data + Scene Video" download:
    ``gaze.csv``, ``world_timestamps.csv``, ``fixations.csv`` (optional),
    ``scene_camera.json`` and the scene video ``*.mp4``. Read with pandas/OpenCV only.

``native``
    A native recording folder (as copied from the Companion phone, downloaded as
    "Native Recording Data", and as opened by Neon Player). Read through the official
    ``pupil-labs-neon-recording`` library, which resolves multi-part recordings,
    200 Hz gaze files and version-specific details.

Recordings are opened read-only; nothing is ever written into a recording folder by
this module.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np
import pandas as pd

from .camera import CameraModel

log = logging.getLogger(__name__)

TS = "timestamp [ns]"
GX = "gaze x [px]"
GY = "gaze y [px]"
FIX_COLUMNS = ["fixation id", "start timestamp [ns]", "end timestamp [ns]", "duration [ms]", "fixation x [px]", "fixation y [px]"]


class RecordingError(Exception):
    """The recording folder is incomplete or inconsistent."""


@dataclass
class Recording:
    """A Neon recording reduced to what gaze mapping needs."""

    path: Path
    format: str  # "cloud" or "native"
    recording_id: str
    frame_timestamps_ns: np.ndarray  # int64, one per scene frame, ascending
    gaze: pd.DataFrame  # TS, GX, GY (+ optional: worn, fixation id, blink id, section id)
    fixations: pd.DataFrame | None  # FIX_COLUMNS or None
    camera: CameraModel
    info: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    events: pd.DataFrame | None = None  # columns: "name", TS
    _open_frames: Callable[[int, int], Iterator[np.ndarray]] | None = None  # (start, stop) -> frames start..stop-1
    _close: Callable[[], None] | None = None

    @property
    def n_frames(self) -> int:
        return len(self.frame_timestamps_ns)

    def frames(self, start: int = 0, stop: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(frame index, BGR image)`` in recording order.

        Decoding is sequential (no seeking), so the frame index always corresponds to
        the same position in ``frame_timestamps_ns``. Raises :class:`RecordingError` if
        the video ends before the expected number of frames.
        """
        if self._open_frames is None:
            raise RecordingError("recording has no scene video")
        stop = self.n_frames if stop is None else min(stop, self.n_frames)
        start = max(0, int(start))
        if start >= stop:
            return
        i = start - 1
        for i, frame in enumerate(self._open_frames(start, stop), start=start):
            yield i, frame
            if i >= stop - 1:
                break
        if i < stop - 1:
            raise RecordingError(f"scene video ended after {i + 1} frames; {stop} expected from the frame timestamps")

    def event_time(self, name: str, occurrence: int = 0) -> int:
        """Timestamp [ns] of the ``occurrence``-th event called ``name``."""
        if self.events is None or not len(self.events):
            raise RecordingError("recording has no events")
        hits = self.events.loc[self.events["name"] == name, TS].sort_values().to_numpy()
        if len(hits) <= occurrence:
            raise RecordingError(f"event '{name}' not found (occurrence {occurrence}); available: {sorted(self.events['name'].unique())}")
        return int(hits[occurrence])

    def close(self) -> None:
        if self._close is not None:
            self._close()


def detect_format(path: str | Path) -> str:
    p = Path(path)
    if not p.is_dir():
        raise RecordingError(f"not a directory: {p}")
    if (p / "gaze.csv").exists() and (p / "world_timestamps.csv").exists():
        return "cloud"
    if (p / "info.json").exists() and any(p.glob("Neon Scene Camera v1 ps*.mp4")):
        return "native"
    if (p / "info.json").exists() and (any(p.glob("gaze ps*.raw")) or (p / "gaze_200hz.raw").exists()):
        raise RecordingError(f"{p} looks like a native Neon recording but has no scene video ('Neon Scene Camera v1 ps*.mp4')")
    raise RecordingError(
        f"{p} is neither a Pupil Cloud 'Timeseries Data + Scene Video' recording folder "
        "(gaze.csv, world_timestamps.csv, *.mp4) nor a native Neon recording folder"
    )


def load_recording(path: str | Path, video: str | Path | None = None, missing_calibration: str = "error",
                   allow_frame_count_mismatch: bool = False) -> Recording:
    """Open a recording folder, detecting its format.

    Args:
        missing_calibration: what to do when the recording has no scene-camera
            calibration: ``"error"`` (default), ``"typical"`` (use typical Neon
            intrinsics, flagged in all outputs) or ``"none"`` (no undistortion; only
            for video that is already undistorted).
        allow_frame_count_mismatch: Cloud format only. By default a different number
            of decoded video frames and ``world_timestamps.csv`` rows is an error,
            because pairing them would shift the time base of every subsequent frame.
            If True, frames are paired with timestamps from the start of each video
            segment and the mismatch is recorded as a warning.
    """
    fmt = detect_format(path)
    if fmt == "cloud":
        return load_cloud_recording(path, video, missing_calibration, allow_frame_count_mismatch)
    return load_native_recording(path, missing_calibration)


def _fallback_camera(policy: str, width: int, height: int, what: str, warnings: list[str]) -> CameraModel:
    if policy == "typical":
        warnings.append(
            f"{what} not found: using typical Neon scene-camera intrinsics (not this module's factory "
            "calibration); mapping accuracy is reduced by an unquantified amount, mainly near the image edges"
        )
        return CameraModel.neon_typical(width, height)
    if policy == "none":
        warnings.append(f"{what} not found: lens distortion is NOT corrected (missing_calibration='none')")
        return CameraModel.pinhole(width, height)
    raise RecordingError(
        f"{what} not found. The scene-camera calibration is needed to correct lens distortion. "
        "Re-download the recording with it, or choose missing_calibration='typical' (approximate) "
        "or 'none' (no correction) explicitly."
    )


# ------------------------------------------------------------------------- video
def count_video_frames(video_path: Path) -> int:
    """Exact number of video frames (demuxed packets via PyAV if installed, else decoded with OpenCV)."""
    try:
        import av  # noqa: PLC0415

        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            return sum(1 for pkt in container.demux(stream) if pkt.size > 0)
    except ImportError:
        pass
    cap = cv2.VideoCapture(str(video_path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def _cv_frames(video_paths: list[Path]) -> Iterator[np.ndarray]:
    for vp in video_paths:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise RecordingError(f"could not open video: {vp}")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
        finally:
            cap.release()


def _indexed_reader(video_path: Path):
    """Frame-accurate random-access reader (pupil-labs-video, shipped with Neon Player), or None."""
    try:
        import pupil_labs.video as plv  # noqa: PLC0415

        return plv.Reader(str(video_path), "video")
    except Exception:  # noqa: BLE001 - optional dependency
        return None


def _segment_frames(segments: list[tuple[Path, int]], start: int, stop: int) -> Iterator[np.ndarray]:
    """Frames [start, stop) of consecutive video segments (each truncated to its number of timestamps).

    With pupil-labs-video installed, decoding starts at the keyframe before ``start``
    instead of at the beginning of the video; otherwise earlier frames are skipped
    sequentially with ``grab()`` (decoded but not converted).
    """
    offset = 0
    for vp, n in segments:
        a, b = max(start - offset, 0), min(stop - offset, n)
        if a < b:
            reader = _indexed_reader(vp) if a > 0 else None
            if reader is not None:
                for k in range(a, b):
                    yield reader[k].bgr
                reader.close()
            else:
                cap = cv2.VideoCapture(str(vp))
                if not cap.isOpened():
                    raise RecordingError(f"could not open video: {vp}")
                try:
                    for _ in range(a):
                        if not cap.grab():
                            return
                    for _ in range(a, b):
                        ok, frame = cap.read()
                        if not ok:
                            return
                        yield frame
                finally:
                    cap.release()
        offset += n
        if offset >= stop:
            return


def _video_size(video_path: Path) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RecordingError(f"could not open video: {video_path}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


# ------------------------------------------------------------------------- cloud
def _require_columns(df: pd.DataFrame, cols: list[str], file: Path) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise RecordingError(f"{file}: missing column(s) {missing}; found {list(df.columns)}")


def _cloud_segments(folder: Path, world: pd.DataFrame, video: str | Path | None) -> list[tuple[Path, np.ndarray]]:
    """Pair scene-video files with their rows of world_timestamps.csv.

    Pupil Cloud names each scene video ``<beginning of section id>_<start>-<end>.mp4``.
    With one video it receives all timestamps; with several, each video is matched to
    the section whose id starts with the file-name prefix.
    """
    if video is not None:
        vp = Path(video)
        if not vp.exists():
            raise RecordingError(f"video not found: {vp}")
        return [(vp, np.sort(world[TS].to_numpy(dtype=np.int64)))]
    videos = sorted(folder.glob("*.mp4"))
    if not videos:
        raise RecordingError(
            f"{folder}: no scene video (*.mp4). Download the recording from Pupil Cloud as "
            "'Timeseries Data + Scene Video', or pass the video explicitly."
        )
    if len(videos) == 1:
        return [(videos[0], np.sort(world[TS].to_numpy(dtype=np.int64)))]
    if "section id" not in world.columns:
        raise RecordingError(f"{folder}: several videos but no 'section id' column to assign them")
    segments = []
    used: set[str] = set()
    for vp in videos:
        prefix = vp.name.split("_")[0]
        sections = [s for s in world["section id"].astype(str).unique() if s.startswith(prefix)]
        if len(sections) != 1:
            raise RecordingError(f"{vp.name}: cannot be assigned to exactly one section of world_timestamps.csv")
        used.add(sections[0])
        segments.append((vp, np.sort(world.loc[world["section id"].astype(str) == sections[0], TS].to_numpy(dtype=np.int64))))
    unassigned = set(world["section id"].astype(str).unique()) - used
    if unassigned:
        raise RecordingError(f"{folder}: no scene video for section(s) {sorted(unassigned)}")
    segments.sort(key=lambda s: s[1][0] if len(s[1]) else 0)
    return segments


def load_cloud_recording(path: str | Path, video: str | Path | None = None, missing_calibration: str = "error",
                         allow_frame_count_mismatch: bool = False) -> Recording:
    """Load a Pupil Cloud "Timeseries Data + Scene Video" recording folder."""
    folder = Path(path)
    warnings: list[str] = []

    gaze_file = folder / "gaze.csv"
    gaze = pd.read_csv(gaze_file)
    _require_columns(gaze, [TS, GX, GY], gaze_file)
    world_file = folder / "world_timestamps.csv"
    world = pd.read_csv(world_file)
    _require_columns(world, [TS], world_file)

    if "recording id" in gaze.columns and gaze["recording id"].nunique() > 1:
        raise RecordingError(f"{gaze_file} contains several recordings; pass the folder of a single recording")
    if not np.issubdtype(gaze[TS].dtype, np.integer) or not np.issubdtype(world[TS].dtype, np.integer):
        raise RecordingError("timestamps must be integer nanoseconds (found non-integer values)")
    n_dup = int(gaze[TS].duplicated().sum())
    if n_dup:
        warnings.append(f"gaze.csv contains {n_dup} duplicate timestamps (kept as separate rows)")
    if not gaze[TS].is_monotonic_increasing:
        warnings.append("gaze.csv rows were not in time order; they are sorted by timestamp (original order is in 'source row')")
    gaze = gaze.reset_index(names="source row").sort_values(TS, kind="stable").reset_index(drop=True)

    fixations = None
    fix_file = folder / "fixations.csv"
    if fix_file.exists():
        fixations = pd.read_csv(fix_file)
        _require_columns(fixations, ["fixation id", "start timestamp [ns]", "end timestamp [ns]"], fix_file)
        if "duration [ms]" not in fixations:
            fixations["duration [ms]"] = (fixations["end timestamp [ns]"] - fixations["start timestamp [ns]"]) / 1e6
        for c in ("fixation x [px]", "fixation y [px]"):
            if c not in fixations:
                fixations[c] = np.nan
        fixations = fixations.sort_values("start timestamp [ns]", kind="stable").reset_index(drop=True)
    else:
        warnings.append("fixations.csv not found: fixations are taken from the 'fixation id' column of gaze.csv if present")

    info = {}
    if (folder / "info.json").exists():
        info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    rec_id = str(info.get("recording_id") or (gaze["recording id"].iloc[0] if "recording id" in gaze.columns and len(gaze) else folder.name))

    segments = _cloud_segments(folder, world, video)
    width, height = _video_size(segments[0][0])
    paired: list[tuple[Path, int]] = []
    frame_ts_parts = []
    for vp, ts in segments:
        n_video = count_video_frames(vp)
        if n_video != len(ts):
            msg = f"{vp.name}: {n_video} video frames but {len(ts)} frame timestamps"
            if not allow_frame_count_mismatch:
                raise RecordingError(msg + "; refusing to guess the pairing (see allow_frame_count_mismatch)")
            warnings.append(msg + "; paired in order from the start of the segment, surplus entries dropped")
        n = min(n_video, len(ts))
        paired.append((vp, n))
        frame_ts_parts.append(ts[:n])
    frame_ts = np.concatenate(frame_ts_parts) if frame_ts_parts else np.zeros(0, np.int64)
    if np.any(np.diff(frame_ts) <= 0):
        raise RecordingError("scene frame timestamps are not strictly increasing")

    cam_file = folder / "scene_camera.json"
    if cam_file.exists():
        camera = CameraModel.from_scene_camera_json(cam_file, width, height)
    else:
        camera = _fallback_camera(missing_calibration, width, height, "scene_camera.json", warnings)
    events = None
    if (folder / "events.csv").exists():
        ev = pd.read_csv(folder / "events.csv")
        if {"name", TS} <= set(ev.columns):
            events = ev[["name", TS]].astype({TS: np.int64})
    for w in warnings:
        log.warning("%s: %s", folder.name, w)
    return Recording(
        events=events,
        path=folder, format="cloud", recording_id=rec_id, frame_timestamps_ns=frame_ts, gaze=gaze,
        fixations=fixations, camera=camera, info=info, warnings=warnings,
        _open_frames=lambda a, b: _segment_frames(paired, a, b),
    )


# ------------------------------------------------------------------------ native
def load_native_recording(path: str | Path, missing_calibration: str = "error") -> Recording:
    """Load a native Neon recording folder via ``pupil-labs-neon-recording``."""
    try:
        import pupil_labs.neon_recording as nr
    except ImportError as exc:  # pragma: no cover - depends on the installation
        raise RecordingError(
            "reading native Neon recordings requires the 'pupil-labs-neon-recording' package "
            "(pip install pupil-labs-neon-recording); alternatively export the recording from "
            "Pupil Cloud as 'Timeseries Data + Scene Video'"
        ) from exc

    folder = Path(path)
    warnings: list[str] = []
    rec = nr.load(folder)
    frame_ts = np.asarray(rec.scene.time, dtype=np.int64)
    width, height = int(rec.scene.width), int(rec.scene.height)
    # The library pairs each video part with its .time file and drops timestamps beyond
    # the decoded frame count; report how many were dropped (normally 0).
    n_time = sum(f.stat().st_size // 8 for f in folder.glob("Neon Scene Camera v1 ps*.time"))
    if n_time != len(frame_ts):
        warnings.append(f"{n_time - len(frame_ts)} scene timestamps without a decodable video frame were dropped by pupil-labs-neon-recording")
    if np.any(np.diff(frame_ts) <= 0):
        raise RecordingError("scene frame timestamps are not strictly increasing")

    g = rec.gaze
    point = np.asarray(g.point, dtype=np.float64).reshape(-1, 2)
    gaze = pd.DataFrame({TS: np.asarray(g.time, dtype=np.int64), GX: point[:, 0], GY: point[:, 1]})
    gaze.insert(0, "source row", np.arange(len(gaze)))
    gaze_source = "gaze_200hz.raw (post-processed 200 Hz)" if (folder / "gaze_200hz.raw").exists() else "gaze ps*.raw (real-time)"
    try:
        worn = rec.worn
        wt = np.asarray(worn.time, dtype=np.int64)
        wv = np.asarray(worn.worn, dtype=np.float64) / 255.0
        idx = np.clip(np.searchsorted(wt, gaze[TS].to_numpy()), 0, max(len(wt) - 1, 0))
        match = len(wt) > 0
        gaze["worn"] = np.where(match & (wt[idx] == gaze[TS].to_numpy()), wv[idx], np.nan) if match else np.nan
    except Exception:  # noqa: BLE001 - stream is optional
        warnings.append("no 'worn' data in recording")

    fixations = None
    try:
        f = rec.fixations
        start = np.asarray(f.start_time, dtype=np.int64)
        stop = np.asarray(f.stop_time, dtype=np.int64)
        mean = np.asarray(f.mean_gaze_point, dtype=np.float64).reshape(-1, 2)
        fixations = pd.DataFrame(
            {
                "fixation id": np.arange(1, len(start) + 1),  # same numbering as Neon Player's export
                "start timestamp [ns]": start,
                "end timestamp [ns]": stop,
                "duration [ms]": (stop - start) / 1e6,
                "fixation x [px]": mean[:, 0],
                "fixation y [px]": mean[:, 1],
            }
        )
        # fixation id per gaze sample (as in Neon Player's gaze export)
        t = gaze[TS].to_numpy()
        left = np.searchsorted(start, t, side="right") - 1
        right = np.searchsorted(stop, t, side="right")
        fid = pd.Series(np.where((left == right) & (left >= 0), left + 1, 0), dtype="Int64")
        gaze["fixation id"] = fid.mask(fid == 0)
    except Exception:  # noqa: BLE001 - stream is optional
        warnings.append("no fixation data in recording (fixations are computed by the Companion app or Pupil Cloud)")

    cal = rec.calibration
    if cal is not None:
        camera = CameraModel(width, height, np.asarray(cal.scene_camera_matrix), np.asarray(cal.scene_distortion_coefficients), "calibration.bin")
    else:
        camera = _fallback_camera(missing_calibration, width, height, "calibration.bin", warnings)

    def open_frames(start: int, stop: int) -> Iterator[np.ndarray]:
        scene = rec.scene  # indexed access: pupil-labs-video seeks to the nearest keyframe
        for i in range(start, stop):
            yield scene[i].bgr

    events = None
    try:
        e = rec.events
        events = pd.DataFrame({"name": [str(x) for x in np.asarray(e.event)], TS: np.asarray(e.time, dtype=np.int64)})
    except Exception:  # noqa: BLE001 - stream is optional
        pass
    for w in warnings:
        log.warning("%s: %s", folder.name, w)
    info = dict(rec.info)
    info["_gaze_stream"] = f"binocular, {gaze_source}"
    return Recording(
        path=folder, format="native", recording_id=str(info.get("recording_id") or folder.name),
        frame_timestamps_ns=frame_ts, gaze=gaze, fixations=fixations, camera=camera, info=info,
        warnings=warnings, events=events, _open_frames=open_frames, _close=rec.close,
    )
