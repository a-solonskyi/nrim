"""Review and correction (development plan item 5): a reviewer's verdicts on frames and fixations.

A correction is a human measurement, not a guess: it is marked in every output row it changes, logged with reviewer,
time and reason, reversible, and it never overwrites the automatic result (the localization cache is not touched; an
export with ``--no-corrections`` gives the automatic result; ``fixations_mapped.csv`` keeps the automatic values).

* **Log**: ``<image name>.corrections/<recording id>.jsonl`` next to the reference image (like the AOI file), one JSON
  object per line, append-only; an undo is a new line naming the action it undoes.
* **Applying** (:func:`apply_corrections`): frame rejections first (frame status ``rejected_in_review``: gaze through
  the frame is not mapped), then fixation placements (position = the reviewer's click, ``mapping method`` ``manual``;
  the fixation's own gaze samples that were mapped automatically get the status ``rejected_in_review``). A correction
  is applied only if the reference image is the same and the item's automatic result still equals the one it was
  made on; otherwise it is reported as not applied and its item is back in the review queue.
* **Queue** (:func:`review_queue`): fixations and frames sorted by doubt, thresholds below (``docs/method.md`` 6c).
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .localization import REJECTED, TRACKED
from .mapping import (HAS_HOMOGRAPHY, MANUAL, MAPPED, NOT_PROCESSED, OUTSIDE_WINDOW, LocalizationTable, _inside,
                      fixation_sample_indices, map_fixations, map_gaze)

FORMAT = "neon-rim corrections 1"  # file tag from before the rename to NRIM; kept so logged corrections stay readable
ITEM_ACTIONS = {"frame": ("accept", "reject"), "fixation": ("accept", "place", "cannot_place")}
REASONS = {  # fixed lists (countable; a free-text note can be added to any action)
    "reject": ("outline wrong", "another object or a copy of the reference", "other"),
    "place": ("reference visible but not localized", "outline wrong", "other"),
    "cannot_place": ("gaze on an object in front", "not on the reference", "cannot tell"),
}
# review queue (docs/method.md, section 6c)
NEAR_GAP_S = 2.0  # tier 1: unmapped fixation inside a gap of at most this length between localized frames ...
NEAR_EDGE_S = 0.5  # ... or this close to a localized frame
BORDERLINE_INLIERS = 30  # tier 2: localized with at most this many inliers (25 needed)
ISOLATED_RUN = 3  # tier 2: a run of at most this many localized frames
OCCLUDED_SHARE = 0.5  # tier 3: more than this share of the fixation's mapped samples 'possibly occluded'
DISPERSION_FACTOR = 2.0  # tier 3: dispersion above this multiple of the recording's median ...
DISPERSION_MIN_FRAC = 0.01  # ... and above this share of the image's long side (a tiny median flags nothing)
_TOL_PX = 1e-6
_GAZE_XY = ("gaze position in reference image x [px]", "gaze position in reference image y [px]",
            "gaze position in reference image x [normalized]", "gaze position in reference image y [normalized]",
            "local image similarity")


# --------------------------------------------------------------------------- log
def corrections_path(reference: str | Path, recording_id: str) -> Path:
    """``cat.jpg`` + recording id -> ``cat.corrections/<recording id>.jsonl`` in the image's folder."""
    return Path(reference).with_suffix(".corrections") / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', str(recording_id)) or '_'}.jsonl"


def load_log(path: str | Path) -> list[dict]:
    """All logged actions in order; [] if there is no log. Refuses a log with an unreadable line (never applies part)."""
    path = Path(path)
    if not path.is_file():
        return []
    events = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
            ok = isinstance(e, dict) and e.get("format") == FORMAT and isinstance(e.get("id"), str)
            if ok and e.get("action") == "undo":
                ok = isinstance(e.get("undoes"), str)
            elif ok:
                key = e.get("frame" if e.get("item") == "frame" else "fixation_id")
                ok = e.get("action") in ITEM_ACTIONS.get(e.get("item"), ()) and isinstance(key, int) and \
                    isinstance(e.get("timestamp_ns"), int) and isinstance(e.get("original"), dict)
                if ok and e["action"] == "place":
                    c = e.get("corrected") or {}
                    ok = all(isinstance(c.get(k), (int, float)) and np.isfinite(c[k]) for k in ("x", "y"))
        except (json.JSONDecodeError, TypeError):
            ok = False
        if not ok:
            raise ValueError(f"{path}, line {n}: not a readable nrim correction; fix or remove that line (nothing was applied)")
        events.append(e)
    return events


def make_event(action: str, item: str, key: int, *, recording_id: str, reference_sha256: str, reviewer: str, timestamp_ns: int,
               original: dict | None = None, corrected: dict | None = None, reason: str = "", note: str = "",
               undoes: str | None = None, settings: dict | None = None) -> dict:
    if not str(reviewer or "").strip():
        raise ValueError("every correction needs the reviewer's name")
    return {"format": FORMAT, "id": uuid.uuid4().hex[:12], "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "reviewer": str(reviewer).strip(), "action": action, "item": item,
            "frame": int(key) if item == "frame" else None, "fixation_id": int(key) if item == "fixation" else None,
            "timestamp_ns": int(timestamp_ns), "recording_id": str(recording_id), "reference_sha256": reference_sha256,
            "original": original or {}, "corrected": corrected or {}, "reason": reason, "note": note, "undoes": undoes,
            "settings": settings or {}}


def append_event(path: str | Path, event: dict) -> None:
    """Append one line and flush it to disk (a crash loses at most this line, never earlier ones)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lead = "\n" if path.is_file() and path.stat().st_size and not path.read_bytes().endswith(b"\n") else ""
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(lead + json.dumps(event, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def item_key(e: dict) -> tuple[str, int]:
    return (e["item"], e["frame"] if e["item"] == "frame" else e["fixation_id"])


def effective(events: list[dict]) -> dict[tuple[str, int], dict]:
    """The action in effect per item: its latest action that was not undone."""
    undone = {e["undoes"] for e in events if e["action"] == "undo"}
    out: dict = {}
    for e in events:
        if e["action"] != "undo" and e["id"] not in undone:
            out[item_key(e)] = e
    return out


def frame_value(table: LocalizationTable, i: int) -> dict:
    inl = table.metrics["inliers"].iloc[i]
    H = table.H[i]
    return {"status": str(table.status[i]), "inliers": int(inl) if np.isfinite(inl) else None,
            "H": [float(v) for v in H.ravel()] if np.isfinite(H).all() else None}


def fixation_value(row) -> dict:
    x, y = row["fixation x [px]"], row["fixation y [px]"]
    return {"status": str(row["mapping status"]), "x": None if pd.isna(x) else float(x), "y": None if pd.isna(y) else float(y)}


def _close(a, b, rtol: float = 0.0) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=rtol, atol=_TOL_PX))


def _same_frame(a: dict, b: dict) -> bool:
    return a.get("status") == b["status"] and a.get("inliers") == b["inliers"] and _close(a.get("H"), b["H"], 1e-9)


def _same_fixation(a: dict, b: dict) -> bool:
    return a.get("status") == b["status"] and _close(a.get("x"), b["x"]) and _close(a.get("y"), b["y"])


# ---------------------------------------------------------------------- applying
@dataclass
class Applied:
    table: LocalizationTable  # frame statuses incl. rejected_in_review (the input table is not changed)
    gaze: pd.DataFrame
    fixations: pd.DataFrame | None
    pre_fixations: pd.DataFrame | None  # after frame rejections, before placements: what a placement is checked against
    changed: bool  # a rejection or placement is in effect: the outputs carry the review columns
    outcome: dict  # event id -> "" (in effect) or why it is not
    info: dict  # summary.json "corrections"
    log: pd.DataFrame  # corrections.csv


def _differs(a: pd.DataFrame, b: pd.DataFrame, cols) -> np.ndarray:
    d = np.zeros(len(a), dtype=bool)
    for c in cols:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            x, y = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            d |= ~((x == y) | (np.isnan(x) & np.isnan(y)))
        else:
            d |= x.astype("string").fillna("").to_numpy() != y.astype("string").fillna("").to_numpy()
    return d


def apply_corrections(events: list[dict], rec, fix_in: pd.DataFrame | None, table: LocalizationTable, mapping_cfg,
                      window: tuple[int, int] | None, reference_sha256: str, gaze: pd.DataFrame,
                      fixations: pd.DataFrame | None) -> Applied:
    """Corrected table, gaze and fixations. ``gaze`` / ``fixations``: the automatic result (``map_gaze`` /
    ``map_fixations`` through ``table``); ``rec``: the recording (gaze, camera, recording id)."""
    eff = effective(events)
    outcome: dict[str, str] = {}

    def check(e: dict) -> str:
        if e.get("reference_sha256") != reference_sha256:
            return "reference image changed"
        return "" if str(e.get("recording_id")) == str(rec.recording_id) else "other recording"

    rejected, accepted = [], []
    for e in (e for e in eff.values() if e["item"] == "frame"):
        i, why = e["frame"], check(e)
        if not why and not (0 <= i < len(table) and int(table.frame_timestamps_ns[i]) == e["timestamp_ns"]):
            why = "frame not in this recording"
        elif not why and table.status[i] == NOT_PROCESSED:
            why = "frame not analysed in this export"
        elif not why and not _same_frame(e["original"], frame_value(table, i)):
            why = "automatic result changed"
        outcome[e["id"]] = why
        if not why:
            (rejected if e["action"] == "reject" else accepted).append(i)

    t2, g2, f2 = table, gaze, fixations
    if rejected:
        status = table.status.copy()
        status[rejected] = REJECTED
        t2 = replace(table, status=status)
        g2 = map_gaze(rec.gaze, t2, rec.camera, mapping_cfg, rec.recording_id, window)
        f2 = map_fixations(fix_in, g2, t2, rec.camera, mapping_cfg, rec.recording_id, window)
    pre = f2
    pos = {} if f2 is None else {int(v): k for k, v in enumerate(f2["fixation id"])}
    placed = []
    for e in (e for e in eff.values() if e["item"] == "fixation"):
        k, why = pos.get(e["fixation_id"]), check(e)
        if not why and (k is None or int(f2["start timestamp [ns]"].iloc[k]) != e["timestamp_ns"]):
            why = "fixation not in this export"
        elif not why and not _same_fixation(e["original"], fixation_value(f2.iloc[k])):
            why = "automatic result changed"
        outcome[e["id"]] = why
        if not why and e["action"] == "place":
            placed.append((k, e))

    if placed:
        g2, f2 = g2.copy(), f2.copy()
        W, Hh = table.ref_width, table.ref_height
        gstat = g2["mapping status"].to_numpy()
        for (k, e), sel in zip(placed, fixation_sample_indices(f2.iloc[[k for k, _ in placed]], g2)):
            lab = g2.index[sel[gstat[sel] == MAPPED]]  # its automatic sample positions are replaced by the placement
            g2.loc[lab, "mapping status"] = REJECTED
            g2.loc[lab, list(_GAZE_XY)] = np.nan
            for c in ("gaze detected in reference image", "possibly occluded", "frame sync", "mapped via tracked frame"):
                if c in g2.columns:
                    g2.loc[lab, c] = pd.NA
            x, y = float(e["corrected"]["x"]), float(e["corrected"]["y"])
            r = f2.index[k]
            f2.loc[r, ["mapping status", "mapping method"]] = [MAPPED, MANUAL]
            f2.loc[r, ["fixation x [px]", "fixation y [px]", "fixation median x [px]", "fixation median y [px]"]] = [x, y, x, y]
            f2.loc[r, ["fixation x [normalized]", "fixation y [normalized]"]] = [(x + 0.5) / W, (y + 0.5) / Hh]
            f2.loc[r, ["dispersion x [px]", "dispersion y [px]", "samples in reference image fraction", "mean local image similarity"]] = np.nan
            f2.loc[r, "mapped gaze samples"] = 0
            f2.loc[r, "mapped sample fraction"] = 0.0 if f2.loc[r, "gaze samples"] else np.nan
            if "tracked gaze samples" in f2.columns:
                f2.loc[r, "tracked gaze samples"] = 0
            f2.loc[r, "fixation detected in reference image"] = bool(_inside(np.array([x]), np.array([y]), W, Hh)[0])

    changed = bool(rejected or placed)
    if changed:
        review = np.full(len(table), "", dtype=object)
        review[accepted] = "accepted"
        review[rejected] = "rejected"
        t2 = replace(t2, review=review)
        g2 = g2.copy()
        g2["corrected"] = pd.array(_differs(gaze, g2, ("mapping status", *_GAZE_XY[:2])), dtype="boolean")
        if f2 is not None:
            f2 = f2.copy()
            assert (f2["fixation id"].to_numpy() == fixations["fixation id"].to_numpy()).all()
            f2["corrected"] = pd.array(_differs(fixations, f2, ("mapping status", "mapping method", "fixation x [px]",
                                                                "fixation y [px]", "mapped gaze samples")), dtype="boolean")
            f2["automatic mapping status"] = fixations["mapping status"].to_numpy()
            f2["automatic fixation x [px]"] = fixations["fixation x [px]"].to_numpy()
            f2["automatic fixation y [px]"] = fixations["fixation y [px]"].to_numpy()

    undone = {e["undoes"] for e in events if e["action"] == "undo"}
    for e in events:
        if e["id"] not in outcome:
            outcome[e["id"]] = "" if e["action"] == "undo" else "undone" if e["id"] in undone else "replaced by a later action"
    in_effect = [e for e in eff.values() if not outcome[e["id"]]]
    base_mapped = (gaze["mapping status"] == MAPPED).to_numpy()
    info = {
        "events": len(events),
        "in_effect": {a: sum(e["action"] == a for e in in_effect) for a in ("accept", "reject", "place", "cannot_place")},
        "not_applied": dict(Counter(outcome[e["id"]] for e in eff.values() if outcome[e["id"]])),
        "reviewers": sorted({e.get("reviewer", "") for e in events}),
        "frames_rejected": len(rejected),
        "fixations_placed": len(placed),
        "fixations_moved": sum(pre["mapping status"].iloc[k] == MAPPED for k, _ in placed),  # mapped automatically
        "fixations_placed_duration_ms": float(sum(f2["duration [ms]"].iloc[k] for k, _ in placed)),
        "gaze_samples_unmapped": int((base_mapped & (g2["mapping status"] != MAPPED).to_numpy()).sum()),
    }
    return Applied(t2, g2, f2, pre, changed, outcome, info, corrections_table(events, outcome))


def corrections_table(events: list[dict], outcome: dict) -> pd.DataFrame:
    """``corrections.csv``: one row per logged action, undone ones included."""
    by_id = {e["id"]: e for e in events}
    rows = []
    for e in events:
        t = by_id.get(e.get("undoes")) if e["action"] == "undo" else e  # an undo names the item of the action it undoes
        t = t or {}
        o, c = t.get("original", {}) if e is t else {}, e.get("corrected") or {}
        rows.append({
            "event id": e["id"], "recording id": e.get("recording_id", ""), "reference sha256": e.get("reference_sha256", ""),
            "item": t.get("item", ""), "scene frame index": t.get("frame"), "fixation id": t.get("fixation_id"),
            "timestamp [ns]": t.get("timestamp_ns"), "action": e["action"], "undoes": e.get("undoes") or "",
            "original status": o.get("status", ""), "original x [px]": o.get("x"), "original y [px]": o.get("y"),
            "corrected status": {"reject": REJECTED, "place": MAPPED}.get(e["action"], ""),
            "corrected x [px]": c.get("x"), "corrected y [px]": c.get("y"),
            "reviewer": e.get("reviewer", ""), "time [UTC]": e.get("time_utc", ""), "reason": e.get("reason", ""),
            "note": e.get("note", ""), "in effect": not outcome.get(e["id"]), "not applied because": outcome.get(e["id"], ""),
        })
    df = pd.DataFrame(rows, columns=["event id", "recording id", "reference sha256", "item", "scene frame index", "fixation id",
                                     "timestamp [ns]", "action", "undoes", "original status", "original x [px]", "original y [px]",
                                     "corrected status", "corrected x [px]", "corrected y [px]", "reviewer", "time [UTC]", "reason",
                                     "note", "in effect", "not applied because"])
    for col in ("scene frame index", "fixation id", "timestamp [ns]"):
        df[col] = pd.array(df[col], dtype="Int64")
    df["in effect"] = pd.array(df["in effect"], dtype="boolean")
    return df


# ------------------------------------------------------------------------- queue
def review_queue(table: LocalizationTable, gaze: pd.DataFrame, fixations: pd.DataFrame | None, frame_range: tuple[int, int],
                 extra=()) -> list[dict]:
    """Items to review, most doubtful first (tier, then time), from the automatic result.

    1. fixation not (fully) mapped while the reference was localized nearby (NEAR_GAP_S / NEAR_EDGE_S);
    2. mapped fixation through a borderline (<= BORDERLINE_INLIERS), isolated (run <= ISOLATED_RUN) or tracked frame;
    3. mapped fixation with > OCCLUDED_SHARE of its gaze possibly occluded, or dispersion > DISPERSION_FACTOR x median
       and > DISPERSION_MIN_FRAC x the image's long side;
    4. runs of such doubtful frames that carry no fixation's mapped samples;
    5. fixations in ``extra`` (corrected earlier) that meet none of these.
    """
    a, b = frame_range
    st, ts = table.status, table.frame_timestamps_ns
    hh = a + np.flatnonzero(np.isin(st[a:b], HAS_HOMOGRAPHY))
    lt = ts[hh]
    runs = np.split(hh, np.flatnonzero(np.diff(hh) > 1) + 1) if len(hh) else []
    isolated = {int(i) for r in runs if len(r) <= ISOLATED_RUN for i in r}
    inl = table.metrics["inliers"].to_numpy(dtype=float)
    why_frame: dict[int, str] = {}
    for i in map(int, hh):
        w = ["tracked frame"] if st[i] == TRACKED else [f"{int(inl[i])} inliers"] if inl[i] <= BORDERLINE_INLIERS else []
        if i in isolated:
            w.append("isolated detection")
        if w:
            why_frame[i] = f"frame {i}: {', '.join(w)}"
    items, covered = [], set()
    if fixations is not None and len(fixations):
        gframe = gaze["scene frame index"].to_numpy(dtype=float, na_value=np.nan)
        gm = (gaze["mapping status"] == MAPPED).to_numpy()
        occl = gaze["possibly occluded"].fillna(False).astype(bool).to_numpy()
        fm = (fixations["mapping status"] == MAPPED).to_numpy()
        disp = np.hypot(fixations["dispersion x [px]"].to_numpy(dtype=float), fixations["dispersion y [px]"].to_numpy(dtype=float))
        med = float(np.nanmedian(disp[fm])) if fm.any() else np.nan
        disp_limit = max(DISPERSION_FACTOR * med, DISPERSION_MIN_FRAC * max(table.ref_width, table.ref_height))
        for k, (r, sel) in enumerate(zip(fixations.to_dict("records"), fixation_sample_indices(fixations, gaze))):
            status = r["mapping status"]
            if status == OUTSIDE_WINDOW:
                continue
            t0, t1, fid = int(r["start timestamp [ns]"]), int(r["end timestamp [ns]"]), int(r["fixation id"])
            fr = gframe[sel]
            fr = fr[np.isfinite(fr)]
            frames = tuple(range(int(fr.min()), int(fr.max()) + 1)) if len(fr) else ()
            if gm[sel].any():
                covered.update(frames)
            tier, why = None, []
            if status != MAPPED:
                before, after = lt[lt <= t0], lt[lt >= t1]
                if len(before) and len(after) and after[0] - before[-1] <= NEAR_GAP_S * 1e9:
                    tier, why = 1, [f"{status}, inside a {(after[0] - before[-1]) / 1e9:.1f} s gap between localized frames"]
                elif len(lt) and np.abs(lt - (t0 + t1) // 2).min() <= NEAR_EDGE_S * 1e9:
                    tier, why = 1, [f"{status}, reference localized {np.abs(lt - (t0 + t1) // 2).min() / 1e9:.1f} s away"]
            else:
                why = [why_frame[i] for i in frames if i in why_frame]
                tier = 2 if why else None
                s = sel[gm[sel]]
                share = float(occl[s].mean()) if len(s) else 0.0
                if share > OCCLUDED_SHARE:
                    why.append(f"{100 * share:.0f} % of its gaze possibly occluded")
                if np.isfinite(med) and med > 0 and disp[k] > disp_limit:
                    why.append(f"dispersion {disp[k]:.0f} px ({disp[k] / med:.1f}x the median)")
                tier = tier or (3 if why else None)
            if tier is None and fid in extra:
                tier, why = 5, ["corrected earlier"]
            if tier is not None:
                items.append({"tier": tier, "kind": "fixation", "fixation id": fid, "frames": frames,
                              "start timestamp [ns]": t0, "end timestamp [ns]": t1, "why": "; ".join(why)})
    free = sorted(set(why_frame) - covered)
    for run in (np.split(np.array(free), np.flatnonzero(np.diff(free) > 1) + 1) if free else []):
        items.append({"tier": 4, "kind": "frames", "fixation id": None, "frames": tuple(int(i) for i in run),
                      "start timestamp [ns]": int(ts[run[0]]), "end timestamp [ns]": int(ts[run[-1]]),
                      "why": "; ".join(why_frame[int(i)] for i in run)})
    return sorted(items, key=lambda d: (d["tier"], d["start timestamp [ns]"]))


# ----------------------------------------------------------------------- session
STATES = {"accept": "accepted", "place": "placed", "cannot_place": "cannot place", "reject": "rejected"}


class ReviewSession:
    """One review of one recording x reference image (the plugin's Review mode; no Qt here, so it is testable).

    ``table``, ``gaze``, ``fixations``, ``fix_in``: the automatic result exactly as an export computes it
    (``pipeline.map_recording``). Every action is appended to the log at once; ``refresh`` re-applies the log.
    """

    def __init__(self, rec, fix_in, table: LocalizationTable, mapping_cfg, window, frame_range, reference_sha256: str,
                 path: str | Path, gaze: pd.DataFrame, fixations: pd.DataFrame | None, settings: dict | None = None) -> None:
        self.rec, self.fix_in, self.table, self.mapping_cfg = rec, fix_in, table, mapping_cfg
        self.window, self.frame_range, self.sha, self.path = window, frame_range, reference_sha256, Path(path)
        self.gaze, self.fixations, self.settings = gaze, fixations, settings or {}
        self.reviewer = ""
        self.refresh()

    def refresh(self) -> None:
        # shortcut: re-applies the whole log after every action (map_gaze/map_fixations again if frames are rejected;
        # < 0.1 s for cat_study's window); apply incrementally if long export windows feel slow
        self.events = load_log(self.path)
        self.eff = effective(self.events)
        self.result = apply_corrections(self.events, self.rec, self.fix_in, self.table, self.mapping_cfg, self.window, self.sha,
                                        self.gaze, self.fixations)
        extra = {e["fixation_id"] for e in self.eff.values() if e["item"] == "fixation"}
        queue = review_queue(self.table, self.gaze, self.fixations, self.frame_range, extra)
        self.queue = sorted(queue, key=lambda it: self.state(it) != "re-check")  # stable: tier and time otherwise

    # ---------------------------------------------------------------- reading
    def state(self, item: dict) -> str:
        """'' (not reviewed), accepted, placed, cannot place, rejected, frames rejected, or re-check (not applied)."""
        if item["kind"] == "fixation":
            e = self.eff.get(("fixation", item["fixation id"]))
            if e is not None:
                return "re-check" if self.result.outcome[e["id"]] else STATES[e["action"]]
        es = [self.eff.get(("frame", i)) for i in item["frames"]]
        if any(e is not None and self.result.outcome[e["id"]] for e in es):
            return "re-check"
        if item["kind"] == "fixation":
            return "frames rejected" if any(e is not None and e["action"] == "reject" for e in es) else ""
        return "" if not all(es) else "rejected" if any(e["action"] == "reject" for e in es) else "accepted"

    def row(self, fixation_id: int, which: str = "corrected") -> pd.Series | None:
        f = {"corrected": self.result.fixations, "automatic": self.fixations, "pre": self.result.pre_fixations}[which]
        if f is None:
            return None
        hit = f.index[f["fixation id"].to_numpy() == fixation_id]
        return f.loc[hit[0]] if len(hit) else None

    def samples(self, fixation_id: int) -> np.ndarray:
        """Automatically mapped gaze positions of a fixation (reference px), for display."""
        r = self.row(fixation_id, "automatic")
        if r is None:
            return np.zeros((0, 2))
        sel = fixation_sample_indices(r.to_frame().T, self.gaze)[0]
        g = self.gaze.iloc[sel]
        g = g[g["mapping status"] == MAPPED]
        return g[["gaze position in reference image x [px]", "gaze position in reference image y [px]"]].to_numpy(dtype=float)

    def rejectable(self, frames) -> list[int]:
        return [int(i) for i in frames if 0 <= i < len(self.table) and self.table.status[i] in HAS_HOMOGRAPHY]

    # ---------------------------------------------------------------- actions
    def _log(self, action: str, item: str, key: int, ts: int, original: dict, corrected: dict | None = None, reason: str = "",
             note: str = "", undoes: str | None = None) -> dict:
        e = make_event(action, item, key, recording_id=self.rec.recording_id, reference_sha256=self.sha, reviewer=self.reviewer,
                       timestamp_ns=ts, original=original, corrected=corrected, reason=reason, note=note, undoes=undoes,
                       settings=self.settings)
        append_event(self.path, e)
        return e

    def _fix_event(self, action: str, fid: int, corrected=None, reason="", note="") -> None:
        pre = self.row(fid, "pre")
        if pre is None:
            raise ValueError(f"fixation {fid} is not in the export window")
        self._log(action, "fixation", fid, int(pre["start timestamp [ns]"]), fixation_value(pre), corrected, reason, note)
        self.refresh()

    def accept(self, item: dict, note: str = "") -> None:
        if item["kind"] == "fixation":
            return self._fix_event("accept", item["fixation id"], note=note)
        for i in item["frames"]:
            self._log("accept", "frame", i, int(self.table.frame_timestamps_ns[i]), frame_value(self.table, i), note=note)
        self.refresh()

    def reject(self, frames, reason: str = REASONS["reject"][0], note: str = "") -> int:
        """Reject the detections of ``frames`` (frames without a homography are skipped); returns how many."""
        todo = [i for i in self.rejectable(frames) if (e := self.eff.get(("frame", i))) is None or e["action"] != "reject"]
        for i in todo:
            self._log("reject", "frame", i, int(self.table.frame_timestamps_ns[i]), frame_value(self.table, i),
                      {"status": REJECTED}, reason, note)
        self.refresh()
        return len(todo)

    def place(self, fixation_id: int, x: float, y: float, reason: str = REASONS["place"][0], note: str = "") -> None:
        self._fix_event("place", fixation_id, {"status": MAPPED, "x": round(float(x), 2), "y": round(float(y), 2)}, reason, note)

    def cannot_place(self, fixation_id: int, reason: str = REASONS["cannot_place"][0], note: str = "") -> None:
        self._fix_event("cannot_place", fixation_id, reason=reason, note=note)

    def _undo(self, targets: list[dict]) -> int:
        for t in targets:
            self._log("undo", t["item"], item_key(t)[1], t["timestamp_ns"], {}, undoes=t["id"])
        self.refresh()
        return len(targets)

    def _open(self) -> list[dict]:  # actions not undone, newest first
        undone = {e["undoes"] for e in self.events if e["action"] == "undo"}
        return [e for e in reversed(self.events) if e["action"] != "undo" and e["id"] not in undone]

    def undo_last(self) -> int:
        return self._undo(self._open()[:1])

    def undo_item(self, item: dict) -> int:
        keys = {("frame", i) for i in item["frames"]} | ({("fixation", item["fixation id"])} if item["kind"] == "fixation" else set())
        return self._undo([e for e in self._open() if item_key(e) in keys])

    def revert_all(self) -> int:
        return self._undo(self._open())
