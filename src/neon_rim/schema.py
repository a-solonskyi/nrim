"""Output data dictionary (single source for ``data_dictionary.csv`` and the docs).

Column names follow the style of Pupil Cloud's exports (lower case, spaces, unit in
brackets) so that analysis scripts written for Pupil Cloud's Reference Image Mapper
can be reused; where the semantics differ this is stated in the description.
"""

from __future__ import annotations

import pandas as pd

# (file, column, type, unit, description)
_D = []


def _add(file: str, rows: list[tuple[str, str, str, str]]) -> None:
    _D.extend((file, *r) for r in rows)


_STATUS_GAZE = (
    "mapped | not_localized | bracket_not_localized | no_scene_frame | invalid_gaze | off_plane | outside_window. "
    "mapped: reference localized in the assigned frame and gaze transformed; not_localized: the "
    "assigned frame failed localization (reason in 'frame localization status'); bracket_not_localized: "
    "sync 'interpolate' and one of the two frames around the sample was not localized; no_scene_frame: no "
    "frame within the maximum time offset; invalid_gaze: missing gaze or outside the calibrated range "
    "of the lens model; off_plane: gaze ray does not meet the reference plane in front of the camera; "
    "outside_window: sample outside the analysed time window"
)

_add("gaze_mapped.csv", [
    ("source row", "integer", "", "0-based row of the sample in the input gaze data (gaze.csv / native gaze stream)"),
    ("section id", "string", "", "copied from gaze.csv (Cloud format only)"),
    ("recording id", "string", "", "recording identifier"),
    ("timestamp [ns]", "integer (int64)", "ns, UTC epoch", "original gaze timestamp, unchanged"),
    ("mapping status", "string", "", _STATUS_GAZE),
    ("gaze detected in reference image", "logical (NA if not mapped)", "",
     "TRUE if the mapped point lies inside the reference image; FALSE if mapped but outside; empty if not mapped"),
    ("gaze position in reference image x [px]", "double", "reference px",
     "x in reference image pixels (origin top-left, integer values at pixel centres); empty if not mapped; "
     "may lie outside 0..width-1"),
    ("gaze position in reference image y [px]", "double", "reference px", "as x"),
    ("gaze position in reference image x [normalized]", "double", "0-1", "(x + 0.5) / image width; 0..1 inside the image"),
    ("gaze position in reference image y [normalized]", "double", "0-1", "(y + 0.5) / image height"),
    ("local image similarity", "double", "ZNCC, -1..1",
     "similarity between the scene frame and the reference in the grid cell under the mapped point; "
     "low values indicate that something covers the reference there (occlusion) or local mis-registration; "
     "empty if undefined (cell not visible or reference cell without texture)"),
    ("possibly occluded", "logical (NA if undefined)", "",
     "TRUE if 'local image similarity' is below the configured threshold (heuristic, not validated on real data)"),
    ("scene frame index", "integer", "", "0-based index of the scene frame used for mapping"),
    ("scene frame timestamp [ns]", "integer (int64)", "ns, UTC epoch", "timestamp of that scene frame"),
    ("frame time offset [ms]", "double", "ms", "gaze timestamp minus scene frame timestamp"),
    ("frame sync", "string", "",
     "how the mapped position was obtained: interpolated (blend of the mappings through the two bracketing "
     "frames, by time), nearest / backward (single frame), nearest_fallback (only with interpolation_fallback=True: "
     "a bracketing frame was not localized, the nearest localized frame was used); empty if not mapped"),
    ("frame localization status", "string", "",
     "localization result of the assigned frame: localized or the rejection reason "
     "(too_few_keypoints, too_few_matches, no_homography, too_few_inliers, low_inlier_ratio, "
     "high_reprojection_error, implausible_geometry, low_inlier_coverage, photometric_mismatch, not_processed)"),
    ("fixation id", "integer", "", "copied from the input; empty if the sample is not part of a fixation"),
    ("blink id", "integer", "", "copied from the input (Cloud format)"),
    ("worn", "double", "0/1", "copied from the input"),
    ("gaze x [px]", "double", "scene px", "original gaze in scene camera pixels (distorted image), unchanged"),
    ("gaze y [px]", "double", "scene px", "as x"),
])

_add("fixations_mapped.csv", [
    ("section id", "string", "", "copied from fixations.csv (Cloud format only)"),
    ("recording id", "string", "", "recording identifier"),
    ("fixation id", "integer", "", "original fixation id, unchanged"),
    ("start timestamp [ns]", "integer (int64)", "ns, UTC epoch", "unchanged"),
    ("end timestamp [ns]", "integer (int64)", "ns, UTC epoch", "unchanged"),
    ("duration [ms]", "double", "ms", "unchanged (from the fixation detector, not recomputed)"),
    ("mapping status", "string", "",
     "mapped: at least 'min_fixation_mapped_fraction' (default 0.5) of the fixation's gaze samples were "
     "mapped; partially_mapped: some but fewer; otherwise the most frequent gaze status of its samples"),
    ("mapping method", "string", "",
     "gaze_samples: position = mean of the individually mapped gaze samples; centroid: no gaze samples "
     "available, the scene-space centroid was mapped through the frame nearest to the fixation midpoint"),
    ("fixation detected in reference image", "logical (NA if not mapped)", "", "mean position inside the reference image"),
    ("fixation x [px]", "double", "reference px", "mean of the mapped gaze samples (Pupil Cloud convention)"),
    ("fixation y [px]", "double", "reference px", "as x"),
    ("fixation x [normalized]", "double", "0-1", "(x + 0.5) / image width"),
    ("fixation y [normalized]", "double", "0-1", "(y + 0.5) / image height"),
    ("fixation median x [px]", "double", "reference px", "median of the mapped gaze samples (robust alternative)"),
    ("fixation median y [px]", "double", "reference px", "as x"),
    ("dispersion x [px]", "double", "reference px", "SD of the mapped gaze samples"),
    ("dispersion y [px]", "double", "reference px", "as x"),
    ("gaze samples", "integer", "", "gaze samples belonging to the fixation"),
    ("mapped gaze samples", "integer", "", "of these, samples with status 'mapped'"),
    ("mapped sample fraction", "double", "0-1", "mapped gaze samples / gaze samples"),
    ("samples in reference image fraction", "double", "0-1", "fraction of mapped samples inside the image"),
    ("mean local image similarity", "double", "ZNCC", "mean 'local image similarity' of the mapped samples"),
])

_add("frame_localizations.csv", [
    ("recording id", "string", "", "recording identifier"),
    ("scene frame index", "integer", "", "0-based frame index"),
    ("timestamp [ns]", "integer (int64)", "ns, UTC epoch", "scene frame timestamp"),
    ("localization status", "string", "", "localized, a rejection reason, or not_processed (outside the window)"),
    ("reference image localized", "logical", "", "TRUE if status is localized"),
    ("keypoints", "integer", "", "SIFT keypoints detected in the frame"),
    ("matches", "integer", "", "descriptor matches passing ratio test and mutual check"),
    ("inliers", "integer", "", "matches consistent with the homography"),
    ("inlier ratio", "double", "0-1", "inliers / matches"),
    ("reprojection rmse [px]", "double", "undistorted scene px", "RMS transfer error of the inliers"),
    ("inlier coverage", "double", "0-1", "area of the inliers' convex hull / reference image area"),
    ("visible fraction", "double", "0-1", "fraction of the reference image area projected inside the scene frame"),
    ("photometric score", "double", "ZNCC", "upper-quartile local similarity between rectified frame and reference"),
    ("photometric cells", "integer", "", "grid cells used for the photometric score"),
    ("h11 .. h33", "double", "", "homography undistorted scene px -> reference px (row-major); empty if not localized"),
])


_add("aoi_metrics.csv", [
    ("recording id", "string", "", "recording identifier"),
    ("aoi", "string", "", "AOI name (unique per AOI file)"),
    ("window start [ns]", "integer (int64)", "ns, UTC epoch",
     "start of the analysis window, clipped to the data (whole recording: first gaze sample or scene frame, whichever is earlier)"),
    ("window duration [ms]", "double", "ms", "length of the analysis window, clipped to the data; censoring time for 'time to first fixation'"),
    ("exposure [ms]", "double", "ms",
     "mapped gaze samples in the window x gaze sample interval: time during which the reference was localized and the gaze "
     "could be mapped (on or off the image); everything else is unknown. Same value in every row of a recording"),
    ("aoi hit", "logical (NA without fixation data)", "", "TRUE if at least one fixation was in the AOI"),
    ("time to first fixation [ms]", "double", "ms",
     "start of the first fixation in the AOI minus 'window start [ns]' (0 if that fixation was already in progress at the "
     "window start); empty if the AOI was never fixated (then 'ttff censored' is TRUE)"),
    ("ttff censored", "logical (NA without fixation data)", "",
     "TRUE if no fixation was in the AOI: time to first fixation is right-censored at 'window duration [ms]'"),
    ("first fixation duration [ms]", "double", "ms", "duration of that first fixation; empty if none"),
    ("fixations", "integer", "", "fixations in the AOI"),
    ("total fixation duration [ms]", "double", "ms", "sum of their durations (unchanged from the fixation detector)"),
    ("visits", "integer", "",
     "runs of consecutive fixations (in time order) in the AOI; any other fixation - in no or another AOI, off the image, or "
     "not mapped (unknown) - ends a visit"),
    ("revisits", "integer", "", "visits - 1 (0 if fewer than 2 visits)"),
    ("gaze samples", "integer", "", "mapped gaze samples in the AOI (all samples, also during saccades)"),
    ("gaze dwell [ms]", "double", "ms", "gaze samples x gaze sample interval (median interval, as the gaze heatmap)"),
    ("dwell share of reference", "double", "0-1",
     "gaze samples / mapped gaze samples inside the reference image; overlapping AOIs can sum to more than 1"),
    ("dwell share of exposure", "double", "0-1", "gaze samples / mapped gaze samples = gaze dwell / exposure"),
])

_add("aoi_fixations.csv", [
    ("recording id", "string", "", "recording identifier"),
    ("fixation id", "integer", "", "as in fixations_mapped.csv"),
    ("start timestamp [ns]", "integer (int64)", "ns, UTC epoch", "unchanged"),
    ("duration [ms]", "double", "ms", "unchanged"),
    ("mapping status", "string", "", "as in fixations_mapped.csv; only 'mapped' fixations are assigned"),
    ("aoi", "string", "", "AOI name; one row per fixation and AOI"),
    ("in aoi", "logical (NA if not mapped)", "",
     "assignment by the configured rule (aoi.fixation_rule): 'position' (default) = mapped fixation position inside the AOI; "
     "'samples' = at least aoi.min_sample_fraction (0.5) of its mapped gaze samples inside (position if it has none); "
     "empty if the fixation is not 'mapped' (unknown)"),
    ("aoi sample fraction", "double", "0-1", "share of the fixation's mapped gaze samples inside the AOI; empty if it has none"),
])


_add("batch: gaze_mapped.csv, fixations_mapped.csv, aoi_metrics.csv", [
    ("reference", "string", "", "reference image (file name without extension); coordinates are pixels of this image"),
    ("recording folder", "string", "", "recording folder, relative to the study folder"),
    ("(columns of participants.csv)", "string as written", "", "every column of participants.csv except 'recording id' "
     "(e.g. participant, condition, covariates), joined by 'recording id'; empty if the recording has no row"),
    ("excluded", "logical", "", "TRUE if data_quality.csv flags this recording x reference (see 'exclusion reasons'); the rows "
     "are kept - filter in the analysis"),
    ("(all other columns)", "", "", "unchanged from the recording's own file (see that file's table); a column that only some "
     "recordings have (e.g. 'section id' of Pupil Cloud recordings) is empty for the others"),
])

_add("batch: data_quality.csv", [
    ("recording folder", "string", "", "recording folder, relative to the study folder (empty for 'missing')"),
    ("recording id", "string", "", "from the recording (for 'failed': from its info.json, if readable)"),
    ("(columns of participants.csv)", "string as written", "", "joined by 'recording id'"),
    ("format", "string", "", "native | cloud"),
    ("reference", "string", "", "reference image; one row per recording x reference (empty for 'failed' and 'missing')"),
    ("status", "string", "", "ok | failed (could not be processed: reason in 'error' and the recording's log.txt) | missing "
     "(in participants.csv, not found in the study folder)"),
    ("error", "string", "", "reason for 'failed' / 'missing'"),
    ("calibration status", "string", "", "present | missing_used_typical | missing_not_corrected (as in summary.json)"),
    ("gaze samples in window", "integer", "", "denominator of 'mapping coverage [%]' and 'worn [%]'"),
    ("worn [%]", "double", "%", "gaze samples in the window with worn >= 0.5 / samples with worn data; empty if the recording has none"),
    ("frames analysed", "integer", "", "denominator of 'localization coverage [%]'"),
    ("localization coverage [%]", "double", "%", "100 x summary.json localization.localization_coverage"),
    ("mapping coverage [%]", "double", "%", "100 x summary.json gaze.mapping_coverage"),
    ("excluded", "logical", "", "TRUE if any exclusion rule applies, or status is not 'ok'"),
    ("exclusion reasons", "string", "", "the rules that apply, e.g. 'mapping coverage 31.0 % < 50 %'; a rule whose value is "
     "unknown applies ('worn unknown'); empty if none"),
])


# Exports with tracking (development plan 6): changed descriptions and the extra columns, after the column they follow
_TRACKING_REASONS = ("tracking_gap_too_long, tracking_too_few_points, tracking_forward_backward_error, tracking_sides_disagree, "
                     "tracking_implausible_geometry, tracking_photometric_mismatch")
_TRACKING_DESCRIPTIONS = {
    ("gaze_mapped.csv", "frame localization status"):
        "localization result of the assigned frame: localized; tracked (homography from optical-flow tracking that passed "
        f"every check); a tracking rejection reason ({_TRACKING_REASONS}: the frame lies in a gap between localized frames "
        "that was not tracked; its own result is 'detection status' in frame_localizations.csv); or the localization "
        "rejection reason (too_few_keypoints, too_few_matches, no_homography, too_few_inliers, low_inlier_ratio, "
        "high_reprojection_error, implausible_geometry, low_inlier_coverage, photometric_mismatch, not_processed)",
    ("frame_localizations.csv", "localization status"):
        f"localized; tracked; a tracking rejection reason ({_TRACKING_REASONS}); a localization rejection reason; or "
        "not_processed (outside the window)",
    ("frame_localizations.csv", "reference image localized"): "TRUE if status is localized (FALSE for tracked frames)",
    ("frame_localizations.csv", "h11 .. h33"):
        "homography undistorted scene px -> reference px (row-major); empty unless localized or tracked",
}
_TRACKING_COLUMNS = {
    ("gaze_mapped.csv", "frame localization status"): [
        ("mapped via tracked frame", "logical (NA if not mapped)", "",
         "TRUE if a frame used for the mapping (sync 'interpolate': either of the two frames) has status 'tracked'; FALSE if "
         "mapped through localized frames only; empty if not mapped. The rows with FALSE are mapped exactly as without "
         "tracking")],
    ("fixations_mapped.csv", "mapped gaze samples"): [
        ("tracked gaze samples", "integer", "",
         "of these, samples mapped via a tracked frame ('mapped via tracked frame'); mapping method centroid: 1 if the "
         "centroid was mapped via a tracked frame. 0 = the fixation does not depend on tracking")],
    ("frame_localizations.csv", "localization status"): [
        ("detection status", "string", "",
         "result of the frame's own localization: localized, a localization rejection reason or not_processed (= "
         "'localization status' without tracking)")],
    ("frame_localizations.csv", "photometric cells"): [
        ("tracked from frame", "integer", "",
         "frames where tracking was tried: the localized frame whose points were tracked into this frame (the nearer side "
         "of the gap); empty otherwise and for tracking_gap_too_long"),
        ("tracking points", "integer", "",
         "points tracked into this frame from that frame and consistent with its homography (tracking.min_points, 25, "
         "needed in every frame of the gap, from both sides)"),
        ("tracking forward-backward error [px]", "double", "recorded scene px",
         "median distance by which the points tracked into this frame miss their position in the previous frame when "
         "tracked back; points above tracking.max_fb_error_px (1 px) are dropped"),
        ("tracking side disagreement [px]", "double", "reference px",
         "largest difference, at the reference positions of the tracked points, between the homographies tracked from the "
         "two sides of the gap in this frame, and of each side at the localized frame on the other side (a scene point "
         "mapped to the reference by both; at most tracking.max_disagreement_px, 2 px, for tracked frames); empty if the "
         "gap could not be tracked across"),
        ("tracking photometric score", "double", "ZNCC",
         "as 'photometric score', for the tracked homography (at least tracking.min_photometric_score, 0.35, for tracked "
         "frames); empty if the gap could not be tracked across")],
}


# Exports with corrections in effect (development plan 5): additions to descriptions and the extra columns
_REVIEW_SUFFIX = {
    ("gaze_mapped.csv", "mapping status"):
        "; with corrections also rejected_in_review: the sample belongs to a fixation placed by hand by a reviewer and had "
        "been mapped automatically (its automatic position is in an export without corrections)",
    ("gaze_mapped.csv", "frame localization status"): "; with corrections also rejected_in_review (a reviewer rejected the frame's detection)",
    ("fixations_mapped.csv", "mapping method"):
        "; manual: position placed by a reviewer (corrections.csv): median = that position, dispersion and sample fractions "
        "empty, its gaze samples are not mapped",
    ("frame_localizations.csv", "localization status"): "; with corrections also rejected_in_review (a reviewer rejected the detection)",
    ("frame_localizations.csv", "h11 .. h33"): "; frames rejected_in_review keep the rejected automatic homography (not used for mapping)",
}
_CORRECTED = ("corrected", "logical", "", "TRUE if a correction changed this row compared with the automatic result")
_REVIEW_COLUMNS = {
    ("gaze_mapped.csv", "gaze y [px]"): [(*_CORRECTED[:3],
        "TRUE if a correction changed this row (mapping status or position) compared with the automatic result: the sample was "
        "mapped through a frame rejected in review, or belongs to a fixation placed by hand")],
    ("fixations_mapped.csv", "mean local image similarity"): [
        (*_CORRECTED[:3], "TRUE if the fixation was placed by hand or changed by a frame rejection (status, method, position "
                          "or mapped gaze samples differ from the automatic result)"),
        ("automatic mapping status", "string", "", "'mapping status' of the automatic result (without corrections)"),
        ("automatic fixation x [px]", "double", "reference px", "'fixation x [px]' of the automatic result; empty if it had none"),
        ("automatic fixation y [px]", "double", "reference px", "as x")],
    ("frame_localizations.csv", "reference image localized"): [
        ("review", "string", "", "accepted / rejected by a reviewer (corrections.csv); empty if not reviewed")],
    ("aoi_metrics.csv", "dwell share of exposure"): [
        ("corrected fixations", "integer", "", "of 'fixations', those with corrected = TRUE in fixations_mapped.csv")],
    ("aoi_fixations.csv", "aoi sample fraction"): [(*_CORRECTED[:3], "as in fixations_mapped.csv")],
}
_REVIEW_FILE = [
    ("event id", "string", "", "identifier of the logged action"),
    ("recording id", "string", "", "recording identifier"),
    ("reference sha256", "string", "", "SHA-256 of the reference image's pixels when the action was taken (as summary.json)"),
    ("item", "string", "", "frame | fixation"),
    ("scene frame index", "integer", "", "frame actions: the frame"),
    ("fixation id", "integer", "", "fixation actions: the fixation"),
    ("timestamp [ns]", "integer (int64)", "ns, UTC epoch", "frame timestamp or fixation start (checked when applying)"),
    ("action", "string", "", "accept | reject (frame detection) | place (fixation position) | cannot_place | undo"),
    ("undoes", "string", "", "undo: the event id it undoes"),
    ("original status", "string", "", "automatic status of the item when the action was taken"),
    ("original x [px]", "double", "reference px", "fixations: automatic position then; empty if it had none"),
    ("original y [px]", "double", "reference px", "as x"),
    ("corrected status", "string", "", "reject: rejected_in_review; place: mapped; empty otherwise"),
    ("corrected x [px]", "double", "reference px", "place: the position clicked by the reviewer"),
    ("corrected y [px]", "double", "reference px", "as x"),
    ("reviewer", "string", "", "name entered in the plugin (File > Global settings)"),
    ("time [UTC]", "string", "", "when the action was taken (ISO 8601)"),
    ("reason", "string", "", "chosen from a fixed list (docs/output_format.md, 'Review and corrections')"),
    ("note", "string", "", "free text of the reviewer"),
    ("in effect", "logical", "", "TRUE if the action is applied in this export (undo rows: TRUE)"),
    ("not applied because", "string", "", "undone | replaced by a later action | reference image changed | automatic result changed | "
     "frame not analysed in this export | fixation not in this export | frame not in this recording | other recording"),
]


def data_dictionary(tracking: bool = False, review: bool = False) -> pd.DataFrame:
    """All output columns; ``tracking`` / ``review``: as in an export with tracking / with corrections in effect."""
    rows = []
    for r in _D:
        key = r[:2]
        r = (*r[:4], _TRACKING_DESCRIPTIONS[key]) if tracking and key in _TRACKING_DESCRIPTIONS else r
        rows.append((*r[:4], r[4] + _REVIEW_SUFFIX[key]) if review and key in _REVIEW_SUFFIX else r)
        if tracking:
            rows.extend((r[0], *c) for c in _TRACKING_COLUMNS.get(key, ()))
        if review:
            rows.extend((r[0], *c) for c in _REVIEW_COLUMNS.get(key, ()))
    if review:
        rows.extend(("corrections.csv", *c) for c in _REVIEW_FILE)
    return pd.DataFrame(rows, columns=["file", "column", "type", "unit", "description"])


def markdown_tables() -> str:
    out = []
    df = data_dictionary()
    for file, grp in df.groupby("file", sort=False):
        out.append(f"### `{file}`\n\n| column | type | unit | description |\n|---|---|---|---|")
        for r in grp.itertuples(index=False):
            out.append(f"| `{r.column}` | {r.type} | {r.unit} | {r.description.replace('|', '/')} |")
        out.append("")
    return "\n".join(out)
