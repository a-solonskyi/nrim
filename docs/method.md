# Method, quality control and limitations

Labels used below: **[documented]** = stated in Pupil Labs documentation or source code
(see `feasibility.md` for the sources); **[design]** = an engineering decision of this
project; **[measured]** = observed in this project's tests or benchmarks (synthetic data
unless stated otherwise).

## 1. What is mapped

Neon reports gaze in pixels of the scene video (1600 x 1200 px, nominal 30 Hz; gaze up to
200 Hz; origin top-left) **[documented]**. The scene camera is a wide-angle camera with
factory-calibrated intrinsics and eight distortion coefficients in OpenCV order
`(k1, k2, p1, p2, k3, k4, k5, k6)` **[documented]**. The module finds a *planar* reference
image (poster, advertisement, flat face of a package, shelf label) in each scene frame and
transforms gaze into the reference image's pixel coordinates.

## 2. Processing steps

1. **Reference model** - SIFT features of the reference (analysed at a working size of at
   most 1280 px on the long side; coordinates are always reported in original pixels),
   RootSIFT descriptors, and a low-resolution greyscale copy for dense comparison **[design]**.
2. **Per frame, independently** (no tracking, no temporal smoothing; optional gap filling: section 2b; optional review and
   correction by a person: section 6c) **[design]**:
   1. SIFT keypoints in the scene frame (full resolution by default).
   2. Matching reference -> scene: Lowe's ratio test (0.8) and mutual nearest neighbours.
   3. The matched scene keypoints are **undistorted** with the recording's calibration.
   4. Homography *reference -> undistorted scene* with MAGSAC++ (3 px threshold), refined by
      least squares on the inliers; inverted to *undistorted scene -> reference*.
   5. Acceptance criteria - the frame is "localized" only if **all** hold (defaults; all
      configurable and written to `summary.json`):

      | criterion | default | rejects |
      |---|---|---|
      | matches | >= 12 | `too_few_matches` |
      | inliers | >= 25 | `too_few_inliers` |
      | inlier ratio | >= 0.15 | `low_inlier_ratio` |
      | inlier reprojection RMSE | <= 2.5 px | `high_reprojection_error` |
      | projected outline convex, not mirrored, in front of the camera, shortest side >= 40 px, local stretch <= 8 | | `implausible_geometry` |
      | convex hull of inliers / reference area | >= 0.04 | `low_inlier_coverage` |
      | dense similarity (upper-quartile local ZNCC between the rectified frame and the reference; skipped if < 6 textured cells are visible) | >= 0.35 | `photometric_mismatch` |

      The thresholds are engineering defaults, **not calibrated confidence levels**. They were
      chosen on synthetic data only: e.g. `min_inliers` was raised from 15 to 25 after the benchmark showed
      accepted frames with up to 30 px registration error at 15-21 inliers (25 removed all frames > 10 px
      and rejected 0.2 % of accurate frames). They have not been tuned on real recordings.
3. **Local image similarity grid** - for every localized frame, ZNCC between the rectified
   frame and the reference in cells of ~1/16 of the image (stored per frame). Gaze on a cell
   with similarity < 0.3 is flagged `possibly occluded` **[design]**. Undefined (empty) where
   the reference cell has no texture (grey-level SD <= 6) or lies on the outer ring of cells.
4. **Gaze mapping** - each gaze sample (plus an optional constant offset, e.g. Neon Player's
   gaze offset correction) is undistorted and mapped. Synchronisation (see section 3).
5. **Fixation mapping** - each fixation's own gaze samples (by `fixation id`, else by time
   range) are mapped individually; the fixation position is their mean (the convention of
   Pupil Cloud's Reference Image Mapper **[documented]**), with median, dispersion and counts.
   A fixation is `mapped` if >= 50 % of its samples are mapped, otherwise `partially_mapped`
   or the dominant failure status. Durations are copied, never recomputed.
6. **Aggregation and figures** - heatmaps, fixation plot, scanpath, validation views.

## 2b. Filling short gaps by tracking (optional, off by default)

**[design]** `--tracking` / config `tracking.enabled` / plugin *Fill gaps* (export only). Frames are still localized
independently; afterwards, every **gap** - a run of frames that are not localized, with a localized frame on both
sides, inside the analysed range - of at most `max_gap_frames` (10) frames is tried:

1. **Points**: up to 1,000 Shi-Tomasi corners at least 10 px inside the projected outline of each localized
   frame next to the gap; their reference positions come from that frame's homography.
2. **Tracking**: pyramidal Lucas-Kanade optical flow (21-px window, 4 levels) frame by frame through the gap, from
   both sides, in the recorded image. A point is dropped if tracking it back one frame misses its start by more
   than `max_fb_error_px` (1 px), if it leaves the image, or if it does not fit the frame's homography.
3. **Homography per frame** from the tracked points and their reference positions, on undistorted coordinates
   (MAGSAC++, 3 px, then least squares on the inliers) - in both directions.
4. **Checks** - the frame gets status `tracked` only if all pass; otherwise it stays unlocalized with the reason
   (`output_format.md`, section "Filling gaps by tracking"): at least `min_points` (25) points in every frame of
   the gap in both directions; each direction, tracked across the whole gap, matches the localized frame on the
   other side, and the two directions match each other in this frame, both within `max_disagreement_px` (2 px of
   the reference image: where the two put the same scene point, at the reference positions of the tracked
   points); plausible geometry (as for localization);
   dense photometric score >= `min_photometric_score` (0.35), never skipped.
5. The homography of a tracked frame is the estimate from the **nearer** side; its local similarity grid is computed
   as for localized frames, so `possibly occluded` works there too. Gaze is mapped through tracked frames exactly
   as through localized ones and marked (`mapped via tracked frame`).

Deviations from the development plan's wording, all measured (`testing.md` 1l): **corners instead of the frames'
SIFT inliers** - next to a gap the localized frames are borderline: on the real recording they had 25-45 inliers,
and 3 of 5 gaps fell below the 25 points needed, while 92-800 corners were found and kept; **agreement where the
tracked points are**, not over the whole visible image - on the real image the inliers covered 7-21 % of the
reference, and a localization and a one-frame track that agree to a median of 0.2-2.4 px at the inliers differ by
up to 2-41 px elsewhere (extrapolation, not tracking error); and **agreement in reference px** (2 px), not in scene
px - with 1 scene px a frame of a distant poster was accepted with 2.6 px median error.

**[measured]** (`testing.md` 1l; synthetic data with exact ground truth unless stated):

* **Gaps in sharp frames** (localizations removed on purpose, up to 10 frames): tracked, median error of the tracked
  frames 0.19-0.53 px (the removed localizations: 0.13-0.50 px); with fast head motion 0.67-1.21 px (localizations
  0.60-1.00 px). A gap behind an occluder was rejected.
* **Real failures** (benchmark: 14 scenarios incl. quick head turns, strong blur, an occluder during head turns,
  look-away, negative control): 22 gaps; 2 longer than 10 frames (69 frames), the other 20 (78 frames) all rejected
  (two sides disagree: 44 frames, forward-backward error: 20, too few points: 14). **No frame tracked, so no coverage
  gain**; none during look-away, in the negative control or without the reference in view. The localized frames
  next to such gaps are blurred themselves (25-40 inliers, up to 5.5 scene px error), and tracking into heavy blur is
  not accurate enough (0.6-1.5 scene px error from a single step). With the first default (agreement within 1 scene px)
  2 frames were tracked, with a median error of 1.8 and 2.6 px - above the tolerance of 1 px - so the check was
  tightened to reference px.
* **Real recording** (cat_study, 1:40-2:45, every frame): 9 short gaps (27 frames), all rejected: the localized frames
  on both sides of each gap disagreed by 21-1,431 reference px (localizations with few inliers of a small,
  sometimes covered or hand-held cushion). Coverage with tracking = without (21.3 % of frames, 20.6 % of gaze).
* During fast head turns, gaze mapped between two frames is limited by synchronisation, not by the homography:
  with the *true* homography in the tracked frame the gaze error stayed 7.9 px (median) - a 30 Hz video cannot follow
  a fast turn between two frames (also for localized frames: up to 29 px in the head-turn scenario).
* **Frames skipped at speed/accuracy levels 2-3** (measured only; not a setting): tracking into the skipped frames
  brought the median gaze error close to level 5 (fast head motion: level 3 1.71 -> 0.76 px, level 2 3.39 -> 0.92 px,
  level 5 0.65 px; head turns: 0.70 -> 0.41 and 1.34 -> 0.43 px, level 5 0.32 px) at 1.6-2.3x the speed of level 5
  instead of 2.9-5.1x; the 95th percentiles stay higher (fast motion, level 3: 2.91 px vs 1.49 px), and distant small
  targets gain little (their loss comes from the lower resolution).

## 3. Synchronisation of 200 Hz gaze with 30 Hz video

Gaze and scene frames have separate timestamps **[documented]**. Frame times are taken from
`world_timestamps.csv` / the native `.time` files, never from a nominal frame rate. Options:

| `sync` | rule | timing error |
|---|---|---|
| `interpolate` (default) | map the sample through both frames that bracket it in time and blend linearly by time; both frames must be localized and within 50 ms | small while the motion between two frames is roughly linear |
| `nearest` | closest frame within 50 ms | up to half a frame interval (~17 ms) |
| `backward` | latest frame at or before the sample (Neon Player's convention) | up to one frame interval |

**[measured]** In the synthetic baseline benchmark (moving head, 1200 x 1600 px reference), nearest-frame mapping gave a median gaze-mapping error of 2.65 px (95th percentile 7.3 px); interpolation reduced it to 0.23 / 1.17 px on the same recording. Samples next to a non-localized frame (typically during fast head turns) are left unmapped with status `bracket_not_localized`; mapping them through the nearest frame (`interpolation_fallback=true`) produced errors with a median of 11-30 px and up to ~280 px in development runs. **[unverified]** Interpolation assumes that the frame timestamp
represents the image content uniformly; Neon's exact exposure timing and any rolling-shutter
effect have not been characterised here.

## 3b. Speed versus accuracy

Two settings trade accuracy for speed: analysing only every n-th scene frame (`--frame-step`;
gaze is then interpolated between analysed frames, which are n frame intervals apart) and the
analysis resolution (`--scene-scale`). The Neon Player plugin offers them as one slider
(*Speed vs accuracy*) plus a *CPU cores* slider (cores used by jobs; default: all but one).

**[measured, synthetic]** Mean over three 8-s recordings (moderate head motion, fast head
motion, distant target), 4 CPU cores; time = seconds per recording frame; error = gaze-mapping
error in reference px for mapped samples on a 1200 x 1600 px reference:

| plugin level | frames | resolution | time per frame | relative speed | median error (fast motion) | p95 error (fast motion) | found (distant target) |
|---|---|---|---|---|---|---|---|
| 5 (default) | all | 100 % | 0.110 s | 1x | 0.6 | 1.6 | 99 % |
| 4 | all | 75 % | 0.071 s | ~1.6x | 0.7 | 1.6 | 97 % |
| 3 | every 2nd | 75 % | 0.035 s | ~3x | 1.8 | 4.3 | 97 % |
| 2 | every 3rd | 75 % | 0.025 s | ~4.5x | 3.3 | 9.2 | 99 % |
| 1 | every 6th | 50 % | 0.007 s | ~14x | 13.8 | 36.2 | 18 % |

Skipping frames costs accuracy mainly during head movement; low resolution mainly loses small
or distant targets. Level 1 is for screening only. Changing the resolution creates a separate
cache; frames already analysed at the same resolution are reused at any frame step.

## 4. Status codes

Every gaze row has a `mapping status`; nothing is silently dropped or merged:
`mapped`, `not_localized` (reason in `frame localization status`), `bracket_not_localized`,
`no_scene_frame`, `invalid_gaze` (missing, or outside the lens model's valid range),
`off_plane` (gaze ray misses the reference plane), `outside_window`. Mapped samples are
further split by `gaze detected in reference image` (TRUE/FALSE) and `possibly occluded`.
Blinks, `worn` and fixation ids are passed through unchanged; they are not used to drop rows.

## 5. Lens distortion - two issues found and handled

* **[measured]** `cv2.undistortPoints` with default settings is inexact towards the edges of
  Neon's wide-angle image (median 0.2 px at 500-700 px from the centre, ~5 px at 700-900 px,
  up to 70-280 px in the extreme corners). The module refines the result with Newton
  iterations against the exact forward model (round-trip error < 1e-7 px).
* **[measured]** Neon's distortion model folds back beyond ~64 deg from the optical axis (just
  outside the image corners). Points there have no valid undistorted position and are
  returned as missing (`invalid_gaze`) instead of a wrong value.
* **[measured]** OpenCV's SIFT reports keypoints ~0.26 px too far right/down (verified for
  OpenCV 5.0). The offset is measured once per process on synthetic blobs and subtracted.

## 6. Heatmaps

Gaussian-smoothed weighted histograms on the reference image; sigma = 2.5 % of the image's
long side by default (configurable, printed in the title). Three weightings are always
produced: **fixation duration** (ms), **fixation count**, and **gaze dwell** (gaze samples x
median sample interval). Only `mapped` fixations inside the image contribute. Values are
absolute (weight per 100 x 100 reference px), **not normalised** per participant or by
recording length; pooling across participants must be done explicitly (e.g. by averaging the
`*_density.npy` arrays with the weighting your design requires). A heatmap reflects where
mapped data exist: unmapped time is absent, not zero attention.

## 6b. AOI statistics

AOIs are polygons in reference-image pixels (`<image name>.aois.json`; format, rules and every
column in `output_format.md`, section "AOIs"). A fixation belongs to an AOI if its mapped position
lies inside or on the outline (alternative: >= 50 % of its mapped gaze samples; optional margin);
a point inside several overlapping AOIs counts for each of them. Methodological choices, all in the
direction of not inventing data:

* Only **observed** data count: mapped gaze samples and fully mapped fixations. `exposure` = time with
  mapped gaze is reported in every row, and `dwell share of exposure` (dwell / exposure) is the
  measure that stays comparable when localization coverage differs between recordings.
* Time to first fixation is measured from the start of the analysis window; AOIs never fixated are
  **right-censored** at the window end (flag `ttff censored`), for survival models instead of an
  arbitrary fill value.
* A visit is a run of consecutive fixations in the AOI; a fixation that could not be mapped ends a
  visit (unknown is not treated as "still inside"), so revisits are an upper bound when localization
  drops out.

Checked against ground truth on a synthetic recording (`testing.md` 1i): all fixation-based
metrics equal the true values exactly; gaze dwell exactly as well (no sample's mapping error exceeded
its distance to an AOI outline).

## 6c. Review and correction

**[design]** (development plan 5; outputs in `output_format.md`, section "Review and corrections"). In Neon Player's
*Review fixations* panel (button *Review fixations*; docked next to the video, timeline row *Review*) a person checks the doubtful parts of the export window and corrects them. A correction is a
**human measurement**: the reviewer sees in the scene video where the gaze lies on the reference and clicks that point on
the reference image, or judges that a frame's detection is wrong. It is never computed or guessed by the software, it is
marked in every output row it changes (`corrected`, `mapping method` manual, status `rejected_in_review`), logged with
reviewer, time and reason, reversible, and it never overwrites the automatic result (the localization cache is not
changed; the automatic values stay in `fixations_mapped.csv`; `--no-corrections` gives the automatic export).

* **Placing a fixation** gives the fixation one position; its gaze samples do **not** get that position (a click is one
  point for 20-140 samples; giving each the same point would invent per-sample data, zero dispersion, point masses in the
  gaze heatmap and extra exposure). Consequence: fixation metrics include hand-placed fixations, gaze dwell, the gaze
  heatmap, AOI gaze dwell and exposure do not. Samples of a placed fixation that were mapped automatically are set to
  `rejected_in_review`: the reviewer judged that mapping wrong.
* **Rejecting a frame** removes its homography from the mapping exactly as a failed localization would (interpolated
  samples next to it become `bracket_not_localized`).
* An action applies only to the result it was made on (same reference pixels; same automatic frame / fixation values);
  otherwise it is reported and its item is back in the list (*re-check*).

**Review list** (`neon_rim/review.py`), computed from the automatic result, sorted by tier, then time; items that need a
re-check first:

| tier | item | default threshold |
|---|---|---|
| 1 | fixation not (fully) mapped while the reference was localized nearby | inside a gap of <= 2 s between localized frames, or <= 0.5 s from a localized frame |
| 2 | mapped fixation through a doubtful frame | <= 30 inliers (25 needed), an isolated detection (run of <= 3 localized frames), or a tracked frame |
| 3 | mapped fixation with doubtful gaze | > 50 % of its mapped samples *possibly occluded*, or dispersion > 2x the recording's median and > 1 % of the image's long side |
| 4 | doubtful frames (as tier 2) without fixation samples | runs of such frames |
| 5 | a fixation corrected via *Current* (at the playhead) that meets none of these | - |

The thresholds are engineering choices, not calibrated. Dispersion is relative because reference px per scene px depend on
the distance and the image's resolution (cat_study: median 32 px); the floor of 1 % keeps synthetic recordings (median
0.3 px) from flagging 1-px fixations. **[measured, real recording]** cat_study, 1:40-2:45 (250 fixations, 51 mapped,
416 of 1,953 frames localized): **39 items** - tier 1: 20 (15 not localized, 5 partially mapped, 4.3 s of fixations against
9.3 s mapped; including the 9 fixations in the three gaps at frames 4184-4267), tier 2: 4, tier 3: 9, tier 4: 6 frame runs;
each action is applied in 0.05 s. p004 (estimate from the screening, every 3rd frame at 50 %): about 5-15 items per image.

Not offered: editing single gaze samples, also for tier 4 frames (their gaze is between fixations and moves within the
frame, so there is no single point to click: the reviewer accepts or rejects the frame's detection by the ring of its gaze); a homography made by hand from clicked point pairs (a 4-point registration on a
small, blurred target is not trustworthy); "not on the reference" as data (it would need a mapped status without a position:
recorded as the verdict *cannot place* instead); a second reviewer and agreement statistics (Cohen's kappa; the log records
the reviewer of every action, so this can be added later).

## 7. Limitations

* **Real-world example of the main limitation [measured, real Neon recording].** A freestanding
  soft-drink display (shelves of bottles at different depths, two visible faces, light-box cut-outs)
  with a reference photo taken at an angle: 0 of 1,395 frames localized; the best frame had 11
  consistent matches (25 required, successful frames typically have hundreds). Cropping flat parts
  of the same photo (cut-outs, brand cards, banner) gave <= 5 consistent matches. Learned matchers
  (DISK+LightGlue, LoFTR; tested offline on two frames) found more matches, but they did not
  support a single homography for the display - the problem is the 3D geometry, not only the
  feature detector.
* **Works best with flat or flat-like targets.** One homography models one plane. Shallow objects
  work in practice (real recordings, user's check 2026-11-29: a cat-shaped pillow photographed
  frontally); a shelf with products at different depths, cylindrical packaging (cans, bottles),
  strongly curved or deformable surfaces, and deep 3D displays are mapped approximately at best;
  errors grow with depth variation and viewing angle. Use one reference image per (approximately)
  flat face.
* **Changing content.** Screens, packaging that differs from the reference (new print run,
  price labels), or lighting that changes the appearance strongly reduce matching.
* **Repetitive patterns.** Identical repeated elements (rows of the same product, tiled
  patterns) make feature matches ambiguous; the ratio test removes them, so such references are
  usually *not localized* rather than mis-localized **[measured, synthetic]**. Several identical
  copies of the reference in view (e.g. the same package twice on a shelf) can be localized on
  either copy - nothing in the method decides which one the participant looked at. Restrict
  the analysis window (events) in such scenes.
* **Occlusion.** A hand or person in front of the reference does not prevent localization if
  enough of the reference stays visible. Gaze on the occluder is then mapped onto the reference
  as if it were visible; the `possibly occluded` flag detects this only where the reference
  has local texture **[measured, synthetic]**: in the occlusion benchmark 707 of 768 samples on the occluder were flagged (99 % of those where the flag is defined), with 30 of 699 unoccluded samples flagged falsely (4.3 %); in another recording the flag was undefined for 124 of 160 occluded samples because the occluder covered untextured parts. The flag has not been validated on real hands or people.
* **Low texture.** Plain, glossy, transparent or very small references give too few features.
  The reference image needs detail at the scale at which it is seen in the scene video.
* **Distance and blur.** Localization requires the reference to appear reasonably large and
  sharp. Fast head movements cause motion blur; such frames are rejected.
* **No temporal model.** Frames are localized independently: robust to tracking drift, but
  no recovery of frames that fail individually and no temporal outlier filter. The optional gap filling
  (section 2b) recovers a failed frame only where the localized frames on both sides agree; in the gaps measured
  so far (motion blur, real recording) they did not.
* **Accuracy figures are synthetic.** They quantify the image-geometry part of the pipeline
  under rendered conditions; they do not include eye-tracker error, real image formation,
  or calibration error of a real device.
