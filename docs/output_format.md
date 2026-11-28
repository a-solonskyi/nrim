# Output format

All files of one run are written to the output folder (`neon-rim map ... -o OUT`, or
`<export folder>/reference_image_mapper/` from Neon Player). The recording folder is never
written to (the Neon Player plugin caches localizations in Neon Player's own
`<recording>/.neon_player/cache/ReferenceImageMapperPlugin/`).

| file | content |
|---|---|
| `gaze_mapped.csv` | **every** gaze sample of the analysed recording (one row per input row), mapped or with the reason why not |
| `fixations_mapped.csv` | every fixation overlapping the analysis window, mapped through its own gaze samples |
| `frame_localizations.csv` | one row per scene frame: localization result, quality metrics, homography |
| `summary.json` | provenance and coverage: software versions, all settings, reference-image SHA-256, input file hashes, camera calibration status, status counts, coverage with denominators, warnings |
| `data_dictionary.csv` | the tables below, machine-readable |
| `reference_image.png/.jpg` | copy of the reference image (defines the coordinate system) |
| `heatmap_<weighting>.png` | annotated heatmap; `<weighting>` = `fixation_duration`, `fixation_count`, `gaze` |
| `heatmap_<weighting>_density.npy` | smoothed density (float32) at working resolution; unit in `summary.json` (`heatmaps.<weighting>.unit`) |
| `heatmap_<weighting>_density16.png` | same, 16-bit PNG scaled to 0..65535 = 0..`density_max` |
| `fixations.png`, `scanpath.png` | fixations (area proportional to duration) with and without temporal connections |
| `validation_frames.png` | 8 side-by-side validation views (scene frame with projected outline and gaze / reference image with mapped gaze) |
| `validation.mp4` | the same view for every 2nd frame (optional; H.264 if PyAV is available) |
| `report.html` | interactive report, one self-contained file that works offline (see below) |
| `aoi_metrics.csv` | one row per AOI: hit, time to first fixation (with censoring flag), fixations, durations, visits, gaze dwell, exposure (only if AOIs are defined, see "AOIs") |
| `aoi_fixations.csv` | one row per fixation and AOI: assignment of every fixation |
| `aois.json` | copy of the AOIs used (same format as the AOI file) |
| `corrections.csv` | the reviewer's log (only if the recording has one; see "Review and corrections") |

## `report.html`

Opens in any current browser without network (reference image and data embedded; no external
links). Heatmap layer (fixation duration / fixation count / gaze dwell; palette; opacity;
background), scanpath with hover information per fixation (id, start, duration, mapped gaze
samples, position), play-through of the fixations in time, a time-range filter (also from the
timeline by dragging, or `report.html#range=2,10` in seconds) that applies to the image, the heatmap
and the numbers, a coverage timeline, the numbers with their denominators, and links to the files.
With AOIs: an AOI layer (switch *AOIs*) and an AOI table with the numbers of `aoi_metrics.csv` for
the whole analysis window (the time-range filter does not apply to it; checked against the CSV in
`tests/test_aoi.py`).

* Times: seconds from the first scene frame of the analysed window (the page embeds integer ms).
* The numbers are computed by the page from the embedded rows of `gaze_mapped.csv` (samples with
  status other than `outside_window`), `fixations_mapped.csv` (a fixation belongs to a time range by
  its start) and `frame_localizations.csv` (frames of the analysed window); for the whole window they
  equal `summary.json`. Dwell time = on-image samples x the median gaze sample interval (as the gaze
  heatmap). Checked automatically against the CSV files (`tests/test_report.py`).
* The heatmaps are recomputed in the page on a grid of at most 400 cells per side with the same
  sigma; their colours are relative to the maximum of the selection. For analysis use the
  `heatmap_*_density.npy` files.
* Size: ~25 bytes per gaze sample plus the image (< 15 MB up to ~45 min of analysed window at
  200 Hz; a warning is logged above 15 MB).

## Filling gaps by tracking (`--tracking`, plugin *Fill gaps*)

Off by default; method, checks and measured accuracy in `method.md`, section 2b. **An export without tracking is
byte-identical to one made before tracking existed** (same files, columns and values; checked by
`tests/test_tracking.py` against neon-rim 0.4.0). With tracking, a frame in a short gap between two localized frames
whose tracked homography passed every check gets the frame status **`tracked`** (never `localized`); a frame of such
a gap that could not be tracked keeps no homography and gets a **tracking rejection reason** as its status:

| status | meaning |
|---|---|
| `tracked` | homography from optical-flow tracking that passed every check; gaze is mapped through it |
| `tracking_gap_too_long` | the gap has more frames than `tracking.max_gap_frames` (10): not tracked |
| `tracking_too_few_points` | in some frame of the gap fewer than `tracking.min_points` (25) tracked points were left in one of the two directions (lost, outside the image, or not consistent with one homography): the gap is rejected |
| `tracking_forward_backward_error` | as before, but mostly because points tracked back one frame missed by more than `tracking.max_fb_error_px` (1 px) |
| `tracking_sides_disagree` | the two directions differ by more than `tracking.max_disagreement_px` (2 reference px) in this frame, or a direction tracked across the gap does not match the localized frame on the other side (then the whole gap is rejected) |
| `tracking_implausible_geometry` | as `implausible_geometry` of localization |
| `tracking_photometric_mismatch` | dense similarity to the reference below `tracking.min_photometric_score` (0.35), or too little visible to compare |

The frame's own localization result is kept in `detection status`. Frames before the first and after the last
localized frame of the analysed range are not in a gap and keep their status. What else changes in an export with
tracking (columns marked *with tracking* in the tables below):

* `gaze_mapped.csv`: `mapped via tracked frame` (TRUE / FALSE for mapped rows); `frame localization status` can be
  `tracked` or a tracking reason. `mapping status` of a sample mapped through a tracked frame is `mapped`, so every
  figure, heatmap and AOI metric uses it. Rows with FALSE are mapped exactly as without tracking.
* `fixations_mapped.csv`: `tracked gaze samples` (of the fixation's mapped samples, those via a tracked frame).
* `frame_localizations.csv`: `detection status`, `tracked from frame`, `tracking points`,
  `tracking forward-backward error [px]`, `tracking side disagreement [px]`, `tracking photometric score`; `h11 .. h33`
  hold the tracked homography; `reference image localized` stays FALSE for tracked frames.
* `summary.json`: `config.tracking`; `localization.frames_tracked`, `localization.coverage_with_tracking`,
  `localization.tracking` (`gaps` between localized frames that contain a failed frame, `gaps_longer_than_max`,
  `frames_tracked`, `rejected` = frames per tracking reason, `seconds`); `gaze.mapped_via_tracked_frame`.
  `localization.localization_coverage` still counts localized frames only.
* `report.html`: tracked frames in amber on the coverage timeline; rows *tracked (gaps filled)* and *via tracked
  frames* in the numbers. `validation.mp4` shows every analysed frame (not every 2nd), tracked ones with an amber
  outline and the badge *TRACKED from frame N*; `neon-rim frame` shows frames as exported.
* `data_dictionary.csv` lists the extra columns. Tracked frames are not written to the localization cache: the
  cache keeps every frame's own localization, and tracking is repeated (in seconds) by every export.

To analyse localized frames only (the result without tracking), drop the rows mapped via tracked frames:

```r
g <- readr::read_csv("gaze_mapped.csv")
g_loc <- dplyr::filter(g, `mapping status` == "mapped", !`mapped via tracked frame`)   # = export without tracking
f <- readr::read_csv("fixations_mapped.csv")
f_loc <- dplyr::filter(f, `mapping status` == "mapped", `tracked gaze samples` == 0)  # fixations not using tracking
```

## Review and corrections (plugin button *Review fixations*)

Development plan 5; method, queue and thresholds in `method.md`, section 6c. **A correction is a human measurement, not
a guess**: it is marked in every output row it changes, logged, reversible, and the automatic result is never overwritten.
**An export of a recording without a correction log is byte-identical to one made before review existed**
(`tests/test_tracking.py`, digests of neon-rim 0.4.0).

**The log.** `<image name>.corrections/<recording id>.jsonl` next to the reference image (`cat.jpg` ->
`cat.corrections/<id>.jsonl`), one JSON object per action, append-only (an undo is a new line). The plugin's *Export*,
`neon-rim map` and `neon-rim batch` find it automatically; `--no-corrections` (map, batch) gives the automatic result. Each
action stores the recording id, the reference image's SHA-256 (decoded pixels, as `summary.json`), the item (frame: scene
frame index and timestamp; fixation: fixation id and start timestamp), the automatic value it was made on (frame: status,
inliers, homography; fixation: status and position), the new value, reviewer, time (UTC), reason, note and the settings.

| action | item | effect on the outputs |
|---|---|---|
| `accept` | frame or fixation | none (the item is reviewed; `review` = accepted in `frame_localizations.csv` when other corrections are in effect) |
| `reject` | frame | status `rejected_in_review`: gaze is not mapped through the frame (`not_localized` / `bracket_not_localized`, as for any frame without a homography); fixations are recomputed from their gaze samples |
| `place` | fixation | position = the reviewer's click; `mapping status` mapped, `mapping method` manual; the fixation's own gaze samples are never given that position: those mapped automatically get the status `rejected_in_review` |
| `cannot_place` | fixation | none (reviewed: the position cannot be told; it stays unmapped) |
| `undo` | the action it names | that action is no longer in effect (the item's previous action, if any, is again) |

Reasons (fixed lists, plus a free-text note): reject - *outline wrong*, *another object or a copy of the reference*, *other*;
place - *reference visible but not localized*, *outline wrong*, *other*; cannot place - *gaze on an object in front*, *not on
the reference*, *cannot tell*.

**When things change afterwards.** An action is applied only if it was made on the same reference image (SHA-256) and the
item's automatic result is still the one it was made on (same frame status, inliers and homography; same fixation status and
position, compared after the frame rejections in effect). Otherwise it is **not applied**, reported (`corrections.csv`
column `not applied because`, `summary.json` `corrections.not_applied`) and its item is back at the top of the review list as
*re-check*. AOIs can change freely: corrections are positions, and AOIs are assigned at every export. Changing the speed /
accuracy level, *Sync*, *Fill gaps* or the export window can change the automatic result and so send items back for re-check.
`neon-rim batch` processes a recording again when its log changes (localizations from its cache).

**What changes in an export with a correction in effect** (a rejection or placement; columns marked *with corrections* in the
tables below; accepts, undone and not applied actions change no data file):

* `gaze_mapped.csv`: `corrected` (TRUE where the row differs from the automatic result: through a rejected frame, or a sample of
  a fixation placed by hand); `mapping status` / `frame localization status` can be `rejected_in_review`.
* `fixations_mapped.csv`: `mapping method` `manual` (median = the placed position; dispersion, sample fractions and similarity
  empty; `mapped gaze samples` 0); `corrected`; `automatic mapping status`, `automatic fixation x [px]`, `automatic fixation y
  [px]` (the result without corrections).
* `frame_localizations.csv`: status `rejected_in_review` (the rejected homography is kept in `h11 .. h33`, not used); `review`.
* `aoi_fixations.csv`: `corrected`. `aoi_metrics.csv`: `corrected fixations`. A fixation placed by hand counts for every
  fixation metric (hit, time to first fixation, fixations, duration, visits) but not for gaze dwell or exposure, which count
  mapped gaze samples only - an AOI can therefore have a hit with 0 gaze samples.
* Figures: placed fixations with a dashed dark ring in `fixations.png` / `scanpath.png` (legend), counted in the heatmap
  subtitle; `report.html`: dashed violet rings, rejected frames violet on the timeline, rows *rejected in review* and
  *placed by hand*; validation views: violet badge *REJECTED IN REVIEW* with the dashed rejected outline, a dashed violet
  ring at a placed fixation; `neon-rim frame` shows frames as exported.
* `summary.json` `corrections` (also without a correction in effect, whenever the recording has a log): `file`, `events`,
  `in_effect` (per action), `not_applied` (per reason), `reviewers`, `frames_rejected`, `fixations_placed`, `fixations_moved`
  (placed that had been mapped automatically), `fixations_placed_duration_ms`, `gaze_samples_unmapped` (mapped automatically,
  not after the corrections). `corrections.csv` and this key are the audit trail: after undoing every correction all other
  files are byte-identical to the automatic export (`tests/test_review.py`).

Sensitivity analysis without a second export:

```r
f <- readr::read_csv("fixations_mapped.csv")
f_auto <- dplyr::filter(f, `automatic mapping status` == "mapped")   # the automatic result (positions: automatic x/y)
f_corr <- dplyr::filter(f, `mapping status` == "mapped")             # with corrections
f_hand <- dplyr::filter(f, `mapping method` == "manual")             # placed by hand
```

`corrections.csv` (one row per logged action, undone ones included):

| column | type | unit | description |
|---|---|---|---|
| `event id` | string |  | identifier of the logged action |
| `recording id` | string |  | recording identifier |
| `reference sha256` | string |  | SHA-256 of the reference image's pixels when the action was taken |
| `item` | string |  | frame / fixation |
| `scene frame index` | integer |  | frame actions: the frame |
| `fixation id` | integer |  | fixation actions: the fixation |
| `timestamp [ns]` | integer (int64) | ns, UTC epoch | frame timestamp or fixation start (checked when applying) |
| `action` | string |  | accept / reject / place / cannot_place / undo |
| `undoes` | string |  | undo: the event id it undoes |
| `original status` | string |  | automatic status of the item when the action was taken |
| `original x [px]`, `original y [px]` | double | reference px | fixations: the automatic position then; empty if it had none |
| `corrected status` | string |  | reject: rejected_in_review; place: mapped; empty otherwise |
| `corrected x [px]`, `corrected y [px]` | double | reference px | place: the position clicked by the reviewer |
| `reviewer` | string |  | name entered in the plugin (File > Global settings) |
| `time [UTC]` | string |  | when the action was taken (ISO 8601) |
| `reason`, `note` | string |  | reason from the fixed list; free text. The plugin's Review panel fills the reason in: a placed fixation *reference visible but not localized* (it had no automatic position) or *outline wrong* (a mapped fixation moved); *cannot tell* for a fixation left unmapped; *outline wrong* for a rejected detection; its notes are empty (logs written earlier may hold other reasons and notes) |
| `in effect` | logical |  | TRUE if applied in this export (undo rows: TRUE) |
| `not applied because` | string |  | undone / replaced by a later action / reference image changed / automatic result changed / frame not analysed in this export / fixation not in this export / frame not in this recording / other recording |

## AOIs (areas of interest)

**Defining AOIs.** In Neon Player: *AOI* (draw rectangles and polygons, move and reshape them, name, colour,
delete, grid, import; see the "?" there). Everything is saved at once to **`<image name>.aois.json` next
to the reference image** (`cat.jpg` -> `cat.aois.json`); `neon-rim map` and the plugin's *Export* use
this file automatically, so all tools use the same AOIs. Command line alternatives: `--aois FILE`, or
`--aoi-grid 3x3` (rows x columns of equal cells named `r1c1`, `r1c2`, ...).
The file can also be written by hand or by a script:

```json
{"format": "neon-rim AOIs", "version": 1,
 "image": {"file": "cat.jpg", "width": 1200, "height": 1600, "sha256": ""},
 "aois": [{"name": "logo", "shape": "rectangle", "color": "#e69f00",
           "points": [[100, 50], [400, 50], [400, 200], [100, 200]]},
          {"name": "claim", "shape": "polygon", "color": "#56b4e9",
           "points": [[500, 900], [1100, 950], [800, 1300]]}]}
```

* `points`: corners in reference image pixels at the image's original resolution (the coordinates of
  `gaze_mapped.csv`); at least 3; any polygon (even-odd rule for self-crossing outlines).
* Names must be unique. `image.width`/`height` must equal the reference image's size (otherwise the
  run stops with an error); `sha256` (of the decoded pixels, as `summary.json` `reference_image.sha256`)
  is optional and only produces a warning when it differs.

**Assignment rules** (`config.aoi`, CLI `--aoi-rule`, `--aoi-margin-px`):

* A point is in an AOI if it lies inside the polygon or on its outline; `margin_px` (default 0)
  enlarges every AOI by that distance, for fixations and gaze samples alike.
* Fixations: `fixation_rule = "position"` (default): the mapped fixation position (`fixation x/y [px]`)
  is in the AOI; `"samples"`: at least `min_sample_fraction` (0.5) of the fixation's mapped gaze samples
  are in the AOI (fixations without gaze samples: position). Only fixations with `mapping status ==
  "mapped"` are assigned; all others are unknown (`in aoi` empty) - as in the heatmaps.
* **Overlapping AOIs: a fixation or sample counts for every AOI it is in** (no hidden priority), so
  shares of overlapping AOIs can add up to more than 1.

**Metrics** (`aoi_metrics.csv`, one row per recording x AOI, long format; column reference below):

* Everything counts **observed** data only: mapped gaze samples and mapped fixations in the analysis
  window. Unmapped time is unknown time, not "not looking". `exposure [ms]` (mapped gaze samples x
  sample interval) says how much was observed; `dwell share of exposure` = dwell / exposure is the
  measure that is comparable between recordings with different localization coverage.
* Time to first fixation is measured from `window start [ns]` (export window / events / first data of
  the recording). AOIs never fixated have `ttff censored = TRUE` and an empty time: in survival models
  use `window duration [ms]` as the censoring time (R code below).
* Fixations overlapping the window are counted with their full duration (as in `fixations_mapped.csv`).
* Visits are runs of consecutive fixations in the AOI. A fixation that is not mapped ends a visit
  (it is not known where it was), so visits/revisits can be over-counted when localization drops
  out; check `exposure [ms]`.
* Not computed: AOI transition matrix, visit durations (open a request if needed).

**Reading AOI metrics in R** (one export folder per recording; checked by `tests/test_aoi.py`):

```r
library(readr); library(dplyr); library(survival); library(lme4)
files <- Sys.glob("exports/*/aoi_metrics.csv")   # one export folder per recording
m <- bind_rows(lapply(files, read_csv, show_col_types = FALSE,
                      col_types = cols(`window start [ns]` = col_character(), .default = col_guess())))
m <- m |> mutate(
  recording = `recording id`,
  # time to first fixation; never fixated = censored at the end of the window
  ttff_s = coalesce(`time to first fixation [ms]`, `window duration [ms]`) / 1000,
  fixated = !`ttff censored`,
  dwell_share = `dwell share of exposure`)        # dwell / time with mapped gaze
# Which AOIs are looked at sooner? Cox model, recordings as clusters
print(coxph(Surv(ttff_s, fixated) ~ aoi + cluster(recording), data = m))
# Share of the observed time on each AOI: mixed model with a random intercept per recording
print(summary(lmer(dwell_share ~ aoi + (1 | recording), data = m)))
```

Add participant/condition columns (e.g. by joining a `participants.csv` on `recording id`) and put
them into the models (`~ aoi * condition`). With few recordings the mixed model may report a
singular fit; that is a property of the data, not an error.

## `reference_check.html` (`neon-rim check-references FOLDER`)

One self-contained page for a folder of reference images, written before any recording is analysed
(`src/neon_rim/checker.py`; method and thresholds in `docs/testing.md` 1h). Nothing is written next
to the images. Overview table, one row per image:

| column | meaning |
|---|---|
| traffic light | `good` / `risky` / `unlikely` (rules in the page's note and in `docs/plugin_help.md`, *Image check*) |
| smallest size found [% of frame width] | smallest simulated size (long side of the image as % of the 1600-px scene-frame width, frontal view; sizes 50, 30, 20, 12, 8, 5) at which the image was found, all larger sizes found too; `-` = not found even at 50 % |
| max. angle found [deg] | largest simulated viewing angle (30, 45, 60, 70 deg from frontal, horizontal, at 30 % size) up to which every angle was found; `-` = not found frontally at 30 % |
| features | SIFT features of the image (the mapper's own reference model, max. 6000) |
| plain area [%] | share of a 12-cell (long side) grid with fewer than 3 features (red in the texture map) |
| sharpness | variance of the Laplacian on 16-px blocks with texture (grey SD > 6), image at the mapper's working size (long side max. 1280 px); below 100 = blurred |
| repeated detail [%] | share of details whose correct match is lost to the ratio test (0.8) because another place >= 2 % of the image away looks almost the same; measured on a copy of the image at 60 % size, rotated 8 deg, with noise |
| empty border [%] | share of the image area covered by uniform rows/columns at the edges (grey SD < 3) or by transparency (alpha < 128), whichever is larger |
| size [px] | width x height of the image |

Below the table one card per image: verdict, advice, the image and its texture map (green dots =
features, red = too plain to detect). "Found" in the simulation means localized by the mapper's own
localizer with every corner within 5 % of the apparent size of the true position.

## Screening (`neon-rim screen RECORDING FOLDER -o OUT`)

Which of many images (a folder) appear in a recording, when, and roughly how much gaze fell on them
(`src/neon_rim/batch.py`). Every `--step`-th scene frame of the window (default 3) is a *grid frame*,
analysed at `--scene-scale` (default 0.5). Two modes:

* **fast** (default since v0.5, development plan item 3; measured in `docs/testing.md` 1k):
  *coarse-to-fine*: every `--coarse-step`-th frame (default 12) is compared with every image; then,
  for each image found or *nearly found* (at least `--near-hit` consistent matches, default 8:
  fewer than 1 % of the image x frame pairs without the image reach it) in a frame, the grid frames
  less than `--coarse-step` frames away are compared with that image, repeatedly, until there are
  no new (near) detections. Features are matched by one matrix product: the matches of the
  brute force of the exhaustive mode up to floating-point rounding, ~10x faster.
  **Guarantee:** an image in view for at least `--coarse-step` consecutive frames (12 frames =
  0.4 s at 30 fps, 0.52 s at 23 fps) always has a coarse frame in that time; it is then analysed
  on every grid frame around it if that coarse frame finds or nearly finds it. Shorter visibility,
  and a single isolated detection whose neighbouring coarse frames see too little of the image, can
  be missed. `--skip-unworn` (opt-in) additionally skips grid frames whose gaze samples all have
  *worn* < 0.5.
* **exhaustive** (`--exhaustive`, the behaviour up to v0.4): every grid frame is compared with every
  image, brute-force matching. The CSV files are identical to those of v0.4 (`tests/test_batch.py`).

A grid frame that was not compared with an image is **not analysed** for that image - never counted
as "not found". Gaze is mapped through the nearest grid frame within half a grid interval + 20 ms
(85 ms at every 3rd frame of a 23 fps video); if that frame was not analysed, or the image was not
found in it, the sample is not mapped.

| file | content |
|---|---|
| `report.html` | table of facts (recording, duration, images found, frames analysed, method incl. the mode, screening time), overview table, one card per found image (timeline, best-matching frame, gaze heatmap, `neon-rim map` command), list of images not found, settings with a FAQ of terminal commands (with this run's paths); every section can be collapsed |
| `screening_summary.csv` | one row per image (columns below) |
| `screening_found_frames.csv` | one row per image x grid frame in which it was found: `reference`, `scene frame index`, `timestamp [ns]`, `inliers` |
| `screening_gaze.csv` | one row per image x gaze sample mapped through a frame in which the image was found: `reference`, `timestamp [ns]`, `gaze position in reference image x/y [px]`, `gaze detected in reference image` (inside the image area) |
| `screening_meta.json` | settings, mode, counts and times (keys below) |

`screening_summary.csv`, both modes:

| column | meaning |
|---|---|
| `reference`, `file`, `note` | image name (file name without extension), file, why it could not be used (empty if it could) |
| `frames analysed` | grid frames compared with this image (exhaustive: all grid frames) |
| `frames found` | grid frames in which the image was found (localized) |
| `first seen [mm:ss]`, `last seen [mm:ss]` | first found frame, and last found frame + one grid interval (time from the first scene frame) |
| `visible time approx [s]` | found frames less than 1 s apart form one interval, extended by one grid interval at its end; sum of the intervals |
| `gaze samples on image`, `gaze dwell approx [s]` | mapped gaze samples inside the image area, and their number x the median gaze sample interval |
| `fixations on image`, `fixation time on image [s]` | fixations with >= 50 % of their mapped samples inside the image, and their total duration |
| `max inliers` | most consistent matches in any analysed frame (25 needed to be found) |
| `median inliers when found`, `reference features` | median consistent matches over the found frames; SIFT features of the image |

Exhaustive mode only (the column set of v0.4):

| column | meaning |
|---|---|
| `found [% of analysed frames]` | `frames found` / `frames analysed` x 100 (every grid frame is analysed) |

Fast mode only - with coarse-to-fine the analysed frames cluster around detections, so a share of
the analysed frames would not estimate how long an image was in view; the denominators are explicit:

| column | meaning |
|---|---|
| `grid frames` | every `--step`-th frame of the window (= `frames analysed` of the exhaustive mode) |
| `frames not analysed` | grid frames never compared with this image (coarse-to-fine: far from any (near) detection of it) - not checked, **not** "not found" |
| `frames skipped (not worn)` | only with `--skip-unworn`: grid frames skipped because the headset was not worn (all their gaze samples have worn < 0.5); the same for every image |
| `found [% of grid frames]` | `frames found` / `grid frames` x 100: the share of the window in which the image was found; frames not analysed are in the denominator, so this is the exhaustive value or less |

`grid frames` = `frames analysed` + `frames not analysed` (+ `frames skipped (not worn)`).

`screening_meta.json` keys: `mode` (`exhaustive` / `fast`), `step`, `scene_scale`, `coarse_step`
(null = off), `near_hit_inliers`, `matching` (`bf` = OpenCV brute force, `blas` = matrix product: the same
matches up to floating-point rounding), `skip_unworn`, `frames_in_window`, `grid_frames`, `frames_analysed`
(grid frames compared with at least one image), `frames_skipped_not_worn`, `comparisons` (image x
grid frame pairs compared), `rounds` (per pass: grid frames, comparisons, seconds), `frame_interval_ms`
(median), `gaze_sync`, `screening_seconds` (matching, incl. decoding), `total_seconds`, plus
recording, references, version and warnings.

## Study (`neon-rim batch`)

```bash
neon-rim batch STUDY_FOLDER REFERENCES -o OUT --participants participants.csv [--level 1-5] [--workers N]
               [--start-event NAME --end-event NAME] [--pooling participant|observation]
               [--min-worn PCT] [--min-localization PCT] [--min-mapping PCT] [--require-calibration]
```

* **Recordings:** every folder below `STUDY_FOLDER` (any depth) that contains `gaze.csv`,
  `world_timestamps.csv`, `info.json` or an `.mp4` file; native and Pupil Cloud folders can be mixed.
  Hidden folders and the output folder are not searched. A folder that looks like a recording but cannot
  be read is reported as `failed`, not skipped.
* **References:** one image or a folder of images; each image's AOI file (`<name>.aois.json`) is used
  automatically. Outputs are named after the file name without extension.
* **participants.csv** (optional): a column `recording id` (as in the recording's `info.json` and in every
  output; unique) and any other columns - `participant` and `condition` are used for the pooled heatmaps,
  all columns are copied into the combined tables as written. Without a `participant` column (or an empty
  value) every recording counts as its own participant. Rows without a recording are reported as
  `missing`; recordings without a row are processed and listed as a warning.
* **Analysis window:** `--start-event` / `--end-event` are looked up in each recording (a recording without
  the event fails with that reason). Without them the whole recording is analysed.
* **Processing:** one recording at a time; each scene frame is decoded and its SIFT features detected once
  for all reference images; then every reference is mapped exactly as by `neon-rim map` (same settings:
  `--level` as the plugin's speed/accuracy slider, `--config`, `--workers`).
* **Resuming:** a recording is finished when `OUT/recordings/<folder>/done.json` exists. Running the same
  command again skips finished recordings; an interrupted recording continues from its localization
  cache (saved every 20 s and on interruption). Changing the settings, a reference image or an AOI file
  processes the recordings again (localizations are reused when the localizer settings are the same).
  participants.csv, the exclusion rules and `--pooling` only affect the study files, which are rebuilt at
  the end of every run - change them and run again without processing anything.
* **Exit code:** 0 if every recording was processed, 1 if any failed (the others are complete),
  2 for invalid input (e.g. an unreadable reference image or AOI file), 130 if interrupted.

| file in `OUT` | content |
|---|---|
| `report.html` | study report: counts, warnings, data-quality table (links to each recording's own `report.html`), pooled heatmaps, AOI summary per condition |
| `data_quality.csv` | one row per recording x reference (one row per failed / missing recording): worn %, localization and mapping coverage, calibration status, exclusion flags |
| `gaze_mapped.csv`, `fixations_mapped.csv`, `aoi_metrics.csv` | the recordings' files one below the other, with the columns `reference`, `recording folder`, the participants.csv columns and `excluded` in front; all other values copied unchanged |
| `heatmaps/<reference>/heatmap_<weighting>_all.png` | pooled heatmap of all included recordings (`<weighting>`: `heatmap.weighting` of the settings, default `fixation_duration`) |
| `heatmaps/<reference>/heatmap_<weighting>_condition_<name>.png` | the same per condition (participants.csv column `condition`) |
| `heatmaps/<reference>/heatmap_<weighting>_<group>_density.npy` | the pooled density (float32); unit in `study_summary.json` (`heatmaps.<reference>.<group>.unit`) |
| `study_summary.json` | settings, counts, per-recording status, pooled-heatmap information (participants, recordings, unit, sigma), warnings |
| `data_dictionary.csv` | all columns, including the study files |
| `recordings/<folder>/<reference>/` | all outputs of `neon-rim map` for this recording and reference |
| `recordings/<folder>/log.txt`, `done.json` | processing log (appended on every attempt; errors with traceback) and the "finished" marker |

**Exclusion rules** (all off by default) flag rows of `data_quality.csv` (`excluded`, `exclusion reasons`): a
value below the minimum, a value that is unknown (e.g. no worn data), or - with `--require-calibration` -
a recording without its own camera calibration. Flagged rows are **left out of the pooled heatmaps and the
report's AOI summary**, and **kept in the combined CSV files** with `excluded = TRUE`: the analysis decides.
Failed and missing recordings are always `excluded = TRUE`. The rules apply per recording x reference
(the same recording can be fine for one image and poor for another).

**Pooled heatmaps** use the included rows of one reference image, recomputed from each recording's
`fixations_mapped.csv` (or `gaze_mapped.csv`) exactly as its own heatmap (same points, weights, sigma):

* `--pooling participant` (default): equal weight per participant. Each participant's recordings are summed
  and divided by that participant's total weight (e.g. total fixation duration on the image), so every
  participant's map integrates to 1; the pooled map is the mean of these maps. Unit: share of a
  participant's total per reference px^2 (the figure's colour bar: per 100 x 100 px). Participants without
  any data on the image cannot be normalised and are left out (listed in `study_summary.json`,
  `heatmaps.<reference>.<group>.without data`).
* `--pooling observation`: the sum of all recordings' maps - every fixation (or sample) counts once, so
  participants with more data weigh more. Unit as a single recording's map (e.g. ms per reference px^2).

Both are checked numerically against independent computations in `tests/test_study.py`.

### `data_quality.csv`

| column | type | unit | description |
|---|---|---|---|
| `recording folder` | string |  | recording folder, relative to the study folder (empty for `missing`) |
| `recording id` | string |  | from the recording (for `failed`: from its `info.json`, if readable) |
| *(columns of participants.csv)* | string as written |  | joined by `recording id` |
| `format` | string |  | `native` / `cloud` |
| `reference` | string |  | reference image; one row per recording x reference (empty for `failed` and `missing`) |
| `status` | string |  | `ok`; `failed` (could not be processed: reason in `error` and the recording's `log.txt`); `missing` (in participants.csv, not found in the study folder) |
| `error` | string |  | reason for `failed` / `missing` |
| `calibration status` | string |  | `present` / `missing_used_typical` / `missing_not_corrected` (as in `summary.json`) |
| `gaze samples in window` | integer |  | denominator of `mapping coverage [%]` and `worn [%]` |
| `worn [%]` | double | % | gaze samples in the window with worn >= 0.5 / samples with worn data; empty if the recording has none |
| `frames analysed` | integer |  | denominator of `localization coverage [%]` |
| `localization coverage [%]` | double | % | 100 x `summary.json` `localization.localization_coverage` |
| `mapping coverage [%]` | double | % | 100 x `summary.json` `gaze.mapping_coverage` |
| `excluded` | logical |  | TRUE if any exclusion rule applies, or `status` is not `ok` |
| `exclusion reasons` | string |  | the rules that apply, e.g. `mapping coverage 31.0 % < 50 %`; a rule whose value is unknown applies (`worn unknown`); empty if none |

### Combined `gaze_mapped.csv`, `fixations_mapped.csv`, `aoi_metrics.csv`

| column | type | unit | description |
|---|---|---|---|
| `reference` | string |  | reference image (file name without extension); coordinates are pixels of this image |
| `recording folder` | string |  | recording folder, relative to the study folder |
| *(columns of participants.csv)* | string as written |  | every column except `recording id` (e.g. `participant`, `condition`, covariates); empty if the recording has no row |
| `excluded` | logical |  | TRUE if `data_quality.csv` flags this recording x reference; the rows are kept - filter in the analysis |
| *(all other columns)* |  |  | unchanged from the recording's own file (tables below); a column that only some recordings have (e.g. `section id` of Pupil Cloud recordings) is empty for the others |

```r
library(readr); library(dplyr)
a <- read_csv("OUT/aoi_metrics.csv") |> filter(!excluded, reference == "poster")
a |> group_by(aoi, condition) |> summarise(fixated = mean(`aoi hit`), dwell = mean(`dwell share of exposure`))
```

## Conventions

* Coordinates: reference image pixels at the image's **original resolution**, origin top-left,
  x to the right, y downwards, integer values at pixel centres (OpenCV convention). The image
  area is `-0.5 <= x <= width - 0.5`, `-0.5 <= y <= height - 0.5`. `[normalized]` = `(x + 0.5) / width`.
* Timestamps: integer nanoseconds since the Unix epoch (UTC), copied unchanged. **These exceed the
  precision of double-precision numbers** (2^53 ~ 9.0e15); do not read them as `double` (see R below).
* Missing values are empty cells; logicals are `TRUE`/`FALSE`; decimal point `.`; UTF-8; `\n` line ends.
* Column names follow the style of Pupil Cloud's exports so that existing analysis code can be
  adapted. Two deliberate differences from Pupil Cloud's Reference Image Mapper export:
  1. `gaze_mapped.csv` contains **all** samples, also those in frames where the reference was not
     localized (Pupil Cloud's `gaze.csv` contains only samples from localized spans). Filter on
     `mapping status == "mapped"` to obtain the localized subset.
  2. Fixations are evaluated on their mapped gaze samples with explicit counts, and a `mapping status`.

## Which rows to analyse

* Dwell / hit analyses: `mapping status == "mapped"`, then `gaze detected in reference image`.
  Samples with any other status are **unknown**, not "not looking at the reference".
* Optionally exclude `possibly occluded == TRUE` (gaze probably on something in front of the reference).
* Exports with tracking: optionally exclude `mapped via tracked frame == TRUE` (gaze mapped through a tracked frame;
  section "Filling gaps by tracking").
* Exports with corrections: fixations with `mapping method == "manual"` were placed by a reviewer (a human measurement);
  report how many, or use `automatic mapping status` for the automatic result (section "Review and corrections").
* Fixations: `mapping status == "mapped"` (default threshold: at least half of the fixation's gaze
  samples mapped). `partially_mapped` fixations carry coordinates but are excluded from the figures.
* Report coverage with denominators from `summary.json` (`localization.localization_coverage`,
  `gaze.mapping_coverage`).

## Reading in R

```r
library(readr); library(dplyr)
g <- read_csv("gaze_mapped.csv",
              col_types = cols(`timestamp [ns]` = col_character(),          # keep ns exact
                               `scene frame timestamp [ns]` = col_character(),
                               .default = col_guess()))
g <- g |> mutate(t_s = (bit64::as.integer64(`timestamp [ns]`) -
                        bit64::as.integer64(`timestamp [ns]`[1])) / 1e9)   # seconds from start
mapped <- filter(g, `mapping status` == "mapped")
mean(mapped$`gaze detected in reference image`)                            # proportion on the image
# data.table::fread() reads the timestamps as integer64 automatically (package bit64).
```

## Column reference

### `gaze_mapped.csv`

| column | type | unit | description |
|---|---|---|---|
| `source row` | integer |  | 0-based row of the sample in the input gaze data (gaze.csv / native gaze stream) |
| `section id` | string |  | copied from gaze.csv (Cloud format only) |
| `recording id` | string |  | recording identifier |
| `timestamp [ns]` | integer (int64) | ns, UTC epoch | original gaze timestamp, unchanged |
| `mapping status` | string |  | mapped / not_localized / bracket_not_localized / no_scene_frame / invalid_gaze / off_plane / outside_window. mapped: reference localized in the assigned frame and gaze transformed; not_localized: the assigned frame failed localization (reason in 'frame localization status'); bracket_not_localized: sync 'interpolate' and one of the two frames around the sample was not localized; no_scene_frame: no frame within the maximum time offset; invalid_gaze: missing gaze or outside the calibrated range of the lens model; off_plane: gaze ray does not meet the reference plane in front of the camera; outside_window: sample outside the analysed time window; *with corrections only*: also rejected_in_review: the sample belongs to a fixation placed by hand and had been mapped automatically (its automatic position is in an export without corrections) |
| `gaze detected in reference image` | logical (NA if not mapped) |  | TRUE if the mapped point lies inside the reference image; FALSE if mapped but outside; empty if not mapped |
| `gaze position in reference image x [px]` | double | reference px | x in reference image pixels (origin top-left, integer values at pixel centres); empty if not mapped; may lie outside 0..width-1 |
| `gaze position in reference image y [px]` | double | reference px | as x |
| `gaze position in reference image x [normalized]` | double | 0-1 | (x + 0.5) / image width; 0..1 inside the image |
| `gaze position in reference image y [normalized]` | double | 0-1 | (y + 0.5) / image height |
| `local image similarity` | double | ZNCC, -1..1 | similarity between the scene frame and the reference in the grid cell under the mapped point; low values indicate that something covers the reference there (occlusion) or local mis-registration; empty if undefined (cell not visible or reference cell without texture) |
| `possibly occluded` | logical (NA if undefined) |  | TRUE if 'local image similarity' is below the configured threshold (heuristic, not validated on real data) |
| `scene frame index` | integer |  | 0-based index of the scene frame used for mapping |
| `scene frame timestamp [ns]` | integer (int64) | ns, UTC epoch | timestamp of that scene frame |
| `frame time offset [ms]` | double | ms | gaze timestamp minus scene frame timestamp |
| `frame sync` | string |  | how the mapped position was obtained: interpolated (blend of the mappings through the two bracketing frames, by time), nearest / backward (single frame), nearest_fallback (only with interpolation_fallback=True: a bracketing frame was not localized, the nearest localized frame was used); empty if not mapped |
| `frame localization status` | string |  | localization result of the assigned frame: localized or the rejection reason (too_few_keypoints, too_few_matches, no_homography, too_few_inliers, low_inlier_ratio, high_reprojection_error, implausible_geometry, low_inlier_coverage, photometric_mismatch, not_processed); *with tracking* also tracked or a tracking rejection reason (tracking_gap_too_long, tracking_too_few_points, tracking_forward_backward_error, tracking_sides_disagree, tracking_implausible_geometry, tracking_photometric_mismatch: the frame lies in a gap between localized frames that was not tracked; its own result is 'detection status' in frame_localizations.csv); *with corrections only*: also rejected_in_review (a reviewer rejected the frame's detection) |
| `mapped via tracked frame` | logical (NA if not mapped) |  | *with tracking only*: TRUE if a frame used for the mapping (sync 'interpolate': either of the two frames) has status 'tracked'; FALSE if mapped through localized frames only; empty if not mapped. The rows with FALSE are mapped exactly as without tracking |
| `fixation id` | integer |  | copied from the input; empty if the sample is not part of a fixation |
| `blink id` | integer |  | copied from the input (Cloud format) |
| `worn` | double | 0/1 | copied from the input |
| `gaze x [px]` | double | scene px | original gaze in scene camera pixels (distorted image), unchanged |
| `gaze y [px]` | double | scene px | as x |
| `corrected` | logical |  | *with corrections only*: TRUE if a correction changed this row (mapping status or position) compared with the automatic result: the sample was mapped through a frame rejected in review, or belongs to a fixation placed by hand |

### `fixations_mapped.csv`

| column | type | unit | description |
|---|---|---|---|
| `section id` | string |  | copied from fixations.csv (Cloud format only) |
| `recording id` | string |  | recording identifier |
| `fixation id` | integer |  | original fixation id, unchanged |
| `start timestamp [ns]` | integer (int64) | ns, UTC epoch | unchanged |
| `end timestamp [ns]` | integer (int64) | ns, UTC epoch | unchanged |
| `duration [ms]` | double | ms | unchanged (from the fixation detector, not recomputed) |
| `mapping status` | string |  | mapped: at least 'min_fixation_mapped_fraction' (default 0.5) of the fixation's gaze samples were mapped; partially_mapped: some but fewer; otherwise the most frequent gaze status of its samples |
| `mapping method` | string |  | gaze_samples: position = mean of the individually mapped gaze samples; centroid: no gaze samples available, the scene-space centroid was mapped through the frame nearest to the fixation midpoint; *with corrections only*: manual: position placed by a reviewer (corrections.csv): median = that position, dispersion and sample fractions empty, its gaze samples are not mapped |
| `fixation detected in reference image` | logical (NA if not mapped) |  | mean position inside the reference image |
| `fixation x [px]` | double | reference px | mean of the mapped gaze samples (Pupil Cloud convention) |
| `fixation y [px]` | double | reference px | as x |
| `fixation x [normalized]` | double | 0-1 | (x + 0.5) / image width |
| `fixation y [normalized]` | double | 0-1 | (y + 0.5) / image height |
| `fixation median x [px]` | double | reference px | median of the mapped gaze samples (robust alternative) |
| `fixation median y [px]` | double | reference px | as x |
| `dispersion x [px]` | double | reference px | SD of the mapped gaze samples |
| `dispersion y [px]` | double | reference px | as x |
| `gaze samples` | integer |  | gaze samples belonging to the fixation |
| `mapped gaze samples` | integer |  | of these, samples with status 'mapped' |
| `tracked gaze samples` | integer |  | *with tracking only*: of these, samples mapped via a tracked frame ('mapped via tracked frame'); mapping method centroid: 1 if the centroid was mapped via a tracked frame. 0 = the fixation does not depend on tracking |
| `mapped sample fraction` | double | 0-1 | mapped gaze samples / gaze samples |
| `samples in reference image fraction` | double | 0-1 | fraction of mapped samples inside the image |
| `mean local image similarity` | double | ZNCC | mean 'local image similarity' of the mapped samples |
| `corrected` | logical |  | *with corrections only*: TRUE if the fixation was placed by hand or changed by a frame rejection (status, method, position or mapped gaze samples differ from the automatic result) |
| `automatic mapping status` | string |  | *with corrections only*: 'mapping status' of the automatic result (without corrections) |
| `automatic fixation x [px]` | double | reference px | *with corrections only*: 'fixation x [px]' of the automatic result; empty if it had none |
| `automatic fixation y [px]` | double | reference px | as x |

### `frame_localizations.csv`

| column | type | unit | description |
|---|---|---|---|
| `recording id` | string |  | recording identifier |
| `scene frame index` | integer |  | 0-based frame index |
| `timestamp [ns]` | integer (int64) | ns, UTC epoch | scene frame timestamp |
| `localization status` | string |  | localized, a rejection reason, or not_processed (outside the window); *with tracking* also tracked or a tracking rejection reason (tracking_gap_too_long, tracking_too_few_points, tracking_forward_backward_error, tracking_sides_disagree, tracking_implausible_geometry, tracking_photometric_mismatch); *with corrections only*: also rejected_in_review |
| `detection status` | string |  | *with tracking only*: result of the frame's own localization: localized, a localization rejection reason or not_processed (= 'localization status' without tracking) |
| `reference image localized` | logical |  | TRUE if status is localized (FALSE for tracked frames) |
| `review` | string |  | *with corrections only*: accepted / rejected by a reviewer (corrections.csv); empty if not reviewed |
| `keypoints` | integer |  | SIFT keypoints detected in the frame |
| `matches` | integer |  | descriptor matches passing ratio test and mutual check |
| `inliers` | integer |  | matches consistent with the homography |
| `inlier ratio` | double | 0-1 | inliers / matches |
| `reprojection rmse [px]` | double | undistorted scene px | RMS transfer error of the inliers |
| `inlier coverage` | double | 0-1 | area of the inliers' convex hull / reference image area |
| `visible fraction` | double | 0-1 | fraction of the reference image area projected inside the scene frame |
| `photometric score` | double | ZNCC | upper-quartile local similarity between rectified frame and reference |
| `photometric cells` | integer |  | grid cells used for the photometric score |
| `tracked from frame` | integer |  | *with tracking only*: frames where tracking was tried: the localized frame whose points were tracked into this frame (the nearer side of the gap); empty otherwise and for tracking_gap_too_long |
| `tracking points` | integer |  | *with tracking only*: points tracked into this frame from that frame and consistent with its homography (tracking.min_points, 25, needed in every frame of the gap, from both sides) |
| `tracking forward-backward error [px]` | double | recorded scene px | *with tracking only*: median distance by which the points tracked into this frame miss their position in the previous frame when tracked back; points above tracking.max_fb_error_px (1 px) are dropped |
| `tracking side disagreement [px]` | double | reference px | *with tracking only*: largest difference, at the reference positions of the tracked points, between the homographies tracked from the two sides of the gap in this frame, and of each side at the localized frame on the other side (a scene point mapped to the reference by both; at most tracking.max_disagreement_px, 2 px, for tracked frames); empty if the gap could not be tracked across |
| `tracking photometric score` | double | ZNCC | *with tracking only*: as 'photometric score', for the tracked homography (at least tracking.min_photometric_score, 0.35, for tracked frames); empty if the gap could not be tracked across |
| `h11 .. h33` | double |  | homography undistorted scene px -> reference px (row-major); empty if not localized (*with tracking*: unless localized or tracked); *with corrections only*: frames rejected_in_review keep the rejected automatic homography (not used for mapping) |

### `aoi_metrics.csv`

| column | type | unit | description |
|---|---|---|---|
| `recording id` | string |  | recording identifier |
| `aoi` | string |  | AOI name (unique per AOI file) |
| `window start [ns]` | integer (int64) | ns, UTC epoch | start of the analysis window, clipped to the data (whole recording: first gaze sample or scene frame, whichever is earlier) |
| `window duration [ms]` | double | ms | length of the analysis window, clipped to the data; censoring time for 'time to first fixation' |
| `exposure [ms]` | double | ms | mapped gaze samples in the window x gaze sample interval: time during which the reference was localized and the gaze could be mapped (on or off the image); everything else is unknown. Same value in every row of a recording |
| `aoi hit` | logical (NA without fixation data) |  | TRUE if at least one fixation was in the AOI |
| `time to first fixation [ms]` | double | ms | start of the first fixation in the AOI minus 'window start [ns]' (0 if that fixation was already in progress at the window start); empty if the AOI was never fixated (then 'ttff censored' is TRUE) |
| `ttff censored` | logical (NA without fixation data) |  | TRUE if no fixation was in the AOI: time to first fixation is right-censored at 'window duration [ms]' |
| `first fixation duration [ms]` | double | ms | duration of that first fixation; empty if none |
| `fixations` | integer |  | fixations in the AOI |
| `total fixation duration [ms]` | double | ms | sum of their durations (unchanged from the fixation detector) |
| `visits` | integer |  | runs of consecutive fixations (in time order) in the AOI; any other fixation - in no or another AOI, off the image, or not mapped (unknown) - ends a visit |
| `revisits` | integer |  | visits - 1 (0 if fewer than 2 visits) |
| `gaze samples` | integer |  | mapped gaze samples in the AOI (all samples, also during saccades) |
| `gaze dwell [ms]` | double | ms | gaze samples x gaze sample interval (median interval, as the gaze heatmap) |
| `dwell share of reference` | double | 0-1 | gaze samples / mapped gaze samples inside the reference image; overlapping AOIs can sum to more than 1 |
| `dwell share of exposure` | double | 0-1 | gaze samples / mapped gaze samples = gaze dwell / exposure |
| `corrected fixations` | integer |  | *with corrections only*: of 'fixations', those with corrected = TRUE in fixations_mapped.csv |

### `aoi_fixations.csv`

| column | type | unit | description |
|---|---|---|---|
| `recording id` | string |  | recording identifier |
| `fixation id` | integer |  | as in fixations_mapped.csv |
| `start timestamp [ns]` | integer (int64) | ns, UTC epoch | unchanged |
| `duration [ms]` | double | ms | unchanged |
| `mapping status` | string |  | as in fixations_mapped.csv; only 'mapped' fixations are assigned |
| `aoi` | string |  | AOI name; one row per fixation and AOI |
| `in aoi` | logical (NA if not mapped) |  | assignment by the configured rule (aoi.fixation_rule): 'position' (default) = mapped fixation position inside the AOI; 'samples' = at least aoi.min_sample_fraction (0.5) of its mapped gaze samples inside (position if it has none); empty if the fixation is not 'mapped' (unknown) |
| `aoi sample fraction` | double | 0-1 | share of the fixation's mapped gaze samples inside the AOI; empty if it has none |
| `corrected` | logical |  | *with corrections only*: as in fixations_mapped.csv |
### `summary.json` (main keys)

| key | content |
|---|---|
| `software` | versions of neon-rim, Python, OpenCV, NumPy, pandas, pupil-labs-neon-recording, Neon Player |
| `config` | every setting used (see `neon-rim config`); `localizer_config_hash` identifies the localization settings; the section `tracking` only when tracking was on (an export without it is identical to one made before tracking existed) |
| `reference_image` | file, SHA-256, size, number of SIFT features |
| `recording` | path, format (`cloud`/`native`), id, counts, gaze stream used, loader warnings, size and SHA-256 of every input file (video: first 16 MiB) |
| `camera` | intrinsics and distortion used; `calibration_status` = `present`, `missing_used_typical` or `missing_not_corrected` |
| `analysis_window_ns` | analysed time window or `null` (whole recording) |
| `localization` | frames in window, localized, coverage, status counts, median inliers / reprojection error / photometric score, cache use; *with tracking* also `frames_tracked`, `coverage_with_tracking` ((localized + tracked) / analysed) and `tracking` (gaps, gaps longer than the maximum, frames tracked, frames per tracking rejection reason, seconds) |
| `gaze` | samples in window, status counts, mapped, coverage, inside counts, possibly occluded, frame-time offsets; *with tracking* also `mapped_via_tracked_frame` |
| `fixations` | counts by status, mapped inside, total duration of mapped fixations inside the image |
| `corrections` | only if the recording has a correction log: file, events, actions in effect / not applied, reviewers, frames rejected, fixations placed (count, moved, duration), gaze samples unmapped (section "Review and corrections") |
| `aois` | `null` without AOIs; else `source` (AOI file or "given"), `count`, `names`, `window_ns` (window start/end used for the AOI metrics), `image_sha256_matches` (`false`: the AOI file was saved for other pixels of a same-size image - check the AOIs); the assignment rules are in `config.aoi` |
| `outputs.report` | `report.html`: file name and size in bytes |
| `outputs.heatmaps` | per weighting: unit, sigma, palette (colours of the PNG only; the density files do not depend on it), number of points, total weight, density maximum |
| `definitions` | the definitions of the coverage figures |
