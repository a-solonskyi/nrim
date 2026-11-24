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

## `report.html`

Opens in any current browser without network (reference image and data embedded; no external
links). Heatmap layer (fixation duration / fixation count / gaze dwell; palette; opacity;
background), scanpath with hover information per fixation (id, start, duration, mapped gaze
samples, position), play-through of the fixations in time, a time-range filter (also from the
timeline by dragging, or `report.html#range=2,10` in seconds) that applies to the image, the heatmap
and the numbers, a coverage timeline, the numbers with their denominators, and links to the files.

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
| `mapping status` | string |  | mapped / not_localized / bracket_not_localized / no_scene_frame / invalid_gaze / off_plane / outside_window. mapped: reference localized in the assigned frame and gaze transformed; not_localized: the assigned frame failed localization (reason in 'frame localization status'); bracket_not_localized: sync 'interpolate' and one of the two frames around the sample was not localized; no_scene_frame: no frame within the maximum time offset; invalid_gaze: missing gaze or outside the calibrated range of the lens model; off_plane: gaze ray does not meet the reference plane in front of the camera; outside_window: sample outside the analysed time window |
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
| `frame localization status` | string |  | localization result of the assigned frame: localized or the rejection reason (too_few_keypoints, too_few_matches, no_homography, too_few_inliers, low_inlier_ratio, high_reprojection_error, implausible_geometry, low_inlier_coverage, photometric_mismatch, not_processed) |
| `fixation id` | integer |  | copied from the input; empty if the sample is not part of a fixation |
| `blink id` | integer |  | copied from the input (Cloud format) |
| `worn` | double | 0/1 | copied from the input |
| `gaze x [px]` | double | scene px | original gaze in scene camera pixels (distorted image), unchanged |
| `gaze y [px]` | double | scene px | as x |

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
| `mapping method` | string |  | gaze_samples: position = mean of the individually mapped gaze samples; centroid: no gaze samples available, the scene-space centroid was mapped through the frame nearest to the fixation midpoint |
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
| `mapped sample fraction` | double | 0-1 | mapped gaze samples / gaze samples |
| `samples in reference image fraction` | double | 0-1 | fraction of mapped samples inside the image |
| `mean local image similarity` | double | ZNCC | mean 'local image similarity' of the mapped samples |

### `frame_localizations.csv`

| column | type | unit | description |
|---|---|---|---|
| `recording id` | string |  | recording identifier |
| `scene frame index` | integer |  | 0-based frame index |
| `timestamp [ns]` | integer (int64) | ns, UTC epoch | scene frame timestamp |
| `localization status` | string |  | localized, a rejection reason, or not_processed (outside the window) |
| `reference image localized` | logical |  | TRUE if status is localized |
| `keypoints` | integer |  | SIFT keypoints detected in the frame |
| `matches` | integer |  | descriptor matches passing ratio test and mutual check |
| `inliers` | integer |  | matches consistent with the homography |
| `inlier ratio` | double | 0-1 | inliers / matches |
| `reprojection rmse [px]` | double | undistorted scene px | RMS transfer error of the inliers |
| `inlier coverage` | double | 0-1 | area of the inliers' convex hull / reference image area |
| `visible fraction` | double | 0-1 | fraction of the reference image area projected inside the scene frame |
| `photometric score` | double | ZNCC | upper-quartile local similarity between rectified frame and reference |
| `photometric cells` | integer |  | grid cells used for the photometric score |
| `h11 .. h33` | double |  | homography undistorted scene px -> reference px (row-major); empty if not localized |

### `summary.json` (main keys)

| key | content |
|---|---|
| `software` | versions of neon-rim, Python, OpenCV, NumPy, pandas, pupil-labs-neon-recording, Neon Player |
| `config` | every setting used (see `neon-rim config`); `localizer_config_hash` identifies the localization settings |
| `reference_image` | file, SHA-256, size, number of SIFT features |
| `recording` | path, format (`cloud`/`native`), id, counts, gaze stream used, loader warnings, size and SHA-256 of every input file (video: first 16 MiB) |
| `camera` | intrinsics and distortion used; `calibration_status` = `present`, `missing_used_typical` or `missing_not_corrected` |
| `analysis_window_ns` | analysed time window or `null` (whole recording) |
| `localization` | frames in window, localized, coverage, status counts, median inliers / reprojection error / photometric score, cache use |
| `gaze` | samples in window, status counts, mapped, coverage, inside counts, possibly occluded, frame-time offsets |
| `fixations` | counts by status, mapped inside, total duration of mapped fixations inside the image |
| `outputs.report` | `report.html`: file name and size in bytes |
| `outputs.heatmaps` | per weighting: unit, sigma, palette (colours of the PNG only; the density files do not depend on it), number of points, total weight, density maximum |
| `definitions` | the definitions of the coverage figures |
