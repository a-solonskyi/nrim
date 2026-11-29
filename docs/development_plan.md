# Development plan (v0.5 - v1.0)

Written 2026-11-24 after v0.4.0 (speed/accuracy sliders) was confirmed working by the user in
Neon Player 6.1.1. Each item lists goal, design, deliverables, acceptance criteria (how we know
it is done and correct), risks, size, and the recommended Claude Code setup.

Sizes: S = one working session, M = 2-4 sessions, L = 5+ sessions (rough, for planning only).

## How to use this plan with Claude Code

* Work on **one item per session**, in the order of section "Order and dependencies".
* Start the session in the project folder and say: *"Implement item N of docs/development_plan.md.
  Follow its acceptance criteria. Run the full test suite at the end and update docs/testing.md."*
* Every item must keep the project's rules: no fabricated mappings, recordings never modified,
  every new number in outputs documented in `docs/output_format.md`, tests for every behaviour.
* **One-time step 0 (local Mac, Sonnet 5.5, medium):** install Neon Player 6.1.1 *from source* into
  a separate environment so that the plugin tests (`tests/test_plugin.py`) also run on the Mac
  (they are skipped today). Without this, plugin changes can only be checked by hand.

### Model and setting recommendations (summary)

| item | model | effort | ultracode | why |
|---|---|---|---|---|
| 0 Neon Player test environment | Sonnet 5.5 | medium | off | routine setup |
| 4 UI improvements | Sonnet 5.5 | high | off | well-defined UI work; HTML export part may use Opus 5.5 |
| 7 Reference image checker | Sonnet 5.5 | high | off | straightforward, reuses existing code |
| 1 AOIs and AOI statistics | Opus 5.5 | high | off | metric definitions must be exactly right |
| 2 Batch processing | Opus 5.5 | high | off | many edge cases (missing data, resume, pooling) |
| 3 Faster screening | Fable 5.2 | xhigh | off | algorithm design plus careful benchmarking |
| 5 Review and correction | Opus 5.5 or Fable 5.2 | high | off | complex interaction + audit trail |
| 6 Filling gaps (tracking) | Fable 5.2 | xhigh | off | can silently create wrong data if done carelessly |

**Ultracode** (official docs: it makes Claude plan each substantive task as a workflow of many
parallel subagents; every request then uses more tokens and takes longer; on a subscription it
reaches usage limits sooner). Recommended **off** for all items: the items mostly edit the same few
files (plugin, pipeline), where parallel agents would conflict, and items 3 and 6 rely on timing
benchmarks that are invalid if several agents load the CPU at the same time. A single, careful
session at the effort level above is the better fit. Model/effort choices are a judgement, not
measured; if an item goes badly at the recommended level, raise the effort one step.

---

## 4. UI improvements (do first: small, visible, unblocks the rest)

**4a. Information buttons**
* Design: a small "?" button next to every setting that opens a short explanation (what it does,
  default, trade-off, measured numbers where we have them, e.g. the speed/accuracy table). Plus one
  **Help** button in the plugin header that opens a help window with all explanations and links
  to the docs. Implementation: custom label widgets via `qt_property_widgets` (`property_params(widget=...)`)
  or tooltips on the form labels; texts live in one Python dict so docs and UI stay identical.
* Settings to explain: Reference image, Analyse (ExportWindow / BetweenEvents / WholeRecording),
  Start/End event, Sync (Interpolate / Nearest / Backward), Speed vs accuracy (levels 1-5 with the
  measured table), CPU cores, Show outline, Export validation video, every button.
* Acceptance: every visible control has an explanation; texts reviewed by the user for clarity.
* **Done 2026-11-24** (`docs/testing.md` 1e); texts reviewed and approved by the user (2026-11-24).
  Texts: `src/neon_rim/help_texts.py` = `docs/plugin_help.md`. Deviation: the "?" for the four
  buttons sits under the button row, next to the status line (in the row it made the panel
  scroll sideways by 2 px); the buttons also keep their tooltips.

**4b. Heatmap colour palettes**
* Options: single-hue sequential ramps (blue - default, orange, green, purple, grey) and
  perceptually uniform multi-hue maps (viridis, magma, inferno, cividis). Rainbow/jet are
  deliberately *not* offered (not perceptually ordered; create false boundaries) - the "?" text says why.
* Also expose: smoothing (sigma, in px or % of image), opacity, background (grey/colour).
* Same options for the CLI (`--heatmap-palette`, `--heatmap-sigma-px`).
* Acceptance: every palette renders with a legend; colourblind-safe palettes marked; test that the
  density values are identical across palettes (only colours change).
* **Done 2026-11-24** (`docs/testing.md` 1f). All 9 palettes pass the colour-blind check (lightness
  monotonic under simulated protan-/deutan-/tritanopia), so all are marked safe in the legend.
  Deviations: plugin smoothing is in % of the image only (px via CLI `--heatmap-sigma-px` or the
  config file); plugin labels "Smoothing", "Opacity", "Background" (with a "Heatmap" prefix the
  panel scrolled sideways).

**4c. Interactive HTML export**
* One self-contained file (`report.html`, works offline, no internet links) per export with:
  reference image + heatmap layer (switch: fixation duration / count / gaze dwell; palette; opacity
  slider), scanpath layer with hover info per fixation (id, start, duration, mapped samples),
  play-through of fixations in time, time-range filter, coverage timeline, summary numbers with
  denominators, AOI layer and AOI table once item 1 exists, links to the CSV files.
* Pure HTML + inline JavaScript/SVG/canvas; data embedded as JSON; size target < 15 MB.
* Acceptance: opens in Safari/Chrome on the Mac without network; numbers equal those in the CSVs
  (automated check); screenshot test of the page.
* **Done 2026-11-25** (`docs/testing.md` 1g), AOI layer/table deferred to item 1 as planned.
  Opening in Safari was not automated (Safari's remote automation is off); to be checked by the user.

**4d. Layout fixes (from the 2026-11-24 screenshot)**
* Buttons: replace the large "title + button" blocks with one compact row of buttons
  (Locate | Stop | Reference view | Export) and a one-line status under it.
* Show *Start event / End event* only when *Analyse = BetweenEvents* (`visibility_source`).
* Labels: "CPU cores" (not "Cpu cores"); clearer option names in drop-downs (e.g. "Export window
  (trim marks)" instead of "ExportWindow").
* Status box on the video: auto-hide after ~15 s after a job ends (setting "Show status on video").
* Reference image file dialog filtered to images (`file_filter`).
* Acceptance: screenshot of the settings panel at 1x and Retina scaling; no truncated labels.
* **Done 2026-11-24** (`docs/testing.md` 1c). Deviation: the drop-down says "Export window"
  (not "Export window (trim marks)") because the longer text made the panel scroll sideways at
  its default width; the trim marks go into the "?" text of 4a.

Size: M (4c alone is M). Model: Sonnet 5.5, high (Opus 5.5 for 4c if Sonnet struggles).

---

## 7. Reference image checker

* **Goal:** before a long run, tell whether each reference image can be found, and why not.
* **Checks per image:** resolution; number and spatial spread of features (texture map showing
  areas too plain to detect); blur (Laplacian variance); repetitiveness (share of features whose
  best match inside the same image is almost as good as their second best - repeated products);
  transparent/empty borders; and a **simulated detectability test**: the synthetic renderer that
  already exists places the image at several distances and angles into Neon-like views and reports
  e.g. "detectable down to 15 % of frame width and 45 deg viewing angle".
* **Output:** traffic light (good / risky / unlikely) + concrete advice (photograph frontally,
  higher resolution, crop to the flat part, same lighting as in the store); HTML for a whole folder;
  warning in the plugin when a weak image is selected; `neon-rim check-references FOLDER`.
* **Validation with real data:** run on the 40 images of the p004 screening (9 found, 31 not) and
  report how well the traffic light predicts which were found (contingency table). This is a real
  check, not only synthetic.
* Acceptance: synthetic poster = good, low-texture and repetitive images = unlikely; agreement
  with the p004 outcome reported honestly (whatever it is).
* Size: S-M. Model: Sonnet 5.5, high.
* **Done 2026-11-25** (`docs/testing.md` 1h): `src/neon_rim/checker.py`, `neon-rim check-references`,
  plugin warning with "?" (*Image check*). Synthetic acceptance met. **p004: no predictive value** -
  all 40 images rated *good* (9 found, 31 not); the p004 images are uncropped photos of whole 3D
  displays, which the simulation treats as flat posters. Deviation: the plugin warning sits above
  the button row (full width), not directly under the image: in the label/value grid the wrapped
  advice was cut off.

---

## 1. AOIs and AOI statistics

* **Defining AOIs:** draw rectangles and polygons on the reference image in the plugin's
  *Reference view* window (click points, name, colour; edit/delete), or import a file. Saved next
  to the reference image as `<image name>.aois.json` so that plugin, CLI and batch use the same
  AOIs. Optional: create AOIs as a grid (e.g. 3 x 3) automatically.
* **Assignment rules (documented, configurable):** a fixation belongs to an AOI if its mapped
  position lies inside (default), or if >= 50 % of its mapped gaze samples lie inside; overlapping
  AOIs: report all (no hidden priority); optional margin in px for borderline fixations.
* **Metrics per recording x AOI** (long format for R): AOI hit (0/1); time to first fixation
  (from window start; with a *censored* flag when never fixated, for survival models); first
  fixation duration; number of fixations; total fixation duration; gaze-sample dwell; number of
  visits and revisits; share of dwell on the reference; **exposure time** (how long the reference
  was localized) and dwell relative to exposure - essential because unmapped time is unknown time.
  Optional: AOI transition matrix (from-to counts).
* **Outputs:** `aoi_metrics.csv`, `aoi_fixations.csv` (fixation-level assignment), AOI outlines on
  heatmap/scanpath/HTML, AOI table in the plugin.
* **Acceptance:** synthetic recordings with AOIs whose true metrics are known exactly from ground
  truth (TTFF, dwell, counts) - computed metrics match within one gaze sample interval; R snippet
  in the docs reading the file and fitting an example model.
* Size: M. Model: Opus 5.5, high.
* **Done 2026-11-26** (`docs/testing.md` 1i): `src/neon_rim/aoi.py`, AOI editor + statistics table in
  the *Reference view*, `aoi_metrics.csv` / `aoi_fixations.csv` / `aois.json`, AOI outlines on the PNG
  figures and in `report.html` (layer + table), CLI `--aois`, `--aoi-grid`, `--aoi-rule`, `--aoi-margin-px`.
  Acceptance met: on the synthetic recording all metrics of 8 AOIs equal the ground truth exactly
  (tolerance was one gaze sample interval); the R snippet (`docs/output_format.md`) is run by a test.
  Deviations: the optional transition matrix is not implemented; the plugin's AOI table shows the
  statistics of the last *Export* (not live); rule and margin are set via CLI/config file, not in the
  plugin panel; a fixation that is not mapped ends a visit (unknown is not "still inside"); AOI names
  in the PNG figures are ASCII only (OpenCV font; plugin, report and CSVs show any name).
  Editor changed after the user's test (pointer/V, move, delete key, readable rename, colour column,
  context menu, name labels); confirmed by the user on the Mac with the *AOIs* help text (2026-11-27).

---

## 2. Batch processing of a whole study

* **Inputs:** a study folder (many native or Pupil Cloud recordings), one or more reference images
  (+ their AOI files), optional `participants.csv` (recording id -> participant, condition, any
  covariates), optional events defining the analysis window per recording.
* **Processing:** one recording at a time, all references per recording in one pass (reuses the
  screening idea), resumable (finished recordings skipped; a crash never loses finished work),
  log per recording, speed/accuracy level and cores as in the plugin.
* **Outputs:** combined `gaze_mapped.csv`, `fixations_mapped.csv`, `aoi_metrics.csv` with
  participant/condition columns; **data-quality table** per recording (worn %, localization
  coverage, mapping coverage, calibration status) with configurable exclusion rules (reported, not
  silently applied); **pooled heatmaps** with an explicit weighting choice: equal weight per
  participant (average of per-participant normalised maps) or per observation (sum); per-condition
  heatmaps; one study report (HTML).
* **Where:** command line (`neon-rim batch STUDY_FOLDER REFERENCES -o OUT --participants participants.csv`)
  - Neon Player opens one recording at a time, so batch work does not fit inside the plugin.
* **Acceptance:** synthetic study of 6 recordings x 2 conditions with known effects; pooled maps
  verified numerically; interrupted run resumes; one missing/corrupt recording is reported, the
  rest completes.
* Size: M. Model: Opus 5.5, high. Depends on item 1 for AOI metrics (can start without it).
* **Done 2026-11-27** (`docs/testing.md` 1j): `src/neon_rim/study.py`, CLI `neon-rim batch` (`--participants`,
  `--level`, `--workers`, `--start-event/--end-event`, `--pooling participant|observation`, exclusion rules
  `--min-worn/--min-localization/--min-mapping/--require-calibration`); outputs and definitions in
  `docs/output_format.md`, section "Study". One decoding/SIFT pass per recording for all references
  (`pipeline.localize_frames` now takes several references), then `neon-rim map` per reference; `done.json`
  marks a finished recording. Acceptance met on a synthetic study of 6 recordings (3 participants x 2
  conditions, native and Cloud, nested folders): built-in condition effect recovered (AOI hit 100 % / 0 %,
  > 99 % of each condition map's mass in its half); pooled maps equal independent computations (both
  weightings); a run interrupted during localization resumes (finished recordings skipped, partial
  localization reused); a corrupt recording and a participants.csv row without recording are reported, the
  rest completes. Deviations: exclusion rules flag rows per recording x reference; flagged rows are left out
  of the pooled heatmaps and the report's AOI summary but kept in the CSVs (column `excluded`); only the
  configured heatmap weighting is pooled (default fixation duration; others via `--config`); `aoi_fixations.csv`
  is not combined (it stays in each recording's folder); the analysis window comes from event names that
  must exist in every recording (no per-recording times in participants.csv); the study report is static
  (pooled figures, quality table, AOI summary per condition), not interactive like a recording's `report.html`.

---

## 3. Faster screening

* **Measured baseline:** p004, 21.5 min, 40 references, every 3rd frame at 50 %: 3 h 13 min on the
  M3 Pro (1.14 s per analysed frame).
* **Candidate speed-ups (each benchmarked, kept only if it pays off):**
  1. *Coarse-to-fine in time:* screen every ~12th frame, then analyse densely only around frames
     where an image was found or nearly found (references are visible for seconds, not single frames).
  2. *Pre-selection:* a cheap global similarity per frame picks the few most likely references;
     detailed matching runs only for those.
  3. *Cheaper matching:* approximate nearest-neighbour search (FLANN) instead of brute force; fewer
     scene keypoints at screening resolution.
  4. *Skip frames without useful gaze* (headset not worn, blinks) - optional, changes what is reported.
  5. Screening inside the plugin (button "Screen folder of images") with the same HTML report.
* **Acceptance (real data, run on the Mac because the recording stays private):** compared with the
  existing p004 screening result as reference, >= 4x faster while keeping >= 95 % of the found
  frames and all 9 found images (or an explicit list of what was lost). Benchmarks run one at a time
  (timings are invalid when several jobs share the CPU).
* Size: M. Model: Fable 5.2, xhigh.
* **Done 2026-11-27** (`docs/testing.md` 1k) for `neon-rim screen`: the default is now fast, coarse-to-fine
  (candidate 1: every 12th frame, then every 3rd frame around frames where an image was found or nearly
  found, >= 8 inliers - the smallest value that fewer than 1 % of the not-found image x frame pairs reach)
  plus matching by one matrix product (candidate 3: the brute-force matches up to rounding, 10x faster
  alone); `--exhaustive` gives the v0.4 results (identical CSVs, tested); `--skip-unworn` is opt-in
  (candidate 4). Frames not compared with an image are reported as *not analysed* (new columns, mode in
  the report header and `screening_meta.json`). Acceptance on a slice of p004 (frames 5970-10650, all 40
  images; 5 of the 9 found images, 34 found pairs): **30x faster** (1,479 s -> 50 / 49 s), 33 of 34 pairs
  kept (lost: ...764 at frame 6111, an isolated detection), all 5 images, no new detections, homographies
  identical, per-image gaze samples and fixations identical. The whole p004 in the new mode: 5.5 min
  instead of 3 h 13 min, all 9 images, 59 of 60 pairs. Deviations: the full-length acceptance run was
  replaced by the slice (agreed); **pre-selection (candidate 2) measured and not kept** (alone 4.3x with
  one pair lost, but on top of coarse-to-fine 5 of 34 pairs lost); **skip-unworn kept opt-in below the
  1.2x rule** (1.00x on the slice, where the headset was worn throughout; 1.07x on cat_study); FLANN
  replaced by the exact matrix product (FLANN lost a borderline frame); acceptance 7 compared with v0.4.0
  on the same synthetic data, because the documented 8.9 / 28 px are not reproduced by v0.4.0 here
  (13.5 / 39.9 px; the new mode is identical to v0.4.0). The user accepted dropping pre-selection, keeping
  skip-unworn opt-in and this reading of acceptance 7 (2026-11-27). After viewing the p004 report the user asked
  for a table of facts at the top, collapsible sections, a wider overview table and a FAQ of terminal commands:
  done (`docs/testing.md` 1k, *Report layout*). **Deferred:** candidate 5 (plugin button "Screen
  folder of images"); faster matching for `neon-rim map` / `batch` (`pipeline.localize_frames`
  unchanged) - the matrix product would help there too.

---

## 5. Review and correction

* **Review queue** in Neon Player: step through items sorted by doubt (borderline detections with
  25-30 matches, `possibly occluded`, high fixation dispersion, isolated detections); keys:
  accept / reject / skip; jump to the frame; side-by-side view.
* **Corrections:** reject a frame's detection; move a fixation to its correct position by clicking
  in the reference view; add a missing fixation mapping manually.
* **Audit trail:** `corrections.csv` (item, original value, corrected value, reviewer, time,
  reason); fully reversible; exports gain a `corrected` column and use corrections; the summary
  reports how many items were corrected. Original automatic results are never overwritten.
* **Optional:** second reviewer and agreement statistics (Cohen's kappa) for publication.
* **Acceptance:** scripted Qt tests of accept/reject/move; export with and without corrections;
  undo restores the original exactly; manual test by the user on p004.
* Size: L. Model: Opus 5.5 high (Fable 5.2 high if the interaction logic gets complicated).
  Benefits from item 1 (corrections change AOI metrics).
* **Done 2026-11-28** (`docs/testing.md` 1m), user's manual test on p004 / cat_study pending: `src/neon_rim/review.py`,
  plugin button *Review fixations* (a panel docked into Neon Player's window, layout "A" of the design canvas; timeline row *Review*,
  layout "D"; both chosen by the user after the first manual test), `corrections.csv`, columns `corrected` (gaze, fixations, AOI fixations),
  `automatic mapping status` / `automatic fixation x/y [px]`, `review` (frames), `corrected fixations` (AOI metrics), frame
  status and gaze status `rejected_in_review`, mapping method `manual`, `--no-corrections` (map, batch); method in
  `docs/method.md` 6c. Design agreed with the user before coding (eight questions, all recommendations accepted). Acceptance
  met: scripted Qt tests of accept / reject / place (move and add) / cannot place / undo and the keys; exports with and
  without corrections; undo restores every data file and figure byte for byte (audit trail kept); no log = outputs unchanged.
  Side by side as the plan asks: the panel docks next to Neon Player's video (scene, outline, gaze) and shows the reference
  (positions) plus a 1:1 square of the scene around the gaze; it can also float as its own window. Deviations: corrections are logged per recording x reference image next to
  the image (not in the recording); a placed fixation counts for fixation metrics only (its gaze samples are not mapped);
  an action applies only to the automatic result it was made on (else *re-check*); queue thresholds as in `method.md` 6c,
  with a dispersion floor of 1 % of the image (added after the synthetic test). The optional second reviewer / Cohen's
  kappa is not implemented (the log records every action's reviewer).

---

## 6. Filling gaps during head movement

* **Method:** from each localized frame, track its inlier points into neighbouring frames that
  failed (optical flow, Lucas-Kanade), re-estimate the homography, and accept only if strict checks
  pass: forward-backward tracking error, number of tracked points, photometric score, maximum gap
  length (e.g. <= 10 frames), agreement when tracking from both sides of a gap.
* **Status:** such frames get their own status `tracked` (never `localized`); gaze rows show it,
  so analyses can include or exclude them. Off by default until validated.
* **Bonus:** the same tracking can fill frames skipped at lower speed/accuracy levels, which may
  make level 2-3 nearly as accurate as level 5 (to be measured).
* **Acceptance:** synthetic benchmark (fast motion, look-away, occlusion, blur): coverage gain
  reported together with error of tracked frames; tracked frames must meet the same error
  tolerance as localized ones (median <= 1 px, no error > 20 px), otherwise the defaults are
  tightened; then a check on a real recording by the user via the validation video.
* Size: M. Model: Fable 5.2, xhigh.
* **Done 2026-11-27** (`docs/testing.md` 1l): `src/neon_rim/tracking.py`; `neon-rim map --tracking`, `neon-rim batch
  --tracking`, config section `tracking`, plugin setting *Fill gaps* with its "?" text; status `tracked` (never
  `localized`), gaze column `mapped via tracked frame`, fixation column `tracked gaze samples`, tracking columns incl.
  `detection status` in `frame_localizations.csv`; tracked frames amber in `report.html` (timeline, numbers) and in
  `validation.mp4` (which then shows every frame). **Off by default, and it should stay off:** with the settings that
  meet the tolerance it filled **no frame** of the synthetic benchmark (20 short gaps in motion blur, behind a hand or
  at the edge of a look-away, all rejected with reasons) and none of the real recording (9 short gaps whose two sides
  disagreed by 21-1,431 reference px); gaps in sharp frames are filled as accurately as localized frames.
  Acceptance: 1 met after tightening (the first default, agreement within 1 scene px, tracked 2 frames with 1.8 / 2.6 px
  median error -> agreement now in reference px, 2 px); 2 met (no tracked frame in look-away or negative control);
  3 met (all outputs byte-identical to v0.4.0, both test environments); 4 measured: tracking into the frames skipped at
  levels 2-3 brings the median close to level 5 (fast motion, level 3: 1.71 -> 0.76 px; level 5: 0.65 px) at 1.6-2.3x
  the speed of level 5, but not the 95th percentile - no level changed (yours to decide); 5 done; 6: coverage 21.3 %
  with and without tracking, inspection steps given to the user. Deviations: corners (Shi-Tomasi) instead of the
  frames' SIFT inliers (the localized frames next to the real gaps had 25-45 inliers, too few to keep 25 tracked
  points); agreement measured at the tracked points (not over the whole image) and in reference px; a gap is filled
  only if both directions cross it and each meets the other side's localization (no frame filled from one side only);
  frames before the first / after the last localized frame are never tracked; tracked frames are not cached
  (recomputed by every export, < 1 s on the real recording); the plugin's outline, timeline row and *Locate* show
  each frame's own localization; the bonus switch (`fill_skipped`) is for measurements only. Found on the way: during
  quick head turns gaze between two frames is off by up to 29 px even through localized frames (synchronisation at
  30 Hz), and the localized frames bordering such gaps had up to 5.5 scene px error - a limit of per-frame
  localization, not of tracking.

---

## Order and dependencies

1. **Step 0** - Neon Player source test environment on the Mac (S).
2. **4. UI** (M) - quick visible gains; 4c (interactive HTML) also becomes the place where AOIs show.
3. **7. Reference checker** (S-M) - saves hours before every long run.
4. **1. AOIs** (M) - the core neuromarketing output.
5. **2. Batch** (M) - turns single recordings into a study dataset.
6. **3. Faster screening** (M) - makes batch and screening practical for long recordings.
7. **6. Gap filling** (M) - more coverage; possibly faster high-quality runs.
8. **5. Review and correction** (L) - last, because it builds on AOIs and on the final outputs.

Real-data validation: done by the user for the pilot release v0.9.0 (2026-11-29, `docs/testing.md` 1n) on
2D photos and 2D photos of 3D objects, native and Pupil Cloud recordings, batch and study report; macOS only
(Windows untested). More stimulus types are to be validated in later versions.
