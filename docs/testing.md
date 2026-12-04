# Tests, benchmark results and verification status

Run on 2026-11-18 in a Linux cloud container (4 CPU cores, no GPU).

## 1. What was verified, and how

| area | verified by | result |
|---|---|---|
| lens undistortion | `tests/test_camera.py`: whole 1600 x 1200 frame, round trip; NaN outside the model's valid range | round-trip error < 1e-5 px |
| localization under known planar transforms (rotation 0-180 deg, scale 0.25-1.2, shear, perspective, partially outside the frame) | `tests/test_localization.py` (pinhole scenes, 7x7 grid) | max error <= 0.5 px (mild) / <= 2.5 px (small, sheared, perspective); all within the declared tolerances |
| rejection of non-matches (blank, unrelated poster of the same "design family", background only, 41 px motion blur, grazing view, repetitive reference) | `tests/test_localization.py` | all rejected with a reason |
| homography direction | `test_direction_scene_to_reference` | inverted matrix fails, correct one passes |
| synchronisation and status codes | `tests/test_sync_and_mapping.py` | nearest/backward/interpolate, tolerances, gaps, ties, int64 timestamps, all status codes, window, offset |
| fixation mapping | same file | per-sample mapping recovers the true point under head motion where centroid-through-one-frame is off by > 5 px; partial/unmapped/centroid cases; durations unchanged |
| input contracts | `tests/test_recording.py` | missing columns, float timestamps, frame-count mismatch refused, multi-section videos, calibration policy, unsorted gaze, truncated video detected |
| native vs. Cloud format | `test_native_and_cloud_loaders_agree` | identical timestamps, gaze (float32 precision), intrinsics, fixations |
| end-to-end pipeline vs. ground truth (4 s recording with look-away and occluder) | `tests/test_pipeline.py` | median <= 1.0 px, p95 <= 3.0 px; no mapping without the reference in view; inside flag > 99 % agreement; all outputs present; R-readable CSVs; columns documented |
| provenance and safety | `tests/test_pipeline.py` | recording folder byte-identical after runs; output inside the recording refused; cache reuse gives byte-identical CSVs |
| heatmaps | `test_heatmap_orientation_and_weighting` | no flip/transpose; duration vs. count weighting; total weight preserved |
| CLI | `tests/test_cli.py` | `map`, `frame`, `config`, error exit codes |
| Neon Player plugin | `tests/test_plugin.py` | class registration, properties/actions, overlay drawing, reference view, installer/zip, **headless jobs inside Neon Player 6.1.1 from source**: localization job, export job with export window and cache reuse, recording files unchanged |
| plugin job control (v0.2.0) | `tests/test_plugin.py` (headless jobs) and a scripted session in the Neon Player 6.1.1 GUI (offscreen) | only the export window / the span between two events is localized; resumes from cached frames; an invalid event is reported as `failed` in the status file instead of failing silently; in the GUI: live progress on the scene video, Stop, restart, result message |
| seeking | `test_frames_start_mid_video_match_sequential` and a check on the real Neon demo video | frames read from the middle of a video are pixel-identical to sequential decoding (both formats) |
| screening many references (v0.3.0) | `tests/test_batch.py`; 40 references on a synthetic recording | present reference found, absent ones and unreadable files reported; screening gaze error vs. ground truth median 8.9 px / p95 28 px (full mapping: 0.36 px); 0.49 s per analysed frame for 40 references on 4 cores |
| Neon Player 6.1.0 compatibility (v0.3.0) | `tests/test_plugin.py` against Neon Player 6.1.0 from source with its locked dependencies (PySide6 6.11, OpenCV 4.13, pandas 3.0.2) | 8 passed; v0.2.0 used two APIs added in 6.1.1 and failed to load in 6.1.0 |
| speed/accuracy levels (v0.4.0) | 7 settings x 3 synthetic recordings (`docs/method.md` 3b); `test_frame_step_trades_accuracy_for_speed`, `test_mapping_uses_analysed_frames_only_when_frames_are_skipped`, headless plugin job at level 3 with 2 cores; sliders rendered in the Neon Player 6.1.1 settings panel (offscreen) | every 2nd frame: within the declared tolerance on the e2e recording (median <= 2.0 px, p95 <= 6.0 px); plugin analyses exactly every 2nd frame at level 3 |
| offline operation | full suite run inside a network namespace without network (`unshare -n`) | 78 passed (v0.2.0) |
| older dependencies | separate fresh environment: Python 3.10.20, OpenCV 4.11.0, NumPy 1.26.4, pandas 2.2.3 (all tests except the plugin tests) | 68 passed (v0.1.0); measured SIFT offset identical (0.257 px) |

Commands: `pytest` (all, ~4.5 min) or `pytest -m "not slow"`.

Main environment: Python 3.12.3, OpenCV 5.0.0, NumPy 2.3.5, pandas 3.1.1, PySide6 6.12.0,
pupil-labs-neon-recording 2.1.6, Neon Player 6.1.1 (source, commit 4fc220a).

## 1b. Neon Player test environment on the Mac (development plan, step 0)

Set up 2026-11-24 on the user's Mac (Apple Silicon, macOS) so that `tests/test_plugin.py` runs
there instead of being skipped. Neon Player 6.1.1 is installed from source with **its own locked
dependencies** (`uv.lock`) in a separate environment next to the project (not inside the git
repo); nrim is added to it as an editable install. The project's `.venv` is unchanged.

```bash
cd ..                                          # the folder that contains this repository
git clone --depth 1 --branch v6.1.1 https://github.com/pupil-labs/neon-player.git neon-player-6.1.1
cd neon-player-6.1.1
python3.12 -m venv .venv                       # Neon Player requires Python >= 3.12
.venv/bin/python -m pip install uv
.venv/bin/uv sync --frozen --no-dev --python .venv/bin/python
.venv/bin/uv pip install --python .venv/bin/python -e "../neon-reference-image-mapper[native,test,video]"
```

Adding nrim changed none of Neon Player's locked packages (checked with `uv pip freeze`
before/after; only nrim, pytest, iniconfig, pluggy, pygments were added).

Run (from `neon-reference-image-mapper/`; the plugin tests use `sys.executable`, so pytest must
be started with this environment's Python):

```bash
../neon-player-6.1.1/.venv/bin/python -m pytest                       # everything incl. plugin
../neon-player-6.1.1/.venv/bin/python -m pytest tests/test_plugin.py  # plugin only (~3 min)
```

Environment: Python 3.12.16, Neon Player 6.1.1 (commit 4fc220a), PySide6 6.11.0, OpenCV 4.13.0
(opencv-python), NumPy 2.3.5, pandas 3.0.2, pupil-labs-neon-recording 2.1.6.

| environment | result |
|---|---|
| Neon Player env, `pytest` (full suite) | **82 passed** in 3 min 26 s (plugin tests: 9 passed, incl. headless localize/export jobs) |
| project `.venv` (Python 3.13.3, OpenCV 5.1.0, NumPy 2.5.5, pandas 3.1.1), `pytest` | 73 passed, 1 skipped (`test_plugin.py`: Neon Player not installed - expected) |

Note: on macOS the Neon Player environment prints `objc: Class AVFFrameReceiver is implemented in
both .../av/.dylibs/libavdevice... and .../cv2/.dylibs/libavdevice...` at start-up. It comes from
Neon Player's own locked dependencies (PyAV and opencv-python both bundle FFmpeg), not from
nrim; it did not affect any test.

## 1c. Plugin settings layout (development plan 4d, 2026-11-24)

Changes: one compact row of buttons **Locate | Stop | Reference view | Export** (Neon Player's
`QToolButton`s; tooltips from the method docstrings) with a one-line status under it, replacing
the four "title + button" action blocks (`export()` stays a plain method, so *Export all* still
calls it; the Export button asks for a folder). *Start event* / *End event* are shown only for
*Analyse = Between two events* (`visibility_source`). Labels: "CPU cores", "Status on video",
"Validation video"; drop-down texts "Export window / Between two events / Whole recording" and
"Interpolate / Nearest frame / Previous frame". Saved settings are unchanged (enums are stored by
value, property names unchanged). The status box on the video hides 15 s after the last
message unless a job runs; new setting *Status on video*. Reference image dialog: images only
(`*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp`). Everything used exists in qt-property-widgets
0.10.0, the version locked by both Neon Player 6.1.0 and 6.1.1.

| check | how | result |
|---|---|---|
| layout, labels, drop-down texts, file filter, event fields shown/hidden by the drop-down, nothing truncated, status line, 15-s auto-hide | `test_settings_panel_layout` (offscreen `PropertyForm`) | passed; removing `visibility_source` makes it fail (checked) |
| no sideways scrolling | real Neon Player 6.1.1 window offscreen, default settings-panel width 380 px, at `QT_SCALE_FACTOR` 1 and 2 | plugin form min. width 336 px (old layout: 331 px); no horizontal scroll bar at 1x or 2x. A first version with longer texts ("Export window (trim marks)", "Export validation video") needed 401 px and scrolled sideways, so the texts were shortened |
| screenshots | same run | `docs/images/neon_player_settings_1x.png`, `docs/images/neon_player_settings_2x_between_events.png` |
| buttons drive the real jobs | offscreen Neon Player: click *Locate* on a 1-s synthetic recording | job started; status line followed progress; result "found in 30 of 30 analysed frames"; *Stop* without a job reports "No job is running." |
| full suite, Neon Player env | `../neon-player-6.1.1/.venv/bin/python -m pytest` | **83 passed** (3 min 42 s) |
| full suite, project `.venv` | `pytest` | 73 passed, 1 skipped (plugin tests: Neon Player not installed, expected) |

Not checked: the real macOS display (Retina scaling was simulated with `QT_SCALE_FACTOR=2`
under Qt's offscreen platform, Fusion-style widgets under Neon Player's stylesheet), the Export
button's folder dialog (modal, not scripted), and the packaged Neon Player app.

## 1d. Local real test data (user's Mac only, not in the repository)

`../reference studies/` (next to the project folder,
outside git):

| item | what |
|---|---|
| `cat_study/` | native Neon recording (open it in Neon Player or pass it to `nrim map`) |
| `cat.jpg` | reference image for this recording; the image is in view at about **2:15 - 2:40** of the video |

Use it for manual and real-data checks of the plugin and the CLI (e.g. set the export window to
2:15 - 2:40). Like every recording it is read-only input: write outputs elsewhere, never into
`cat_study/` (Neon Player's own `.neon_player/` subfolder is the only exception, as for any recording).

## 1e. Information buttons (development plan 4a, 2026-11-24)

Changes: a **?** button next to every setting (the property's usual widget plus the button, via
`property_params(widget=Help())`) and one under the button row; **Help** in the plugin header
(Neon Player's `header_action`). Both open one help window (Markdown in a `QTextBrowser`; since
2026-11-25 a "?" opens a pop-up instead, see below). The
texts live in `src/nrim/help_texts.py`; `docs/plugin_help.md` is generated from it, and the
installer now also copies `docs/*.md` next to the plugin so the Help window links work offline.

| check | how | result |
|---|---|---|
| every visible control has an explanation, every text is used | `test_help_buttons_explain_every_control` (offscreen `PropertyForm`, all 11 controls with *Between two events*; clicks every "?" and Help) | passed |
| docs equal UI texts | `test_docs_page_matches_help_texts` | passed |
| no sideways scrolling, layout | real Neon Player 6.1.1 window offscreen, plugin section expanded, `QT_SCALE_FACTOR` 1 and 2, *Export window* and *Between two events* | no horizontal scroll bar in all 4 cases. A first version with the "?" inside the button row scrolled by 2 px (row min. width 337 px), so it moved under the row. The "?" next to check boxes first took Neon Player's check-box style (`BoolWidget>QToolButton`); fixed by a wrapper widget |
| header Help button | same run: clicked | help window opens with all sections |
| screenshots | same run | `docs/images/neon_player_settings_1x.png`, `docs/images/neon_player_settings_2x_between_events.png` (both updated), `docs/images/neon_player_help_window.png` |

Texts reviewed and approved by the user (`docs/plugin_help.md`, 2026-11-24). Not checked: `header_action` is checked only in Neon Player
6.1.1 (if 6.1.0 lacks it, the Help button is missing there; the "?" buttons do not depend on it);
links opened from the Help window (they point to local `.md` files and open in the system's default app).

**Update 2026-11-25 (user request): "?" opens a pop-up, not a window.** The explanation appears in a
bubble (`HelpPopup`, a frameless `QTextBrowser` tool window, 560 px wide) next to its "?" (below it,
or above it when there is no room; kept inside the screen) and closes with its **x**, Esc, or a click
elsewhere (the focus leaves it);
**Help** in the header still opens the window with all texts and doc links.

| check | how | result |
|---|---|---|
| every "?" opens its text in a pop-up, fully on screen, no scroll bar | `test_help_buttons_explain_every_control` (updated) | passed |
| user test on the Mac (first version, `Qt.Popup`) | real Neon Player | **failed**: opened correctly, but did not close and the whole program stuttered (a Qt popup grabs all mouse/keyboard input). Replaced by a tool window that grabs nothing |
| second version closes with x, Esc and a focus change; is not a popup | same test: x clicked, Esc sent, another window activated (offscreen) | passed |
| placement and look in the real Neon Player 6.1.1 window | offscreen, 1920 x 1200 screen, "?" of *Image check* and *Speed vs accuracy* | pop-up right-aligned with the "?", above it near the screen bottom. At 440 px the speed table wrapped "resolution" mid-word, so 560 px. A scroll bar left from a shorter text made two texts (*Image check*, *Heatmap colours*) scroll although they fit; fixed (scroll bar only when a text exceeds 520 px height) |

**Confirmed by the user on the real Mac (2026-11-26):** the second version opens next to its "?",
closes with x, Esc and a click on the video, and Neon Player plays without stuttering afterwards.

## 1f. Heatmap colour palettes (development plan 4b, 2026-11-24)

Changes: `HeatmapConfig.palette` (`blue` default, `orange`, `green`, `purple`, `grey`, `viridis`,
`magma`, `inferno`, `cividis`; anything else, e.g. `jet`, is refused); the legend shows the palette
and "colour-blind safe"; `summary.json` `outputs.heatmaps.<weighting>.palette`. CLI
`--heatmap-palette` (next to the existing `--heatmap-sigma-px`). Plugin: *Heatmap colours*,
*Smoothing* (% of the image's long side), *Opacity* (%), *Background* (grey / colour), each with a "?".

| check | how | result |
|---|---|---|
| density identical across palettes, only colours change | `test_heatmap_palettes`: same fixations through all 9 palettes | density arrays bit-identical; figures differ |
| every palette has a legend | same test: colour-bar pixels equal the palette's colours | passed for all 9 |
| colour-blind safe | same test: CIE L* of the 256 palette colours, normal vision and simulated protan-, deutan-, tritanopia (Machado et al. 2009, severity 1): monotonic (no step < -0.5 L*) with a range > 60 L* | all 9 pass (worst step -0.14 L*, 8-bit rounding); `jet` fails (control) |
| CLI | `test_map_and_frame_commands` with `--heatmap-palette viridis --heatmap-sigma-px 12` | palette and sigma in `summary.json` |
| plugin settings | `test_heatmap_settings`: defaults, values reach the export config, saved in the settings, out-of-range values clamped | passed |
| visual check | all palettes and *Background = Colour* at 60 % opacity rendered on a synthetic reference | `docs/images/heatmap_palettes.png` |
| no sideways scrolling | real Neon Player 6.1.1 window offscreen (as in 1e), scale 1 and 2 | none after shortening the labels ("Heatmap background" etc. made it scroll by 12 px) |
| full suite, Neon Player env (after 4a + 4b) | `../neon-player-6.1.1/.venv/bin/python -m pytest` | **88 passed** (3 min 26 s) |
| full suite, project `.venv` | `pytest` | 76 passed, 1 skipped (plugin tests: Neon Player not installed, expected) |

Not checked: real recordings (only synthetic data); the plugin export with a non-default palette
end-to-end inside Neon Player (the headless export job uses the default; the setting is passed
through `MapperConfig.heatmap`, covered by `test_heatmap_settings`).

## 1g. Interactive HTML report (development plan 4c, 2026-11-25)

Changes: every export (`nrim map`, the plugin's *Export*) writes `report.html`
(`src/nrim/report.py` + `report_template.html`; description in `docs/output_format.md`).

| check | how | result |
|---|---|---|
| self-contained, offline | `test_report_is_self_contained`: no external `src`/`href`/`url()`/`@import`/`<link>`, image as data URI; the Chrome runs below use a proxy on a closed port, so any network request would fail | passed; 312 KB for the 4-s test recording |
| numbers equal the CSVs | `test_report_numbers_equal_csv`: the real page in headless Google Chrome (`--dump-dom`); its 11 numbers and the status counts vs. pandas on `gaze_mapped.csv`, `fixations_mapped.csv`, `frame_localizations.csv`, for the whole window (also = `summary.json`) and for 1-3 s (`#range=1,3`) | equal. Mutation check: making the filter exclude the range end made both cases fail |
| interaction | `test_report_interaction` (Qt WebEngine offscreen, Neon Player env): hover info, Play advances and builds the scanpath up, time range, palette and weighting switches | passed. Found and fixed: playback used `requestAnimationFrame`, which does not run in a hidden page; now a timer |
| screenshot | `test_report_screenshot` (Chrome, 1400 x 1000): page renders with heatmap/scanpath colour in the image area | passed; `docs/images/report_html.png` |
| no fixations | `test_report_without_fixations`: report with gaze only | renders; fixation numbers and layers omitted |
| shipped | wheel contains `report_template.html` (checked with `pip wheel`); plugin installer test checks it; headless plugin export writes `report.html` | passed |
| size | measured ~21-25 bytes per gaze sample + image | < 15 MB up to ~45 min of analysed window at 200 Hz; warning logged above |
| full suite, Neon Player env | `../neon-player-6.1.1/.venv/bin/python -m pytest` | **94 passed** (3 min 44 s) |
| full suite, project `.venv` | `pytest` | 81 passed, 2 skipped (plugin tests: no Neon Player; interaction test: no Qt WebEngine - both expected) |

**Safari, real recording - confirmed by the user (2026-11-26):** plugin export of `cat_study`
(2:15 - 2:40, `cat.jpg`), `report.html` opened in Safari: heatmap, layer switch, opacity slider,
fixation hover info and play-through work.

Not checked: very long windows (size estimated, not measured), the page on a phone-size screen.

## 1h. Reference image checker (development plan 7, 2026-11-25)

Changes: `src/nrim/checker.py`, CLI `nrim check-references FOLDER [-o reference_check.html]
[--scene-scale]` (one HTML page for the folder; columns in `docs/output_format.md`), and a warning in
the plugin. Per image: resolution, SIFT features of the mapper's own `ReferenceModel` and their
spread (texture map), sharpness (variance of the Laplacian on textured blocks), repeated detail
(correct match lost to the ratio test because of a look-alike elsewhere in the image), empty or
transparent border, and a **simulated detectability test**: `nrim.synthetic` renders the image
into static Neon-like views (1600 x 1200, lens distortion, noise, vignetting, cluttered background;
new `SyntheticScene.set_static_view` / `set_reference`, the trajectory code is unchanged) at 6 sizes
(long side 50-5 % of the frame width, frontal) and 4 angles (30-70 deg at 30 %), and the mapper's
`FrameLocalizer` must find it (all corners within 5 % of the apparent size). Traffic light:
*good* = found down to 12 % and up to 45 deg, no other problem; *unlikely* = not found below 30 %,
< 100 features, or > 50 % repeated detail; *risky* = the rest (also: long side < 800 px, > 50 %
plain, sharpness < 100, > 20 % repeated, > 10 % border). The thresholds were fixed on synthetic
images (sharp / blurred / downscaled poster, low-texture, repetitive) **before** the p004 run and
not changed after it. Plugin: selecting an image starts the check in a background thread (~2-5 s);
the result goes to the status line, and for *risky*/*unlikely* a warning (verdict + first two pieces
of advice, all advice on hover, its own "?" = new help text *Image check*) appears above the buttons.

| check | how | result |
|---|---|---|
| acceptance: synthetic poster = good, low-texture and repetitive = unlikely | `test_traffic_light_on_synthetic_images` | poster: good (found down to 8 %, up to 45 deg); low-texture: unlikely (never found, 97 % plain); repetitive: unlikely (never found, 100 % repeated detail; poster 6 %) |
| each single check flags its problem | `test_single_checks_flag_their_problem` | Gaussian blur sigma 4: sharpness 8 (poster 1647) -> risky; 300 x 400 px: low-resolution advice; white frame and transparent frame measured exactly (+-1 %) |
| CLI and report | `test_check_references_command` (poster, PNG cut-out with transparent border, unreadable file, non-image file) | good / risky (border) / unlikely ("could not read"); `.txt` ignored; 3 cards; missing folder -> exit code 2 |
| plugin warning | `test_reference_check_warning` (real check of a low-texture image through the worker function), `test_help_buttons_explain_every_control` (now 16 controls) | warning visible with advice and "?", hidden for *good*, a late result for a previously selected image is ignored, a new selection clears the old warning |
| no sideways scrolling | real Neon Player 6.1.1 window offscreen (synthetic native recording, temporary HOME), plugin expanded, low-texture image selected so the warning shows, `QT_SCALE_FACTOR` 1 and 2 | panel 400 px (viewport 380 px), plugin form min. width 355 px, no horizontal scroll bar at 1x or 2x; screenshot `docs/images/neon_player_reference_check.png` |
| speed | p004 folder below, 10-core Mac | 40 images in 1 min 30 s (full resolution), 1 min 12 s (50 %) |

Found and fixed on the way (layout): (1) a first version put the warning under *Reference image* in
the label/value grid; the word-wrapped advice was cut off there. (2) Above the buttons, Qt's word
wrap still squeezed the whole form: Neon Player sizes the plugin form by its height at its
*preferred* width (368 px), wider than the real one (360 px), so text that needed one more line at
the real width did not get it. This also affected long messages in the existing status line under
the buttons. Both texts are now wrapped by character count (40), which makes the size exact; 44
characters made the panel scroll sideways by 3 px.

**Real-data validation (p004 screening).** The 40 reference images of the p004 screening
(`results/screening_p004`, 2026-11-19: every 3rd frame at 50 % resolution) were copied from
`~/Downloads/Reference image folder` to `../reference studies/p004_references/`; `found.txt` there
lists the 9 images with at least one found frame in `screening_summary.csv`. Outcome "found" =
found by that screening, which also depends on whether the participant ever looked at the object.

Full resolution (`nrim check-references`, default, as for `nrim map`):

| traffic light | found (9) | not found (31) |
|---|---|---|
| good | 9 | 31 |
| risky | 0 | 0 |
| unlikely | 0 | 0 |

50 % resolution (`--scene-scale 0.5`, the screening's setting):

| traffic light | found (9) | not found (31) |
|---|---|---|
| good | 8 | 27 |
| risky | 1 | 4 |
| unlikely | 0 | 0 |

**The traffic light did not predict the p004 outcome.** At full resolution every image is *good*,
so it says nothing about which 9 were found; at 50 % the *risky* share is the same among found
(1/9) and not-found images (4/31). No single measure separated the groups either (medians found /
not found: features 5312 / 5629, plain area 12 / 14 %, sharpness 2861 / 3194, repeated detail 4 / 4 %,
border 0 / 0 %). Reason, from looking at the images: they are uncropped phone photos (720 x 1280)
of whole 3D displays, shelves and fridges, with floor, ceiling and other shelves around them. As
flat pictures they are detailed, sharp and not repetitive, so the simulation, which treats each
photo as a flat poster, finds them easily. In the store the participant sees the display from other
viewpoints, its 3D parts and the background change, and it may never have been in view; none of
this is visible in the image. The checker therefore catches *image* problems (blur, low detail,
repetition, borders, too small) but cannot tell whether a photo of a 3D scene will be found. This
caveat is now in the report's note and in the plugin's *Image check* help text. Not done (possible
next step): detecting "photo of a 3D scene" (e.g. from two photos of the same display taken from
different positions).

| suite | command | result |
|---|---|---|
| full suite, Neon Player env | `../neon-player-6.1.1/.venv/bin/python -m pytest` | **98 passed** (3 min 57 s) |
| full suite, project `.venv` | `pytest` | 84 passed, 2 skipped (plugin tests: no Neon Player; interaction test: no Qt WebEngine - both expected) |

Not checked: the real macOS display (Retina simulated with `QT_SCALE_FACTOR=2`, offscreen), the
check inside the packaged Neon Player app, *Between two events* with the warning shown (adds rows,
not width), and how the traffic light performs on references that are flat targets (posters,
packshots) in a real recording - no such labelled set exists yet.

## 1i. AOIs and AOI statistics (development plan 1, 2026-11-26)

Changes: `src/nrim/aoi.py` (AOI file `<image name>.aois.json`, point-in-polygon, metrics);
`config.aoi` (`fixation_rule` position/samples, `min_sample_fraction`, `margin_px`); every run with
AOIs writes `aoi_metrics.csv` (per AOI), `aoi_fixations.csv` (per fixation x AOI) and `aois.json`,
draws the AOI outlines on the heatmap, fixation and scanpath PNGs, and adds an AOI layer and table
to `report.html`; CLI `--aois`, `--aoi-grid RxC`, `--aoi-rule`, `--aoi-margin-px`. Plugin: the
*Reference view* is now an AOI editor (rectangle, polygon, select, drag corners, rename in the table,
colour, grid, import, delete; saved at every change) with a table of the AOI statistics of the last
export; new help text *AOIs* (its "?" is in the Reference view). `mapping.fixation_sample_indices`
is the one definition of a fixation's gaze samples, now shared by `map_fixations` (behaviour
unchanged; all earlier tests pass) and the AOI metrics. Definitions: `docs/output_format.md`, "AOIs".

| check | how | result |
|---|---|---|
| metric definitions | `test_metrics_on_handmade_data`, `test_metric_options_and_missing_fixations`: 10 fixations, 21 gaze samples, 3 AOIs (two overlapping, one never fixated), every value worked out by hand: TTFF of a fixation already in progress at the window start (0), censoring, visits ended by an off-AOI and by an unmapped fixation, overlap counted for both AOIs, partially mapped = unknown, *samples* rule, 2-px margin, no fixation data (NA), nothing mapped (shares NA, not 0) | all equal |
| point in polygon | `test_contains_matches_opencv_and_handles_margin`: 20,000 random points, concave polygon, with and without margin, vs. OpenCV `pointPolygonTest` | identical |
| **acceptance: metrics vs. ground truth** | `test_aoi_metrics_match_ground_truth`: synthetic e2e recording (4 s, look-away, occluder), 8 AOIs: 2 x 2 grid, an overlapping rectangle, a triangle, a corner never looked at, one reaching off the image (gaze on the wall). True values from the generator's exact positions and fixation timings, assigned with OpenCV (independent of `nrim.aoi`), over the observed data (mapped samples / fixations) | **all equal exactly** for all 8 AOIs: fixations, total and first fixation duration, time to first fixation (difference 0; required <= 1 sample interval = 5 ms), visits, revisits, censoring, gaze samples and dwell. The test also counts samples whose mapping error exceeds their distance to an AOI outline (the only ones that could be assigned differently): 0. Covered: AOIs with 0-4 fixations, 2 visits, 67 off-image samples in an AOI |
| found on the way | first test layout | an AOI edge at y = 400 px lay 1 px from two fixations on the synthetic occluder (35 samples within their mapping error of the edge); moved to y = 500. The test now fails if more than 3 samples or any fixation lie within their mapping error of an AOI outline |
| outputs | `test_aoi_outputs` | columns = data dictionary; TRUE/FALSE and empty cells for R; `aois.json` = AOIs used; `summary.json` `aois` and `config.aoi`; outlines on `scanpath.png` and `heatmap_fixation_duration.png` (not on the run without AOIs); runs without AOI file unchanged (`aois: null`) |
| re-export into the same folder | `test_cli_aoi_grid_and_bad_aoi_file` | found in review: an export without AOIs left the previous `aoi_metrics.csv` behind (the report and the plugin would have shown it). Fixed: AOI files of an earlier export are removed first; tested |
| report.html | `test_report_shows_aois` (headless Chrome) | AOI table = `aoi_metrics.csv` (8 AOIs x 5 numbers, within the CSV's 6 significant digits); screenshot inspected: the first table was wider than the 330-px side panel (last column cut off), headers shortened (full names as tooltips) |
| CLI | same test | `--aoi-grid 3x3 --aoi-margin-px 4 --aoi-rule samples`: 9 AOIs, settings in `summary.json`; AOI file for another image size: exit code 2 with message; `--aois` with `--aoi-grid`: usage error |
| R snippet | `test_r_snippet_reads_metrics_and_fits_model`: the R block of `docs/output_format.md` run with Rscript (R 4.6.1, readr, dplyr, survival, lme4) on two copies of `aoi_metrics.csv` as two recordings | reads the file, fits the Cox model and the mixed model. The copies are identical, so the fitted values are meaningless (non-convergence warning, singular fit); the test shows only that the code and the column types work |
| AOI editor (plugin) | `test_aoi_editor`, offscreen, mouse events via QtTest | rectangle by dragging (a plain click draws nothing), polygon by clicks + double-click, Esc cancels, click selects (table row follows and vice versa), dragging a rectangle corner keeps the opposite corner, rename with unique names (empty = unchanged), colour, grid, import (file for another image size refused), delete; the file on disk checked after each step; statistics table and "edited since" note; the "?" pop-up fits without scrolling; **an AOI file that cannot be read is never overwritten** |
| found on the way | same test | a double-click that arrives without a preceding press (as QtTest sends it) lost the last polygon corner; the double-click position is now added unless a press already added it |
| statistics from an export | `test_aoi_statistics_from_export` | shown only if the export's `summary.json` has the same reference image (SHA-256); missing export ignored |
| plugin export inside Neon Player | `test_headless_neon_player_jobs` step 4 (Neon Player 6.1.1, `--job` mode) with an AOI file next to the reference | `aoi_metrics.csv` with the 4 grid AOIs; the job message reports the AOI statistics |
| look | Reference view rendered offscreen with 8 AOIs, a selected AOI, gaze marker and statistics; `report.html` in Chrome | inspected (scratch screenshots, not kept) |
| full suite, Neon Player env | `../neon-player-6.1.1/.venv/bin/python -m pytest` | **110 passed** (4 min 22 s) |
| full suite, project `.venv` | `pytest` | 94 passed, 2 skipped (plugin tests: no Neon Player; interaction test: no Qt WebEngine - both expected) |

**Update 2026-11-26 (user test in Neon Player on the Mac, "almost perfect", 4 requests + 3 notes on a
screenshot).** Changes to the AOI editor:

| request | change | checked by |
|---|---|---|
| switch to the pointer with **V** | new **Pointer** tool (first button, active at start); V switches to it; the active tool is now highlighted blue (in Neon Player's dark theme all tool buttons looked the same) | `test_aoi_editor`: V in polygon mode -> pointer; rendered under the theme |
| the name field is not visible when renaming | reproduced offscreen with Neon Player's theme rules (copied from its `main_window.py`): the 20-px cell padding left the editor **0 px high**, grey on dark. The name editor now fills the whole cell, dark text on white, blue border | `test_aoi_name_editor_readable_in_neon_player_theme` (fails without the fix: editor height 0) |
| delete the selected AOI with the delete key | Delete and Backspace (the Mac "delete" key) delete the selected AOI; while a name is typed they edit the text instead | `test_aoi_editor`: Backspace deletes the selected AOI; typing "vv", Backspace, Return in the name field gives "v" and fires no shortcut |
| drag a selected AOI with the pointer | pressing inside an AOI and dragging moves it as a whole (it stays on the image); pressing an unselected AOI selects and moves it; where AOIs overlap, the selected one is moved; a click (< 4 px) moves and saves nothing | `test_aoi_editor`: moved by (+20, +15) px; dragged against the image edge stops at x = 299.5; click without movement -> no save |
| click the colour square to change the colour | colour square in its own table column; a click opens the colour dialog | `test_aoi_editor` (colour dialog replaced by a stub returning a colour) |
| right-click: rename / delete / change colour | context menu on table rows: *Rename*, *Colour...*, *Delete* | `test_aoi_editor`: menu entries, Delete and Rename triggered |
| help text | *AOIs* text updated (Pointer, V, delete key, dragging, colour square, right-click) | the "?" pop-up still fits without scrolling |
| AOI names hard to read on dark image parts (screenshot; follow-up request) | names drawn on a light rounded label | `test_aoi_labels_readable_on_dark_image` (black image: label light, image dark); rendered on a darkened image under the theme |

Found on the way: the final mouse position of a drag was only applied by the last move event; it is
now also applied on release.

**Confirmed by the user on the real Mac (2026-11-27):** after re-installing the plugin, the AOI editor
(pointer/V, moving, delete key, rename, colour square, right-click menu), the light name labels and
the *AOIs* help text are OK.

| suite | command | result |
|---|---|---|
| full suite, Neon Player env | `../neon-player-6.1.1/.venv/bin/python -m pytest` | **112 passed** (4 min 11 s; with the label test) |
| full suite, project `.venv` | `pytest` | 94 passed, 2 skipped (plugin tests: no Neon Player; interaction test: no Qt WebEngine - both expected) |

Not checked: drawing with a real mouse/trackpad on the Mac (only QtTest events offscreen); the
colour, grid and import dialogs (modal, not scripted; the functions behind them are tested); AOIs
on a real recording (`cat_study`); the AOI layer in Safari; AOI names with non-ASCII letters in
the PNG figures (OpenCV's font: shown as "?"; plugin, report and CSV are fine). The new help text
*AOIs* still needs the user's review (as the texts of 4a).

## 1j. Batch processing of a whole study (development plan 2, 2026-11-27)

Changes: `src/nrim/study.py` and CLI `nrim batch STUDY REFERENCES -o OUT [--participants CSV]`
(definitions: `docs/output_format.md`, section "Study"). `pipeline.localize_frames` accepts several
localizers/tables (one decode and one SIFT detection per frame for all references; with one reference the
behaviour is unchanged) and `pipeline.load_cached_table` is the cache check shared with `get_localization`.
`QUALITY_LEVELS` moved from the plugin to `config.py` (the plugin imports it; `--level` uses the same
table). The synthetic generator has a new `Scenario.target_region` (where fixations on the reference land;
the default reproduces earlier recordings exactly - all earlier tests pass unchanged).

Acceptance data (`tests/test_study.py`): 6 synthetic recordings (2 s, 800 x 600 scene video, 200 Hz gaze),
3 participants x 2 conditions; condition *left*: every fixation on the poster targets x < 40 % of its width,
*right*: x > 60 %; native and Pupil Cloud format mixed, in nested folders (`site_a/`, `site_b/`); two
reference images (the poster with an AOI file *left half / right half*, and an image that never appears);
participants.csv with participant, condition, age; plus a Cloud recording without its video and a
participants.csv row without a recording; plus a folder that is not a recording.

| check | how | result |
|---|---|---|
| **known effect** | `test_known_condition_effect`, `test_r_snippet_reads_study_metrics` | AOI *left* fixated in 3/3 *left* recordings and 0/3 *right* ones, AOI *right* the reverse (CSV, report and the R snippet of `output_format.md` agree); share of each condition map's mass in its own half: 0.99992 (*left*) and 0.99999 (*right*); 4-5 mapped fixations on the poster per recording |
| **pooled maps, numerically** | `test_pooled_maps_verified_numerically`, `test_rerun_with_rules_and_observation_pooling`, `test_pool_maps_handmade` | per-recording maps = each run's own `heatmap_*_density.npy` (fixation duration and gaze weighting); *participant* pooling = mean over participants of (sum of their maps / their total duration), computed independently from the combined `fixations_mapped.csv`, for all and per condition; *observation* pooling = sum of the recording maps = one density of all fixations together; all equal within float32 precision. Integral of the participant-pooled map 0.998 (1 minus Gaussian tails beyond the image). Hand-made case: participant A (2 recordings, 100 + 300 ms) and B (10 ms) weigh 0.5 each; a participant without data is left out and listed |
| **interrupted run resumes** | `test_interrupted_run_resumes`: first run stopped by `KeyboardInterrupt` at 50 % of the 3rd recording's localization; second run from the command line | 1st and 2nd recording skipped (their `done.json` byte-identical); the 3rd reused 60 of its 120 frame results (2 references x 60 frames) from the cache saved on interruption and localized only the other 60; its `log.txt` shows the interruption (with traceback) and the completed second attempt |
| **missing / corrupt recording** | `test_corrupt_and_missing_recordings_reported` | exit code 1; `data_quality.csv`: the recording without video `failed` (reason: no scene video; participant P4 joined via the id in its `info.json`), the participants.csv row without recording `missing`; both excluded, listed as warnings in the report, the failure with traceback in its `log.txt`; the 6 good recordings complete (12 rows = 6 x 2 references); the folder `notes/` is not taken for a recording |
| recordings never modified | `study_run` fixture; `test_level_and_changed_settings` | study folder byte-identical after both runs (all files hashed); `-o` inside a recording refused before anything is written (exit 2, folder not created); `-o` = study folder refused |
| combined tables | `test_combined_tables` | per recording x reference: same rows and values as the recording's own file; participant, condition, age correct; row counts add up; all columns documented in `data_dictionary.csv`; R conventions (no `nan`, `True`, `<NA>`) |
| quality table | same tests | coverage values = each run's `summary.json`; worn 100 %, calibration present; the never-shown image has localization coverage 0 %, the poster > 95 % |
| rules and pooling without processing again | `test_rerun_with_rules_and_observation_pooling` (copy of the output) | all 6 recordings skipped; `--min-localization 50 --min-worn 90`: exactly the rows of the absent image flagged (`localization coverage 0.0 % < 50 %`), kept in `gaze_mapped.csv` with `excluded = TRUE`, left out of the maps; a stale heatmap file of an earlier run is removed |
| settings | `test_level_and_changed_settings`, `test_quality_rules`, `test_participants_csv_validation`, `test_find_recordings` | `--level 1` -> every 6th frame at 50 %, `--level 2` -> 3rd at 75 % (same table as the plugin); same settings skipped, other level processed again; `--start-event/--end-event` sets the window; a recording without the event fails with that reason; participants.csv: missing `recording id`, duplicates, column names used by the outputs refused; values kept as written (`007`); discovery: nested, hidden folders and the output folder skipped, nothing below a recording searched |
| report | `test_study_report`; screenshots in headless Chrome (synthetic study and real recording) | found on the way and fixed: the full error text of a failed recording widened the quality table so that its right half was cut off (now in the warnings list only); the per-recording *report* links were dark blue on the dark theme; the study name was empty for `nrim batch . ...` |
| **real recording** | `nrim batch . cat.jpg -o <scratch> --level 3 --no-video` in `../reference studies/` (user's Mac, 11 cores) | 1 recording found (`cat_study`; the image folder `p004_references` ignored); 2,530 of 5,059 frames analysed in 207 s; localization coverage 7.8 % (the cat is in view ~25 s of 2.9 min), mapping coverage 7.4 %, worn 94.7 %, calibration present; second run: skipped; files of the study folder unchanged (sizes and modification times, `.neon_player/` excluded); `cat.aois.json` contains no AOIs, so `aoi_metrics.csv` has 0 rows (correct) |

| suite | command | result |
|---|---|---|
| full suite, Neon Player env | `../neon-player-6.1.1/.venv/bin/python -m pytest` | **125 passed** (4 min 36 s) |
| full suite, project `.venv` | `pytest` | 107 passed, 2 skipped (plugin tests: no Neon Player; interaction test: no Qt WebEngine - both expected) |
| study tests alone | `pytest tests/test_study.py` | 13 passed (34 s; 30 s of it generating and processing the study) |

Checked later by the user (1n): Pupil Cloud downloads made by Pupil Cloud itself, batch on real recordings, the
study report. Not checked: large studies (memory is bounded by design - combined CSVs are streamed in chunks, one recording in
memory at a time - but not measured beyond these recordings); a
`participants.csv` saved by Excel with `;` separators (not supported: comma-separated only).
The user's batch run and study report check on real recordings: section 1n (2026-11-29).

## 1k. Faster screening (development plan 3, 2026-11-27)

Changes (`src/nrim/batch.py`, `localization.py`, `cli.py`; definitions in `docs/output_format.md`,
section "Screening"): `nrim screen` is **fast by default**: *coarse-to-fine* (every 12th frame with
every image, then every 3rd frame within 12 frames of each frame where an image was found or nearly
found, >= 8 inliers, for that image, until no new ones; `--coarse-step`, `--near-hit`) and feature
matching by **one matrix product** (`FrameLocalizer(blas=True)`: the brute-force matches up to
floating-point rounding). `--exhaustive` turns every speed-up off (v0.4 behaviour, identical CSVs);
`--skip-unworn` is opt-in. Frames never compared with an image are *not analysed* (own column), never
"not found"; the fast mode's summary has explicit denominators and the report header states the mode.
`nrim batch`, `pipeline.localize_frames` and the plugin are unchanged. Benchmark script:
`benchmarks/screening_benchmark.py` (`decode`, `run`, `votes`, `simulate`, `compare`; outputs in the
git-ignored `results/screening_bench/`).

**Test data.** The full-length p004 acceptance run of the plan was replaced by a **slice of p004**:
`--start-ns 1794392925896409559 --end-ns 1794393127465393559` = scene frames 5970-10650
(04:17.2-07:38.7, 3 min 22 s, 4,681 frames; 1,561 grid frames at every 3rd frame, same grid as the
2026-11-19 run), all 40 images of `../reference studies/p004_references`. It contains 5 of the 9 images
found on 2026-11-19, in 34 image x frame pairs: ...764 (8 frames), ...778 (2), ...759 (8), ...756 (12),
...755 (4); not in it: ...783, ...785, ...757, ...690. Development data: `../reference studies/cat_study`
with `cat.jpg` (one image; cannot judge pre-selection). Recordings were only read (check at the end).

**Machine and protocol.** Apple M3 Pro, 11 cores (5 performance + 6 efficiency), 18 GB, on mains
power; Python 3.13.3, OpenCV 5.1.0, NumPy 2.5.5 (Accelerate BLAS); nrim 0.4.0 (baseline: commit
f24c70f, a frozen copy; all other runs: f24c70f + this change); `--workers 8`; one job at a time. The
user's desktop applications stayed open (browser, Finder: about one core; load average 4-20 during the
runs). Time = `screening_seconds` (frame analysis incl. decoding) and wall time of the whole call.

**Lower bound and baseline.** Decoding the slice exactly as the screening reads it (4,681 frames, every
3rd converted to grey), no matching: **2.8 s**. Baseline (v0.4.0 code, step 3, scale 0.5):
**1,478.6 s** screening (24.6 min), wall 1,480.8 s = 0.95 s per grid frame (2026-11-19: 1.14 s per
analysed frame, v0.3.0). Profile of single frames: matching is ~99 % of the time (3.9-6.4 s per frame
on one core for 40 images; SIFT 70-90 ms; homography estimation 27 ms). The baseline equals the
2026-11-19 file restricted to frames 5970-10650: the same 34 pairs with the same inliers, no difference.

**Candidates, each alone and combined** (slice, against the baseline; pairs = image x grid frame;
"found pairs" of 34, "images" of 5; homography difference = largest distance of the 4 projected image
corners on the shared found pairs):

| variant | screening [s] | wall [s] | speed-up | found pairs kept | images | new on grid | homography diff [px] | pairs compared | frames with SIFT |
|---|---|---|---|---|---|---|---|---|---|
| baseline (v0.4.0) | 1,478.6 | 1,480.8 | 1.00x | 34 | 5 | - | - | 62,440 (100 %) | 1,561 |
| 1 coarse-to-fine (coarse step 12, near hit 8), brute force | 418.0 | 420.4 | 3.54x | 33 (lost ...764 at 6111, 31 inliers) | 5 | 0 | 0.000 | 15,844 (25.4 %) | 532 |
| 2 pre-selection (8 of 40 images per frame), brute force | 342.1 | 344.5 | 4.32x | 33 (lost ...764 at 6189, 32 inliers) | 5 | 0 | 0.000 | 12,488 (20.0 %) | 1,561 |
| 3 matching by matrix product | 145.6 | 147.9 | 10.16x | 34 | 5 | 0 | 0.000 | 62,440 | 1,561 |
| 4 skip unworn, brute force | 1,430.4 | 1,432.6 | 1.03x (noise: 0 frames skipped) | 34 | 5 | 0 | 0.000 | 62,440 | 1,561 |
| `--exhaustive`, new code | 1,524.3 | 1,526.5 | 0.97x | 34 | 5 | 0 | 0.000 | 62,440 | 1,561 |
| **1 + 3 = new default**, run 1 | **50.2** | 52.7 | **29.45x** | 33 (6111) | 5 | 0 | 0.000 | 15,844 (25.4 %) | 532 |
| **1 + 3 = new default**, run 2 | **48.5** | 50.8 | **30.49x** | 33 (6111) | 5 | 0 | 0.000 | 15,844 | 532 |
| 2 + 3 | 61.9 | 64.4 | 23.89x | 33 (6189) | 5 | 0 | 0.000 | 12,488 | 1,561 |
| 1 + 2 + 3 | 25.8 | 28.0 | 57.31x | **29 (85.3 %)**: ...764 at 5979, 6111, 6216, 6219, 6225 | 5 | 0 | 0.000 | 3,291 | 491 |

* **1 coarse-to-fine: kept.** The one lost pair is an isolated detection: ...764 at frame 6111 has 31
  inliers, the grid frames next to it 0 and 6, both coarse frames around it (6102, 6114) 6. Even a
  coarse step of 6 or 9 loses it (replay, see below).
* **2 pre-selection: measured, not kept** (accepted by the user, 2026-11-27).
  Votes: every scene feature whose nearest neighbour among
  every 8th feature of all 40 images passes the ratio test votes for that image; the 8 images with most
  votes are compared (8 = the smallest number that kept all but one found pair in the replay). Alone it
  pays off (4.3x, one pair lost), but it ranks *nearly found* images poorly (113 near-hit pairs: only 77
  among the 8 with most votes, worst rank 38 of 40), so on top of coarse-to-fine the coarse pass misses
  their seeds: 5 pairs lost at every k from 2 to 10 (replay; measured for k = 8), failing acceptance 2.
  As an alternative to coarse-to-fine (2 + 3) it is slower than 1 + 3 and loses as much. Its code was
  removed; the replay can be re-run (`votes`, `simulate`). The synthetic test "pre-selection keeps the
  present reference among 40" passed (8 of 40, matrix-product matching) and was removed with the code.
* **3 matching by matrix product: kept.** With unit-length RootSIFT descriptors the squared distance is
  2 - 2 x dot product, so one matrix product (Apple's Accelerate BLAS through NumPy) gives every
  distance; ratio test and mutual check as before. On all 62,440 pairs: every status identical; 9 pairs
  (0.014 %) differ by 1-6 inliers, all noise pairs with at most 6 inliers (floating-point rounding flips
  a ratio test right at 0.8); no found pair, no near hit (>= 8) changed. FLANN (the plan's suggestion)
  was tried first on 6 frames x 40 images: only ~3x faster and +-9 inliers, losing a borderline frame
  (27 -> 23 inliers), so not pursued. Fewer scene keypoints were not tried (they cost borderline frames
  by design, and matching was no longer the bottleneck).
* **4 skip unworn: kept opt-in as specified, although it does not reach 1.2x** (confirmed by the user,
  2026-11-27). The headset was
  worn throughout the slice (0 of 40,274 gaze samples with worn < 0.5), so nothing is skipped (0 of
  1,561 frames) and the run repeats the baseline's work; its 1.03x is run-to-run noise (three
  brute-force runs with identical work took 1,430-1,524 s, +-3 %). On cat_study (5.3 % of samples
  unworn): 59 of 1,687 grid frames skipped (3.5 %), 1.07x. Its gain equals the share of frames with the
  headset off. Blinks
  were not included: 6.0 % of the slice's samples, so at most 1.06x, and frames in blinks still show the
  images (skipping them would lose detections).

**How the near-hit threshold was chosen** (`simulate`: the baseline's own results replayed through the
screening's scheduler `_coarse_to_fine`; the replay predicted every measured result above exactly). The
62,406 not-found pairs of the slice have median 4 inliers, 90th percentile 6, 99th 7, 99.9th 10, max 29.
**8 is the smallest threshold that fewer than 1 % of them reach** (0.18 %; 7: 1.32 %):

| near hit (inliers) | not-found pairs reaching it | pairs compared | frames with SIFT | found pairs lost (coarse step 12) |
|---|---|---|---|---|
| 6 | 10.21 % | 41.9 % | 1,558 | 0 |
| 7 | 1.32 % | 27.0 % | 1,049 | 1 (...764 at 6111) |
| **8** | **0.18 %** | **25.4 %** | **532** | **1 (...764 at 6111)** |
| 9 | 0.13 % | 25.3 % | 474 | 4 |
| 10 | 0.10 % | 25.3 % | 462 | 5 |
| 15 | 0.04 % | 25.2 % | 436 | 9 (incl. both frames of ...778) |
| 19 | 0.03 % | 25.1 % | 430 | 12 |

Coarse step 6 or 9 with near hit 8 also loses 6111 (50.2 % / 33.6 % of the pairs compared). The threshold
was chosen on the same slice that is used for acceptance (only one labelled data set exists).
**Guarantee of coarse-to-fine:** any visibility of at least 12 consecutive frames (0.52 s at p004's
23.2 fps, 0.4 s at 30 fps) contains a coarse frame; the image is analysed on every grid frame around it
if that coarse frame finds or nearly finds it. Shorter visibility, or a single detection whose
neighbouring coarse frames see < 8 consistent matches (6111 above), can be missed.

**Acceptance (new default = 1 + 3, against the slice baseline):**

1. Speed: **29.45x and 30.49x** (`screening_seconds` 50.2 and 48.5 s vs. 1,478.6 s; wall 28.1x and
   29.2x). Required >= 4x: **met**.
2. Found frames: **33 of 34 pairs (97.1 %)** on the baseline's grid frames; lost: ...764 at frame 6111
   (baseline 31 inliers; not analysed). Required >= 95 % (at most 1 lost): **met**.
3. Images: **all 5** found: **met**.
4. New detections on the baseline grid: **none**. Frames found off the grid: none (refinement uses the
   same grid), so there was nothing to inspect: **met**.
5. Same answer on shared frames: homography difference on all 33 shared pairs **0.000 px** (median and
   max): **met**.
6. Per image (baseline | new): identical except ...764 (one frame fewer). Fixations on image equal, gaze
   samples on image identical (0.0 % change); gaze sync stays "nearest grid frame within 85 ms" (the
   step-3 tolerance; not mapped if that frame was not analysed): **met**.

   | image | frames found | first seen | last seen | visible [s] | gaze samples on image | fixations on image |
   |---|---|---|---|---|---|---|
   | ...755 | 4 \| 4 | 07:34.2 \| 07:34.2 | 07:34.7 \| 07:34.7 | 0.5 \| 0.5 | 0 \| 0 | 0 \| 0 |
   | ...756 | 12 \| 12 | 07:30.8 \| 07:30.8 | 07:33.0 \| 07:33.0 | 2.2 \| 2.2 | 241 \| 241 | 4 \| 4 |
   | ...759 | 8 \| 8 | 07:30.3 \| 07:30.3 | 07:32.3 \| 07:32.3 | 1.9 \| 1.9 | 185 \| 185 | 6 \| 6 |
   | ...764 | 8 \| 7 | 04:17.5 \| 04:17.5 | 04:28.3 \| 04:28.3 | 2.1 \| 1.9 | 70 \| 70 | 3 \| 3 |
   | ...778 | 2 \| 2 | 06:52.5 \| 06:52.5 | 06:52.7 \| 06:52.7 | 0.3 \| 0.3 | 51 \| 51 | 2 \| 2 |

7. Synthetic recording (`tests/test_batch.py`: the test recording with 40 images, the present one and 39
   absent): present image found in 34 of 40 grid frames in both modes, the 39 others never. Screening
   gaze error vs. ground truth, new default = exhaustive = v0.4.0: **median 13.49 px, p95 39.90 px**
   (OpenCV 5.1; 13.36 / 38.10 px with OpenCV 4.13). **Not met as written:** the documented "today"
   (median 8.9 px, p95 28 px; v0.3.0 on another machine) is not reproduced by the unchanged v0.4.0 code on
   this recording (above) nor on the 8-s benchmark recording (7.71 / 20.22 px). No threshold was
   changed in its place: the test now requires the new default to be within 10 % of the exhaustive mode
   (= v0.4.0, golden test) on the same data, and the two are identical. Accepted by the user (2026-11-27).
8. Projection to the whole p004 (**estimate**): per grid frame in the reference-free part of the slice
   (frames 6300-9450: 28.3 s for 1,051 grid frames) 0.0269 s x 10,216 grid frames = 275 s; plus the
   refinement around the 60 found pairs of 2026-11-19 (slice: 6.0 s for 34 pairs) ~11 s; plus decoding in
   the refinement rounds (each decodes its whole span, ~12 s per round on 21 min, ~6 rounds) ~70 s:
   **about 6 min instead of 3 h 13 min** (~32x). Measured afterwards (below): 5.5 min.

**Extra check: the whole p004 recording** in the new default mode (not part of the slice protocol; the
reference is the 2026-11-19 file of v0.3.0, which equals v0.4.0 on the slice): **331.7 s (5.5 min)**
screening, wall 334.7 s, vs. 3 h 13 min (11,603 s) = 35x. **All 9 images found**, 59 of 60 pairs (98.3 %);
the only lost pair is again ...764 at 6111; no new pairs; inliers identical on the 59 shared pairs;
per image identical gaze samples and fixations (...764: 9 -> 8 frames, visible 2.2 -> 2.1 s). The
single-frame ...757 (25 inliers) and the two-frame ...690 were found. 3,128 of 10,216 grid frames were
analysed; the refinement rounds 3-6 took ~13 s each for 2-10 frames (decoding their whole span; marked
as a shortcut in `batch.py`). Re-run with the final code through the CLI (`nrim screen ... --workers 8`,
default options): the three CSVs byte-identical, 5.6 min; the report text differs only in the run time and
the footer wording.

**cat_study (development data, one image, 1,687 grid frames, whole recording):** baseline 53.0 s;
coarse-to-fine 23.6 s (2.25x); matrix product 26.4 s (2.01x); skip unworn 49.7 s (1.07x, 59 frames
skipped, none with the cat); new default 13.8 s (3.84x). Every variant: 126 of 126 found frames,
homography difference 0.000 px, identical per-image summary (01:45.5-02:35.4, 13.6 s visible, 2,284 gaze
samples, 47 fixations). With one image SIFT detection weighs more, so the gains are smaller than with 40.

**Synthetic tests** (`tests/test_batch.py`, `tests/test_localization.py`):

| check | test | result |
|---|---|---|
| `--exhaustive` output = v0.4.0 | `test_exhaustive_output_equals_v040`: the three CSVs byte-for-byte against v0.4.0's output on the same synthetic recording, stored per OpenCV version (`tests/data/screen_v040/opencv-5.1`, `opencv-4.13`: the synthetic video and SIFT differ between versions; the path of the unreadable image is stored as `REFS`) | passed in both environments. Real data: `--exhaustive` with the new code on the slice (40 images) writes CSVs byte-identical to the v0.4.0 baseline's |
| short visibility, near hit | `test_coarse_to_fine_finds_short_visibility_via_near_hit` (scheduler with a table of results): an image found only in 2 grid frames between two coarse frames is found via the near hit at the coarse frame next to it; the region grows around new detections, for that image only; an image found in 2 grid frames with no (near) hit on its coarse frames is never analysed; no pair twice | passed |
| denominators | `test_unanalysed_frames_are_not_counted_as_not_found`: grid = analysed + not analysed for every image, `found [% of grid frames]` = found / grid, no `found [% of analysed frames]` in the fast mode, absent images have frames not analysed, report header without "every 3rd frame at" and with "not analysed"; the fast mode's found frames and gaze CSVs equal the exhaustive mode's on the synthetic recording | passed |
| skip unworn | `test_skip_unworn_skips_only_unworn_frames` (copy of the synthetic Cloud recording, headset off for 1 s): skipped frames lie in that second (bounds from the gaze-to-frame assignment), counted in `frames skipped (not worn)`, neither analysed nor not found; only found frames inside that second are missing | passed |
| acceptance 7 | `test_default_mode_with_40_references` | passed (see 7.) |
| CLI | `test_coarse_step_must_be_a_multiple_of_step` (`--coarse-step 10` with step 3: exit 2, nothing written) | passed |
| matrix-product matching | `test_blas_matching_equals_brute_force` (frontal, small/distant, background only): pairs, status, inliers and homography identical to brute force; `test_blas_matching_needs_root_sift` | passed; dropping the mutual check makes all three cases fail (checked) |

| suite | command | result |
|---|---|---|
| full suite, Neon Player env | `../neon-player-6.1.1/.venv/bin/python -m pytest` | **139 passed** (5 min 01 s; final code incl. the report layout) |
| full suite, project `.venv` | `pytest` | 121 passed, 2 skipped (plugin tests: no Neon Player; interaction test: no Qt WebEngine - both expected) (2 min 12 s; final code incl. the report layout) |

Recording folders unchanged: `cat_study` (44 files), the p004 recording (44 files, its `.neon_player/`
included) and `p004_references` (41 files) have the same file list, sizes and modification times after
all runs as before the first one; nothing in them is newer than the first snapshot.

**Report layout (2026-11-27, after the user viewed the p004 report in the browser):** the overview table
was cut off on the right (11 columns in the 1,180-px text column, scrolled sideways) and the header line was
hard to read. Changes in `report.html`: a table of facts at the top (recording, duration, images found as
"9 of 40", frames analysed, method, screening time); every section can be collapsed (`<details open>`: the
browser's arrow next to the heading; also *How to read this*, now a bulleted list); the overview table may
be wider than the text column (up to 1,600 px; its headers wrap in narrow windows); under *Settings* a FAQ of
terminal commands with this run's paths (how to run them, `nrim map` / `--full`, `--exhaustive` on the
same frames and window, `check-references`, `--start-event` / `--start-ns`, `--skip-unworn`, `--workers` /
`--step`, where the CSVs are explained).

| check | test / method | result |
|---|---|---|
| table of facts | `test_report_header_is_a_table_of_facts` (fast and exhaustive mode) | passed; failed before the change |
| collapsible sections | `test_report_sections_can_be_collapsed` | passed; failed before the change |
| FAQ | `test_report_settings_explain_terminal_commands` (paths of this run; the exhaustive mode's FAQ does not offer `--exhaustive`); `test_report_suggests_the_exhaustive_run_on_the_same_frames` (`--step 6` and the window carried over) | passed; the first failed before the change, the second when the carry-over was removed (checked) |
| table fits the window | headless Chrome on the p004 report (40 images) and on cat_study, windows 1,024 / 1,280 / 1,440 / 1,920 / 2,440 px wide: sideways overflow of the table and of the page (`scrollWidth - clientWidth`) | 0 px at every width; the p004 table's natural width is 1,577 px (hence the 1,600-px cap); screenshots inspected (dark theme) |
| same results | p004 re-run with the new layout (CLI, default mode, 5.4 min) | the three CSVs byte-identical to the previous run; recording folders unchanged |

Not checked: the new report layout viewed by the user (the first fast-mode report was viewed in the
browser and led to the layout changes above); a recording with long unworn periods (none available: skip-unworn's benefit is not
measured where it would matter); other
machines - the matrix product's gain depends on the BLAS (Apple Accelerate here; untested with OpenBLAS
on Linux/Windows); `--full` together with the fast mode on real data. Not done (follow-ups): the same
matrix-product matching for `nrim map` / `batch` (out of scope here); decoding only around the
frames a refinement round needs; candidate 5 (plugin button "Screen folder of images") deferred.

## 1l. Filling gaps during head movement (development plan 6, 2026-11-27)

Changes: new `src/nrim/tracking.py` (method: `docs/method.md` 2b); `TrackingConfig` in `config.py` (section
`tracking` of the config file, **off by default**); status `tracked` (`localization.py`) used for mapping like
`localized` (`mapping.py`: column `mapped via tracked frame` in `gaze_mapped.csv`, `tracked gaze samples` in
`fixations_mapped.csv`); tracking columns in `frame_localizations.csv`, summary keys, data dictionary rows
(`schema.py`), amber tracked frames in `report.html` (timeline and numbers) and in the validation views
(`validation.py`; `nrim frame` shows frames as exported); `nrim map --tracking`, `nrim batch --tracking`,
`nrim config` lists the section; plugin setting *Fill gaps* with its "?" text (`help_texts.py` =
`docs/plugin_help.md`). `synthetic.py`: `Scenario.head_turns` (quick head turns; empty by default, so every existing
synthetic recording is unchanged). `benchmarks/run_benchmarks.py`: scenarios `head_turns`, `strong_blur`,
`occluder_turns`, options `--tracking` and `--bonus`. Every column and status: `docs/output_format.md`, section
"Filling gaps by tracking".

**Machine and protocol.** Apple M3 Pro (11 cores), Python 3.13.3, OpenCV 5.1.0, NumPy 2.5.5; `--workers 8`; one job at
a time. Synthetic data: `python benchmarks/run_benchmarks.py --out benchmark_runs --tracking` (14 scenarios, 6-8 s,
exact ground truth; outputs in the git-ignored `benchmark_runs/`, tables copied to `benchmarks/results/`). Real data:
`../reference studies/cat_study` with `cat.jpg` (read only; snapshot check at the end). Errors in **reference px**
(the unit of every gaze tolerance; the synthetic poster: 1200 px = 42 cm) unless marked *scene px*.

**Design measurements** (why the method deviates from the plan's wording; `docs/method.md` 2b):

1. *Points to track: the frames' SIFT inliers (plan) vs corners on the reference.* The localized frames next to a gap
   are borderline detections. cat_study (frames 4085-4600, 7 gaps, 5 of them <= 10 frames): the 10 localized frames
   bordering the 5 short gaps had **25-45 inliers**. Tracked from their inliers, 3 of the 5 gaps fell below 25 points
   (`tracking_too_few_points` / `tracking_forward_backward_error`), although the forward-backward errors were
   only 0.002-0.2 px (sharp frames); the other 2 had 26-33 points. Corners (Shi-Tomasi, up to 1,000, >= 10 px inside
   the projected outline, reference positions from the frame's homography): **92-800 points**, forward-backward error
   0.005-0.17 px, no gap lost its points. Synthetic strong blur (a 4-s exploration recording, 4 gaps): with the
   inliers, 3 of the 4 gaps lost their points within 2 frames in one direction, with corners 1 of 4. Kept: corners (cheaper too: no second SIFT detection).
2. *Where the two directions are compared: over the whole visible reference vs at the tracked points.* On cat_study the
   localizations' inliers covered only **7-21 %** of the reference (visible: 82-91 %). For 23 pairs of consecutive
   localized frames (4276-4299), a one-frame track and the next frame's own localization agree at that localization's
   inliers to a median of 0.24-2.40 px (its own inlier residual: 1.2-1.8 px), but over the visible image to a median of
   0.66-11.9 px, max 2.2-40.8 px (*scene px*): outside the covered part every estimate extrapolates. Kept: compare at the
   reference positions of the tracked points.
3. *Unit and threshold of the agreement.* First default: 1 *scene px*. Benchmark run 1 (all 14 scenarios): **2 frames
   tracked** (far_small frame 65, disagreement 0.64 scene px; head_turns frame 161, 0.95), errors of the tracked frames
   (median over the visible reference) **2.61 and 1.82 px**, max 6.40 / 6.87 px; gaze through them 4 + 7 samples, median
   5.44 / 7.76 px, max 5.56 / 9.93 px - **fails the tolerance (median <= 1 px)**. The same samples mapped with the *true*
   homography in those frames: median 3.78 / 7.90 px, max 4.97 / 10.16 px - in head_turns the gaze error is entirely
   synchronisation (fast turn between two frames), in far_small tracking added ~1.7 px. Why the far frame passed:
   at 2.2-3.5 m one scene px is several reference px. **Tightened** (acceptance 1): the agreement is measured in
   reference px (a scene point mapped to the reference by both homographies) with `max_disagreement_px = 2`. All
   settings tried on the 14 recordings: 1 scene px: 2 frames (above); 0.5 or 0.25 scene px, or 3, 2, 1, 0.5 reference
   px: **0 frames**. In gaps made on purpose in sharp frames (their localizations removed; a 10-frame gap included) the
   chosen default tracks every frame and the tracked frames are as accurate as the removed localizations:

   | recording, gap (frames) | disagreement [ref px] | tracked: median error [ref px] | removed localization | with 2 ref px |
   |---|---|---|---|---|
   | e2e 45-48 | 0.55-0.59 | 0.19-0.29 | 0.17-0.42 | tracked |
   | e2e 100-101 | 1.15-1.18 | 0.19-0.36 | 0.16-0.28 | tracked |
   | e2e 70-75 (occluder in front) | 3.6-20.3 | 0.36-2.49 | 0.24-0.92 | rejected |
   | baseline 30-33 | 0.61-0.63 | 0.25-0.31 | 0.24-0.34 | tracked |
   | baseline 100-109 (10 frames) | 1.62 | 0.19-0.53 | 0.13-0.33 | tracked |
   | baseline 200 | 1.02 | 0.22 | 0.50 | tracked |
   | fast_motion 30-33 | 1.53-1.71 | 0.82-1.21 | 0.63-1.00 | tracked |
   | fast_motion 100-109 (10 frames) | 4.04-4.42 | 0.28-0.96 | 0.21-0.88 | rejected |
   | fast_motion 200 | 1.20 | 0.67 | 0.60 | tracked |

   On cat_study the 5 short real gaps disagree by **38, 357, 39, 257 and 242 reference px** (2.5-59 scene px): the
   localized frames on the two sides of each gap do not agree with each other (frame-to-frame jumps of the
   localizations around 2:19-2:22, with 25-45 inliers), so none can be bridged.

**Acceptance 1 - synthetic benchmark** (final default; `benchmarks/results/tracking_results.md`, first default:
`tracking_results_scene1px.md`). New scenarios: `head_turns` (6 quick head turns of 10-15 deg in 0.12-0.25 s, 8 ms
exposure), `strong_blur` (the same turns, 20 ms exposure, twice the head motion), `occluder_turns` (turns while a hand
is in front, 12 ms); plus the existing fast motion, look-away, occlusion and negative control. "localized" = of the
frames with >= 50 % of the reference visible; the localizations are the same in both runs (one cache).

| scenario | gaps | > 10 frames | frames tracked | localized [%] | with tracking [%] | gaze mapped [%] (with tracking) | rejected (frames per reason) |
|---|---|---|---|---|---|---|---|
| baseline, fast_motion, occlusion, parallax, noise_exposure | 0 | 0 | 0 | 100.0 | 100.0 | 94.9 (94.9) | - |
| far_small | 1 | 0 | 0 | 99.6 | 99.6 | 94.1 (94.1) | sides disagree 1 |
| oblique | 4 | 0 | 0 | 90.4 | 90.4 | 84.2 (84.2) | sides disagree 23 |
| look_away | 3 | 2 | 0 | 83.8 | 83.8 | 63.9 (63.9) | gap too long 69, forward-backward 6 |
| head_turns | 3 | 0 | 0 | 97.9 | 97.9 | 91.7 (91.7) | sides disagree 5 |
| strong_blur | 6 | 0 | 0 | 90.8 | 90.8 | 83.7 (83.7) | sides disagree 10, forward-backward 7, too few points 5 |
| occluder_turns | 5 | 0 | 0 | 91.2 | 91.2 | 84.5 (84.5) | too few points 9, forward-backward 7, sides disagree 5 |
| low_texture, repetitive, negative_control | 0 | 0 | 0 | 0 / - | 0 / - | 0.0 (0.0) | - |

* **Coverage gain: none** - every gap of the benchmark was rejected with a reason; the error of the tracked frames is
  therefore not defined for the final default. With the first default (1 scene px) 2 frames were tracked (far_small,
  head_turns: +0.4 percentage points each) with 1.82 and 2.61 px median error over the visible reference (max 6.87 px)
  and 5.44 / 7.76 px median gaze error through them (max 9.93 px): **the tolerance (median <= 1 px) was not met, so the
  default was tightened**: agreement measured in reference px, `max_disagreement_px = 2` (design measurement 3 above).
  Every other setting of the agreement that was tried tracks nothing either.
* Where tracking can be accurate - gaps in sharp frames, made on purpose - the final default tracks them with the
  accuracy of the localizations (table above; `test_gap_filled_as_accurately_as_localized`: median <= 1 px per frame,
  and at most 0.5 px worse than the frame's own removed localization).
* The gaze error of samples next to such gaps is dominated by synchronisation: in head_turns even the localized frames
  give up to 29.4 px (level 5), and with the *true* homography in the tracked frame the gaze through it was 7.90 px
  (median). The 20-px "no error above" rule is not met by localized frames during quick head turns either.

**Acceptance 2 - no tracked frames during look-away or without the reference:** 0 of 0 in every scenario (both
defaults): look-away periods are gaps longer than 10 frames (69 frames, `tracking_gap_too_long`) or rejected (6 frames
at their edges, `tracking_forward_backward_error`); the negative control has no localized frame, hence no gap. Tests:
`test_gap_filled_as_accurately_as_localized` (e2e look-away), `test_negative_control_has_no_tracked_frames`.

**Acceptance 3 - off = unchanged:** `test_outputs_without_tracking_equal_v040` compares SHA-256 digests of every file of
two exports (the e2e recording with default settings incl. `validation.mp4` and the localization cache, and an AOI-grid
run at frame step 2) with digests made by the committed v0.4.0 code (commit 6c0cc32, extracted with `git archive`;
`tests/data/tracking_off_v040/opencv-5.1.json`, `opencv-4.13.json`; each made twice, identical): **all files
byte-identical** in both environments - `summary.json` and `report.html` apart from the creation time, run times and
absolute paths, which differ between any two runs. How it stays identical: the `tracking` section of the settings is
left out of `summary.json` while tracking is off, the data dictionary and the report get their tracking rows only with
tracking (placeholders in the report template, filled only then), and the detection code is untouched. Mutation
checks: always writing the `tracking` section makes the test fail on `summary.json`; disabling the agreement check makes
`test_inconsistent_or_long_gaps_are_rejected_with_reasons` fail.

**Acceptance 4 (bonus) - tracking into the frames skipped at levels 2 and 3** (measurement only: `track_gaps(...,
fill_skipped=True)`, not offered by the CLI or the plugin; no level default changed; `benchmarks/results/tracking_levels.md`,
gaze error on the reference [ref px], median / p95, speed relative to level 5 on the same machine, 8 workers):

| recording | level 5 | level 3 | level 3 + tracking | level 2 | level 2 + tracking |
|---|---|---|---|---|---|
| baseline | 0.23 / 1.12, 1x | 0.42 / 1.64, 2.9x | 0.28 / 1.58, 1.6x (112 frames tracked) | 0.83 / 2.22, 4.5x | 0.31 / 1.63, 2.0x (148) |
| fast_motion | 0.65 / 1.49, 1x | 1.71 / 4.27, 3.1x | 0.76 / 2.91, 1.6x (84) | 3.39 / 9.31, 4.6x | 0.92 / 7.59, 2.1x (98) |
| far_small | 0.90 / 3.52, 1x | 1.72 / 3.64, 3.1x | 1.59 / 3.64, 1.8x (11) | 2.40 / 5.72, 4.7x | 2.21 / 5.69, 2.3x (6) |
| head_turns | 0.32 / 5.60, 1x | 0.70 / 17.8, 3.4x | 0.41 / 9.97, 1.8x (106) | 1.34 / 40.3, 5.1x | 0.43 / 32.5, 2.0x (136) |

Answer: the **median** comes close to level 5 in the three recordings with a near target (level 3 + tracking: +0.04,
+0.10, +0.09 px above level 5; level 2 + tracking: +0.08, +0.26, +0.12 px; without tracking +0.19 to +2.73 px) at
1.6-2.3x the speed of level 5 (instead of 2.9-5.1x without tracking); the **95th percentile does not** in fast motion (level 2: 7.59 vs 1.49 px),
because tracking is rejected in the blurred frames, and distant targets gain little (their loss comes from the 75 %
resolution: gaze mapped 83 % vs 94 %). Tracking ran single-threaded (2.2-3.7 s per 8-s recording); a level "2 or 3 +
tracking" would be a new setting - not added (to decide).

**Acceptance 6 - real recording** (`cat_study`, window 1:40-2:45 = `--start-ns 1795085885276000000 --end-ns
1795085950276000000`, level 5, `--workers 8`; the second run reused the first run's localizations):

| | frames localized (of 1,953) | gaze samples mapped (of 12,988) | frames tracked | time |
|---|---|---|---|---|
| without tracking | 416 (21.3 %) | 2,679 (20.6 %) | - | 245 s |
| with tracking (default) | 416 (21.3 %) | 2,679 (20.6 %) | 0 | 15 s (localizations from the cache; tracking 0.7 s) |

13 gaps between localized frames: 4 longer than 10 frames (1,074 frames), 9 short ones (27 frames, at 1:47.0, 1:47.6,
2:21.0, 2:22.8, 2:23.2, 2:35.7, 2:36.8, 2:36.9, 2:37.1) all `tracking_sides_disagree`: the localized frames on the
two sides of each gap disagree by **21-1,431 reference px** (cat.jpg is 2,092 px wide). Gaze rows identical with and
without tracking. Inspection run with the agreement check switched off (`max_disagreement_px: 100000`, for viewing
only): all 27 frames "tracked" (22.7 % with tracking, 239 gaze samples through them); in the validation views frame
4620 (1,431 px) shows the cushion held and bent by a person with the outline clearly off, 4233 (359 px) a small,
blurred, partly covered cushion with a skewed outline, 4179 (62 px) an outline roughly on a distant cushion - none a
measurement, as the default decided. The recording folder was only read (snapshot check at the end of this section).

**Tests** (`tests/test_tracking.py` unless named):

| check | test | result |
|---|---|---|
| off = v0.4.0, byte for byte | `test_outputs_without_tracking_equal_v040` | passed (OpenCV 5.1 and 4.13) |
| off by default; config file; `nrim config` lists it | `test_config_off_by_default`, `tests/test_cli.py::test_config_command_roundtrip` | passed |
| gaps: both sides localized, inside the range, skipped-only runs ignored | `test_find_gaps` | passed |
| accuracy in a gap of sharp frames, nearer side, values of the checks, never in the look-away | `test_gap_filled_as_accurately_as_localized` | passed |
| inconsistent side (3 scene px off) -> `tracking_sides_disagree`; too long -> `tracking_gap_too_long`, no values | `test_inconsistent_or_long_gaps_are_rejected_with_reasons` | passed; fails with the agreement check disabled (checked) |
| mapping through tracked frames and the flag (interpolate, nearest); no column without tracking | `test_tracked_frames_are_mapped_and_marked` | passed |
| export: statuses, columns documented, rows without tracked frames equal to the run without tracking, gaze through tracked frames within the tolerance, fixation counts, summary keys, video with every frame | `test_export_with_tracking` | passed |
| report: amber frames and rows; numbers in headless Chrome equal summary.json | `test_report_shows_tracked_frames`, `test_report_tracked_numbers_equal_csv` | passed |
| CLI `map --tracking`; `nrim frame` shows a tracked frame in amber | `test_cli_tracking_and_frame_command` | passed |
| negative control | `test_negative_control_has_no_tracked_frames` | passed |
| `nrim batch --tracking` passes the setting to the study | `test_batch_tracking_flag` | passed |
| plugin: *Fill gaps* with "?" (17 controls), export with it on in Neon Player's `--job` mode, cache unchanged | `tests/test_plugin.py` | passed (Neon Player env): every control has its "?", the panel shows nothing truncated; the export with *Fill gaps* on writes `config.tracking`, the tracking columns and the "Fill gaps:" line of the status message; the plugin's localization cache stays byte-identical |

| suite | command | result |
|---|---|---|
| full suite, Neon Player env | `../neon-player-6.1.1/.venv/bin/python -m pytest` | **151 passed** (5 min 33 s) |
| full suite, project `.venv` | `pytest` | 133 passed, 2 skipped (plugin tests: no Neon Player; interaction test: no Qt WebEngine - both expected) (2 min 35 s) |

Recording folder unchanged: `cat_study` (incl. its `.neon_player/`), `cat.jpg` and `cat.aois.json` have the same 53
entries, sizes and modification times after all runs as before the first one.

Not checked: tracked-frame accuracy on real data (no ground truth; with the defaults nothing was tracked there); the
*Fill gaps* checkbox in the real Neon Player window (only offscreen and in `--job` mode); `nrim batch --tracking`
on a study (only that the flag reaches the study's settings; each recording is then mapped by the tested pipeline). Noticed, not changed: the report timeline's green and red frame colours are hard to tell
apart with red-green colour blindness (validator: deutan Delta E 4.1); changing them would change every existing
report, so it is left for a separate decision.

## 1m. Review and correction (development plan 5, 2026-11-28)

Design decided with the user before coding (2026-11-28, all eight recommendations accepted): fixation-only placements (its
gaze samples are never given the clicked point); log next to the reference image (`<image name>.corrections/<recording
id>.jsonl`, append-only, identified by recording id + reference SHA-256 + frame index/timestamp or fixation id/start); a
correction is applied only to the automatic result it was made on (else *re-check*); queue in tiers; actions accept / reject
frame(s) / place / cannot place / undo with fixed reasons + note; new columns only with a correction in effect; review in the
existing *Reference view*; reviewer's name in *File > Global settings*; second reviewer and Cohen's kappa later.

Changes: new `src/nrim/review.py` (log, `apply_corrections`, `review_queue`, `ReviewSession` without Qt); frame status
`rejected_in_review` (`localization.py`), mapping method `manual` and the table's `review` column (`mapping.py`);
`pipeline.map_recording` (the automatic result, shared by `run` and the plugin's review), `run(corrections="auto")`;
`corrections.csv`, review columns and descriptions (`schema.py`), `corrected` / `corrected fixations` (`aoi.py`), dashed
rings (`viz.py`), violet badge and rings (`validation.py`), placeholders filled only with corrections (`report.py`,
`report_template.html`); CLI `--no-corrections` (map, batch), `nrim map` prints the corrections, `nrim frame` shows
rejected frames and placed fixations as exported; batch: per-recording fingerprint includes the recording's logs. Plugin:
*Review* mode in the *Reference view* (list, scene crop, reasons, note, buttons, keys A / R / Shift+R / C / N / Shift+N /
, / . / Cmd+Z / F, click places, pinch / Cmd+scroll zoom), global setting *Reviewer*, "?" text *Review and corrections*
(`help_texts.py` = `docs/plugin_help.md`). Docs: `method.md` 6c, `output_format.md` "Review and corrections" and the column
tables, README.

**Acceptance** (plan item 5 plus the additions agreed in the questions):

| check | test | result |
|---|---|---|
| no log -> every output byte-identical to the current version (= nrim 0.4.0) | `tests/test_tracking.py::test_outputs_without_tracking_equal_v040` (unchanged digests) | passed, both environments |
| undo restores the original exactly: after placing, rejecting and accepting, then undoing all, every file (incl. report.html, figures, validation.mp4) byte-identical to the automatic export; only `corrections.csv` and `summary.json` `corrections` remain (audit trail) | `test_undo_restores_automatic_outputs` | passed |
| a fixation in a gap placed at its true position: fixation-based AOI metrics equal those of the fully localized recording; marked, automatic values kept, its samples never get the point | `test_place_fixation_in_gap_gives_ground_truth_aoi_metrics` | passed |
| rejecting a correct frame unmaps exactly the samples mapped through it; homography kept; cache unchanged; `nrim frame` shows it violet | `test_reject_frame_unmaps_exactly_its_samples` | passed |
| moving a mapped fixation: its own samples `rejected_in_review`, automatic position kept; validation view marks it | `test_move_fixation_rejects_its_samples` | passed |
| changed reference image / automatic result -> not applied, reported, item first in the list as *re-check* | `test_stale_corrections_are_not_applied` | passed |
| queue tiers 1-4, dispersion floor | `test_review_queue_tiers` | passed |
| log: latest action per item, undo brings the previous back, unreadable line refused, reviewer required | `test_log_effective_undo_and_validation`, `test_session_accept_frames_and_cannot_place` | passed |
| same log -> identical outputs from `nrim map` and `nrim batch`; `--no-corrections`; batch skips unchanged, re-runs a recording when its log changes; recordings only read | `test_map_and_batch_use_the_same_corrections` | passed |
| report: placed fixations and rejected frames; numbers in headless Chrome equal `summary.json`; a report without corrections has none of it | `test_report_marks_corrections` | passed |
| scripted Qt test of the Review panel: list grouped by tier, arrow keys, click = place, A, R and the reason menus (note), Cmd+Z, C, N / Shift+N, comma / period, Shift+R, Cmd+wheel zoom, - / Fit / +, F, the scene square, "?", *More* > fixation at the playhead, the frame's result in words, timeline row *Review* (markers, ring, tooltip, right-click); the log then applied by an export | `tests/test_plugin.py::test_review_panel` | passed (Neon Player env; also on the native macOS platform) |
| the plugin's review computes exactly what its Export computes; refuses while frames of the export window are not analysed | `tests/test_plugin.py::test_review_session_equals_export` | passed (Neon Player env) |
| Export in Neon Player's `--job` mode applies a log next to the image exactly as `nrim map` (gaze, fixations, frames, AOI metrics, corrections.csv byte-identical); plugin cache unchanged | `tests/test_plugin.py::test_headless_neon_player_jobs` (step 6) | passed (Neon Player env) |
| every new column documented | `test_place_fixation_in_gap...` (headers vs `data_dictionary(review=True)`), `docs/output_format.md` | passed |

Found on the way: (1) the first queue rule "dispersion > 2x the median" flagged 1-px fixations on synthetic data (median
0.3 px); a floor of 1 % of the image's long side was added (cat_study: 28 px, below 2x its median of 32 px, so its count is
unchanged). (2) With OpenCV 4.13 / that environment's pandas a homography read back from the cache CSV can differ by ~1 ulp
from the in-memory one: tests compare runs made from the same cache; the product compares with a tolerance (1e-6 px; relative
1e-9 for homographies), so a review made from the cache applies to an export without it.

**Real recording** (`cat_study`, window 1:40-2:45 = `--start-ns 1795085885276000000 --end-ns 1795085950276000000`, level 5,
localizations of a `nrim map` run in the scratch folder; the log in the scratch folder, not next to `cat.jpg`): the list has
**39 items** - tier 1: 20 (15 not localized, 5 partially mapped; all 9 fixations of the three gaps at frames 4184-4267), tier 2:
4, tier 3: 9, tier 4: 6 frame runs; building it 0.05 s, every action 0.05 s; an export with 6 frames rejected and one fixation
placed: 40 gaze samples unmapped, nothing not applied; after *revert all* the CSVs equal the automatic export. Recording
folder unchanged (53 entries, none modified on 2026-11-28; no `cat.corrections` folder).

| suite | command | result |
|---|---|---|
| full suite, project `.venv` | `pytest` | **143 passed**, 2 skipped (plugin tests: no Neon Player; interaction test: no Qt WebEngine - both expected) |
| full suite, Neon Player env | `../neon-player-6.1.1/.venv/bin/python -m pytest` | **164 passed** (5 min 39 s; after the crash fix below) |

**Crash fix (user's manual test, 2026-11-28):** pressing *Review* quit Neon Player (`EXC_BREAKPOINT`/SIGTRAP; macOS crash
report: `QGuiApplication::setOverrideCursor` -> `QImage::toCGImage` -> `CGImageCreate`). Cause: the plugin set
`Qt.WaitCursor` while building the list; with Neon Player's PySide 6.11 on macOS 27 creating that cursor kills the process
(reproduced in a 10-line script: `WaitCursor` exit 133, `CrossCursor` and `BusyCursor` fine). The offscreen tests cannot
see it. Fix: no wait cursor; the review panel shows "Preparing the review list..." instead. New test
`test_review_toggle_handler` runs the plugin's real handler (the Qt test used its own) and guards against the cursor. The
review tests also ran on the native macOS platform (`QT_QPA_PLATFORM=cocoa`): no crash; everything up to the first
key press passed (Review on, list, crop, zoom, click to place). Key shortcuts cannot be tested that way: a window started
from Terminal never becomes the active window, so window shortcuts do not fire (the AOI editor's older Delete-key test
fails there for the same reason).

**Review list fixes (user's manual test, 2026-11-28):** the "Why" text was cut by the row lines (Qt wraps long cell text
onto two lines in one-line rows) - the list no longer wraps (full text in the tooltip); arrow keys in the list moved the
selection without showing the item - the list now reacts to every change of the current row (click or keys), once per
change. `test_review_mode` (now `test_review_panel`) checks both (Down / Up: the item is shown and the video seeks exactly once each). Suites after
the fix: project `.venv` 143 passed, 2 skipped; Neon Player env 164 passed.

Not checked: the Review mode in the real Neon Player window with a person (only offscreen, scripted; the user's manual test
on cat_study and p004: done 2026-11-29, see *Manual test done* at the end of this section); trackpad pinch (only Cmd+wheel is scripted); the global
*Reviewer* setting being saved by Neon Player across sessions (it is set on the plugin's global properties; if Neon Player
does not save it, the name is asked again); p004 queue sizes (estimate only, from the screening); a study where reviewers
correct many recordings (batch re-runs only the changed ones, tested with one).

**Review panel and timeline row (user's choice after the manual test, 2026-11-28):** the user picked layout "A" (a panel
docked next to the video) with the timeline row of layout "D" from four variants on a design canvas. *Review* is now its
own button (two button rows; five in one row made the narrowest panel scroll sideways) instead of a mode of the AOI editor.
The panel is docked with Neon Player's own `main_window.add_dock` as a tab beside the plugin settings, floatable and
closable; Neon Player's settings dock has no title, so its tab is named "Plugins" while the Review tab exists (restored
when Review closes); without a main window (scripted use) it is a window of its own (`test_review_button_opens_docked_panel`, with a
stand-in main window built like Neon Player's). The timeline row draws one diamond per item in its tier's colour, filled
when done, a ring around the item shown, a tooltip, and *Review this item* on right-click (`test_review_panel`, on a
stand-in timeline that records the calls; Neon Player's `add_timeline_plot` / `register_data_point_action` read in
neon-player 6.1.1). Both new UI tests also passed on the native macOS platform (`QT_QPA_PLATFORM=cocoa`): no crash, and
the key presses worked there too. Rendered offscreen with cat_study (export window 1:40-2:45, a copy of the user's
correction log): 39 items, fixation 553 shown as placed (dashed violet ring), fixation 560 "Frame 4214: not found: 11 of
the 25 matching points needed. Found 1.1 s before and 0.2 s after." Suites: project `.venv` 143 passed, 2 skipped;
Neon Player env 164 passed. Not checked: the panel inside the real Neon Player window (docking, floating, the timeline
row's look) - the user's manual test.

**Review panel, user's edit of "Idea 1" (2026-11-28):** after two small redesigns on the design canvas the user edited
Idea 1 and asked for it. The panel now has no decision buttons and no reason or note fields: one line says what to do
(click the picture to place, C to leave a fixation unmapped; A / R / Shift+R for mapped fixations and frames), the
list is grouped by what to do (*Place by hand*, *Check the outline*, *Check the position*, *Check the frames*; *Re-check*
first, finished items in a folded *Done*), only the current item's group and groups the reviewer opened are open, and
the reasons are filled in (placed: *reference visible but not localized*, or *outline wrong* for a moved mapped
fixation; can't place: *cannot tell*; rejected: *outline wrong*). A and C go on to the next item still to do; N /
Shift+N follow the list order. Rarely needed actions (fixation at the playhead, revert all) are on the list's
right-click menu. `test_review_panel` covers all of it (groups, folding, filled-in reasons, keys, the right-click menu,
the timeline row); it also passed on the native macOS platform. Rendered offscreen with cat_study: *Place by hand* open
with 19 to do, rows in words ("picture not found for 1.5 s around it"). Suites: project `.venv` 143 passed, 2 skipped;
Neon Player env 164 passed.

**Feedback round after the manual test of Idea 1 (2026-11-29):**

* *Picture zoomed or empty, jumpy:* every item used to zoom 3x to its position; gaze mapped outside the picture (fixation
  554, 576) then showed an empty view. Now every new item shows the whole picture (zoom only by the reviewer); a ring
  outside the visible area is drawn smaller at the edge with an arrow towards it, and the hint says "It lies outside the
  picture"; a thin frame shows where the picture ends.
* *Check the frames:* the orange ring (gaze of the frame shown) gets a check mark (accept, = A) and a cross (reject these
  frames, = Shift+R; then the next item); a mapped fixation's blue ring gets the check mark; a click on the picture of a
  frames item places nothing and says why (its gaze is between fixations, `docs/method.md` 6c "Not offered"). Cause of the
  missing ring on frame 4623 (user screenshot): with Sync = Interpolate an isolated detection maps no gaze (the frames on
  both sides are needed: all 7 samples `bracket_not_localized`); the ring is now shown through that frame's own detection,
  marked "display only" in the AOI window's line; exports are unchanged. Rendered with cat_study: frame 4623's gaze (on a
  person's face in the video) lands in the leaves above the cat - the cross is the obvious answer.
* "?" of the panel starts with a table of all keys; plugin renamed **Reference Image Mapper 2D** (Neon Player stores plugin
  settings by class name, `app.py`, so the rename keeps them); start / stop / export are icon buttons (drawn in the button
  text colour; names kept for screen readers and tooltips), *Reference view* is **AOI**, *Review* is **Review fixations**,
  both equally wide.

Tests: `test_review_panel` (whole picture for every item, check mark click accepts and moves on, frames item with gaze far
outside: ring and both marks inside the view, cross rejects, click elsewhere logs nothing), `test_settings_panel_layout`
(icons, names, equal widths), `test_isolated_frame_gaze_shown_through_its_own_detection`. Suites: project `.venv` 143 passed, 2 skipped;
Neon Player env 165 passed. The four UI tests also passed twice on the native macOS platform (`QT_QPA_PLATFORM=cocoa`);
there they first failed twice in the test itself: QTest turns two quick clicks into a double-click (the clicks are now
spaced), and Qt's connect needs a weak-referenceable stand-in object.
Not checked: the look of the icons and marks in the real (dark) Neon Player window - the user's manual test.

**Second look in Neon Player (2026-11-29):** the check mark and cross on the picture hid behind the zoom buttons and the
scene square (user screenshot, frame 4654: ring at the top edge). They are now buttons at the right end of the selected
list row (that column was empty for items to do): check mark for a mapped fixation, check mark and cross for frames; only
the selected row has them (the old ones are hidden at once: Qt deletes removed row widgets only later, a render first
showed a stale check mark on fixation 576). AOI window: *Pointer* shows a mouse-pointer icon, *Delete* a bin (names kept
for screen readers and tooltips); *Grid*, *Import*, *Colour* without "...". On the native platform the Review "?" text
first needed a scroll bar (macOS fonts are wider than offscreen): shortened. Tests: `test_review_panel` (row buttons,
only on the selected row, cross rejects, check mark accepts), `test_aoi_editor` (icons, names). Suites: project `.venv`
143 passed, 2 skipped; Neon Player env 165 passed; the six UI tests passed on `QT_QPA_PLATFORM=cocoa`.

**Third look (2026-11-29):** the Review picture was washed out whenever the image had AOIs: the thin frame around the
picture was drawn with the brush the AOI labels left behind (white, 225/255 opaque), which filled the whole picture
(offscreen renders had no AOIs, so it was not seen). Fixed (no fill), and Review no longer draws AOIs at all (user: not
needed there; they are edited in the AOI window). A ring pushed to the edge could sit under the zoom buttons or the scene
square (frame 4654: gaze above the picture, right under "- Fit +"); edge rings now move to the nearest free place beside
them. Tests (`test_review_panel`): an AOI file next to the image is not shown, the picture's colours in the middle match
the image (mean of 40 x 40 px, also at Retina resolution on cocoa), gaze far off at three corners is drawn outside the
overlays and inside the view. Rendered with cat_study frame 4654: ring left of the zoom buttons, arrow up, cat in its own
colours. Suites: project `.venv` 143 passed, 2 skipped; Neon Player env 165 passed; six UI tests passed on cocoa.

**Manual test done (user, 2026-11-29):** the Review panel tested by the user in the real Neon Player window (macOS,
packaged Neon Player 6.1.1) after the third look: passed. This closes the pending manual test of plan item 5 and the
"Not checked" points above that waited for it (the panel docked and floating, the timeline row, icons and marks in the
dark window).

## 1n. Pilot release checks by the user (v0.9.0, 2026-11-29)

Done by the user on the real Mac (macOS, packaged Neon Player 6.1.1), with real Neon recordings. The
user's result files are not stored in the repository.

| check | result |
|---|---|
| validation on real data | passed: reference images that are 2D photos of flat stimuli and 2D photos of 3D objects (`cat.jpg`: a cat-shaped pillow); more stimulus types are to be validated in later versions |
| Pupil Cloud downloads | passed: `cat_study` and `p004` downloaded from Pupil Cloud itself, processed like the native recordings |
| batch processing | passed: `nrim batch` on real recordings with a folder of reference images |
| study report | passed: the study's `report.html` opened and checked (a self-contained HTML file; no browser-specific features) |
| Review panel (plan item 5) | passed: manual test in Neon Player (1m, *Manual test done*) |
| platform | macOS: supported (plugin in the packaged Neon Player 6.1.1, CLI). **Windows: untested.** |

Release: version 0.9.0 (`pyproject.toml`, `nrim.__version__`); the plugin zip is built with
`python tools/install_plugin.py --zip nrim_plugin.zip`. The version is part of the
localization cache key, so the first run after the update localizes again (once per recording x image).
The golden test of the 0.4.0 outputs (`test_outputs_without_tracking_equal_v040`) now treats the version string like
the creation time (`tests/conftest.py`, `output_digest`). Suites: project `.venv` 143 passed, 2 skipped; Neon Player env
165 passed.

## 1o. Rename to NRIM 2D (v0.9.1, 2026-12-04)

Requested by Pupil Labs in the review of the plugin-directory PR (pupil-labs/neon-player-plugins#4): the old
name was too close to Pupil Cloud's Reference Image Mapper. Now *NRIM 2D* (NRIM is Not a Reference Image
Mapper): plugin label and windows, CLI `nrim`, Python package `nrim`, plugin folder `nrim_plugin`, zip
`nrim_plugin.zip`, export subfolder `<export folder>/nrim/`, repository `a-solonskyi/nrim`. Kept on purpose:
the plugin class name `ReferenceImageMapperPlugin` (Neon Player keys plugin settings and the cache folder by
it) and the file tags `neon-rim AOIs` / `neon-rim corrections 1` (saved AOIs and corrections stay readable).
The golden digests of v0.4.0 (`tests/data/tracking_off_v040`) are compared with the new names
mapped back (`tests/conftest.py`, `old_names`).

Results: project `.venv` 142 passed, 2 skipped (`-m "not slow"`, before the digest fix 1 failed as
expected); Neon Player env, full `pytest`: **165 passed**. UI tests of `test_plugin.py` on
`QT_QPA_PLATFORM=cocoa`: no crash; 3 pixel/timing assertions fail (AOI label contrast, review panel, AOI
editor or status box), and the same 3 fail on the pre-rename commit b15bb62 - not caused by the rename,
not investigated further.

Screenshots `docs/images/neon_player_window.png` and `neon_player_settings_1x.png` re-rendered with the new
name: real Neon Player 6.1.1 window offscreen (1280 x 800, 1x), synthetic native recording (`nrim synth
--occluder`), plugin installed into a temporary HOME, localized with the `bg_localize` job; the scene video
painted through Neon Player's own `render_to` (a plain `grab()` leaves the OpenGL video black). These steps
are now `tools/render_screenshots.py` (needs the Neon Player env of 1b; checked by
`test_render_screenshots_tool`, slow).

## 2. Benchmark (synthetic recordings with exact ground truth)

`python benchmarks/run_benchmarks.py` - 6-8 s recordings, 1600 x 1200 scene video with Neon-like
lens distortion, 200 Hz gaze, reference 1200 x 1600 px (42 cm wide poster: 2.9 px/mm), default
settings. Full table: `benchmarks/results/benchmark_results.md`.

| scenario | localized (reference >= 50 % visible) | registration error of visible part, p95 [scene px] | frames > 10 scene px | gaze error median / p95 [ref px] | gaze mapped | false localizations |
|---|---|---|---|---|---|---|
| baseline | 100 % | 0.61 | 0 | 0.23 / 1.17 | 94.9 % | 0 |
| baseline, `sync=nearest` | 100 % | 0.61 | 0 | 2.65 / 7.32 | 96.1 % | 0 |
| baseline, half resolution | 100 % | 1.10 | 0 | 0.36 / 2.05 | 94.9 % | 0 |
| fast head motion + 10 ms exposure | 100 % | 1.35 | 0 | 0.64 / 1.64 | 94.9 % | 0 |
| far (2.2-3.5 m, poster ~8 deg wide) | 99.2 % | 1.17 | 0 | 0.84 / 4.01 | 93.3 % | 0 |
| oblique (up to 60 deg azimuth) | 90.8 % | 3.65 | 0 | 0.46 / 2.89 | 82.6 % | 0 |
| occluder in front (2 x 2 s) | 100 % | 0.82 | 0 | 0.23 / 0.73 | 94.9 % | 0 |
| look-away (2 periods) | 83.8 % | 0.69 | 0 | 0.30 / 0.81 | 63.9 % | 0 of 15 frames without reference |
| wall 30 cm behind the reference (parallax) | 100 % | 0.62 | 0 | 0.28 / 0.55 | 94.9 % | 0 |
| sensor noise, exposure changes, vignetting | 100 % | 0.68 | 0 | 0.24 / 0.68 | 94.9 % | 0 |
| low-texture reference | 0 % | - | - | - | 0 % | 0 |
| repetitive reference | 0 % | - | - | - | 0 % | 0 |
| negative control (no reference in scene) | - | - | - | - | 0 % | 0 of 180 frames |

* Gaze mapped < 100 % in all scenarios: samples before the first / after the last scene frame
  and next to non-localized frames are not mapped (by design, see `method.md` section 3).
* No mapped gaze sample had an error > 20 px in any scenario; no sample was mapped where the
  gaze ray did not hit the reference plane.
* Occlusion scenario: `possibly occluded` flagged 707 of 768 gaze samples on the occluder;
  30 of 699 unoccluded samples were flagged falsely (4.3 %).
* Processing time: 0.12-0.24 s per frame at full resolution, 0.08 s at half resolution
  (4 cores, other jobs running concurrently) - i.e. ~3.5-7 min per minute of 30 Hz video.

**Real Neon data:** Pupil Labs' public test recording (pl-neon-recording `tests/data/demo_recording`,
12 s outdoor walk, 292 frames, native format) was used as a negative control with a reference
image that does not occur in it: 0 of 292 frames localized, 0 of 1788 gaze samples mapped.
This verifies loading of a real native recording (calibration.bin, 200 Hz gaze, fixations) and
the absence of false localizations in feature-rich real footage - nothing more.

## 2b. First real study recording (user's Mac, 2026-11-18)

Native recording, 21.5 min in-store walk; 60-s window around a freestanding soft-drink display
(3D, shelves of bottles, light-box cut-outs); reference image: an 840 x 676 px photo of the display
taken at an angle. Result: **0 of 1,395 frames localized** (1,385 `too_few_inliers`, 10
`too_few_matches`); the best frame had 11 consistent matches. No false mapping occurred. Follow-up
tests on two screenshots of the recording: flat parts of the photo used as separate references
gave <= 5 consistent matches; learned matchers (DISK+LightGlue, LoFTR) produced more matches but
no valid single homography. Conclusion: this stimulus type is outside the scope of the planar
method (see `method.md`, Limitations).

The same run exposed that v0.1.0 decoded every frame from the start of the video up to the
analysis window (most of the 3-min run time for a window at minute 20). Fixed in v0.2.0.

## 3. Not verified

Updated for the pilot release (2026-11-29); the user's checks are in section 1n.

* **Windows** (plugin and CLI) - untested. Linux only in the cloud test container, not with real recordings.
* Neon Player versions other than 6.1.1 for the current plugin (6.1.0 was last checked with v0.3.0; the
  docked Review panel, timeline row and Help button use Neon Player functions added since).
* A dot-target accuracy table (`validation_guide.md`, check 5) - the user validated on real recordings
  (1n), but no dot-error figures are stored here.
* Real image formation: rolling shutter, auto-exposure, glare, print/screen appearance, real
  motion blur; the timing assumption behind frame interpolation (roadmap item 7).
* Deep 3D scenes (shelves, whole displays) remain poorly supported (2b); stimulus types beyond those of
  1n are to be validated in later versions.
* Large studies (memory bounded by design, not measured beyond the user's study).

## 4. Known issues

* RESOLVED in v0.3.0 - cause: the plugin called `require_cache_path()`, which exists only from Neon Player 6.1.1 on (found in the user's log). Original report (v0.1.0, packaged Neon Player 6.1.0 on macOS): after pressing *Locate
  reference image* the Mac did not show the CPU load seen with the command-line tool, and no
  result appeared. Not reproducible with Neon Player from source; cause unknown pending the Neon
  Player log. v0.2.0 reports job failures in a message and in
  `.neon_player/cache/ReferenceImageMapperPlugin/job_status.json`.

* Neon Player's `--job` mode iterates over the job's return value; calling a plugin *button*
  method (which returns nothing) from the command line raises `TypeError` and the process does
  not exit. Script the generator methods instead (`ReferenceImageMapperPlugin.bg_localize`,
  `ReferenceImageMapperPlugin.bg_export <dir>`). The same applies to Neon Player's built-in
  export methods (observed with `GazeDataPlugin.export`).
* In oblique views 16 of 218 localized frames had registration errors of 3-10 scene px
  (~0.2-0.6 deg); expect lower precision for strongly slanted targets.
