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
repo); neon-rim is added to it as an editable install. The project's `.venv` is unchanged.

```bash
cd ..
git clone --depth 1 --branch v6.1.1 https://github.com/pupil-labs/neon-player.git neon-player-6.1.1
cd neon-player-6.1.1
python3.12 -m venv .venv                       # Neon Player requires Python >= 3.12
.venv/bin/python -m pip install uv
.venv/bin/uv sync --frozen --no-dev --python .venv/bin/python
.venv/bin/uv pip install --python .venv/bin/python -e "../neon-reference-image-mapper[native,test,video]"
```

Adding neon-rim changed none of Neon Player's locked packages (checked with `uv pip freeze`
before/after; only neon-rim, pytest, iniconfig, pluggy, pygments were added).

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
neon-rim; it did not affect any test.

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
| `cat_study/` | native Neon recording (open it in Neon Player or pass it to `neon-rim map`) |
| `cat.jpg` | reference image for this recording; the image is in view at about **2:15 - 2:40** of the video |

Use it for manual and real-data checks of the plugin and the CLI (e.g. set the export window to
2:15 - 2:40). Like every recording it is read-only input: write outputs elsewhere, never into
`cat_study/` (Neon Player's own `.neon_player/` subfolder is the only exception, as for any recording).

## 1e. Information buttons (development plan 4a, 2026-11-24)

Changes: a **?** button next to every setting (the property's usual widget plus the button, via
`property_params(widget=Help())`) and one under the button row; **Help** in the plugin header
(Neon Player's `header_action`). Both open one help window (Markdown in a `QTextBrowser`; since
2026-11-25 a "?" opens a pop-up instead, see below). The
texts live in `src/neon_rim/help_texts.py`; `docs/plugin_help.md` is generated from it, and the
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

Changes: every export (`neon-rim map`, the plugin's *Export*) writes `report.html`
(`src/neon_rim/report.py` + `report_template.html`; description in `docs/output_format.md`).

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

Changes: `src/neon_rim/checker.py`, CLI `neon-rim check-references FOLDER [-o reference_check.html]
[--scene-scale]` (one HTML page for the folder; columns in `docs/output_format.md`), and a warning in
the plugin. Per image: resolution, SIFT features of the mapper's own `ReferenceModel` and their
spread (texture map), sharpness (variance of the Laplacian on textured blocks), repeated detail
(correct match lost to the ratio test because of a look-alike elsewhere in the image), empty or
transparent border, and a **simulated detectability test**: `neon_rim.synthetic` renders the image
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

Full resolution (`neon-rim check-references`, default, as for `neon-rim map`):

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

Changes: `src/neon_rim/aoi.py` (AOI file `<image name>.aois.json`, point-in-polygon, metrics);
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
| **acceptance: metrics vs. ground truth** | `test_aoi_metrics_match_ground_truth`: synthetic e2e recording (4 s, look-away, occluder), 8 AOIs: 2 x 2 grid, an overlapping rectangle, a triangle, a corner never looked at, one reaching off the image (gaze on the wall). True values from the generator's exact positions and fixation timings, assigned with OpenCV (independent of `neon_rim.aoi`), over the observed data (mapped samples / fixations) | **all equal exactly** for all 8 AOIs: fixations, total and first fixation duration, time to first fixation (difference 0; required <= 1 sample interval = 5 ms), visits, revisits, censoring, gaze samples and dwell. The test also counts samples whose mapping error exceeds their distance to an AOI outline (the only ones that could be assigned differently): 0. Covered: AOIs with 0-4 fixations, 2 visits, 67 off-image samples in an AOI |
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

Changes: `src/neon_rim/study.py` and CLI `neon-rim batch STUDY REFERENCES -o OUT [--participants CSV]`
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
| report | `test_study_report`; screenshots in headless Chrome (synthetic study and real recording) | found on the way and fixed: the full error text of a failed recording widened the quality table so that its right half was cut off (now in the warnings list only); the per-recording *report* links were dark blue on the dark theme; the study name was empty for `neon-rim batch . ...` |
| **real recording** | `neon-rim batch . cat.jpg -o <scratch> --level 3 --no-video` in `../reference studies/` (user's Mac, 11 cores) | 1 recording found (`cat_study`; the image folder `p004_references` ignored); 2,530 of 5,059 frames analysed in 207 s; localization coverage 7.8 % (the cat is in view ~25 s of 2.9 min), mapping coverage 7.4 %, worn 94.7 %, calibration present; second run: skipped; files of the study folder unchanged (sizes and modification times, `.neon_player/` excluded); `cat.aois.json` contains no AOIs, so `aoi_metrics.csv` has 0 rows (correct) |

| suite | command | result |
|---|---|---|
| full suite, Neon Player env | `../neon-player-6.1.1/.venv/bin/python -m pytest` | **125 passed** (4 min 36 s) |
| full suite, project `.venv` | `pytest` | 107 passed, 2 skipped (plugin tests: no Neon Player; interaction test: no Qt WebEngine - both expected) |
| study tests alone | `pytest tests/test_study.py` | 13 passed (34 s; 30 s of it generating and processing the study) |

Not checked: Pupil Cloud downloads made by Pupil Cloud itself (one folder per recording is assumed);
large studies (memory is bounded by design - combined CSVs are streamed in chunks, one recording in
memory at a time - but not measured beyond these recordings); the study report in Safari; a
`participants.csv` saved by Excel with `;` separators (not supported: comma-separated only).
Deferred: a real multi-recording study with a participants.csv (only one real recording exists so far;
the user's manual check of the study report waits until real study data is available).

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

## 3. Not verified (cannot be tested in this environment)

* Mapping accuracy, coverage and the occlusion flag on **real recordings of a reference target**
  (no such public recording; no device).
* Real image formation: rolling shutter, auto-exposure, glare, print/screen appearance, real
  motion blur; the timing assumption behind frame interpolation.
* The **packaged Neon Player desktop application** (Nuitka build) on macOS/Windows: plugin
  import from the user plugin folder, availability of `cv2`/`pandas` submodules, background-job
  subprocesses, GUI interaction (buttons, file dialog, timeline, reference-view window updates
  during playback). Only Neon Player 6.1.1 from source under Qt's offscreen platform was used;
  the user's version is reported as 6.1.0.
* Interactive GUI use: the overlay and reference view were rendered offscreen and inspected as
  images, not operated by a person.
* Pupil Cloud downloads produced by Pupil Cloud itself (the Cloud-format loader was tested on
  files written according to the documented format).
* Recordings longer than a few seconds (memory/time scale linearly; not measured beyond 8 s).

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
