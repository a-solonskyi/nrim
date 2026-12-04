# NRIM 2D - offline gaze mapping onto a reference image for Pupil Labs Neon

*NRIM is Not a Reference Image Mapper*: it is an independent project, not Pupil Cloud's Reference Image
Mapper enrichment and not made by Pupil Labs.

Maps gaze and fixations from Neon's scene video onto a **reference image** (poster,
advertisement, package face, shelf label, printed or textured object) - locally, offline, with an
explicit status for every gaze sample. It works best with flat or flat-like stimuli. Usable as a
command-line tool / Python library and as a **Neon Player plugin**.

> **Status (v0.9.1, pilot release).** Tested on synthetic Neon-like recordings with exact ground
> truth and, by the user, on real Neon recordings: 2D photos and 2D photos of 3D objects as reference
> images (e.g. a cat-shaped pillow), native recordings and Pupil Cloud downloads of the same
> recordings, single recordings in Neon Player and whole studies with `nrim batch` (study report
> included). Further stimulus types will be validated in later versions. **Platform:** macOS
> (packaged Neon Player 6.1.1); Windows is untested so far. Follow
> [`docs/validation_guide.md`](docs/validation_guide.md) before using it for a new type of stimulus.
> All terminal commands in one page: [`docs/commands.md`](docs/commands.md).

## What it does - and what it does not

* Finds the reference image in every scene frame (SIFT features, MAGSAC++ homography on
  lens-undistorted coordinates) and **rejects** frames that fail any of seven quality criteria.
  No position is ever interpolated across, carried over from, or guessed for a rejected frame.
* Optional, off by default (`--tracking`, plugin *Fill gaps*): short gaps (<= 10 frames between two
  localized frames, e.g. motion blur during a head movement) are filled by optical-flow tracking from
  both sides, only where every check passes; such frames have their own status `tracked` and every
  gaze row and fixation says whether it used one (`docs/method.md` 2b).
* **Review and correction** in Neon Player (button *Review fixations*: a panel docked next to the video, and a
  timeline row with a marker per item): doubtful frames and fixations sorted by doubt; reject a frame's detection, place a fixation by hand, accept. Every correction is a
  logged human measurement (reviewer, time, reason; `<image name>.corrections/`), reversible, marked in
  every output row it changes (`corrected`, `corrections.csv`), and never overwrites the automatic result
  (`--no-corrections`; `docs/method.md` 6c).
* Synchronises 200 Hz gaze with 30 Hz video by interpolating between the two bracketing frames.
* Maps fixations through their own gaze samples, not through a single frame.
* Flags gaze that probably lies on something covering the reference (`possibly occluded`).
* **AOIs**: rectangles and polygons drawn in Neon Player (or a JSON file / grid) give per-AOI
  hit, time to first fixation (with censoring), fixations, visits, gaze dwell and dwell relative to
  the time the reference was observed, in long format for R (`aoi_metrics.csv`, `aoi_fixations.csv`).
* Writes an interactive, offline `report.html` per export (heatmap and scanpath layers, time-range
  filter, play-through, coverage timeline, numbers with denominators; [screenshot](docs/images/report_html.png)).
* Exports R-ready CSVs (all rows, status codes, original timestamps and ids), heatmaps
  (fixation duration / count / gaze dwell), fixation and scanpath plots, side-by-side
  validation images/video and a provenance summary.

It is **not** equivalent to Pupil Cloud's Reference Image Mapper, which reconstructs the scene in
3D from a scanning recording. Each frame is matched to the reference image as one surface, so the
closer the stimulus is to flat (posters, packages, displays seen from the front, shallow objects),
the better it works; deep 3D scenes (shelves with products at different depths, whole rooms) work
poorly. See [`docs/feasibility.md`](docs/feasibility.md) for the comparison and
[`docs/method.md`](docs/method.md) for the method and limitations.

## Examples (synthetic test recording)

Validation view - scene frame with the projected reference outline and gaze (left), reference
image with the mapped gaze (right); frames with a hand in front of the poster are flagged:

![validation views](docs/images/example_validation_frames.png)

| fixation-duration heatmap | scanpath |
|---|---|
| ![heatmap](docs/images/example_heatmap_fixation_duration.png) | ![scanpath](docs/images/example_scanpath.png) |

Inside Neon Player 6.1.1 (rendered offscreen): outline overlay on the scene video together
with Neon Player's own gaze and fixation layers, and the timeline row "Reference image localized":

![Neon Player overlay](docs/images/neon_player_overlay.png)
![Neon Player window](docs/images/neon_player_window.png)
![Plugin settings](docs/images/neon_player_settings_1x.png)

## Installation

Python 3.10-3.13. Tested on macOS; Windows and Linux are untested with real recordings.

```bash
git clone https://github.com/a-solonskyi/nrim.git && cd nrim
python -m venv .venv && source .venv/bin/activate        # Windows (untested): .venv\Scripts\activate
pip install -e ".[opencv,native,video]"
```

Extras: `opencv` (OpenCV headless, required unless OpenCV is already installed), `native`
(reading native Neon recordings via `pupil-labs-neon-recording`), `video` (H.264 validation
video via PyAV), `test`. After installation no network access is needed.

### Neon Player plugin

The plugin needs neither the Python installation above nor extra packages: it uses the NumPy, pandas
and OpenCV that ship with Neon Player.

1. Download `nrim_plugin.zip` from the [latest release](https://github.com/a-solonskyi/nrim/releases/latest).
2. Unpack it into Neon Player's `plugins` folder: `~/Pupil Labs/Neon Player/plugins/` on macOS
   (Windows, untested: `C:\Users\<you>\Pupil Labs\Neon Player\plugins\`). You get the folder
   `plugins/nrim_plugin`.
3. Upgrading from v0.9.0 (named *Reference Image Mapper 2D*): delete the old folder
   `plugins/reference_image_mapper`, otherwise Neon Player loads two copies. The plugin's settings in
   each recording are kept; as after every update, the reference image is searched for again.
4. Restart Neon Player.

From a clone of this repository, `python tools/install_plugin.py` does steps 2-3 (it removes the
old folder itself), and `python tools/install_plugin.py --zip nrim_plugin.zip` builds the release zip.

In Neon Player, enable **NRIM 2D** under *Plugins*, choose the
reference image (the file dialog shows image files only) and what to **Analyse** (*Export window* =
between the trim marks of the timeline, *Between two events* = from the first *start event* to the
next *end event* - the two event fields appear only for this choice - or *Whole recording*),
set **Speed vs accuracy** (5 = every frame at full resolution ... 1 = every 6th frame at half
resolution, ~14x faster, screening only; measured trade-offs in `docs/method.md` 3b) and **CPU cores**.
The buttons sit in two rows: **start** (triangle) | **stop** (square) | **export** (arrow out of a tray; or
*Export all*), and below them **AOI** | **Review fixations**, with a one-line status under them. Press
**start**, then **export**. Progress is shown at the
bottom of the scene video (the box hides ~15 s after a job ends; switch it off with *Status on
video*); **stop** ends a running job (results are saved every 20 s and the next run continues from
there); a message reports the result or the error when the job ends. A **?** next to every
setting (and under the buttons) explains it in a pop-up (its x, Esc or a click elsewhere closes it); **Help** in the plugin's title bar shows all
explanations with links to the docs (same texts: [`docs/plugin_help.md`](docs/plugin_help.md)).
**Heatmap colours**, *Smoothing*, *Opacity* and *Background* set how the exported heatmaps look
(9 colour-blind-safe palettes, see [`docs/images/heatmap_palettes.png`](docs/images/heatmap_palettes.png);
only the colours change, never the density values; CLI: `--heatmap-palette`, `--heatmap-sigma-px`).
When a reference image is selected it is checked in the background (a few seconds; same check as
`nrim check-references`): if it is *risky* or *unlikely* to be found, a warning with advice
appears above the buttons (with its own **?**).

## Usage

Every command with a short explanation: [`docs/commands.md`](docs/commands.md).

```bash
# Pupil Cloud "Timeseries Data + Scene Video" folder, or a native recording folder
nrim map path/to/recording reference.png -o results/P01

# restrict to the stimulus period marked by events
nrim map path/to/recording reference.png -o results/P01 --start-event stim.on --end-event stim.off

# search one recording for MANY reference images at once -> results/screening/report.html
# (half resolution; coarse-to-fine: every 12th frame, then every 3rd frame around detections;
#  approximate, for finding where images appear; --exhaustive compares every 3rd frame with every image)
nrim screen path/to/recording "path/to/reference image folder" -o results/screening

# a whole study: every recording below a folder x every reference image -> results/study/report.html
# (resumable; combined CSVs with participant/condition, data-quality table, pooled heatmaps)
nrim batch "path/to/study folder" "path/to/reference image folder" -o results/study --participants participants.csv

# BEFORE a long run: can each reference image be found? traffic light + advice -> reference_check.html
nrim check-references "path/to/reference image folder" -o reference_check.html

# re-render validation views for chosen frames of a finished run
nrim frame results/P01 --frames 120 450 --time-s 12.5

nrim config > settings.json      # all thresholds; edit and pass with --config settings.json
nrim synth demo --occluder --look-away --formats cloud native   # synthetic test recording
```

Python:

```python
from nrim.pipeline import run
res = run("path/to/recording", "reference.png", "results/P01")
res.gaze.head(); res.summary["gaze"]["mapping_coverage"]
```

Inputs: a recording folder in either format - Cloud download (`gaze.csv`,
`world_timestamps.csv`, `scene_camera.json`, scene `*.mp4`, optional `fixations.csv`,
`events.csv`) or native (as copied from the Companion device / opened by Neon Player) - and
a PNG/JPEG reference image. Outputs: [`docs/output_format.md`](docs/output_format.md).

## Documentation

| document | content |
|---|---|
| [`docs/feasibility.md`](docs/feasibility.md) | sources inspected, approaches compared, selected architecture, MVP vs. Pupil Cloud |
| [`docs/method.md`](docs/method.md) | processing steps, quality criteria, synchronisation, status codes, heatmaps, limitations |
| [`docs/commands.md`](docs/commands.md) | all terminal commands with short explanations |
| [`docs/output_format.md`](docs/output_format.md) | every output file and column, R import |
| [`docs/testing.md`](docs/testing.md) | automated tests, benchmark results, what is and is not verified |
| [`docs/validation_guide.md`](docs/validation_guide.md) | step-by-step validation with your own Neon recordings and Neon Player |
| [`docs/roadmap.md`](docs/roadmap.md) | prioritised development plan |

## Repository layout

```
src/nrim/               processing engine (camera, localization, mapping, recording I/O, viz, pipeline, CLI)
neon_player_plugin/     Neon Player plugin (thin adapter)
tools/install_plugin.py installs the plugin with a copy of the engine
tests/                  pytest suite (synthetic data generated on the fly)
benchmarks/             accuracy/robustness benchmark over synthetic scenarios
```

## Running the tests

```bash
pip install -e ".[opencv,native,video,test]"
pytest -m "not slow"          # ~5 min on 4 cores; `pytest` runs everything incl. Neon Player jobs
python benchmarks/run_benchmarks.py --out bench    # ~30 min
```

Plugin tests require `pupil-labs-neon-player` (Neon Player from source) and are skipped otherwise.
Setting up that environment: `docs/testing.md`, section 1b.

## Licence

MIT. Neon, Neon Player and Pupil Cloud are products of Pupil Labs GmbH; this project is
independent and not affiliated with or endorsed by Pupil Labs.
