# Terminal commands (nrim 0.9.1)

Run everything from the project folder after activating the environment:

```bash
cd neon-reference-image-mapper && source .venv/bin/activate
nrim --version            # check the install
nrim <command> --help     # every option of a command
```

Recordings may be native (from the Companion device / Neon Player) or Pupil Cloud downloads
(*Timeseries Data + Scene Video*). Recording folders are never modified; outputs go to `-o`.

## Before a run

```bash
nrim check-references "path/to/image folder" -o reference_check.html
```
Traffic light (good / risky / unlikely) + advice per image: can it be found in a scene video?
Rates the image only. A photo of a 3D scene can be rated *good* and still not be found.

## One recording, one image

```bash
nrim map path/to/recording image.jpg -o results/P01
```
Full mapping: gaze, fixations, AOI metrics, heatmaps, validation video, `report.html`.

| option | what it does |
|---|---|
| `--start-event A --end-event B` | analyse only between two events (or `--start-ns / --end-ns`) |
| `--frame-step N`, `--scene-scale 0.5` | faster, less coverage/precision (the plugin's speed slider) |
| `--sync interpolate\|nearest\|backward` | gaze-to-frame synchronisation (default interpolate) |
| `--aois FILE`, `--aoi-grid 3x3` | AOIs (default: `<image>.aois.json` next to the image) |
| `--aoi-rule samples`, `--aoi-margin-px N` | fixation in AOI by >= 50 % of its samples; enlarge AOIs |
| `--heatmap-palette viridis`, `--heatmap-sigma-px N` | heatmap colours and smoothing |
| `--tracking` | fill short gaps by optical flow (status `tracked`; off by default, keep off) |
| `--no-corrections` | ignore the Review panel's corrections (automatic result only) |
| `--no-video`, `--no-cache`, `--workers N`, `-q` | skip `validation.mp4`, recompute, CPU threads, quiet |
| `--missing-calibration error\|typical\|none` | what to do without a scene-camera calibration |

## One recording, many images (quick search)

```bash
nrim screen path/to/recording "path/to/image folder" -o results/screen
```
Which images appear, and when? Approximate (half resolution, coarse-to-fine). Report: `report.html`.

| option | what it does |
|---|---|
| `--full N` | also run the full mapping for images found in >= N analysed frames |
| `--exhaustive` | no speed-ups: every 3rd frame against every image (slow) |
| `--step N`, `--coarse-step N`, `--near-hit N` | frame steps and refinement threshold |
| `--skip-unworn` | skip frames while the headset is off (changes results) |
| `--start-event / --end-event`, `--start-ns / --end-ns` | time window |

## Many recordings, many images (a study)

```bash
nrim batch "path/to/study folder" "path/to/image folder" -o results/study --participants participants.csv
```
Every recording below the study folder x every image. Combined CSVs, data-quality table, pooled
heatmaps, study `report.html`. Resumable: run the same command again after an interruption.
`participants.csv` is comma-separated with a column `recording id` (plus `participant`, `condition`, ...).

| option | what it does |
|---|---|
| `--level 1-5` | speed vs accuracy as in the plugin (5 = most accurate, default) |
| `--start-event / --end-event` | window per recording (events must exist in every recording) |
| `--pooling participant\|observation` | pooled heatmaps: equal weight per participant (default) or sum |
| `--min-worn`, `--min-localization`, `--min-mapping` PCT | exclusion flags (rows kept, marked `excluded`) |
| `--require-calibration` | flag recordings without their own camera calibration |
| `--tracking`, `--no-corrections`, `--no-video`, `--workers N` | as for `map` |

## After a run

```bash
nrim frame results/P01 --frames 120 450 --time-s 12.5
```
Side-by-side validation images (scene + reference) for chosen frames of a finished `map` run.

## Settings and test data

```bash
nrim config > settings.json          # all thresholds; edit, then pass --config settings.json
nrim synth demo --occluder --look-away --formats cloud native   # synthetic recording with ground truth
```

## Plugin and development

```bash
python tools/install_plugin.py                         # install into Neon Player's plugin folder
python tools/install_plugin.py --zip nrim_plugin.zip   # build the plugin zip
pytest -m "not slow"                                   # tests (~5 min); `pytest` = all
python -m nrim.help_texts > docs/plugin_help.md        # after editing the "?" texts
../neon-player-6.1.1/.venv/bin/python tools/render_screenshots.py   # README screenshots of Neon Player (~1 min)
```
