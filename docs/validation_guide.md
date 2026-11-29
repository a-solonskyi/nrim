# Validation guide: testing with your own Neon recordings and Neon Player

The module was tested on synthetic recordings with exact ground truth and validated by the user on
real Neon recordings (2D photos and 2D photos of 3D objects as reference images, native and Pupil
Cloud recordings, whole studies; `testing.md` 1n). It works best with flat or flat-like stimuli.
Before using it for a new type of stimulus, validate it on recordings that resemble your study.
Plan about 2-3 hours.

## 0. Installation

**Standalone tool** (Python 3.10-3.13; tested on macOS, Windows untested):

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[opencv,native,video]"                # in the repository folder
neon-rim --version
```

**Neon Player plugin** (tested with Neon Player 6.1.1 on macOS, packaged app and from source; Windows untested):

```bash
python tools/install_plugin.py           # copies to ~/Pupil Labs/Neon Player/plugins/reference_image_mapper
```

or `python tools/install_plugin.py --zip rim_plugin.zip` and unpack the zip into
`~/Pupil Labs/Neon Player/plugins/` (on Windows `C:\Users\<you>\Pupil Labs\Neon Player\plugins\`).
Restart Neon Player, open a recording, *Plugins -> Add/Remove* -> enable
**Reference Image Mapper 2D**. No packages are downloaded; if the plugin does not appear,
check `~/Pupil Labs/Neon Player/logs/neon_player.log` for "Failed to import plugin module".

## 1. Record validation material (with the Neon device)

Use a feature-rich printed target (e.g. an A3/A2 print of one of your stimuli) on a wall.

1. **Reference image**: the original print file (PNG/JPEG, >= 1000 px on the long side), or a
   sharp, frontal, evenly lit photo cropped to the target.
2. **Ground-truth targets**: print 9 small, numbered dots (e.g. 8 mm) at known positions on
   the target (3 x 3 grid, inset 10 % from the edges, include them in the reference image).
3. Recording **R1 (accuracy)**: participant stands at a typical distance, fixates each dot for
   ~2 s in a fixed order while you mark each with an event (`dot1` ... `dot9`) in the Companion
   app; repeat from an oblique position (~40 deg) and from closer/farther.
4. Recording **R2 (realistic viewing)**: free viewing for 1-2 min with natural head movement,
   including looking away from the target, and a hand briefly held in front of it.
5. Recording **R3 (negative control)**: 30 s of the same room *without* the target.
6. Optional **R4**: your real stimulus situation (shelf, packaging) to find the scope limits.

Transfer the recordings via USB (native format) and, if you use Pupil Cloud, also download
R1 as *Timeseries Data + Scene Video* to compare both routes.

## 2. Run the mapping

Standalone:

```bash
neon-rim map "/path/to/R1" reference.png -o results/R1
neon-rim map "/path/to/R3" reference.png -o results/R3 --no-video
```

In Neon Player: select the reference image in the plugin settings, choose **Analyse**
(*Export window* = between the timeline's trim marks; *Between two events* with a start and end event
name; or *Whole recording*), press **start** (the triangle; progress appears at the bottom of
the scene video; **stop**, the square, ends it, partial results are kept), then **export** (or *Export all*). Results
are in `<export folder>/reference_image_mapper/`. Use **AOI** while playing
back to see the mapped gaze next to the scene.

## 3. Checks and acceptance criteria

| # | check | how | pass if |
|---|---|---|---|
| 1 | loading / calibration | `summary.json` -> `camera.calibration_status`, `recording.warnings` | `present`, no unexpected warnings |
| 2 | frame alignment | `summary.json` -> `recording.scene_frames` vs. video length x 30 | equal (the loader refuses mismatches) |
| 3 | visual registration | `validation_frames.png`, `validation.mp4` or the plugin overlay: the green outline must lie on the target's edges in every localized frame | no visible offset of the outline; rejected frames are blurred/occluded/target out of view |
| 4 | negative control | `results/R3/summary.json` -> `localization.frames_localized` | 0 (any localization here is a false positive) |
| 5 | accuracy | R1: for each dot event window (start + 0.5 s ... start + 1.8 s), median mapped gaze position vs. the dot's known reference position (R snippet below) | error is compatible with Neon's gaze accuracy at that distance (see Pupil Labs' gaze accuracy white paper, zenodo.org/doi/10.5281/zenodo.10420388; convert degrees to reference px using target size and distance). The mapping adds little if checks 3 and 6 pass |
| 6 | mapping vs. scene consistency | compare dot-fixation errors between frontal and oblique views | no systematic increase at oblique views beyond what the larger visual angle per reference pixel explains |
| 7 | coverage | `summary.json` -> `localization.localization_coverage`, `gaze.mapping_coverage` in R2 | high while the target is in view (inspect the timeline row in Neon Player) |
| 8 | occlusion | R2: frames with the hand in front of the target, `possibly occluded` | flagged where the hand covers textured parts; note how often it is empty (undefined) |
| 9 | both formats | R1 native vs. Cloud download | same localized frames, mapped coordinates within ~0.5 px |
| 10 | plugin | enable/disable, cancel and restart the job, reopen the recording (cache reuse), *Export all* with a restricted export window | no crash; outputs only for the window; `.neon_player/cache/ReferenceImageMapperPlugin/` reused |

```r
library(readr); library(dplyr)
g  <- read_csv("results/R1/gaze_mapped.csv", col_types = cols(`timestamp [ns]` = col_character()))
ev <- read_csv("/path/to/R1_cloud/events.csv", col_types = cols(`timestamp [ns]` = col_character()))
dots <- tibble(name = paste0("dot", 1:9), x = c(...), y = c(...))       # known positions in reference px
ns <- function(x) bit64::as.integer64(x)
res <- ev |> filter(name %in% dots$name) |> rowwise() |> mutate(
  sel = list(g |> filter(ns(`timestamp [ns]`) >= ns(`timestamp [ns]`) + 5e8, ns(`timestamp [ns]`) <= ns(`timestamp [ns]`) + 1.8e9,
                         `mapping status` == "mapped")),
  mx = median(sel$`gaze position in reference image x [px]`), my = median(sel$`gaze position in reference image y [px]`)) |>
  left_join(dots, by = "name") |> mutate(err_px = sqrt((mx - x)^2 + (my - y)^2))
```

(For native recordings read the events from Neon Player's events export, or use
`--start-event/--end-event` per dot.)

## 4. Tuning (only if a check fails)

* Many frames rejected although the target is clearly visible: try `--scene-scale 1.0` (default)
  and a higher-resolution reference image; check `frame_localizations.csv` -> `localization status`
  to see which criterion rejects. Lowering thresholds (`neon-rim config > cfg.json`, edit, `--config cfg.json`)
  must be re-validated with check 4 and check 3.
* False localizations (check 4 fails): raise `min_inliers` (e.g. 30) and `min_photometric_score`.
* Processing too slow: `--scene-scale 0.5` (~2.5x faster; slightly less accurate, small/distant
  targets lost), or restrict the window with events.

## 5. What to report back for the next development step

`summary.json` of R1-R3, a few `validation_frame_*.png` (`neon-rim frame results/R2 --frames ...`)
of failures, the dot-error table, the Neon Player version, OS, and the log file if the plugin
misbehaves. These files contain no participant video.
