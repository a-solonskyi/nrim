# Feasibility assessment

## 1. Sources inspected (2026-11-17/18)

| source | version inspected | used for |
|---|---|---|
| Neon Player source, github.com/pupil-labs/neon-player | `main` @ 4fc220a (2026-11-16), package version 6.1.1 | plugin API (`Plugin`, `@action`, properties, `job_manager.run_background_action`, `ProgressUpdate`, `--job` scripting), plugin discovery and PEP 723 handling, built-in Surface Tracker, gaze offset, export conventions |
| pupil-labs-neon-recording (pl-neon-recording) | PyPI 2.1.6; repository @ 48481fd (2026-09-02) | native recording format (gaze/time/fixation binary layouts, `calibration.bin`, multi-part videos), frame/timestamp pairing |
| Pupil Labs documentation source, github.com/pupil-labs/pupil-docs | @ 9bed7ce (2026-11-04) | Reference Image Mapper behaviour and export columns, Timeseries CSV format, data streams (resolution, rates, coordinate origin), plugin docs, surface tracker export |
| Neon Player community plugins, github.com/pupil-labs/neon-player-plugins | @ e2031f7 (2026-10-20) | prior art (no image-mapping plugin listed) |
| Mobile Gaze Mapping, github.com/jeffmacinnes/mobileGazeMapping (MacInnes et al., JOSS 2018, doi:10.21105/joss.00984) | @ f24e2be (2018) | prior open-source implementation |
| Offline wiki provided by the user (2026-11-18) | - | product framing (Auto Image Mapper), validation requirements |

`docs.pupil-labs.com` itself was blocked by this environment's network policy; the same
pages were read from the public documentation repository. The Neon *desktop application*,
a Neon device and real study recordings were not available.

## 2. What Pupil Cloud's Reference Image Mapper does

[documented] It needs a reference image **and a scanning recording** (<= 3 min) made with
the Neon scene camera, builds a 3D model of the environment with Structure from Motion and
localizes the scene camera in it, which is why it can map onto non-planar scenes (shelves,
buildings). It offers timelines of localization, a side-by-side validation view, heatmaps,
AOIs and a manual mapping-correction tool. Its `gaze.csv` contains only samples from
localized spans. Pupil Labs also lists Auto Image Mapper, which works from a single image
without a scanning recording; for flat printed targets its workflow is closer to this MVP.
The documentation notes false positives under occlusion and ambiguity with repetitive scenes.

## 3. Approaches compared

| | A. Local features + planar homography (selected) | B. SfM / visual localization | C. Reuse existing implementations |
|---|---|---|---|
| Principle | match reference image to each frame; 8-DOF plane-to-image transform | reconstruct 3D points from a scanning video (COLMAP/hloc-type pipeline), register reference image and every frame, intersect gaze rays with the model | (i) Neon Player Surface Tracker (AprilTag markers, built in); (ii) Mobile Gaze Mapping; (iii) Pupil Cloud RIM / Auto Image Mapper |
| Scenes | planar or nearly planar targets | 3D scenes, shelves, rooms | (i) any planar surface with markers; (ii) planar; (iii) cloud only |
| Reliability | high for textured planar targets in view; explicit failure otherwise; degrades with depth variation, repetition | high for static 3D scenes if the scan is good; failure modes harder to diagnose (bad registration, scale, dynamic objects) | (i) very reliable when markers are visible, but markers must be placed in the scene (often unacceptable in retail/advertising studies); (ii) no lens-distortion handling, OpenCV 3.4-era code, no quality gates; (iii) not offline |
| Complexity | low: one package, ~2.5k lines of engine code (+ synthetic-data generator, CLI, plugin) | high: scanning protocol, reconstruction, localization, model management, 3D ray casting | (i) none; (ii) would need rewriting; (iii) n/a |
| Dependencies | OpenCV (SIFT, USAC), NumPy, pandas - all already shipped with Neon Player | COLMAP or pycolmap, often PyTorch + learned features (SuperPoint/LightGlue/DISK) for robustness, GPU advisable; heavy, platform-specific wheels | (i) included; (ii) old OpenCV-contrib pin; (iii) internet + Pupil Cloud |
| Cost per minute of 30 Hz video (4 CPU cores) | ~3.5-7 min at full resolution (0.12-0.24 s/frame), ~2.5 min at half resolution (0.08 s/frame) [measured, synthetic, this container] | reconstruction minutes-hours per scene, localization ~0.1-1 s/frame (literature-level estimate, not measured here) | - |
| Plugin suitability | good: pure Python, no extra install, background job | poor for a first release: large dependencies installed through Neon Player's plugin installer, long jobs, GPU | (i) already a plugin |

**Selected: A.** It is the simplest method that yields defensible results for the stated
primary targets (advertisements, packaging faces, posters, flat displays), its failure modes
are explicit and testable, it runs offline inside Neon Player without additional packages, and
every mapped point can be checked visually. B is the route to Pupil Cloud parity for 3D
scenes and is placed on the roadmap. The Surface Tracker (C-i) remains the better choice
whenever AprilTag markers may be placed around the target.

## 4. MVP versus Pupil Cloud feature parity

| capability | this MVP | Pupil Cloud RIM |
|---|---|---|
| planar reference image, any camera photo/scan | yes | yes |
| 3D scenes (shelves with depth, rooms, buildings) | approximate / no | yes (SfM) |
| scanning recording | not needed | required |
| runs offline, data stay local | yes | no |
| per-frame localization status, metrics, homography export | yes | timeline only |
| all gaze rows with failure reasons | yes | localized spans only |
| fixations mapped from their samples | yes | yes |
| occlusion handling | flag where texture permits | none documented (false positives noted) |
| heatmaps | duration / count / gaze dwell, absolute units | yes |
| scanpath | yes (static) | yes |
| AOIs and AOI metrics | yes (rectangles/polygons, long-format metrics with exposure and censoring; no transition matrix) | yes |
| manual mapping correction | no (roadmap) | yes |
| side-by-side validation | contact sheet, video, Neon Player reference view | yes |
| multi-recording projects / aggregation | per recording (aggregate in R) | yes |
| tested on real Neon data | **no** (see `testing.md`) | product |

## 5. Implementation risks identified during the assessment

1. Lens distortion is large at the image periphery; an undistortion that is wrong by several
   pixels there would bias mapping near the edges -> addressed (`method.md` section 5).
2. Gaze (200 Hz) and video (30 Hz) are not simultaneous; with head motion the choice of
   frame dominates the error -> addressed with interpolation (`method.md` section 3).
3. Frame/timestamp pairing: a silent off-by-n shift would corrupt every mapping -> loaders
   refuse mismatched counts unless explicitly allowed.
4. Neon Player runs background jobs in a subprocess and imports plugins from its user plugin
   folder; dependencies are installed with `uv` from PyPI (requires internet once) -> the
   plugin needs no extra packages, the engine is copied into the plugin folder.
5. The packaged (Nuitka-compiled) Neon Player may not expose every submodule of its bundled
   packages to plugins [documented in Neon Player's source] -> **untested**; the plugin uses
   only top-level `cv2`, `numpy`, `pandas`, `PySide6` APIs that Neon Player itself uses.
