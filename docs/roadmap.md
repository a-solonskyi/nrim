# Roadmap towards full Reference Image Mapper functionality

Ordered by practical value for neuromarketing studies relative to implementation effort.
Effort: S = days, M = 1-3 weeks, L = > 1 month.

| # | item | value | effort | notes |
|---|---|---|---|---|
| 0 | **Validation on real recordings** (`validation_guide.md`) and threshold review | essential | S | prerequisite for everything below; may change defaults. **Done for the pilot (v0.9.0, 2026-11-29)** by the user on real recordings (`testing.md` 1n); more stimulus types later |
| 1 | **AOIs on the reference image** (polygons/rectangles drawn or loaded from a file) with hit, dwell, time-to-first-fixation, revisits per AOI, exported long-format for R | very high | S-M | standard neuromarketing output. **Done 2026-11-26** (development plan item 1; `docs/output_format.md`, section AOIs) |
| 2 | **Multi-recording batch + pooled heatmaps** with explicit pooling (equal weight per participant vs. per observation) and per-participant density export | high | S | a `neon-rim batch` command over a folder of recordings / a Pupil Cloud project download. **Done 2026-11-27** (development plan item 2; `docs/output_format.md`, section Study); per-recording densities: each recording's `heatmap_*_density.npy` (per-participant maps are not written separately) |
| 3 | **Manual review and correction** of frames/fixations (accept/reject, move a fixation), stored as a separate audit file (original, corrected, reviewer, reason) and applied at export | high | M | needed for publication-grade data in difficult scenes; Neon Player UI or a small standalone viewer. **Done 2026-11-28** (development plan item 5; Neon Player button *Review*, a panel docked next to the video; `docs/output_format.md`, section Review and corrections); second reviewer / agreement statistics not yet |
| 4 | **Several reference images per recording** (e.g. several packages on a shelf) with disambiguation when more than one is in view | high | M | per-frame competition between references; repeated identical products remain ambiguous |
| 5 | **Temporal consistency** - optical-flow tracking between localized frames to recover blurred frames, plus temporal outlier detection on the homography sequence; tracked frames get their own status | medium-high | M | improves coverage during head movement; must stay auditable |
| 6 | Learned local features (SuperPoint/DISK + LightGlue, ONNX runtime) as an optional matcher | medium | M | more robust under blur, viewpoint and lighting change; adds a ~100 MB dependency and model licensing questions |
| 7 | Rolling-shutter/exposure-time characterisation of the Neon scene camera on real data to validate (or correct) the frame-time interpolation | medium | S-M | requires a controlled real recording |
| 8 | **3D scenes via structure from motion**: scanning recording -> COLMAP/pycolmap reconstruction -> register reference image -> per-frame camera localization -> gaze-ray intersection with the scene model, mapped into the reference view | high for shelves/3D displays | L | the route to Pupil Cloud parity; heavy dependencies, better as a separate tool than inside Neon Player |
| 9 | Neon Player integration polish: timeline row of mapped gaze, live preview of heatmap, cancellation-safe partial caching, settings presets | medium | S-M | depends on the plugin API remaining stable across Neon Player releases |
| 10 | Packaging: wheel on PyPI, signed plugin zip, CI on macOS/Windows with the packaged Neon Player | medium | S | needed for distribution to other labs. Pilot (v0.9.0): plugin zip built by `tools/install_plugin.py --zip`; no PyPI, no signing, no CI; Windows untested |

**Update after the first real recording (3D retail display, not localized):** for in-store
displays and shelves, item 8 (3D via structure from motion) - or, at brand/AOI level, a
fixation-patch classification approach that needs no mapping (classify the scene image around each
fixation, e.g. "Coca-Cola section / Fanta section / Sprite section / other") - is more valuable
than further work on the planar mapper. Item 6 alone (learned matchers) was tested and is not
sufficient for 3D displays.

**Recommended next step:** item 0 (real-data validation with the dot protocol and a negative
control), then item 1 (AOIs), because AOI metrics are what most neuromarketing analyses
report and they need no new computer vision.
