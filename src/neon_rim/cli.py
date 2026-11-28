"""Command-line interface: ``neon-rim map | frame | screen | batch | check-references | config | synth``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

from . import __version__
from .config import HEATMAP_PALETTES, QUALITY_LEVELS, MapperConfig


def _progress_printer():
    state = {"stage": None, "t": 0.0}

    def progress(stage: str, frac: float) -> None:
        now = time.time()
        if stage != state["stage"] or now - state["t"] > 2 or frac >= 1:
            print(f"  {stage}: {100 * frac:5.1f} %", file=sys.stderr, flush=True)
            state.update(stage=stage, t=now)

    return progress


def _build_config(args) -> MapperConfig:
    cfg = MapperConfig()
    if args.config:
        cfg = MapperConfig.from_dict(json.loads(Path(args.config).read_text()))
    loc, mp, hm, ao, tr = cfg.localizer, cfg.mapping, cfg.heatmap, cfg.aoi, cfg.tracking
    if args.scene_scale is not None:
        loc = replace(loc, scene_scale=args.scene_scale)
    if args.sync:
        mp = replace(mp, sync=args.sync)
    if args.heatmap_sigma_px is not None:
        hm = replace(hm, sigma_px=args.heatmap_sigma_px)
    if args.heatmap_palette:
        hm = replace(hm, palette=args.heatmap_palette)
    if args.aoi_rule:
        ao = replace(ao, fixation_rule=args.aoi_rule)
    if args.aoi_margin_px is not None:
        ao = replace(ao, margin_px=args.aoi_margin_px)
    if args.tracking:
        tr = replace(tr, enabled=True)
    return MapperConfig(loc, mp, hm, ao, tr)


def cmd_map(args) -> int:
    from .pipeline import run  # noqa: PLC0415

    cfg = _build_config(args)
    window = None
    if args.start_ns is not None or args.end_ns is not None:
        window = (args.start_ns if args.start_ns is not None else -(2**62), args.end_ns if args.end_ns is not None else 2**62)
    aois = args.aois or "auto"
    if args.aoi_grid:
        import cv2  # noqa: PLC0415

        from .aoi import grid_aois, parse_grid  # noqa: PLC0415

        rows, cols = parse_grid(args.aoi_grid)
        img = cv2.imread(args.reference, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"cannot read the reference image {args.reference}")
        aois = grid_aois(img.shape[1], img.shape[0], rows, cols)
    res = run(
        args.recording, args.reference, args.output, cfg, window=window, start_event=args.start_event,
        end_event=args.end_event, validation_video=not args.no_video, cache_dir=None if args.no_cache else "auto",
        workers=args.workers, missing_calibration=args.missing_calibration,
        allow_frame_count_mismatch=args.allow_frame_count_mismatch, progress=None if args.quiet else _progress_printer(),
        frame_step=args.frame_step, aois=aois, corrections=None if args.no_corrections else "auto",
    )
    s = res.summary
    loc, gz = s["localization"], s["gaze"]
    print(f"recording {s['recording']['recording_id']} ({s['recording']['format']}), camera calibration: {s['camera']['calibration_status']}")
    print(f"frames localized: {loc['frames_localized']} / {loc['frames_in_window']} ({100 * (loc['localization_coverage'] or 0):.1f} %)")
    print(f"gaze samples mapped: {gz['mapped']} / {gz['samples_in_window']} ({100 * (gz['mapping_coverage'] or 0):.1f} %), "
          f"inside reference image: {gz['mapped_inside_reference']}")
    if "frames_tracked" in loc:
        print(f"frames tracked (gaps filled): {loc['frames_tracked']} more ({100 * (loc['coverage_with_tracking'] or 0):.1f} % with "
              f"tracking); gaze samples mapped via tracked frames: {gz['mapped_via_tracked_frame']}")
    if s.get("fixations"):
        f = s["fixations"]
        print(f"fixations mapped: {f['mapped']} / {f['fixations_in_window']}, inside reference image: {f['mapped_inside_reference']}")
    if s.get("aois"):
        print(f"AOIs: {s['aois']['count']} from {s['aois']['source']} -> aoi_metrics.csv, aoi_fixations.csv")
    if s.get("corrections"):
        c = s["corrections"]
        print(f"corrections from {c['file']}: {c['frames_rejected']} frame detections rejected, {c['fixations_placed']} fixations "
              f"placed by hand, {sum(c['not_applied'].values())} not applied -> corrections.csv")
    for w in s["recording"]["warnings"]:
        print(f"WARNING: {w}")
    print(f"outputs: {res.out_dir}  (check validation_frames.png / validation.mp4 before using the data)")
    return 0


def cmd_frame(args) -> int:
    """Render the side-by-side validation view for single frames of a finished run."""
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    from .localization import FrameLocalizer, ReferenceModel  # noqa: PLC0415
    from .mapping import LocalizationTable  # noqa: PLC0415
    from .recording import load_recording  # noqa: PLC0415
    from .validation import ValidationRenderer  # noqa: PLC0415

    run_dir = Path(args.run)
    summary = json.loads((run_dir / "summary.json").read_text())
    cfg = MapperConfig.from_dict(summary["config"])
    rec = load_recording(summary["recording"]["path"], missing_calibration={
        "missing_used_typical": "typical", "missing_not_corrected": "none"}.get(summary["camera"]["calibration_status"], "error"))
    ref_file = next(run_dir.glob("reference_image.*"))
    ref = ReferenceModel.from_file(ref_file, cfg.localizer)
    cache = Path(summary["localization"]["cache"]["dir"] or run_dir / ".cache")
    table = LocalizationTable.load(cache)
    fl = pd.read_csv(run_dir / "frame_localizations.csv")
    if "detection status" in fl or "review" in fl:  # tracking / corrections: frame statuses and homographies as exported
        table.status = fl["localization status"].to_numpy(dtype=object)
        table.H = fl[[f"h{r}{c}" for r in (1, 2, 3) for c in (1, 2, 3)]].to_numpy(float).reshape(-1, 3, 3)
    if "detection status" in fl:
        table.tracking = fl[list(LocalizationTable.TRACKING_COLUMNS)]
    gaze = pd.read_csv(run_dir / "gaze_mapped.csv")
    fix = run_dir / "fixations_mapped.csv"
    fix = pd.read_csv(fix) if "review" in fl and fix.is_file() else None  # to mark fixations placed by hand
    renderer = ValidationRenderer(ref.image, FrameLocalizer(ref, rec.camera, cfg.localizer), table, gaze, fix)
    wanted = set(args.frames)
    if args.time_s is not None:
        t = rec.frame_timestamps_ns[0] + int(args.time_s * 1e9)
        wanted.add(int(np.argmin(np.abs(rec.frame_timestamps_ns - t))))
    if not wanted:
        print("give --frames and/or --time-s", file=sys.stderr)
        return 2
    out = Path(args.output or run_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i, frame in rec.frames(min(wanted), max(wanted) + 1):
        if i in wanted:
            p = out / f"validation_frame_{i:06d}.png"
            cv2.imwrite(str(p), renderer.render(i, frame))
            print(p)
    return 0


def cmd_screen(args) -> int:
    from .batch import EXHAUSTIVE, screen  # noqa: PLC0415

    window = None
    if args.start_ns is not None or args.end_ns is not None:
        window = (args.start_ns if args.start_ns is not None else -(2**62), args.end_ns if args.end_ns is not None else 2**62)
    speed = {k: v for k, v in (("coarse_step", args.coarse_step), ("near_hit", args.near_hit)) if v is not None}
    if args.skip_unworn:
        speed["skip_unworn"] = True
    if args.exhaustive:
        if speed:
            raise ValueError("--exhaustive turns every speed-up off; do not combine it with --coarse-step, --near-hit or --skip-unworn")
        speed = EXHAUSTIVE
    meta = screen(args.recording, args.references, args.output, step=args.step, scene_scale=args.scene_scale,
                  window=window, start_event=args.start_event, end_event=args.end_event, workers=args.workers,
                  full_min_frames=args.full, missing_calibration=args.missing_calibration,
                  progress=None if args.quiet else _progress_printer(), **speed)
    print(f"analysed {meta['frames_analysed']:,} frames for {meta['n_references']} reference images in "
          f"{meta['total_seconds'] / 60:.1f} min")
    print(f"report: {Path(args.output) / 'report.html'}")
    return 0


def cmd_batch(args) -> int:
    from .study import QualityRules, run_study  # noqa: PLC0415

    cfg = MapperConfig.from_dict(json.loads(Path(args.config).read_text())) if args.config else None
    if args.tracking:
        cfg = replace(cfg or MapperConfig(), tracking=replace((cfg or MapperConfig()).tracking, enabled=True))
    rules = QualityRules(args.min_worn, args.min_localization, args.min_mapping, args.require_calibration)
    try:
        meta = run_study(args.study, args.references, args.output, args.participants, cfg, args.level, args.workers,
                         args.start_event, args.end_event, args.missing_calibration, args.pooling, rules, not args.no_video,
                         progress=None if args.quiet else _progress_printer(), echo=print, corrections=not args.no_corrections)
    except KeyboardInterrupt:
        print("interrupted: finished recordings are kept; run the same command again to continue", file=sys.stderr)
        return 130
    c = meta["counts"]
    print(f"{c['processed']} processed, {c['skipped']} finished before, {c['failed']} failed, {c['missing']} missing "
          f"(participants.csv); {c['excluded rows (of ok)']} rows excluded by the quality rules")
    for w in meta["warnings"]:
        print(f"WARNING: {w}")
    print(f"report: {Path(args.output) / 'report.html'}")
    return 1 if c["failed"] else 0


def cmd_check(args) -> int:
    from .checker import check_folder, write_html  # noqa: PLC0415
    from .config import LocalizerConfig  # noqa: PLC0415

    cfg = LocalizerConfig(scene_scale=args.scene_scale)
    results = check_folder(args.folder, cfg, progress=None if args.quiet else _progress_printer())
    for r in results:
        print(f"{r.rating:8s} {r.name}: {r.detectability()}")
    print(f"report: {write_html(results, args.output, args.folder, cfg)}")
    return 0


def cmd_config(args) -> int:
    print(json.dumps(MapperConfig().to_dict(all_sections=True), indent=1))
    return 0


def cmd_synth(args) -> int:
    from .synthetic import Scenario, generate_recording  # noqa: PLC0415

    sc = Scenario(name="cli", seed=args.seed, duration_s=args.duration,
                  occluder=[(args.duration * 0.6, args.duration * 0.75)] if args.occluder else [],
                  look_away=[(args.duration * 0.3, args.duration * 0.45)] if args.look_away else [])
    rec = generate_recording(args.output, sc, formats=tuple(args.formats))
    print(f"written: {args.output} (reference.png, ground_truth_*.csv, {', '.join(args.formats)})")
    return 0 if rec else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="neon-rim", description="Offline reference image mapper for Pupil Labs Neon recordings")
    ap.add_argument("--version", action="version", version=f"neon-rim {__version__}")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("map", help="map gaze and fixations of a recording onto a reference image")
    m.add_argument("recording", help="Pupil Cloud 'Timeseries Data + Scene Video' folder or native Neon recording folder")
    m.add_argument("reference", help="reference image (PNG/JPEG)")
    m.add_argument("-o", "--output", required=True, help="output folder (must not be inside the recording folder)")
    m.add_argument("--start-event", help="start of the analysis window: name of an event")
    m.add_argument("--end-event", help="end of the analysis window: name of an event")
    m.add_argument("--start-ns", type=int, help="start of the analysis window [ns, UTC]")
    m.add_argument("--end-ns", type=int, help="end of the analysis window [ns, UTC]")
    m.add_argument("--sync", choices=["interpolate", "nearest", "backward"], help="gaze-to-frame synchronisation (default interpolate)")
    m.add_argument("--scene-scale", type=float, help="analyse scene frames at this scale (e.g. 0.5: ~2.5x faster, less accurate)")
    m.add_argument("--frame-step", type=int, default=1, help="analyse every n-th scene frame (default 1 = all; faster, less coverage/precision)")
    m.add_argument("--heatmap-sigma-px", type=float, help="heatmap Gaussian sigma in reference px")
    m.add_argument("--heatmap-palette", choices=HEATMAP_PALETTES,
                   help="heatmap colours (default blue; all colour-blind safe; rainbow/jet deliberately not offered)")
    ag = m.add_mutually_exclusive_group()
    ag.add_argument("--aois", help="AOI file (default: <reference image name>.aois.json next to the image, if it exists)")
    ag.add_argument("--aoi-grid", metavar="RxC", help="use a grid of rows x columns AOIs instead of an AOI file, e.g. 3x3")
    m.add_argument("--aoi-rule", choices=["position", "samples"],
                   help="fixation in an AOI: its mapped position inside (default), or >= 50 %% of its mapped gaze samples")
    m.add_argument("--aoi-margin-px", type=float, help="enlarge every AOI by this many reference px (default 0)")
    m.add_argument("--tracking", action="store_true",
                   help="fill short gaps (<= 10 frames) by optical-flow tracking; such frames get status 'tracked', never "
                        "'localized' (off by default; settings in the config file, section 'tracking')")
    m.add_argument("--no-corrections", action="store_true",
                   help="ignore the reviewer's corrections (<reference image name>.corrections/<recording id>.jsonl, made in the plugin's Review fixations panel): the automatic result")
    m.add_argument("--config", help="JSON file with settings (see 'neon-rim config')")
    m.add_argument("--missing-calibration", choices=["error", "typical", "none"], default="error",
                   help="behaviour when the recording has no scene-camera calibration (default: error)")
    m.add_argument("--allow-frame-count-mismatch", action="store_true",
                   help="Cloud format: pair frames with timestamps in order even if their numbers differ")
    m.add_argument("--no-video", action="store_true", help="skip validation.mp4 (contact sheet is still written)")
    m.add_argument("--no-cache", action="store_true", help="do not cache/reuse localization results")
    m.add_argument("--workers", type=int, help="parallel worker threads (default: CPU count, max 8)")
    m.add_argument("-q", "--quiet", action="store_true")
    m.set_defaults(func=cmd_map)

    f = sub.add_parser("frame", help="render side-by-side validation images for frames of a finished run")
    f.add_argument("run", help="output folder of 'neon-rim map'")
    f.add_argument("--frames", type=int, nargs="*", default=[], help="scene frame indices")
    f.add_argument("--time-s", type=float, help="time in seconds after the first scene frame")
    f.add_argument("-o", "--output", help="folder for the PNGs (default: the run folder)")
    f.set_defaults(func=cmd_frame)

    sc = sub.add_parser("screen", help="search a recording for many reference images at once; HTML report")
    sc.add_argument("recording", help="recording folder (native or Pupil Cloud 'Timeseries Data + Scene Video')")
    sc.add_argument("references", help="folder with reference images (jpg/png/webp/...)")
    sc.add_argument("-o", "--output", required=True, help="output folder (report.html + CSVs)")
    sc.add_argument("--step", type=int, default=3, help="analyse every n-th scene frame (default 3)")
    sc.add_argument("--scene-scale", type=float, default=0.5, help="analysis resolution of scene frames (default 0.5)")
    sc.add_argument("--start-event"); sc.add_argument("--end-event")
    sc.add_argument("--start-ns", type=int); sc.add_argument("--end-ns", type=int)
    sc.add_argument("--full", type=int, metavar="N", help="also run the full mapping for images found in >= N analysed frames")
    sc.add_argument("--coarse-step", type=int, metavar="N",
                    help="coarse-to-fine: compare every N-th frame with every image first, then every --step-th frame around "
                         "frames where an image was found or nearly found (default 12; a multiple of --step)")
    sc.add_argument("--near-hit", type=int, metavar="INLIERS", help="'nearly found' threshold that starts the refinement (default 8)")
    sc.add_argument("--skip-unworn", action="store_true",
                    help="skip frames while the headset is not worn (opt-in; changes the results; reported as skipped)")
    sc.add_argument("--exhaustive", action="store_true",
                    help="every speed-up off: compare every --step-th frame with every image (as up to v0.4; slow)")
    sc.add_argument("--missing-calibration", choices=["error", "typical", "none"], default="error")
    sc.add_argument("--workers", type=int)
    sc.add_argument("-q", "--quiet", action="store_true")
    sc.set_defaults(func=cmd_screen)

    b = sub.add_parser("batch", help="process a whole study: every recording x reference image, combined tables, data quality, "
                                      "pooled heatmaps, study report")
    b.add_argument("study", help="study folder; recordings (native and/or Pupil Cloud) are searched in all sub-folders")
    b.add_argument("references", help="reference image, or a folder of reference images (each with its optional <name>.aois.json)")
    b.add_argument("-o", "--output", required=True, help="output folder (report.html, combined CSVs, recordings/)")
    b.add_argument("--participants", help="CSV with a column 'recording id' and any of 'participant', 'condition' and covariates")
    b.add_argument("--start-event", help="analysis window per recording: from this event (in every recording)")
    b.add_argument("--end-event", help="... to this event")
    b.add_argument("--level", type=int, choices=sorted(QUALITY_LEVELS),
                   help="speed/accuracy as in the plugin: 5 = every frame at full resolution (default), 1 = fastest")
    b.add_argument("--workers", type=int, help="parallel worker threads (default: CPU count, max 8)")
    b.add_argument("--pooling", choices=["participant", "observation"], default="participant",
                   help="pooled heatmaps: equal weight per participant (default) or every observation counts once (sum)")
    b.add_argument("--min-worn", type=float, metavar="PCT", help="exclusion rule: flag rows with less worn time [%%]")
    b.add_argument("--min-localization", type=float, metavar="PCT", help="exclusion rule: minimum localization coverage [%%]")
    b.add_argument("--min-mapping", type=float, metavar="PCT", help="exclusion rule: minimum gaze mapping coverage [%%]")
    b.add_argument("--require-calibration", action="store_true", help="exclusion rule: flag recordings without their own camera calibration")
    b.add_argument("--tracking", action="store_true", help="fill short gaps by optical-flow tracking, as 'neon-rim map --tracking'")
    b.add_argument("--no-corrections", action="store_true",
                   help="ignore the reviewer's corrections (<reference image name>.corrections/<recording id>.jsonl, made in the plugin's Review fixations panel): the automatic result")
    b.add_argument("--config", help="JSON file with settings (see 'neon-rim config')")
    b.add_argument("--missing-calibration", choices=["error", "typical", "none"], default="error")
    b.add_argument("--no-video", action="store_true", help="skip validation.mp4 per recording (contact sheet is still written)")
    b.add_argument("-q", "--quiet", action="store_true")
    b.set_defaults(func=cmd_batch)

    ck = sub.add_parser("check-references", help="check whether reference images can be found (traffic light + advice); HTML report")
    ck.add_argument("folder", help="folder with reference images (jpg/png/webp/...)")
    ck.add_argument("-o", "--output", default="reference_check.html", help="HTML report (default: reference_check.html)")
    ck.add_argument("--scene-scale", type=float, default=1.0,
                    help="analysis resolution of the simulated scene frames (default 1.0 = 'map'; 0.5 = 'screen' default)")
    ck.add_argument("-q", "--quiet", action="store_true")
    ck.set_defaults(func=cmd_check)

    c = sub.add_parser("config", help="print the default settings as JSON")
    c.set_defaults(func=cmd_config)

    s = sub.add_parser("synth", help="generate a synthetic test recording with ground truth")
    s.add_argument("output")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--duration", type=float, default=6.0)
    s.add_argument("--occluder", action="store_true")
    s.add_argument("--look-away", action="store_true")
    s.add_argument("--formats", nargs="+", default=["cloud"], choices=["cloud", "native"])
    s.set_defaults(func=cmd_synth)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if args.cmd in ("map", "screen", "batch", "check-references"):
        from .recording import RecordingError  # noqa: PLC0415

        try:
            return args.func(args)
        except (RecordingError, ValueError, FileNotFoundError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
