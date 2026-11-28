"""Accuracy / robustness benchmark on synthetic Neon recordings with exact ground truth.

    python benchmarks/run_benchmarks.py --out benchmark_runs [--quick] [--only NAME ...] [--tracking] [--bonus]

Writes ``benchmark_results.csv`` and ``benchmark_results.md`` into ``--out``. All
scenarios are deterministic (fixed seeds); results depend on the OpenCV version.

``--tracking`` (development plan 6) also maps every scenario with gap filling by tracking on (same localizations,
from a cache) and writes ``tracking_results.csv/.md``: coverage with and without tracking, and the error of the
tracked frames and of the gaze mapped through them. ``--bonus`` measures speed/accuracy levels 2 and 3 with tracking
into the frames they skip, against level 5 (``tracking_levels.csv/.md``). Run one benchmark at a time.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from neon_rim.camera import CameraModel
from neon_rim.config import QUALITY_LEVELS, LocalizerConfig, MapperConfig, MappingConfig, TrackingConfig
from neon_rim.localization import ReferenceModel, apply_homography
from neon_rim.mapping import map_gaze
from neon_rim.pipeline import get_localization, mapping_config_for_step, run
from neon_rim.recording import load_recording
from neon_rim.synthetic import Scenario, generate_recording
from neon_rim.tracking import track_gaps

# quick head turns (start s, duration s, yaw deg): detection fails briefly in the motion blur (development plan 6)
TURNS = [(1.0, 0.15, 12.0), (2.2, 0.20, -15.0), (3.4, 0.12, 10.0), (4.6, 0.25, -14.0), (5.8, 0.15, 12.0), (7.0, 0.18, -10.0)]

SCENARIOS = {
    "baseline": Scenario(name="baseline", seed=11, duration_s=8.0),
    "fast_motion": Scenario(name="fast_motion", seed=12, duration_s=8.0, motion_speed=2.5, exposure_ms=10.0),
    "far_small": Scenario(name="far_small", seed=13, duration_s=8.0, distance_m=(2.2, 3.5), lookat_jitter_m=0.3),
    "oblique": Scenario(name="oblique", seed=14, duration_s=8.0, azimuth_deg=60.0, elevation_deg=30.0),
    "occlusion": Scenario(name="occlusion", seed=15, duration_s=8.0, occluder=[(1.0, 3.0), (5.0, 7.0)]),
    "look_away": Scenario(name="look_away", seed=16, duration_s=8.0, look_away=[(2.0, 3.5), (5.0, 6.0)]),
    "parallax": Scenario(name="parallax", seed=17, duration_s=8.0, background_depth_m=0.3),
    "noise_exposure": Scenario(name="noise_exposure", seed=18, duration_s=8.0, noise_sigma=8.0, gain_variation=0.5, vignetting=0.45),
    "low_texture": Scenario(name="low_texture", seed=19, duration_s=6.0, ref_style="low_texture"),
    "repetitive": Scenario(name="repetitive", seed=20, duration_s=6.0, ref_style="repetitive"),
    "negative_control": Scenario(name="negative_control", seed=21, duration_s=6.0, with_reference=False),
    "head_turns": Scenario(name="head_turns", seed=22, duration_s=8.0, exposure_ms=8.0, head_turns=TURNS),
    "strong_blur": Scenario(name="strong_blur", seed=23, duration_s=8.0, exposure_ms=20.0, motion_speed=2.0, head_turns=TURNS),
    "occluder_turns": Scenario(name="occluder_turns", seed=24, duration_s=8.0, exposure_ms=12.0, head_turns=TURNS,
                               occluder=[(0.8, 2.6), (4.2, 6.0)]),
}
BONUS_SCENARIOS = ("baseline", "fast_motion", "far_small", "head_turns")  # the level table of docs/method.md 3b + head turns
VARIANTS = {  # extra configurations evaluated on the baseline recording
    "baseline+nearest_sync": MapperConfig(mapping=MappingConfig(sync="nearest")),
    "baseline+half_resolution": MapperConfig(localizer=LocalizerConfig(scene_scale=0.5)),
}


def evaluate(name: str, synth: Path, out: Path, info: dict) -> dict:
    gt = pd.read_csv(synth / "ground_truth_gaze.csv")
    ft = pd.read_csv(synth / "ground_truth_frames.csv")
    Hgt = np.load(synth / "ground_truth_homographies.npy")
    fl = pd.read_csv(out / "frame_localizations.csv")
    g = pd.read_csv(out / "gaze_mapped.csv")
    summ = json.loads((out / "summary.json").read_text())
    loc = fl["localization status"].eq("localized").to_numpy()
    vis = ft["gt visible fraction"].to_numpy()
    ref = cv2.imread(str(synth / "reference.png"))
    h, w = ref.shape[:2]
    from neon_rim.camera import CameraModel

    cam = CameraModel.neon_typical()
    gx, gy = np.meshgrid(np.linspace(0, w - 1, 25), np.linspace(0, h - 1, 25))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    frame_err = np.full(len(fl), np.nan)  # max registration error over the VISIBLE part, in undistorted scene px
    for i in np.flatnonzero(loc):
        H = fl.loc[i, [f"h{r}{c}" for r in (1, 2, 3) for c in (1, 2, 3)]].to_numpy(float).reshape(3, 3)
        und, _ = apply_homography(Hgt[i], grid)
        back, _ = apply_homography(np.linalg.inv(H), grid)
        px = cam.distort_points(und)
        vis_pts = np.isfinite(px).all(1) & (px[:, 0] >= 0) & (px[:, 0] < 1600) & (px[:, 1] >= 0) & (px[:, 1] < 1200)
        if vis_pts.any():
            frame_err[i] = np.linalg.norm(back[vis_pts] - und[vis_pts], axis=1).max()
    m = g["mapping status"].eq("mapped").to_numpy()
    on = gt["gt on reference"].to_numpy(bool)
    err = np.hypot(g["gaze position in reference image x [px]"] - gt["gt reference x [px]"],
                   g["gaze position in reference image y [px]"] - gt["gt reference y [px]"]).to_numpy()
    e = err[m & on]
    no_ref = ~np.isfinite(gt["gt reference x [px]"].to_numpy())  # gaze ray does not hit the reference plane / no reference
    po = g["possibly occluded"].astype(str).str.upper().eq("TRUE").to_numpy()
    occ = gt["gt occluded"].to_numpy(bool)
    sel = m & on
    tp, fp, fn = int((po & occ & sel).sum()), int((po & ~occ & sel).sum()), int((~po & occ & sel).sum())
    r = {
        "scenario": name,
        "frames": len(fl),
        "frames_visible>=50%": int((vis >= 0.5).sum()),
        "localized_of_visible>=50% [%]": 100 * loc[vis >= 0.5].mean() if (vis >= 0.5).any() else np.nan,
        "localized_of_visible 10-50% [%]": 100 * loc[(vis >= 0.1) & (vis < 0.5)].mean() if ((vis >= 0.1) & (vis < 0.5)).any() else np.nan,
        "frames_not_visible": int((vis == 0).sum()),
        "false_localizations (not visible)": int((loc & (vis == 0)).sum()),
        "frame_err_max_visible median [scene px]": float(np.nanmedian(frame_err)) if loc.any() else np.nan,
        "frame_err_max_visible p95 [scene px]": float(np.nanpercentile(frame_err, 95)) if loc.any() else np.nan,
        "frames_err>3 scene px": int((frame_err > 3).sum()),
        "frames_err>10 scene px": int((frame_err > 10).sum()),
        "gaze_mapped [%]": 100 * m.mean(),
        "gaze_err_median [ref px]": float(np.median(e)) if len(e) else np.nan,
        "gaze_err_p95 [ref px]": float(np.percentile(e, 95)) if len(e) else np.nan,
        "gaze_err>20px [n]": int((e > 20).sum()),
        "mapped_without_target [n]": int((m & no_ref).sum()),
        "inside_flag_agreement [%]": 100 * float((g.loc[sel | (m & ~on), "gaze detected in reference image"].astype(str).str.upper().eq("TRUE") == on[sel | (m & ~on)]).mean()) if m.any() else np.nan,
        "occlusion_flag TP/FP/FN": f"{tp}/{fp}/{fn}",
        "ref_px_per_mm": round(w / (info["ref_width_m"] * 1000), 2),
        "seconds_per_frame": summ["localization"]["cache"]["localization_seconds"] / max(1, len(fl)),
    }
    return r


def _grid(w: int, h: int) -> np.ndarray:
    gx, gy = np.meshgrid(np.linspace(0, w - 1, 25), np.linspace(0, h - 1, 25))
    return np.column_stack([gx.ravel(), gy.ravel()])


def frame_errors(H_s2r: np.ndarray, H_true: np.ndarray, grid: np.ndarray, cam: CameraModel) -> tuple[float, float, float]:
    """Error of one frame's homography over the visible part of the reference: (largest, undistorted scene px;
    median and largest, reference px: true scene position mapped through the estimate)."""
    und, _ = apply_homography(H_true, grid)
    px = cam.distort_points(und)
    vis = np.isfinite(px).all(1) & (px[:, 0] >= 0) & (px[:, 0] < cam.width) & (px[:, 1] >= 0) & (px[:, 1] < cam.height)
    if not vis.any():
        return np.nan, np.nan, np.nan
    scene = np.linalg.norm(apply_homography(np.linalg.inv(H_s2r), grid[vis])[0] - und[vis], axis=1)
    ref = np.linalg.norm(apply_homography(H_s2r, und[vis])[0] - grid[vis], axis=1)
    return float(scene.max()), float(np.median(ref)), float(ref.max())


def _stats(prefix: str, e: np.ndarray) -> dict:
    e = np.asarray(e, dtype=float)
    return {f"{prefix} median": float(np.median(e)) if len(e) else np.nan, f"{prefix} p95": float(np.percentile(e, 95)) if len(e) else np.nan,
            f"{prefix} max": float(e.max()) if len(e) else np.nan}


def evaluate_tracking(name: str, synth: Path, off: Path, on: Path, sc: Scenario) -> dict:
    """Coverage with and without tracking; error of tracked frames and of gaze mapped through them (development plan 6)."""
    gt = pd.read_csv(synth / "ground_truth_gaze.csv")
    ft = pd.read_csv(synth / "ground_truth_frames.csv")
    Hgt = np.load(synth / "ground_truth_homographies.npy")
    fl = pd.read_csv(on / "frame_localizations.csv")
    g_off, g_on = pd.read_csv(off / "gaze_mapped.csv"), pd.read_csv(on / "gaze_mapped.csv")
    info = json.loads((on / "summary.json").read_text())["localization"]["tracking"]
    st = fl["localization status"].astype(str).to_numpy()
    loc, trk = st == "localized", st == "tracked"
    vis, t = ft["gt visible fraction"].to_numpy(), ft["t [s]"].to_numpy()
    away = np.zeros(len(t), bool)
    for a, b in sc.look_away:
        away |= (t >= a) & (t <= b)
    ref = cv2.imread(str(synth / "reference.png"))
    grid, cam = _grid(ref.shape[1], ref.shape[0]), CameraModel.neon_typical()
    hcols = [f"h{r}{c}" for r in (1, 2, 3) for c in (1, 2, 3)]
    err = {k: np.array([frame_errors(fl.loc[i, hcols].to_numpy(float).reshape(3, 3), Hgt[i], grid, cam) for i in np.flatnonzero(m)]).reshape(-1, 3)
           for k, m in (("tracked", trk), ("localized", loc))}
    on_ref = gt["gt on reference"].to_numpy(bool)
    gerr = np.hypot(g_on["gaze position in reference image x [px]"] - gt["gt reference x [px]"],
                    g_on["gaze position in reference image y [px]"] - gt["gt reference y [px]"]).to_numpy()
    m_on = g_on["mapping status"].eq("mapped").to_numpy()
    via = g_on["mapped via tracked frame"].astype(str).str.upper().eq("TRUE").to_numpy()
    v50 = vis >= 0.5
    r = {
        "scenario": name, "frames": len(fl), "gaps": info["gaps"], "gaps > max": info["gaps_longer_than_max"],
        "frames tracked": int(trk.sum()),
        "localized of visible>=50% [%]": 100 * loc[v50].mean() if v50.any() else np.nan,
        "with tracking [%]": 100 * (loc | trk)[v50].mean() if v50.any() else np.nan,
        "tracked, reference not visible [n]": int((trk & (vis == 0)).sum()),
        "tracked in look-away [n]": int((trk & away).sum()),
        **_stats("tracked frames: median ref err [px]", err["tracked"][:, 1]),
        "tracked frames: max ref err [px]": float(np.nanmax(err["tracked"][:, 2])) if trk.any() else np.nan,
        "tracked frames: max scene err [px]": float(np.nanmax(err["tracked"][:, 0])) if trk.any() else np.nan,
        "localized frames: median ref err [px]": float(np.nanmedian(err["localized"][:, 1])) if loc.any() else np.nan,
        "localized frames: max scene err [px]": float(np.nanmax(err["localized"][:, 0])) if loc.any() else np.nan,
        "gaze mapped without [%]": 100 * g_off["mapping status"].eq("mapped").mean(), "gaze mapped with [%]": 100 * m_on.mean(),
        "gaze via tracked [n]": int((m_on & via & on_ref).sum()),
        **_stats("gaze via tracked err [ref px]", gerr[m_on & via & on_ref]),
        **_stats("gaze via localized err [ref px]", gerr[m_on & ~via & on_ref]),
        "rejected": json.dumps(info["rejected"], sort_keys=True), "tracking seconds": info["seconds"],
    }
    return r


def bonus_levels(name: str, synth: Path, levels=(2, 3), workers: int | None = None) -> list[dict]:
    """Speed/accuracy levels 2-3 with tracking into the frames they skip, against level 5 (measurement only:
    ``fill_skipped`` is not offered by the CLI or the plugin). Gaze error on the reference, ref px."""
    gt = pd.read_csv(synth / "ground_truth_gaze.csv")
    on_ref = gt["gt on reference"].to_numpy(bool)
    rows = []
    for level, fill in [(5, False)] + [(lv, f) for lv in levels for f in (False, True)]:
        step, scale, _ = QUALITY_LEVELS[level]
        cfg = MapperConfig(localizer=LocalizerConfig(scene_scale=scale))
        rec = load_recording(synth / "cloud")
        ref = ReferenceModel.from_file(synth / "reference.png", cfg.localizer)
        t0 = time.perf_counter()
        table, localizer, _ = get_localization(rec, ref, cfg, (0, rec.n_frames), None, workers, frame_step=step)
        t_loc = time.perf_counter() - t0
        t_trk, n_trk = 0.0, 0
        if fill:
            table, info = track_gaps(rec, localizer, table, (0, rec.n_frames), TrackingConfig(enabled=True), fill_skipped=True)
            t_trk, n_trk = info["seconds"], info["frames_tracked"]
        mcfg = mapping_config_for_step(cfg, step, rec.frame_timestamps_ns).mapping
        g = map_gaze(rec.gaze, table, rec.camera, mcfg, rec.recording_id)
        rec.close()
        m = g["mapping status"].eq("mapped").to_numpy()
        e = np.hypot(g["gaze position in reference image x [px]"] - gt["gt reference x [px]"],
                     g["gaze position in reference image y [px]"] - gt["gt reference y [px]"]).to_numpy()[m & on_ref]
        rows.append({"scenario": name, "level": level, "tracking into skipped frames": fill, "frames tracked": n_trk,
                     "gaze mapped [%]": 100 * m.mean(), "gaze err median [ref px]": float(np.median(e)),
                     "gaze err p95 [ref px]": float(np.percentile(e, 95)), "gaze err max [ref px]": float(e.max()),
                     "seconds per frame": (t_loc + t_trk) / rec.n_frames, "of which tracking [s]": t_trk})
    return rows


def _write(df: pd.DataFrame, out: Path, stem: str) -> None:
    df.to_csv(out / f"{stem}.csv", index=False)
    meta = f"opencv {cv2.__version__}, numpy {np.__version__}, python {platform.python_version()}, {platform.machine()}"
    try:
        table = df.round(2).to_markdown(index=False)
    except ImportError:  # tabulate (extra "bench") not installed: plain pipe table
        rows = [list(map(str, df.columns)), ["---"] * len(df.columns)] + [list(map(str, r)) for r in df.round(2).itertuples(index=False)]
        table = "\n".join("| " + " | ".join(r) + " |" for r in rows)
    (out / f"{stem}.md").write_text(f"Environment: {meta}\n\n" + table + "\n")
    print(df.round(2).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("benchmark_runs"))
    ap.add_argument("--quick", action="store_true", help="2-second recordings (smoke test)")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--tracking", action="store_true", help="also map every scenario with tracking on (tracking_results.*)")
    ap.add_argument("--tracking-config", default="{}", help="JSON with tracking settings for --tracking, e.g. '{\"max_gap_frames\": 6}'")
    ap.add_argument("--bonus", action="store_true", help="levels 2-3 with tracking into skipped frames vs level 5 (tracking_levels.*)")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tracking_cfg = MapperConfig(tracking=TrackingConfig(**{"enabled": True, **json.loads(args.tracking_config)}))
    rows, trows, brows = [], [], []
    for name, sc in SCENARIOS.items():
        if args.only and name not in args.only:
            continue
        if args.quick:
            sc = replace(sc, duration_s=2.0, occluder=[(0.5, 1.5)] if sc.occluder else [], look_away=[(0.8, 1.4)] if sc.look_away else [],
                         head_turns=[(0.5, 0.15, 12.0), (1.3, 0.2, -12.0)] if sc.head_turns else [])
        synth = args.out / name / "synthetic"
        if not (synth / "ground_truth_gaze.csv").exists():
            t = time.time()
            generate_recording(synth, sc)
            print(f"[{name}] generated in {time.time() - t:.0f} s", flush=True)
        if args.bonus:
            if name in BONUS_SCENARIOS:
                brows += bonus_levels(name, synth, workers=args.workers)
                print(f"[{name}] levels {brows[-5:]}", flush=True)
            continue
        configs = {name: MapperConfig()}
        if name == "baseline":
            configs.update(VARIANTS)
        if args.tracking:
            configs[name + "+tracking"] = tracking_cfg
        cache = args.out / name / "cache"  # the run with tracking reuses the localizations of the run without
        shutil.rmtree(cache, ignore_errors=True)
        for label, cfg in configs.items():
            out = args.out / name / ("out_" + label.replace("+", "_"))
            try:
                run(synth / "cloud", synth / "reference.png", out, cfg, validation_video=False, workers=args.workers,
                    cache_dir=cache if label in (name, name + "+tracking") else None)
                rows.append(evaluate(label, synth, out, {"ref_width_m": sc.ref_width_m}))
                if label.endswith("+tracking"):
                    trows.append(evaluate_tracking(name, synth, args.out / name / f"out_{name}", out, sc))
                    print(f"[{label}] {trows[-1]}", flush=True)
            except ValueError as exc:  # e.g. reference without enough texture
                rows.append({"scenario": label, "error": str(exc)})
            print(f"[{label}] {rows[-1]}", flush=True)
    if args.bonus:
        _write(pd.DataFrame(brows), args.out, "tracking_levels")
        return
    _write(pd.DataFrame(rows), args.out, "benchmark_results")
    if trows:
        _write(pd.DataFrame(trows), args.out, "tracking_results")


if __name__ == "__main__":
    main()
