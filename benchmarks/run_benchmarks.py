"""Accuracy / robustness benchmark on synthetic Neon recordings with exact ground truth.

    python benchmarks/run_benchmarks.py --out benchmark_runs [--quick]

Writes ``benchmark_results.csv`` and ``benchmark_results.md`` into ``--out``. All
scenarios are deterministic (fixed seeds); results depend on the OpenCV version.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from neon_rim.config import LocalizerConfig, MapperConfig, MappingConfig
from neon_rim.localization import apply_homography
from neon_rim.pipeline import run
from neon_rim.synthetic import Scenario, generate_recording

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
}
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("benchmark_runs"))
    ap.add_argument("--quick", action="store_true", help="2-second recordings (smoke test)")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, sc in SCENARIOS.items():
        if args.only and name not in args.only:
            continue
        if args.quick:
            sc = replace(sc, duration_s=2.0, occluder=[(0.5, 1.5)] if sc.occluder else [], look_away=[(0.8, 1.4)] if sc.look_away else [])
        synth = args.out / name / "synthetic"
        if not (synth / "ground_truth_gaze.csv").exists():
            t = time.time()
            generate_recording(synth, sc)
            print(f"[{name}] generated in {time.time() - t:.0f} s", flush=True)
        configs = {name: MapperConfig()}
        if name == "baseline":
            configs.update(VARIANTS)
        for label, cfg in configs.items():
            out = args.out / name / ("out_" + label.replace("+", "_"))
            try:
                run(synth / "cloud", synth / "reference.png", out, cfg, validation_video=False, cache_dir=None)
                rows.append(evaluate(label, synth, out, {"ref_width_m": sc.ref_width_m}))
            except ValueError as exc:  # e.g. reference without enough texture
                rows.append({"scenario": label, "error": str(exc)})
            print(f"[{label}] {rows[-1]}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "benchmark_results.csv", index=False)
    meta = f"opencv {cv2.__version__}, numpy {np.__version__}, python {platform.python_version()}, {platform.machine()}"
    (args.out / "benchmark_results.md").write_text(f"Environment: {meta}\n\n" + df.round(2).to_markdown(index=False) + "\n")
    print(df.round(2).to_string())


if __name__ == "__main__":
    main()
