"""Speed and accuracy of `neon-rim screen` modes on a real recording (development plan item 3).

    python benchmarks/screening_benchmark.py decode REC --start-ns S --end-ns E
    python benchmarks/screening_benchmark.py run VARIANT REC REFS OUT --start-ns S --end-ns E --workers 8
    python benchmarks/screening_benchmark.py votes OUT/baseline REC REFS
    python benchmarks/screening_benchmark.py simulate OUT/baseline [--coarse-step 12]
    python benchmarks/screening_benchmark.py compare OUT/baseline OUT/VARIANT [--old-found CSV]

``run`` writes the screening outputs, ``pairs.npz`` (status, inliers and homography of every
analysed reference x grid frame) and ``bench.json`` (times, machine, settings) to OUT/VARIANT.
``simulate`` replays coarse-to-fine (and, after ``votes``, the pre-selection that was measured and not
kept, docs/testing.md 1k) on the baseline's results. Run one job at a time on an otherwise idle machine:
timings are invalid when jobs share the CPU. The baseline can be run with an older neon-rim
(PYTHONPATH=<old src>); it then uses that code's defaults.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import neon_rim
from neon_rim import batch
from neon_rim.pipeline import frame_range_for_window
from neon_rim.recording import load_recording

# settings of each variant; "baseline" = every speed-up off (= `neon-rim screen --exhaustive`)
OFF = {"coarse_step": None, "matching": "bf", "skip_unworn": False}
VARIANTS = {
    "baseline": OFF,
    "coarse": {**OFF, "coarse_step": 12},
    "blas": {**OFF, "matching": "blas"},
    "skip-unworn": {**OFF, "skip_unworn": True},
    "combined": {},  # the defaults of `neon-rim screen`
}


def _window(args) -> tuple[int, int] | None:  # as `neon-rim screen --start-ns/--end-ns`
    if args.start_ns is None and args.end_ns is None:
        return None
    return (-(2**62) if args.start_ns is None else args.start_ns, 2**62 if args.end_ns is None else args.end_ns)


def _machine() -> dict:
    return {"machine": platform.machine(), "cpu": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                                                 text=True).stdout.strip() or platform.processor(),
            "cores": os.cpu_count(), "python": platform.python_version(), "neon_rim": neon_rim.__version__,
            "neon_rim_path": str(Path(neon_rim.__file__).parent)}


def cmd_decode(args) -> None:
    """Lower bound: read the window's frames exactly as the screening does, without any matching."""
    import cv2  # noqa: PLC0415

    t0 = time.perf_counter()
    rec = load_recording(args.recording)
    a, b = frame_range_for_window(rec.frame_timestamps_ns, _window(args), 0)
    grid = set(range(a, b, args.step))
    t1 = time.perf_counter()
    for i, frame in rec.frames(a, b):
        if i in grid:
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    t2 = time.perf_counter()
    rec.close()
    print(json.dumps({"frames": [a, b - 1], "frames decoded": b - a, "grid frames": len(grid), "decode_seconds": round(t2 - t1, 1),
                      "load_seconds": round(t1 - t0, 1), **_machine()}, indent=1))


def cmd_run(args) -> None:
    out = Path(args.out) / args.variant
    params = inspect.signature(batch.screen).parameters
    settings = VARIANTS[args.variant]
    missing = [k for k in settings if k not in params and settings[k] != OFF.get(k)]
    if missing:
        raise SystemExit(f"this neon-rim has no {missing}: cannot run variant {args.variant}")
    kwargs = {k: v for k, v in settings.items() if k in params}
    kept = {}
    original = batch.load_references

    def keep_refs(*a, **k):  # keep the per-reference results that screen() builds internally
        kept["refs"] = original(*a, **k)
        return kept["refs"]

    batch.load_references = keep_refs
    t0 = time.perf_counter()
    meta = batch.screen(args.recording, args.references, out, window=_window(args), workers=args.workers, **kwargs)
    wall = time.perf_counter() - t0
    batch.load_references = original

    rec = load_recording(args.recording)
    a, b = frame_range_for_window(rec.frame_timestamps_ns, meta["window_ns"] and tuple(meta["window_ns"]), 0)
    rec.close()
    grid = np.arange(a, b, meta["step"])
    refs = [r for r in kept["refs"] if r.model is not None]
    status = np.array([[s or "" for s in r.status] for r in refs], dtype=object)
    inliers = np.array([list(r.inliers) for r in refs], dtype=np.int64)
    H = np.full((len(refs), len(grid), 3, 3), np.nan)
    for n, r in enumerate(refs):
        for k, h in r.H.items():
            H[n, k] = h
    np.savez_compressed(out / "pairs.npz", grid=grid, names=np.array([r.name for r in refs]), status=status.astype(str),
                        inliers=inliers, H=H, sizes=np.array([(r.model.width, r.model.height) for r in refs]))
    bench = {"variant": args.variant, "settings": kwargs, "workers": args.workers, "wall_seconds": round(wall, 1),
             "screening_seconds": meta["screening_seconds"], "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             **_machine()}
    (out / "bench.json").write_text(json.dumps(bench, indent=1))
    print(json.dumps(bench, indent=1))


def _pairs(run_dir: Path) -> dict:
    p = np.load(Path(run_dir) / "pairs.npz")
    return {k: p[k] for k in p.files}


def _votes(desc: np.ndarray, pool: np.ndarray, owner: np.ndarray, n_refs: int, ratio: float) -> np.ndarray:
    """Pre-selection score per image (measured, not kept): scene features whose nearest neighbour among every
    8th feature of all images passes the ratio test vote for the image that feature belongs to."""
    votes = np.zeros(n_refs, np.int64)
    for c in range(0, len(desc), 512):
        sim = desc[c:c + 512] @ pool.T  # cosine similarity of RootSIFT descriptors; distance^2 = 2 - 2 sim
        rows = np.arange(len(sim))
        best = sim.argmax(axis=1)
        s1 = sim[rows, best]
        sim[rows, best] = -np.inf
        ok = np.maximum(2 - 2 * s1, 0) < ratio**2 * np.maximum(2 - 2 * sim.max(axis=1), 0)
        votes += np.bincount(owner[best[ok]], minlength=n_refs)
    return votes


def cmd_votes(args) -> None:
    """Pre-selection votes of every image on every grid frame of the baseline (for `simulate`)."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    import cv2  # noqa: PLC0415

    from neon_rim.config import LocalizerConfig  # noqa: PLC0415
    from neon_rim.localization import FrameLocalizer  # noqa: PLC0415

    p = _pairs(args.baseline)
    meta = json.loads((Path(args.baseline) / "screening_meta.json").read_text())
    cfg = LocalizerConfig(scene_scale=meta["scene_scale"], max_ref_features=meta["max_ref_features"])
    refs = {r.name: r for r in batch.load_references(Path(args.references), cfg) if r.model is not None}
    models = [refs[n].model for n in p["names"]]
    pool = np.vstack([mdl.desc[::8] for mdl in models])
    owner = np.concatenate([np.full(len(mdl.desc[::8]), n) for n, mdl in enumerate(models)])
    rec = load_recording(args.recording)
    loc = FrameLocalizer(models[0], rec.camera, cfg)
    grid = {int(f): k for k, f in enumerate(p["grid"])}
    votes = np.zeros((len(models), len(grid)), np.int64)
    cv2.setNumThreads(1)

    def work(k, gray):
        votes[:, k] = _votes(loc.detect(gray).descriptors, pool, owner, len(models), cfg.ratio_test)

    with ThreadPoolExecutor(args.workers) as ex:
        futs = []
        for i, f in rec.frames(int(p["grid"][0]), int(p["grid"][-1]) + 1):
            if i in grid:
                futs.append(ex.submit(work, grid[i], cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)))
            while len(futs) > 2 * args.workers:  # bounded memory
                futs.pop(0).result()
        for f in futs:
            f.result()
    rec.close()
    np.save(Path(args.baseline) / "votes.npy", votes)
    print(f"votes for {votes.shape[0]} images x {votes.shape[1]} grid frames -> {Path(args.baseline) / 'votes.npy'}")


def cmd_simulate(args) -> None:
    """Choose the near-hit threshold from the baseline: inliers of the pairs that were not found, and what
    coarse-to-fine would have analysed and lost for each threshold (replayed with the screening's own scheduler)."""
    p = _pairs(args.baseline)
    found = p["status"] == "localized"
    inl = p["inliers"]
    nf = inl[~found]
    print(f"{found.sum()} found pairs; {nf.size} not-found pairs, their inliers: "
          + ", ".join(f"p{q} {np.percentile(nf, q):.0f}" for q in (50, 90, 99, 99.9)) + f", max {nf.max()}")
    print("inliers >= t among not-found pairs: " + ", ".join(f"{t}: {(nf >= t).sum()}" for t in range(8, 26, 2)))
    m = args.coarse_step // args.step
    n_refs, n = inl.shape
    votes_file = Path(args.baseline) / "votes.npy"
    votes = np.load(votes_file) if votes_file.exists() else None

    def replay(t: int | None, m: int, k_pre: int = 0):
        """Pairs analysed by coarse-to-fine (near hit t, None = found only) with pre-selection of k_pre on the first pass."""
        done = np.zeros_like(found)
        seed = found | (inl >= t) if t is not None else found

        def analyse(todo):
            out = []
            for k, refs in todo.items():
                if k_pre and not done.any() and len(refs) > k_pre:  # first pass: the k_pre images with most votes
                    refs = sorted(sorted(refs, key=lambda r: -votes[r, k])[:k_pre])
                out += [(k, r, bool(seed[r, k])) for r in refs]
            for k, r, _ in out:
                done[r, k] = True
            return out

        batch._coarse_to_fine(n, n_refs, m, np.zeros(n, bool), analyse)
        return done

    def lost_names(done):
        return ", ".join(f"{p['names'][r][-5:-2]}@{p['grid'][k]}({inl[r, k]})" for r, k in zip(*np.nonzero(found & ~done)))

    print(f"\ncoarse step {args.coarse_step} (every {m}th grid frame); pairs = image x grid frame")
    print("| near-hit inliers | not-found pairs >= t [%] | pairs analysed [%] | frames analysed | found pairs lost | lost (image@frame(inliers)) |")
    print("|---|---|---|---|---|---|")
    for t in range(args.min_t, 26):
        done = replay(t, m)
        print(f"| {t} | {100 * (nf >= t).mean():.2f} | {100 * done.mean():.1f} | {int(done.any(axis=0).sum())} of {n} | "
              f"{int((found & ~done).sum())} | {lost_names(done)} |")
    if votes is None:
        return
    rank = (-votes).argsort(axis=0, kind="stable").argsort(axis=0, kind="stable") + 1  # 1 = most votes in that frame
    for label, sel in (("found", found), (f"near hit (>= {args.t}, not found)", ~found & (inl >= args.t))):
        print(f"\nvote rank among {n_refs} of {label} pairs ({sel.sum()}): " + ", ".join(
            f"<= {q}: {(rank[sel] <= q).sum()}" for q in (1, 2, 3, 4, 6, 8, 10)) + f"; worst {rank[sel].max() if sel.any() else '-'}")
    print("\n| pre-selection k | alone: pairs analysed [%] | alone: found lost | with coarse-to-fine (near hit "
          f"{args.t}): pairs analysed [%] | lost |\n|---|---|---|---|---|")
    for k_pre in (2, 3, 4, 6, 8, 10):
        alone, both = replay(None, 1, k_pre), replay(args.t, m, k_pre)
        print(f"| {k_pre} | {100 * alone.mean():.1f} | {int((found & ~alone).sum())} {lost_names(alone)} | {100 * both.mean():.1f} | "
              f"{int((found & ~both).sum())} {lost_names(both)} |")


def _corners_in_frame(H_s2r: np.ndarray, size) -> np.ndarray:
    w, h = size
    c = np.array([[-0.5, -0.5, 1], [w - 0.5, -0.5, 1], [w - 0.5, h - 0.5, 1], [-0.5, h - 0.5, 1]])
    q = c @ np.linalg.inv(H_s2r).T
    return q[:, :2] / q[:, 2:]


def cmd_compare(args) -> None:
    """Acceptance numbers of a run against the baseline (development plan item 3)."""
    import pandas as pd  # noqa: PLC0415

    bdir, rdir = Path(args.baseline), Path(args.run)
    b, r = _pairs(bdir), _pairs(rdir)
    assert (b["grid"] == r["grid"]).all() and (b["names"] == r["names"]).all()
    tb, tr = (json.loads((d / "bench.json").read_text()) for d in (bdir, rdir))
    print(f"## {tr['variant']} vs {tb['variant']}  (settings {tr['settings']})\n")
    print(f"1. speed: screening {tb['screening_seconds']:.0f} s -> {tr['screening_seconds']:.0f} s = "
          f"{tb['screening_seconds'] / tr['screening_seconds']:.2f}x; wall {tb['wall_seconds']:.0f} s -> {tr['wall_seconds']:.0f} s = "
          f"{tb['wall_seconds'] / tr['wall_seconds']:.2f}x")
    fb, fr = b["status"] == "localized", r["status"] == "localized"
    short = [n[-5:-2] for n in b["names"]]
    lost = fb & ~fr
    print(f"2. found pairs kept: {(fb & fr).sum()} of {fb.sum()} ({100 * (fb & fr).sum() / max(1, fb.sum()):.1f} %); lost {lost.sum()}:")
    for i, k in zip(*np.nonzero(lost)):
        why = "not analysed" if r["status"][i, k] == "" else f"{r['status'][i, k]}, {r['inliers'][i, k]} inliers"
        print(f"   ...{short[i]} frame {b['grid'][k]}: baseline {b['inliers'][i, k]} inliers -> {why}")
    imgs_b, imgs_r = set(np.nonzero(fb.any(axis=1))[0]), set(np.nonzero(fr.any(axis=1))[0])
    print(f"3. images found: baseline {sorted(short[i] for i in imgs_b)}, run {sorted(short[i] for i in imgs_r)}; "
          f"lost {sorted(short[i] for i in imgs_b - imgs_r)}")
    new = fr & ~fb
    print(f"4. new detections on the grid: {new.sum()} " + ", ".join(
        f"...{short[i]}@{b['grid'][k]} ({r['inliers'][i, k]} inliers; baseline {b['status'][i, k]} {b['inliers'][i, k]})" for i, k in zip(*np.nonzero(new))))
    ff = pd.read_csv(rdir / "screening_found_frames.csv")
    off = ff[~ff["scene frame index"].isin(b["grid"])]
    print(f"   found off the grid: {len(off)}" + "".join(f"\n   {x['reference']} frame {x['scene frame index']} ({x['inliers']} inliers)"
                                                     for _, x in off.iterrows()))
    both = fb & fr
    sizes = r.get("sizes", b.get("sizes"))  # same references in both runs
    if sizes is None:  # pairs.npz of an older version of this script: read the image sizes
        import cv2  # noqa: PLC0415

        files = {f.stem: f for f in Path(json.loads((bdir / "screening_meta.json").read_text())["references"]).iterdir()}
        sizes = np.array([cv2.imread(str(files[n])).shape[1::-1] for n in b["names"]])
    d = [np.linalg.norm(_corners_in_frame(b["H"][i, k], sizes[i]) - _corners_in_frame(r["H"][i, k], sizes[i]), axis=1).max()
         for i, k in zip(*np.nonzero(both))]
    if d:
        print(f"5. homography difference on {len(d)} shared found pairs (max corner distance, undistorted scene px): "
              f"median {np.median(d):.3f}, max {np.max(d):.3f}")
    cols = ["frames found", "first seen [mm:ss]", "last seen [mm:ss]", "visible time approx [s]", "gaze samples on image", "fixations on image"]
    sb, sr = (pd.read_csv(x / "screening_summary.csv").set_index("reference") for x in (bdir, rdir))
    names = [b["names"][i] for i in sorted(imgs_b | imgs_r)]
    side = pd.concat({"baseline": sb.loc[names, cols], tr["variant"]: sr.loc[names, cols]}, axis=1).swaplevel(axis=1)[cols]
    side.index = ["..." + n[-5:-2] for n in names]
    print("6. per image (baseline | run):\n" + side.to_string())
    gb, gr = sb.loc[names, "gaze samples on image"], sr.loc[names, "gaze samples on image"]
    print(f"   fixations on image equal: {bool((sb.loc[names, 'fixations on image'] == sr.loc[names, 'fixations on image']).all())}; "
          f"gaze samples on image within 5 %: {bool(((gr - gb).abs() <= 0.05 * gb).all())} (largest change "
          f"{((gr - gb).abs() / gb.clip(lower=1)).max() * 100:.1f} %)")
    if args.old_found:
        old = pd.read_csv(args.old_found)
        old = old[old["scene frame index"].between(b["grid"][0], b["grid"][-1])]
        cur = pd.read_csv(bdir / "screening_found_frames.csv")
        j = old.merge(cur, on=["reference", "scene frame index"], how="outer", suffixes=(" old", " new"), indicator=True)
        diff = j[(j["_merge"] != "both") | (j["inliers old"] != j["inliers new"])]
        print(f"\nbaseline vs {args.old_found} (frames {b['grid'][0]}-{b['grid'][-1]}): {len(old)} vs {len(cur)} found pairs, "
              f"{len(diff)} differences" + "".join(f"\n   {x['reference']} frame {x['scene frame index']}: inliers old {x['inliers old']}, "
                                                    f"new {x['inliers new']}" for _, x in diff.iterrows()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode")
    d.add_argument("recording")
    r = sub.add_parser("run")
    r.add_argument("variant", choices=sorted(VARIANTS))
    r.add_argument("recording")
    r.add_argument("references")
    r.add_argument("out")
    r.add_argument("--workers", type=int, default=8)
    for p in (d, r):
        p.add_argument("--start-ns", type=int)
        p.add_argument("--end-ns", type=int)
    d.add_argument("--step", type=int, default=3)
    v = sub.add_parser("votes")
    v.add_argument("baseline", help="OUT/baseline of a 'run'")
    v.add_argument("recording")
    v.add_argument("references")
    v.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("simulate")
    s.add_argument("baseline", help="OUT/baseline of a 'run'")
    s.add_argument("--coarse-step", type=int, default=12)
    s.add_argument("--step", type=int, default=3)
    s.add_argument("--min-t", type=int, default=6)
    s.add_argument("--t", type=int, default=getattr(batch, "NEAR_HIT_INLIERS", None),  # absent in neon-rim < 0.5
                   help="near-hit threshold for the pre-selection tables")
    c = sub.add_parser("compare")
    c.add_argument("baseline")
    c.add_argument("run")
    c.add_argument("--old-found", help="screening_found_frames.csv of an earlier run, compared with the baseline on its frames")
    args = ap.parse_args()
    {"decode": cmd_decode, "run": cmd_run, "votes": cmd_votes, "simulate": cmd_simulate, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
