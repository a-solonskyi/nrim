"""Interactive HTML report (development plan 4c): self-contained, and its numbers equal the CSV files.

The page computes its numbers in JavaScript; the check runs the real page in headless Google Chrome
(skipped when Chrome is not installed) and compares them with pandas computations on the CSVs.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CHROME_CANDIDATES = [os.environ.get("CHROME", ""), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                     shutil.which("google-chrome") or "", shutil.which("chromium") or "", shutil.which("chromium-browser") or ""]
CHROME = next((c for c in CHROME_CANDIDATES if c and Path(c).exists()), None)
needs_chrome = pytest.mark.skipif(CHROME is None, reason="Google Chrome / Chromium not installed")


def embedded_data(html: str) -> dict:
    return json.loads(re.search(r"const D = (.*?);\n", html).group(1))


def chrome(tmp_path: Path, url: str, *args: str) -> str:
    # --proxy-server to a closed port: any network request would fail, so the page must work offline
    r = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                        "--proxy-server=127.0.0.1:9", "--proxy-bypass-list=<-loopback>",
                        f"--user-data-dir={tmp_path / 'chrome-profile'}", "--virtual-time-budget=10000", *args, url],
                       capture_output=True, text=True, timeout=120)
    return r.stdout


def page_numbers(dom: str) -> dict:
    assert 'data-ready="1"' in dom, "page did not finish rendering (JavaScript error?)"
    return {k: float(v) for k, v in re.findall(r'id="([\w-]+)" data-value="([^"]*)"', dom)}


def csv_numbers(out: Path, t0_ns: int, lo_ms: float, hi_ms: float) -> dict:
    """The page's numbers, computed independently from the CSV files (same time rule: lo <= t <= hi)."""
    rel = lambda s: np.round((s.astype("int64") - t0_ns) / 1e6)  # noqa: E731
    g = pd.read_csv(out / "gaze_mapped.csv")
    fx = pd.read_csv(out / "fixations_mapped.csv")
    fr = pd.read_csv(out / "frame_localizations.csv")
    dt_ms = float(np.median(np.diff(g["timestamp [ns]"].to_numpy()))) / 1e6
    gw = g[g["mapping status"] != "outside_window"]
    gw = gw[rel(gw["timestamp [ns]"]).between(lo_ms, hi_ms)]
    mapped = gw["mapping status"] == "mapped"
    inside = mapped & (gw["gaze detected in reference image"] == True)  # noqa: E712 - empty cells are NaN
    fr = fr[rel(fr["timestamp [ns]"]).between(lo_ms, hi_ms)]
    fx = fx[rel(fx["start timestamp [ns]"]).between(lo_ms, hi_ms)]
    fm = fx["mapping status"] == "mapped"
    fi = fm & (fx["fixation detected in reference image"] == True)  # noqa: E712
    n = {
        "frames-window": len(fr), "frames-analysed": int((fr["localization status"] != "not_processed").sum()),
        "frames-localized": int((fr["localization status"] == "localized").sum()),
        "gaze-window": len(gw), "gaze-mapped": int(mapped.sum()), "gaze-inside": int(inside.sum()),
        "gaze-dwell-s": inside.sum() * dt_ms / 1000,
        "fix-window": len(fx), "fix-mapped": int(fm.sum()), "fix-inside": int(fi.sum()),
        "fix-dur-s": fx.loc[fi, "duration [ms]"].sum() / 1000,
    }
    n |= {f"status-{k}": v for k, v in gw["mapping status"].value_counts().items()}
    return n


def test_report_is_self_contained(e2e_run):
    path = e2e_run.out_dir / "report.html"
    html = path.read_text(encoding="utf-8")
    assert path.stat().st_size < 15e6 and e2e_run.summary["outputs"]["report"]["file"] == "report.html"
    # no network: no external scripts, styles, images, fonts or links (the SVG namespace URI is not fetched)
    assert not re.search(r"""(src|href)\s*=\s*["']?\s*(https?:)?//|url\(\s*["']?https?:|@import|<link\b""", html, re.I)
    assert "<script src" not in html
    d = embedded_data(html)
    assert d["image"]["src"].startswith("data:image/jpeg;base64,") and (d["image"]["width"], d["image"]["height"]) == (1200, 1600)
    assert {"gaze_mapped.csv", "fixations_mapped.csv", "frame_localizations.csv", "summary.json"} <= set(d["files"])
    assert set(d["heatmap"]["palettes"]) == {"blue", "orange", "green", "purple", "grey", "viridis", "magma", "inferno", "cividis"}


@needs_chrome
@pytest.mark.parametrize("range_s", [None, (1.0, 3.0)])
def test_report_numbers_equal_csv(e2e_run, tmp_path, range_s):
    out = e2e_run.out_dir
    d = embedded_data((out / "report.html").read_text(encoding="utf-8"))
    t0 = int(d["t0_ns"])
    url = (out / "report.html").as_uri() + (f"#range={range_s[0]},{range_s[1]}" if range_s else "")
    page = page_numbers(chrome(tmp_path, url, "--dump-dom"))
    if range_s:
        lo, hi = 1000 * range_s[0], 1000 * range_s[1]
    else:
        all_t = d["gaze"]["t"] + d["frames"]["t"] + d["fixations"]["t"]
        lo, hi = min(all_t), max(all_t)
    want = csv_numbers(out, t0, lo, hi)
    assert set(want) <= set(page)
    for k, v in want.items():
        assert page[k] == pytest.approx(v, abs=1e-6 if k[-2:] != "-s" else 0.005), k  # durations: 0.1 ms rounding per fixation
    if range_s is None:  # whole window: also equal to summary.json
        s = e2e_run.summary
        assert page["frames-analysed"] == s["localization"]["frames_analysed"]
        assert page["frames-localized"] == s["localization"]["frames_localized"]
        assert (page["gaze-window"], page["gaze-mapped"], page["gaze-inside"]) == (
            s["gaze"]["samples_in_window"], s["gaze"]["mapped"], s["gaze"]["mapped_inside_reference"])
        assert (page["fix-window"], page["fix-mapped"], page["fix-inside"]) == (
            s["fixations"]["fixations_in_window"], s["fixations"]["mapped"], s["fixations"]["mapped_inside_reference"])
    else:
        assert 0 < page["gaze-window"] < e2e_run.summary["gaze"]["samples_in_window"]  # the filter did something


@needs_chrome
def test_report_screenshot(e2e_run, tmp_path):
    shot = tmp_path / "report.png"
    chrome(tmp_path, (e2e_run.out_dir / "report.html").as_uri(), "--window-size=1400,1000", "--hide-scrollbars", f"--screenshot={shot}")
    import cv2

    img = cv2.imread(str(shot))
    assert img is not None and img.shape[:2] == (1000, 1400)
    fig = img[170:900, 20:1000].astype(int)  # reference image area: heatmap (blue) and scanpath drawn
    blue = (fig[..., 0] - fig[..., 2] > 60).mean()
    assert blue > 0.005, "no heatmap/scanpath colour on the page"


@needs_chrome
def test_report_without_fixations(e2e_run, tmp_path):
    from neon_rim.config import HeatmapConfig
    from neon_rim.report import write_report

    s = e2e_run.summary
    write_report(tmp_path, cv2_read(next(e2e_run.out_dir.glob("reference_image.*"))), e2e_run.gaze, None,
                 e2e_run.table.to_frame("x"), (0, len(e2e_run.table)), s, HeatmapConfig(palette="viridis"))
    page = page_numbers(chrome(tmp_path, (tmp_path / "report.html").as_uri(), "--dump-dom"))
    assert page["gaze-mapped"] == s["gaze"]["mapped"] and "fix-window" not in page


def test_report_interaction(e2e_run):
    """Hover info, play-through, time range, palette and weighting switches (Qt WebEngine, offscreen)."""
    import sys

    pytest.importorskip("PySide6.QtWebEngineCore", reason="Qt WebEngine not installed")
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("report_interaction.py")), str(e2e_run.out_dir / "report.html")],
                       capture_output=True, text=True, timeout=120, env=env)
    res = json.loads(r.stdout[r.stdout.index("{"):])
    assert res["ready"] == "1" and res["circles_all"] == e2e_run.summary["fixations"]["mapped_inside_reference"]
    assert res["hover"].startswith("Fixation ") and "mapped gaze samples" in res["hover"]
    assert res["play"] == "Pause"
    play = json.loads(res["during_play"])
    assert play["playing"] and play["ph"] > -150 and play["circles"] < res["circles_all"]  # moved; scanpath builds up
    rng = json.loads(res["range"])
    assert (rng["a"], rng["b"]) == (1000, 3000) and 0 < float(rng["gaze"]) < e2e_run.summary["gaze"]["samples_in_window"]
    assert "palette: magma" in res["palette"]
    w = json.loads(res["weight"])
    assert w["n"] == w["inside"] > 0  # gaze heatmap: every on-image sample of the selected range


def cv2_read(path: Path):
    import cv2

    img = cv2.imread(str(path))
    assert img is not None
    return img
