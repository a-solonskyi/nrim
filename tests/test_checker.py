"""Reference image checker (development plan item 7)."""

import cv2
import numpy as np
import pytest

from neon_rim import checker
from neon_rim.cli import main
from neon_rim.synthetic import make_reference_image


@pytest.fixture(scope="module")
def images():
    return {"poster": make_reference_image(0), "low_texture": make_reference_image(0, style="low_texture"),
            "repetitive": make_reference_image(0, style="repetitive")}


def test_traffic_light_on_synthetic_images(images):
    """Acceptance: synthetic poster = good, low-texture and repetitive images = unlikely."""
    poster = checker.check_image(images["poster"], "poster")
    assert poster.rating == checker.GOOD and poster.advice == []
    assert poster.min_size <= checker.GOOD_MAX_SIZE and poster.max_angle >= checker.GOOD_MIN_ANGLE
    assert "detectable down to" in poster.detectability() and poster.texture_map is not None

    low = checker.check_image(images["low_texture"], "low")
    assert low.rating == checker.UNLIKELY and low.min_size is None and low.n_features <= checker.MIN_FEATURES  # 68 (OpenCV 5.1) / 100 (4.13)
    assert low.plain_share > 0.9 and any("Not found in the simulation" in a for a in low.advice)

    rep = checker.check_image(images["repetitive"], "rep")
    assert rep.rating == checker.UNLIKELY and rep.repeated_share > checker.UNLIKELY_REPEATED_SHARE
    assert any("repeat" in a for a in rep.advice)
    assert poster.repeated_share < checker.MAX_REPEATED_SHARE  # the measure separates the two


def test_single_checks_flag_their_problem(images):
    poster = images["poster"]
    blurred = checker.check_image(cv2.GaussianBlur(poster, (0, 0), 4), "blurred")
    assert blurred.sharpness < checker.MIN_SHARPNESS < checker.check_image(poster).sharpness
    assert blurred.rating == checker.RISKY and any("blurred" in a for a in blurred.advice)

    small = checker.check_image(cv2.resize(poster, (300, 400), interpolation=cv2.INTER_AREA), "small")
    assert small.rating != checker.GOOD and any("Low resolution" in a for a in small.advice)

    framed = cv2.copyMakeBorder(poster, 300, 300, 300, 300, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    assert checker._border_share(cv2.cvtColor(framed, cv2.COLOR_BGR2GRAY), None) == pytest.approx(1 - 1200 * 1600 / (1800 * 2200), abs=0.01)
    alpha = np.zeros(framed.shape[:2], np.uint8)
    alpha[300:-300, 300:-300] = 255  # transparent frame: the colour beneath is random, not uniform
    noisy = framed.copy()
    noisy[alpha == 0] = np.random.default_rng(0).integers(0, 255, (int((alpha == 0).sum()), 3))
    assert checker._border_share(cv2.cvtColor(noisy, cv2.COLOR_BGR2GRAY), alpha) == pytest.approx(0.52, abs=0.01)


def test_check_references_command(images, tmp_path, capsys):
    folder = tmp_path / "refs"
    folder.mkdir()
    cv2.imwrite(str(folder / "poster.jpg"), images["poster"])
    rgba = cv2.cvtColor(cv2.copyMakeBorder(images["poster"], 200, 200, 200, 200, cv2.BORDER_CONSTANT), cv2.COLOR_BGR2BGRA)
    rgba[:200, :, 3] = rgba[-200:, :, 3] = rgba[:, :200, 3] = rgba[:, -200:, 3] = 0
    cv2.imwrite(str(folder / "cutout.png"), rgba)
    (folder / "broken.jpg").write_bytes(b"not an image")
    (folder / "notes.txt").write_text("ignored")
    out = tmp_path / "report" / "check.html"
    assert main(["check-references", str(folder), "-o", str(out), "-q"]) == 0
    text = capsys.readouterr().out
    assert "good     poster.jpg" in text and "unlikely broken.jpg: could not read" in text and "notes" not in text
    cut = [line for line in text.splitlines() if "cutout.png" in line][0]
    assert cut.startswith("risky")  # transparent border
    page = out.read_text()
    assert page.count("<div class='card'>") == 3 and "Texture map" in page and "transparent border" in page
    assert main(["check-references", str(tmp_path / "empty_does_not_exist"), "-o", str(out)]) == 2
