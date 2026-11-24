"""Shared fixtures. Synthetic data are generated deterministically into pytest's tmp dirs."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from neon_rim.camera import CameraModel  # noqa: E402
from neon_rim.synthetic import Scenario, generate_recording, make_background_image, make_reference_image  # noqa: E402


@pytest.fixture(scope="session")
def poster() -> np.ndarray:
    return make_reference_image(seed=5, width=600, height=800)


@pytest.fixture(scope="session")
def backdrop() -> np.ndarray:
    return make_background_image(seed=9, width=1400, height=1100, n_distractors=6)


def warp_into_scene(reference: np.ndarray, background: np.ndarray, H_ref2scene: np.ndarray, size=(1000, 800)) -> np.ndarray:
    """Pinhole 'scene' image: background with the reference pasted through a known homography."""
    w, h = size
    scene = cv2.resize(background, (w, h), interpolation=cv2.INTER_AREA)
    warped = cv2.warpPerspective(reference, H_ref2scene, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full(reference.shape[:2], 255, np.uint8), H_ref2scene, (w, h), flags=cv2.INTER_NEAREST)
    scene[mask > 0] = warped[mask > 0]
    return scene


@pytest.fixture(scope="session")
def pinhole_camera() -> CameraModel:
    return CameraModel.pinhole(1000, 800, focal=900.0)


@pytest.fixture(scope="session")
def e2e_recording(tmp_path_factory) -> object:
    """4-s Neon-like recording (1600x1200, lens distortion, 200 Hz gaze) with a look-away and an occluder."""
    out = tmp_path_factory.mktemp("synthetic_e2e")
    sc = Scenario(name="e2e", seed=7, duration_s=4.0, look_away=[(1.0, 1.7)], occluder=[(2.6, 3.4)])
    return generate_recording(out, sc, formats=("cloud", "native"))


@pytest.fixture(scope="session")
def e2e_run(e2e_recording, tmp_path_factory):
    from neon_rim.pipeline import run

    out = tmp_path_factory.mktemp("e2e_out")
    return run(e2e_recording.cloud_dir, e2e_recording.reference_path, out, validation_video=True, cache_dir=out / ".cache")


def tree_digest(path: Path) -> dict:
    import hashlib

    return {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(path.rglob("*")) if p.is_file()}
