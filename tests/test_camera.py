"""Lens model: undistortion accuracy over the whole Neon frame and validity limits."""

import json

import cv2
import numpy as np
import pytest

from neon_rim.camera import CameraModel


@pytest.fixture(scope="module")
def cam():
    return CameraModel.neon_typical()


def full_grid(step=8.0):
    gx, gy = np.meshgrid(np.arange(0, 1600, step), np.arange(0, 1200, step))
    return np.column_stack([gx.ravel(), gy.ravel()])


def test_undistort_roundtrip_whole_frame(cam):
    p = full_grid()
    u = cam.undistort_points(p)
    ok = np.isfinite(u).all(axis=1)
    assert ok.mean() > 0.98  # only the extreme corners can lie outside the model's valid range
    assert np.abs(cam.distort_points(u[ok]) - p[ok]).max() < 1e-5


def test_corners_outside_valid_range_are_nan_not_wrong(cam):
    u = cam.undistort_points(np.array([[0.0, 0.0], [1599.0, 1199.0]]))
    for row, src in zip(u, ([0.0, 0.0], [1599.0, 1199.0])):
        if np.isfinite(row).all():  # if a value is returned it must be exact
            assert np.abs(cam.distort_points(row[None])[0] - src).max() < 1e-5


def test_improvement_over_plain_opencv_at_periphery(cam):
    """Documents why the refinement exists: cv2.undistortPoints' default iterations are inexact at the edge."""
    p = np.array([[100.0, 600.0], [1500.0, 600.0], [800.0, 60.0], [150.0, 150.0]])
    ours = cam.undistort_points(p)
    plain = cv2.undistortPoints(p.reshape(-1, 1, 2), cam.K, cam.D, P=cam.K).reshape(-1, 2)
    assert np.abs(cam.distort_points(ours) - p).max() < 1e-5
    assert np.nanmax(np.abs(cam.distort_points(plain) - p)) > 0.5


def test_center_is_fixed_point(cam):
    c = cam.K[:2, 2][None]
    assert np.allclose(cam.undistort_points(c), c, atol=1e-9)


def test_nan_inputs_and_empty(cam):
    out = cam.undistort_points(np.array([[np.nan, 1.0], [800.0, 600.0]]))
    assert np.isnan(out[0]).all() and np.isfinite(out[1]).all()
    assert cam.undistort_points(np.zeros((0, 2))).shape == (0, 2)


def test_distort_beyond_valid_radius_is_nan(cam):
    far = cam.K[:2, 2] + 10 * cam.K[0, 0]
    assert np.isnan(cam.distort_points(far[None])).all()


def test_pinhole_is_identity():
    cam = CameraModel.pinhole(640, 480)
    p = np.array([[1.5, 2.5], [600.0, 400.0]])
    assert np.array_equal(cam.undistort_points(p), p)
    assert np.array_equal(cam.distort_points(p), p)


def test_scene_camera_json(tmp_path):
    K = [[890.0, 0, 800.0], [0, 890.0, 600.0], [0, 0, 1]]
    D = [-0.13, 0.11, 0.0, 0.0, 0.0, 0.17, 0.05, 0.02]
    f = tmp_path / "scene_camera.json"
    f.write_text(json.dumps({"camera_matrix": K, "dist_coefs": [D], "serial_number": "x", "version": "1"}))
    cam = CameraModel.from_scene_camera_json(f, 1600, 1200)
    assert np.allclose(cam.K, K) and np.allclose(cam.D, D) and cam.source == "scene_camera.json"


def test_scaled_intrinsics_consistent(cam):
    half = cam.scaled(0.5)
    p = np.array([[400.0, 300.0], [1400.0, 1000.0]])
    a = (cam.undistort_points(p) + 0.5) * 0.5 - 0.5
    b = half.undistort_points((p + 0.5) * 0.5 - 0.5)  # same points in the resized image
    assert np.abs(a - b).max() < 1e-6
