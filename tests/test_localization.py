"""Localization of a planar reference under known transforms (pinhole) and rejection of non-matches.

Declared tolerances (reference px, reference 600x800): max error over a 7x7 grid
<= 0.5 px for mild similarity transforms, <= 2.5 px for small/sheared/perspective views.
"""

import cv2
import numpy as np
import pytest

from conftest import warp_into_scene
from neon_rim.config import LocalizerConfig
from neon_rim.localization import (
    LOCALIZED,
    FrameLocalizer,
    ReferenceModel,
    apply_homography,
    sift_keypoint_offset,
)
from neon_rim.synthetic import make_reference_image


def H_sim(s, ang, tx, ty):
    c, si = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    return np.array([[s * c, -s * si, tx], [s * si, s * c, ty], [0, 0, 1.0]])


GRID = np.column_stack([v.ravel() for v in np.meshgrid(np.linspace(0, 599, 7), np.linspace(0, 799, 7))])

KNOWN = [
    ("frontal", H_sim(0.8, 0, 260, 60), 0.5),
    ("rotation_30", H_sim(0.7, 30, 450, 40), 0.5),
    ("rotation_180", H_sim(0.7, 180, 700, 700), 0.5),
    ("small_distant", H_sim(0.25, 10, 400, 300), 2.5),
    ("shear", np.array([[0.7, 0.3, 200], [0.05, 0.75, 80], [0, 0, 1.0]]), 2.5),
    ("perspective", np.array([[0.6, 0.05, 250], [0.02, 0.7, 60], [4e-4, 1e-4, 1.0]]), 2.5),
    ("partially_outside_frame", H_sim(1.2, 0, -400, -150), 0.5),
]


@pytest.fixture(scope="module")
def localizer(poster, pinhole_camera):
    return FrameLocalizer(ReferenceModel(poster), pinhole_camera)


@pytest.mark.parametrize("name,H,tol", KNOWN, ids=[k[0] for k in KNOWN])
def test_known_transforms(localizer, poster, backdrop, name, H, tol):
    r = localizer.localize(warp_into_scene(poster, backdrop, H))
    assert r.status == LOCALIZED, r.status
    und, _ = apply_homography(H, GRID)
    est, _ = apply_homography(r.H_scene_to_ref, und)
    assert np.abs(est - GRID).max() <= tol


def test_direction_scene_to_reference(localizer, poster, backdrop):
    """H_scene_to_ref must map scene points to reference points (an inverted matrix fails this)."""
    H = H_sim(0.5, 15, 300, 150)
    r = localizer.localize(warp_into_scene(poster, backdrop, H))
    p_ref = np.array([[100.0, 700.0]])
    p_scene, _ = apply_homography(H, p_ref)
    mapped, _ = apply_homography(r.H_scene_to_ref, p_scene)
    wrong, _ = apply_homography(np.linalg.inv(r.H_scene_to_ref), p_scene)
    assert np.abs(mapped - p_ref).max() < 0.5
    assert np.abs(wrong - p_ref).max() > 50


@pytest.mark.parametrize("case", ["blank", "unrelated_poster", "background_only", "motion_blur", "grazing_view"])
def test_negative_cases_are_rejected(localizer, poster, backdrop, case):
    if case == "blank":
        scene = np.full((800, 1000, 3), 128, np.uint8)
    elif case == "unrelated_poster":  # same 'design family' (fonts, words) but a different poster
        scene = warp_into_scene(make_reference_image(77, 600, 800), backdrop, H_sim(0.8, 0, 260, 60))
    elif case == "background_only":
        scene = cv2.resize(backdrop, (1000, 800))
    elif case == "motion_blur":
        k = np.zeros((41, 41), np.float32)
        k[20, :] = 1 / 41
        scene = cv2.filter2D(warp_into_scene(poster, backdrop, H_sim(0.8, 0, 260, 60)), -1, k)
    else:
        scene = warp_into_scene(poster, backdrop, np.array([[0.15, 0.0, 450], [0.0, 0.8, 60], [1.2e-3, 0, 1.0]]))
    r = localizer.localize(scene)
    assert r.status != LOCALIZED and r.H_scene_to_ref is None


def test_repetitive_reference_is_not_localized(pinhole_camera, backdrop):
    """Identical tiles make every match ambiguous: the ratio test removes them - coverage is lost, nothing is mis-mapped."""
    rep = make_reference_image(3, 800, 800, "repetitive")
    loc = FrameLocalizer(ReferenceModel(rep), pinhole_camera)
    r = loc.localize(warp_into_scene(rep, backdrop, H_sim(0.8, 0, 180, 40)))
    assert r.status != LOCALIZED


def test_rejection_reasons_reported(localizer, backdrop):
    r = localizer.localize(cv2.resize(backdrop, (1000, 800)))
    assert r.status in ("too_few_matches", "too_few_inliers", "low_inlier_ratio", "implausible_geometry", "low_inlier_coverage", "photometric_mismatch")
    assert r.n_keypoints > 0


def test_strict_thresholds_reject(poster, backdrop, pinhole_camera):
    cfg = LocalizerConfig(min_inliers=100000)
    loc = FrameLocalizer(ReferenceModel(poster, cfg), pinhole_camera, cfg)
    assert loc.localize(warp_into_scene(poster, backdrop, H_sim(0.8, 0, 260, 60))).status == "too_few_inliers"


def test_sift_offset_is_measured_and_small():
    off = sift_keypoint_offset()
    assert 0.0 <= abs(off) < 0.5


def test_reference_coordinates_are_original_resolution(pinhole_camera, backdrop):
    """A large reference is analysed at reduced size; mapped coordinates must still be in original pixels."""
    big = make_reference_image(5, 1800, 2400)
    loc = FrameLocalizer(ReferenceModel(big), pinhole_camera)
    H = H_sim(0.8 / 3, 0, 260, 60)
    r = loc.localize(warp_into_scene(big, backdrop, H))
    g = GRID * 3
    und, _ = apply_homography(H, g)
    est, _ = apply_homography(r.H_scene_to_ref, und)
    assert np.abs(est - g).max() < 3.0  # = 1 px of the 600x800 working resolution


def test_similarity_grid_detects_local_occlusion(localizer, poster, backdrop):
    """A uniform patch over a textured part of the reference lowers the local similarity there."""
    H = H_sim(0.8, 0, 260, 60)
    scene = warp_into_scene(poster, backdrop, H)
    target = np.array([[225.0, 425.0]])  # textured cell (row 8, col 4) of the 600x800 poster
    c, _ = apply_homography(H, target)
    cv2.circle(scene, tuple(int(v) for v in c[0]), 45, (120, 150, 205), -1)
    r = localizer.localize(scene)
    assert r.localized
    row, col, _ = localizer.ref.grid_cell_of(np.vstack([target, [[275.0, 125.0]]]))
    occluded, clear = int(r.similarity_grid[row[0], col[0]]), int(r.similarity_grid[row[1], col[1]])
    assert -100 <= occluded < 30 and clear > 70


def test_similarity_undefined_on_untextured_reference_cells(localizer):
    """Cells without texture in the reference give no similarity value (occlusion cannot be judged there)."""
    ref = localizer.ref
    assert not ref.grid_textured[0, :].any() and not ref.grid_textured[:, 0].any()  # border ring excluded
    assert (~ref.grid_textured[1:-1, 1:-1]).any()


@pytest.mark.parametrize("case", ["frontal", "small_distant", "background_only"])
def test_blas_matching_equals_brute_force(poster, backdrop, pinhole_camera, case):
    """The matrix-product matcher of `neon-rim screen` finds exactly OpenCV's brute-force pairs, so the result is identical."""
    ref = ReferenceModel(poster)
    bf, blas = FrameLocalizer(ref, pinhole_camera), FrameLocalizer(ref, pinhole_camera, blas=True)
    H = {name: h for name, h, _ in KNOWN}.get(case)
    gray = cv2.cvtColor(warp_into_scene(poster, backdrop, H) if H is not None else cv2.resize(backdrop, (1000, 800)), cv2.COLOR_BGR2GRAY)
    feats = bf.detect(gray)
    pairs_bf = bf._match(bf._tools()[1], feats.descriptors)
    assert len(pairs_bf) > 0 and np.array_equal(blas._match_blas(feats.descriptors), pairs_bf)
    a, b = bf.localize_features(gray, feats), blas.localize_features(gray, feats)
    assert (a.status, a.n_matches, a.n_inliers) == (b.status, b.n_matches, b.n_inliers)
    assert (a.H_scene_to_ref is None and b.H_scene_to_ref is None) or np.array_equal(a.H_scene_to_ref, b.H_scene_to_ref)


def test_blas_matching_needs_root_sift(poster, pinhole_camera):
    """Without RootSIFT the descriptors are not unit length (distance != 2 - 2 x dot product): brute force is used."""
    cfg = LocalizerConfig(root_sift=False)
    assert not FrameLocalizer(ReferenceModel(poster, cfg), pinhole_camera, cfg, blas=True).blas
