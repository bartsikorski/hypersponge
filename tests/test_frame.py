"""Frames (design 13.5), from prototype/check_camera_rules.py."""
import itertools
import math
import random

import numpy as np
import pytest

from hypersponge.core.frame import (PRESETS_2, PRESETS_R, START, givens, look_frame, orthonormalize, shape_centre,
                                    shape_map, shape_vertices, slice_basis, slice_segments)


@pytest.mark.parametrize("ana", [(0, 0, 0, 1), (1, 1, 1, 1), (0, 0, 1, 1), (0, 1, 1, 1), (1, 2, 3, 4),
                                 (-0.3, 0.2, 0.9, -0.1)])
def test_slice_basis_is_a_rotation_ending_in_ana(ana):
    B = slice_basis(ana)
    assert np.allclose(B.T @ B, np.eye(4), atol=1e-12) and abs(np.linalg.det(B) - 1) < 1e-12
    a = np.asarray(ana, float)
    assert np.allclose(B[:, 3], a / np.linalg.norm(a))


def test_w_gives_the_identity():
    assert np.allclose(slice_basis((0, 0, 0, 1)), np.eye(4))


def test_look_frame_looks_at_the_target():
    for ana in ((0, 0, 0, 1), (1, 2, 3, 4)):
        B = slice_basis(ana)
        F = look_frame(B, START)
        assert np.allclose(F.T @ F, np.eye(4), atol=1e-12) and abs(np.linalg.det(F) - 1) < 1e-9
        to_target = -(B[:, :3] @ START)
        assert np.allclose(F[:, 2], to_target / np.linalg.norm(to_target), atol=1e-12)
        assert np.allclose(F[:, 3], B[:, 3])
        assert F[:, 1] @ (B[:, :3] @ np.array([0, 1, 0])) > 0          # up stays up


def test_givens_turns_column_i_towards_j_and_frames_stay_orthonormal():
    F = np.eye(4) @ givens(0, 2, 0.1)
    assert np.allclose(F[:, 0], [math.cos(0.1), 0, math.sin(0.1), 0])
    rnd = random.Random(11)
    F = np.eye(4)
    for k in range(100000):
        i, j = rnd.sample(range(4), 2)
        F = F @ givens(i, j, rnd.uniform(-0.3, 0.3))
        if k % 16 == 0:
            F = orthonormalize(F)
    assert np.allclose(F.T @ F, np.eye(4), atol=1e-12)


def test_slice_segments():
    seg = slice_segments((0, 0, 0, 1), 0.0)
    assert len(seg) == 12 and all(abs(np.linalg.norm(a - b) - 1) < 1e-12 for a, b in seg)        # a cube
    seg = slice_segments(np.ones(4) / 2, 0.0)
    assert len(seg) == 12 and all(abs(np.linalg.norm(a - b) - math.sqrt(2)) < 1e-9 for a, b in seg)  # octahedron
    assert len(slice_segments(np.ones(4) / 2, 1.01)) == 0
    assert len(slice_segments(np.ones(4) / 2, 0.9)) == 6                                          # tetrahedron
    assert len(slice_segments((0, 0, 1, 0), 0.2, n=3)) == 4                                        # 3D: a square


# ---- the regular form of the simplices (design 28) ------------------------------------------------
@pytest.mark.parametrize("n", [2, 3, 4])
def test_regular_form_map(n):
    """The corner simplex becomes regular with edge sqrt(2), no distance shrinks (so the estimators
    stay lower bounds), and the shape stands on its base at the positive corner."""
    M, T = shape_map(n, True)
    V = shape_vertices(n, True, True)
    d = [np.linalg.norm(V[i] - V[j]) for i, j in itertools.combinations(range(n + 1), 2)]
    assert np.allclose(d, math.sqrt(2.0), atol=1e-12)
    assert np.allclose(V, shape_vertices(n, True) @ M.T + T)
    assert abs(np.linalg.svd(M[:n, :n])[1].min() - 1.0) < 1e-12 and np.linalg.det(M) > 0
    assert np.allclose(M[n:, n:], np.eye(4 - n)) and np.allclose(M[:n, n:], 0) and np.allclose(T[n:], 0)
    assert np.allclose(V.min(axis=0)[:n], 0.0, atol=1e-12)
    assert np.allclose(shape_centre(n, True, True), V.mean(axis=0))
    if n == 2:
        assert np.allclose(V[:2, 1], 0.0)                                 # on its base
    if n == 3:
        assert np.allclose(V[1:, 1], 0.0) and V[0, 1] > 1.15              # a face down, the corner up
    M0, T0 = shape_map(n)
    assert np.array_equal(M0, np.eye(4)) and not T0.any()


def test_regular_presets_are_the_corner_slices_seen_through_the_map():
    M, T = shape_map(4, True)
    cx, cy = shape_centre(4, True), shape_centre(4, True, True)
    rng = np.random.default_rng(3)
    assert "facet" in PRESETS_R and "corner" not in PRESETS_R and len(PRESETS_R) == len(PRESETS_2)
    for (ana, h, *eye), (ana_r, h_r, *eye_r) in zip(PRESETS_2.values(), PRESETS_R.values()):
        a = np.asarray(ana, float) / np.linalg.norm(ana)
        x = (cx + h * a)[:, None] + slice_basis(a)[:, :3] @ rng.normal(size=(3, 20))   # on the corner slice
        y = M @ x + T[:, None]
        assert np.allclose((y - cy[:, None]).T @ np.asarray(ana_r), h_r)
        assert abs(np.linalg.norm(ana_r) - 1.0) < 1e-12 and len(eye_r) <= 1
    # the diagonal slice x + y + z + w = 1/2 is the same regular tetrahedron in both forms
    assert PRESETS_R["diagonal"][2] == PRESETS_2["diagonal"][2]
    ana, h = PRESETS_R["diagonal"][:2]
    seg = slice_segments(ana, h, simplex=True, regular=True)
    assert len(seg) == 6 and all(abs(np.linalg.norm(a - b) - math.sqrt(0.5)) < 1e-9 for a, b in seg)
