import math
import os
import sys
import numpy as np
import pygame

# Ensure the project root directory is in sys.path so gamefinal_3 can be imported
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gamefinal_3 import (
    COLS,
    ROWS,
    START_CELL,
    NEAR_PLANE,
    JUMP_DURATION,
    JUMP_HEIGHT_3D,
    translation,
    rotation_y,
    scale,
    perspective_matrix,
    orthographic_matrix,
    cell_center_2d,
    pos2d_to_3d,
    clip_textured_triangle_near,
    WormGardenGame,
)


def test_world_coordinate_conversion():
    """Verify 2D pixel cell centers map accurately to 3D world coordinates."""
    p2d = cell_center_2d((0, 7))
    assert np.allclose(p2d, [25.0, 375.0], atol=1e-5)

    p3d = pos2d_to_3d(p2d, y=0.22)
    assert np.allclose(p3d, [1.0, 0.22, 15.0], atol=1e-5)


def test_4x4_matrix_transforms():
    """Verify 4x4 homogeneous rotation, translation, and scaling order."""
    point = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    # Rotate +90 deg around Y -> (0, 0, -1), then translate by (2, 0, 3) -> (2, 0, 2)
    transform = translation(2.0, 0.0, 3.0) @ rotation_y(math.pi / 2.0)
    result = (transform @ point)[:3]
    assert np.allclose(result, [2.0, 0.0, 2.0], atol=1e-5)

    # Confirm non-commutativity of scale and translation
    m_scale_then_trans = translation(2.0, 0.0, 0.0) @ scale(3.0, 1.0, 1.0)
    m_trans_then_scale = scale(3.0, 1.0, 1.0) @ translation(2.0, 0.0, 0.0)
    assert not np.allclose((m_scale_then_trans @ point)[:3], (m_trans_then_scale @ point)[:3])


def test_perspective_and_orthographic_projections():
    """Verify perspective foreshortening vs. constant orthographic screen size."""
    proj_p = perspective_matrix(math.radians(60.0), 1.5, 0.3, 100.0)
    clip_near = proj_p @ np.array([1.0, 0.0, -5.0, 1.0], dtype=np.float32)
    clip_far = proj_p @ np.array([1.0, 0.0, -10.0, 1.0], dtype=np.float32)
    ndc_x_near = clip_near[0] / clip_near[3]
    ndc_x_far = clip_far[0] / clip_far[3]
    assert np.isclose(ndc_x_near / ndc_x_far, 2.0, atol=1e-5)

    proj_o = orthographic_matrix(10.0, 10.0, 0.3, 100.0)
    ortho_near = proj_o @ np.array([2.0, 1.0, -5.0, 1.0], dtype=np.float32)
    ortho_far = proj_o @ np.array([2.0, 1.0, -20.0, 1.0], dtype=np.float32)
    assert np.allclose(ortho_near[:2], ortho_far[:2], atol=1e-5)


def test_near_plane_clipping():
    """Verify Sutherland-Hodgman near-plane clipping splits straddling triangles."""
    # One vertex in front of near plane (z = -0.1 > -0.3), two behind (z = -1.0 <= -0.3)
    v0 = np.array([0.0, 0.0, -0.1], dtype=np.float32)
    v1 = np.array([1.0, 0.0, -1.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, -1.0], dtype=np.float32)
    uv0 = np.array([0.0, 0.0], dtype=np.float32)
    uv1 = np.array([1.0, 0.0], dtype=np.float32)
    uv2 = np.array([0.0, 1.0], dtype=np.float32)

    clipped = clip_textured_triangle_near(v0, v1, v2, uv0, uv1, uv2, near=NEAR_PLANE)
    assert len(clipped) == 2
    for tri in clipped:
        for vertex in tri[:3]:
            assert vertex[2] <= -NEAR_PLANE + 1e-5


def test_maze_and_wall_collision():
    """Verify maze dimensions, open start cell, and boundary wall collision."""
    game = WormGardenGame()
    assert len(game.maze) == ROWS
    assert len(game.maze[0]) == COLS

    start_pos = cell_center_2d(START_CELL)
    assert not game.circle_hits_wall(start_pos)
    assert game.circle_hits_wall((-5.0, 100.0))


def test_3d_jump_height():
    """Verify vertical jump height curve clears water hazard threshold."""
    game = WormGardenGame()
    assert game.get_jump_height() == 0.0

    game.start_jump()
    game.jump_timer = JUMP_DURATION * 0.5
    peak_height = game.get_jump_height()
    assert math.isclose(peak_height, JUMP_HEIGHT_3D, rel_tol=1e-5)
    assert peak_height > 0.25  # Water collision clearance threshold


def run_all_tests():
    try:
        test_world_coordinate_conversion()
        test_4x4_matrix_transforms()
        test_perspective_and_orthographic_projections()
        test_near_plane_clipping()
        test_maze_and_wall_collision()
        test_3d_jump_height()
        print("[PASS] All 6 unit test suites passed successfully!")
    finally:
        pygame.quit()


if __name__ == "__main__":
    run_all_tests()