"""Tests for vizopt.components.deformation"""

import numpy as np
from jax import numpy as jnp

from vizopt.components.deformation import (
    Grid,
    cell_jacobians,
    conformal_distortion,
    corner_determinants,
    deform_points,
    displacement_laplacian,
)


def _grid():
    return Grid.covering(np.array([[0.0, 0.0], [4.0, 2.0]]), n_cells=8, margin=0.0)


def test_covering_grid_contains_points():
    points = np.array([[1e6, 2e6], [3e6, 2.5e6], [2e6, 4e6]])
    grid = Grid.covering(points, n_cells=10)
    lo = np.asarray(grid.origin)
    hi = lo + grid.cell_size * np.array([grid.nx, grid.ny])
    assert np.all(points >= lo) and np.all(points <= hi)
    assert max(grid.nx, grid.ny) == 10
    assert grid.node_xys().shape == (grid.n_nodes, 2)


def test_bilinear_weights_reproduce_points_and_affine_maps():
    grid = _grid()
    rng = np.random.default_rng(0)
    points = rng.uniform([0, 0], [4, 2], size=(20, 2))
    indices, weights = grid.bilinear_weights(points)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=1e-6)
    nodes = grid.node_xys()
    np.testing.assert_allclose(
        np.sum(weights[..., None] * nodes[indices], axis=1), points, atol=1e-5
    )
    # An affine displacement field is reproduced exactly inside the grid.
    affine = np.array([[0.2, -0.1], [0.3, 0.1]])
    displacements = jnp.asarray(nodes @ affine.T, dtype=jnp.float32)
    moved = deform_points(displacements, points, indices, weights)
    np.testing.assert_allclose(moved, points + points @ affine.T, atol=1e-5)


def test_identity_deformation_measures():
    grid = _grid()
    corners = grid.cell_corners()
    zeros = jnp.zeros((grid.n_nodes, 2))
    np.testing.assert_allclose(corner_determinants(zeros, corners, grid.cell_size), 1)
    jacobians = cell_jacobians(zeros, corners, grid.cell_size)
    np.testing.assert_allclose(jacobians, np.broadcast_to(np.eye(2), jacobians.shape))
    np.testing.assert_allclose(conformal_distortion(jacobians), 0, atol=1e-6)
    np.testing.assert_allclose(displacement_laplacian(zeros, grid), 0)


def test_similarity_is_not_distorted_but_shear_is():
    grid = _grid()
    corners = grid.cell_corners()
    nodes = grid.node_xys()
    angle, scale = 0.4, 1.7
    rotation = scale * np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    similar = jnp.asarray(nodes @ rotation.T - nodes)
    jacobians = cell_jacobians(similar, corners, grid.cell_size)
    np.testing.assert_allclose(jacobians[0], rotation, atol=1e-5)
    np.testing.assert_allclose(conformal_distortion(jacobians), 0, atol=1e-6)
    np.testing.assert_allclose(
        corner_determinants(similar, corners, grid.cell_size), scale**2, rtol=1e-5
    )
    sheared = jnp.asarray(nodes @ np.array([[1.0, 1.0], [0.0, 1.0]]).T - nodes)
    jacobians = cell_jacobians(sheared, corners, grid.cell_size)
    assert np.all(np.asarray(conformal_distortion(jacobians)) > 0.1)


def test_folded_cell_has_negative_corner_determinant():
    grid = _grid()
    corners = grid.cell_corners()
    displacements = np.zeros((grid.n_nodes, 2))
    # Push the upper-right corner of cell 0 past its lower-left corner.
    displacements[corners[0, 2]] = [-1.5 * grid.cell_size, -1.5 * grid.cell_size]
    dets = np.asarray(corner_determinants(displacements, corners, grid.cell_size))
    assert dets[0].min() < 0
