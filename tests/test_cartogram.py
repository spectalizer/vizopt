"""Tests for the cartogram templates"""

import numpy as np
import pytest

from vizopt.base import OptimConfig
from vizopt.components.deformation import corner_determinants
from vizopt.templates.cartogram import (
    ContinuousCartogramOptimizer,
    DorlingCartogramOptimizer,
)

# Anchors in large projected units (meters), clustered so circles overlap.
_ANCHORS = np.array([[4.0e6, 3.0e6], [4.1e6, 3.0e6], [4.0e6, 3.1e6], [4.6e6, 3.5e6]])
_VALUES = np.array([80e6, 10e6, 40e6, 5e6])


def _min_boundary_gap(positions, radii):
    n = len(radii)
    return min(
        np.linalg.norm(positions[i] - positions[j]) - radii[i] - radii[j]
        for i in range(n)
        for j in range(i)
    )


def test_radii_proportional_to_sqrt_of_values():
    optimizer = DorlingCartogramOptimizer(_ANCHORS, _VALUES, radius_scale=2.0)
    optimizer.optimize(OptimConfig(n_iters=1))
    np.testing.assert_allclose(optimizer.radii_, 2.0 * np.sqrt(_VALUES), rtol=1e-6)


def test_fill_ratio_sets_total_circle_area():
    optimizer = DorlingCartogramOptimizer(_ANCHORS, _VALUES, fill_ratio=0.2)
    optimizer.optimize(OptimConfig(n_iters=1))
    box_area = np.prod(_ANCHORS.max(axis=0) - _ANCHORS.min(axis=0))
    circle_area = np.pi * np.sum(optimizer.radii_.astype(np.float64) ** 2)
    np.testing.assert_allclose(circle_area, 0.2 * box_area, rtol=1e-5)


def test_optimization_removes_overlaps_and_stays_near_anchors():
    optimizer = DorlingCartogramOptimizer(_ANCHORS, _VALUES, fill_ratio=0.5)
    optimizer.optimize(OptimConfig(n_iters=1500, learning_rate=0.02))
    radii = optimizer.radii_
    assert _min_boundary_gap(_ANCHORS, radii) < 0  # overlapping at the anchors
    assert _min_boundary_gap(optimizer.positions_, radii) > -0.01 * radii.mean()
    displacement = np.linalg.norm(optimizer.positions_ - _ANCHORS, axis=1)
    assert displacement.max() < 3 * radii.max()


def test_neighbor_contact_pulls_neighbors_together():
    anchors = np.array([[0.0, 0.0], [10.0, 0.0]])
    values = np.array([1.0, 1.0])
    config = OptimConfig(n_iters=1000, learning_rate=0.02)

    free = DorlingCartogramOptimizer(anchors, values, radius_scale=1.0)
    free.optimize(config)
    linked = DorlingCartogramOptimizer(
        anchors,
        values,
        radius_scale=1.0,
        neighbor_pairs=[[0, 1]],
        weight_neighbor_contact=10.0,
    )
    linked.optimize(config)

    def distance(optimizer):
        return np.linalg.norm(optimizer.positions_[0] - optimizer.positions_[1])

    assert "neighbor_contact" in linked.result_.history[-1]
    assert "neighbor_contact" not in free.result_.history[-1]
    assert distance(linked) < distance(free) - 1.0


def test_scene_labels_and_tooltips():
    optimizer = DorlingCartogramOptimizer(
        _ANCHORS, _VALUES, names=["DE", "AT", "PL", "CZ"]
    )
    scene = optimizer.session(OptimConfig()).scene()
    labels = [e for e in scene.elements if e.kind == "text"]
    assert [label.text for label in labels] == ["DE", "AT", "PL", "CZ"]
    assert labels[0].tooltip == "DE: 8e+07"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"values": [1.0, 2.0]},
        {"values": [1.0, 0.0, 1.0, 1.0]},
        {"values": _VALUES, "names": ["a"]},
        {"values": _VALUES, "colors": ["red"]},
    ],
)
def test_invalid_inputs_raise(kwargs):
    with pytest.raises(ValueError):
        DorlingCartogramOptimizer(_ANCHORS, **kwargs).optimize(OptimConfig(n_iters=1))


def test_results_require_optimize():
    optimizer = DorlingCartogramOptimizer(_ANCHORS, _VALUES)
    with pytest.raises(ValueError):
        _ = optimizer.positions_
    with pytest.raises(ValueError):
        _ = optimizer.radii_


# ---------------------------------------------------------------------------
# Continuous cartogram
# ---------------------------------------------------------------------------


def _square(x0, y0, size=1.0):
    return [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size]]


# Two adjacent unit squares; the second one is clockwise and closed, as in
# some GeoJSON files.
_TWO_SQUARES = [
    [[_square(0.0, 0.0)]],
    [[_square(1.0, 0.0)[::-1] + [_square(1.0, 0.0)[-1]]]],
]


def test_continuous_initial_areas_handle_orientation_and_holes():
    regions = [
        [[_square(0.0, 0.0, 4.0), _square(1.0, 1.0)[::-1]]],  # 16 minus a hole of 1
        [[_square(1.0, 1.0)], [_square(5.0, 0.0, 2.0)]],  # two parts: 1 + 4
    ]
    optimizer = ContinuousCartogramOptimizer(regions, [1.0, 1.0], grid_size=8)
    optimizer.optimize(OptimConfig(n_iters=1, learning_rate=1e-9))
    np.testing.assert_allclose(optimizer.areas_, [15.0, 5.0], rtol=1e-4)
    np.testing.assert_allclose(optimizer.target_areas_, [10.0, 10.0], rtol=1e-6)
    polygons = optimizer.polygons_
    assert [len(p) for p in polygons] == [1, 2]
    assert [len(rings) for rings in polygons[0]] == [2]


def test_continuous_cartogram_matches_area_ratio_without_folding():
    optimizer = ContinuousCartogramOptimizer(
        _TWO_SQUARES, [3.0, 1.0], grid_size=16, area_warmup_iters=100
    )
    optimizer.optimize(OptimConfig(n_iters=1500, learning_rate=0.02))
    assert np.abs(optimizer.area_errors_).max() < 0.05
    input_params = optimizer.problem_.input_parameters
    dets = corner_determinants(
        optimizer.result_.optim_vars["displacements"],
        input_params["corners"],
        input_params["grid"].cell_size,
    )
    assert float(np.min(dets)) > 0
    # The shared border is still shared: both squares moved it identically.
    (a,), (b,) = optimizer.polygons_[0], optimizer.polygons_[1]
    np.testing.assert_allclose(a[0][[1, 2]], b[0][[3, 0]], atol=1e-5)


def test_area_weights_grow_with_target_size():
    regions = [[[_square(0.0, 0.0)]], [[_square(2.0, 0.0)]]]
    optimizer = ContinuousCartogramOptimizer(regions, [9.0, 1.0], grid_size=8)
    session = optimizer.session(OptimConfig())
    weights = session.problem.input_parameters["unit_weights"]
    np.testing.assert_allclose(weights, [1.8, 0.2], rtol=1e-6)


# A mainland (area 4) with an island (area 1), next to a neighbor (area 4).
_WITH_ISLAND = [
    [[_square(0.0, 0.0, 2.0)], [_square(0.5, 3.0)]],
    [[_square(2.0, 0.0, 2.0)]],
]


def test_uniform_density_splits_targets_over_polygons():
    split = ContinuousCartogramOptimizer(_WITH_ISLAND, [3.0, 1.0], grid_size=8)
    params = split.session(OptimConfig()).problem.input_parameters
    # Region targets 6.75 and 2.25, the first split 4:1 over its parts.
    np.testing.assert_allclose(params["unit_targets"], [5.4, 1.35, 2.25], rtol=1e-6)
    whole = ContinuousCartogramOptimizer(
        _WITH_ISLAND, [3.0, 1.0], grid_size=8, uniform_density=False
    )
    params = whole.session(OptimConfig()).problem.input_parameters
    np.testing.assert_allclose(params["unit_targets"], [6.75, 2.25], rtol=1e-6)


def test_uniform_density_scales_island_like_mainland():
    optimizer = ContinuousCartogramOptimizer(_WITH_ISLAND, [3.0, 1.0], grid_size=16)
    optimizer.optimize(OptimConfig(n_iters=1500, learning_rate=0.02))
    (mainland,), (island,) = optimizer.polygons_[0]

    def area(ring):
        x, y = ring[:, 0], ring[:, 1]
        return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

    np.testing.assert_allclose(area(mainland) / 4.0, area(island) / 1.0, rtol=0.1)
    assert np.abs(optimizer.area_errors_).max() < 0.05


def test_transform_moves_points_with_the_map():
    optimizer = ContinuousCartogramOptimizer(_TWO_SQUARES, [3.0, 1.0], grid_size=8)
    optimizer.optimize(OptimConfig(n_iters=200, learning_rate=0.02))
    corner = optimizer.transform([[1.0, 0.0]])
    (a,), _ = optimizer.polygons_
    np.testing.assert_allclose(corner[0], a[0][1], atol=1e-5)


def test_continuous_invalid_inputs_raise():
    with pytest.raises(ValueError):
        ContinuousCartogramOptimizer(_TWO_SQUARES, [1.0]).session(OptimConfig())
    with pytest.raises(ValueError):
        ContinuousCartogramOptimizer(_TWO_SQUARES, [1.0, -1.0]).session(OptimConfig())
    with pytest.raises(ValueError):
        ContinuousCartogramOptimizer([[[_square(0, 0)]], []], [1.0, 1.0]).session(
            OptimConfig()
        )


def test_continuous_results_require_optimize():
    optimizer = ContinuousCartogramOptimizer(_TWO_SQUARES, [3.0, 1.0])
    with pytest.raises(ValueError):
        _ = optimizer.area_errors_
